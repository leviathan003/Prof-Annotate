"""`.profannotate/` project layout (plan 3.1): init/upgrade, ignore rules,
data.yaml without a machine path, the images link and data.local.yaml."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from profannotate.core.collab import project as P
from profannotate.core.dataset.yaml_handler import generate_yaml, load_yaml, save_yaml


def _yaml_root(tmp_path: Path, kpts: int = 19) -> Path:
    root = tmp_path / "ds"
    (root / "labels" / "train").mkdir(parents=True)
    save_yaml(root, {"path": str(root), "nc": 1, "names": ["person"], "kpt_shape": [kpts, 3]})
    return root


def _image_tree(base: Path) -> Path:
    for split in ("train", "val"):
        (base / split).mkdir(parents=True)
        (base / split / "a.jpg").write_bytes(b"x" * 10)
    return base


# ── init / upgrade ────────────────────────────────────────────────────────────


def test_init_creates_layout_and_strips_path(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    assert not P.is_project(root)
    info = P.init_project(root)
    assert P.is_project(root)
    assert info.format_version == P.FORMAT_VERSION
    assert info.schema == "body19"
    assert P.log_dir(root).is_dir() and P.local_dir(root).is_dir()
    data = json.loads((root / ".profannotate" / "project.json").read_text())
    assert data["format_version"] == 1 and data["created_at"]
    assert "path" not in load_yaml(root)
    assert load_yaml(root)["kpt_shape"] == [19, 3]  # the rest survives
    ignore = (root / ".gitignore").read_text().splitlines()
    for line in P.GITIGNORE_LINES:
        assert line in ignore
    assert P.GITATTRIBUTES_LINES[0] in (root / ".gitattributes").read_text()


def test_init_is_idempotent_and_keeps_user_lines(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    (root / ".gitignore").write_text("*.pyc")  # no trailing newline
    first = P.init_project(root)
    text = (root / ".gitignore").read_text()
    assert text.startswith("*.pyc\n")
    again = P.init_project(root)
    assert again == first
    assert (root / ".gitignore").read_text() == text  # nothing appended twice
    assert (root / ".gitattributes").read_text().count("merge=union") == 1


def test_save_yaml_in_a_project_drops_path(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    P.init_project(root)
    save_yaml(root, {"path": "/somewhere/else", "nc": 1, "names": ["p"]})
    assert "path" not in load_yaml(root)


def test_generate_yaml_writes_path_only_outside_projects(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    (plain / "labels").mkdir(parents=True)
    generate_yaml(plain, class_names=["p"], num_keypoints=0)
    assert load_yaml(plain)["path"] == str(plain.resolve())

    proj = tmp_path / "proj"
    (proj / "labels").mkdir(parents=True)
    P.init_project(proj, schema="bbox")
    generate_yaml(proj, class_names=["p"], num_keypoints=0)
    assert "path" not in load_yaml(proj)


@pytest.mark.parametrize(
    "kpts, expected", [(133, "wholebody133"), (19, "body19"), (0, "bbox"), (7, "kpt7")]
)
def test_schema_id_from_kpt_shape(tmp_path: Path, kpts: int, expected: str) -> None:
    assert P.schema_id_for(_yaml_root(tmp_path, kpts)) == expected


def test_schema_id_without_yaml(tmp_path: Path) -> None:
    assert P.schema_id_for(tmp_path) == ""


def test_upgrade_raises_old_format(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    (root / ".profannotate").mkdir()
    (root / ".profannotate" / "project.json").write_text(
        json.dumps({"format_version": 0, "schema": "body19", "created_at": "2026-01-01T00:00:00+00:00"})
    )
    assert P.upgrade_project(root)
    info = P.read_project(root)
    assert info.format_version == P.FORMAT_VERSION
    assert info.schema == "body19" and info.created_at.startswith("2026-01-01")
    assert not P.upgrade_project(root)  # already current
    assert not P.upgrade_project(tmp_path / "nothing")


def test_read_project_broken(tmp_path: Path) -> None:
    (tmp_path / ".profannotate").mkdir()
    (tmp_path / ".profannotate" / "project.json").write_text("{nope")
    assert P.read_project(tmp_path) is None
    (tmp_path / ".profannotate" / "project.json").write_text("[1]")
    assert P.read_project(tmp_path) is None


@pytest.mark.parametrize(
    "name, email, expected",
    [
        ("Alice", "alice@lab.org", "alice-at-lab.org"),
        ("Bob Smith", "", "bob-smith"),
        ("", "", "annotator"),
        ("Zoë", "  Zoë.K+tag@Uni.EDU ", "zo-.k-tag-at-uni.edu"),
        ("../../etc", "", "etc"),
    ],
)
def test_annotator_id(name: str, email: str, expected: str) -> None:
    got = P.annotator_id(name, email)
    assert got == expected
    assert "/" not in got and "\\" not in got and got.strip(".-") == got


# ── images link ───────────────────────────────────────────────────────────────


@pytest.mark.skipif(sys.platform == "win32", reason="symlink branch")
def test_link_images_symlink(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    shared = _image_tree(tmp_path / "shared" / "images")
    assert not P.images_linked(root)
    assert P.link_images(root, shared) == "symlink"
    assert P.images_linked(root)
    assert P.images_link_target(root) == shared.resolve()
    assert (root / "images" / "train" / "a.jpg").is_file()

    # Re-linking replaces the link, also a broken one.
    other = _image_tree(tmp_path / "other")
    P.link_images(root, other)
    assert P.images_link_target(root) == other.resolve()
    os.rename(other, tmp_path / "moved")
    assert not P.images_linked(root)  # broken
    P.link_images(root, tmp_path / "moved")
    assert P.images_linked(root)

    assert P.unlink_images(root)
    assert not (root / "images").exists() and not (root / "images").is_symlink()
    assert not P.unlink_images(root)


def test_link_images_refuses_bad_targets(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    with pytest.raises(P.LinkError, match="not a folder"):
        P.link_images(root, tmp_path / "missing")
    flat = tmp_path / "flat"
    flat.mkdir()
    with pytest.raises(P.LinkError, match="train/ or val/"):
        P.link_images(root, flat)


def test_link_images_never_touches_a_real_folder_with_files(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    _image_tree(root / "images")
    shared = _image_tree(tmp_path / "shared")
    with pytest.raises(P.LinkError, match="already has an images folder"):
        P.link_images(root, shared)
    assert (root / "images" / "train" / "a.jpg").is_file()
    assert P.images_link_target(root) is None


@pytest.mark.skipif(sys.platform == "win32", reason="symlink branch")
def test_link_images_replaces_an_empty_folder(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    (root / "images").mkdir()
    shared = _image_tree(tmp_path / "shared")
    P.link_images(root, shared)
    assert P.images_link_target(root) == shared.resolve()


# ── export ────────────────────────────────────────────────────────────────────


def test_export_for_training(tmp_path: Path) -> None:
    root = _yaml_root(tmp_path)
    P.init_project(root)
    out = P.export_for_training(root)
    assert out == root.resolve() / "data.local.yaml"
    data = yaml.safe_load(out.read_text())
    assert data["path"] == str(root.resolve())
    assert data["train"] == "images/train" and data["val"] == "images/val"
    assert data["kpt_shape"] == [19, 3]
    assert len(data["flip_idx"]) == 19
    assert "path" not in load_yaml(root)  # the committed file is untouched
    assert "/data.local.yaml" in (root / ".gitignore").read_text()
