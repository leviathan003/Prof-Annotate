"""data.yaml read / write / generate."""

from __future__ import annotations

from pathlib import Path

import yaml

from profannotate.core.dataset.yaml_handler import generate_yaml, load_yaml, save_yaml


def test_load_missing_returns_empty(tmp_path: Path) -> None:
    assert load_yaml(tmp_path) == {}


def test_load_non_mapping_returns_empty(tmp_path: Path) -> None:
    (tmp_path / "data.yaml").write_text("- a\n- b\n")
    assert load_yaml(tmp_path) == {}


def test_load_garbage_returns_empty(tmp_path: Path) -> None:
    (tmp_path / "data.yaml").write_text("nc: [unclosed\n")
    assert load_yaml(tmp_path) == {}


def test_full_roundtrip(tmp_path: Path) -> None:
    data = {
        "path": str(tmp_path),
        "train": "images/train",
        "val": "images/val",
        "nc": 2,
        "names": ["a", "b"],
        "kpt_shape": [3, 3],
        "keypoint_names": ["x", "y", "z"],
    }
    assert save_yaml(tmp_path, data)
    parsed = yaml.safe_load((tmp_path / "data.yaml").read_text())
    assert parsed == data
    assert load_yaml(tmp_path) == data


def test_empty_body_with_kpt_extras_is_valid_yaml(tmp_path: Path) -> None:
    """Regression: an empty body used to serialize as '{}' + block extras."""
    save_yaml(tmp_path, {"kpt_shape": [17, 3], "keypoint_names": ["a", "b"]})
    parsed = yaml.safe_load((tmp_path / "data.yaml").read_text())
    assert parsed["keypoint_names"] == ["a", "b"]
    assert load_yaml(tmp_path)["kpt_shape"] == [17, 3]


def test_kpt_shape_written_in_flow_style(tmp_path: Path) -> None:
    save_yaml(tmp_path, {"nc": 1, "names": ["p"], "kpt_shape": [133, 3]})
    assert "kpt_shape: [133, 3]" in (tmp_path / "data.yaml").read_text()


def test_generate_detects_classes_from_labels(make_dataset) -> None:
    root = make_dataset(
        train=2, labels={"train/img_000": "0 .5 .5 .1 .1\n", "train/img_001": "2 .5 .5 .1 .1\n"}
    )
    data = generate_yaml(root, num_keypoints=0)
    assert data["nc"] == 3  # ids {0, 2} -> dense names 0..2
    assert data["names"] == ["class_0", "class_1", "class_2"]
    assert data["kpt_shape"] == [0, 3]
    assert data["keypoint_names"] == []
    assert (root / "data.yaml").exists()


def test_generate_explicit_names_and_kpts(make_dataset) -> None:
    root = make_dataset(train=1)
    data = generate_yaml(root, class_names=["person"], num_keypoints=17)
    assert data["names"] == ["person"] and data["nc"] == 1
    assert data["kpt_shape"] == [17, 3]
    assert data["keypoint_names"][0] == "nose"
    assert load_yaml(root)["kpt_shape"] == [17, 3]


def test_save_is_atomic_and_leaves_no_temp(tmp_path: Path, monkeypatch) -> None:
    from profannotate.utils import fs

    assert save_yaml(tmp_path, {"nc": 1, "names": ["a"]})
    before = (tmp_path / "data.yaml").read_text(encoding="utf-8")
    monkeypatch.setattr(fs.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("ro")))
    assert save_yaml(tmp_path, {"nc": 2, "names": ["a", "b"]}) is False
    assert (tmp_path / "data.yaml").read_text(encoding="utf-8") == before
    assert list(tmp_path.glob(".profannotate_*")) == []
