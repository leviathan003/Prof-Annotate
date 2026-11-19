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
    expected = {**data, "flip_idx": [0, 1, 2]}  # no left/right names -> identity
    assert parsed == expected
    assert load_yaml(tmp_path) == expected
    # loading and re-saving is a fixed point
    assert save_yaml(tmp_path, load_yaml(tmp_path))
    assert load_yaml(tmp_path) == expected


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


# ── flip_idx (plan 1.4) ─────────────────────────────────────────────────────────

_COCO17_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def test_generate_writes_flip_idx_for_coco17(make_dataset) -> None:
    root = make_dataset(train=1)
    data = generate_yaml(root, class_names=["person"], num_keypoints=17)
    assert data["kpt_shape"] == [17, 3]
    assert load_yaml(root)["flip_idx"] == _COCO17_FLIP


def test_generate_wholebody_flip_idx(make_dataset) -> None:
    from profannotate.config.skeleton import WHOLEBODY_133, flip_idx_for

    root = make_dataset(train=1)
    generate_yaml(root, class_names=["person"], num_keypoints=133)
    flip = load_yaml(root)["flip_idx"]
    assert flip == flip_idx_for(WHOLEBODY_133.names_in_order())
    assert len(flip) == 133 and all(flip[flip[i]] == i for i in range(133))


def test_no_flip_idx_without_keypoints(make_dataset) -> None:
    root = make_dataset(train=1)
    data = generate_yaml(root, num_keypoints=0)
    assert data["kpt_shape"] == [0, 3]
    assert "flip_idx" not in load_yaml(root)
    save_yaml(root, {"nc": 1, "names": ["a"]})
    assert "flip_idx" not in load_yaml(root)


def test_flip_idx_written_in_flow_style_after_kpt_shape(tmp_path: Path) -> None:
    save_yaml(tmp_path, {"nc": 1, "names": ["p"], "kpt_shape": [3, 3],
                         "keypoint_names": ["nose", "left_eye", "right_eye"]})  # fmt: skip
    lines = (tmp_path / "data.yaml").read_text().splitlines()
    i = lines.index("kpt_shape: [3, 3]")
    assert lines[i + 1] == "flip_idx: [0, 2, 1]"


def test_stale_flip_idx_is_recomputed_from_keypoint_names(tmp_path: Path) -> None:
    """Changing the keypoint set (selector / bulk delete) must not leave a
    flip_idx whose length disagrees with kpt_shape -- Ultralytics aborts on that."""
    save_yaml(tmp_path, {"kpt_shape": [17, 3], "flip_idx": _COCO17_FLIP,
                         "keypoint_names": [f"k{i}" for i in range(17)]})  # fmt: skip
    data = load_yaml(tmp_path)
    data["kpt_shape"] = [3, 3]
    data["keypoint_names"] = ["left_wrist", "nose", "right_wrist"]
    save_yaml(tmp_path, data)
    assert load_yaml(tmp_path)["flip_idx"] == [2, 1, 0]


def test_wrong_incoming_flip_idx_is_ignored(tmp_path: Path) -> None:
    names = ["nose", "left_eye", "right_eye"]
    save_yaml(tmp_path, {"kpt_shape": [3, 3], "keypoint_names": names, "flip_idx": [0, 1, 2]})
    assert load_yaml(tmp_path)["flip_idx"] == [0, 2, 1]


def test_flip_idx_without_names_keeps_valid_existing(tmp_path: Path) -> None:
    save_yaml(tmp_path, {"kpt_shape": [4, 3], "flip_idx": [1, 0, 3, 2]})
    assert load_yaml(tmp_path)["flip_idx"] == [1, 0, 3, 2]


def test_flip_idx_without_names_falls_back_to_schema_then_identity(tmp_path: Path) -> None:
    from profannotate.config.skeleton import BODY_19, flip_idx_for

    # invalid existing value (not an involution) -> schema with that count
    save_yaml(tmp_path, {"kpt_shape": [19, 3], "flip_idx": [1] * 19})
    assert load_yaml(tmp_path)["flip_idx"] == flip_idx_for(BODY_19.names_in_order())
    # no names, no schema with 5 kpts -> identity
    save_yaml(tmp_path, {"kpt_shape": [5, 3]})
    assert load_yaml(tmp_path)["flip_idx"] == [0, 1, 2, 3, 4]


def test_names_length_mismatch_does_not_drive_flip_idx(tmp_path: Path) -> None:
    save_yaml(tmp_path, {"kpt_shape": [2, 3], "keypoint_names": ["left_a", "right_a", "x"]})
    assert load_yaml(tmp_path)["flip_idx"] == [0, 1]


def test_sample_dataset_flip_idx_survives_resave(sample_dataset) -> None:
    """The committed 19-kpt fixture already carries Ultralytics' flip_idx; our
    derived value must match it exactly."""
    before = load_yaml(sample_dataset)["flip_idx"]
    assert save_yaml(sample_dataset, load_yaml(sample_dataset))
    assert load_yaml(sample_dataset)["flip_idx"] == before
