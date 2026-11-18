"""The committed 19-keypoint sample dataset: index, parse and write round-trip
on real labels (1 to 40 people per image, visibility 0/1/2, body-only people)."""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.annotation.parser import parse_label_file
from profannotate.core.annotation.writer import write_label_file
from profannotate.core.dataset.loader import load_dataset, stream_dataset
from profannotate.core.dataset.yaml_handler import load_yaml

K = 19
KPT_NAMES = [
    "nose", "left_eye", "right_eye", "left_mouth", "right_mouth", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
]  # fmt: skip


def _raw_lines(label: Path) -> list[list[float]]:
    return [
        [float(v) for v in line.split()]
        for line in label.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _labels(root: Path) -> list[Path]:
    return sorted((root / "labels").rglob("*.txt"))


def test_index(sample_dataset: Path) -> None:
    idx = load_dataset(sample_dataset)
    assert (len(idx.train_entries), len(idx.val_entries)) == (8, 2)
    assert idx.annotated_count == 10
    assert idx.num_keypoints == K
    assert idx.active_keypoint_names == KPT_NAMES
    assert not idx.kpt_config_needs_prompt


def test_stream_matches_full_load(sample_dataset: Path) -> None:
    full = load_dataset(sample_dataset)
    streamed = list(stream_dataset(sample_dataset, chunk_size=3))[-1][0]
    assert [e.image_path for e in streamed.entries] == [e.image_path for e in full.entries]


def test_opening_writes_nothing(sample_dataset: Path) -> None:
    before = {p: p.read_bytes() for p in sample_dataset.rglob("*") if p.is_file()}
    load_dataset(sample_dataset)
    after = {p: p.read_bytes() for p in sample_dataset.rglob("*") if p.is_file()}
    assert after == before


def test_yaml_is_portable(sample_dataset: Path) -> None:
    data = load_yaml(sample_dataset)
    assert "path" not in data, "committed data.yaml must not carry a machine path"
    assert data["kpt_shape"] == [K, 3]
    assert data["keypoint_names"] == KPT_NAMES
    flip = data["flip_idx"]
    assert sorted(flip) == list(range(K)) and all(flip[flip[i]] == i for i in range(K))


@pytest.mark.parametrize(
    "label", _labels(Path(__file__).resolve().parents[2] / "dataset"), ids=lambda p: p.stem
)
def test_every_label_parses_as_19kpt_pose(sample_dataset: Path, label: Path) -> None:
    lbl = sample_dataset / label.relative_to(label.parents[2])
    raw = _raw_lines(lbl)
    ann = parse_label_file(str(lbl.with_suffix(".jpg")), str(lbl), num_keypoints=K)
    assert not ann.is_corrupted
    assert len(ann.instances) == len(raw)
    for inst, line in zip(ann.instances, raw):
        assert inst.class_id == 0
        assert inst.mask is None, "19-kpt line misread as keypoints + polygon"
        assert len(inst.keypoints) == K
        assert [k.visibility if k else 0 for k in inst.keypoints] == [int(v) for v in line[7::3]]


def test_write_roundtrip_keeps_every_value(sample_dataset: Path) -> None:
    for lbl in _labels(sample_dataset):
        raw = _raw_lines(lbl)
        ann = parse_label_file(str(lbl.with_suffix(".jpg")), str(lbl), num_keypoints=K)
        assert write_label_file(ann, num_keypoints=K)
        again = _raw_lines(lbl)
        assert len(again) == len(raw)
        for a, b in zip(again, raw):
            assert len(a) == len(b) == 5 + 3 * K
            assert a == pytest.approx(b, abs=1e-6)


def test_sample_covers_the_hard_cases(sample_dataset: Path) -> None:
    lines = [ln for lbl in _labels(sample_dataset) for ln in _raw_lines(lbl)]
    vis = {int(v) for ln in lines for v in ln[7::3]}
    assert vis == {0, 1, 2}
    assert any(all(v == 0 for v in ln[7:22:3]) for ln in lines), "a body-only person"
    per_file = [len(_raw_lines(lbl)) for lbl in _labels(sample_dataset)]
    assert min(per_file) == 1 and max(per_file) >= 30
