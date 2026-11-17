"""Keypoint schema registry invariants."""

from __future__ import annotations

import pytest

from profannotate.config import skeleton
from profannotate.config.skeleton import BODY_19, WHOLEBODY_133, KeypointSchema


def test_wholebody_is_default_and_133() -> None:
    assert skeleton.get_active_schema() is WHOLEBODY_133
    assert WHOLEBODY_133.count == 133
    assert len(WHOLEBODY_133.names_in_order()) == 133


@pytest.mark.parametrize("schema", [BODY_19, WHOLEBODY_133], ids=lambda s: s.name)
def test_indices_dense_and_names_unique(schema: KeypointSchema) -> None:
    assert set(schema.keypoint_names) == set(range(schema.count))
    names = schema.names_in_order()
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("schema", [BODY_19, WHOLEBODY_133], ids=lambda s: s.name)
def test_connections_in_range(schema: KeypointSchema) -> None:
    for a, b in schema.connections:
        assert 0 <= a < schema.count and 0 <= b < schema.count


def test_wholebody_layout_offsets() -> None:
    n = WHOLEBODY_133.keypoint_names
    assert n[0] == "nose"
    assert n[5] == "left_shoulder" and n[6] == "right_shoulder"
    assert n[16] == "right_ankle"


def test_wholebody_symmetry_pairs_are_left_right_mirrors() -> None:
    pairs = WHOLEBODY_133.symmetry_pairs
    assert pairs, "expected left/right pairs"
    seen: set[int] = set()
    for a, b in pairs:
        na, nb = WHOLEBODY_133.keypoint_names[a], WHOLEBODY_133.keypoint_names[b]
        assert na.startswith("left_") and nb == "right_" + na[len("left_"):]
        assert a not in seen and b not in seen, "each index appears in at most one pair"
        seen |= {a, b}


def test_schema_for_kpt_count() -> None:
    assert skeleton.schema_for_kpt_count(133) is WHOLEBODY_133
    assert skeleton.schema_for_kpt_count(19) is BODY_19
    assert skeleton.schema_for_kpt_count(7) is None


def test_set_active_schema_swaps_and_restores(restore_active_schema) -> None:
    skeleton.set_active_schema("body19")
    assert skeleton.get_active_schema() is BODY_19
    assert skeleton.NUM_KEYPOINTS == 19
    with pytest.raises(KeyError):
        skeleton.set_active_schema("nope")


def test_connections_for_subset_remaps_indices() -> None:
    names = ["left_shoulder", "left_elbow", "left_wrist"]
    remapped = skeleton.connections_for(names)
    assert remapped, "shoulder-elbow-wrist chain should survive"
    for a, b in remapped:
        assert 0 <= a < len(names) and 0 <= b < len(names)


def test_invalid_schema_rejected() -> None:
    with pytest.raises(ValueError):
        KeypointSchema(name="bad", keypoint_names={0: "a", 2: "b"}, connections=[])
    with pytest.raises(ValueError):
        KeypointSchema(name="bad2", keypoint_names={0: "a", 1: "b"}, connections=[(0, 5)])
