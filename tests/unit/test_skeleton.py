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


def test_wholebody_symmetry_pairs_are_mirrors() -> None:
    pairs = WHOLEBODY_133.symmetry_pairs
    assert pairs, "expected left/right pairs"
    seen: set[int] = set()
    n_face = 0
    for a, b in pairs:
        na, nb = WHOLEBODY_133.keypoint_names[a], WHOLEBODY_133.keypoint_names[b]
        if na.startswith("face-"):
            assert nb.startswith("face-")
            n_face += 1
        else:
            assert na.startswith("left_") and nb == "right_" + na[len("left_") :]
        assert a not in seen and b not in seen, "each index appears in at most one pair"
        seen |= {a, b}
    assert n_face == 29  # 68 face points - 10 on the midline = 58 = 29 pairs
    # nose + 10 face-midline points are the only self-symmetric keypoints
    assert 133 - len(seen) == 11


# ── flip_idx (plan 1.4) ─────────────────────────────────────────────────────────


def _is_involution(flip: list[int]) -> bool:
    n = len(flip)
    return sorted(flip) == list(range(n)) and all(flip[flip[i]] == i for i in range(n))


@pytest.mark.parametrize("schema", [BODY_19, WHOLEBODY_133], ids=lambda s: s.name)
def test_flip_idx_full_schema_is_involution_matching_pairs(schema: KeypointSchema) -> None:
    flip = skeleton.flip_idx_for(schema.names_in_order())
    assert _is_involution(flip)
    expected = list(range(schema.count))
    for a, b in schema.symmetry_pairs:
        expected[a], expected[b] = b, a
    assert flip == expected


def test_flip_idx_body19_matches_known_ultralytics_value() -> None:
    assert skeleton.flip_idx_for(BODY_19.names_in_order()) == [
        0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17,
    ]  # fmt: skip


def test_flip_idx_coco17_prefix() -> None:
    """The first 17 WholeBody names are COCO-17; its flip_idx is well known."""
    assert skeleton.flip_idx_for(WHOLEBODY_133.names_in_order()[:17]) == [
        0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
    ]  # fmt: skip


def test_flip_idx_wholebody_face_and_hands() -> None:
    names = WHOLEBODY_133.names_in_order()
    flip = skeleton.flip_idx_for(names)
    pos = {n: i for i, n in enumerate(names)}
    assert flip[pos["face-0"]] == pos["face-16"]  # jaw ends
    assert flip[pos["face-36"]] == pos["face-45"]  # outer eye corners
    assert flip[pos["face-48"]] == pos["face-54"]  # mouth corners
    for mid in (8, 27, 30, 33, 51, 57, 62, 66):
        assert flip[pos[f"face-{mid}"]] == pos[f"face-{mid}"]
    assert flip[pos["left_hand_root"]] == pos["right_hand_root"]
    assert flip[pos["right_pinky_finger4"]] == pos["left_pinky_finger4"]
    assert flip[pos["left_heel"]] == pos["right_heel"]


def test_flip_idx_subset_is_remapped_to_subset_positions() -> None:
    """Keypoint-selector subsets: indices refer to positions in the subset."""
    names = ["right_wrist", "nose", "left_wrist", "left_hip", "face-0", "face-16"]
    assert skeleton.flip_idx_for(names) == [2, 1, 0, 3, 5, 4]
    # left_hip has no mirror in the subset -> maps to itself


def test_flip_idx_custom_names() -> None:
    names = ["kpt_0", "left_antenna", "right_antenna", "tail"]
    assert skeleton.flip_idx_for(names) == [0, 2, 1, 3]
    assert skeleton.flip_idx_for([]) == []


def test_mirror_name() -> None:
    assert skeleton.mirror_name("left_eye") == "right_eye"
    assert skeleton.mirror_name("right_thumb3") == "left_thumb3"
    assert skeleton.mirror_name("face-17") == "face-26"
    assert skeleton.mirror_name("face-33") == "face-33"
    assert skeleton.mirror_name("nose") == "nose"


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
