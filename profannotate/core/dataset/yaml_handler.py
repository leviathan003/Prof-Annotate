"""
profannotate/core/dataset/yaml_handler.py
Reads, writes, and auto-generates data.yaml for YOLO11 datasets.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

from profannotate.config.constants import (
    DATA_YAML_FILENAME,
    YOLO_IMAGES_SUBDIR,
    YOLO_TRAIN_DIR,
    YOLO_VAL_DIR,
)
from profannotate.utils.fs import atomic_write_text

logger = logging.getLogger(__name__)

_DEFAULT_TEMPLATE: dict[str, Any] = {
    "path": "",  # filled at generation time
    "train": f"{YOLO_IMAGES_SUBDIR}/{YOLO_TRAIN_DIR}",
    "val": f"{YOLO_IMAGES_SUBDIR}/{YOLO_VAL_DIR}",
    "nc": 1,
    "names": ["object"],
}


def load_yaml(root: str | Path) -> dict[str, Any]:
    path = Path(root) / DATA_YAML_FILENAME
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        # A top-level list/scalar is valid YAML but not a data.yaml mapping —
        # callers immediately .get() on the result.
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.error("Failed to load data.yaml: %s", exc)
        return {}


def _is_project(root: Path) -> bool:
    """A collaborative dataset (core.collab.project): its committed data.yaml
    carries no machine-specific `path`. Checked on the file directly, so this
    module never imports core.collab (which imports it)."""
    return (root / ".profannotate" / "project.json").is_file()


def yaml_text(data: dict[str, Any]) -> str:
    """The text `save_yaml` writes for a data.yaml mapping: the body in block
    style (sorted keys), then `kpt_shape`, the derived `flip_idx` and
    `keypoint_names` in flow style. Shared with `export_for_training`."""
    body_dict = {k: v for k, v in data.items() if k not in _KPT_KEYS}
    kpt_shape = data.get("kpt_shape")
    kpt_names = data.get("keypoint_names")
    flip_idx = compute_flip_idx(data)

    # An empty mapping serializes to "{}", which becomes invalid YAML once
    # the block-style extras (kpt_shape/keypoint_names) are appended below.
    # Emit nothing for an empty body so the extras stand on their own.
    body = (
        yaml.dump(body_dict, default_flow_style=False, allow_unicode=True, sort_keys=True)
        if body_dict
        else ""
    )

    extras: list[str] = []
    if kpt_shape is not None:
        try:
            n, c = int(kpt_shape[0]), int(kpt_shape[1])
            extras.append(f"kpt_shape: [{n}, {c}]")
        except (TypeError, ValueError, IndexError):
            extras.append(
                "kpt_shape: "
                + yaml.dump(kpt_shape, default_flow_style=True, allow_unicode=True).strip()
            )
    if flip_idx:
        extras.append("flip_idx: [" + ", ".join(str(i) for i in flip_idx) + "]")
    if isinstance(kpt_names, list) and kpt_names:
        extras.append("")
        extras.append("# Keypoint ordering — index → name (positional; do not reorder)")
        flow = "[" + ", ".join(str(n) for n in kpt_names) + "]"
        extras.append(f"keypoint_names: {flow}")

    text = body.rstrip("\n")
    if extras:
        joined = "\n".join(extras)
        text = f"{text}\n\n{joined}" if text else joined
    return text + "\n"


def save_yaml(root: str | Path, data: dict[str, Any]) -> bool:
    """Write data.yaml at `root`. In a collaborative project the `path` key is
    dropped: the committed file must not name one machine's absolute path
    (Ultralytics resolves a missing `path` to the yaml's own folder; the
    `data.local.yaml` export adds it back for tools that need it)."""
    root = Path(root)
    path = root / DATA_YAML_FILENAME
    try:
        if "path" in data and _is_project(root):
            data = {k: v for k, v in data.items() if k != "path"}
        atomic_write_text(path, yaml_text(data))
        return True
    except Exception as exc:
        logger.error("Failed to save data.yaml: %s", exc)
        return False


_KPT_KEYS = ("kpt_shape", "flip_idx", "keypoint_names")


def class_names_of(data: dict[str, Any]) -> dict[int, str]:
    """data.yaml `names` as id → name. Ultralytics accepts a list (position is
    the id) or a mapping whose keys may be ints or digit strings; anything
    else yields {}."""
    names = data.get("names")
    if isinstance(names, list):
        return {i: str(n) for i, n in enumerate(names)}
    if isinstance(names, dict):
        out: dict[int, str] = {}
        for k, v in names.items():
            try:
                cid = int(k)
            except (TypeError, ValueError):
                continue
            if cid >= 0 and not isinstance(k, bool):
                out[cid] = str(v)
        return dict(sorted(out.items()))
    return {}


def _kpt_count(data: dict[str, Any]) -> int | None:
    shape = data.get("kpt_shape")
    try:
        n = int(shape[0])  # type: ignore[index]
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    return n if n >= 0 else None


def _is_valid_flip_idx(flip: Any, n: int) -> bool:
    return (
        isinstance(flip, list)
        and len(flip) == n
        and all(isinstance(i, int) and not isinstance(i, bool) for i in flip)
        and sorted(flip) == list(range(n))
        and all(flip[flip[i]] == i for i in range(n))
    )


def compute_flip_idx(data: dict[str, Any]) -> list[int] | None:
    """The `flip_idx` to write for a data.yaml mapping, or None to omit it.

    Ultralytics uses `flip_idx` to swap left/right keypoints under horizontal
    flip augmentation; without it, `fliplr` is disabled, and a length that
    disagrees with `kpt_shape` aborts training. It is therefore *derived* on
    every save rather than trusted from the incoming mapping, which may be stale
    after the keypoint set changed. Source, in order:

    1. `keypoint_names` (the positional ground truth) when it matches `kpt_shape`;
    2. an existing valid `flip_idx` (a dataset whose names are unknown);
    3. the registered schema with that keypoint count;
    4. identity (no known symmetry, still lets flip augmentation run).
    """
    from profannotate.config.skeleton import flip_idx_for, schema_for_kpt_count

    n = _kpt_count(data)
    if not n:
        return None
    names = data.get("keypoint_names")
    if isinstance(names, list) and len(names) == n:
        return flip_idx_for([str(x) for x in names])
    existing = data.get("flip_idx")
    if _is_valid_flip_idx(existing, n):
        return list(existing)
    schema = schema_for_kpt_count(n)
    if schema is not None:
        return flip_idx_for(schema.names_in_order())
    return list(range(n))


def generate_yaml(
    root: str | Path,
    class_names: list[str] | None = None,
    num_keypoints: int | None = None,
) -> dict[str, Any]:
    """
    Auto-generate a data.yaml for a dataset root.
    Detects class count from existing label files if class_names not provided.

    `num_keypoints` is authoritative when given (0 = a genuinely keypoint-free
    dataset → `kpt_shape: [0, 3]`, empty keypoint_names). When None, the count is
    inferred from label files, falling back to the full skeleton (legacy behavior).
    """
    from profannotate.config.skeleton import get_active_schema

    root = Path(root).resolve()
    data = dict(_DEFAULT_TEMPLATE)
    if _is_project(root):
        del data["path"]  # committed in a project: no machine-specific path
    else:
        data["path"] = str(root)

    if class_names:
        data["nc"] = len(class_names)
        data["names"] = class_names
    else:
        detected = _detect_classes(root)
        data["nc"] = max(1, len(detected))
        data["names"] = detected if detected else ["object"]

    default_names = get_active_schema().names_in_order()
    kpt_names: list[str] | None
    if num_keypoints is not None:
        # Caller knows the dataset's modalities — honor it exactly, incl. 0.
        if num_keypoints == 0:
            kpt_names = []
        elif num_keypoints <= len(default_names):
            kpt_names = default_names[:num_keypoints]
        else:
            kpt_names = [f"kpt_{i}" for i in range(num_keypoints)]
    else:
        count, confident = resolve_keypoint_count(root)
        if confident:
            # Recoverable from labels (pure pose N, or 0 for a detection dataset).
            kpt_names = (
                default_names[:count]
                if count <= len(default_names)
                else [f"kpt_{i}" for i in range(count)]
            )
        else:
            # Ambiguous (masks present, N unrecoverable) — leave kpt config OUT so
            # the loader can ask the annotator once and persist the answer.
            kpt_names = None

    if kpt_names is not None:
        data["kpt_shape"] = [len(kpt_names), 3]
        data["keypoint_names"] = kpt_names

    save_yaml(root, data)
    logger.info(
        "Generated data.yaml at %s with %d classes, %s keypoints",
        root,
        data["nc"],
        len(kpt_names) if kpt_names is not None else "unresolved (will prompt)",
    )
    return data


def _detect_num_keypoints(root: Path) -> int | None:
    """
    Scan label files for pose-only lines (class + 4 bbox + 3·N kpts) and return N
    if it's consistent across files. Returns None if no pose-only line is found
    or the inferred counts disagree.
    """
    from profannotate.config.constants import YOLO_LABEL_EXT, YOLO_LABELS_SUBDIR

    lbl_dir = root / YOLO_LABELS_SUBDIR
    if not lbl_dir.exists():
        return None

    candidates: set[int] = set()
    for lbl in lbl_dir.rglob(f"*{YOLO_LABEL_EXT}"):
        try:
            with lbl.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    parts = line.strip().split()
                    n = len(parts) - 1  # drop class_id
                    if n <= 4:
                        continue
                    rest = n - 4
                    if rest % 3 == 0 and rest > 0:
                        candidates.add(rest // 3)
                        if len(candidates) > 1:
                            return None
        except OSError:
            continue
    return next(iter(candidates), None) if len(candidates) == 1 else None


def resolve_keypoint_count(root: str | Path, sample_limit: int = 5000) -> tuple[int | None, bool]:
    """Resolve a dataset's keypoint count from its label geometry.

    Returns ``(count, confident)``:
      * A pure-pose / detection dataset is recoverable — every content line is
        ``class + 4 bbox`` (F==4) or ``class + 4 + 3N`` (a single N), so the
        residual ``F-4`` values are all multiples of 3 sharing one nonzero value.
        → ``(0, True)`` for all-bbox, ``(N, True)`` for pure pose.
      * Anything with masks present (varied even-offset field counts) makes N
        mathematically unrecoverable — ``class bbox <3N kpts> <2S seg>`` and a
        keypoint-free ``class bbox <2S seg>`` are indistinguishable by count.
        → ``(None, False)`` — the caller must ask the annotator.

    Sample-capped so it stays fast on million-image datasets.
    """
    from profannotate.config.constants import YOLO_LABEL_EXT, YOLO_LABELS_SUBDIR

    root = Path(root)
    lbl_dir = root / YOLO_LABELS_SUBDIR
    if not lbl_dir.exists():
        return (None, False)

    seen_content = False
    residuals: set[int] = set()
    scanned = 0
    for lbl in lbl_dir.rglob(f"*{YOLO_LABEL_EXT}"):
        if scanned >= sample_limit:
            break
        try:
            with lbl.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) < 2:
                        continue
                    scanned += 1
                    seen_content = True
                    f = len(parts) - 1  # fields after class_id
                    if f > 4:
                        residuals.add(f - 4)
                    if scanned >= sample_limit:
                        break
        except OSError:
            continue

    if not seen_content:
        return (None, False)  # nothing to go on — ask
    if not residuals:
        return (0, True)  # every line is bbox-only → detection dataset
    # Pure pose: all residuals are the same positive multiple of 3.
    if len(residuals) == 1:
        (r,) = tuple(residuals)
        if r > 0 and r % 3 == 0:
            return (r // 3, True)
    # Masks present (varied/non-pose residuals) — N is not recoverable from counts.
    return (None, False)


def _detect_classes(root: Path) -> list[str]:
    """Scan label files to find unique class IDs, return generic names."""
    from profannotate.config.constants import YOLO_LABEL_EXT, YOLO_LABELS_SUBDIR

    ids: set[int] = set()
    lbl_dir = root / YOLO_LABELS_SUBDIR
    if not lbl_dir.exists():
        return []

    for lbl in lbl_dir.rglob(f"*{YOLO_LABEL_EXT}"):
        try:
            with lbl.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if parts:
                        try:
                            ids.add(int(parts[0]))
                        except ValueError:
                            pass
        except OSError:
            pass

    # YOLO class ids index into `names`, so the list must be dense 0..max_id —
    # ids {0, 2} need 3 names (nc=3), otherwise class 2 is out of range at train time.
    if not ids:
        return []
    return [f"class_{i}" for i in range(max(ids) + 1)]
