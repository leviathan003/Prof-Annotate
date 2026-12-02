"""
profannotate/ui/dialogs/dataset_wizard.py
Multi-step dataset creation wizard — single or multi-source.

Worker performance: `_DatasetWorker` uses `os.walk` (cheaper than `rglob`),
a dict-based stem-dedup (O(N) not O(N²)), and a small thread pool for the
many `shutil.copy2` calls. On a 5k-image multi-source build this cut wall
time roughly in half on commodity SSDs.
"""

from __future__ import annotations

import copy
import logging
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from profannotate.config.skeleton import get_active_schema
from profannotate.core.annotation.models import Modality
from profannotate.ui.dialogs.modality_prompt import modality_checkbox
from profannotate.ui.dialogs.prof_dialog import ProfDialog

logger = logging.getLogger(__name__)

# ── Source analysis ───────────────────────────────────────────────────────────


def _analyze_source(path: Path) -> dict:
    from profannotate.config.constants import (
        YOLO_IMAGE_EXTS,
        YOLO_IMAGES_SUBDIR,
        YOLO_LABEL_EXT,
        YOLO_LABELS_SUBDIR,
        YOLO_TRAIN_DIR,
        YOLO_VAL_DIR,
    )

    images_dir = path / YOLO_IMAGES_SUBDIR
    labels_dir = path / YOLO_LABELS_SUBDIR
    is_structured = images_dir.is_dir() and (
        (images_dir / YOLO_TRAIN_DIR).is_dir() or (images_dir / YOLO_VAL_DIR).is_dir()
    )

    image_count = 0
    label_count = 0
    label_scan_root = labels_dir if labels_dir.is_dir() else path
    # Single os.walk per scope. `Path.rglob` is several times slower than
    # walk+filename because it allocates Path objects and stats each entry.
    for dirpath, _, filenames in os.walk(path):
        for fn in filenames:
            dot = fn.rfind(".")
            if dot < 0:
                continue
            ext = fn[dot:].lower()
            if ext in YOLO_IMAGE_EXTS:
                image_count += 1
    for dirpath, _, filenames in os.walk(label_scan_root):
        for fn in filenames:
            if fn.endswith(YOLO_LABEL_EXT):
                label_count += 1

    return {
        "path": path,
        "name": path.name,
        "is_structured": is_structured,
        "has_labels": label_count > 0,
        "image_count": image_count,
        "label_count": label_count,
    }


def _make_dest_name(sources: list[Path]) -> str:
    names = "_".join(s.name for s in sources)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{names}_{ts}"


def _reindex_keypoints_for_selection(
    annotations: list,
    selected_kpt_names: list[str],
) -> list:
    """Filter/reindex full-schema model output to only the selected subset.

    When the subset is smaller than the model's full keypoint set, the bbox is
    tightened to wrap the surviving keypoints — but only for instances WITHOUT a
    segmentation mask (a face-sized box around a full-body mask would be
    inconsistent, so the original box is kept there).
    """
    from profannotate.config.constants import KEYPOINT_BBOX_PADDING
    from profannotate.config.skeleton import get_active_schema
    from profannotate.core.annotation.models import BBox

    from profannotate.config.skeleton import MODEL_NAME_ALIASES

    schema = get_active_schema()
    name_to_orig: dict[str, int] = {v: k for k, v in schema.keypoint_names.items()}
    # One slot per selected name, in order. A name the model doesn't know
    # stays as an absent keypoint IN PLACE: dropping it shifted every later
    # keypoint (and a mask's points) into the wrong fields of the label line.
    orig_indices: list[int | None] = [
        name_to_orig.get(n, name_to_orig.get(MODEL_NAME_ALIASES.get(n, ""))) for n in selected_kpt_names
    ]
    is_subset = len(orig_indices) < schema.count

    skipped_masked = 0
    result = []
    for ann in annotations:
        new = copy.deepcopy(ann)
        if new.keypoints:
            new.keypoints = [
                new.keypoints[i] if i is not None and i < len(new.keypoints) else None
                for i in orig_indices
            ]
            if is_subset:
                if new.mask is not None:
                    skipped_masked += 1
                else:
                    tightened = BBox.from_keypoints(new.keypoints, padding=KEYPOINT_BBOX_PADDING)
                    if tightened is not None:
                        new.bbox = tightened
        result.append(new)

    if skipped_masked:
        logger.info(
            "Kept original bbox for %d masked instance(s); subset bbox-tighten "
            "only applies to mask-free annotations.",
            skipped_masked,
        )
    return result


# ── Worker ────────────────────────────────────────────────────────────────────


class _DatasetWorker(QObject):
    log_line = Signal(str, str)
    finished = Signal(bool, str)

    def __init__(
        self,
        sources: list[Path],
        source_infos: list[dict],
        label_decisions: dict,
        output_parent: Path,
        train_ratio: float,
        auto_annotate: bool,
        modalities: set,
        selected_kpt_names: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._sources = sources
        self._source_infos = source_infos
        self._label_decisions = label_decisions
        self._output_parent = output_parent
        self._train_ratio = train_ratio
        self._auto_annotate = auto_annotate
        self._modalities = modalities
        self._selected_kpt_names = selected_kpt_names  # None = all 19

    def run(self) -> None:
        try:
            self._execute()
        except Exception as exc:
            self.finished.emit(False, str(exc))

    def _execute(self) -> None:
        from profannotate.config.constants import (
            YOLO_IMAGE_EXTS,
            YOLO_IMAGES_SUBDIR,
            YOLO_LABEL_EXT,
            YOLO_LABELS_SUBDIR,
            YOLO_TRAIN_DIR,
            YOLO_VAL_DIR,
        )
        from profannotate.core.dataset.yaml_handler import generate_yaml, load_yaml, save_yaml

        dest_name = _make_dest_name(self._sources)
        dest = self._output_parent / dest_name

        self.log_line.emit("Analysing source dataset(s)...", "active")

        pairs: list[tuple[Path, Optional[Path]]] = []
        for info in self._source_infos:
            src = info["path"]
            keep = self._label_decisions.get(str(src), True)
            # os.walk + filename filter — cheaper than `src.rglob('*')`
            # which allocates Path objects and stats every entry.
            for dirpath, _, filenames in os.walk(src):
                for fn in filenames:
                    dot = fn.rfind(".")
                    if dot < 0 or fn[dot:].lower() not in YOLO_IMAGE_EXTS:
                        continue
                    img = Path(dirpath) / fn
                    lbl = None
                    if keep:
                        lbl = self._find_label(img, src)
                        if lbl is not None:
                            try:
                                if not lbl.is_file():
                                    lbl = None
                            except OSError:
                                lbl = None
                    pairs.append((img, lbl))

        if not pairs:
            raise ValueError("No images found in the selected source(s).")

        self.log_line.emit(
            f"Found {len(pairs)} image(s) across {len(self._sources)} source(s) — shuffling...",
            "done",
        )
        self.log_line.emit("Splitting into train / val...", "active")

        rng = random.Random()
        rng.shuffle(pairs)
        split_idx = max(1, int(len(pairs) * self._train_ratio))
        splits = {
            YOLO_TRAIN_DIR: pairs[:split_idx],
            YOLO_VAL_DIR: pairs[split_idx:],
        }

        # O(N) stem dedup — base-stem → next-counter dict. Replaces the
        # `while stem in seen` inner loop that could go O(N²) on heavy
        # collisions (e.g. many sources naming images `frame_00001.jpg`).
        used_stems: set[str] = set()
        stem_counter: dict[str, int] = {}

        def _unique_stem(initial: str, parent_name: str) -> str:
            if initial not in used_stems:
                used_stems.add(initial)
                return initial
            # First fallback: prefix with parent dir name.
            with_parent = f"{parent_name}_{initial}"
            if with_parent not in used_stems:
                used_stems.add(with_parent)
                return with_parent
            base = with_parent
            n = stem_counter.get(base, 0)
            while True:
                n += 1
                candidate = f"{base}_{n}"
                if candidate not in used_stems:
                    stem_counter[base] = n
                    used_stems.add(candidate)
                    return candidate

        # Collect copy tasks for the worker pool (I/O bound — threads are fine).
        copy_tasks: list[tuple[Path, Path]] = []
        for split_name, split_pairs in splits.items():
            img_out = dest / YOLO_IMAGES_SUBDIR / split_name
            lbl_out = dest / YOLO_LABELS_SUBDIR / split_name
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            for img_path, lbl_path in split_pairs:
                stem = _unique_stem(img_path.stem, img_path.parent.name)
                copy_tasks.append((img_path, img_out / (stem + img_path.suffix)))
                if lbl_path is not None:
                    copy_tasks.append((lbl_path, lbl_out / (stem + YOLO_LABEL_EXT)))

        # Parallel I/O via a small thread pool. shutil.copy2 releases the GIL
        # inside its internal `sendfile`/`read`/`write` syscalls, so 2-4
        # workers reliably overlap reads on a busy disk. We cap by CPU count
        # so tablets don't thrash.
        workers = max(1, min(4, (os.cpu_count() or 2)))

        def _copy(pair: tuple[Path, Path]) -> None:
            shutil.copy2(pair[0], pair[1])

        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Consume the iterator to surface exceptions; map preserves order.
            for _ in pool.map(_copy, copy_tasks):
                pass

        self.log_line.emit("Train / val split complete...", "done")

        if self._auto_annotate and self._modalities:
            self.log_line.emit("Running auto-annotation...", "active")
            self._run_auto_annotate(dest)
            self.log_line.emit("Auto-annotation complete...", "done")

        self.log_line.emit("Generating data.yaml and finalising...", "active")
        if Modality.KEYPOINTS not in self._modalities:
            # Keypoint-free dataset (bbox-only / bbox+seg) — declare it honestly as
            # num_keypoints=0 so its labels never get phantom keypoint padding.
            generate_yaml(dest, num_keypoints=0)
        else:
            generate_yaml(dest)
            # Preserve the exact selected keypoint subset (names, not just count).
            if self._selected_kpt_names is not None:
                data = load_yaml(dest)
                data["kpt_shape"] = [len(self._selected_kpt_names), 3]
                data["keypoint_names"] = self._selected_kpt_names
                save_yaml(dest, data)

        self.log_line.emit("All done. Dataset is clean and ready to load, Annotator.", "done")
        self.finished.emit(True, str(dest))

    def _find_label(self, img: Path, src: Path) -> Optional[Path]:
        from profannotate.config.constants import (
            YOLO_IMAGES_SUBDIR,
            YOLO_LABEL_EXT,
            YOLO_LABELS_SUBDIR,
        )

        try:
            parts = list(img.relative_to(src).parts)
            for i, p in enumerate(parts):
                if p.lower() == YOLO_IMAGES_SUBDIR:
                    parts[i] = YOLO_LABELS_SUBDIR
                    return (src / Path(*parts)).with_suffix(YOLO_LABEL_EXT)
        except Exception:
            pass
        return img.with_suffix(".txt")

    def _run_auto_annotate(self, dest: Path) -> None:
        from profannotate.core.annotation.writer import (
            materialize_empty_labels,
        )
        from profannotate.core.inference.engine import shared_engine

        # Guarantee the labels tree + an empty .txt per image up front.
        materialize_empty_labels(dest)

        # The model and threads from the settings; a mid-batch failure
        # unloads the session (it must not stay resident).
        with shared_engine() as engine:
            self._annotate_loop(engine, dest)

    def _annotate_loop(self, engine, dest: Path) -> None:
        from profannotate.core.annotation.models import ImageAnnotations, Modality
        from profannotate.core.annotation.writer import (
            dataset_num_keypoints,
            label_path_for_image,
            write_label_file,
        )
        from profannotate.core.inference.filter import filter_by_modality
        from profannotate.core.inference.postprocess import postprocess
        from profannotate.utils.image import load_image_rgb

        from profannotate.config.constants import YOLO_IMAGE_EXTS

        for img_path in dest.rglob("*"):
            if img_path.suffix.lower() not in YOLO_IMAGE_EXTS:
                continue
            lbl_path = label_path_for_image(dest, img_path)
            if lbl_path.exists() and lbl_path.stat().st_size > 0:
                continue
            # max_side=1280: model input is 640 — draft decode costs zero
            # accuracy. Dims MUST come from the decoded array so postprocess
            # letterbox math matches what _preprocess actually resized.
            rgb = load_image_rgb(img_path, max_side=1280)
            if rgb is None:
                continue
            h, w = rgb.shape[:2]
            raw = engine.run(rgb)
            anns = postprocess(raw, w, h, with_masks=Modality.SEGMENTATION in self._modalities)
            filtered = filter_by_modality(anns, self._modalities)

            # Reindex keypoints to the selected subset if applicable
            if self._selected_kpt_names is not None and Modality.KEYPOINTS in self._modalities:
                filtered = _reindex_keypoints_for_selection(filtered, self._selected_kpt_names)

            img_ann = ImageAnnotations(
                image_path=str(img_path),
                label_path=str(lbl_path),
                instances=filtered,
            )
            write_label_file(
                img_ann, dataset_num_keypoints(self._modalities, self._selected_kpt_names)
            )


# ── Base page ─────────────────────────────────────────────────────────────────


class _Page(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("overlay_dialog")
        from profannotate.ui.dialogs._prof_layout import screen_aware_size

        chosen_w = screen_aware_size(self, preferred_w=620, min_w=380)
        self.setMinimumWidth(chosen_w)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(32, 28, 32, 28)
        self._layout.setSpacing(16)

    def _title(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("dialog_title")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return lbl

    def _body(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("dialog_body")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setWordWrap(True)
        return lbl

    def _btn_row(self, *buttons: QPushButton) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(20)
        for b in buttons:
            row.addWidget(b)
        return row


# ── Label handling page ───────────────────────────────────────────────────────


class _LabelHandlingPage(_Page):
    proceeded = Signal(object)  # dict; Signal(dict) drops non-str keys
    cancelled = Signal()

    def __init__(self, source_infos: list[dict]) -> None:
        super().__init__()
        self._infos = source_infos
        self._checks: dict[str, QCheckBox] = {}
        self._build()

    def _build(self) -> None:
        self._layout.addWidget(self._title("Label Handling, Annotator"))

        any_labels = any(i["has_labels"] for i in self._infos)
        all_labeled = all(i["has_labels"] for i in self._infos)

        if not any_labels:
            summary = (
                "None of the selected sources carry annotation files — "
                "all will contribute images only."
            )
        elif any_labels and not all_labeled:
            summary = (
                "A mixed situation — some sources carry annotations, some do not.\n\n"
                "Decide below which labels to carry into the merged dataset."
            )
        else:
            summary = (
                "All sources carry annotations. Decide which labels to keep — "
                "deselecting discards annotations while still including images."
            )
        self._layout.addWidget(self._body(summary))

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedHeight(min(40 + 58 * len(self._infos), 240))
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        inner = QWidget()
        inner_layout = QVBoxLayout(inner)
        inner_layout.setSpacing(10)

        for info in self._infos:
            key = str(info["path"])
            has_lbl = info["has_labels"]
            row_widget = QWidget()
            row = QHBoxLayout(row_widget)
            row.setContentsMargins(0, 0, 0, 0)
            cb = QCheckBox(f"  {info['name']}")
            cb.setChecked(has_lbl)
            cb.setEnabled(has_lbl)
            parts = [f"{info['image_count']} images"]
            if has_lbl:
                parts += [
                    f"{info['label_count']} labels",
                    "structured" if info["is_structured"] else "flat",
                ]
            else:
                parts.append("no labels")
            detail = QLabel("  ·  ".join(parts))
            detail.setObjectName("dimmed")
            row.addWidget(cb)
            row.addStretch()
            row.addWidget(detail)
            inner_layout.addWidget(row_widget)
            self._checks[key] = cb

        scroll.setWidget(inner)
        self._layout.addWidget(scroll)

        ok = QPushButton("> Proceed with these choices")
        ok.setObjectName("primary_button")
        ok.clicked.connect(self._on_ok)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.cancelled)
        self._layout.addLayout(self._btn_row(ok, cancel))

    def _on_ok(self) -> None:
        self.proceeded.emit({k: cb.isChecked() for k, cb in self._checks.items()})


# ── Auto / manual page ────────────────────────────────────────────────────────


class _AutoManualPage(_Page):
    auto_chosen = Signal()
    manual_chosen = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._layout.addWidget(self._title("How Shall We Proceed?"))
        self._layout.addWidget(
            self._body(
                "The auto-annotator can handle the laborious groundwork, Annotator, "
                "leaving you to review and refine.\n\n"
                "Note that the current model is optimised for human subjects only. "
                "Already-labelled images will not be overwritten.\n\n"
                "Which path shall we take?"
            )
        )
        auto_btn = QPushButton("> Auto-annotate for me")
        auto_btn.setObjectName("primary_button")
        auto_btn.clicked.connect(self.auto_chosen)
        manual_btn = QPushButton("I will annotate manually")
        manual_btn.clicked.connect(self.manual_chosen)
        self._layout.addLayout(self._btn_row(auto_btn, manual_btn))


# ── Modality page ─────────────────────────────────────────────────────────────


class _ModalityPage(_Page):
    proceeded = Signal(set)
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._layout.addWidget(self._title("Select Your Modalities"))
        self._layout.addWidget(
            self._body(
                "Which annotation modalities shall this dataset include, Annotator?\n\n"
                "A bounding box anchors every annotation, so it is always included. "
                "Choose keypoints, a segmentation mask, or both to go with it."
            )
        )
        self._checks: dict[Modality, QCheckBox] = {}
        specs = [
            # BBox is compulsory — keypoints and masks only ever exist alongside a
            # box, so it is checked and locked (cannot be unselected). Each takes
            # its overlay colour from the stylesheet (QCheckBox#modality_check).
            (Modality.BBOX, "> Bounding Box (required)", True),
            (Modality.KEYPOINTS, "> Keypoints", False),
            (Modality.SEGMENTATION, "> Segmentation Mask", False),
        ]
        for mod, label, locked in specs:
            cb = modality_checkbox(mod, label, locked)
            if locked:
                cb.setToolTip("A bounding box is required for every dataset.")
            self._layout.addWidget(cb)
            self._checks[mod] = cb

        self._err = QLabel("")
        self._err.setObjectName("accent_red")
        self._err.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(self._err)

        ok = QPushButton("> Proceed with these modalities")
        ok.setObjectName("primary_button")
        ok.clicked.connect(self._on_ok)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.cancelled)
        self._layout.addLayout(self._btn_row(ok, cancel))

    def _on_ok(self) -> None:
        selected = {m for m, cb in self._checks.items() if cb.isChecked()}
        selected.add(Modality.BBOX)  # compulsory — never omit it
        self._err.setText("")
        self.proceeded.emit(selected)


# ── Keypoint selection page ───────────────────────────────────────────────────


class _KptSelectionPage(_Page):
    proceeded = Signal(object)  # list[str] | None  (None = use all)
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._layout.addWidget(self._title("Select Keypoints to Annotate"))
        self._layout.addWidget(
            self._body(
                "Click the keypoints you'll annotate on the diagram, Annotator "
                "(or use the presets). The diagram shows which keypoints you've "
                "picked and where they sit on the body. The choice is recorded in "
                "data.yaml and drives the drawing sequence and skeleton connections."
            )
        )

        from profannotate.ui.widgets.kpt_selection_panel import KeypointSelectionPanel

        self._panel = KeypointSelectionPanel(preselected=None)
        # Re-emit the panel's flow signals as this page's existing contract.
        self._panel.proceeded.connect(self.proceeded)
        self._panel.cancelled.connect(self.cancelled)
        self._layout.addWidget(self._panel)


# ── Split page ────────────────────────────────────────────────────────────────


class _SplitPage(_Page):
    proceeded = Signal(float)
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__()
        from PySide6.QtGui import QIntValidator

        self._layout.addWidget(self._title("Define the Train / Val Split"))
        self._layout.addWidget(
            self._body(
                "Enter your desired train/val distribution, Annotator.\n"
                "An 80/20 split is a solid starting point for most datasets."
            )
        )

        row = QHBoxLayout()
        train_col = QVBoxLayout()
        train_col.addWidget(QLabel("> Train %:"))
        self._train = QLineEdit("80")
        self._train.setValidator(QIntValidator(1, 99))
        self._train.setFixedWidth(60)
        self._train.textChanged.connect(self._sync)
        train_col.addWidget(self._train)
        row.addLayout(train_col)

        val_col = QVBoxLayout()
        val_col.addWidget(QLabel("Val %:"))
        self._val = QLineEdit("20")
        self._val.setReadOnly(True)
        self._val.setFixedWidth(60)
        val_col.addWidget(self._val)
        row.addLayout(val_col)

        self._layout.addLayout(row)

        self._err = QLabel("")
        self._err.setObjectName("accent_red")
        self._err.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(self._err)

        ok = QPushButton("> Proceed")
        ok.setObjectName("primary_button")
        ok.clicked.connect(self._ok)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.cancelled)
        self._layout.addLayout(self._btn_row(ok, cancel))

    def _sync(self, t: str) -> None:
        try:
            self._val.setText(str(100 - int(t)))
        except ValueError:
            self._val.setText("")

    def _ok(self) -> None:
        try:
            v = int(self._train.text())
            assert 1 <= v <= 99
            self.proceeded.emit(v / 100.0)
        except (ValueError, AssertionError):
            self._err.setText("Please enter a value between 1 and 99, Annotator.")


# ── Confirm page ──────────────────────────────────────────────────────────────


class _ConfirmPage(_Page):
    confirmed = Signal()
    cancelled = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._layout.addWidget(self._title("Review Before We Proceed"))
        self._body_lbl = self._body("Please review the details below, Annotator.")
        self._layout.addWidget(self._body_lbl)

        ok = QPushButton("> Confirm — proceed")
        ok.setObjectName("primary_button")
        ok.clicked.connect(self.confirmed)
        cancel = QPushButton("No, let me reconsider")
        cancel.clicked.connect(self.cancelled)
        self._layout.addLayout(self._btn_row(ok, cancel))

    def set_details(self, details: str) -> None:
        self._body_lbl.setText(details)


# ── Execution page ────────────────────────────────────────────────────────────


class _ExecutionPage(_Page):
    def __init__(self) -> None:
        super().__init__()
        self._layout.addWidget(self._title("Executing, Annotator — Patience."))
        self._layout.addWidget(
            self._body(
                "Commands received. The pipeline is underway.\n"
                "This may take a few moments. Perhaps some tea?"
            )
        )
        log_frame = QFrame()
        log_frame.setObjectName("exec_log_frame")
        log_layout = QVBoxLayout(log_frame)
        log_layout.setContentsMargins(12, 8, 12, 8)
        log_layout.setSpacing(3)
        self._layout.addWidget(log_frame)
        self._log_layout = log_layout
        self._log_labels: list[QLabel] = []

    def add_log(self, message: str, state: str = "active") -> QLabel:
        lbl = QLabel(message)
        lbl.setObjectName("exec_log_line")
        lbl.setProperty("state", state)
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)
        self._log_layout.addWidget(lbl)
        self._log_labels.append(lbl)
        return lbl

    def update_log(self, lbl: QLabel, state: str) -> None:
        lbl.setProperty("state", state)
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)


# ── Main wizard ───────────────────────────────────────────────────────────────


class DatasetWizard(ProfDialog):
    dataset_ready = Signal(str)

    _PAGE_LABELS = 0
    _PAGE_MOD = 1  # modality selection — always the first real choice
    _PAGE_KPT = 2  # keypoint selection — only when Keypoints is among the modalities
    _PAGE_AUTO = 3
    _PAGE_SPLIT = 4
    _PAGE_CONFIRM = 5
    _PAGE_EXEC = 6

    def __init__(self, sources: list[Path], output_parent: Path, parent=None) -> None:
        # Each page draws its own scroll frame, so the dialog's is off.
        super().__init__(parent, portrait=False, margins=(0, 0, 0, 0), framed=False)
        self.setMinimumWidth(640)

        self._sources = sources
        self._output_parent = output_parent
        self._source_infos: list[dict] = [_analyze_source(s) for s in sources]

        self._label_decisions: dict[str, bool] = {
            str(i["path"]): i["has_labels"] for i in self._source_infos
        }
        self._train_ratio = 0.8
        self._auto_annotate = False
        self._modalities: set[Modality] = set()
        self._selected_kpt_names: list[str] | None = None
        self._thread: Optional[QThread] = None

        self._stack = QStackedWidget()
        self.body.addWidget(self._stack, alignment=Qt.AlignmentFlag.AlignCenter)

        multi = len(sources) > 1
        any_labels = any(i["has_labels"] for i in self._source_infos)
        self._show_label_page = multi and any_labels

        if self._show_label_page:
            self._label_page = _LabelHandlingPage(self._source_infos)
            self._label_page.proceeded.connect(self._on_label_decisions)
            self._label_page.cancelled.connect(self.reject)
        else:
            self._label_page = _Page()

        self._auto_page = _AutoManualPage()
        self._modality_page = _ModalityPage()
        self._kpt_page = _KptSelectionPage()
        self._split_page = _SplitPage()
        self._confirm_page = _ConfirmPage()
        self._exec_page = _ExecutionPage()

        # Order MUST match the _PAGE_* indices above
        for page in (
            self._label_page,
            self._modality_page,
            self._kpt_page,
            self._auto_page,
            self._split_page,
            self._confirm_page,
            self._exec_page,
        ):
            self._stack.addWidget(page)

        self._auto_page.auto_chosen.connect(self._on_auto)
        self._auto_page.manual_chosen.connect(self._on_manual)
        self._modality_page.proceeded.connect(self._on_modalities)
        self._modality_page.cancelled.connect(self.reject)
        self._kpt_page.proceeded.connect(self._on_kpt_selection)
        self._kpt_page.cancelled.connect(self.reject)
        self._split_page.proceeded.connect(self._on_split)
        self._split_page.cancelled.connect(self.reject)
        self._confirm_page.confirmed.connect(self._start_execution)
        self._confirm_page.cancelled.connect(self.reject)

        start = self._PAGE_LABELS if self._show_label_page else self._PAGE_MOD
        self._goto(start)

    def _goto(self, idx: int) -> None:
        """Show page `idx` with the dialog sized to it (a stack is otherwise
        as tall as its tallest page: short pages floated in empty space)."""
        self._stack.setCurrentIndex(idx)
        page = self._stack.widget(idx)
        page.adjustSize()
        self._stack.setFixedHeight(max(page.sizeHint().height(), page.minimumSizeHint().height()))
        self.adjustSize()

    def _on_label_decisions(self, decisions: dict) -> None:
        self._label_decisions = decisions
        self._goto(self._PAGE_MOD)

    def _on_modalities(self, mods: set) -> None:
        self._modalities = mods
        # Keypoint selection is only relevant when Keypoints is a chosen modality.
        if Modality.KEYPOINTS in mods:
            self._goto(self._PAGE_KPT)
        else:
            self._selected_kpt_names = None
            self._goto(self._PAGE_AUTO)

    def _on_kpt_selection(self, names) -> None:
        # names is list[str] or None (None = all keypoints)
        self._selected_kpt_names = names
        self._goto(self._PAGE_AUTO)

    def _on_auto(self) -> None:
        self._auto_annotate = True
        self._goto(self._PAGE_SPLIT)

    def _on_manual(self) -> None:
        self._auto_annotate = False
        # Keep the chosen modalities — they drive the confirm summary and the
        # keypoint gating. The worker simply ignores them in manual mode.
        self._goto(self._PAGE_SPLIT)

    def _on_split(self, ratio: float) -> None:
        self._train_ratio = ratio

        keeping = [
            info["name"]
            for info in self._source_infos
            if self._label_decisions.get(str(info["path"]), False)
        ]
        discarding = [
            info["name"]
            for info in self._source_infos
            if not self._label_decisions.get(str(info["path"]), False)
        ]

        lines = [
            f"Source(s): {', '.join(s.name for s in self._sources)}",
            f"Auto-annotation: {'enabled' if self._auto_annotate else 'disabled'}",
        ]
        if self._modalities:
            lines.append(f"Modalities: {', '.join(m.name for m in self._modalities)}")

        if Modality.KEYPOINTS in self._modalities:
            if self._selected_kpt_names is None:
                lines.append(f"Keypoints: all {get_active_schema().count}")
            else:
                preview = ", ".join(self._selected_kpt_names[:6])
                suffix = (
                    f", +{len(self._selected_kpt_names) - 6} more"
                    if len(self._selected_kpt_names) > 6
                    else ""
                )
                lines.append(
                    f"Keypoints: {len(self._selected_kpt_names)} selected ({preview}{suffix})"
                )

        if keeping:
            lines.append(f"Labels kept from: {', '.join(keeping)}")
        if discarding:
            lines.append(f"Labels discarded from: {', '.join(discarding)}")
        lines.append(
            f"Train / Val split: "
            f"{int(self._train_ratio * 100)} / {int((1 - self._train_ratio) * 100)}"
        )
        lines.append(f"Output: {' + '.join(s.name for s in self._sources)}_<timestamp>")

        self._confirm_page.set_details("\n".join(lines))
        self._goto(self._PAGE_CONFIRM)

    def _start_execution(self) -> None:
        from profannotate.ui.workers import start_worker

        self._goto(self._PAGE_EXEC)
        self._worker = _DatasetWorker(
            sources=self._sources,
            source_infos=self._source_infos,
            label_decisions=self._label_decisions,
            output_parent=self._output_parent,
            train_ratio=self._train_ratio,
            auto_annotate=self._auto_annotate,
            modalities=self._modalities,
            selected_kpt_names=self._selected_kpt_names,
        )
        self._worker.log_line.connect(self._on_log)
        self._worker.finished.connect(self._on_finished)
        self._log_labels: dict[str, QLabel] = {}
        self._thread = start_worker(self._worker)

    def _on_log(self, message: str, state: str) -> None:
        if message not in self._log_labels:
            lbl = self._exec_page.add_log(message, state)
            self._log_labels[message] = lbl
        else:
            self._exec_page.update_log(self._log_labels[message], state)

    def _busy(self) -> bool:
        thread = self._thread
        try:
            return thread is not None and thread.isRunning()
        except RuntimeError:  # C++ object already deleted via deleteLater
            return False

    def reject(self) -> None:  # noqa: D401
        # Esc during the build would look like a cancel but leave the worker
        # copying files and running inference — and destroying the dialog with
        # a live QThread hard-aborts the process mid-write.
        if self._busy() and not getattr(self, "_exec_done", False):
            return
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: D401
        if self._busy() and not getattr(self, "_exec_done", False):
            event.ignore()
            return
        super().closeEvent(event)

    def _on_finished(self, success: bool, result: str) -> None:
        # The thread's quit is queued behind this slot — let accept/reject
        # through even though isRunning() is still momentarily true.
        self._exec_done = True
        if success:
            self.dataset_ready.emit(result)
            self.accept()
        else:
            from profannotate.ui.dialogs.error_dialog import ErrorDialog

            ErrorDialog(f"The pipeline encountered an error, Annotator:\n\n{result}", self).exec()
            self.reject()
