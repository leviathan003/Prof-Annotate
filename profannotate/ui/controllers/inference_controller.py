"""
profannotate/ui/controllers/inference_controller.py
Auto-annotation with the ONNX model, always off the GUI thread:

- one image (Ctrl+Shift+A / Ctrl+Y): the result is shown as a diff on the
  canvas, which the annotator accepts (Enter) or rejects (Esc);
- the whole dataset (offered when a dataset has no labels): every image is
  labelled and the dataset is then reloaded.

The model, its thread count and the session lifecycle come from
`core.inference.engine.make_engine` (settings: Model, Performance).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject

from profannotate.config.constants import YOLO_IMAGE_EXTS
from profannotate.core.annotation.models import Modality

if TYPE_CHECKING:
    from profannotate.ui.main_window import MainWindow
    from profannotate.ui.workers import FnWorker


def annotate_one(entry, modalities: set, active_kpt_names: list[str] | None):
    """Worker: auto-annotations for one image, filtered to `modalities`."""
    from profannotate.core.inference.engine import make_engine
    from profannotate.core.inference.filter import filter_by_modality
    from profannotate.core.inference.postprocess import postprocess
    from profannotate.ui.dialogs.dataset_wizard import _reindex_keypoints_for_selection
    from profannotate.utils.image import load_image_rgb

    # max_side=1280: the model input is 640, so draft-decoding large JPEGs
    # costs zero accuracy and saves seconds on weak CPUs. Dims MUST come from
    # the decoded array — postprocess letterbox math has to match what
    # _preprocess actually resized.
    rgb = load_image_rgb(entry.image_path, max_side=1280)
    if rgb is None:
        raise RuntimeError("Could not load image, Annotator.")
    h, w = rgb.shape[:2]
    engine = make_engine()
    engine.load()
    try:
        filtered = filter_by_modality(postprocess(engine.run(rgb), w, h), modalities)
    finally:
        # An inference failure must not leave the ONNX session (and its
        # memory) resident — same leak class as commit 41279e5.
        engine.unload()
    if active_kpt_names:
        filtered = _reindex_keypoints_for_selection(filtered, active_kpt_names)
    return filtered


def annotate_dataset(
    worker: "FnWorker", root: Path, modalities: set, active_kpt_names: list[str] | None
) -> None:
    """Worker: label every image under `root`; reports ("status", text) and
    ("image", name). Stops between images when asked."""
    from profannotate.core.annotation.models import ImageAnnotations
    from profannotate.core.annotation.writer import (
        dataset_num_keypoints,
        label_path_for_image,
        materialize_empty_labels,
        write_label_file,
    )
    from profannotate.core.dataset.yaml_handler import generate_yaml
    from profannotate.core.inference.engine import make_engine
    from profannotate.core.inference.filter import filter_by_modality
    from profannotate.core.inference.postprocess import postprocess
    from profannotate.ui.dialogs.dataset_wizard import _reindex_keypoints_for_selection
    from profannotate.utils.image import load_image_rgb

    # Lay down the labels tree + an empty .txt per image up front, so the
    # folder exists immediately regardless of how many detections follow.
    materialize_empty_labels(root)
    worker.report(("status", "Created labels folder…"))
    nk = dataset_num_keypoints(modalities, active_kpt_names)

    engine = make_engine()
    engine.load()
    try:
        for img_path in sorted(root.rglob("*")):
            if worker.stopped:
                break
            if img_path.suffix.lower() not in YOLO_IMAGE_EXTS:
                continue
            rgb = load_image_rgb(img_path, max_side=1280)  # see annotate_one
            if rgb is None:
                continue
            h, w = rgb.shape[:2]
            filtered = filter_by_modality(postprocess(engine.run(rgb), w, h), modalities)
            if active_kpt_names:
                filtered = _reindex_keypoints_for_selection(filtered, active_kpt_names)
            img_ann = ImageAnnotations(
                image_path=str(img_path),
                label_path=str(label_path_for_image(root, img_path)),
                instances=filtered,
            )
            write_label_file(img_ann, nk)
            worker.report(("image", img_path.name))
    finally:
        engine.unload()  # see annotate_one
    # The label scan takes seconds on large datasets: here, not on the GUI
    # thread. The keypoint count is declared honestly (0 for a bbox-only or
    # bbox+seg run) so data.yaml matches the labels just written.
    generate_yaml(root, num_keypoints=nk)


class InferenceController(QObject):
    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._w = window
        self._bulk_root: Path | None = None

    # ── one image ──

    def auto_annotate_current(self) -> None:
        w = self._w
        entry = w.nav.current_entry
        if entry is None:
            return
        from profannotate.ui.dialogs.autoannotate_prompt import AutoAnnotatePrompt

        prompt = AutoAnnotatePrompt(w)
        if prompt.exec() != prompt.DialogCode.Accepted:
            return
        modalities = prompt.selected_modalities()
        if not modalities:
            return
        index = w.dataset.index
        # A keypoint-free dataset (N == 0) cannot store keypoints — drop them
        # so the accepted result stays consistent with the dataset.
        if index is not None and index.num_keypoints == 0:
            modalities = modalities - {Modality.KEYPOINTS}

        self._single_name = Path(entry.image_path).name
        w.progress.open(
            title="Auto-annotating this image, Annotator.",
            subtitle=(
                "I shall examine the pixels and propose annotations. "
                "You may accept or reject the result when I am done."
            ),
        )
        w.progress.log("Loading the inference engine…", "active")
        w.progress.log(f"Examining  {self._single_name}", "active")
        names = index.active_keypoint_names if index and index.active_keypoint_names else None

        from profannotate.ui.workers import run_in_thread

        run_in_thread(
            lambda _worker: annotate_one(entry, modalities, names),
            self._on_single_done,
            self._on_single_failed,
            owner=w,
        )
        # Lock canvas + explorer while inference runs: navigating or editing
        # mid-run would apply the diff to a different image's annotations.
        w.set_loading(True, "Auto-annotating…")

    def _on_single_failed(self, msg: str) -> None:
        self._w.set_loading(False)
        self._w.progress.close()
        from profannotate.ui.dialogs.error_dialog import ErrorDialog

        ErrorDialog(f"The auto-annotator encountered a problem, Annotator:\n\n{msg}", self._w).exec()

    def _on_single_done(self, new_annotations: list) -> None:
        w = self._w
        w.set_loading(False)
        w.progress.status("Loading the inference engine…", "done")
        w.progress.status(f"Examining  {self._single_name}", "done")
        w.progress.close()
        ann = w.canvas.annotations()
        if ann is None:
            return
        w.canvas.show_diff(list(ann.instances), new_annotations)

    # ── whole dataset ──

    def annotate_dataset(self, root: Path, modalities: "set[Modality]") -> None:
        w = self._w
        w.progress.open(
            title="Auto-annotating the dataset, Annotator.",
            subtitle=(
                "I shall conjure labels for every image in turn. "
                "This may take a while — patience is the truest craft."
            ),
        )
        w.progress.log("Loading the inference engine…", "active")
        from profannotate.core.dataset.yaml_handler import load_yaml
        from profannotate.ui.workers import run_in_thread

        names = load_yaml(root).get("keypoint_names")
        if not (isinstance(names, list) and names):
            names = None
        self._bulk_root = root
        run_in_thread(
            lambda worker: annotate_dataset(worker, root, modalities, names),
            lambda _r: self._on_bulk_done(root),
            w.report_error,
            self._on_bulk_progress,
            owner=w,
        )

    def _on_bulk_progress(self, payload) -> None:
        kind, text = payload
        progress = self._w.progress
        if kind == "status":
            progress.log(text, "done")
        else:
            # The "loading engine" line is done once the first image is in.
            progress.update("Loading the inference engine…", "done")
            progress.status(f"Annotating  {text}", "active")

    def _on_bulk_done(self, root: Path) -> None:
        self._w.progress.status("All images annotated — sealing labels…", "done")
        self._w.progress.close()
        self._w.dataset.start_index_load(root, flat=False, gen_yaml=False)
