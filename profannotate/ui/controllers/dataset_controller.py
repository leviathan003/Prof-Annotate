"""
profannotate/ui/controllers/dataset_controller.py
Opening and creating datasets, and everything that reads or rewrites a whole
dataset:

- open a folder (diagnosed into one of the dataset scenarios first), a
  single image, or the creation wizard;
- reshuffle a one-split dataset, convert bare YOLO-seg polygons;
- the streamed index load: the loader thread sends the data.yaml config,
  then chunks of entries, then the class histograms its cache lacked; the
  GUI thread owns the index and drops anything from a load it has replaced;
- keypoint prompts for fresh or ambiguous datasets;
- dataset-wide operations (bulk keypoint removal) and their undo;
- creating the empty label files some training tools want.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import QFileDialog

from profannotate.config.constants import YOLO_IMAGE_EXTS, YOLO_TRAIN_DIR, YOLO_VAL_DIR
from profannotate.core.annotation.models import Modality
from profannotate.core.dataset.loader import DatasetConfig, DatasetIndex, new_index
from profannotate.core.dataset.validator import (
    SCENARIO_EMPTY,
    SCENARIO_IMAGES_ONLY_FLAT,
    SCENARIO_LABELS_ONLY,
    SCENARIO_STRUCTURED_ALL_EMPTY,
    SCENARIO_STRUCTURED_LABELS_EMPTY,
    SCENARIO_STRUCTURED_ONE_SPLIT,
    diagnose_dataset,
)
from profannotate.ui.controllers.index_loader import DatasetIndexLoader
from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog
from profannotate.ui.dialogs.error_dialog import ErrorDialog

if TYPE_CHECKING:
    from profannotate.ui.main_window import MainWindow

logger = logging.getLogger(__name__)

_LAYOUT_HELP = (
    "A proper dataset root must contain only:\n\n"
    "  root/\n"
    "  ├── images/\n"
    "  │     ├── train/\n"
    "  │     └── val/\n"
    "  └── labels/\n"
    "        ├── train/\n"
    "        └── val/\n\n"
)


def _reshuffle(worker, root: Path, dest: Path) -> Path:
    from profannotate.core.dataset.validator import reshuffle_into_yolo_format
    from profannotate.core.dataset.yaml_handler import generate_yaml

    worker.report(("Scanning source directory for images...", "active"))
    n = sum(1 for p in root.rglob("*") if p.is_file() and p.suffix.lower() in YOLO_IMAGE_EXTS)
    worker.report((f"Found {n} image(s) — preparing output structure...", "done"))
    worker.report(("Shuffling and splitting into train / val...", "active"))
    result = reshuffle_into_yolo_format(root, dest)
    worker.report(("Train / val split complete...", "done"))
    worker.report(("Generating data.yaml and finalising...", "active"))
    generate_yaml(result)
    worker.report(("Dataset ready. Loading now...", "done"))
    return result


def _convert_seg(worker, root: Path) -> Path:
    """One-time normalisation of an external bare-polygon YOLO-seg dataset
    into the tool's canonical `class bbox <polygon>` form."""
    from profannotate.core.dataset.migrate import normalize_seg_labels

    worker.report(("Scanning segmentation labels…", "active"))
    n = normalize_seg_labels(root)
    worker.report((f"Converted {n} polygon(s) to editable format.", "done"))
    return root


class DatasetController(QObject):
    #: entries in the index after each streamed chunk (benchmarks listen)
    index_grew = Signal(int)
    #: a load has handed over its last entry and the window has settled
    index_completed = Signal()

    def __init__(self, window: "MainWindow") -> None:
        super().__init__(window)
        self._w = window
        self.root: Optional[Path] = None
        self.index: Optional[DatasetIndex] = None
        self.is_git_repo = False
        self.git_root: Optional[Path] = None
        self.flat = False
        # Index loads still running, by generation. A replaced load winds
        # down (it is told to stop) and drops out when its worker finishes.
        self._loaders: dict[int, tuple[QThread, DatasetIndexLoader]] = {}
        self._load_gen = 0
        self._read_only = False
        self._suppress_fresh_kpt_prompt = False
        self._undo_stack: list[dict] = []  # dataset operations: {path: original text}

    # ── entry points ──

    def open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self._w, "Open Dataset Root", str(Path.home()))
        if folder:
            self.open_dataset(Path(folder))

    def open_image(self) -> None:
        from profannotate.core.dataset.loader import NO_CLASSES, ImageEntry, read_label_classes
        from profannotate.utils.image import derive_label_path

        exts = " ".join(f"*{e}" for e in sorted(YOLO_IMAGE_EXTS))
        path, _ = QFileDialog.getOpenFileName(
            self._w, "Open Single Image", str(Path.home()), f"Images ({exts})"
        )
        if not path:
            return
        img_path = Path(path)
        lbl_path = derive_label_path(img_path)
        # Detect the split from the path so val/ files don't land under train/.
        parent_names = {p.name.lower() for p in img_path.parents}
        split = YOLO_VAL_DIR if YOLO_VAL_DIR in parent_names else YOLO_TRAIN_DIR
        has_label = lbl_path.exists() and lbl_path.stat().st_size > 0
        entry = ImageEntry(
            image_path=str(img_path),
            label_path=str(lbl_path),
            split=split,
            is_corrupted=False,
            has_label=has_label,
            classes=read_label_classes(str(lbl_path)) if has_label else NO_CLASSES,
        )
        index = DatasetIndex(root=img_path.parent)
        index.add(entry)

        w = self._w
        w.session.leave_dataset(img_path.parent)
        w.collab.close()  # a lone image keeps no progress marks
        w.scm.close()
        self.root = img_path.parent
        self.index = index
        self.is_git_repo = False
        self.git_root = None
        # No nav.reset(): show_index autosaves what the canvas holds first
        # (leave_dataset doesn't when the image is in the open dataset).
        w.file_explorer.load_index(index)
        w.stats_panel.set_index(index)
        w.yaml_editor.load(img_path.parent / "data.yaml")
        w.nav.show_index(0)

    def create_dataset(self) -> None:
        from profannotate.ui.dialogs.dataset_wizard import DatasetWizard

        w = self._w
        first = QFileDialog.getExistingDirectory(w, "Select Dataset Directory", str(Path.home()))
        if not first:
            return
        folders = [Path(first)]
        while True:
            dlg = ConfirmDialog(
                "Add Another Source?",
                f"You have selected {len(folders)} source(s) so far.\n\n"
                "Shall we include another source directory, Annotator? "
                "Multiple sources will be randomly mixed into a single dataset.",
                "> Yes, add another source",
                "No, proceed with these",
                w,
            )
            if dlg.exec() != dlg.DialogCode.Accepted:
                break
            extra = QFileDialog.getExistingDirectory(
                w, "Select Additional Dataset Directory", str(Path.home())
            )
            if extra:
                folders.append(Path(extra))

        wizard = DatasetWizard(folders, folders[0].parent, w)
        wizard.dataset_ready.connect(lambda p: self.open_dataset(Path(p), from_wizard=True))
        wizard.exec()

    def open_dataset(self, root: Path, from_wizard: bool = False) -> None:  # noqa: C901
        """Diagnose `root` and open it, offering the fix its scenario needs."""
        w = self._w
        try:
            subdirs = [p.name for p in root.iterdir() if p.is_dir()]
        except OSError as exc:
            ErrorDialog(f"I could not read that directory, Annotator:\n\n{exc}", w).exec()
            return
        # Hidden entries (.git, .profannotate, ...) belong to a shared dataset.
        unexpected = [
            d for d in subdirs if d not in ("images", "labels") and not d.startswith(".")
        ]
        if unexpected:
            ErrorDialog(
                "Annotator, the directory structure here is not what I expected.\n\n"
                f"Unexpected folder(s) found: {', '.join(sorted(unexpected))}\n\n"
                + _LAYOUT_HELP
                + "Please correct the structure and return.",
                w,
            ).exec()
            return

        # A shared dataset keeps its images outside git: a fresh clone has
        # to be pointed at this machine's copy first.
        from profannotate.core.collab.project import images_linked, is_project

        if is_project(root) and not images_linked(root):
            dlg = ConfirmDialog(
                "Link the Images?",
                "This is a shared dataset, Annotator, and its images live outside "
                "git: this copy has no images folder yet.\n\n"
                "Shall I link the shared image folder now? I will check it "
                "against the dataset's manifest.",
                "> Choose the images folder",
                "Not now",
                w,
            )
            if dlg.exec() == dlg.DialogCode.Accepted:
                w.scm.link_images(root, then=lambda: self._open_if_linked(root))
            return

        # External YOLO-seg datasets store bare polygons (no explicit box).
        # Offer a one-time conversion to the canonical bbox-anchored form
        # before indexing, so masks are never mis-parsed.
        if not from_wizard:
            from profannotate.core.annotation.writer import dataset_writable
            from profannotate.core.dataset.migrate import looks_like_yolo_seg

            if looks_like_yolo_seg(root) and dataset_writable(root):
                convert = ConfirmDialog(
                    "Segmentation Dataset Detected",
                    "This looks like a YOLO-segmentation dataset, Annotator — its "
                    "labels are bare polygons with no bounding boxes.\n\n"
                    "Shall I convert it to the editable format? I will derive a "
                    "bounding box from each polygon and record the dataset as "
                    "keypoint-free. Your polygons are preserved exactly.",
                    "> Yes, convert it",
                    "No, open as-is",
                    w,
                )
                if convert.exec() == convert.DialogCode.Accepted:
                    self._start_seg_convert(root)
                    return

        diag = diagnose_dataset(root)
        problems = {
            SCENARIO_EMPTY: (
                "The folder appears to be empty, Annotator.\n\n"
                "No images or annotation files were found within. "
                "Perhaps verify the path and try again."
            ),
            SCENARIO_LABELS_ONLY: (
                "Annotation files are present, but the images are nowhere to be "
                "found, Annotator.\n\nPlease select the directory that contains "
                "both the images and their labels."
            ),
            SCENARIO_STRUCTURED_ALL_EMPTY: (
                "The dataset structure exists, but the image directories are empty, "
                "Annotator.\n\nPopulate images/train and images/val before proceeding — "
                "there is little to annotate without source material."
            ),
        }
        if diag.scenario in problems:
            ErrorDialog(problems[diag.scenario], w).exec()
            return

        if diag.scenario == SCENARIO_IMAGES_ONLY_FLAT:
            dlg = ConfirmDialog(
                "No Dataset Structure Detected",
                f"I see {diag.flat_image_count} image(s) here, Annotator, "
                f"but no YOLO layout to speak of — no images/train, no images/val.\n\n"
                f"Shall I organise these into a proper dataset structure for you? "
                f"It is, I assure you, the wiser path forward.",
                "> Yes, structure the dataset",
                "No, leave as-is",
                w,
            )
            if dlg.exec() != dlg.DialogCode.Accepted:
                return
            from profannotate.ui.dialogs.dataset_wizard import DatasetWizard

            wizard = DatasetWizard([root], root.parent, w)
            wizard.dataset_ready.connect(lambda p: self.open_dataset(Path(p), from_wizard=True))
            wizard.exec()
            return

        if diag.scenario == SCENARIO_STRUCTURED_ONE_SPLIT:
            active = diag.active_split
            count = diag.train_image_count if active == YOLO_TRAIN_DIR else diag.val_image_count
            dlg = ConfirmDialog(
                "Incomplete Train / Val Split",
                f"Only the '{active}' split holds images ({count} image(s)), Annotator. "
                f"A single-split dataset is rather lopsided for training.\n\n"
                f"Shall I reshuffle everything into a balanced train/val split? "
                f"Choosing 'No' will open the images as they stand.",
                "> Yes, reshuffle and balance",
                "No, open as-is",
                w,
            )
            if dlg.exec() == dlg.DialogCode.Accepted:
                self._start_reshuffle(root)
            else:
                self.start_index_load(root, flat=False, gen_yaml=True)
            return

        if diag.scenario == SCENARIO_STRUCTURED_LABELS_EMPTY:
            self._open_unlabelled(root, from_wizard, diag.total_structured_images)
            return

        self.start_index_load(root, flat=False, gen_yaml=True)

    def _open_if_linked(self, root: Path) -> None:
        from profannotate.core.collab.project import images_linked

        if images_linked(root):
            self.open_dataset(root)

    def _open_unlabelled(self, root: Path, from_wizard: bool, n_images: int) -> None:
        # The wizard already collected keypoint and auto/manual choices and
        # may have legitimately produced a labels-free dataset (manual mode).
        if from_wizard:
            self.start_index_load(root, flat=False, gen_yaml=False)
            return
        # Label files are created on first save, so a dataset nobody has
        # saved a label in yet still looks like this on every open. Ask only
        # the first time it is opened on this machine (no index cache yet).
        from profannotate.core.dataset.index_cache import has_cache

        if has_cache(root):
            self.start_index_load(root, flat=False, gen_yaml=True)
            return
        # Mirror the creation wizard: modalities first, then (only for
        # Keypoints) which keypoints, and finally the auto/manual choice.
        from profannotate.ui.dialogs.modality_prompt import ModalityPrompt

        w = self._w
        prompt = ModalityPrompt("Select Modalities to Annotate", show_warning=False, parent=w)
        if prompt.exec() != prompt.DialogCode.Accepted or not prompt.selected_modalities():
            self.start_index_load(root, flat=False, gen_yaml=False)
            return
        modalities = prompt.selected_modalities()
        if Modality.KEYPOINTS in modalities:
            if not self.ensure_kpt_config(root, force=True):
                return
        else:
            self._suppress_fresh_kpt_prompt = True  # no re-prompt after the load

        dlg = ConfirmDialog(
            "No Annotations Found",
            f"The dataset carries {n_images} image(s) "
            f"but not a single annotation, Annotator. A blank canvas awaits.\n\n"
            f"Shall I run the auto-annotator across all images now? "
            f"You may always refine the results manually afterwards — "
            f"the machine lays the groundwork, the expert perfects it.",
            "> Yes, auto-annotate",
            "No, I will annotate manually",
            w,
        )
        if dlg.exec() == dlg.DialogCode.Accepted:
            w.inference.annotate_dataset(root, modalities)
        else:
            self.start_index_load(root, flat=False, gen_yaml=False)

    # ── whole-dataset rewrites ──

    def _start_reshuffle(self, root: Path) -> None:
        from datetime import datetime

        from profannotate.ui.workers import run_in_thread

        dest = root.parent / (root.name + "_reshuffled")
        if dest.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest = root.parent / f"{root.name}_reshuffled_{stamp}"
        self._w.progress.open(
            title="Reshuffling the dataset, Annotator.",
            subtitle=(
                "I will balance the splits and seal the new data.yaml. "
                "Watch the runes — they record every step."
            ),
        )
        run_in_thread(
            lambda worker: _reshuffle(worker, root, dest),
            self._on_rewrite_done,
            self._w.report_error,
            lambda line: self._w.progress.status(*line),
            owner=self._w,
        )

    def _start_seg_convert(self, root: Path) -> None:
        from profannotate.ui.workers import run_in_thread

        self._w.progress.open(
            title="Converting segmentation labels, Annotator.",
            subtitle=(
                "I am deriving a bounding box for every polygon and sealing the "
                "dataset as keypoint-free. This runs once."
            ),
        )
        run_in_thread(
            lambda worker: _convert_seg(worker, root),
            self._on_rewrite_done,
            self._w.report_error,
            lambda line: self._w.progress.status(*line),
            owner=self._w,
        )

    def _on_rewrite_done(self, root: Path) -> None:
        self._w.progress.close()
        # Canonical labels (and data.yaml) are on disk: load normally.
        self.start_index_load(root, flat=False, gen_yaml=False)

    # ── streamed index load ──

    def start_index_load(self, root: Path, flat: bool, gen_yaml: bool) -> None:
        from profannotate.ui.workers import start_worker

        w = self._w
        # Loads of a previously opened dataset (or an earlier load of this
        # one) would keep sending entries and classes into the new state.
        same_root: list[threading.Event] = []
        for _thread, old in self._loaders.values():
            old._stop = True
            if Path(old._root).resolve() == Path(root).resolve():
                same_root.append(old.done)
        if self.root is not None and Path(self.root).resolve() != Path(root).resolve():
            # Another dataset: don't keep ~200 MB of model loaded for the old one.
            from profannotate.core.inference.engine import release_shared_engine

            release_shared_engine()
        w.session.leave_dataset(root)
        # Before the explorer changes: the resume point keeps its filter.
        w.collab.close()
        w.scm.close()
        self.root = root
        self.index = None
        self.flat = flat
        w.nav.reset()
        self._read_only = False

        w.progress.ensure(
            title="Reading the dataset, Annotator.",
            subtitle="Streaming entries — the index will populate progressively.",
        )
        w.progress.status("Indexing dataset…", "active")

        self._load_gen = gen = self._load_gen + 1
        worker = DatasetIndexLoader(root, flat=flat, gen_yaml=gen_yaml, gen=gen)
        worker.pace_classes()
        worker.pace_first_chunk()
        worker.wait_for(same_root)
        queued = Qt.ConnectionType.QueuedConnection
        worker.config_ready.connect(self._on_index_config, queued)
        worker.chunk_ready.connect(self._on_index_chunk, queued)
        worker.index_complete.connect(self._on_index_finished, queued)
        worker.classes_ready.connect(self._on_index_classes, queued)
        worker.status.connect(self._on_index_status, queued)
        worker.read_only.connect(self._on_dataset_read_only, queued)
        worker.failed.connect(self._on_index_failed, queued)
        worker.finished.connect(self._on_loader_finished, queued)
        # Parented to the window, so Qt owns the thread: it is freed once it
        # has finished, even after this load has been replaced.
        thread = start_worker(worker, owner=w)
        self._loaders[gen] = (thread, worker)

    def _on_index_status(self, message: str) -> None:
        # A bound method of this QObject, so the queued signal runs it on the
        # GUI thread (a lambda would run on the worker thread).
        self._w.progress.log(message, "done")

    def _on_loader_finished(self, gen: int) -> None:
        self._loaders.pop(gen, None)

    def _on_index_failed(self, gen: int, msg: str) -> None:
        if gen != self._load_gen:
            logger.warning("A replaced index load failed: %s", msg)
            return
        self._w.report_error(msg)

    def _on_dataset_read_only(self) -> None:
        # Flag now; say so once indexing finishes and the progress dialog has
        # closed (no modal stacked over the progress overlay).
        self._read_only = True
        self._w.progress.log("Dataset is read-only — labels can't be saved.", "error")

    def _on_index_config(self, gen: int, config: DatasetConfig) -> None:
        """A load's data.yaml config: start the dataset's (empty) index."""
        if gen != self._load_gen:
            return  # a load that has since been replaced
        w = self._w
        index = new_index(self.root)
        index.apply_config(config)
        self.index = index
        # A keypoint-free dataset (N == 0) can't show keypoints.
        w.modality_selector.set_modality_enabled(Modality.KEYPOINTS, index.num_keypoints > 0)
        w.file_explorer.load_index(index)
        w.stats_panel.set_index(index)
        w.collab.open(index.root, self.flat)  # marks, claims, resume point

    def _on_index_chunk(self, gen: int, chunk: list) -> None:
        """Entries streamed in: the index, the explorer rows and the stats
        all grow here, on the GUI thread."""
        index = self.index
        if gen != self._load_gen or index is None:
            return
        w = self._w
        index.extend(chunk)
        w.file_explorer.append_entries(chunk)
        w.stats_panel.refresh()
        w.progress.status(f"Indexed {index.total} images…", "active")
        if w.nav.current_entry is not None:
            w.nav.refresh_position()  # "1 / 2,000" grows with the index
        if w.nav.current_entry is None and index.entries:
            # First chunk: show the first image right away, or where the last
            # session ended if that image is already in.
            w.yaml_editor.load(self.root / "data.yaml")
            resume = w.collab.resume_gidx()
            w.nav.show_index(resume if resume is not None else 0)
            if resume is not None:
                w.collab.cancel_resume()
            loader = self._loaders.get(gen)
            if loader is not None:
                loader[1].first_chunk_taken()  # the scan may go on
        self.index_grew.emit(index.total)

    def _on_index_classes(self, gen: int, batch: list) -> None:
        """Class histograms the index cache didn't have, read after the last
        chunk."""
        index = self.index
        if gen != self._load_gen or index is None:
            return
        if index.fill_classes(batch):
            if index.classes_pending:
                self._w.stats_panel.refresh_soon()
            else:
                self._w.stats_panel.refresh()  # the final counts, at once

    def _on_index_finished(self, gen: int) -> None:
        """Every entry of the load is in the index."""
        loader = self._loaders.get(gen)
        if loader is not None:
            loader[1].index_taken()  # the loader may read class histograms now
        index = self.index
        if gen != self._load_gen or index is None:
            return
        w = self._w
        w.progress.status(f"Indexed {index.total} images…", "done")
        w.progress.close()

        # A foreign dataset whose keypoint count couldn't be told from the
        # labels (masks present): ask once and persist, never guess.
        if index.kpt_config_needs_prompt:
            self._prompt_kpt_count_for_ambiguous_dataset()

        suppress_kpt, self._suppress_fresh_kpt_prompt = self._suppress_fresh_kpt_prompt, False
        if (
            index.kpt_config_synthesized
            and index.num_keypoints > 0
            and index.annotated_count == 0
            and not suppress_kpt
        ):
            self._prompt_kpt_selection_for_fresh_dataset()

        from profannotate.core.git.reader import find_repo_root, is_git_repo

        w.yaml_editor.load(self.root / "data.yaml")
        self.is_git_repo = is_git_repo(self.root)
        self.git_root = find_repo_root(self.root) if self.is_git_repo else None
        w.stats_panel.refresh()

        resume = w.collab.resume_gidx()
        if resume is not None:
            w.collab.cancel_resume()
            w.nav.show_index(resume)
        elif w.nav.current_entry is None and index.entries:
            w.nav.show_index(0)

        w.scm.open(index.root)
        w.session.offer_recovery()

        if self._read_only:
            self._read_only = False
            ErrorDialog(
                "This dataset rests on read-only ground, Annotator.\n\n"
                "I cannot conjure label files here, nor will your annotations "
                "persist when saved. You may view and mark up freely, but to "
                "commit your work, copy the dataset to a writable location first.",
                w,
            ).exec()
        self.index_completed.emit()

    # ── keypoint configuration ──

    def _prompt_kpt_count_for_ambiguous_dataset(self) -> None:
        """Foreign dataset with masks but no declared keypoint count. Ask
        whether it uses keypoints (and which), then persist to data.yaml."""
        from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml
        from profannotate.ui.dialogs.kpt_selection_dialog import KptSelectionDialog

        idx, w = self.index, self._w
        if idx is None:
            return
        uses_kpts = ConfirmDialog(
            "Does This Dataset Use Keypoints?",
            "Annotator, I could not tell from the labels whether this dataset "
            "carries keypoints (its instances have segmentation masks, which "
            "hide the count).\n\n"
            "Does it include keypoints? If not, I will treat it as "
            "segmentation-only.",
            "> Yes, it has keypoints",
            "No, masks only",
            w,
        )
        if uses_kpts.exec() == uses_kpts.DialogCode.Accepted:
            dlg = KptSelectionDialog(w, preselected=None)
            if dlg.exec() != dlg.DialogCode.Accepted:
                return  # cancelled: left unresolved, asked again next open
            names = dlg.selected_names()
            if not names:
                return
            count = len(names)
        else:
            names, count = [], 0

        idx.active_keypoint_names = names
        idx._keypoint_count = count
        idx.kpt_config_needs_prompt = False
        data = load_yaml(self.root)
        data["kpt_shape"] = [count, 3]
        if names:
            data["keypoint_names"] = names
        else:
            data.pop("keypoint_names", None)
        save_yaml(self.root, data)
        w.modality_selector.set_modality_enabled(Modality.KEYPOINTS, count > 0)

    def _prompt_kpt_selection_for_fresh_dataset(self) -> None:
        from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml
        from profannotate.ui.dialogs.kpt_selection_dialog import KptSelectionDialog

        dlg = KptSelectionDialog(self._w, preselected=self.index.active_keypoint_names)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        names = dlg.selected_names()
        if not names:
            return
        self.index.active_keypoint_names = names
        self.index.kpt_config_synthesized = False
        data = load_yaml(self.root)
        data["kpt_shape"] = [len(names), 3]
        data["keypoint_names"] = names
        save_yaml(self.root, data)

    def ensure_kpt_config(self, root: Path, force: bool = False) -> bool:
        """Make sure data.yaml at `root` has keypoint_names. With `force` the
        prompt always shows (empty-label datasets: the annotator decides);
        otherwise existing names skip it. False if the annotator cancels."""
        from profannotate.core.dataset.yaml_handler import generate_yaml, load_yaml, save_yaml
        from profannotate.ui.dialogs.kpt_selection_dialog import KptSelectionDialog

        yaml_path = root / "data.yaml"
        existing = load_yaml(root) if yaml_path.exists() else {}
        names = existing.get("keypoint_names")
        if not force and isinstance(names, list) and names:
            return True
        preselected = names if isinstance(names, list) and names else None
        dlg = KptSelectionDialog(self._w, preselected=preselected)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return False
        chosen = dlg.selected_names()
        if not chosen:
            return False
        if not yaml_path.exists():
            generate_yaml(root)
        data = load_yaml(root)
        data["kpt_shape"] = [len(chosen), 3]
        data["keypoint_names"] = chosen
        save_yaml(root, data)
        return True

    def on_yaml_saved(self, _text: str) -> None:
        """data.yaml edited in the side panel: class names may have changed."""
        if self.index is None or self.root is None:
            return
        from profannotate.core.dataset.yaml_handler import class_names_of, load_yaml

        self.index.class_names = class_names_of(load_yaml(self.root))
        self._w.stats_panel.refresh()

    # ── dataset operations and their undo ──

    def bulk_kpt_edit(self) -> None:
        w = self._w
        if self.root is None:
            w.status_bar.showMessage(
                "No dataset loaded — open a dataset before using bulk keypoint removal.", 3000
            )
            return
        from profannotate.ui.dialogs.kpt_bulk_edit_dialog import KptBulkEditDialog

        dlg = KptBulkEditDialog(self.root, w)
        dlg.dataset_updated.connect(self._on_bulk_kpt_done)
        dlg.exec()

    def _on_bulk_kpt_done(self, originals: dict) -> None:
        self._undo_stack.append(originals)
        self.start_index_load(self.root, flat=False, gen_yaml=False)

    def undo_operation(self) -> bool:
        """Undo the last dataset operation, if any. True when one was undone
        (or failed to restore, which is reported)."""
        if not self._undo_stack:
            return False
        from profannotate.utils.fs import atomic_write_text

        w = self._w
        originals = self._undo_stack.pop()
        try:
            for path, content in originals.items():
                atomic_write_text(path, content)
        except OSError as exc:
            ErrorDialog(f"I could not restore the previous label files, Annotator:\n\n{exc}", w).exec()
            return True
        w.session.drop_restored_labels({str(p) for p in originals})
        if self.root:
            # The operation may have changed kpt_shape: re-read data.yaml and
            # the labels, exactly as after the operation itself.
            self.start_index_load(self.root, flat=False, gen_yaml=False)
        w.status_bar.showMessage("Dataset operation undone.")
        return True

    # ── training export (Ctrl+Shift+E) ──

    def export_for_training(self) -> None:
        """Write data.local.yaml: data.yaml plus this machine's absolute
        `path` (a shared data.yaml has none), for training tools that need it.
        Then offer the empty label files some of them expect."""
        w = self._w
        if self.root is None or self.index is None:
            w.status_bar.showMessage("No dataset loaded — open a dataset first.", 3000)
            return
        from profannotate.core.collab.project import export_for_training

        try:
            path = export_for_training(self.root)
        except OSError as exc:
            ErrorDialog(f"I could not write the training config, Annotator:\n\n{exc}", w).exec()
            return
        w.status_bar.showMessage(f"✓  Wrote {path.name}: train with it on this machine.", 5000)
        if self.index.total > self.index.annotated_count:
            self.materialize_labels()

    # ── empty label files for training (Ctrl+Shift+M) ──

    def materialize_labels(self) -> None:
        """Opening a dataset no longer creates a label file per image (up to
        100k files on a first open); a label is written when its image is
        first saved. Tools that want one file per image get them here."""
        w = self._w
        root, index = self.root, self.index
        if root is None or index is None:
            w.status_bar.showMessage("No dataset loaded — open a dataset first.", 3000)
            return
        n = index.total - index.annotated_count
        dlg = ConfirmDialog(
            "Create Empty Label Files?",
            f"{n} image(s) carry no annotations, Annotator. I only write a label "
            "file when an image is saved, so many of them may have none at all.\n\n"
            "Shall I create an empty label file for every image that lacks one? "
            "Some training tools expect one label file per image; an empty file "
            "marks its image as background. Existing labels are never touched.",
            "> Yes, create them",
            "Not now",
            w,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        from profannotate.core.annotation.writer import materialize_empty_labels
        from profannotate.ui.workers import run_in_pool

        def _done(created: int) -> None:
            noun = "file" if created == 1 else "files"
            w.status_bar.showMessage(
                f"✓  Created {created} empty label {noun} in {Path(root).name}.", 5000
            )

        w.status_bar.showMessage("⟳  Creating empty label files…")
        run_in_pool(lambda: materialize_empty_labels(root), _done, w.report_error, owner=w)
