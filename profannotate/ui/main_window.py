"""
profannotate/ui/main_window.py
Root window — coordinates all panels, dialogs, workers, and signals.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QRunnable, Qt, QThread, QThreadPool, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from profannotate.config.constants import (
    APP_DOCS_URL,
    APP_NAME,
    APP_VERSION,
    JSON_PANEL_MIN_WIDTH,
    LAYOUT_FILE,
    SIDEBAR_MIN_WIDTH,
    SPLITTER_CANVAS_STRETCH,
    SPLITTER_JSON_STRETCH,
    SPLITTER_SIDEBAR_STRETCH,
    STATS_PANEL_MIN_HEIGHT,
    WINDOW_MIN_WIDTH,
    YOLO_IMAGE_EXTS,
    YOLO_TRAIN_DIR,
    YOLO_VAL_DIR,
)
from profannotate.core.annotation.models import ImageAnnotations, Modality
from profannotate.core.dataset.loader import (
    DatasetConfig,
    DatasetIndex,
    ImageEntry,
    class_histogram,
    new_index,
)
from profannotate.core.dataset.validator import (
    SCENARIO_EMPTY,
    SCENARIO_IMAGES_ONLY_FLAT,
    SCENARIO_LABELS_ONLY,
    SCENARIO_STRUCTURED_ALL_EMPTY,
    SCENARIO_STRUCTURED_LABELS_EMPTY,
    SCENARIO_STRUCTURED_ONE_SPLIT,
    diagnose_dataset,
)
from profannotate.core.dataset.yaml_handler import generate_yaml
from profannotate.core.git.reader import find_repo_root, get_last_annotation_commit, is_git_repo
from profannotate.core.recovery.autosave import clear_session, load_session, save_session
from profannotate.ui.dialogs.autoannotate_prompt import AutoAnnotatePrompt
from profannotate.ui.dialogs.dataset_wizard import DatasetWizard
from profannotate.ui.dialogs.error_dialog import ErrorDialog
from profannotate.ui.widgets.canvas import AnnotationCanvas
from profannotate.ui.widgets.file_explorer import FileExplorer
from profannotate.ui.widgets.json_editor import JsonEditor
from profannotate.ui.widgets.modality_selector import ModalitySelector
from profannotate.ui.widgets.prof_widget import ProfWidget
from profannotate.ui.widgets.stats_panel import StatsPanel
from profannotate.ui.widgets.status_bar import StatusBar
from profannotate.ui.widgets.yaml_editor import YamlEditor
from profannotate.utils.fs import atomic_write_text
from profannotate.utils.logger import setup_logging
from profannotate.utils.ui_scaling import (
    horizontal_splitter_sizes,
    right_splitter_sizes,
    screen_for,
)

logger = logging.getLogger(__name__)

# ── Background workers ────────────────────────────────────────────────────────


class _SingleAutoAnnotateWorker(QObject):
    done = Signal(list)
    failed = Signal(str)

    def __init__(self, entry, modalities: set, active_kpt_names: list[str] | None = None) -> None:
        super().__init__()
        self._entry = entry
        self._modalities = modalities
        self._active_kpt_names = active_kpt_names

    def run(self) -> None:
        try:
            from profannotate.core.inference.engine import InferenceEngine
            from profannotate.core.inference.filter import filter_by_modality
            from profannotate.core.inference.postprocess import postprocess
            from profannotate.ui.dialogs.dataset_wizard import _reindex_keypoints_for_selection
            from profannotate.utils.image import load_image_rgb

            # max_side=1280: the model input is 640, so draft-decoding large
            # JPEGs costs zero accuracy and saves seconds on weak CPUs. Dims
            # MUST come from the decoded array — postprocess letterbox math
            # has to match what _preprocess actually resized.
            rgb = load_image_rgb(self._entry.image_path, max_side=1280)
            if rgb is None:
                self.failed.emit("Could not load image, Annotator.")
                return
            h, w = rgb.shape[:2]
            engine = InferenceEngine()
            engine.load()
            try:
                raw = engine.run(rgb)
                anns = postprocess(raw, w, h)
                filtered = filter_by_modality(anns, self._modalities)
            finally:
                # An inference failure must not leave the ONNX session (and
                # its memory) resident — same leak class as commit 41279e5.
                engine.unload()
            if self._active_kpt_names:
                filtered = _reindex_keypoints_for_selection(filtered, self._active_kpt_names)
            self.done.emit(filtered)
        except Exception as exc:
            self.failed.emit(str(exc))


class _ReshuffleWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)
    log_line = Signal(str, str)

    def __init__(self, root: Path, dest: Path) -> None:
        super().__init__()
        self._root = root
        self._dest = dest

    def run(self) -> None:
        try:
            from profannotate.core.dataset.validator import reshuffle_into_yolo_format

            self.log_line.emit("Scanning source directory for images...", "active")
            images = [
                p
                for p in self._root.rglob("*")
                if p.is_file() and p.suffix.lower() in YOLO_IMAGE_EXTS
            ]
            self.log_line.emit(
                f"Found {len(images)} image(s) — preparing output structure...", "done"
            )
            self.log_line.emit("Shuffling and splitting into train / val...", "active")
            result = reshuffle_into_yolo_format(self._root, self._dest)
            self.log_line.emit("Train / val split complete...", "done")
            self.log_line.emit("Generating data.yaml and finalising...", "active")
            generate_yaml(result)
            self.log_line.emit("Dataset ready. Loading now...", "done")
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class _SegConvertWorker(QObject):
    """Off-thread one-time normalization of an external bare-polygon YOLO-seg
    dataset into the tool's canonical `class bbox <polygon>` form."""

    finished = Signal(object)  # root
    failed = Signal(str)
    log_line = Signal(str, str)

    def __init__(self, root: Path) -> None:
        super().__init__()
        self._root = root

    def run(self) -> None:
        try:
            from profannotate.core.dataset.migrate import normalize_seg_labels

            self.log_line.emit("Scanning segmentation labels…", "active")
            n = normalize_seg_labels(self._root)
            self.log_line.emit(f"Converted {n} polygon(s) to editable format.", "done")
            self.finished.emit(self._root)
        except Exception as exc:
            self.failed.emit(str(exc))


class _DatasetIndexLoader(QObject):
    """Reads a dataset on a worker thread and hands the GUI thread what it
    found: the data.yaml config first, then fresh lists of entries, then the
    class histograms the index cache didn't have. The GUI thread owns the
    index and extends it, so nothing is shared while the load runs. Every
    signal carries the load's generation; the window drops signals from a
    load it has since replaced.

    No label files are created: a label is written when an image is first
    saved (or by the explicit "materialize empty labels" action)."""

    config_ready = Signal(int, object)  # (gen, DatasetConfig)
    chunk_ready = Signal(int, object)  # (gen, list[ImageEntry]) in no index yet
    index_complete = Signal(int)  # every entry has been sent
    classes_ready = Signal(int, object)  # (gen, list[(ImageEntry, ClassHist)])
    finished = Signal(int)  # the worker is done (or stopped): its thread may quit
    status = Signal(str)
    read_only = Signal()
    failed = Signal(int, str)  # (gen, message)

    chunk_size = 2000  # entries per chunk_ready

    def __init__(
        self, root: Path, flat: bool = False, gen_yaml: bool = False, gen: int = 0
    ) -> None:
        super().__init__()
        self._root = root
        self._flat = flat
        self._gen_yaml = gen_yaml
        self._gen = gen
        self._stop = False  # set from the GUI thread; checked between chunks and reads
        # With pace_classes() the histogram reads wait until the GUI thread has
        # taken every entry: reading 60k labels in Python competes for the GIL
        # with the GUI thread working through the queued chunks, which held up
        # a cold 100k open by seconds.
        self._index_taken: threading.Event | None = None
        # Set once the worker has finished, its index cache saved.
        self.done = threading.Event()
        # Earlier loads of the same dataset that were still winding down when
        # this one started: their cache save comes first (see wait_for).
        self._after: list[threading.Event] = []

    def wait_for(self, earlier: list[threading.Event]) -> None:
        """Before start: scan only after these loads have finished. A load of
        the same dataset that was replaced (told to stop) still writes what it
        found to the index cache; scanning before that write lands would read
        every label again."""
        self._after = list(earlier)

    def pace_classes(self) -> None:
        """Before start: read class histograms only after `index_taken()`."""
        self._index_taken = threading.Event()

    def index_taken(self) -> None:
        """GUI thread: every entry has been added to the index."""
        if self._index_taken is not None:
            self._index_taken.set()

    def _wait_for_gui(self) -> None:
        taken = self._index_taken
        while taken is not None and not self._stop and not taken.wait(0.05):
            pass

    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:
            self.failed.emit(self._gen, str(exc))
        finally:
            self.done.set()
            self.finished.emit(self._gen)

    def _stopped(self) -> bool:
        return self._stop

    def _run(self) -> None:
        from profannotate.core.annotation.writer import dataset_writable
        from profannotate.core.dataset.loader import read_dataset_config

        # generate_yaml scans every label file to detect classes/keypoints
        # — seconds of work on large datasets, so it must run here, not on
        # the GUI thread.
        if self._gen_yaml and not (self._root / "data.yaml").exists():
            generate_yaml(self._root)
        if not self._flat and not dataset_writable(self._root):
            # Viewing still works; the annotator is warned once indexed.
            self.read_only.emit()

        # The config comes first, so the first image is shown with the
        # dataset's keypoint count, not the schema's.
        self.config_ready.emit(self._gen, read_dataset_config(self._root))
        if self._flat:
            self._run_flat()
        else:
            self._run_structured()

    def _run_structured(self) -> None:
        from profannotate.core.dataset.index_cache import DatasetScan

        # Replaced loads stop within a fraction of a second; never wait long.
        deadline = time.monotonic() + 5.0
        for earlier in self._after:
            while not earlier.wait(0.05):
                if self._stop:
                    return
                if time.monotonic() > deadline:
                    logger.warning("An earlier load of %s is still running", self._root)
                    break
        scan = DatasetScan(self._root)
        try:
            for chunk in scan.chunks(self.chunk_size):
                if self._stop:
                    return
                self.chunk_ready.emit(self._gen, chunk)
            self.index_complete.emit(self._gen)
            self._wait_for_gui()
            for batch in scan.read_classes(stop=self._stopped):
                self.classes_ready.emit(self._gen, batch)
        finally:
            # Also after a stop: what was scanned and read so far is still
            # worth keeping for the next open.
            scan.save()
            logger.info("Index scan of %s: %s", self._root, scan.stats)

    def _run_flat(self) -> None:
        from profannotate.core.dataset.loader import flat_entries, iter_class_batches

        entries = flat_entries(self._root)
        if self._stop:
            return
        if entries:
            self.chunk_ready.emit(self._gen, entries)
        self.index_complete.emit(self._gen)
        self._wait_for_gui()
        for batch in iter_class_batches(entries, stop=self._stopped):
            self.classes_ready.emit(self._gen, batch)


class _BulkAutoAnnotateWorker(QObject):
    progress = Signal(str)
    status = Signal(str)
    finished = Signal()
    failed = Signal(str)

    def __init__(
        self,
        root: Path,
        modalities: set,
        active_kpt_names: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._root = root
        self._modalities = modalities
        self._active_kpt_names = active_kpt_names
        self._stop = False  # set from the GUI thread to abort between images

    def run(self) -> None:
        try:
            self._execute()
            self.finished.emit()
        except Exception as exc:
            self.failed.emit(str(exc))

    def _execute(self) -> None:
        from profannotate.core.annotation.models import ImageAnnotations
        from profannotate.core.annotation.writer import (
            dataset_num_keypoints,
            label_path_for_image,
            materialize_empty_labels,
            write_label_file,
        )
        from profannotate.core.inference.engine import InferenceEngine
        from profannotate.core.inference.filter import filter_by_modality
        from profannotate.core.inference.postprocess import postprocess
        from profannotate.ui.dialogs.dataset_wizard import _reindex_keypoints_for_selection
        from profannotate.utils.image import load_image_rgb

        # Lay down the labels tree + an empty .txt per image up front, so the
        # folder exists immediately regardless of how many detections follow.
        materialize_empty_labels(self._root)
        self.status.emit("Created labels folder…")

        engine = InferenceEngine()
        engine.load()
        try:
            for img_path in sorted(self._root.rglob("*")):
                if self._stop:
                    break
                if img_path.suffix.lower() not in YOLO_IMAGE_EXTS:
                    continue
                # Draft-decode: model input is 640 — see single-image worker.
                rgb = load_image_rgb(img_path, max_side=1280)
                if rgb is None:
                    continue
                h, w = rgb.shape[:2]
                raw = engine.run(rgb)
                anns = postprocess(raw, w, h)
                filtered = filter_by_modality(anns, self._modalities)
                if self._active_kpt_names:
                    filtered = _reindex_keypoints_for_selection(filtered, self._active_kpt_names)
                lbl_path = label_path_for_image(self._root, img_path)
                img_ann = ImageAnnotations(
                    image_path=str(img_path),
                    label_path=str(lbl_path),
                    instances=filtered,
                )
                write_label_file(
                    img_ann, dataset_num_keypoints(self._modalities, self._active_kpt_names)
                )
                self.progress.emit(img_path.name)
        finally:
            # A mid-batch failure must not leave the ONNX session resident —
            # same leak class as commit 41279e5.
            engine.unload()
        # Regenerate data.yaml here (label scan takes seconds on large
        # datasets) rather than in the GUI-thread done handler. Declare the
        # keypoint count honestly (0 for a bbox-only / bbox+seg run) so the yaml
        # matches the labels the worker just wrote.
        from profannotate.core.dataset.yaml_handler import generate_yaml

        generate_yaml(
            self._root,
            num_keypoints=dataset_num_keypoints(self._modalities, self._active_kpt_names),
        )


class _MaterializeSignals(QObject):
    done = Signal(str, int)  # dataset root, label files created
    failed = Signal(str)


class _MaterializeTask(QRunnable):
    """Creates the missing empty label files of a dataset off the GUI thread
    (tens of thousands of files on a large dataset)."""

    def __init__(self, root: Path, signals: _MaterializeSignals) -> None:
        super().__init__()
        self._root = root
        self._signals = signals
        self.setAutoDelete(True)

    def run(self) -> None:
        from profannotate.core.annotation.writer import materialize_empty_labels

        try:
            created = materialize_empty_labels(self._root)
        except Exception as exc:
            self._signals.failed.emit(str(exc))
            return
        self._signals.done.emit(str(self._root), created)


class _GitLookupSignals(QObject):
    done = Signal(int, object)  # generation, AnnotationCommit | None


class _GitLookupTask(QRunnable):
    """git log for one label file, off the GUI thread — on big repos
    iter_commits can take seconds and froze every image navigation."""

    def __init__(self, gen: int, label_path, repo_root, signals: _GitLookupSignals) -> None:
        super().__init__()
        self._gen = gen
        self._label_path = label_path
        self._repo_root = repo_root
        self._signals = signals
        self.setAutoDelete(True)

    def run(self) -> None:
        commit = get_last_annotation_commit(self._label_path, self._repo_root)
        self._signals.done.emit(self._gen, commit)


# ── Main window ───────────────────────────────────────────────────────────────


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        setup_logging()
        self.setWindowTitle(f"{APP_NAME}  v{APP_VERSION}")

        self._dataset_root: Optional[Path] = None
        self._dataset_index: Optional[DatasetIndex] = None
        self._current_entry: Optional[ImageEntry] = None
        self._current_idx: int = 0
        self._dirty_map: dict[str, ImageAnnotations] = {}
        self._is_git_repo: bool = False
        self._git_root: Optional[Path] = None
        self._bg_thread: Optional[QThread] = None
        # Index loads still running, by generation. A replaced load winds down
        # (it is told to stop) and drops out when its worker finishes.
        self._loaders: dict[int, tuple[QThread, _DatasetIndexLoader]] = {}
        self._dataset_undo_stack: list[dict] = []

        self._build_ui()
        self._connect_signals()
        self._restore_layout()

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_top_bar())

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.setHandleWidth(3)

        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(0)
        self._file_explorer = FileExplorer()
        self._stats_panel = StatsPanel()
        self._stats_panel.setMinimumHeight(STATS_PANEL_MIN_HEIGHT)
        left_layout.addWidget(self._file_explorer, stretch=2)
        left_layout.addWidget(self._stats_panel, stretch=1)
        left_widget.setMinimumWidth(SIDEBAR_MIN_WIDTH)

        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)
        self._modality_selector = ModalitySelector()
        self._canvas = AnnotationCanvas()
        center_layout.addWidget(self._modality_selector)
        center_layout.addWidget(self._canvas, stretch=1)

        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)
        self._json_editor = JsonEditor()
        self._yaml_editor = YamlEditor()
        self._prof_widget = ProfWidget()
        self._right_splitter = QSplitter(Qt.Orientation.Vertical)
        # Top → bottom: data.yaml · Prof.'s workshop · JSON editor.
        self._right_splitter.addWidget(self._yaml_editor)
        self._right_splitter.addWidget(self._prof_widget)
        self._right_splitter.addWidget(self._json_editor)
        self._right_splitter.setStretchFactor(0, 2)  # YAML
        self._right_splitter.setStretchFactor(1, 2)  # Prof. (stretches with window)
        self._right_splitter.setStretchFactor(2, 5)  # JSON
        self._right_splitter.setCollapsible(0, False)
        self._right_splitter.setCollapsible(1, False)
        self._right_splitter.setCollapsible(2, False)
        # Sizes are applied in `_apply_proportional_sizes` once the window
        # has a concrete geometry (deferred to first showEvent).
        right_layout.addWidget(self._right_splitter)
        right_widget.setMinimumWidth(JSON_PANEL_MIN_WIDTH)

        self._splitter.addWidget(left_widget)
        self._splitter.addWidget(center_widget)
        self._splitter.addWidget(right_widget)
        self._splitter.setStretchFactor(0, SPLITTER_SIDEBAR_STRETCH)
        self._splitter.setStretchFactor(1, SPLITTER_CANVAS_STRETCH)
        self._splitter.setStretchFactor(2, SPLITTER_JSON_STRETCH)
        # Seed with screen-aware widths so the layout is reasonable even
        # before `_apply_proportional_sizes` runs on showEvent.
        screen = screen_for(self)
        seed_w = min(screen.width, max(WINDOW_MIN_WIDTH, screen.width - 80))
        sidebar_w, canvas_w, json_w = horizontal_splitter_sizes(seed_w)
        self._splitter.setSizes([sidebar_w, canvas_w, json_w])
        seed_h = min(screen.height, max(520, screen.height - 80))
        yaml_h, prof_h, json_h = right_splitter_sizes(seed_h)
        self._right_splitter.setSizes([yaml_h, prof_h, json_h])

        root_layout.addWidget(self._splitter, stretch=1)

        self._status_bar = StatusBar()
        self.setStatusBar(self._status_bar)

    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("top_bar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 0, 10, 0)
        layout.setSpacing(12)

        self._create_btn = QPushButton("Create New Dataset")
        self._create_btn.setObjectName("create_dataset_btn")
        layout.addWidget(self._create_btn)

        layout.addStretch()

        title = QLabel(APP_NAME)
        title.setObjectName("app_title")
        layout.addWidget(title)

        layout.addStretch()

        self._tutorial_btn = QPushButton("Tutorial")
        self._tutorial_btn.setObjectName("help_btn")
        layout.addWidget(self._tutorial_btn)

        self._keybindings_btn = QPushButton("Keybindings")
        self._keybindings_btn.setObjectName("help_btn")
        layout.addWidget(self._keybindings_btn)

        self._help_btn = QPushButton("Help")
        self._help_btn.setObjectName("help_btn")
        layout.addWidget(self._help_btn)

        return bar

    # ── Signal wiring ─────────────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._create_btn.clicked.connect(self._on_create_dataset)
        self._tutorial_btn.clicked.connect(self._replay_tutorial)
        self._keybindings_btn.clicked.connect(self._show_keybindings)
        self._help_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(APP_DOCS_URL)))

        # Ctrl+Del — bulk keypoint removal (replaces toolbar button)
        kpt_del_sc = QShortcut(QKeySequence("Ctrl+Del"), self)
        kpt_del_sc.activated.connect(self._on_bulk_kpt_edit)

        new_dataset_sc = QShortcut(QKeySequence("Ctrl+Shift+N"), self)
        new_dataset_sc.activated.connect(self._on_create_dataset)

        materialize_sc = QShortcut(QKeySequence("Ctrl+Shift+M"), self)
        materialize_sc.activated.connect(self._on_materialize_labels)

        filter_sc = QShortcut(QKeySequence("Ctrl+P"), self)
        filter_sc.activated.connect(self._file_explorer.focus_filter)

        self._file_explorer.file_selected.connect(self._on_entry_selected)
        self._file_explorer.open_folder_requested.connect(self._on_open_folder)
        # A filter changes which images the arrow keys reach, so the
        # prefetch window follows it.
        self._file_explorer.filter_changed.connect(lambda _f: self._schedule_prefetch_window())
        self._file_explorer.filter_finished.connect(self._canvas.setFocus)

        self._canvas.annotations_changed.connect(self._on_annotations_changed)
        self._canvas.instance_selected.connect(
            lambda ann, idx: self._json_editor.show_instance(ann, idx)
        )
        self._canvas.instance_deselected.connect(self._json_editor.clear_selection)
        self._canvas.save_requested.connect(self._on_save)
        self._canvas.image_loaded.connect(self._on_image_loaded)
        self._canvas.auto_annotate_triggered.connect(self._on_auto_annotate_single)
        self._canvas.navigate_next.connect(self._navigate_next)
        self._canvas.navigate_prev.connect(self._navigate_prev)
        self._canvas.undo_requested.connect(self._on_global_undo)

        self._modality_selector.modalities_changed.connect(self._canvas.set_visible_modalities)
        self._json_editor.annotation_edited.connect(self._on_json_edited)
        self._yaml_editor.yaml_saved.connect(self._on_yaml_saved)

        open_sc = QShortcut(QKeySequence("Ctrl+O"), self)
        open_sc.activated.connect(self._on_open_folder)

        save_sc = QShortcut(QKeySequence("Ctrl+S"), self)
        save_sc.activated.connect(
            lambda: self._canvas._save() if self._canvas._annotations else None
        )

        file_sc = QShortcut(QKeySequence("Ctrl+F"), self)
        file_sc.activated.connect(self._on_open_file)

        ctrl1 = QShortcut(QKeySequence("Ctrl+1"), self)
        ctrl1.activated.connect(
            lambda: self._modality_selector.set_modality_visible(
                Modality.BBOX,
                Modality.BBOX not in self._modality_selector.active_modalities(),
            )
        )
        ctrl2 = QShortcut(QKeySequence("Ctrl+2"), self)
        ctrl2.activated.connect(
            lambda: self._modality_selector.set_modality_visible(
                Modality.KEYPOINTS,
                Modality.KEYPOINTS not in self._modality_selector.active_modalities(),
            )
        )
        ctrl3 = QShortcut(QKeySequence("Ctrl+3"), self)
        ctrl3.activated.connect(
            lambda: self._modality_selector.set_modality_visible(
                Modality.SEGMENTATION,
                Modality.SEGMENTATION not in self._modality_selector.active_modalities(),
            )
        )

    # ── Folder / dataset opening ──────────────────────────────────────────────

    def _on_open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Dataset Root", str(Path.home()))
        if not folder:
            return
        self._open_dataset(Path(folder))

    def _on_open_file(self) -> None:
        from profannotate.utils.image import derive_label_path

        exts = " ".join(f"*{e}" for e in sorted(YOLO_IMAGE_EXTS))
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Single Image", str(Path.home()), f"Images ({exts})"
        )
        if not path:
            return

        from profannotate.core.dataset.loader import (
            NO_CLASSES,
            DatasetIndex,
            ImageEntry,
            read_label_classes,
        )

        img_path = Path(path)
        lbl_path = derive_label_path(img_path)
        # Detect the split from the file path so val/ files don't land under train/.
        parent_names = {p.name.lower() for p in img_path.parents}
        if YOLO_VAL_DIR in parent_names:
            split = YOLO_VAL_DIR
        else:
            split = YOLO_TRAIN_DIR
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

        self._leave_dataset(img_path.parent)
        self._dataset_root = img_path.parent
        self._dataset_index = index
        self._is_git_repo = False
        self._git_root = None

        self._file_explorer.load_index(index)
        self._stats_panel.set_index(index)
        self._yaml_editor.load(img_path.parent / "data.yaml")
        self._load_entry_by_index(0)

    def _open_dataset(self, root: Path, from_wizard: bool = False) -> None:  # noqa: C901
        try:
            subdirs = [p.name for p in root.iterdir() if p.is_dir()]
        except OSError as exc:
            ErrorDialog(
                f"I could not read that directory, Annotator:\n\n{exc}",
                self,
            ).exec()
            return
        unexpected = [d for d in subdirs if d not in ("images", "labels")]
        if unexpected:
            ErrorDialog(
                "Annotator, the directory structure here is not what I expected.\n\n"
                f"Unexpected folder(s) found: {', '.join(sorted(unexpected))}\n\n"
                "A proper dataset root must contain only:\n\n"
                "  root/\n"
                "  ├── images/\n"
                "  │     ├── train/\n"
                "  │     └── val/\n"
                "  └── labels/\n"
                "        ├── train/\n"
                "        └── val/\n\n"
                "Please correct the structure and return.",
                self,
            ).exec()
            return

        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog

        # External standard YOLO-seg datasets store bare polygons (no explicit
        # box). Detect and offer a one-time conversion to the tool's canonical
        # bbox-anchored form before indexing, so masks are never mis-parsed.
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
                    self,
                )
                if convert.exec() == convert.DialogCode.Accepted:
                    self._start_seg_convert(root)
                    return

        diag = diagnose_dataset(root)

        if diag.scenario == SCENARIO_EMPTY:
            ErrorDialog(
                "The folder appears to be empty, Annotator.\n\n"
                "No images or annotation files were found within. "
                "Perhaps verify the path and try again.",
                self,
            ).exec()
            return

        if diag.scenario == SCENARIO_LABELS_ONLY:
            ErrorDialog(
                "Annotation files are present, but the images are nowhere to be found, Annotator.\n\n"
                "Please select the directory that contains both the images and their labels.",
                self,
            ).exec()
            return

        if diag.scenario == SCENARIO_STRUCTURED_ALL_EMPTY:
            ErrorDialog(
                "The dataset structure exists, but the image directories are empty, Annotator.\n\n"
                "Populate images/train and images/val before proceeding — "
                "there is little to annotate without source material.",
                self,
            ).exec()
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
                self,
            )
            if dlg.exec() != dlg.DialogCode.Accepted:
                return
            wizard = DatasetWizard([root], root.parent, self)
            wizard.dataset_ready.connect(lambda p: self._open_dataset(Path(p), from_wizard=True))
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
                self,
            )
            if dlg.exec() == dlg.DialogCode.Accepted:
                self._start_reshuffle(root)
            else:
                self._start_index_load(root, flat=False, gen_yaml=True)
            return

        if diag.scenario == SCENARIO_STRUCTURED_LABELS_EMPTY:
            # The wizard already collected kpt + auto/manual choices and may have
            # legitimately produced a labels-free dataset (manual mode). Don't
            # re-prompt — just open it.
            if from_wizard:
                self._start_index_load(root, flat=False, gen_yaml=False)
                return
            # Label files are created on first save, so a dataset nobody has
            # saved a label in yet still looks like this on every open. Ask
            # only the first time it is opened on this machine (it has no
            # index cache yet), as the empty label files used to ensure.
            from profannotate.core.dataset.index_cache import has_cache

            if has_cache(root):
                self._start_index_load(root, flat=False, gen_yaml=True)
                return
            # Labels folder is empty for this dataset. Mirror the creation wizard:
            # ask which modalities first, then (only if Keypoints is chosen) which
            # keypoints, and finally the auto/manual choice.
            from profannotate.core.annotation.models import Modality
            from profannotate.ui.dialogs.modality_prompt import ModalityPrompt

            prompt = ModalityPrompt(
                "Select Modalities to Annotate", show_warning=False, parent=self
            )
            if prompt.exec() != prompt.DialogCode.Accepted:
                self._start_index_load(root, flat=False, gen_yaml=False)
                return
            modalities = prompt.selected_modalities()
            if not modalities:
                self._start_index_load(root, flat=False, gen_yaml=False)
                return

            if Modality.KEYPOINTS in modalities:
                # Existing names (if any) are preselected in the dialog.
                if not self._ensure_kpt_config_for_root(root, force=True):
                    return
            else:
                # Keypoints not wanted — don't re-prompt for them after the load.
                self._suppress_fresh_kpt_prompt = True

            dlg = ConfirmDialog(
                "No Annotations Found",
                f"The dataset carries {diag.total_structured_images} image(s) "
                f"but not a single annotation, Annotator. A blank canvas awaits.\n\n"
                f"Shall I run the auto-annotator across all images now? "
                f"You may always refine the results manually afterwards — "
                f"the machine lays the groundwork, the expert perfects it.",
                "> Yes, auto-annotate",
                "No, I will annotate manually",
                self,
            )
            if dlg.exec() == dlg.DialogCode.Accepted:
                self._start_bulk_auto_annotate(root, modalities)
            else:
                self._start_index_load(root, flat=False, gen_yaml=False)
            return

        self._start_index_load(root, flat=False, gen_yaml=True)

    def _start_reshuffle(self, root: Path) -> None:
        from datetime import datetime

        dest = root.parent / (root.name + "_reshuffled")
        if dest.exists():
            dest = (
                root.parent / f"{root.name}_reshuffled_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )

        self._progress_dlg = self._make_progress_dialog(
            title="Reshuffling the dataset, Annotator.",
            subtitle=(
                "I will balance the splits and seal the new data.yaml. "
                "Watch the runes — they record every step."
            ),
        )
        self._progress_dlg.show()

        self._bg_thread = QThread()
        self._bg_worker = _ReshuffleWorker(root, dest)
        self._bg_worker.moveToThread(self._bg_thread)
        self._bg_thread.started.connect(self._bg_worker.run)
        self._bg_worker.log_line.connect(self._on_reshuffle_log, Qt.ConnectionType.QueuedConnection)
        self._bg_worker.finished.connect(
            self._on_reshuffle_done, Qt.ConnectionType.QueuedConnection
        )
        self._bg_worker.failed.connect(self._on_bg_error, Qt.ConnectionType.QueuedConnection)
        self._bg_worker.finished.connect(self._bg_thread.quit)
        self._bg_worker.failed.connect(self._bg_thread.quit)
        self._bg_thread.finished.connect(self._bg_thread.deleteLater)
        self._bg_thread.start()

    def _on_reshuffle_log(self, message: str, state: str) -> None:
        if getattr(self, "_progress_dlg", None) is None:
            return
        self._progress_dlg.status(message, state)

    def _on_reshuffle_done(self, new_root: Path) -> None:
        self._close_progress_dialog()
        self._start_index_load(new_root, flat=False, gen_yaml=False)

    def _start_seg_convert(self, root: Path) -> None:
        self._progress_dlg = self._make_progress_dialog(
            title="Converting segmentation labels, Annotator.",
            subtitle=(
                "I am deriving a bounding box for every polygon and sealing the "
                "dataset as keypoint-free. This runs once."
            ),
        )
        self._progress_dlg.show()

        self._bg_thread = QThread()
        self._bg_worker = _SegConvertWorker(root)
        self._bg_worker.moveToThread(self._bg_thread)
        self._bg_thread.started.connect(self._bg_worker.run)
        self._bg_worker.log_line.connect(self._on_reshuffle_log, Qt.ConnectionType.QueuedConnection)
        self._bg_worker.finished.connect(
            self._on_seg_convert_done, Qt.ConnectionType.QueuedConnection
        )
        self._bg_worker.failed.connect(self._on_bg_error, Qt.ConnectionType.QueuedConnection)
        self._bg_worker.finished.connect(self._bg_thread.quit)
        self._bg_worker.failed.connect(self._bg_thread.quit)
        self._bg_thread.finished.connect(self._bg_thread.deleteLater)
        self._bg_thread.start()

    def _on_seg_convert_done(self, root: Path) -> None:
        self._close_progress_dialog()
        # Canonical labels + kpt_shape:[0,3] are now on disk → load normally.
        self._start_index_load(root, flat=False, gen_yaml=False)

    def _start_bulk_auto_annotate(self, root: Path, modalities: "set[Modality]") -> None:
        # Modalities are chosen by the caller before this point.
        self._progress_dlg = self._make_progress_dialog(
            title="Auto-annotating the dataset, Annotator.",
            subtitle=(
                "I shall conjure labels for every image in turn. "
                "This may take a while — patience is the truest craft."
            ),
        )
        self._progress_dlg.add_log("Loading the inference engine…", "active")
        self._progress_dlg.show()

        self._aa_thread = QThread()
        from profannotate.core.dataset.yaml_handler import load_yaml as _load_yaml_for_kpts

        yaml_data = _load_yaml_for_kpts(root)
        bulk_kpt_names = yaml_data.get("keypoint_names")
        if not (isinstance(bulk_kpt_names, list) and bulk_kpt_names):
            bulk_kpt_names = None
        self._aa_worker = _BulkAutoAnnotateWorker(root, modalities, bulk_kpt_names)
        self._aa_worker.moveToThread(self._aa_thread)
        self._aa_thread.started.connect(self._aa_worker.run)
        self._aa_worker.progress.connect(
            self._on_bulk_annotate_progress,
            Qt.ConnectionType.QueuedConnection,
        )
        self._aa_worker.status.connect(
            self._on_index_status,
            Qt.ConnectionType.QueuedConnection,
        )
        self._aa_worker.finished.connect(
            lambda: self._on_bulk_annotate_done(root),
            Qt.ConnectionType.QueuedConnection,
        )
        self._aa_worker.failed.connect(self._on_bg_error, Qt.ConnectionType.QueuedConnection)
        self._aa_worker.finished.connect(self._aa_thread.quit)
        self._aa_worker.failed.connect(self._aa_thread.quit)
        self._aa_thread.finished.connect(self._aa_thread.deleteLater)
        self._aa_thread.start()

    def _on_bulk_annotate_progress(self, name: str) -> None:
        if getattr(self, "_progress_dlg", None) is None:
            return
        # Mark the previous "loading engine" line as done on the first progress.
        self._progress_dlg.update_log("Loading the inference engine…", "done")
        self._progress_dlg.status(f"Annotating  {name}", "active")

    def _on_bulk_annotate_done(self, root: Path) -> None:
        if getattr(self, "_progress_dlg", None) is not None:
            self._progress_dlg.status("All images annotated — sealing labels…", "done")
        self._close_progress_dialog()
        self._start_index_load(root, flat=False, gen_yaml=False)

    def _stop_worker_threads(self, timeout_ms: int = 3000) -> None:
        """Cooperatively stop any live background threads. Long-running workers
        check their `_stop` flag between items; then quit + bounded wait. A
        QThread wrapper GC'd while its thread runs hard-aborts the process."""
        for thread, worker in list(self._loaders.values()):
            worker._stop = True
            try:
                if thread.isRunning():
                    thread.quit()  # takes effect once the worker returns
                    thread.wait(timeout_ms)
            except RuntimeError:
                pass  # already deleted via deleteLater
        for wattr, tattr in (
            ("_aa_worker", "_aa_thread"),
            ("_ai_worker", "_ai_thread"),
            ("_bg_worker", "_bg_thread"),
        ):
            worker = getattr(self, wattr, None)
            if worker is not None:
                worker._stop = True
            thread = getattr(self, tattr, None)
            if thread is None:
                continue
            try:
                if thread.isRunning():
                    thread.quit()
                    thread.wait(timeout_ms)
            except RuntimeError:
                pass  # C++ object already deleted via deleteLater

    def _start_index_load(self, root: Path, flat: bool, gen_yaml: bool) -> None:
        # Loads of a previously opened dataset (or an earlier load of this
        # one) would keep sending entries and classes into the new state.
        same_root: list[threading.Event] = []
        for _thread, old in self._loaders.values():
            old._stop = True
            if Path(old._root).resolve() == Path(root).resolve():
                same_root.append(old.done)
        self._leave_dataset(root)
        self._dataset_root = root
        self._dataset_index = None
        self._current_entry = None
        self._current_idx = 0
        self._dataset_read_only = False

        if getattr(self, "_progress_dlg", None) is None:
            self._progress_dlg = self._make_progress_dialog(
                title="Reading the dataset, Annotator.",
                subtitle="Streaming entries — the index will populate progressively.",
            )
            self._progress_dlg.show()
        self._progress_dlg.status("Indexing dataset…", "active")

        self._load_gen = gen = getattr(self, "_load_gen", 0) + 1
        # Parented, so Qt owns the thread: dropping the Python reference while
        # it winds down is safe, and deleteLater frees it once it has finished.
        thread = QThread(self)
        worker = _DatasetIndexLoader(root, flat=flat, gen_yaml=gen_yaml, gen=gen)
        worker.pace_classes()
        worker.wait_for(same_root)
        self._loaders[gen] = (thread, worker)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        queued = Qt.ConnectionType.QueuedConnection
        worker.config_ready.connect(self._on_index_config, queued)
        worker.chunk_ready.connect(self._on_index_chunk, queued)
        worker.index_complete.connect(self._on_index_finished, queued)
        worker.classes_ready.connect(self._on_index_classes, queued)
        worker.status.connect(self._on_index_status, queued)
        worker.read_only.connect(self._on_dataset_read_only, queued)
        worker.failed.connect(self._on_index_failed, queued)
        worker.finished.connect(self._on_loader_finished, queued)
        # quit() is thread-safe, so this may run on the worker thread.
        worker.finished.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _on_loader_finished(self, gen: int) -> None:
        self._loaders.pop(gen, None)

    def _on_index_failed(self, gen: int, msg: str) -> None:
        if gen != self._load_gen:
            logger.warning("A replaced index load failed: %s", msg)
            return
        self._on_bg_error(msg)

    def _on_index_status(self, message: str) -> None:
        if getattr(self, "_progress_dlg", None) is None:
            return
        self._progress_dlg.add_log(message, "done")

    def _on_dataset_read_only(self) -> None:
        # Flag now; surface the message once indexing finishes and the progress
        # dialog has closed (avoids stacking a modal over the progress overlay).
        self._dataset_read_only = True
        if getattr(self, "_progress_dlg", None) is not None:
            self._progress_dlg.add_log("Dataset is read-only — labels can't be saved.", "error")

    def _on_index_config(self, gen: int, config: DatasetConfig) -> None:
        """A load's data.yaml config: start the dataset's (empty) index."""
        if gen != self._load_gen:
            return  # a load that has since been replaced
        index = new_index(self._dataset_root)
        index.apply_config(config)
        self._dataset_index = index
        # Grey out the Keypoints toggle for a keypoint-free dataset (N == 0) so it
        # can't be enabled — keypoints cannot be represented there.
        self._modality_selector.set_modality_enabled(Modality.KEYPOINTS, index.num_keypoints > 0)
        self._file_explorer.load_index(index)
        self._stats_panel.set_index(index)

    def _on_index_chunk(self, gen: int, chunk: list) -> None:
        """Entries streamed in: the index, the explorer rows and the stats
        all grow here, on the GUI thread."""
        index = self._dataset_index
        if gen != self._load_gen or index is None:
            return
        index.extend(chunk)
        self._file_explorer.append_entries(chunk)
        self._stats_panel.refresh()
        if getattr(self, "_progress_dlg", None) is not None:
            self._progress_dlg.status(f"Indexed {index.total} images…", "active")
        if self._current_entry is None and index.entries:
            # First chunk: show the first image right away.
            self._yaml_editor.load(self._dataset_root / "data.yaml")
            self._load_entry_by_index(0)

    def _on_index_classes(self, gen: int, batch: list) -> None:
        """Class histograms the index cache didn't have, read by the loader
        after the last chunk."""
        index = self._dataset_index
        if gen != self._load_gen or index is None:
            return
        if index.fill_classes(batch):
            if index.classes_pending:
                self._stats_panel.refresh_soon()
            else:
                self._stats_panel.refresh()  # the final counts, at once

    def _on_index_finished(self, gen: int) -> None:
        """Every entry of the load is in the index."""
        loader = self._loaders.get(gen)
        if loader is not None:
            loader[1].index_taken()  # the loader may read class histograms now
        index = self._dataset_index
        if gen != self._load_gen or index is None:
            return
        if getattr(self, "_progress_dlg", None) is not None:
            self._progress_dlg.status(f"Indexed {index.total} images…", "done")
        self._close_progress_dialog()

        yaml_path = self._dataset_root / "data.yaml"

        # Foreign dataset whose keypoint count couldn't be resolved from geometry
        # (masks present) — ask once and persist, so the format is never guessed.
        if index.kpt_config_needs_prompt:
            self._prompt_kpt_count_for_ambiguous_dataset()

        suppress_kpt = getattr(self, "_suppress_fresh_kpt_prompt", False)
        self._suppress_fresh_kpt_prompt = False
        if (
            index.kpt_config_synthesized
            and index.num_keypoints > 0
            and index.annotated_count == 0
            and not suppress_kpt
        ):
            self._prompt_kpt_selection_for_fresh_dataset()

        self._yaml_editor.load(yaml_path)
        self._is_git_repo = is_git_repo(self._dataset_root)
        self._git_root = find_repo_root(self._dataset_root) if self._is_git_repo else None
        self._stats_panel.refresh()

        if self._current_entry is None and index.entries:
            self._load_entry_by_index(0)

        self._offer_session_recovery()

        if getattr(self, "_dataset_read_only", False):
            self._dataset_read_only = False
            ErrorDialog(
                "This dataset rests on read-only ground, Annotator.\n\n"
                "I cannot conjure label files here, nor will your annotations "
                "persist when saved. You may view and mark up freely, but to "
                "commit your work, copy the dataset to a writable location first.",
                self,
            ).exec()

    def _prompt_kpt_count_for_ambiguous_dataset(self) -> None:
        """Foreign dataset with masks but no declared keypoint count. Ask whether
        it uses keypoints (and how many), then persist to data.yaml so it is
        resolved once and for all."""
        from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml
        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog
        from profannotate.ui.dialogs.kpt_selection_dialog import KptSelectionDialog

        idx = self._dataset_index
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
            self,
        )
        if uses_kpts.exec() == uses_kpts.DialogCode.Accepted:
            dlg = KptSelectionDialog(self, preselected=None)
            if dlg.exec() != dlg.DialogCode.Accepted:
                return  # cancelled — leave unresolved; will ask again next open
            names = dlg.selected_names()
            if not names:
                return
            count = len(names)
        else:
            names, count = [], 0

        idx.active_keypoint_names = names
        idx._keypoint_count = count
        idx.kpt_config_needs_prompt = False
        data = load_yaml(self._dataset_root)
        data["kpt_shape"] = [count, 3]
        if names:
            data["keypoint_names"] = names
        else:
            data.pop("keypoint_names", None)
        save_yaml(self._dataset_root, data)
        self._modality_selector.set_modality_enabled(Modality.KEYPOINTS, count > 0)

    def _prompt_kpt_selection_for_fresh_dataset(self) -> None:
        from profannotate.core.dataset.yaml_handler import load_yaml, save_yaml
        from profannotate.ui.dialogs.kpt_selection_dialog import KptSelectionDialog

        dlg = KptSelectionDialog(self, preselected=self._dataset_index.active_keypoint_names)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        names = dlg.selected_names()
        if not names:
            return
        self._dataset_index.active_keypoint_names = names
        self._dataset_index.kpt_config_synthesized = False
        data = load_yaml(self._dataset_root)
        data["kpt_shape"] = [len(names), 3]
        data["keypoint_names"] = names
        save_yaml(self._dataset_root, data)

    def _ensure_kpt_config_for_root(self, root: Path, force: bool = False) -> bool:
        """Make sure data.yaml at `root` has a keypoint_names entry.

        If `force` is True the prompt is always shown (used for empty-labels
        datasets where the annotator must explicitly decide regardless of any
        existing yaml). Otherwise an existing recorded keypoint_names short-
        circuits the dialog.
        Returns False if the user cancels (caller should abort).
        """
        from profannotate.core.dataset.yaml_handler import generate_yaml, load_yaml, save_yaml
        from profannotate.ui.dialogs.kpt_selection_dialog import KptSelectionDialog

        yaml_path = root / "data.yaml"
        existing = load_yaml(root) if yaml_path.exists() else {}
        names = existing.get("keypoint_names")
        if not force and isinstance(names, list) and names:
            return True

        preselected = names if isinstance(names, list) and names else None
        dlg = KptSelectionDialog(self, preselected=preselected)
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

    def _on_bg_error(self, msg: str) -> None:
        self._set_loading(False)
        self._close_progress_dialog()
        ErrorDialog(
            f"Something went wrong, Annotator. The details are as follows:\n\n{msg}",
            self,
        ).exec()

    def _set_loading(self, loading: bool, message: str = "") -> None:
        self._canvas.setEnabled(not loading)
        self._file_explorer.setEnabled(not loading)
        if loading:
            self._status_bar.showMessage(f"⟳  {message}")
        else:
            self._status_bar.clearMessage()

    # ── Debounced autosave ───────────────────────────────────────────────────

    def _schedule_autosave(self) -> None:
        """Restart the debounce timer. Actual session write happens 600 ms
        after the last annotation change — so a continuous drag/edit batch
        produces exactly one write instead of dozens."""
        from PySide6.QtCore import Qt as _Qt
        from PySide6.QtCore import QTimer

        timer = getattr(self, "_autosave_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setTimerType(_Qt.TimerType.CoarseTimer)
            timer.setInterval(600)
            timer.timeout.connect(self._flush_autosave)
            self._autosave_timer = timer
        timer.start()

    def _flush_autosave(self) -> None:
        if self._dataset_root and self._dirty_map:
            save_session(self._dataset_root, self._dirty_map)

    # ── Prof. progress-dialog helpers ────────────────────────────────────────

    def _make_progress_dialog(self, title: str, subtitle: str):
        from profannotate.ui.dialogs.prof_progress_dialog import ProfProgressDialog

        return ProfProgressDialog(title=title, subtitle=subtitle, parent=self)

    def _close_progress_dialog(self) -> None:
        dlg = getattr(self, "_progress_dlg", None)
        if dlg is None:
            return
        self._progress_dlg = None
        try:
            dlg.accept()
            # Every load makes a new one; a hidden one left behind piles up
            # and can linger as Qt's "active window" (see dialog_parent).
            dlg.deleteLater()
        except RuntimeError:
            pass

    def _show_keybindings(self) -> None:
        from profannotate.ui.dialogs.keybindings_dialog import KeybindingsDialog

        KeybindingsDialog(self).exec()

    def _ensure_tutorial(self) -> "object":
        if getattr(self, "_tutorial", None) is None:
            from profannotate.ui.tutorial import TutorialWalkthrough

            self._tutorial = TutorialWalkthrough(self)
        return self._tutorial

    def maybe_show_first_run_tutorial(self) -> None:
        """Public entry-point called from main.py once the splash dismisses.
        Shows the tutorial only if the annotator hasn't seen it yet."""
        from profannotate.utils.prefs import get_pref

        if get_pref("tutorial_seen", False):
            return
        self._ensure_tutorial().start()

    def _replay_tutorial(self) -> None:
        """Triggered by the 'Tutorial' top-bar button."""
        self._ensure_tutorial().start()

    def _on_create_dataset(self) -> None:
        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog

        folders: list[Path] = []

        first = QFileDialog.getExistingDirectory(self, "Select Dataset Directory", str(Path.home()))
        if not first:
            return
        folders.append(Path(first))

        while True:
            dlg = ConfirmDialog(
                "Add Another Source?",
                f"You have selected {len(folders)} source(s) so far.\n\n"
                "Shall we include another source directory, Annotator? "
                "Multiple sources will be randomly mixed into a single dataset.",
                "> Yes, add another source",
                "No, proceed with these",
                self,
            )
            if dlg.exec() != dlg.DialogCode.Accepted:
                break
            extra = QFileDialog.getExistingDirectory(
                self, "Select Additional Dataset Directory", str(Path.home())
            )
            if extra:
                folders.append(Path(extra))

        wizard = DatasetWizard(folders, folders[0].parent, self)
        wizard.dataset_ready.connect(lambda p: self._open_dataset(Path(p), from_wizard=True))
        wizard.exec()

    # ── Entry navigation ──────────────────────────────────────────────────────

    def _on_entry_selected(self, entry: ImageEntry) -> None:
        if self._dataset_index is None:
            return
        gidx = self._dataset_index.gidx_of(entry)
        if gidx is not None:
            self._load_entry_by_index(gidx)

    def _load_entry_by_index(self, idx: int) -> None:
        if self._dataset_index is None:
            return
        entries = self._dataset_index.entries
        if not entries:
            return
        idx = max(0, min(idx, len(entries) - 1))
        if (
            idx == self._current_idx
            and self._current_entry is not None
            and self._current_entry is entries[idx]
        ):
            return
        if not self._autosave_current():
            # Violations shown; stay on the image so they can be fixed. A
            # click in the explorer already moved its highlight: put it back.
            self._file_explorer.set_current(self._current_entry)
            return
        self._current_idx = idx
        self._current_entry = entries[idx]
        self._file_explorer.set_current(self._current_entry)
        self._canvas.set_nav_label(idx + 1, len(entries))
        nk = self._dataset_index.num_keypoints
        names = (
            self._dataset_index.active_keypoint_names
            if self._dataset_index.active_keypoint_names
            else None
        )
        self._canvas.load_entry(
            self._current_entry,
            num_keypoints=nk,
            active_kpt_names=names,
            unsaved=self._dirty_map.get(self._current_entry.image_path),
        )
        self._schedule_prefetch_window()

    def _nav_list(self, entry: ImageEntry) -> tuple[list[ImageEntry], int, bool] | None:
        """The list the arrow keys and the prefetch window move through, and
        `entry`'s place in it: `(rows, pos, exact)`.

        While the explorer is filtered, that is the filter's rows of the
        entry's split, so stepping visits only the images listed; otherwise
        the whole split. If the filter hides `entry`, `exact` is False and
        `pos` is where it would sit (the first listed image after it)."""
        found = self._file_explorer.visible_position(entry)
        if found is not None:
            return found
        if self._dataset_index is None:
            return None
        sp = self._dataset_index.split_position(entry)
        return None if sp is None else (sp[0], sp[1], True)

    def _step_within_split(self, delta: int) -> None:
        if self._dataset_index is None or self._current_entry is None:
            return
        nav = self._nav_list(self._current_entry)
        if nav is None or not nav[0]:
            return
        rows, pos, exact = nav
        if not exact and delta > 0:
            delta -= 1  # rows[pos] already lies after the hidden current image
        nxt = rows[(pos + delta) % len(rows)]
        if nxt is not self._current_entry:
            self._load_entry_by_index(nxt.gidx)

    def _navigate_next(self) -> None:
        self._step_within_split(1)

    def _navigate_prev(self) -> None:
        self._step_within_split(-1)

    def _schedule_prefetch_window(self, half: int = 10) -> None:
        """Tell the canvas to load the ±`half` neighbours the arrow keys
        would reach (see `_nav_list`) into its RGB cache. Wraps around at the
        ends so a sliding window keeps following the user's position."""
        if self._dataset_index is None or self._current_entry is None:
            return
        nav = self._nav_list(self._current_entry)
        if nav is None or not nav[0]:
            return
        rows, pos, _exact = nav
        n = len(rows)
        paths: list[str] = []
        for d in range(1, min(half, n) + 1):
            paths.append(rows[(pos + d) % n].image_path)
            paths.append(rows[(pos - d) % n].image_path)
        self._canvas.prefetch_paths(paths)

    # ── Canvas callbacks ──────────────────────────────────────────────────────

    def _on_image_loaded(self, path: str, w: int, h: int, corrupted: bool, annotated: bool) -> None:
        filename = Path(path).name
        self._status_bar.update_image_info(filename, w, h, corrupted, annotated)
        self._status_bar.update_git_info(None)
        if self._is_git_repo and self._current_entry:
            sigs = getattr(self, "_git_signals", None)
            if sigs is None:
                sigs = self._git_signals = _GitLookupSignals()
                sigs.done.connect(self._on_git_lookup_done, Qt.ConnectionType.QueuedConnection)
            self._git_gen = getattr(self, "_git_gen", 0) + 1
            QThreadPool.globalInstance().start(
                _GitLookupTask(self._git_gen, self._current_entry.label_path, self._git_root, sigs)
            )

    def _on_git_lookup_done(self, gen: int, commit) -> None:
        # Drop stale results — the user may have navigated past this image.
        if gen == getattr(self, "_git_gen", 0):
            self._status_bar.update_git_info(commit)

    def _on_annotations_changed(self, ann: ImageAnnotations) -> None:
        self._dirty_map[ann.image_path] = ann
        self._json_editor.set_annotations(ann)
        self._file_explorer.mark_unsaved(ann.image_path)
        if self._dataset_root:
            # Debounce: the previous code called save_session on every
            # annotation tick (e.g. every mouse-move while dragging a kpt),
            # which JSON-serialised + wrote the entire dirty map each time.
            # Defer the actual write so we only do it once the user pauses.
            self._schedule_autosave()

    def _on_save(self, ann: ImageAnnotations) -> None:
        self._dirty_map.pop(ann.image_path, None)
        self._mark_written(ann)
        if not self._dirty_map and self._dataset_root:
            clear_session(self._dataset_root)
        if self._json_editor._selected_idx is not None:
            self._json_editor._refresh_display(force=True)

    def _mark_written(self, ann: ImageAnnotations) -> None:
        """`ann` was just written to its label file: update the explorer row,
        the index's annotated and per-class counts, and the stats."""
        self._file_explorer.mark_saved(
            ann.image_path,
            has_label=len(ann.instances) > 0,
            classes=class_histogram(i.class_id for i in ann.instances),
        )
        self._stats_panel.refresh()

    def _on_yaml_saved(self, _text: str) -> None:
        """data.yaml edited in the side panel: class names may have changed."""
        if self._dataset_index is None or self._dataset_root is None:
            return
        from profannotate.core.dataset.yaml_handler import class_names_of, load_yaml

        self._dataset_index.class_names = class_names_of(load_yaml(self._dataset_root))
        self._stats_panel.refresh()

    # ── AutoSave Helper ───────────────────────────────────────────────────────

    def _autosave_current(self, *, block_on_invalid: bool = True) -> bool:
        """Write the canvas's unsaved edits before it shows something else.

        Everything is keyed on the canvas's own annotations, not on
        `_current_entry`: while a load is in flight the two differ, and the
        old code marked the wrong image as saved.

        Edits that fail the Ctrl+S bbox check are never written. They stay in
        the dirty map (and so in the crash session). With `block_on_invalid`
        the violations are shown and False is returned, so navigation stops on
        the image until they are fixed. A failed write (read-only dataset)
        also keeps the edits in the dirty map, but does not block.
        """
        if self._current_entry is None:
            return True
        ann = self._canvas._annotations
        if ann is None or not self._canvas.is_dirty():
            return True
        name = Path(ann.image_path).name

        violations = self._canvas.find_violations()
        if violations:
            self._dirty_map[ann.image_path] = ann
            self._file_explorer.mark_unsaved(ann.image_path)
            if block_on_invalid:
                self._canvas.show_violations(violations)
                return False
            return True

        from profannotate.core.annotation.writer import write_label_file

        if not write_label_file(ann, self._canvas._num_keypoints):
            self._dirty_map[ann.image_path] = ann
            self._file_explorer.mark_unsaved(ann.image_path)
            self._status_bar.showMessage(f"✗  Could not save {name}; kept as unsaved", 4000)
            return True

        self._canvas.mark_saved()
        self._mark_written(ann)
        self._dirty_map.pop(ann.image_path, None)
        if not self._dirty_map and self._dataset_root:
            clear_session(self._dataset_root)
        self._status_bar.showMessage(f"✓  Auto-saved {name}", 2000)
        return True

    # ── Dataset switch + crash recovery ───────────────────────────────────────

    def _leave_dataset(self, new_root: Path) -> None:
        """Before opening `new_root`, flush the open dataset's unsaved work.

        Reopening the same root (e.g. after a bulk keypoint edit) keeps the
        in-memory edits as they are. Switching to another dataset writes the
        canvas's edits if they are valid and parks anything left over in the
        old dataset's crash session, so it can be recovered on its next open
        instead of leaking into the new dataset's session.
        """
        old_root = self._dataset_root
        if old_root is None or Path(new_root) == Path(old_root):
            return
        timer = getattr(self, "_autosave_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
        self._autosave_current(block_on_invalid=False)
        if self._dirty_map:
            save_session(old_root, self._dirty_map)
        self._dirty_map = {}

    def _offer_session_recovery(self) -> None:
        """Ask whether to restore edits from a crash session for this dataset.

        Accept: the edits go back into the dirty map, are flagged unsaved in
        the explorer and replace the on-disk label whenever their image is
        shown (the current image is reloaded). Reject: the session is dropped.
        Edits already held in memory are newer than the session copy and are
        never replaced.
        """
        root = self._dataset_root
        if root is None:
            return
        recovered = load_session(root)
        if not recovered:
            return
        pending = {
            path: ann
            for path, ann in recovered.items()
            if path not in self._dirty_map and Path(path).exists()
        }
        if not pending:
            return

        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog

        n = len(pending)
        noun = "image" if n == 1 else "images"
        dlg = ConfirmDialog(
            "Recover Unsaved Work?",
            f"Annotator, your last session ended before {n} {noun} were saved.\n\n"
            "Shall I restore those edits? They will be marked unsaved until you "
            "save them or move on. Discarding keeps the labels on disk as they are.",
            confirm_text=f"> Recover {n} {noun}",
            cancel_text="Discard them",
            parent=self,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            if self._dirty_map:
                save_session(root, self._dirty_map)
            else:
                clear_session(root)
            return

        self._dirty_map.update(pending)
        for path in pending:
            self._file_explorer.mark_unsaved(path)
        save_session(root, self._dirty_map)
        cur = self._current_entry
        if cur is not None and cur.image_path in pending and not self._canvas.is_dirty():
            self._canvas.load_entry(
                cur,
                num_keypoints=self._dataset_index.num_keypoints,
                active_kpt_names=self._dataset_index.active_keypoint_names or None,
                unsaved=pending[cur.image_path],
            )
        self._status_bar.showMessage(f"Recovered {n} unsaved {noun}.", 4000)

    # ── Global undo ───────────────────────────────────────────────────────────

    def _on_global_undo(self) -> None:
        if self._dataset_undo_stack:
            originals = self._dataset_undo_stack.pop()
            try:
                for path, content in originals.items():
                    atomic_write_text(path, content)
            except OSError as exc:
                ErrorDialog(
                    f"I could not restore the previous label files, Annotator:\n\n{exc}",
                    self,
                ).exec()
                return
            # Unsaved edits made after the operation have the operation's
            # layout (e.g. 14 keypoints); writing them over the restored
            # files would undo the undo.
            restored = {str(p) for p in originals}
            for img, ann in list(self._dirty_map.items()):
                if ann.label_path in restored:
                    del self._dirty_map[img]
            if self._dataset_root:
                # The operation may have changed kpt_shape: re-read data.yaml
                # and the labels, exactly as after the operation itself. Only
                # reloading the canvas left the index on the old keypoint
                # count, so 19-kpt lines were parsed as 13 kpts + a mask.
                self._start_index_load(self._dataset_root, flat=False, gen_yaml=False)
            self._status_bar.showMessage("Dataset operation undone.")
        else:
            self._canvas._undo_action()

    # ── Bulk keypoint removal (Ctrl+Del) ──────────────────────────────────────

    def _on_bulk_kpt_edit(self) -> None:
        if self._dataset_root is None:
            self._status_bar.showMessage(
                "No dataset loaded — open a dataset before using bulk keypoint removal.", 3000
            )
            return
        from profannotate.ui.dialogs.kpt_bulk_edit_dialog import KptBulkEditDialog

        dlg = KptBulkEditDialog(self._dataset_root, self)
        dlg.dataset_updated.connect(self._on_bulk_kpt_done)
        dlg.exec()

    def _on_bulk_kpt_done(self, originals: dict) -> None:
        self._dataset_undo_stack.append(originals)
        self._start_index_load(self._dataset_root, flat=False, gen_yaml=False)

    # ── Empty label files for training (Ctrl+Shift+M) ─────────────────────────

    def _on_materialize_labels(self) -> None:
        """Opening a dataset no longer creates a label file per image (that
        was up to 100k files on a first open); a label is written when its
        image is first saved. Tools that want one file per image get them
        from here, on request."""
        root, index = self._dataset_root, self._dataset_index
        if root is None or index is None:
            self._status_bar.showMessage("No dataset loaded — open a dataset first.", 3000)
            return
        from profannotate.ui.dialogs.confirm_dialog import ConfirmDialog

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
            self,
        )
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        sigs = getattr(self, "_materialize_signals", None)
        if sigs is None:
            sigs = self._materialize_signals = _MaterializeSignals()
            sigs.done.connect(self._on_materialize_done, Qt.ConnectionType.QueuedConnection)
            sigs.failed.connect(self._on_bg_error, Qt.ConnectionType.QueuedConnection)
        self._status_bar.showMessage("⟳  Creating empty label files…")
        QThreadPool.globalInstance().start(_MaterializeTask(root, sigs))

    def _on_materialize_done(self, root: str, created: int) -> None:
        noun = "file" if created == 1 else "files"
        self._status_bar.showMessage(
            f"✓  Created {created} empty label {noun} in {Path(root).name}.", 5000
        )

    # ── JSON editing ──────────────────────────────────────────────────────────

    def _on_json_edited(self, json_text: str) -> None:
        import json as _json

        try:
            data = _json.loads(json_text)
            from profannotate.core.annotation.models import (
                Annotation,
                BBox,
                Keypoint,
                SegmentationMask,
            )

            if self._current_entry is None or self._canvas._annotations is None:
                return
            selected_idx = self._json_editor._selected_idx
            if selected_idx is None:
                return
            ann = self._canvas._annotations
            if selected_idx >= len(ann.instances):
                return

            a = Annotation(class_id=data.get("class", 0))
            if "bbox" in data:
                b = data["bbox"]
                a.bbox = BBox(b["cx"], b["cy"], b["w"], b["h"])
            if "keypoints" in data:
                a.keypoints = [
                    Keypoint(k["x"], k["y"], k.get("v", 2)) if k is not None else None
                    for k in data["keypoints"]
                ]
            if "mask" in data:
                a.mask = SegmentationMask(points=[tuple(p) for p in data["mask"]["points"]])

            ann.instances[selected_idx] = a
            self._canvas.set_annotations(ann)
        except Exception:
            pass

    # ── Auto-annotate single image ────────────────────────────────────────────

    def _on_auto_annotate_single(self) -> None:
        if self._current_entry is None:
            return
        prompt = AutoAnnotatePrompt(self)
        if prompt.exec() != prompt.DialogCode.Accepted:
            return
        modalities = prompt.selected_modalities()
        if not modalities:
            return
        # A keypoint-free dataset (N == 0) cannot store keypoints — drop them from
        # the request so the accepted result stays consistent with the dataset.
        if self._dataset_index is not None and self._dataset_index.num_keypoints == 0:
            modalities = modalities - {Modality.KEYPOINTS}

        img_name = Path(self._current_entry.image_path).name
        self._progress_dlg = self._make_progress_dialog(
            title="Auto-annotating this image, Annotator.",
            subtitle=(
                "I shall examine the pixels and propose annotations. "
                "You may accept or reject the result when I am done."
            ),
        )
        self._progress_dlg.add_log("Loading the inference engine…", "active")
        self._progress_dlg.add_log(f"Examining  {img_name}", "active")
        self._progress_dlg.show()

        self._ai_thread = QThread()
        active_kpt_names = (
            self._dataset_index.active_keypoint_names
            if self._dataset_index and self._dataset_index.active_keypoint_names
            else None
        )
        self._ai_worker = _SingleAutoAnnotateWorker(
            self._current_entry, modalities, active_kpt_names
        )
        self._ai_worker.moveToThread(self._ai_thread)
        self._ai_thread.started.connect(self._ai_worker.run)
        self._ai_worker.done.connect(self._on_auto_done, Qt.ConnectionType.QueuedConnection)
        self._ai_worker.failed.connect(
            self._on_auto_annotate_failed, Qt.ConnectionType.QueuedConnection
        )
        self._ai_worker.done.connect(self._ai_thread.quit)
        self._ai_worker.failed.connect(self._ai_thread.quit)
        self._ai_thread.finished.connect(self._ai_thread.deleteLater)
        self._ai_thread.start()
        # Lock canvas + explorer while inference runs: navigating or editing
        # mid-run would apply the diff to a different image's annotations.
        self._set_loading(True, "Auto-annotating…")

    def _on_auto_annotate_failed(self, msg: str) -> None:
        self._set_loading(False)
        self._close_progress_dialog()
        ErrorDialog(f"The auto-annotator encountered a problem, Annotator:\n\n{msg}", self).exec()

    def _on_auto_done(self, new_annotations: list) -> None:
        self._set_loading(False)
        if getattr(self, "_progress_dlg", None) is not None:
            self._progress_dlg.status("Loading the inference engine…", "done")
            if self._current_entry is not None:
                self._progress_dlg.status(
                    f"Examining  {Path(self._current_entry.image_path).name}", "done"
                )
        self._close_progress_dialog()
        if self._canvas._annotations is None:
            return
        old = list(self._canvas._annotations.instances)
        self._canvas.show_diff(old, new_annotations)

    # ── Layout persistence ────────────────────────────────────────────────────

    def _restore_layout(self) -> None:
        self._layout_restored_from_disk = False
        if LAYOUT_FILE.exists():
            try:
                data = json.loads(LAYOUT_FILE.read_text())
                if "splitter" in data:
                    self._splitter.setSizes(data["splitter"])
                    self._layout_restored_from_disk = True
                if "right_splitter" in data:
                    self._right_splitter.setSizes(data["right_splitter"])
                if "geometry" in data:
                    self.restoreGeometry(bytes.fromhex(data["geometry"]))
            except Exception:
                pass

    def _apply_proportional_sizes(self) -> None:
        """Recompute splitter sizes from the actual window size. Skipped if
        the user had saved layout from a previous session — we honour their
        last-known split instead of overwriting it."""
        if getattr(self, "_layout_restored_from_disk", False):
            return
        sidebar_w, canvas_w, json_w = horizontal_splitter_sizes(self.width())
        self._splitter.setSizes([sidebar_w, canvas_w, json_w])
        yaml_h, prof_h, json_h = right_splitter_sizes(self.height())
        self._right_splitter.setSizes([yaml_h, prof_h, json_h])

    def showEvent(self, event) -> None:  # noqa: D401
        super().showEvent(event)
        # Only run on the first real show — subsequent shows shouldn't
        # forcibly re-divide the splitters the user has dragged.
        if not getattr(self, "_first_show_done", False):
            self._first_show_done = True
            self._apply_proportional_sizes()

    def _save_layout(self) -> None:
        data = {
            "splitter": self._splitter.sizes(),
            "right_splitter": self._right_splitter.sizes(),
            "geometry": self.saveGeometry().toHex().data().decode(),
        }
        try:
            # Best-effort: a read-only home must not crash the close path.
            atomic_write_text(LAYOUT_FILE, json.dumps(data), mkdir=True)
        except OSError:
            pass

    def closeEvent(self, event) -> None:
        # Cancel any pending debounced autosave — we're about to write
        # synchronously below.
        timer = getattr(self, "_autosave_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
        self._stop_worker_threads()
        # Invalid edits can't be written, but must not block quitting: they
        # stay in the dirty map and are saved to the crash session below.
        self._autosave_current(block_on_invalid=False)
        # Flush any pending data.yaml edits the user hasn't Ctrl+S'd.
        self._yaml_editor.flush_if_dirty()
        if self._dataset_root and self._dirty_map:
            save_session(self._dataset_root, self._dirty_map)
        self._save_layout()
        self._stats_panel.shutdown()
        self._stats_panel.clear()
        super().closeEvent(event)
