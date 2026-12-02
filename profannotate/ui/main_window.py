"""
profannotate/ui/main_window.py
The root window: builds the panels, creates the controllers and wires them
together. What the window *does* lives in ui/controllers/ (see its package
docstring); shortcuts come from the registry in config/shortcuts.py.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QLabel,
    QMainWindow,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from profannotate.config import shortcuts as SC
from profannotate.config.constants import (
    APP_DOCS_URL,
    APP_NAME,
    APP_VERSION,
    JSON_PANEL_MIN_WIDTH,
    SIDEBAR_MIN_WIDTH,
    SPLITTER_CANVAS_STRETCH,
    SPLITTER_JSON_STRETCH,
    SPLITTER_SIDEBAR_STRETCH,
    STATS_PANEL_MIN_HEIGHT,
    WINDOW_MIN_WIDTH,
)
from profannotate.core.annotation.models import Modality
from profannotate.ui import workers
from profannotate.ui.controllers.collab_controller import CollabController
from profannotate.ui.controllers.dataset_controller import DatasetController
from profannotate.ui.controllers.inference_controller import InferenceController
from profannotate.ui.controllers.layout_controller import LayoutController
from profannotate.ui.controllers.navigation_controller import NavigationController
from profannotate.ui.controllers.progress import ProgressHost
from profannotate.ui.controllers.scm_controller import ScmController
from profannotate.ui.controllers.session_controller import SessionController
from profannotate.ui.dialogs.error_dialog import ErrorDialog
from profannotate.ui.theme import icons
from profannotate.ui.widgets.canvas import AnnotationCanvas
from profannotate.ui.widgets.collapsible import CollapsiblePanel
from profannotate.ui.widgets.compact_tabs import CompactTabWidget
from profannotate.ui.widgets.file_explorer import FileExplorer
from profannotate.ui.widgets.history_panel import HistoryPanel
from profannotate.ui.widgets.instances_panel import InstancesPanel
from profannotate.ui.widgets.json_editor import JsonEditor
from profannotate.ui.widgets.modality_selector import ModalitySelector
from profannotate.ui.widgets.nav_strip import NavStrip
from profannotate.ui.widgets.prof_widget import ProfWidget
from profannotate.ui.widgets.scm_panel import ScmPanel
from profannotate.ui.widgets.stats_panel import StatsPanel
from profannotate.ui.widgets.status_bar import StatusBar
from profannotate.ui.widgets.tool_strip import ToolStrip
from profannotate.ui.widgets.top_bar import TopBar
from profannotate.ui.widgets.yaml_editor import YamlEditor
from profannotate.utils import settings
from profannotate.utils.logger import setup_logging
from profannotate.utils.ui_scaling import (
    horizontal_splitter_sizes,
    right_splitter_sizes,
    screen_for,
)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        setup_logging()
        self.setWindowTitle(f"{APP_NAME}  v{APP_VERSION}")

        self._build_ui()
        self.progress = ProgressHost(self)
        self.dataset = DatasetController(self)
        self.nav = NavigationController(self)
        self.session = SessionController(self)
        self.inference = InferenceController(self)
        self.collab = CollabController(self)
        self.scm = ScmController(self)
        self.layout_ctl = LayoutController(self)
        self.apply_settings()
        self._connect_signals()
        self._bind_shortcuts()
        self.layout_ctl.restore()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        """Left: explorer (filter bar, status chips) over the stats. Centre:
        tool strip, canvas, navigation and progress strip. Right: the tabbed
        inspector over Prof.'s collapsible workshop (plan 4.1)."""
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_top_bar())

        self.file_explorer = FileExplorer()
        self.stats_panel = StatsPanel()
        self.stats_panel.setMinimumHeight(STATS_PANEL_MIN_HEIGHT)
        left = _column(self.file_explorer, self.stats_panel, stretches=(2, 1))
        left.setMinimumWidth(SIDEBAR_MIN_WIDTH)

        self.modality_selector = ModalitySelector()
        self.tool_strip = ToolStrip(self.modality_selector)
        self.canvas = AnnotationCanvas()
        self.nav_strip = NavStrip()
        center = _column(self.tool_strip, self.canvas, self.nav_strip, stretches=(0, 1, 0))

        self.instances_panel = InstancesPanel(class_names=self._class_names)
        self.yaml_editor = YamlEditor()
        self.json_editor = JsonEditor()
        self.history_panel = HistoryPanel()
        self.scm_panel = ScmPanel()
        self.inspector = CompactTabWidget()
        self.inspector.setObjectName("inspector_tabs")
        self.inspector.setDocumentMode(True)
        self.inspector.setUsesScrollButtons(True)
        self.inspector.setElideMode(Qt.TextElideMode.ElideNone)
        self.inspector.tabBar().setDrawBase(False)
        for panel, title, icon, tip in (
            (self.instances_panel, "Instances", "list", "Instances on this image"),
            (self.yaml_editor, "data.yaml", "file-code", "The dataset's data.yaml"),
            (self.json_editor, "JSON", "braces", "Label JSON of the selected instance"),
            (self.history_panel, "History", "history", "This label's history"),
            (self.scm_panel, "Git", "branch", "Source Control: sync a shared dataset"),
        ):
            _hide_section_header(panel)  # the tab names it
            tab_icon = icons.icon(icon, color="gold_dim", active="parchment", checked="gold_bright")
            self.inspector.add_compact_tab(panel, tab_icon, title, tip)

        self.prof_widget = ProfWidget()
        self.prof_widget.set_header_visible(False)
        self.workshop = CollapsiblePanel("PROF.'S WORKSHOP", self.prof_widget)
        self.right_splitter = QSplitter(Qt.Orientation.Vertical)
        for i, (panel, stretch) in enumerate(((self.inspector, 5), (self.workshop, 2))):
            self.right_splitter.addWidget(panel)
            self.right_splitter.setStretchFactor(i, stretch)
            self.right_splitter.setCollapsible(i, False)
        right = _column(self.right_splitter, stretches=(1,))
        right.setMinimumWidth(JSON_PANEL_MIN_WIDTH)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(3)
        for i, (panel, stretch) in enumerate(
            (
                (left, SPLITTER_SIDEBAR_STRETCH),
                (center, SPLITTER_CANVAS_STRETCH),
                (right, SPLITTER_JSON_STRETCH),
            )
        ):
            self.splitter.addWidget(panel)
            self.splitter.setStretchFactor(i, stretch)
        # Screen-aware seed sizes; the layout controller refines them on the
        # first show (or restores the annotator's own).
        screen = screen_for(self)
        seed_w = min(screen.width, max(WINDOW_MIN_WIDTH, screen.width - 80))
        self.splitter.setSizes(list(horizontal_splitter_sizes(seed_w)))
        seed_h = min(screen.height, max(520, screen.height - 80))
        self.right_splitter.setSizes(list(right_splitter_sizes(seed_h)))
        root_layout.addWidget(self.splitter, stretch=1)

        self.status_bar = StatusBar()
        self.setStatusBar(self.status_bar)

    def _build_top_bar(self) -> TopBar:
        self.top_bar = bar = TopBar()
        for attr in ("create_btn", "open_btn", "tutorial_btn", "keybindings_btn", "settings_btn", "help_btn"):
            setattr(self, attr, getattr(bar, attr))
        return bar

    # ── Wiring ────────────────────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self.create_btn.clicked.connect(self.dataset.create_dataset)
        self.open_btn.clicked.connect(self.dataset.open_folder)
        self.tutorial_btn.clicked.connect(self.replay_tutorial)
        self.keybindings_btn.clicked.connect(self.show_keybindings)
        self.settings_btn.clicked.connect(self.show_settings)
        self.help_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(APP_DOCS_URL)))

        explorer = self.file_explorer
        explorer.file_selected.connect(self.nav.select_entry)
        explorer.open_folder_requested.connect(self.dataset.open_folder)
        # A filter changes which images the arrow keys reach, so the
        # prefetch window follows it.
        explorer.filter_changed.connect(lambda _f: self.nav.schedule_prefetch())
        explorer.filter_finished.connect(self.canvas.setFocus)

        canvas = self.canvas
        canvas.annotations_changed.connect(self.session.on_annotations_changed)
        canvas.instance_selected.connect(self.json_editor.show_instance)
        canvas.instance_deselected.connect(self.json_editor.clear_selection)
        canvas.save_requested.connect(self.session.on_saved)
        canvas.next_todo_requested.connect(self.collab.next_todo)
        canvas.image_loaded.connect(self.nav.on_image_loaded)
        canvas.auto_annotate_triggered.connect(self.inference.auto_annotate_current)
        canvas.navigate_next.connect(self.nav.next)
        canvas.navigate_prev.connect(self.nav.prev)
        canvas.undo_requested.connect(self.session.undo)
        canvas.redo_requested.connect(self.session.redo)

        self.modality_selector.modalities_changed.connect(canvas.set_visible_modalities)
        self.json_editor.annotation_edited.connect(self.session.on_json_edited)
        self.yaml_editor.yaml_saved.connect(self.dataset.on_yaml_saved)
        self.yaml_editor.yaml_dirty_changed.connect(self.layout_ctl.on_yaml_dirty)

        # The canvas's empty state and the strips around it.
        canvas.open_dataset_requested.connect(self.dataset.open_folder)
        canvas.create_dataset_requested.connect(self.dataset.create_dataset)
        canvas.draw_mode_changed.connect(self.tool_strip.set_draw_mode)
        canvas.position_changed.connect(self.nav_strip.set_position)
        tools = self.tool_strip
        tools.tool_requested.connect(canvas.toggle_draw_mode)
        tools.auto_requested.connect(canvas.request_auto_annotate)
        tools.undo_requested.connect(self.session.undo)
        tools.redo_requested.connect(self.session.redo)
        tools.save_requested.connect(canvas.save)
        nav = self.nav_strip
        nav.prev_requested.connect(self.nav.prev)
        nav.next_requested.connect(self.nav.next)
        nav.next_todo_requested.connect(self.collab.next_todo)
        self.stats_panel.progress_changed.connect(nav.set_progress)
        self.stats_panel.status_counts_changed.connect(explorer.set_status_counts)

        # Instances tab: follows the canvas, and selects on it.
        inst = self.instances_panel
        canvas.image_loaded.connect(
            lambda *_a: inst.set_annotations(canvas.annotations(), canvas.num_keypoints)
        )
        canvas.annotations_changed.connect(inst.annotations_changed)
        canvas.instance_selected.connect(lambda _ann, idx: inst.set_selected(idx))
        canvas.instance_deselected.connect(lambda: inst.set_selected(None))
        inst.instance_clicked.connect(canvas.select_instance)
        inst.instance_activated.connect(self.layout_ctl.open_instance_json)

        self.workshop.collapsed_changed.connect(self.layout_ctl.on_workshop_collapsed)

    def _shortcut_handlers(self) -> dict[str, Callable[[], None]]:
        """A handler for every `window` action of the shortcut registry."""
        return {
            "dataset.create": self.dataset.create_dataset,
            "dataset.open": self.dataset.open_folder,
            "dataset.open_image": self.dataset.open_image,
            "annotation.save": self.canvas.save,
            "dataset.bulk_kpt": self.dataset.bulk_kpt_edit,
            "dataset.materialize": self.dataset.materialize_labels,
            "dataset.export": self.dataset.export_for_training,
            "dataset.link_images": lambda: self.scm.link_images(),
            "collab.mark_done": self.collab.mark_done,
            "collab.mark_skip": self.collab.mark_skip,
            "collab.mark_review": self.collab.mark_review,
            "collab.mark_needs_fix": self.collab.mark_needs_fix,
            "collab.mark_todo": self.collab.mark_todo,
            "collab.claim_next": self.collab.claim_batch,
            "collab.release": self.collab.release_unfinished,
            "scm.sync": self.scm.sync,
            "app.settings": self.show_settings,
            "explorer.filter": self.file_explorer.focus_filter,
            "view.toggle_bbox": lambda: self._toggle_modality(Modality.BBOX),
            "view.toggle_kpts": lambda: self._toggle_modality(Modality.KEYPOINTS),
            "view.toggle_seg": lambda: self._toggle_modality(Modality.SEGMENTATION),
        }

    def _bind_shortcuts(self) -> None:
        handlers = self._shortcut_handlers()
        self._shortcuts: list[QShortcut] = []
        for sc in SC.window_shortcuts():
            for keys in sc.keys:
                shortcut = QShortcut(QKeySequence(keys), self)
                shortcut.activated.connect(lambda h=handlers[sc.action]: h())
                self._shortcuts.append(shortcut)

    def _class_names(self) -> dict:
        index = getattr(getattr(self, "dataset", None), "index", None)
        return index.class_names if index is not None else {}

    def _toggle_modality(self, modality: Modality) -> None:
        selector = self.modality_selector
        selector.set_modality_visible(modality, modality not in selector.active_modalities())

    # ── Shared helpers for the controllers ────────────────────────────────────

    def set_loading(self, loading: bool, message: str = "") -> None:
        self.canvas.setEnabled(not loading)
        self.file_explorer.setEnabled(not loading)
        if loading:
            self.status_bar.showMessage(f"⟳  {message}")
        else:
            self.status_bar.clearMessage()

    def report_error(self, msg: str) -> None:
        """A background operation failed."""
        self.set_loading(False)
        self.progress.close()
        ErrorDialog(f"Something went wrong, Annotator. The details are as follows:\n\n{msg}", self).exec()

    def apply_settings(self) -> None:
        """Settings that apply without a restart."""
        self.canvas.prefetcher.configure(
            budget_mb=settings.get("performance/cache_budget_mb"),
            window=settings.get("performance/prefetch_window"),
        )

    # ── Dialogs ───────────────────────────────────────────────────────────────

    def show_keybindings(self) -> None:
        from profannotate.ui.dialogs.keybindings_dialog import KeybindingsDialog

        KeybindingsDialog(self).exec()

    def show_settings(self) -> None:
        from profannotate.ui.dialogs.settings_dialog import SettingsDialog

        if SettingsDialog(self).exec() == SettingsDialog.DialogCode.Accepted:
            self.apply_settings()

    def _tutorial_walkthrough(self):
        if getattr(self, "_tutorial", None) is None:
            from profannotate.ui.tutorial import TutorialWalkthrough

            self._tutorial = TutorialWalkthrough(self)
        return self._tutorial

    def maybe_show_first_run_tutorial(self) -> None:
        """Called by app.py once the splash is gone: the tutorial runs only
        until the annotator has seen it."""
        if not settings.get("app/tutorial_seen"):
            self._tutorial_walkthrough().start()

    def replay_tutorial(self) -> None:
        self._tutorial_walkthrough().start()

    # ── Window events ─────────────────────────────────────────────────────────

    def showEvent(self, event) -> None:  # noqa: D401
        super().showEvent(event)
        self.layout_ctl.on_show()

    def closeEvent(self, event) -> None:
        workers.stop_all()  # every background worker, dialogs' included
        self.session.on_close()
        self.collab.close()  # writes the resume point
        self.scm.close()
        self.yaml_editor.flush_if_dirty()  # data.yaml edits not yet Ctrl+S'd
        self.layout_ctl.save()
        self.canvas.prefetcher.shutdown()
        from profannotate.core.inference.engine import release_shared_engine

        release_shared_engine()  # the model kept warm between auto-annotations
        self.stats_panel.shutdown()
        self.stats_panel.clear()
        super().closeEvent(event)


def _column(*widgets: QWidget, stretches: tuple[int, ...]) -> QWidget:
    """A margin-less vertical stack of `widgets`."""
    box = QWidget()
    layout = QVBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    for widget, stretch in zip(widgets, stretches):
        layout.addWidget(widget, stretch=stretch)
    return box


def _hide_section_header(panel: QWidget) -> None:
    """Hide a panel's own "SECTION" header label (its inspector tab names it)."""
    for label in panel.findChildren(QLabel, "section_header", Qt.FindChildOption.FindDirectChildrenOnly):
        label.hide()
