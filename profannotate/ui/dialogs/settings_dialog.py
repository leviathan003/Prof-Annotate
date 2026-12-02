"""
profannotate/ui/dialogs/settings_dialog.py
Settings (Ctrl+,): the values in utils/settings.py, in five tabs.

  General       annotator name and email (default: git's user.name/email)
  Appearance    UI scale, base font size (applied on restart)
  Performance   inference threads, how long the model stays loaded, image
                cache budget, prefetch window
  Model         which .onnx model auto-annotation uses (the bundled ones and
                the user models folder, rescanned when the tab opens), what
                it is and whether it meets docs/MODEL_CONTRACT.md
  Integration   (Linux) the application-menu entry and icon

Save writes every field; Cancel writes nothing. Performance settings apply at
once (MainWindow.apply_settings), the model on the next auto-annotation.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QWidget,
)

from profannotate.config.constants import APP_NAME, APP_VERSION
from profannotate.core.inference import model_catalog
from profannotate.ui.dialogs.prof_dialog import ProfDialog
from profannotate.utils.paths import display_path
from profannotate.utils import desktop_integration as integration
from profannotate.utils import settings


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("settings_hint")
    label.setWordWrap(True)
    return label


def _form(*rows: tuple[str, QWidget] | QWidget) -> QWidget:
    page = QWidget()
    form = QFormLayout(page)
    form.setContentsMargins(14, 14, 14, 14)
    form.setHorizontalSpacing(14)
    form.setVerticalSpacing(8)
    for row in rows:
        if isinstance(row, tuple):
            label = QLabel(row[0])
            label.setObjectName("settings_label")
            form.addRow(label, row[1])
        else:
            form.addRow(row)
    return page


class SettingsDialog(ProfDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent, width=(620, 380), portrait=False, margins=(26, 22, 26, 22))
        self.setWindowTitle("Settings")
        self.add_title("Settings", center=True)
        self.add_text(f"{APP_NAME} {APP_VERSION}  ·  tune the workbench, Annotator.", center=True)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("settings_tabs")
        self.tabs.addTab(self._general_tab(), "General")
        self.tabs.addTab(self._appearance_tab(), "Appearance")
        self.tabs.addTab(self._performance_tab(), "Performance")
        self._model_tab_index = self.tabs.addTab(self._model_tab(), "Model")
        if integration.supported():
            self.tabs.addTab(self._integration_tab(), "Integration")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.body.addWidget(self.tabs, stretch=1)

        _cancel, self._save_btn = self.add_buttons(
            [("Cancel", "secondary", self.reject), ("> Save", "primary", self._save)]
        )
        self._model_info_loaded = False

    # ── tabs ──

    def _general_tab(self) -> QWidget:
        git_name, git_email = settings.git_identity()
        self.name_edit = QLineEdit(settings.get("general/annotator_name"))
        self.name_edit.setPlaceholderText(git_name or "Your name")
        self.email_edit = QLineEdit(settings.get("general/annotator_email"))
        self.email_edit.setPlaceholderText(git_email or "you@example.com")
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 1000)
        self.batch_spin.setValue(settings.get("general/claim_batch"))
        return _form(
            ("Annotator name", self.name_edit),
            ("Annotator email", self.email_edit),
            _hint(
                "Recorded with your work when a dataset is shared through git. "
                "Left empty, your git identity (shown greyed) is used."
            ),
            ("Claim batch size", self.batch_spin),
            _hint("How many todo images Ctrl+Shift+C claims for you at a time."),
        )

    def _appearance_tab(self) -> QWidget:
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setRange(0.5, 3.0)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setSuffix(" ×")
        self.scale_spin.setValue(settings.get("appearance/ui_scale"))
        self.font_spin = QSpinBox()
        self.font_spin.setRange(0, 24)
        self.font_spin.setSpecialValueText("Automatic (by screen DPI)")
        self.font_spin.setSuffix(" pt")
        self.font_spin.setValue(settings.get("appearance/font_size"))
        return _form(
            ("UI scale", self.scale_spin),
            ("Base font size", self.font_spin),
            _hint("Applied the next time Prof Annotate starts."),
        )

    def _performance_tab(self) -> QWidget:
        from profannotate.ui.widgets.image_prefetcher import budget_mb_for_device

        cpus = os.cpu_count() or 1
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(0, cpus)
        self.threads_spin.setSpecialValueText("Automatic (all physical cores)")
        self.threads_spin.setValue(min(cpus, settings.get("performance/inference_threads")))
        self.keep_model_spin = QSpinBox()
        self.keep_model_spin.setRange(0, 240)
        self.keep_model_spin.setSuffix(" min")
        self.keep_model_spin.setSpecialValueText("Unload after each run")
        self.keep_model_spin.setValue(settings.get("performance/keep_model_minutes"))
        self.budget_spin = QSpinBox()
        self.budget_spin.setRange(0, 8192)
        self.budget_spin.setSingleStep(64)
        self.budget_spin.setSuffix(" MB")
        self.budget_spin.setSpecialValueText(f"Automatic ({budget_mb_for_device()} MB here)")
        self.budget_spin.setValue(settings.get("performance/cache_budget_mb"))
        self.window_spin = QSpinBox()
        self.window_spin.setRange(0, 60)
        self.window_spin.setSpecialValueText("Off")
        self.window_spin.setSuffix(" images")
        self.window_spin.setValue(settings.get("performance/prefetch_window"))
        threads_env = os.environ.get("PROFANNOTATE_THREADS", "").strip()
        rows = [
            ("Inference threads", self.threads_spin),
            ("Keep model loaded", self.keep_model_spin),
            _hint(
                "After an auto-annotation the model stays in memory this long, so "
                "the next one starts at once; it is unloaded when idle."
            ),
            ("Image cache", self.budget_spin),
            ("Prefetch window", self.window_spin),
            _hint(
                "The prefetch window is how many neighbouring images are decoded "
                "ahead of you (mostly in your direction of travel); it shrinks "
                "when large images would not fit the image cache."
            ),
        ]
        if threads_env:
            rows.append(_hint(f"PROFANNOTATE_THREADS={threads_env} is set and wins."))
        return _form(*rows)

    def _model_tab(self) -> QWidget:
        self.model_combo = QComboBox()
        self.model_combo.setObjectName("model_combo")
        self._fill_models(settings.get("model/path"))
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        choose = QPushButton("Choose…")
        choose.setObjectName("arcane_button_dim")
        choose.clicked.connect(self._choose_model)
        bundled = QPushButton("Use bundled")
        bundled.setObjectName("arcane_button_dim")
        bundled.clicked.connect(self._use_bundled_model)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(self.model_combo, stretch=1)
        row_layout.addWidget(choose)
        row_layout.addWidget(bundled)
        self.model_path_label = _hint("")
        self.model_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.model_info = _hint("")
        self.model_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        folder = QPushButton("Open my models folder")
        folder.setObjectName("arcane_button_dim")
        folder.clicked.connect(self._open_models_folder)
        folder_row = QWidget()
        folder_layout = QHBoxLayout(folder_row)
        folder_layout.setContentsMargins(0, 0, 0, 0)
        folder_layout.addWidget(folder)
        folder_layout.addStretch(1)
        self._show_model_path()
        return _form(
            ("Model", row),
            self.model_path_label,
            self.model_info,
            folder_row,
            _hint(
                f"Drop .onnx models into {display_path(model_catalog.user_models_dir())} and "
                "they appear in the list. A model must follow docs/MODEL_CONTRACT.md."
            ),
        )

    def _integration_tab(self) -> QWidget:
        self.integration_check = QCheckBox("Keep Prof Annotate in the application menu")
        self.integration_check.setChecked(settings.get("integration/enabled"))
        self.integration_status = _hint("")
        add = QPushButton("Add to application menu now")
        add.setObjectName("arcane_button_dim")
        add.clicked.connect(self._install_integration)
        remove = QPushButton("Remove from application menu")
        remove.setObjectName("arcane_button_dim")
        remove.clicked.connect(self._remove_integration)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(add)
        row_layout.addWidget(remove)
        row_layout.addStretch(1)
        self._refresh_integration_status()
        return _form(
            self.integration_check,
            _hint(
                "The portable binary adds its menu entry and icon to "
                "~/.local/share on its first run, and updates them when the binary "
                "moves. Untick to stop that; Remove also takes the entry away."
            ),
            row,
            self.integration_status,
        )

    # ── model ──

    def _on_tab_changed(self, index: int) -> None:
        if index != self._model_tab_index:
            return
        # Rescan both folders: a model dropped in meanwhile shows up.
        self._fill_models(self._model_setting())
        if not self._model_info_loaded:
            self._load_model_info()

    def _fill_models(self, current: str) -> None:
        models = model_catalog.available_models(current)
        combo = self.model_combo
        combo.blockSignals(True)
        try:
            combo.clear()
            for model in models:
                combo.addItem(model.label, model.setting)
                combo.setItemData(combo.count() - 1, str(model.path), Qt.ItemDataRole.ToolTipRole)
            combo.setCurrentIndex(model_catalog.index_of(models, current))
        finally:
            combo.blockSignals(False)

    def _model_setting(self) -> str:
        """The `model/path` value of the selected model."""
        return self.model_combo.currentData() or ""

    def _current_model(self) -> Path:
        return model_catalog.resolve(self._model_setting())

    def _show_model_path(self) -> None:
        from profannotate.config.constants import MODELS_DIR

        path = self._current_model()
        try:
            bundled = path.resolve().parent == MODELS_DIR.resolve()
        except OSError:
            bundled = False
        # The bundled model's real path is inside the app (a cache folder in
        # the packaged build): say what it is instead.
        self.model_path_label.setText(
            f"Bundled with Prof Annotate: {path.name}" if bundled else display_path(path)
        )

    def _on_model_changed(self, _index: int) -> None:
        self._show_model_path()
        if self._model_info_loaded or self.tabs.currentIndex() == self._model_tab_index:
            self._load_model_info()

    def _load_model_info(self) -> None:
        import shiboken6

        from profannotate.core.inference.engine import model_info
        from profannotate.ui.workers import run_in_pool

        self._model_info_loaded = True
        path = self._current_model()
        if not path.is_file():
            self.model_info.setText(f"Not found: {path}")
            return
        self.model_info.setText("Reading the model…")
        token = str(path)
        self._model_token = token

        def _current() -> bool:
            # The read can outlive the dialog (closed before it finished).
            return shiboken6.isValid(self.model_info) and self._model_token == token

        def _done(info: dict) -> None:
            if _current():
                self.model_info.setText(_describe_model(info))

        def _failed(msg: str) -> None:
            if _current():
                self.model_info.setText(f"Could not read this model: {msg}")

        run_in_pool(lambda: model_info(path), _done, _failed, owner=self)

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose an ONNX model", str(self._current_model().parent), "ONNX models (*.onnx)"
        )
        if path:
            self._fill_models(model_catalog.setting_for(Path(path)))
            self._show_model_path()
            self._load_model_info()

    def _use_bundled_model(self) -> None:
        if self.model_combo.currentIndex() != 0:
            self.model_combo.setCurrentIndex(0)  # the default; reloads the info
        else:
            self._load_model_info()

    def _open_models_folder(self) -> None:
        folder = model_catalog.user_models_dir()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.model_info.setText(f"Could not create {folder}: {exc}")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # ── integration ──

    def _refresh_integration_status(self) -> None:
        if integration.is_current():
            text = f"In the menu: {display_path(integration.desktop_file())}"
        elif integration.is_installed():
            text = f"In the menu, pointing at another copy: {display_path(integration.desktop_file())}"
        else:
            text = "Not in the application menu."
        self.integration_status.setText(text)

    def _install_integration(self) -> None:
        try:
            integration.install()
        except OSError as exc:
            self.integration_status.setText(f"Could not write the menu entry: {exc}")
            return
        self.integration_check.setChecked(True)
        self._refresh_integration_status()

    def _remove_integration(self) -> None:
        integration.uninstall()
        # A packaged binary would put it straight back on its next start.
        self.integration_check.setChecked(False)
        self._refresh_integration_status()

    # ── save ──

    def _save(self) -> None:
        settings.set("general/annotator_name", self.name_edit.text().strip())
        settings.set("general/annotator_email", self.email_edit.text().strip())
        settings.set("general/claim_batch", self.batch_spin.value())
        settings.set("appearance/ui_scale", round(self.scale_spin.value(), 2))
        settings.set("appearance/font_size", self.font_spin.value())
        settings.set("performance/inference_threads", self.threads_spin.value())
        settings.set("performance/keep_model_minutes", self.keep_model_spin.value())
        settings.set("performance/cache_budget_mb", self.budget_spin.value())
        settings.set("performance/prefetch_window", self.window_spin.value())
        settings.set("model/path", self._model_setting())
        if integration.supported():
            settings.set("integration/enabled", self.integration_check.isChecked())
        self.accept()


def _describe_model(info: dict) -> str:
    lines = [
        f"{Path(info['path']).name}  ·  {info['size_mb']} MB  ·  input {info.get('input', '?')}"
    ]
    kpts = info.get("keypoints")
    lines.append(f"Keypoints: {kpts if kpts is not None else 'not declared'}")
    if "nc" in info:
        lines.append(f"Classes: {info['nc']}" + (f"  ({info['names']})" if "names" in info else ""))
    if "task" in info:
        lines.append(f"Task: {info['task']}")
    if "version" in info:
        lines.append(f"Exported with: {info['version']}")
    problems = info.get("contract")
    if problems is not None:
        if problems:
            lines.append("Model contract: NOT met; auto-annotation will refuse it:")
            lines.extend(f"  • {p}" for p in problems)
        else:
            lines.append("Model contract: met")
    return "\n".join(lines)
