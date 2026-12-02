"""
profannotate/ui/widgets/scm_panel.py
The Source Control tab of the right inspector (plan 3.3). It only shows and
asks; the ScmController does the git work and fills it in.

  main  ↑1 ↓0  → origin/main
  5 changed labels · 2 other files
  [ commit message (generated, editable) ]
  [ Sync ]
  [ Commit ][ Refresh ]
  CONFLICTS (shown while a sync is stopped on them)
  DATASET   link images · verify · update manifest · export for training
  activity log

Without git it says how to install it; outside a repository it offers to
start one; without a remote it takes a remote URL.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

_MAX_LOG = 200

INSTALL_HINT = (
    "Git is not installed, Annotator. Progress marks still work offline; to share "
    "a dataset install git and restart:\n\n"
    "  Arch:            sudo pacman -S git\n"
    "  Ubuntu / Debian: sudo apt install git\n"
    "  Fedora:          sudo dnf install git\n"
    "  Windows:         https://git-scm.com/download/win"
)


def _button(text: str, name: str = "arcane_button_dim", tip: str = "") -> QPushButton:
    btn = QPushButton(text)
    btn.setObjectName(name)
    # The inspector can be narrow: buttons take the width they are given
    # instead of widening the panel past its column.
    btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    btn.setProperty("compact", True)  # tighter padding: the labels fit the column
    if tip:
        btn.setToolTip(tip)
    return btn


def _header(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("stat_section")
    return label


class ScmPanel(QFrame):
    sync_requested = Signal()
    commit_requested = Signal()
    refresh_requested = Signal()
    init_requested = Signal()
    remote_requested = Signal(str)  # URL
    link_requested = Signal()
    verify_requested = Signal()
    manifest_requested = Signal()
    export_requested = Signal()
    take_mine_requested = Signal(str)  # repo-relative path
    take_theirs_requested = Signal(str)
    show_conflict_requested = Signal(str)
    continue_requested = Signal()
    abort_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("json_panel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        hdr = QLabel("SOURCE CONTROL")
        hdr.setObjectName("section_header")
        outer.addWidget(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(8, 6, 8, 6)
        col.setSpacing(6)
        scroll.setWidget(body)
        outer.addWidget(scroll, stretch=1)

        self.branch_label = QLabel("—")
        self.branch_label.setObjectName("stat_key")
        self.branch_label.setWordWrap(True)
        col.addWidget(self.branch_label)
        self.changes_label = QLabel("")
        self.changes_label.setObjectName("dimmed")
        self.changes_label.setWordWrap(True)
        col.addWidget(self.changes_label)
        self.notice = QLabel("")
        self.notice.setObjectName("dimmed")
        self.notice.setWordWrap(True)
        self.notice.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        col.addWidget(self.notice)

        # Outside a repository: start one.
        self.init_btn = _button(
            "> Share this dataset (start a git repository)",
            "arcane_button",
            "git init here, set up .profannotate/ and make the first commit. "
            "Images stay out of git.",
        )
        self.init_btn.clicked.connect(self.init_requested)
        col.addWidget(self.init_btn)

        # No remote yet: take a URL. Stacked, so it fits a narrow inspector.
        self.remote_row = QWidget()
        remote = QVBoxLayout(self.remote_row)
        remote.setContentsMargins(0, 0, 0, 0)
        remote.setSpacing(4)
        self.remote_edit = QLineEdit()
        self.remote_edit.setObjectName("explorer_filter")
        self.remote_edit.setPlaceholderText("Remote URL, e.g. git@host:team/dataset.git")
        add_remote = _button("Add remote")
        add_remote.clicked.connect(self._on_add_remote)
        self.remote_edit.returnPressed.connect(self._on_add_remote)
        remote.addWidget(self.remote_edit)
        remote.addWidget(add_remote)
        col.addWidget(self.remote_row)

        # Commit + sync.
        self.message_edit = QPlainTextEdit()
        self.message_edit.setPlaceholderText("Commit message (generated when left as is)")
        self._auto_message = ""
        self.message_edit.setFixedHeight(54)
        col.addWidget(self.message_edit)
        buttons = QGridLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(4)
        self.sync_btn = _button(
            "> Sync", "arcane_button", "Commit your labels and marks, pull the others', push (Ctrl+Shift+S)"
        )
        self.commit_btn = _button("Commit", tip="Commit locally without pulling or pushing")
        self.refresh_btn = _button("Refresh", tip="Read the repository status again")
        self.sync_btn.clicked.connect(self.sync_requested)
        self.commit_btn.clicked.connect(self.commit_requested)
        self.refresh_btn.clicked.connect(self.refresh_requested)
        buttons.addWidget(self.sync_btn, 0, 0, 1, 2)
        buttons.addWidget(self.commit_btn, 1, 0)
        buttons.addWidget(self.refresh_btn, 1, 1)
        self.commit_row = QWidget()
        self.commit_row.setLayout(buttons)
        col.addWidget(self.commit_row)

        # Conflicts.
        self.conflict_box = QWidget()
        cbox = QVBoxLayout(self.conflict_box)
        cbox.setContentsMargins(0, 4, 0, 0)
        cbox.setSpacing(4)
        cbox.addWidget(_header("CONFLICTS"))
        hint = QLabel(
            "Someone else changed these files too. Pick a version for each, or "
            "open it on the canvas (Enter takes theirs, Esc keeps yours, Ctrl+S "
            "saves a merge), then continue."
        )
        hint.setObjectName("dimmed")
        hint.setWordWrap(True)
        cbox.addWidget(hint)
        self.conflict_list = QListWidget()
        self.conflict_list.setMaximumHeight(140)
        self.conflict_list.itemDoubleClicked.connect(
            lambda item: self.show_conflict_requested.emit(item.data(Qt.ItemDataRole.UserRole))
        )
        cbox.addWidget(self.conflict_list)
        grid = QGridLayout()
        grid.setSpacing(4)
        for i, (text, signal) in enumerate(
            (
                ("Keep mine", self.take_mine_requested),
                ("Take theirs", self.take_theirs_requested),
                ("Open on canvas", self.show_conflict_requested),
            )
        ):
            btn = _button(text)
            btn.clicked.connect(lambda _c=False, s=signal: self._emit_selected(s))
            if i < 2:
                grid.addWidget(btn, 0, i)
            else:
                grid.addWidget(btn, 1, 0, 1, 2)
        self.continue_btn = _button("> Continue sync", "arcane_button")
        self.continue_btn.clicked.connect(self.continue_requested)
        abort = _button("Abort", "arcane_button_danger", "Undo the pull; your commit stays")
        abort.clicked.connect(self.abort_requested)
        grid.addWidget(self.continue_btn, 2, 0)
        grid.addWidget(abort, 2, 1)
        cbox.addLayout(grid)
        col.addWidget(self.conflict_box)

        # Dataset project actions.
        self.dataset_box = QWidget()
        dbox = QVBoxLayout(self.dataset_box)
        dbox.setContentsMargins(0, 6, 0, 0)
        dbox.setSpacing(4)
        dbox.addWidget(_header("DATASET"))
        self.images_label = QLabel("")
        self.images_label.setObjectName("dimmed")
        self.images_label.setWordWrap(True)
        dbox.addWidget(self.images_label)
        grid = QGridLayout()
        grid.setSpacing(4)
        for i, (text, signal, tip) in enumerate(
            (
                ("Link images…", self.link_requested, "Point images/ at the shared image folder"),
                ("Verify", self.verify_requested, "Check the images against images.manifest"),
                ("New manifest", self.manifest_requested, "Fingerprint the images again"),
                ("Export", self.export_requested, "Write data.local.yaml for training (Ctrl+Shift+E)"),
            )
        ):
            btn = _button(text, tip=tip)
            btn.clicked.connect(signal)
            grid.addWidget(btn, i // 2, i % 2)
        dbox.addLayout(grid)
        col.addWidget(self.dataset_box)

        col.addWidget(_header("ACTIVITY"))
        self.log_list = QListWidget()
        self.log_list.setObjectName("scm_log")
        self.log_list.setMinimumHeight(80)
        self.log_list.setWordWrap(True)
        self._log_active = False  # the last line is an "in progress" line
        col.addWidget(self.log_list, stretch=1)

        self.show_state("closed")

    # ── state ──

    def show_state(self, state: str, notice: str = "") -> None:
        """What the panel offers: "closed" (no dataset), "nogit" (git
        missing), "norepo" (not in a repository), "repo" (normal),
        "conflict" (a sync stopped on conflicts)."""
        repo = state in ("repo", "conflict")
        self.init_btn.setVisible(state == "norepo")
        self.commit_row.setVisible(state == "repo")
        self.message_edit.setVisible(state == "repo")
        self.conflict_box.setVisible(state == "conflict")
        self.dataset_box.setVisible(state in ("repo", "norepo", "nogit", "conflict"))
        if not repo:
            self.remote_row.setVisible(False)
            self.branch_label.setText(
                {"closed": "No dataset open", "nogit": "Git not found", "norepo": "Not shared yet"}.get(
                    state, "—"
                )
            )
            self.changes_label.setText("")
        self.notice.setText(notice or (INSTALL_HINT if state == "nogit" else ""))
        self.notice.setVisible(bool(self.notice.text()))

    def show_status(self, branch: str, changes: str, message: str, *, has_remote: bool) -> None:
        """`message` is the generated commit message: it replaces the text
        unless the annotator has typed their own."""
        self.branch_label.setText(branch)
        self.changes_label.setText(changes)
        current = self.message_edit.toPlainText().strip()
        if not current or current == self._auto_message:
            self.message_edit.setPlainText(message)
        self._auto_message = message
        self.remote_row.setVisible(not has_remote)

    def show_images(self, text: str) -> None:
        self.images_label.setText(text)

    def set_conflicts(self, paths: list[str]) -> None:
        self.conflict_list.clear()
        for path in paths:
            item = QListWidgetItem(path)
            item.setData(Qt.ItemDataRole.UserRole, path)
            self.conflict_list.addItem(item)
        if paths:
            self.conflict_list.setCurrentRow(0)

    def set_busy(self, busy: bool) -> None:
        for btn in (self.sync_btn, self.commit_btn, self.init_btn, self.continue_btn):
            btn.setEnabled(not busy)

    def custom_message(self) -> str:
        """The annotator's own commit message; "" when it is the generated
        one (the sync generates it afresh)."""
        text = self.message_edit.toPlainText().strip()
        return "" if text == self._auto_message else text

    def reset_message(self) -> None:
        """After a commit: the next status fills in a generated message."""
        self.message_edit.clear()
        self._auto_message = ""

    def log(self, text: str, state: str = "done") -> None:
        """Add an activity line. An "active" (in progress) line is replaced by
        the next line, so progress counts and finished steps don't pile up."""
        glyph = {"done": "✓", "active": "⟳", "error": "✗", "info": "·"}.get(state, "·")
        if self._log_active and self.log_list.count():
            self.log_list.takeItem(self.log_list.count() - 1)
        self._log_active = state == "active"
        self.log_list.addItem(f"{glyph}  {text}")
        while self.log_list.count() > _MAX_LOG:
            self.log_list.takeItem(0)
        self.log_list.scrollToBottom()

    # ── internals ──

    def _on_add_remote(self) -> None:
        url = self.remote_edit.text().strip()
        if url:
            self.remote_requested.emit(url)

    def _emit_selected(self, signal) -> None:
        item = self.conflict_list.currentItem()
        if item is not None:
            signal.emit(item.data(Qt.ItemDataRole.UserRole))
