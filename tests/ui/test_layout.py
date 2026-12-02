"""The 4.1 layout: tool strip, navigation strip, tabbed inspector, Instances
tab, status chips, empty states and Prof.'s collapsible workshop — driven
through the real main window on the committed sample dataset."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt

from profannotate.utils import settings

pytestmark = pytest.mark.gui


@pytest.fixture
def opened(main_window, sample_dataset, qtbot):
    win = main_window
    win.dataset.open_dataset(sample_dataset)
    qtbot.waitUntil(
        lambda: (
            win.progress.dialog is None
            and win.canvas.image_path is not None
            and win.dataset.index is not None
        ),
        timeout=5000,
    )
    return win


# ── Structure ────────────────────────────────────────────────────────────────


def test_inspector_tabs_in_plan_order(main_window) -> None:
    ins = main_window.inspector
    widgets = [ins.widget(i) for i in range(ins.count())]
    w = main_window
    assert widgets == [w.instances_panel, w.yaml_editor, w.json_editor, w.history_panel, w.scm_panel]
    titles = [ins.title(x) for x in widgets]
    assert titles == ["Instances", "data.yaml", "JSON", "History", "Git"]
    # Only the current tab spells its title; the rest are icons with tooltips.
    ins.setCurrentWidget(w.history_panel)
    texts = [ins.tabText(i) for i in range(ins.count())]
    assert texts == ["", "", "", "History", ""]
    assert all(ins.tabToolTip(i) for i in range(ins.count()))
    assert all(not ins.tabIcon(i).isNull() for i in range(ins.count()))


def test_panels_in_tabs_drop_their_own_headers(main_window) -> None:
    from PySide6.QtWidgets import QLabel

    for panel in (main_window.json_editor, main_window.yaml_editor, main_window.scm_panel):
        headers = panel.findChildren(QLabel, "section_header", Qt.FindChildOption.FindDirectChildrenOnly)
        assert headers and all(not h.isVisibleTo(panel) for h in headers)


def test_tutorial_targets_exist(main_window) -> None:
    from profannotate.ui.tutorial import _build_steps

    for step in _build_steps():
        assert step.target_attr is None or getattr(main_window, step.target_attr, None) is not None, (
            step.title
        )


# ── Empty states ─────────────────────────────────────────────────────────────


def test_canvas_empty_state_until_an_image_shows(main_window, sample_dataset, qtbot) -> None:
    win = main_window
    empty = win.canvas.empty_state
    assert empty.isVisibleTo(win.canvas)
    assert win.canvas.property("border_state") == "empty"  # no alarming red frame
    # The window answers these with modal file dialogs; only the signals matter here.
    win.canvas.open_dataset_requested.disconnect()
    win.canvas.create_dataset_requested.disconnect()
    with qtbot.waitSignal(win.canvas.open_dataset_requested):
        empty.buttons["open"].click()
    with qtbot.waitSignal(win.canvas.create_dataset_requested):
        empty.buttons["create"].click()
    win.dataset.open_dataset(sample_dataset)
    qtbot.waitUntil(lambda: win.canvas.image_path is not None, timeout=5000)
    assert not empty.isVisibleTo(win.canvas)
    assert not win.file_explorer.empty_state.isVisibleTo(win.file_explorer)


def test_explorer_empty_state_asks_to_open(main_window, qtbot) -> None:
    explorer = main_window.file_explorer
    explorer.open_folder_requested.disconnect()  # the window would open a file dialog
    with qtbot.waitSignal(explorer.open_folder_requested):
        explorer.empty_state.buttons["open"].click()


# ── Tool strip ↔ canvas ──────────────────────────────────────────────────────


def test_tool_strip_mirrors_the_draw_mode(opened, qtbot) -> None:
    win = opened
    strip, canvas = win.tool_strip, win.canvas
    canvas.toggle_draw_mode("bbox")  # what B does
    assert canvas.draw_mode() == "bbox"
    assert strip.tool_buttons["bbox"].isChecked()
    strip.tool_buttons["bbox"].click()  # click again: leave the mode
    assert canvas.draw_mode() == ""
    assert not any(b.isChecked() for b in strip.tool_buttons.values())


def test_a_mode_the_canvas_refuses_leaves_the_button_up(opened, dialogs) -> None:
    win = opened
    win.canvas._deselect()
    win.tool_strip.tool_buttons["seg"].click()  # a mask needs a selected box
    assert win.canvas.draw_mode() == ""
    assert not win.tool_strip.tool_buttons["seg"].isChecked()
    assert dialogs.errors  # Prof. explained why


def test_tool_strip_actions_reach_the_canvas(opened, qtbot, monkeypatch) -> None:
    from profannotate.ui.dialogs.autoannotate_prompt import AutoAnnotatePrompt

    from .conftest import REJECT

    win = opened
    asked: list[str] = []
    monkeypatch.setattr(AutoAnnotatePrompt, "exec", lambda self: asked.append("auto") or REJECT)
    with qtbot.waitSignal(win.canvas.auto_annotate_triggered):
        win.tool_strip.auto_btn.click()
    assert asked == ["auto"]  # the auto-annotate prompt opened (and was declined)
    with qtbot.waitSignal(win.canvas.save_requested, timeout=2000, raising=False):
        win.tool_strip.save_btn.click()


# ── Navigation strip ─────────────────────────────────────────────────────────


def test_nav_strip_position_and_buttons(opened, qtbot) -> None:
    win = opened
    total = win.dataset.index.total
    nav = win.nav_strip
    assert nav.counter.text() == f"1 / {total}"
    assert not nav.prev_btn.isEnabled() and nav.next_btn.isEnabled()
    first = win.canvas.image_path
    nav.next_btn.click()
    qtbot.waitUntil(lambda: win.canvas.image_path != first, timeout=3000)
    assert nav.counter.text() == f"2 / {total}"
    assert nav.prev_btn.isEnabled()


def test_nav_strip_progress_follows_the_stats(opened, qtbot) -> None:
    win = opened
    total = win.dataset.index.total
    win.stats_panel.refresh()
    label = win.nav_strip.progress_label.text()
    assert f"/ {total}" in label
    win.stats_panel.progress_changed.emit(3, 10, "done")
    assert win.nav_strip.progress_label.text() == "3 / 10 done  ·  30%"
    assert win.nav_strip.progress.value() == 3


# ── Instances tab ────────────────────────────────────────────────────────────


def test_instances_tab_lists_the_canvas_image(opened, qtbot) -> None:
    win = opened
    panel = win.instances_panel
    n = len(win.canvas.annotations().instances)
    assert n > 0
    assert panel.count() == n
    first = panel.list.item(0).text()
    assert first.startswith("#1  person") and "box" in first and "kpts" in first


def test_clicking_an_instance_selects_it_on_the_canvas(opened, qtbot) -> None:
    win = opened
    panel = win.instances_panel
    with qtbot.waitSignal(win.canvas.instance_selected) as sel:
        panel.instance_clicked.emit(0)
    assert sel.args[1] == 0
    assert win.json_editor.selected_index() == 0
    assert panel.list.currentRow() == 0
    win.canvas._deselect()
    assert panel.list.currentRow() == -1


def test_double_click_opens_the_json_tab(opened) -> None:
    win = opened
    win.instances_panel.instance_activated.emit(0)
    assert win.inspector.currentWidget() is win.json_editor
    assert win.json_editor.selected_index() == 0


def test_instances_follow_edits(opened, qtbot) -> None:
    win = opened
    panel = win.instances_panel
    before = panel.count()
    ann = win.canvas.annotations()
    ann.remove_instance(0)
    win.canvas.annotations_changed.emit(ann)
    qtbot.waitUntil(lambda: panel.count() == before - 1, timeout=1000)


# ── data.yaml tab title ──────────────────────────────────────────────────────


def test_yaml_tab_shows_unsaved_edits(opened) -> None:
    win = opened
    win.yaml_editor.yaml_dirty_changed.emit(True)
    assert win.inspector.title(win.yaml_editor) == "data.yaml •"
    win.yaml_editor.yaml_dirty_changed.emit(False)
    assert win.inspector.title(win.yaml_editor) == "data.yaml"


# ── Status chips ─────────────────────────────────────────────────────────────


def test_status_chips_filter_and_count(main_window) -> None:
    from profannotate.ui.widgets.file_explorer import CollabView

    explorer = main_window.file_explorer
    chips = explorer._status_chips
    assert not chips.isVisibleTo(explorer)  # no shared dataset: no marks
    explorer.set_collab(CollabView(state=main_window.collab.state, prefix="", me="me"))
    assert chips.isVisibleTo(explorer)
    explorer.set_status_counts({"done": 3, "review": 1}, 10)
    assert chips.chips["done"].text() == "Done 3"
    assert chips.chips["todo"].text() == "Todo 6"
    assert chips.chips[None].text() == "All 10"
    chips.chips["review"].click()
    assert explorer.filter.status == "review"
    chips.chips[None].click()
    assert explorer.filter.status is None


# ── Workshop ─────────────────────────────────────────────────────────────────


def test_workshop_folds_and_the_fold_is_remembered(main_window, qtbot) -> None:
    win = main_window
    shop = win.workshop
    assert not shop.is_collapsed()
    shop.header.click()
    assert shop.is_collapsed()
    assert not win.prof_widget.isVisibleTo(shop)
    assert shop.maximumHeight() == shop.header.sizeHint().height()
    win.inspector.setCurrentWidget(win.history_panel)
    win.layout_ctl.save()
    assert settings.get("layout/workshop_collapsed") is True
    assert settings.get("layout/inspector_tab") == 3
    assert len(settings.get("layout/right_splitter")) == 2

    from profannotate.ui.main_window import MainWindow

    again = MainWindow()
    qtbot.addWidget(again)
    assert again.workshop.is_collapsed()
    assert again.inspector.currentWidget() is again.history_panel
    shop.header.click()
    assert not shop.is_collapsed() and win.prof_widget.isVisibleTo(shop)
    settings.set("layout/workshop_collapsed", False)
    settings.set("layout/inspector_tab", 0)


def test_an_old_three_pane_right_splitter_is_ignored(main_window, qtbot) -> None:
    settings.set("layout/right_splitter", [100, 200, 300])
    from profannotate.ui.main_window import MainWindow

    win = MainWindow()
    qtbot.addWidget(win)
    assert len(win.right_splitter.sizes()) == 2
    settings.set("layout/right_splitter", [])


def test_nav_total_grows_while_the_index_streams(main_window, make_dataset, qtbot, monkeypatch) -> None:
    """A big dataset arrives in chunks: the counter's total follows them
    (it stuck at the first chunk's 2,000 on an 18k dataset)."""
    from profannotate.ui.controllers import index_loader

    loader_cls = next(
        c for c in vars(index_loader).values() if isinstance(c, type) and "chunk_size" in vars(c)
    )
    monkeypatch.setattr(loader_cls, "chunk_size", 5)
    root = make_dataset(train=12, yaml={"nc": 1, "names": ["person"], "kpt_shape": [0, 3]})
    main_window.dataset.start_index_load(root, flat=False, gen_yaml=False)
    qtbot.waitUntil(
        lambda: main_window.dataset.index is not None and main_window.dataset.index.total == 12,
        timeout=5000,
    )
    qtbot.waitUntil(lambda: main_window.nav_strip.counter.text() == "1 / 12", timeout=3000)
