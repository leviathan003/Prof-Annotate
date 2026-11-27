"""ui.workers: one way to run background work, one place to stop it (plan 2.3)."""

from __future__ import annotations

import threading
import time

import pytest

from profannotate.ui import workers

pytestmark = pytest.mark.gui


def test_callbacks_run_on_the_gui_thread(qapp, qtbot) -> None:
    gui = threading.get_ident()
    seen: dict[str, object] = {}

    def job(worker):
        seen["worker_thread"] = threading.get_ident()
        worker.report(1)
        return 42

    workers.run_in_thread(
        job,
        on_done=lambda r: seen.update(done=(r, threading.get_ident())),
        on_progress=lambda p: seen.update(progress=(p, threading.get_ident())),
    )
    qtbot.waitUntil(lambda: "done" in seen, timeout=3000)
    assert seen["worker_thread"] != gui
    assert seen["done"] == (42, gui)
    assert seen["progress"] == (1, gui)
    qtbot.waitUntil(lambda: not workers.live_workers(), timeout=3000)


def test_errors_reach_on_error(qapp, qtbot) -> None:
    errors: list[str] = []

    def job(_worker):
        raise ValueError("boom")

    workers.run_in_thread(job, on_error=errors.append)
    qtbot.waitUntil(lambda: errors == ["boom"], timeout=3000)


def test_stop_all_stops_a_running_loop(qapp, qtbot) -> None:
    owner_done: list[bool] = []

    def job(worker):
        while not worker.stopped:
            time.sleep(0.01)
        return "stopped"

    workers.run_in_thread(job, on_done=lambda r: owner_done.append(r == "stopped"))
    qtbot.waitUntil(lambda: bool(workers.live_workers()), timeout=1000)
    t0 = time.monotonic()
    workers.stop_all(timeout_ms=2000)
    assert time.monotonic() - t0 < 1.5
    qtbot.waitUntil(lambda: owner_done == [True], timeout=2000)
    qtbot.waitUntil(lambda: not workers.live_workers(), timeout=2000)


def test_stop_all_sets_a_loaders_flag(qapp, qtbot, make_dataset) -> None:
    from profannotate.ui.controllers.index_loader import DatasetIndexLoader

    root = make_dataset(train=2)
    loader = DatasetIndexLoader(root, gen=1)
    loader.pace_classes()  # waits for index_taken(), which never comes
    workers.start_worker(loader)
    qtbot.waitUntil(lambda: bool(workers.live_workers()), timeout=1000)
    workers.stop_all(timeout_ms=3000)
    assert loader._stop
    qtbot.waitUntil(lambda: not workers.live_workers(), timeout=3000)


def test_run_in_pool(qapp, qtbot) -> None:
    got: list = []
    workers.run_in_pool(lambda: threading.get_ident(), got.append)
    qtbot.waitUntil(lambda: bool(got), timeout=3000)
    assert got[0] != threading.get_ident()
    qtbot.waitUntil(lambda: not workers._pool_relays, timeout=1000)


def test_run_in_pool_errors(qapp, qtbot) -> None:
    errors: list[str] = []
    workers.run_in_pool(lambda: 1 / 0, on_error=errors.append)
    qtbot.waitUntil(lambda: bool(errors), timeout=3000)
    assert "division" in errors[0]
