"""
profannotate/ui/workers.py
Background work without the QThread/moveToThread boilerplate.

- `run_in_thread(fn, on_done, on_error, on_progress)` runs `fn(worker)` on its
  own QThread. `fn` may call `worker.report(payload)` (delivered to
  `on_progress`) and should check `worker.stopped` between items.
- `start_worker(worker)` runs an existing QObject worker (one with `run()`, a
  `finished` signal and a `_stop` flag), for workers with signals of their own
  such as the dataset index loader.
- `run_in_pool(fn, on_done, on_error)` runs a short task on the global
  QThreadPool (a git lookup per image, creating label files).
- `stop_all(owner)` is the one shutdown point: every live worker is told to
  stop, then each thread gets a bounded wait. A QThread object collected while
  its thread still runs aborts the process, so the registry keeps both alive
  until the thread has finished.

Callbacks always run on the GUI thread: they are invoked through a relay
QObject created on the calling (GUI) thread. A plain function connected to a
worker's signal would run on the worker thread.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QRunnable, QThread, QThreadPool, Signal, Slot

logger = logging.getLogger(__name__)

# id(worker) -> (thread, worker, relay or None, owner or None)
_live: dict[int, tuple[QThread, QObject, Optional[QObject], Optional[QObject]]] = {}
_live_lock = threading.Lock()


class FnWorker(QObject):
    """Runs `fn(self)` on a worker thread (see run_in_thread)."""

    done = Signal(object)
    failed = Signal(str)
    progress = Signal(object)
    finished = Signal()

    def __init__(self, fn: Callable[["FnWorker"], Any]) -> None:
        super().__init__()
        self._fn = fn
        self._stop = False

    @property
    def stopped(self) -> bool:
        return self._stop

    def stop(self) -> None:
        self._stop = True

    def report(self, payload: Any = None) -> None:
        self.progress.emit(payload)

    def run(self) -> None:
        try:
            result = self._fn(self)
        except Exception as exc:
            logger.exception("Background task failed")
            self.failed.emit(str(exc))
        else:
            self.done.emit(result)
        finally:
            self.finished.emit()


class _Relay(QObject):
    """Lives on the GUI thread; forwards worker signals to the callbacks."""

    def __init__(self, on_done=None, on_error=None, on_progress=None) -> None:
        super().__init__()
        self._on_done = on_done
        self._on_error = on_error
        self._on_progress = on_progress

    @Slot(object)
    def done(self, result) -> None:
        if self._on_done is not None:
            self._on_done(result)

    @Slot(str)
    def failed(self, message: str) -> None:
        if self._on_error is not None:
            self._on_error(message)

    @Slot(object)
    def progress(self, payload) -> None:
        if self._on_progress is not None:
            self._on_progress(payload)


def start_worker(
    worker: QObject,
    *,
    owner: QObject | None = None,
    relay: QObject | None = None,
    quit_on: tuple[str, ...] = ("finished",),
) -> QThread:
    """Run `worker.run()` on a new thread that quits when any of the
    `quit_on` signals fires (a worker whose `failed` doesn't also emit
    `finished` passes both). `owner` parents the QThread; leave it None for
    a worker whose dialog may close first (the registry keeps it alive)."""
    thread = QThread(owner)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    for name in quit_on:
        getattr(worker, name).connect(thread.quit)  # quit() is thread-safe
    key = id(worker)
    with _live_lock:
        _live[key] = (thread, worker, relay, owner)

    def _forget() -> None:
        with _live_lock:
            _live.pop(key, None)

    # Emitted by the finishing thread itself; the registry lock makes that safe.
    thread.finished.connect(_forget)
    thread.finished.connect(thread.deleteLater)
    thread.start()
    return thread


def run_in_thread(
    fn: Callable[[FnWorker], Any],
    on_done: Callable[[Any], None] | None = None,
    on_error: Callable[[str], None] | None = None,
    on_progress: Callable[[Any], None] | None = None,
    *,
    owner: QObject | None = None,
) -> FnWorker:
    """Run `fn(worker)` on its own thread; callbacks run on the GUI thread."""
    worker = FnWorker(fn)
    relay = _Relay(on_done, on_error, on_progress)
    worker.done.connect(relay.done)
    worker.failed.connect(relay.failed)
    worker.progress.connect(relay.progress)
    start_worker(worker, owner=owner, relay=relay)
    return worker


def live_workers(owner: QObject | None = None) -> list[QObject]:
    with _live_lock:
        entries = list(_live.values())
    return [w for (_t, w, _r, o) in entries if owner is None or o is owner]


def stop_all(owner: QObject | None = None, timeout_ms: int = 3000) -> None:
    """Tell every live worker (of `owner`, or all) to stop, then wait a
    bounded time for each thread."""
    with _live_lock:
        entries = [e for e in _live.values() if owner is None or e[3] is owner]
    for _thread, worker, _relay, _owner in entries:
        stop = getattr(worker, "stop", None)
        if callable(stop):
            stop()
        else:
            worker._stop = True  # the loaders' cooperative flag
    for thread, _worker, _relay, _owner in entries:
        try:
            if thread.isRunning():
                thread.quit()  # takes effect once the worker returns
                thread.wait(timeout_ms)
        except RuntimeError:
            pass  # already deleted via deleteLater


# ── Thread-pool tasks ─────────────────────────────────────────────────────────


class _PoolSignals(QObject):
    done = Signal(object)
    failed = Signal(str)


class _PoolTask(QRunnable):
    def __init__(self, fn: Callable[[], Any], signals: _PoolSignals) -> None:
        super().__init__()
        self._fn = fn
        self._signals = signals
        self.setAutoDelete(True)

    def run(self) -> None:  # noqa: D401
        try:
            result = self._fn()
        except Exception as exc:
            logger.exception("Pool task failed")
            self._signals.failed.emit(str(exc))
            return
        self._signals.done.emit(result)


class _PoolRelay(_Relay):
    """A _Relay that lets itself go once its task has reported. With an
    `owner`, the callbacks are skipped once that object is destroyed (a
    status read can finish after its window has gone)."""

    def __init__(self, on_done, on_error, owner=None) -> None:
        super().__init__(on_done, on_error)
        self._owner = owner
        self.signals = _PoolSignals()
        self.signals.done.connect(self.done)
        self.signals.failed.connect(self.failed)

    def _owner_gone(self) -> bool:
        if self._owner is None:
            return False
        import shiboken6

        return not shiboken6.isValid(self._owner)

    @Slot(object)
    def done(self, result) -> None:
        try:
            if not self._owner_gone():
                super().done(result)
        finally:
            self._release()

    @Slot(str)
    def failed(self, message: str) -> None:
        try:
            if not self._owner_gone():
                super().failed(message)
        finally:
            self._release()

    def _release(self) -> None:
        from PySide6.QtCore import QTimer

        # Dropped on the next loop turn, not inside its own slot.
        QTimer.singleShot(0, lambda: _pool_relays.discard(self))


_pool_relays: set[QObject] = set()


def run_in_pool(
    fn: Callable[[], Any],
    on_done: Callable[[Any], None] | None = None,
    on_error: Callable[[str], None] | None = None,
    *,
    owner: QObject | None = None,
) -> None:
    """Run a short `fn()` on the global pool; callbacks on the GUI thread,
    skipped if `owner` (usually the window) was destroyed meanwhile."""
    relay = _PoolRelay(on_done, on_error, owner)
    _pool_relays.add(relay)
    QThreadPool.globalInstance().start(_PoolTask(fn, relay.signals))
