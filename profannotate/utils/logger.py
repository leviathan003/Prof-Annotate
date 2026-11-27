"""
profannotate/utils/logger.py
Centralised logging setup.
"""

from __future__ import annotations

import logging
import sys

from profannotate.utils.paths import log_dir


def is_packaged() -> bool:
    """True when running as a frozen/packaged build (Nuitka onefile binary/exe).

    In packaged builds we never write to the console — all user-facing
    information is surfaced through the UI instead. Logs still go to the
    on-disk log file for support/debugging.
    """
    if "__compiled__" in globals():  # set in every Nuitka-compiled module
        return True
    return bool(getattr(sys, "frozen", False))


def setup_logging(level: int = logging.INFO) -> None:
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%H:%M:%S"

    # File log always; console log only in unpackaged (dev) runs so packaged
    # builds stay silent on stdout/stderr.
    handlers: list[logging.Handler] = []
    try:
        # Fails when the state directory is a plain file or HOME is
        # read-only — logging must never abort startup.
        log_file = log_dir() / "profannotate.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    except OSError:
        pass
    if not is_packaged() or not handlers:
        handlers.append(logging.StreamHandler(sys.stdout))

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, handlers=handlers)
    # Quiet noisy third-party loggers
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("onnxruntime").setLevel(logging.WARNING)
    logging.getLogger("git").setLevel(logging.WARNING)
