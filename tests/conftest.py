"""
Shared pytest fixtures for Prof Annotate.

- Qt always runs offscreen (CI has no display).
- HOME / XDG / APPDATA are redirected into a per-session temp dir *before* any
  `profannotate` import, so tests never read or write the developer's real
  ~/.profannotate, XDG dirs or %APPDATA%.
- `make_dataset` builds small YOLO datasets on disk (structured or flat) with
  real, decodable JPEGs and optional label contents.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path

# ── Environment isolation: must run before profannotate is imported ────────────
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ISOLATED_HOME = Path(tempfile.mkdtemp(prefix="profannotate-test-home-"))
for _var in ("HOME", "USERPROFILE"):
    os.environ[_var] = str(_ISOLATED_HOME)
for _var, _sub in (
    ("XDG_CONFIG_HOME", ".config"),
    ("XDG_CACHE_HOME", ".cache"),
    ("XDG_DATA_HOME", ".local/share"),
    ("XDG_STATE_HOME", ".local/state"),
    ("APPDATA", "AppData/Roaming"),
    ("LOCALAPPDATA", "AppData/Local"),
):
    os.environ[_var] = str(_ISOLATED_HOME / _sub)

import pytest  # noqa: E402

FIXTURES_DIR = Path(__file__).parent / "fixtures"
# Committed 19-keypoint dataset: real labels, generated stand-in images
# (see dataset/README.md, built by tools/make_fixture_dataset.py).
SAMPLE_DATASET = Path(__file__).resolve().parent.parent / "dataset"


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ARG001
    shutil.rmtree(_ISOLATED_HOME, ignore_errors=True)


def pytest_collection_modifyitems(config, items) -> None:  # noqa: ARG001
    """Skip `git`-marked tests when the git CLI is unavailable."""
    if shutil.which("git"):
        return
    skip = pytest.mark.skip(reason="git CLI not installed")
    for item in items:
        if "git" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def isolated_home() -> Path:
    """The fake home directory every test process runs under."""
    return _ISOLATED_HOME


@pytest.fixture
def user_dirs(monkeypatch, tmp_path) -> Path:
    """Every per-user location of the app inside `tmp_path`, on every platform.

    utils/paths reads XDG_* on Linux but APPDATA / LOCALAPPDATA on Windows,
    where Path.home() also follows USERPROFILE rather than HOME. Redirecting
    only XDG_* left Windows tests sharing the session's settings file and
    model folder. Layout: home/, config/, cache/, share/, state/,
    AppData/Roaming/, AppData/Local/ (none created). Ask utils.paths or
    model_catalog for a file's location instead of spelling one out."""
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    for var, sub in (
        ("XDG_CONFIG_HOME", "config"),
        ("XDG_CACHE_HOME", "cache"),
        ("XDG_DATA_HOME", "share"),
        ("XDG_STATE_HOME", "state"),
        ("APPDATA", "AppData/Roaming"),
        ("LOCALAPPDATA", "AppData/Local"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))
    return tmp_path


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    return FIXTURES_DIR


def _write_jpeg(path: Path, size: tuple[int, int] = (32, 24), color=(120, 60, 200)) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="JPEG", quality=70)


DatasetFactory = Callable[..., Path]


@pytest.fixture
def make_dataset(tmp_path: Path) -> DatasetFactory:
    """Factory building a YOLO dataset under `tmp_path`.

    make_dataset(train=3, val=2)                       # structured, no labels
    make_dataset(train=2, labels={"train/img_000": "0 .5 .5 .2 .2"})
    make_dataset(train=4, layout="flat")               # images + labels side by side
    make_dataset(train=1, yaml={"nc": 1, "names": ["person"]})

    `labels` keys are "<split>/<stem>" (structured) or "<stem>" (flat); values
    are the raw label-file text ("" creates an empty label file).
    Returns the dataset root.
    """
    counter = {"n": 0}

    def _make(
        train: int = 0,
        val: int = 0,
        *,
        layout: str = "structured",
        labels: Mapping[str, str] | None = None,
        yaml: Mapping | None = None,
        image_size: tuple[int, int] = (32, 24),
        name: str | None = None,
    ) -> Path:
        counter["n"] += 1
        root = tmp_path / (name or f"dataset{counter['n']}")
        root.mkdir(parents=True, exist_ok=False)
        labels = dict(labels or {})

        if layout == "structured":
            for split, n in (("train", train), ("val", val)):
                for i in range(n):
                    _write_jpeg(root / "images" / split / f"img_{i:03d}.jpg", image_size)
            for key, text in labels.items():
                split, stem = key.split("/", 1)
                p = root / "labels" / split / f"{stem}.txt"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
        elif layout == "flat":
            for i in range(train + val):
                _write_jpeg(root / f"img_{i:03d}.jpg", image_size)
            for stem, text in labels.items():
                (root / f"{stem}.txt").write_text(text, encoding="utf-8")
        else:
            raise ValueError(f"unknown layout {layout!r}")

        if yaml is not None:
            from profannotate.core.dataset.yaml_handler import save_yaml

            assert save_yaml(root, dict(yaml))
        return root

    return _make


def age_tree(root: Path, seconds: float = 60.0) -> None:
    """Set the mtime of every file and folder under `root` (and `root`)
    `seconds` into the past. The index cache never trusts anything modified
    within 2 s of being looked at, which is everything a test just wrote."""
    t = time.time() - seconds
    for dirpath, _dirs, files in os.walk(root, topdown=False):
        for name in files:
            os.utime(os.path.join(dirpath, name), (t, t))
        os.utime(dirpath, (t, t))


@pytest.fixture
def sample_dataset(tmp_path: Path) -> Path:
    """A private copy of the committed `dataset/` (8 train + 2 val, K=19).

    Tests may modify it freely; the committed copy is never written.
    """
    if not (SAMPLE_DATASET / "data.yaml").is_file():
        pytest.fail(f"committed test dataset missing: {SAMPLE_DATASET}")
    dest = tmp_path / "sample"
    shutil.copytree(SAMPLE_DATASET, dest)
    return dest


@pytest.fixture(autouse=True)
def restore_active_schema():
    """Restore the global keypoint schema after every test: loading a model
    selects its schema, and a test that does so must not change the schema
    later tests start with."""
    from profannotate.config import skeleton

    before = skeleton.get_active_schema().name
    yield
    skeleton.set_active_schema(before)
