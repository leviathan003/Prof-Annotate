"""
profannotate/core/inference/model_catalog.py
Which .onnx models auto-annotation can use, and how the choice is stored.

Models come from two folders, scanned every time the list is asked for, so a
model dropped into either one shows up with no code change:

  bundled   models/ next to the app (inside the binary for a packaged build)
  yours     the user models folder: $XDG_DATA_HOME/profannotate/models on
            Linux, %LOCALAPPDATA%\\ProfAnnotate\\models on Windows

The `model/path` setting holds "" for the default bundled model,
"bundled:<file name>" for another bundled one (a packaged build unpacks to a
different temporary folder on every start, so its path cannot be stored),
or an absolute path for anything else.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from profannotate.config.constants import MODELS_DIR, ONNX_MODEL_PATH

BUNDLED_PREFIX = "bundled:"


@dataclass(frozen=True)
class ModelFile:
    path: Path
    source: str  # "bundled" | "yours" | "chosen"
    setting: str  # what `model/path` stores for it

    @property
    def is_default(self) -> bool:
        return self.setting == ""

    @property
    def label(self) -> str:
        if self.is_default:
            return f"{self.path.name}  (bundled, default)"
        where = {"bundled": "bundled", "yours": "your models", "chosen": "chosen file"}
        return f"{self.path.name}  ({where[self.source]})"


def user_models_dir() -> Path:
    """The folder for the annotator's own models (not created)."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ProfAnnotate" / "models"
    from profannotate.utils.paths import user_data_home

    return user_data_home() / "profannotate" / "models"


def _onnx_files(folder: Path) -> list[Path]:
    try:
        return sorted(
            (p for p in folder.iterdir() if p.suffix.lower() == ".onnx" and p.is_file()),
            key=lambda p: p.name.lower(),
        )
    except OSError:
        return []


def resolve(setting: str) -> Path:
    """The model file a `model/path` value names."""
    if not setting:
        return ONNX_MODEL_PATH
    if setting.startswith(BUNDLED_PREFIX):
        return MODELS_DIR / setting[len(BUNDLED_PREFIX) :]
    return Path(setting)


def setting_for(path: Path) -> str:
    """The `model/path` value for a model file."""
    path = Path(path)
    try:
        if path.resolve() == ONNX_MODEL_PATH.resolve():
            return ""
        if path.resolve().parent == MODELS_DIR.resolve():
            return BUNDLED_PREFIX + path.name
    except OSError:
        pass
    return str(path)


def available_models(current: str = "") -> list[ModelFile]:
    """The default model first, then the other bundled models, then the
    user's; `current` (a `model/path` value) is added as a chosen file when
    it is in neither folder."""
    models = [ModelFile(ONNX_MODEL_PATH, "bundled", "")]
    for path in _onnx_files(MODELS_DIR):
        if path.name != ONNX_MODEL_PATH.name:
            models.append(ModelFile(path, "bundled", BUNDLED_PREFIX + path.name))
    for path in _onnx_files(user_models_dir()):
        models.append(ModelFile(path, "yours", str(path)))
    if current and all(m.setting != current for m in models):
        resolved = resolve(current)
        listed = {_key(m.path) for m in models}
        if _key(resolved) in listed:
            # The same file stored another way (e.g. an absolute path into
            # the bundled folder): select the listed entry instead.
            return models
        models.append(ModelFile(resolved, "chosen", current))
    return models


def _key(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path)


def index_of(models: list[ModelFile], setting: str) -> int:
    """Position of the model a `model/path` value names (0 if not listed)."""
    for i, model in enumerate(models):
        if model.setting == setting:
            return i
    wanted = _key(resolve(setting))
    for i, model in enumerate(models):
        if _key(model.path) == wanted:
            return i
    return 0
