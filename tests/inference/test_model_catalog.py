"""Model catalog (plan 4.2): which models the picker offers and how the
choice is stored in `model/path`."""

from __future__ import annotations

from pathlib import Path

import pytest

from profannotate.core.inference import model_catalog as mc


@pytest.fixture
def folders(monkeypatch, tmp_path):
    bundled = tmp_path / "bundle" / "models"
    bundled.mkdir(parents=True)
    default = bundled / "default.onnx"
    default.write_bytes(b"x")
    (bundled / "extra.onnx").write_bytes(b"x")
    monkeypatch.setattr(mc, "MODELS_DIR", bundled)
    monkeypatch.setattr(mc, "ONNX_MODEL_PATH", default)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    user = mc.user_models_dir()
    user.mkdir(parents=True)
    return bundled, user


def test_lists_default_bundled_then_user_models(folders) -> None:
    bundled, user = folders
    (user / "b.onnx").write_bytes(b"x")
    (user / "A.ONNX").write_bytes(b"x")
    (user / "readme.md").write_text("-")
    models = mc.available_models()
    assert [m.setting for m in models] == [
        "",
        "bundled:extra.onnx",
        str(user / "A.ONNX"),
        str(user / "b.onnx"),
    ]
    assert models[0].is_default and "default" in models[0].label
    assert models[2].source == "yours" and "your models" in models[2].label


def test_bundled_models_are_stored_by_name_not_path(folders) -> None:
    bundled, _user = folders
    assert mc.setting_for(bundled / "default.onnx") == ""
    assert mc.setting_for(bundled / "extra.onnx") == "bundled:extra.onnx"
    assert mc.resolve("bundled:extra.onnx") == bundled / "extra.onnx"
    assert mc.resolve("") == bundled / "default.onnx"


def test_a_chosen_file_elsewhere_is_listed_and_selected(folders, tmp_path) -> None:
    far = tmp_path / "far.onnx"
    far.write_bytes(b"x")
    models = mc.available_models(str(far))
    assert models[-1].source == "chosen" and models[-1].path == far
    assert mc.index_of(models, str(far)) == len(models) - 1


def test_an_absolute_path_into_a_listed_folder_selects_that_entry(folders) -> None:
    bundled, _user = folders
    models = mc.available_models(str(bundled / "extra.onnx"))
    assert all(m.source != "chosen" for m in models)
    assert models[mc.index_of(models, str(bundled / "extra.onnx"))].setting == "bundled:extra.onnx"


def test_missing_folders_are_fine(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(mc, "MODELS_DIR", tmp_path / "nope")
    monkeypatch.setattr(mc, "ONNX_MODEL_PATH", tmp_path / "nope" / "m.onnx")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "also-nope"))
    assert [m.setting for m in mc.available_models()] == [""]


def test_user_models_dir_per_platform(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.setattr(mc.sys, "platform", "linux")
    assert mc.user_models_dir() == tmp_path / "share" / "profannotate" / "models"
    monkeypatch.setattr(mc.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    assert mc.user_models_dir() == Path(tmp_path / "local") / "ProfAnnotate" / "models"


def test_model_path_setting_resolves_through_the_catalog(isolated_settings, folders) -> None:
    from profannotate.core.inference import engine
    from profannotate.utils import settings

    bundled, _user = folders
    settings.set("model/path", "bundled:extra.onnx")
    assert engine.model_path_setting() == bundled / "extra.onnx"
