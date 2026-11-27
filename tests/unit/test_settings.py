"""Settings: typed QSettings INI and the one-time v1 migration (plan 2.4)."""

from __future__ import annotations

import json

import pytest

from profannotate.utils import settings


@pytest.fixture
def fresh_settings(monkeypatch, tmp_path):
    """A settings file of its own, and a v1 directory to migrate from."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    settings._forget_store()
    yield tmp_path
    settings._forget_store()


def test_defaults_when_unset(fresh_settings) -> None:
    assert settings.get("performance/prefetch_window") == 12
    assert settings.get("app/tutorial_seen") is False
    assert settings.get("layout/splitter") == []


def test_values_round_trip_with_their_types(fresh_settings) -> None:
    settings.set("performance/prefetch_window", 20)
    settings.set("appearance/ui_scale", 1.25)
    settings.set("app/tutorial_seen", True)
    settings.set("layout/splitter", [200, 900, 300])
    settings.set("general/annotator_name", "Ada")
    settings._forget_store()  # read back from the file
    assert settings.get("performance/prefetch_window") == 20
    assert settings.get("appearance/ui_scale") == 1.25
    assert settings.get("app/tutorial_seen") is True
    assert settings.get("layout/splitter") == [200, 900, 300]
    assert settings.get("general/annotator_name") == "Ada"
    ini = (fresh_settings / "config" / "profannotate" / "settings.ini").read_text()
    assert "prefetch_window=20" in ini


def test_broken_values_fall_back_to_the_default(fresh_settings) -> None:
    ini = fresh_settings / "config" / "profannotate" / "settings.ini"
    ini.parent.mkdir(parents=True)
    ini.write_text("[performance]\nprefetch_window=lots\n[layout]\nsplitter=a,b\n")
    settings._forget_store()
    assert settings.get("performance/prefetch_window") == 12
    assert settings.get("layout/splitter") == []


def test_unknown_key_is_refused(fresh_settings) -> None:
    with pytest.raises(KeyError):
        settings.set("nope/key", 1)


def test_migrates_v1_preferences_layout_and_sessions(fresh_settings) -> None:
    old = fresh_settings / "home" / ".profannotate"
    (old / "sessions").mkdir(parents=True)
    (old / "preferences.json").write_text(json.dumps({"tutorial_seen": True}))
    (old / "layout.json").write_text(
        json.dumps({"splitter": [1, 2, 3], "right_splitter": [4, 5, 6], "geometry": "abcd"})
    )
    (old / "sessions" / "0123.json").write_text("{}")
    done = settings.migrate_legacy()
    assert "preferences" in done and "1 session(s)" in done
    assert settings.get("app/tutorial_seen") is True
    assert settings.get("layout/splitter") == [1, 2, 3]
    assert settings.get("layout/geometry") == "abcd"
    moved = fresh_settings / "state" / "profannotate" / "sessions" / "0123.json"
    assert moved.is_file() and not (old / "sessions" / "0123.json").exists()
    assert settings.migrate_legacy() == [], "once only"


def test_migration_never_overwrites_new_settings(fresh_settings) -> None:
    old = fresh_settings / "home" / ".profannotate"
    old.mkdir(parents=True)
    (old / "layout.json").write_text(json.dumps({"splitter": [1, 2, 3]}))
    settings.set("layout/splitter", [7, 8, 9])
    settings.migrate_legacy()
    assert settings.get("layout/splitter") == [7, 8, 9]


def test_migration_survives_garbage(fresh_settings) -> None:
    old = fresh_settings / "home" / ".profannotate"
    old.mkdir(parents=True)
    (old / "preferences.json").write_text("{not json")
    (old / "layout.json").write_text("[1, 2]")
    assert settings.migrate_legacy() == []
    assert settings.get("app/legacy_migrated") is True


def test_annotator_falls_back_to_git(fresh_settings, monkeypatch) -> None:
    monkeypatch.setattr(settings, "git_identity", lambda: ("Git Name", "git@x.org"))
    assert settings.annotator() == ("Git Name", "git@x.org")
    settings.set("general/annotator_name", "Ada")
    assert settings.annotator() == ("Ada", "git@x.org")
