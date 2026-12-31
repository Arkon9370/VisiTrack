from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest


def _reload_settings():
    sys.modules.pop("core.config", None)
    return importlib.import_module("core.config")


def test_defaults_when_no_env_set(monkeypatch):
    for var in (
        "FACE_MATCH_THRESHOLD",
        "MIN_FACE_SIZE",
        "INDEX_BACKEND",
        "LIVENESS_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    mod = _reload_settings()
    assert mod.settings.face_match_threshold == 0.72
    assert mod.settings.min_face_size == 40
    assert mod.settings.index_backend == "BRUTE_FORCE"
    assert mod.settings.liveness_enabled is True


def test_env_overrides_are_respected(monkeypatch):
    monkeypatch.setenv("FACE_MATCH_THRESHOLD", "0.65")
    monkeypatch.setenv("MIN_FACE_SIZE", "80")
    monkeypatch.setenv("INDEX_BACKEND", "FAISS")
    monkeypatch.setenv("LIVENESS_ENABLED", "false")

    mod = _reload_settings()
    assert mod.settings.face_match_threshold == 0.65
    assert mod.settings.min_face_size == 80
    assert mod.settings.index_backend == "FAISS"
    assert mod.settings.liveness_enabled is False


def test_settings_is_frozen_dataclass():
    mod = _reload_settings()
    with pytest.raises((AttributeError, TypeError)):
        mod.settings.face_match_threshold = 0.99  # type: ignore[misc]


def test_powershell_scripts_are_ascii():
    # Windows PowerShell 5.1 reads scripts without a BOM as ANSI, and a dash or curly quote then breaks parsing.
    scripts = list((Path(__file__).parents[1] / "scripts").glob("*.ps1"))
    assert scripts
    assert all(script.read_bytes().isascii() for script in scripts)
