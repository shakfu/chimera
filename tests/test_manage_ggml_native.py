"""GGML_NATIVE reaches every builder that compiles ggml-cpu."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import manage  # noqa: E402

BUILDERS = [
    manage.LlamaCppBuilder,
    manage.WhisperCppBuilder,
    manage.StableDiffusionCppBuilder,
]


@pytest.mark.parametrize("cls", BUILDERS)
@pytest.mark.parametrize("env,expected", [("0", "OFF"), ("1", "ON")])
def test_ggml_native_forwarded(cls, env, expected, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GGML_NATIVE", env)
    assert cls().get_backend_cmake_options()["GGML_NATIVE"] == expected


@pytest.mark.parametrize("cls", BUILDERS)
def test_ggml_native_unset_leaves_upstream_default(cls, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GGML_NATIVE", raising=False)
    assert "GGML_NATIVE" not in cls().get_backend_cmake_options()
