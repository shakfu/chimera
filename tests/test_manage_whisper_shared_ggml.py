"""Tests for whisper.cpp compiling against llama.cpp's ggml (WhisperCppBuilder)."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import manage  # noqa: E402

needs_cmake = pytest.mark.skipif(shutil.which("cmake") is None, reason="needs cmake")


@pytest.fixture
def builder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # Project() lays out build/ under the cwd
    return manage.WhisperCppBuilder()


def write_ggml(tree: Path, target: str = "ggml") -> None:
    """Minimal ggml tree: like upstream's, it defines its target in src/."""
    (tree / "src").mkdir(parents=True, exist_ok=True)
    (tree / "CMakeLists.txt").write_text("add_subdirectory(src)\n")
    (tree / "src" / "CMakeLists.txt").write_text(f"add_library({target} INTERFACE)\n")


def configure(builder, parent: Path) -> subprocess.CompletedProcess:
    builder._write_parent_project(parent)
    return subprocess.run(
        ["cmake", "-S", str(parent), "-B", str(parent / "build")],
        capture_output=True, text=True,
    )


@needs_cmake
def test_configure_accepts_llama_ggml(builder, tmp_path):
    write_ggml(builder.llama_ggml)
    write_ggml(builder.src_dir / "ggml")
    (builder.src_dir / "CMakeLists.txt").write_text(
        "if(NOT TARGET ggml)\n  add_subdirectory(ggml)\nendif()\n"
    )
    result = configure(builder, tmp_path / "parent")
    assert result.returncode == 0, result.stderr


@needs_cmake
def test_configure_rejects_whispers_own_ggml(builder, tmp_path):
    # llama.cpp's tree stops defining `ggml`, so whisper falls back to its copy.
    write_ggml(builder.llama_ggml, target="ggml-renamed")
    write_ggml(builder.src_dir / "ggml")
    (builder.src_dir / "CMakeLists.txt").write_text(
        "if(NOT TARGET ggml)\n  add_subdirectory(ggml)\nendif()\n"
    )
    result = configure(builder, tmp_path / "parent")
    assert result.returncode != 0
    assert "whisper.cpp ggml target comes from" in result.stderr


def test_parent_project_adds_llama_ggml_before_whisper(builder, tmp_path):
    builder._write_parent_project(tmp_path / "parent")
    lines = (tmp_path / "parent" / "CMakeLists.txt").read_text().splitlines()
    subdirs = [line for line in lines if line.startswith("add_subdirectory")]
    assert subdirs == [
        f'add_subdirectory("{builder.llama_ggml.as_posix()}" ggml)',
        f'add_subdirectory("{builder.src_dir.as_posix()}" whisper)',
    ]


def test_whisper_skips_ggml_patches(builder):
    assert not any(p.name.startswith("ggml-") for p in builder.source_patches())


def test_max_name_flags_keep_platform_defaults(builder, monkeypatch):
    # A plain CMAKE_CXX_FLAGS replaces MSVC's /EHsc /GR; the _INIT form keeps them.
    monkeypatch.setattr(manage.StableDiffusionCppBuilder, "uses_shared_ggml", staticmethod(lambda: True))
    monkeypatch.setattr(manage.StableDiffusionCppBuilder, "ggml_max_name", classmethod(lambda cls, project=None: 160))
    assert builder.ggml_max_name_flags() == {
        f"CMAKE_{lang}_FLAGS_INIT": "-DGGML_MAX_NAME=160" for lang in ("C", "CXX", "CUDA", "HIP")
    }
