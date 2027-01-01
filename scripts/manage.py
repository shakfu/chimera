#!/usr/bin/env python3

"""manage.py: chimera build manager.

Drives the third-party dependency build for chimera (llama.cpp, whisper.cpp,
stable-diffusion.cpp). Uses only the Python stdlib. The four-version block at
module scope is parsed by the top-level CMakeLists.txt -- keep it intact.

usage: manage.py [-h] [-v]  ...

chimera build manager

    build           fetch + build llama.cpp / whisper.cpp / stable-diffusion.cpp
                    into thirdparty/<project>/{include,lib}
    build_chimera   end-to-end build: vendor deps + configure + build chimera
                    (the no-make path; works on Windows without GNU make)
    download        download a Llama or Whisper model for testing
    info            show pinned + checked-out dependency versions
    clean           remove build/ and thirdparty/<project>/{bin,lib,include}

Backend support (via build command flags or environment variables):
    --metal, -m       Enable Metal backend (macOS)
    --cuda, -c        Enable CUDA backend (NVIDIA GPUs)
    --vulkan, -V      Enable Vulkan backend (cross-platform)
    --sycl, -y        Enable SYCL backend (Intel GPUs)
    --hip, -H         Enable HIP/ROCm backend (AMD GPUs)
    --opencl, -o      Enable OpenCL backend
    --cpu-only, -C    Disable all GPU backends

Environment variables:
    GGML_METAL=1      Enable Metal backend (default ON on macOS)
    GGML_CUDA=1       Enable CUDA backend
    GGML_VULKAN=1     Enable Vulkan backend
    GGML_SYCL=1       Enable SYCL backend
    GGML_HIP=1        Enable HIP/ROCm backend
    GGML_OPENCL=1     Enable OpenCL backend
    SD_USE_VENDORED_GGML=0   Share llama.cpp's ggml with stable-diffusion.cpp
                             (required for chimera's static link).
"""

import argparse
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable, NoReturn, Optional, TypeVar, Union
from urllib.request import urlretrieve

# ----------------------------------------------------------------------------
# type aliases

Pathlike = Union[str, Path]

# ----------------------------------------------------------------------------
# env helpers


def getenv(key: str, default: bool = False) -> bool:
    """Convert '0','1' env values to bool {True, False}."""
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return bool(int(value))
    except ValueError:
        logging.getLogger(__name__).warning(
            f"Invalid boolean value for {key}: {value}, using default {default}"
        )
        return default


def setenv(key: str, default: str) -> str:
    """get environ variable if it exists, else set default"""
    if key in os.environ:
        return os.getenv(key, default)
    os.environ[key] = default
    return default


# ----------------------------------------------------------------------------
# constants

PYTHON = sys.executable
PLATFORM = platform.system()
ARCH = platform.machine()
PY_VER_MINOR = sys.version_info.minor

PATCH_DIR = Path(__file__).resolve().parent / "patches"

# Version block. CMakeLists.txt parses these four constants out of this file
# to stamp the chimera binary at compile time. Keep names and "X = "Y"" form.
CHIMERA_VERSION = "1.1.2"
LLAMACPP_VERSION = "b13865"  # equivalent to v1.3.0
# Compiled against llama.cpp's ggml, not its own; see WhisperCppBuilder.build.
WHISPERCPP_VERSION = "v1.9.5"
# Floor: master-883. From master-817 sd.cpp calls ops that exist only in
# leejet's ggml fork. master-883 (leejet/stable-diffusion.cpp#1999) added
# SD_USE_UPSTREAM_GGML, which compiles those calls out, and SD_GGML_SOURCE_DIR;
# see StableDiffusionCppBuilder._ggml_options.
SDCPP_VERSION = "master-1094-3bad892"
# linenoise: shakfu's fork.
LINENOISE_VERSION = "2.1"
# SQLite amalgamation; upstream files live at sqlite.org/<year>/
# sqlite-amalgamation-<digits>.zip, where the digits encode major*1000000 +
# minor*10000 + patch*100. 3470000 == 3.47.0.
SQLITE_VERSION = "3.47.0"
SQLITE_VERSION_URL_DIGITS = "3470000"
SQLITE_VERSION_URL_YEAR = "2024"
# sqlite-vec: vendored single-file extension built by chimera_db.cpp via
# sqlite3_vec_init. We pin a release tag for reproducibility.
SQLITE_VEC_VERSION = "v0.1.6"

if PLATFORM == "Darwin":
    MACOSX_DEPLOYMENT_TARGET = setenv("MACOSX_DEPLOYMENT_TARGET", "12.6")
DEBUG = getenv("DEBUG", default=True)
COLOR = getenv("COLOR", default=True)

# ----------------------------------------------------------------------------
# logging config


class CustomFormatter(logging.Formatter):
    """custom logging formatting class"""

    white = "\x1b[97;20m"
    grey = "\x1b[38;20m"
    green = "\x1b[32;20m"
    cyan = "\x1b[36;20m"
    yellow = "\x1b[33;20m"
    red = "\x1b[31;20m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"
    fmt = "%(asctime)s - {}%(levelname)s{} - %(name)s.%(funcName)s - %(message)s"

    FORMATS = {
        logging.DEBUG: fmt.format(grey, reset),
        logging.INFO: fmt.format(green, reset),
        logging.WARNING: fmt.format(yellow, reset),
        logging.ERROR: fmt.format(red, reset),
        logging.CRITICAL: fmt.format(bold_red, reset),
    }

    def format(self, record: logging.LogRecord) -> str:
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, datefmt="%H:%M:%S")
        return formatter.format(record)


handler = logging.StreamHandler()
handler.setFormatter(CustomFormatter())
logging.basicConfig(level=logging.DEBUG if DEBUG else logging.INFO, handlers=[handler])

# ----------------------------------------------------------------------------
# utility classes


class ShellCmd:
    """Provides platform-agnostic file/folder + shell helpers."""

    log: logging.Logger

    def cmd(self, shellcmd: str, cwd: Pathlike = ".") -> None:
        """Run shell command within working directory.

        WARNING: shell=True for convenience. Only call with trusted input.
        """
        cwd_path = Path(cwd).resolve()
        self.log.info(shellcmd)
        try:
            subprocess.check_call(shellcmd, shell=True, cwd=str(cwd_path))
        except subprocess.CalledProcessError:
            self.log.critical("", exc_info=True)
            sys.exit(1)

    def download(
        self,
        url: str,
        tofolder: Optional[Pathlike] = None,
        max_size: int = 1024 * 1024 * 100,
    ) -> Pathlike:
        """Download a file from a url to an optional folder."""
        if not url.startswith(("https://", "http://")):
            raise ValueError(f"Unsupported URL scheme: {url}")
        basename = os.path.basename(url)
        if ".." in basename or basename.startswith("/"):
            raise ValueError(f"Invalid filename in URL: {url}")

        _path = Path(basename)
        if tofolder:
            _path = Path(tofolder).resolve().joinpath(_path)
            if _path.exists():
                return _path

        self.log.info(f"Downloading {url} to {_path}")
        filename, _ = urlretrieve(url, filename=_path)

        if _path.stat().st_size > max_size:
            _path.unlink()
            raise ValueError(
                f"Downloaded file exceeds size limit: {_path.stat().st_size} > {max_size}"
            )
        return Path(filename)

    def extract(self, archive: Pathlike, tofolder: Pathlike = ".") -> None:
        """Extract archive with path traversal protection."""
        tofolder_resolved = Path(tofolder).resolve()

        def safe_extract_tar(
            members: list[tarfile.TarInfo], dest: Path
        ) -> list[tarfile.TarInfo]:
            for member in members:
                member_path = (dest / member.name).resolve()
                if not str(member_path).startswith(str(dest)):
                    raise ValueError(f"Attempted path traversal in tar: {member.name}")
            return members

        if tarfile.is_tarfile(archive):
            with tarfile.open(archive) as tar:
                safe_members = safe_extract_tar(tar.getmembers(), tofolder_resolved)
                tar.extractall(tofolder_resolved, members=safe_members)
        elif zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zip_file:
                for info in zip_file.infolist():
                    extracted_path = (tofolder_resolved / info.filename).resolve()
                    if not str(extracted_path).startswith(str(tofolder_resolved)):
                        raise ValueError(
                            f"Attempted path traversal in zip: {info.filename}"
                        )
                zip_file.extractall(tofolder_resolved)
        else:
            raise TypeError("cannot extract from this file.")

    def fail(self, msg: str, *args: object) -> NoReturn:
        """exits the program with an error msg."""
        self.log.critical(msg, *args)
        sys.exit(1)

    def git_clone(
        self,
        url: str,
        branch: Optional[str] = None,
        directory: Optional[Pathlike] = None,
        recurse: bool = False,
        cwd: Pathlike = ".",
    ) -> None:
        if branch and re.fullmatch(r"[0-9a-f]{40}", branch):
            # `clone --branch` takes only tags and branches; fetch a commit by sha.
            dest = Path(cwd) / (directory or url.rstrip("/").split("/")[-1].removesuffix(".git"))
            dest.mkdir(parents=True)
            self.cmd(f"git init -q && git remote add origin {url}", cwd=dest)
            self.cmd(f"git fetch -q --depth 1 origin {branch} && git checkout -q FETCH_HEAD", cwd=dest)
            if recurse:
                self.cmd("git submodule update --init --recursive --depth 1", cwd=dest)
            return
        _cmds = ["git clone --depth 1"]
        if branch:
            _cmds.append(f"--branch {branch}")
        if recurse:
            _cmds.append("--recurse-submodules --shallow-submodules")
        _cmds.append(url)
        if directory:
            _cmds.append(str(directory))
        self.cmd(" ".join(_cmds), cwd=cwd)

    def copy(self, src: Pathlike, dst: Pathlike) -> None:
        """copy file or folder -- behaves like `cp -rf`."""
        self.log.info("copy %s to %s", src, dst)
        src, dst = Path(src), Path(dst)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    def remove(self, path: Pathlike, silent: bool = False) -> None:
        """Remove file or folder."""

        def remove_readonly(func: Any, path: Any, exc_info: Any) -> None:
            if PY_VER_MINOR < 11:
                if func not in (os.unlink, os.rmdir) or exc_info[1].winerror != 5:
                    raise exc_info[1]
            else:
                if func not in (os.unlink, os.rmdir) or exc_info.winerror != 5:
                    raise exc_info
            os.chmod(path, stat.S_IWRITE)
            func(path)

        path = Path(path)
        if path.is_dir():
            if not silent:
                self.log.info("remove folder: %s", path)
            if PY_VER_MINOR < 11:
                shutil.rmtree(path, ignore_errors=not DEBUG, onerror=remove_readonly)
            else:
                shutil.rmtree(path, ignore_errors=not DEBUG, onexc=remove_readonly)  # type: ignore[call-arg]
        else:
            if not silent:
                self.log.info("remove file: %s", path)
            try:
                path.unlink()
            except FileNotFoundError:
                if not silent:
                    self.log.warning("file not found: %s", path)

    def glob_copy(
        self,
        src: Pathlike,
        dest: Pathlike,
        patterns: list[str],
    ) -> None:
        """copy glob patterns from src dir to destination dir"""
        src = Path(src)
        dest = Path(dest)
        if not src.exists():
            raise IOError(f"src dir '{src}' not found")
        if not dest.exists():
            dest.mkdir()
        for p in patterns:
            for f in src.glob(p):
                self.copy(f, dest)

    def cmake_config(
        self,
        src_dir: Pathlike,
        build_dir: Pathlike,
        *scripts: str,
        **options: Union[str, bool, int],
    ) -> None:
        """cmake configure / generate stage"""
        src_dir = Path(src_dir)
        build_dir = Path(build_dir)
        if not src_dir.exists():
            raise FileNotFoundError(f"CMake source directory not found: {src_dir}")
        build_dir.mkdir(parents=True, exist_ok=True)
        _cmds = [f"cmake -S {src_dir} -B {build_dir}"]
        if scripts:
            _cmds.append(" ".join(f"-C {path}" for path in scripts))
        if options:

            def cmake_value(v: Union[str, bool, int]) -> Union[str, int]:
                if isinstance(v, bool):
                    return "ON" if v else "OFF"
                return v

            def cmake_flag(k: str, v: Union[str, bool, int]) -> str:
                val = cmake_value(v)
                # Quote list separators and multi-token flag strings (e.g.
                # CMAKE_CXX_FLAGS="/bigobj /utf-8") so the shell hands cmake a
                # single -D argument instead of splitting on the space.
                if isinstance(val, str) and (";" in val or " " in val):
                    return f'-D{k}="{val}"'
                return f"-D{k}={val}"

            _cmds.append(" ".join(cmake_flag(k, v) for k, v in options.items()))
        self.cmd(" ".join(_cmds))

    def cmake_build(self, build_dir: Pathlike, release: bool = False) -> None:
        _cmd = f"cmake --build {build_dir}"
        if release:
            _cmd += " --config Release"
        _cmd += f" --parallel {os.cpu_count() or 4}"
        self.cmd(_cmd)

    def cmake_build_targets(
        self, build_dir: Pathlike, targets: list[str], release: bool = False
    ) -> None:
        _cmd = f"cmake --build {build_dir}"
        if release:
            _cmd += " --config Release"
        for target in targets:
            _cmd += f" --target {target}"
        _cmd += f" --parallel {os.cpu_count() or 4}"
        self.cmd(_cmd)

    def cmake_install(
        self, build_dir: Pathlike, prefix: Optional[Pathlike] = None
    ) -> None:
        _cmds = ["cmake --install", str(build_dir)]
        if prefix:
            _cmds.append(f"--prefix {str(prefix)}")
        self.cmd(" ".join(_cmds))


# ----------------------------------------------------------------------------
# project + builders


class Project(ShellCmd):
    """Holds chimera's directory layout."""

    cwd: Path
    build: Path
    src: Path
    thirdparty: Path
    install: Path
    scripts: Path

    def __init__(self) -> None:
        self.cwd = Path.cwd()
        self.build = self.cwd / "build"
        # Dep source trees live under build/ (separate from build/CMakeFiles).
        self.src = self.build
        self.thirdparty = self.cwd / "thirdparty"
        self.install = self.thirdparty
        self.scripts = self.cwd / "scripts"

    def setup(self) -> None:
        self.build.mkdir(exist_ok=True)
        self.src.mkdir(exist_ok=True)
        self.install.mkdir(exist_ok=True)


class AbstractBuilder(ShellCmd):
    """Common builder scaffolding."""

    name: str
    version: str
    repo_url: str
    libs: list[str]

    def __init__(
        self, version: Optional[str] = None, project: Optional[Project] = None
    ):
        self.version = version or self.version
        self.project = project or Project()
        self.log = logging.getLogger(self.__class__.__name__)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} '{self.name}-{self.version}'>"

    @property
    def src_dir(self) -> Path:
        return self.project.src / self.name

    @property
    def build_dir(self) -> Path:
        return self.src_dir / "build"

    @property
    def prefix(self) -> Path:
        return self.project.install / self.name.lower()

    @property
    def include(self) -> Path:
        return self.prefix / "include"

    @property
    def lib(self) -> Path:
        return self.prefix / "lib"

    def get_lib_path(self, build_dir: Path, subdir: str, name: str) -> Path:
        """Platform-specific library path from a CMake build directory."""
        base = build_dir / subdir
        if PLATFORM == "Windows":
            release_path = base / "Release" / f"{name}.lib"
            if release_path.exists():
                return release_path
            direct_path = base / f"{name}.lib"
            if direct_path.exists():
                return direct_path
            for config in ("RelWithDebInfo", "MinSizeRel", "Debug"):
                config_path = base / config / f"{name}.lib"
                if config_path.exists():
                    self.log.warning(
                        f"Library {name}.lib not found in Release/ or root, using {config}/ build"
                    )
                    return config_path
            self.log.warning(
                f"Library {name}.lib not found in any configuration under {base}. "
                f"Searched: Release/, direct, RelWithDebInfo/, MinSizeRel/, Debug/"
            )
            return release_path
        return base / f"lib{name}.a"

    def copy_lib(
        self,
        build_dir: Path,
        subdir: str,
        name: str,
        dest: Path,
        required: bool = True,
    ) -> bool:
        lib_path = self.get_lib_path(build_dir, subdir, name)
        if lib_path.exists():
            self.copy(lib_path, dest)
            self.log.info(f"Copied {lib_path.name} to {dest}")
            return True
        if required:
            raise FileNotFoundError(f"Required library not found: {lib_path}")
        self.log.warning(f"Optional library not found: {lib_path}")
        return False

    def source_patches(self) -> list[Path]:
        """``scripts/patches/*.patch`` files applied to this tree; none by default."""
        return []

    def _git(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=str(self.src_dir), capture_output=True, text=True
        )

    def _at_pinned_ref(self) -> bool:
        """True when the clone's HEAD is the commit ``self.version`` names."""
        head = self._git("rev-parse", "HEAD")
        pinned = self._git("rev-parse", "--verify", "-q", f"{self.version}^{{commit}}")
        return head.returncode == 0 and pinned.returncode == 0 and head.stdout == pinned.stdout

    def ensure_source(self) -> None:
        """Clone at ``self.version``; re-clone a checkout at any other ref.

        An existing clone was reused as-is, so a pin bump pulled into a
        checkout that already had ``build/<project>`` built the old ref.
        """
        if self.src_dir.exists() and self.version and not self._at_pinned_ref():
            patched: set[str] = set()
            # A patch this builder no longer takes may still be applied from an
            # earlier build; it owns its files only while it reverse-applies.
            applied = [
                p for p in sorted(PATCH_DIR.glob("*.patch"))
                if p not in self.source_patches()
                and self._git("apply", "--reverse", "--check", str(p)).returncode == 0
            ]
            for patch in [*self.source_patches(), *applied]:
                numstat = self._git("apply", "--numstat", str(patch)).stdout
                patched.update(line.split("\t")[-1] for line in numstat.splitlines())
            changed = self._git("diff", "--name-only", "HEAD").stdout.split()
            edits = [path for path in changed if path not in patched]
            if edits:
                self.fail(
                    f"{self.src_dir} is not at {self.version} and has local edits "
                    f"outside scripts/patches/: {edits}. Save or discard them, "
                    f"delete {self.src_dir}, and re-run."
                )
            self.log.info(f"{self.src_dir} is not at {self.version}: re-cloning")
            self.remove(self.src_dir)
        if not self.src_dir.exists():
            self.setup()


class Builder(AbstractBuilder):
    """Concrete builder: clones source from repo_url at self.version."""

    def setup(self) -> None:
        self.log.info(f"update from {self.name} main repo")
        self.project.setup()
        if self.version:
            self.git_clone(
                self.repo_url, branch=self.version, recurse=True, cwd=self.project.src
            )
        else:
            self.git_clone(self.repo_url, recurse=True, cwd=self.project.src)


class GgmlBuilder(Builder):
    """Builder base for ggml-backed projects (llama.cpp / whisper.cpp / sd.cpp).

    Shared helpers for mapping GGML_* env flags onto CMake options.
    Subclasses must implement `get_backend_cmake_options`.
    """

    base_libs: list[str] = ["ggml"]
    extra_libs: list[str] = []

    @property
    def libs(self) -> list[str]:  # type: ignore[override]
        return list(self.base_libs) + list(self.extra_libs)

    def get_backend_cmake_options(self) -> dict[str, Any]:
        raise NotImplementedError

    def _copy_ggml_headers(self, ggml_include: Path) -> None:
        """Copy the public ggml headers of the tree this project compiled against."""
        self.glob_copy(ggml_include, self.include, patterns=["ggml*.h", "gguf.h"])

    def takes_ggml_patches(self) -> bool:
        """True when ggml-*.patch apply to this tree; they target upstream ggml's layout."""
        return True

    def _apply_source_patches(self) -> None:
        """Apply chimera's local fixes to the vendored source before building.

        Two sets of ``scripts/patches/*.patch`` are applied with ``-p1`` to the
        cloned tree: ``ggml-*.patch``, which fix the ggml copy every ggml-backed
        project vendors, and ``<project>-*.patch`` (e.g.
        ``stable-diffusion.cpp-*.patch``), specific to one upstream. Trees are
        wiped and re-fetched by ``make reset``, so these run on every build.

        An already-applied patch is skipped. One that no longer applies fails
        the build; see `_apply_patch`. The ``.patch`` files are the single
        source of truth and double as the upstream PR payload; see
        ``scripts/patches/README.md``.
        """
        for patch in self.source_patches():
            self._apply_patch(patch)

    def source_patches(self) -> list[Path]:
        patch_dir = PATCH_DIR
        ggml_patches = sorted(patch_dir.glob("ggml-*.patch")) if self.takes_ggml_patches() else []
        return ggml_patches + sorted(patch_dir.glob(f"{self.name}-*.patch"))

    def _apply_patch(self, patch: Path) -> None:
        """Apply a single unified diff to ``self.src_dir`` if it isn't already.

        Uses ``git apply`` (which works with or without a git repo) and its
        ``--check`` / ``--reverse --check`` dry runs to tell apply,
        already-applied and no-longer-applies apart.

        A patch that no longer applies is fatal. Skipping it would ship the
        build without the fix, which is how the Metal MSL pin was lost for two
        releases after upstream moved the code it patched.
        """

        def _git_apply(*flags: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", "apply", *flags, str(patch)],
                cwd=str(self.src_dir),
                capture_output=True,
                text=True,
            )

        check = _git_apply("--check")
        if check.returncode == 0:
            subprocess.run(
                ["git", "apply", str(patch)], cwd=str(self.src_dir), check=True
            )
            self.log.info(f"applied patch: {patch.name}")
        elif _git_apply("--reverse", "--check").returncode == 0:
            self.log.debug(f"patch already applied, skipping: {patch.name}")
        else:
            self.fail(
                f"{patch.name} no longer applies to {self.name} {self.version} "
                f"({self.src_dir}):\n{check.stderr.strip()}\n"
                f"Rebase it onto this tree, or delete it if upstream fixed the "
                f"defect, and record which in scripts/patches/README.md."
            )

    def ggml_max_name_flags(self) -> dict[str, str]:
        """-DGGML_MAX_NAME for every language that compiles ggml_tensor code.

        Empty unless SD shares llama.cpp's ggml; see
        StableDiffusionCppBuilder.ggml_max_name for why the value is read from
        upstream rather than pinned.

        CUDA and HIP are separate CMake languages: they do NOT inherit
        CMAKE_C_FLAGS / CMAKE_CXX_FLAGS. Omitting them leaves ggml-cuda /
        ggml-hip on the 64 default while ggml-base and the dep's own sources
        use SD's value -- i.e. the backend disagrees with the rest of the same
        ggml about sizeof(ggml_tensor). SD's own tree avoids this only because
        it uses add_definitions(), which applies to all languages.

        Sets the `_INIT` variables: CMake appends the platform defaults (MSVC's
        /EHsc /GR /D_WINDOWS) and $CFLAGS/$CXXFLAGS to them. A plain
        CMAKE_<LANG>_FLAGS on a first configure replaces those defaults.
        """
        if not StableDiffusionCppBuilder.uses_shared_ggml():
            return {}
        n = StableDiffusionCppBuilder.ggml_max_name(self.project)
        flag = f"-DGGML_MAX_NAME={n}"
        return {
            f"CMAKE_{lang}_FLAGS_INIT": flag for lang in ("C", "CXX", "CUDA", "HIP")
        }

    CUDA_TUNING_ENV_FLAGS: tuple[str, ...] = (
        "GGML_CUDA_FORCE_MMQ",
        "GGML_CUDA_FORCE_CUBLAS",
        "GGML_CUDA_PEER_MAX_BATCH_SIZE",
        "GGML_CUDA_FA_ALL_QUANTS",
    )

    BACKEND_SHORT_NAMES: dict[str, str] = {
        "GGML_METAL": "metal",
        "GGML_CUDA": "cuda",
        "GGML_VULKAN": "vulkan",
        "GGML_SYCL": "sycl",
        "GGML_HIP": "hip",
        "GGML_OPENCL": "opencl",
    }

    def enabled_backends_from_env(self) -> list[str]:
        result = []
        for env_name, short in self.BACKEND_SHORT_NAMES.items():
            default = env_name == "GGML_METAL" and PLATFORM == "Darwin"
            if getenv(env_name, default=default):
                result.append(short)
        return result

    def _forward_env_flags(self, options: dict[str, Any], names: Iterable[str]) -> None:
        for name in names:
            val = os.environ.get(name)
            if val is not None:
                options[name] = val
                self.log.info(f"  {name}={val}")

    def _set_backend(
        self,
        options: dict[str, Any],
        cmake_name: str,
        enabled: bool,
        label: str,
        suffix: str = "",
    ) -> None:
        options[cmake_name] = "ON" if enabled else "OFF"
        if enabled:
            self.log.info(f"Enabling {label} backend{suffix}")

    def _apply_cuda_extras(self, options: dict[str, Any]) -> None:
        cuda_archs = os.environ.get("CMAKE_CUDA_ARCHITECTURES")
        if cuda_archs:
            options["CMAKE_CUDA_ARCHITECTURES"] = cuda_archs
            self.log.info(f"  CUDA architectures: {cuda_archs}")
        cuda_compiler = os.environ.get("CMAKE_CUDA_COMPILER")
        if cuda_compiler:
            options["CMAKE_CUDA_COMPILER"] = cuda_compiler
            self.log.info(f"  CUDA compiler: {cuda_compiler}")
        # b9318+ defaults GGML_CUDA_NCCL=ON. When NCCL dev headers are present
        # (as in the nvidia/cuda devel image) this bakes nccl* calls into
        # libggml-cuda.a and adds NCCL::NCCL only to ggml-cuda's own link.
        # chimera does its own final link from the static archives and does
        # not link libnccl, so those symbols (ncclCommInitAll, ...) end up
        # undefined. chimera is single-process; the multi-GPU NCCL allreduce
        # path is irrelevant. Disable it so there is no libnccl link/runtime
        # dependency. Opt back in with GGML_CUDA_NCCL=1.
        nccl = getenv("GGML_CUDA_NCCL", default=False)
        options["GGML_CUDA_NCCL"] = "ON" if nccl else "OFF"
        if nccl:
            self.log.info("  GGML_CUDA_NCCL=ON (linking libnccl)")
        self._forward_env_flags(options, self.CUDA_TUNING_ENV_FLAGS)

    def _apply_hip_archs(self, options: dict[str, Any]) -> None:
        hip_archs = os.environ.get("CMAKE_HIP_ARCHITECTURES")
        if hip_archs:
            options["CMAKE_HIP_ARCHITECTURES"] = hip_archs
            self.log.info(f"  HIP architectures: {hip_archs}")

    def _apply_openmp(self, options: dict[str, Any]) -> None:
        openmp = os.environ.get("GGML_OPENMP")
        if openmp is not None:
            options["GGML_OPENMP"] = "ON" if openmp == "1" else "OFF"
            self.log.info(f"  GGML_OPENMP={options['GGML_OPENMP']}")

    def _apply_native(self, options: dict[str, Any]) -> None:
        # whisper and SD each compile their own ggml-cpu, which defaults to
        # -march=native. A SYCL release job stalled in SD's copy until timeout.
        ggml_native = os.environ.get("GGML_NATIVE")
        if ggml_native is not None:
            options["GGML_NATIVE"] = "ON" if ggml_native == "1" else "OFF"
            self.log.info(f"  GGML_NATIVE={options['GGML_NATIVE']}")


class LlamaCppBuilder(GgmlBuilder):
    """Build llama.cpp into thirdparty/llama.cpp/{include,lib}."""

    name: str = "llama.cpp"
    version: str = LLAMACPP_VERSION
    repo_url: str = "https://github.com/ggml-org/llama.cpp.git"
    base_libs: list[str] = ["ggml", "ggml-base", "ggml-cpu"]
    extra_libs: list[str] = [
        "llama",
        "llama-common",
        "llama-common-base",
        "mtmd",
        "server-context",
        "cpp-httplib",
    ]

    def _build_number_options(self) -> dict[str, Any]:
        m = re.fullmatch(r"b(\d+)", self.version)
        return {"LLAMA_BUILD_NUMBER": int(m.group(1))} if m else {}

    def get_backend_cmake_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {}

        metal = getenv("GGML_METAL", default=(PLATFORM == "Darwin"))
        cuda = getenv("GGML_CUDA", default=False)
        vulkan = getenv("GGML_VULKAN", default=False)
        sycl = getenv("GGML_SYCL", default=False)
        hip = getenv("GGML_HIP", default=False)
        opencl = getenv("GGML_OPENCL", default=False)

        self._set_backend(options, "GGML_METAL", metal, "Metal")
        self._set_backend(options, "GGML_CUDA", cuda, "CUDA")
        if cuda:
            self._apply_cuda_extras(options)
        self._set_backend(options, "GGML_VULKAN", vulkan, "Vulkan")
        self._set_backend(options, "GGML_SYCL", sycl, "SYCL")
        self._set_backend(options, "GGML_HIP", hip, "HIP/ROCm")
        if hip:
            self._apply_hip_archs(options)
            if getenv("GGML_HIP_ROCWMMA_FATTN", default=False):
                options["GGML_HIP_ROCWMMA_FATTN"] = "ON"
                self.log.info("  rocWMMA flash attention enabled")
        self._set_backend(options, "GGML_OPENCL", opencl, "OpenCL")

        if getenv("GGML_BLAS", default=False):
            options["GGML_BLAS"] = "ON"
            blas_vendor = os.environ.get("GGML_BLAS_VENDOR")
            if blas_vendor:
                options["GGML_BLAS_VENDOR"] = blas_vendor
                self.log.info(f"Enabling BLAS backend (vendor: {blas_vendor})")
            else:
                self.log.info("Enabling BLAS backend")

        self._apply_openmp(options)
        self._apply_native(options)

        # CMake >= 3.17 reads these launchers from the env, but only on a
        # build dir's first configure. Passing -D also updates a reconfigure.
        for launcher_var in (
            "CMAKE_C_COMPILER_LAUNCHER",
            "CMAKE_CXX_COMPILER_LAUNCHER",
            "CMAKE_CUDA_COMPILER_LAUNCHER",
            "CMAKE_HIP_COMPILER_LAUNCHER",
        ):
            launcher = os.environ.get(launcher_var)
            if launcher:
                options[launcher_var] = launcher
                self.log.info(f"  {launcher_var}={launcher}")

        return options

    def copy_backend_libs(self) -> None:
        """Copy backend-specific static libs (metal/cuda/vulkan/...) into self.lib."""
        enabled = self.enabled_backends_from_env()
        # Metal builds also need the BLAS backend lib alongside ggml-metal.
        if "metal" in enabled:
            self.copy_lib(self.build_dir, "ggml/src/ggml-blas", "ggml-blas", self.lib)
        for short in enabled:
            self.copy_lib(
                self.build_dir, f"ggml/src/ggml-{short}", f"ggml-{short}", self.lib
            )
        # ggml-vulkan compiles shaders at runtime; its archive omits Shaderc.
        if "vulkan" in enabled:
            self.copy_lib(
                self.build_dir, "vk-shaderc/lib/Release", "shaderc_combined", self.lib
            )

    def _patch_server_http_payload_cap(self, path: Path) -> None:
        """Insert a `srv->set_payload_max_length(...)` call into the staged
        server-http.cpp so multipart uploads can't OOM the process.

        cpp-httplib's factory default is unbounded; chimera caps at 256 MB
        by default (override at configure time with
        `-DCHIMERA_HTTP_PAYLOAD_MAX_BYTES=<bytes>`). The cap is set inside
        upstream's `Impl::init` right after the read/write timeout calls
        because that's where every other `srv->set_*` call already lives.
        Idempotent: the marker check at the top short-circuits if the
        file is already patched.
        """
        text = path.read_text()
        marker = "CHIMERA-local patch: cap the per-request payload"
        if marker in text:
            return
        needle = "    srv->set_write_timeout(params.timeout_write);\n"
        if needle not in text:
            raise RuntimeError(
                f"could not patch payload cap into {path}: "
                "anchor `srv->set_write_timeout(params.timeout_write);` not found "
                "(upstream may have reorganized Impl::init)."
            )
        insertion = (
            "\n"
            "    // CHIMERA-local patch: cap the per-request payload at a sensible default\n"
            "    // so a malicious / accidental gigabyte upload to /v1/audio/transcriptions\n"
            "    // or /v1/vector_stores/:name/files cannot OOM the process. cpp-httplib's\n"
            "    // factory default is unbounded; chimera caps at 256 MB which covers ~2\n"
            "    // hours of 16kHz/16-bit mono WAV (the realistic upper end for ASR) and\n"
            "    // far exceeds any reasonable text-ingest body. Tunable at compile time:\n"
            "    //   cmake -DCHIMERA_HTTP_PAYLOAD_MAX_BYTES=<bytes> -S . -B build\n"
            "    // Reverse-proxied deployments can keep the cap even lower at the proxy.\n"
            "    // Not driven by common_params because that struct is upstream-owned.\n"
            "#ifndef CHIMERA_HTTP_PAYLOAD_MAX_BYTES\n"
            "#  define CHIMERA_HTTP_PAYLOAD_MAX_BYTES (256ull * 1024ull * 1024ull)\n"
            "#endif\n"
            "    srv->set_payload_max_length(CHIMERA_HTTP_PAYLOAD_MAX_BYTES);\n"
        )
        patched = text.replace(needle, needle + insertion, 1)
        path.write_text(patched)
        self.log.info(f"patched payload cap into {path.name}")

    def _copy_headers(self) -> None:
        """Copy llama.cpp public headers into the prefix include dir."""
        self.glob_copy(self.src_dir / "common", self.include, patterns=["*.h", "*.hpp"])
        self.glob_copy(
            self.src_dir / "ggml" / "include", self.include, patterns=["*.h"]
        )
        self.glob_copy(self.src_dir / "include", self.include, patterns=["*.h"])
        # jinja headers (required by chat.h).
        jinja_include = self.include / "jinja"
        jinja_include.mkdir(exist_ok=True)
        self.glob_copy(
            self.src_dir / "common" / "jinja", jinja_include, patterns=["*.h", "*.hpp"]
        )
        # nlohmann JSON headers (required by json-partial.h).
        nlohmann_include = self.include / "nlohmann"
        nlohmann_include.mkdir(exist_ok=True)
        self.glob_copy(
            self.src_dir / "vendor" / "nlohmann", nlohmann_include, patterns=["*.hpp"]
        )
        # mtmd (multimodal) headers.
        self.glob_copy(self.src_dir / "tools" / "mtmd", self.include, patterns=["*.h"])
        # server-context (OpenAI-compatible engine) headers. server-context
        # itself is a STATIC library upstream; server-http is *not* — it lives
        # only in llama-server's own source list, so its .cpp is also copied
        # below as an auxiliary source the consumer (chimera) compiles into
        # its own target.
        self.glob_copy(
            self.src_dir / "tools" / "server", self.include, patterns=["server-*.h"]
        )
        # ui.h is not a static source file: it is generated at build time
        # from templates staged below (see src/chimera/CMakeLists.txt).
        # cpp-httplib (single-header). server-http.cpp includes it as
        # `<cpp-httplib/httplib.h>`, so the header goes under a subdir of
        # the same name, not at the include root.
        httplib_src = self.src_dir / "vendor" / "cpp-httplib"
        httplib_dst = self.include / "cpp-httplib"
        if httplib_src.exists():
            httplib_dst.mkdir(exist_ok=True)
            self.glob_copy(httplib_src, httplib_dst, patterns=["httplib.h"])
        # Auxiliary source files: server-http.cpp is not part of
        # libserver-context.a (upstream compiles it directly into the
        # llama-server binary). Stash it under src-aux/ so chimera's
        # CMakeLists can compile it as part of the chimera target.
        src_aux = self.prefix / "src-aux"
        src_aux.mkdir(exist_ok=True)
        self.glob_copy(
            self.src_dir / "tools" / "server", src_aux, patterns=["server-http.cpp"]
        )
        # CHIMERA-local patch: cap the per-request payload at 256 MB so a
        # malicious / accidental gigabyte upload to /v1/audio/transcriptions
        # or /v1/vector_stores/:name/files cannot OOM the process. cpp-httplib's
        # factory default is unbounded. Compile-time override:
        #   cmake -DCHIMERA_HTTP_PAYLOAD_MAX_BYTES=<bytes>
        # Applied via search-replace after staging so the patch survives every
        # `make deps`. Idempotent: the marker check at the top short-circuits
        # if the file was already patched in this staging cycle.
        self._patch_server_http_payload_cap(src_aux / "server-http.cpp")
        # Webui generator + assets. Upstream generates ui.cpp/ui.h with
        # `scripts/ui-assets.cmake` from `ui/apps/chat/ui.{h,cpp}.in`. The
        # script resolves templates as <LLAMA_SOURCE_DIR>/ui/apps/chat/ and
        # prebuilt assets as <UI_SOURCE_DIR>/dist/, so the files are staged
        # under src-aux/ui/ in upstream's relative layout and the script
        # runs unmodified. Staging is unconditional so CHIMERA_WEBUI_EMBED
        # can flip without re-running this builder.
        #
        # No prebuilt assets live in the source tree; `npm install && npm
        # run build` in `ui/apps/chat/` writes them to `ui/apps/chat/dist/`
        # (upstream's own LLAMA_BUILD_UI build writes `build/ui/apps/chat/dist/`).
        # The whole dist tree is staged verbatim: the SvelteKit/PWA build
        # hashes JS/CSS under _app/immutable/.
        #
        # The first candidate containing index.html (the sentinel the
        # top-level CMake probe also checks) wins. If none has it, embed ON
        # fails at configure time and AUTO resolves to OFF.
        ui_aux = src_aux / "ui"
        ui_src = self.src_dir / "ui" / "apps" / "chat"
        ui_tmpl_aux = ui_aux / "ui" / "apps" / "chat"
        (ui_aux / "scripts").mkdir(parents=True, exist_ok=True)
        ui_tmpl_aux.mkdir(parents=True, exist_ok=True)
        self.copy(
            self.src_dir / "scripts" / "ui-assets.cmake",
            ui_aux / "scripts" / "ui-assets.cmake",
        )
        for tmpl in ("ui.h.in", "ui.cpp.in"):
            self.copy(ui_src / tmpl, ui_tmpl_aux / tmpl)
        # Drop outputs of earlier layouts so nothing reads them.
        self.remove(ui_aux / "tools", silent=True)
        self.remove(src_aux / "webui", silent=True)
        self.remove(src_aux / "ui-embed.cpp", silent=True)

        webui_aux = ui_tmpl_aux / "dist"
        webui_sentinel = "index.html"
        candidate_dirs = [
            (
                self.src_dir / "build" / "ui" / "apps" / "chat" / "dist",
                "upstream-built",
            ),
            (ui_src / "dist", "operator-built (in-tree)"),
        ]
        chosen = None
        for candidate, label in candidate_dirs:
            if (candidate / webui_sentinel).is_file():
                chosen = (candidate, label)
                break
        # copytree (via self.copy) requires a non-existent dst; clearing also
        # drops stale hashed filenames from an earlier UI build.
        self.remove(webui_aux, silent=True)
        if chosen is not None:
            src, label = chosen
            self.log.info(f"staging webui assets (full dist tree) from {src} ({label})")
            self.copy(src, webui_aux)
        else:
            self.log.info(
                "webui prebuilt assets not present — CHIMERA_WEBUI_EMBED=ON "
                "is unavailable on this pin. Checked:"
            )
            for candidate, label in candidate_dirs:
                self.log.info(
                    f"  - {candidate} ({label}): "
                    f"{'exists but no index.html' if candidate.is_dir() else 'absent'}"
                )
            self.log.info(
                "  To enable embed: run "
                f"`cd {ui_src} && npm install && npm run build`, "
                "then re-run this builder. See docs/dev/webui.md."
            )

    def build(self) -> None:
        self.ensure_source()
        self.log.info(f"building {self.name}")

        # Before _copy_headers(): a patch may touch a header that gets staged.
        self._apply_source_patches()

        self.prefix.mkdir(exist_ok=True)
        self.include.mkdir(exist_ok=True)
        self._copy_headers()

        backend_options = self.get_backend_cmake_options()

        # SD compiles itself with a larger GGML_MAX_NAME than llama.cpp's
        # default 64. When both share the same ggml, every side must agree or
        # ggml_tensor's layout diverges and SD overruns tensors ggml allocated.
        extra = self.ggml_max_name_flags()

        self.cmake_config(
            src_dir=self.src_dir,
            build_dir=self.build_dir,
            BUILD_SHARED_LIBS=False,
            CMAKE_POSITION_INDEPENDENT_CODE=True,
            CMAKE_CXX_VISIBILITY_PRESET="hidden",
            CMAKE_C_VISIBILITY_PRESET="hidden",
            CMAKE_VISIBILITY_INLINES_HIDDEN=True,
            LLAMA_CURL=False,
            # OpenSSL is opt-in via CHIMERA_OPENSSL=1 in the env. When OFF
            # (default), cpp-httplib is built without HTTPS support and
            # chimera's release binary has no OpenSSL dynamic dependency
            # (otherwise /opt/homebrew/opt/openssl@3/lib/libssl.3.dylib gets
            # baked into the install names and the binary won't run on
            # machines without that exact homebrew layout). Must match the
            # CHIMERA_OPENSSL CMake option on chimera's side -- mismatch
            # causes undefined SSL/Crypto symbols at link time.
            LLAMA_OPENSSL=getenv("CHIMERA_OPENSSL", default=False),
            # LLAMA_BUILD_SERVER=ON adds tools/server to the cmake graph so the
            # server-context STATIC library target is defined. We do NOT build
            # the llama-server *executable* below; only the static lib and the
            # vendored cpp-httplib are needed to power `chimera serve`. The
            # webui route binding lives in server-http.cpp, which chimera
            # compiles itself (it's not part of libserver-context.a). So
            # LLAMA_BUILD_WEBUI/LLAMA_BUILD_UI here stays OFF -- chimera
            # generates ui.cpp/ui.h on its own side from the staged
            # ui-assets.cmake + templates, gated by the top-level
            # CHIMERA_WEBUI_EMBED CMake option. _copy_headers() stages them
            # and the prebuilt assets into src-aux/ui/ unconditionally.
            LLAMA_BUILD_SERVER=True,
            # Upstream counts commits for the build number, which a shallow
            # clone reports as 1. Matters for `system_fingerprint`.
            **self._build_number_options(),
            LLAMA_BUILD_WEBUI=False,
            LLAMA_BUILD_TESTS=False,
            LLAMA_BUILD_EXAMPLES=False,
            **extra,
            **backend_options,
        )
        # Build only the targets chimera needs. Notably, the llama-server
        # executable is intentionally absent — we link server-context as a
        # library and provide our own (smaller) entry point in chimera_serve.
        self.cmake_build_targets(
            build_dir=self.build_dir,
            targets=["llama", "llama-common", "mtmd", "server-context",
                     "cpp-httplib", "vendor-hash", "vendor-wuffs"],
            release=True,
        )

        self.lib.mkdir(parents=True, exist_ok=True)
        self.copy_lib(self.build_dir, "common", "llama-common", self.lib)
        # Generated build-info.cpp (llama_build_info() & co).
        self.copy_lib(self.build_dir, "common", "llama-common-base", self.lib)
        # cpp-httplib is now a hard dep (was optional when SERVER=OFF). Drop
        # required=False so a missing artifact becomes a visible build error
        # rather than a silent skip that explodes at chimera link time.
        self.copy_lib(self.build_dir, "vendor/cpp-httplib", "cpp-httplib", self.lib)
        self.copy_lib(self.build_dir, "src", "llama", self.lib)
        self.copy_lib(self.build_dir, "ggml/src", "ggml", self.lib)
        self.copy_lib(self.build_dir, "ggml/src", "ggml-base", self.lib)
        self.copy_lib(self.build_dir, "ggml/src", "ggml-cpu", self.lib)
        # vendor-hash backs mtmd-helper's content-addressed bitmap ids
        # (hash_sha256_hex). Upstream split it out of mtmd into its own
        # archive, so it must be copied and linked separately.
        self.copy_lib(self.build_dir, "vendor/hash", "vendor-hash", self.lib)
        # mtmd-helper's image decoder.
        self.copy_lib(self.build_dir, "vendor/wuffs", "vendor-wuffs", self.lib)
        self.copy_lib(self.build_dir, "tools/mtmd", "mtmd", self.lib)
        self.copy_lib(self.build_dir, "tools/server", "server-context", self.lib)
        self.copy_backend_libs()


class WhisperCppBuilder(GgmlBuilder):
    """Build whisper.cpp into thirdparty/whisper.cpp/{include,lib}."""

    name: str = "whisper.cpp"
    version: str = WHISPERCPP_VERSION
    repo_url: str = "https://github.com/ggml-org/whisper.cpp"
    base_libs: list[str] = ["ggml"]
    extra_libs: list[str] = ["whisper", "common"]

    def get_backend_cmake_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {}
        sfx = " for whisper.cpp"

        metal = (
            getenv("GGML_METAL", default=(PLATFORM == "Darwin"))
            and PLATFORM == "Darwin"
        )
        cuda = getenv("GGML_CUDA", default=False)
        vulkan = getenv("GGML_VULKAN", default=False)
        sycl = getenv("GGML_SYCL", default=False)
        hip = getenv("GGML_HIP", default=False)
        opencl = getenv("GGML_OPENCL", default=False)

        self._set_backend(options, "GGML_METAL", metal, "Metal", sfx)
        self._set_backend(options, "GGML_CUDA", cuda, "CUDA", sfx)
        if cuda:
            self._apply_cuda_extras(options)
        self._set_backend(options, "GGML_VULKAN", vulkan, "Vulkan", sfx)
        self._set_backend(options, "GGML_SYCL", sycl, "SYCL", sfx)
        self._set_backend(options, "GGML_HIP", hip, "HIP/ROCm", sfx)
        if hip:
            self._apply_hip_archs(options)
            if getenv("GGML_HIP_ROCWMMA_FATTN", default=False):
                options["GGML_HIP_ROCWMMA_FATTN"] = "ON"
        self._set_backend(options, "GGML_OPENCL", opencl, "OpenCL", sfx)

        if getenv("GGML_BLAS", default=False):
            options["GGML_BLAS"] = "ON"
            blas_vendor = os.environ.get("GGML_BLAS_VENDOR")
            if blas_vendor:
                options["GGML_BLAS_VENDOR"] = blas_vendor
            self.log.info(f"Enabling BLAS backend{sfx}")

        self._apply_openmp(options)
        self._apply_native(options)
        return options

    def takes_ggml_patches(self) -> bool:
        # whisper.cpp's own ggml is not compiled; see build().
        return False

    @property
    def llama_ggml(self) -> Path:
        return self.project.src / "llama.cpp" / "ggml"

    def _write_parent_project(self, parent: Path) -> None:
        """CMake project that adds llama.cpp's ggml, then whisper.cpp.

        whisper.cpp skips its vendored ggml when a parent already defines the
        `ggml` target. chimera links llama.cpp's ggml, so whisper must compile
        against those headers: its own copy lags llama.cpp's and renumbers
        `ggml_op` whenever upstream inserts or removes an op. Configure fails
        if the `ggml` target whisper ends up with is not llama.cpp's.
        """
        parent.mkdir(parents=True, exist_ok=True)
        llama_ggml = self.llama_ggml.as_posix()
        (parent / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.19)\n"
            "project(chimera_whisper C CXX)\n"
            f'add_subdirectory("{llama_ggml}" ggml)\n'
            f'add_subdirectory("{self.src_dir.as_posix()}" whisper)\n'
            "get_target_property(_ggml_src ggml SOURCE_DIR)\n"
            "file(REAL_PATH \"${_ggml_src}\" _ggml_src)\n"
            f'file(REAL_PATH "{llama_ggml}/src" _llama_ggml_src)\n'
            "if(NOT _ggml_src STREQUAL _llama_ggml_src)\n"
            '  message(FATAL_ERROR "whisper.cpp ggml target comes from ${_ggml_src}, '
            "not llama.cpp's ${_llama_ggml_src}; check `if (NOT TARGET ggml)` "
            'in whisper.cpp\'s CMakeLists.txt")\n'
            "endif()\n"
        )

    def build(self) -> None:
        self.ensure_source()
        self.log.info(f"building {self.name}")
        if not (self.llama_ggml / "CMakeLists.txt").exists():
            self.fail(f"{self.llama_ggml} is missing. Build llama.cpp first.")

        self._apply_source_patches()

        self.prefix.mkdir(exist_ok=True)
        self.include.mkdir(exist_ok=True)
        self.lib.mkdir(exist_ok=True)
        # Drop ggml headers a previous build installed from whisper's own copy.
        for h in [*self.include.glob("ggml*.h"), *self.include.glob("gguf.h")]:
            h.unlink()
        self.glob_copy(
            self.src_dir / "examples", self.include, patterns=["*.h", "*.hpp"]
        )
        self.glob_copy(self.src_dir / "include", self.include, patterns=["*.h"])
        self._copy_ggml_headers(self.llama_ggml / "include")

        parent = self.build_dir / "shared-ggml"
        bin_dir = parent / "build"
        self._write_parent_project(parent)

        backend_options = self.get_backend_cmake_options()

        # whisper.cpp never sets GGML_MAX_NAME, so its TUs would default to 64
        # while the shared ggml they link against is built with SD's larger
        # value -- a ggml_tensor layout mismatch in the whisper path. Pin it to
        # the same value as the rest of the shared-ggml build.
        extra = self.ggml_max_name_flags()

        self.cmake_config(
            src_dir=parent,
            build_dir=bin_dir,
            BUILD_SHARED_LIBS=False,
            CMAKE_POSITION_INDEPENDENT_CODE=True,
            CMAKE_CXX_VISIBILITY_PRESET="hidden",
            CMAKE_C_VISIBILITY_PRESET="hidden",
            CMAKE_VISIBILITY_INLINES_HIDDEN=True,
            CMAKE_INSTALL_LIBDIR="lib",  # avoid lib64 on 64-bit Linux
            # Not top-level, so these default OFF; `common` lives in examples/.
            WHISPER_BUILD_EXAMPLES=True,
            WHISPER_BUILD_TESTS=False,
            WHISPER_BUILD_SERVER=False,
            # Lets the static whisper/common targets build without ggml's
            # libraries. chimera links llama.cpp's build of those; rebuilding
            # them here cost ~45 min of nvcc per cold CUDA build.
            CMAKE_OPTIMIZE_DEPENDENCIES=True,
            **extra,
            **backend_options,
        )
        self.cmake_build_targets(bin_dir, ["whisper", "common"], release=True)
        self.copy_lib(bin_dir, "whisper/src", "whisper", self.lib)
        self.copy_lib(bin_dir, "whisper/examples", "common", self.lib)


class StableDiffusionCppBuilder(GgmlBuilder):
    """Build stable-diffusion.cpp into thirdparty/stable-diffusion.cpp/{include,lib}."""

    name: str = "stable-diffusion.cpp"
    version: str = SDCPP_VERSION
    repo_url: str = "https://github.com/leejet/stable-diffusion.cpp.git"
    base_libs: list[str] = ["stable-diffusion"]
    extra_libs: list[str] = []

    # GGML_MAX_NAME sizes `char name[GGML_MAX_NAME]` *inside* struct
    # ggml_tensor, so it is an ABI parameter, not a cosmetic limit: 128 ->
    # sizeof 400, 160 -> sizeof 432. When SD shares llama.cpp's ggml
    # (SD_USE_VENDORED_GGML=0, chimera's default) every TU that touches a
    # ggml_tensor -- llama.cpp's ggml, whisper.cpp, SD, and chimera itself --
    # must be compiled with the SAME value or SD writes past the end of
    # tensors ggml allocated and corrupts the heap.
    #
    # SD sets the value itself in its own CMakeLists; upstream has moved it
    # before (128 -> 160) and SD's own guard is only
    # `static_assert(GGML_MAX_NAME >= 128)`, a minimum, so a stale pin here
    # compiles clean and fails at runtime. Parse upstream rather than pin.
    # The fallback only applies before the tree is cloned.
    GGML_MAX_NAME_FALLBACK: int = 160

    @classmethod
    def ggml_max_name(cls, project: Optional["Project"] = None) -> int:
        """GGML_MAX_NAME that upstream SD compiles itself with.

        Read from SD's CMakeLists so a future upstream bump propagates to
        llama.cpp/whisper.cpp/chimera automatically instead of silently
        diverging.

        Builders clone lazily and run in list order, so on a fresh tree (after
        `make reset`) llama.cpp and whisper.cpp are configured before SD exists
        on disk. Clone SD here rather than taking the fallback: the fallback is
        only right until upstream moves the value, and taking it silently is
        exactly how the 128-vs-160 split this function exists to prevent got
        introduced. SD is about to be cloned by its own builder anyway, so the
        only cost is doing it earlier.
        """
        proj = project or Project()
        cmakelists = proj.src / cls.name / "CMakeLists.txt"
        log = logging.getLogger(cls.__name__)

        try:
            cls(project=proj).ensure_source()
        except Exception as exc:  # noqa: BLE001 - fall back, but loudly
            log.warning(f"could not fetch {cls.name} to read GGML_MAX_NAME: {exc}")

        try:
            text = cmakelists.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log.warning(
                f"{cmakelists} unreadable; falling back to "
                f"GGML_MAX_NAME={cls.GGML_MAX_NAME_FALLBACK}. If upstream has "
                f"changed it, the shared-ggml build will be ABI-split."
            )
            return cls.GGML_MAX_NAME_FALLBACK

        m = re.search(r"GGML_MAX_NAME=(\d+)", text)
        if m is None:
            log.warning(
                f"no GGML_MAX_NAME in {cmakelists}; falling back to "
                f"{cls.GGML_MAX_NAME_FALLBACK}"
            )
            return cls.GGML_MAX_NAME_FALLBACK
        return int(m.group(1))

    @staticmethod
    def uses_shared_ggml() -> bool:
        return os.environ.get("SD_USE_VENDORED_GGML") == "0"

    def takes_ggml_patches(self) -> bool:
        # Shared mode compiles llama.cpp's already-patched tree. Vendored mode
        # compiles leejet's fork, which upstream-ggml patches do not match.
        return False

    def get_backend_cmake_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {}
        sfx = " for stable-diffusion.cpp"

        metal = (
            getenv("GGML_METAL", default=(PLATFORM == "Darwin"))
            and PLATFORM == "Darwin"
        )
        cuda = getenv("GGML_CUDA", default=False)
        vulkan = getenv("GGML_VULKAN", default=False)
        sycl = getenv("GGML_SYCL", default=False)
        hip = getenv("GGML_HIP", default=False)
        opencl = getenv("GGML_OPENCL", default=False)

        self._set_backend(options, "SD_METAL", metal, "Metal", sfx)
        self._set_backend(options, "SD_CUDA", cuda, "CUDA", sfx)
        if cuda:
            self._apply_cuda_extras(options)
        self._set_backend(options, "SD_VULKAN", vulkan, "Vulkan", sfx)
        self._set_backend(options, "SD_SYCL", sycl, "SYCL", sfx)
        self._set_backend(options, "SD_HIPBLAS", hip, "HIP/ROCm", sfx)
        if hip:
            self._apply_hip_archs(options)
        self._set_backend(options, "SD_OPENCL", opencl, "OpenCL", sfx)

        self._apply_openmp(options)
        self._apply_native(options)
        return options

    def _ggml_options(self) -> dict[str, Any]:
        """CMake options selecting the ggml tree SD compiles against.

        Shared mode: chimera links llama.cpp's ggml, so SD must compile against
        the same headers or `ggml_op`/`ggml_type` ids diverge. `SD_GGML_SOURCE_DIR`
        selects that tree; `SD_USE_UPSTREAM_GGML` compiles out the calls into
        leejet's ggml fork (INT8 ConvRot, native FP8, SageAttention).

        Both are CMake cache variables, so vendored mode passes them too:
        omitting them keeps whatever an earlier shared configure cached.
        """
        if not self.uses_shared_ggml():
            return {
                "SD_USE_UPSTREAM_GGML": False,
                "SD_GGML_SOURCE_DIR": str(self.src_dir / "ggml"),
            }
        # Both options arrived in master-883. An older checkout ignores them
        # and silently compiles the fork, so fail instead.
        if not (self.src_dir / "cmake" / "ggml.cmake").exists():
            self.fail(
                f"{self.src_dir} predates SD_GGML_SOURCE_DIR (master-883) and cannot "
                f"be built against llama.cpp's ggml. Delete it (or run `make reset`) "
                f"to re-clone {self.version}."
            )
        llama_ggml = self.project.src / "llama.cpp" / "ggml"
        if not llama_ggml.exists():
            self.fail(f"Cannot share ggml: {llama_ggml} is missing. Build llama.cpp first.")
        return {"SD_USE_UPSTREAM_GGML": True, "SD_GGML_SOURCE_DIR": str(llama_ggml)}

    #: Written into SD's build dir to record the ggml options it was configured with.
    GGML_OPTIONS_STAMP: str = ".chimera-ggml-options"

    #: CMAKE_OPTIMIZE_DEPENDENCIES also drops SD's edges to the OBJECT libraries
    #: (onig, zip, ...) whose objects go into the archive. Restore them.
    KEEP_OBJECT_DEPS_CMAKE: str = """\
function(_chimera_keep_object_deps)
  get_target_property(_libs stable-diffusion LINK_LIBRARIES)
  get_target_property(_srcs stable-diffusion SOURCES)
  string(REGEX MATCHALL "TARGET_OBJECTS:[^>]+" _objs "${_srcs}")
  list(TRANSFORM _objs REPLACE "TARGET_OBJECTS:" "")
  foreach(_t IN LISTS _libs _objs)
    if(TARGET "${_t}")
      get_target_property(_type "${_t}" TYPE)
      if(_type STREQUAL "OBJECT_LIBRARY")
        add_dependencies(stable-diffusion "${_t}")
      endif()
    endif()
  endforeach()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _chimera_keep_object_deps)
"""

    def _drop_build_dir_on_ggml_change(self, ggml_options: dict[str, Any]) -> None:
        """Drop SD's cmake tree when its ggml options differ from the last configure.

        Every ggml source tree compiles into the same `ggml/` binary dir, and
        make compares only mtimes, so objects from the previous tree survive
        whenever they are newer than the incoming sources.
        """
        stamp = self.build_dir / self.GGML_OPTIONS_STAMP
        wanted = repr(sorted(ggml_options.items()))
        if self.build_dir.exists() and not (stamp.exists() and stamp.read_text() == wanted):
            self.remove(self.build_dir)
            self.log.info("Dropped %s: it was configured against a different ggml", self.build_dir)
        self.build_dir.mkdir(parents=True, exist_ok=True)
        stamp.write_text(wanted)

    def build(self, examples: bool = True) -> None:
        self.ensure_source()
        self.log.info(f"building {self.name}")

        ggml_options = self._ggml_options()
        self._drop_build_dir_on_ggml_change(ggml_options)

        self._apply_source_patches()

        self.prefix.mkdir(exist_ok=True)
        self.include.mkdir(exist_ok=True)
        self.lib.mkdir(exist_ok=True)
        self.glob_copy(self.src_dir, self.include, patterns=["*.h", "*.hpp"])
        # stb headers for zero-dependency image I/O
        stb_src = self.src_dir / "thirdparty"
        if stb_src.exists():
            for stb_file in ["stb_image.h", "stb_image_write.h", "stb_image_resize.h"]:
                stb_path = stb_src / stb_file
                if stb_path.exists():
                    self.copy(stb_path, self.include)
                    self.log.info(f"Copied {stb_file} to include directory")

        backend_options = self.get_backend_cmake_options()
        keep_object_deps = self.build_dir / "chimera-keep-object-deps.cmake"
        keep_object_deps.write_text(self.KEEP_OBJECT_DEPS_CMAKE)

        self.cmake_config(
            src_dir=self.src_dir,
            build_dir=self.build_dir,
            BUILD_SHARED_LIBS=False,
            CMAKE_POSITION_INDEPENDENT_CODE=True,
            CMAKE_CXX_VISIBILITY_PRESET="hidden",
            CMAKE_C_VISIBILITY_PRESET="hidden",
            CMAKE_VISIBILITY_INLINES_HIDDEN=True,
            CMAKE_INSTALL_LIBDIR="lib",
            SD_BUILD_EXAMPLES=examples,
            # WebP / WebM are off by default in chimera. sd.cpp master-645
            # vendored libwebp + libwebm as submodules (CMakeLists.txt
            # SD_SUBMODULE_WEBP / SD_SUBMODULE_WEBM detect them and flip
            # SD_WEBP / SD_WEBM ON), adding ~10 MB of dead code to the
            # chimera binary -- chimera only uses PNG via stb_image. Flip
            # off here so libstable-diffusion.a doesn't pull in the
            # libwebp/libwebm object files at all. Re-enable from the
            # caller (SD_WEBP=1 / SD_WEBM=1 in the env) if you need them.
            SD_WEBP=getenv("SD_WEBP", default=False),
            SD_WEBM=getenv("SD_WEBM", default=False),
            # See WhisperCppBuilder.build: lets the static library build
            # without ggml's libraries, which chimera takes from llama.cpp.
            CMAKE_OPTIMIZE_DEPENDENCIES=True,
            **{"CMAKE_PROJECT_stable-diffusion_INCLUDE": keep_object_deps.as_posix()},
            **ggml_options,
            **backend_options,
        )
        if examples:
            # sd-cli / sd-server link, and so build, every ggml library.
            self.cmake_build(build_dir=self.build_dir, release=True)
            self.cmake_install(build_dir=self.build_dir, prefix=self.prefix)
        else:
            self.cmake_build_targets(self.build_dir, ["stable-diffusion"], release=True)
            self.glob_copy(self.src_dir / "include", self.include, patterns=["*.h"])
            self._copy_ggml_headers(Path(ggml_options["SD_GGML_SOURCE_DIR"]) / "include")
        self.copy_lib(self.build_dir, ".", "stable-diffusion", self.lib)


class LinenoiseBuilder(Builder):
    """Build shakfu's linenoise fork into thirdparty/linenoise/{include,lib}.

    Not ggml-backed: a plain C99 line-editor library. We disable the
    examples and tree-sitter syntax highlighting so the build has no
    extra deps.
    """

    name: str = "linenoise"
    version: str = LINENOISE_VERSION
    repo_url: str = "https://github.com/shakfu/linenoise.git"
    libs: list[str] = ["linenoise"]

    def build(self) -> None:
        self.ensure_source()
        self.log.info(f"building {self.name}")
        self.prefix.mkdir(exist_ok=True)
        self.include.mkdir(exist_ok=True)
        self.glob_copy(self.src_dir / "include", self.include, patterns=["*.h"])

        # BUILD_TESTS=OFF: upstream's test block references linenoise-example
        # in `set_tests_properties(... DEPENDS linenoise-example)`, so
        # configure fails when examples are disabled but tests remain on.
        # We disable both so neither the example nor the test suite is
        # configured. We then only build the `linenoise` target explicitly.
        self.cmake_config(
            src_dir=self.src_dir,
            build_dir=self.build_dir,
            BUILD_SHARED_LIBS=False,
            BUILD_EXAMPLES=False,
            BUILD_TESTS=False,
            WITH_TREESITTER=False,
            CMAKE_POSITION_INDEPENDENT_CODE=True,
        )
        self.cmake_build_targets(
            build_dir=self.build_dir, targets=["linenoise"], release=True
        )

        self.lib.mkdir(parents=True, exist_ok=True)
        self.copy_lib(self.build_dir, ".", "linenoise", self.lib)


class SqliteBuilder(AbstractBuilder):
    """Vendor SQLite as a single-translation-unit amalgamation.

    Unlike the other builders this one neither configures nor compiles
    anything: SQLite is shipped as plain C (sqlite3.c + sqlite3.h) and
    chimera's own CMake target compiles it inline (the same pattern we
    use for tools/server/server-http.cpp). manage.py here is only
    responsible for fetching the amalgamation and dropping the two
    files into thirdparty/sqlite/{include,src-aux}/.
    """

    name: str = "sqlite"
    version: str = SQLITE_VERSION
    repo_url: str = ""  # not git; we fetch the .zip from sqlite.org
    libs: list[str] = []

    def setup(self) -> None:
        # We download lazily inside build(); nothing to do upfront beyond
        # ensuring the project root exists.
        self.project.setup()

    def build(self) -> None:
        self.log.info(f"fetching {self.name} {self.version}")
        self.prefix.mkdir(parents=True, exist_ok=True)
        self.include.mkdir(exist_ok=True)
        src_aux = self.prefix / "src-aux"
        src_aux.mkdir(exist_ok=True)

        # If the destination files already exist with the pinned version,
        # skip the download — manage.py re-runs on every `make deps`.
        sentinel = self.prefix / f".version-{self.version}"
        if sentinel.exists():
            self.log.info(f"{self.name} {self.version} already vendored")
            return

        zip_name = f"sqlite-amalgamation-{SQLITE_VERSION_URL_DIGITS}.zip"
        url = f"https://sqlite.org/{SQLITE_VERSION_URL_YEAR}/{zip_name}"
        stage = self.project.src / self.name
        stage.mkdir(parents=True, exist_ok=True)
        archive = self.download(url, tofolder=stage)
        self.extract(archive, tofolder=stage)

        extracted = stage / f"sqlite-amalgamation-{SQLITE_VERSION_URL_DIGITS}"
        if not extracted.exists():
            raise FileNotFoundError(
                f"expected extracted directory not found: {extracted}"
            )

        # The amalgamation ships sqlite3.c + sqlite3.h (plus shell.c +
        # sqlite3ext.h which we don't need for embedded use).
        self.copy(extracted / "sqlite3.h", self.include / "sqlite3.h")
        # sqlite3ext.h is also needed when loading extensions like
        # sqlite-vec via the sqlite3_load_extension API path. We don't go
        # via load_extension (we statically link sqlite3_vec_init), but
        # sqlite-vec.c #includes "sqlite3ext.h" so the header must be
        # present alongside the source.
        self.copy(extracted / "sqlite3ext.h", self.include / "sqlite3ext.h")
        self.copy(extracted / "sqlite3.c", src_aux / "sqlite3.c")

        sentinel.write_text(self.version)
        self.log.info(f"vendored {self.name} {self.version}")


class SqliteVecBuilder(AbstractBuilder):
    """Vendor sqlite-vec (asg017/sqlite-vec) as a single-TU amalgamation.

    Same shape as SqliteBuilder: no library is built; chimera compiles
    the source file into its own target.
    """

    name: str = "sqlite-vec"
    version: str = SQLITE_VEC_VERSION
    repo_url: str = "https://github.com/asg017/sqlite-vec.git"
    libs: list[str] = []

    def setup(self) -> None:
        self.project.setup()
        if self.src_dir.exists():
            return
        # Shallow clone at the pinned tag.
        self.git_clone(self.repo_url, branch=self.version, cwd=self.project.src)

    def build(self) -> None:
        self.log.info(f"fetching {self.name} {self.version}")
        self.ensure_source()
        self.prefix.mkdir(parents=True, exist_ok=True)
        self.include.mkdir(exist_ok=True)
        src_aux = self.prefix / "src-aux"
        src_aux.mkdir(exist_ok=True)

        sentinel = self.prefix / f".version-{self.version}"
        if sentinel.exists():
            self.log.info(f"{self.name} {self.version} already vendored")
            return

        c_src = self.src_dir / "sqlite-vec.c"
        if not c_src.exists():
            raise FileNotFoundError(f"sqlite-vec.c not found at {c_src}")

        # sqlite-vec ships sqlite-vec.h.tmpl rather than a prebuilt header;
        # upstream's CMake fills the ${VERSION_*} placeholders at build
        # time. We expand them here so chimera's compile sees a concrete
        # sqlite-vec.h. The template variables we care about all derive
        # from the pinned tag.
        tmpl_path = self.src_dir / "sqlite-vec.h.tmpl"
        if not tmpl_path.exists():
            raise FileNotFoundError(f"sqlite-vec.h.tmpl not found at {tmpl_path}")
        tag = self.version.lstrip("v")  # "v0.1.6" -> "0.1.6"
        parts = tag.split(".")
        while len(parts) < 3:
            parts.append("0")
        substitutions = {
            "${VERSION}": tag,
            "${VERSION_MAJOR}": parts[0],
            "${VERSION_MINOR}": parts[1],
            "${VERSION_PATCH}": parts[2],
            "${DATE}": "chimera-vendored",
            "${SOURCE}": f"asg017/sqlite-vec@{self.version}",
        }
        header = tmpl_path.read_text()
        for k, v in substitutions.items():
            header = header.replace(k, v)
        (self.include / "sqlite-vec.h").write_text(header)
        self.copy(c_src, src_aux / "sqlite-vec.c")

        sentinel.write_text(self.version)
        self.log.info(f"vendored {self.name} {self.version}")


# ----------------------------------------------------------------------------
# argparse decorator scaffolding

_F = TypeVar("_F", bound=Callable[..., Any])


def option(*args: Any, **kwds: Any) -> Callable[[_F], _F]:
    def _decorator(func: _F) -> _F:
        _option = (args, kwds)
        if hasattr(func, "options"):
            func.options.append(_option)
        else:
            func.options = [_option]  # type: ignore[attr-defined]
        return func

    return _decorator


def opt(long: str, short: str, desc: str, **kwargs: Any) -> Callable[[_F], _F]:
    return option(long, short, help=desc, action="store_true", **kwargs)


class MetaCommander(type):
    def __new__(
        cls,
        classname: str,
        bases: tuple[type, ...],
        classdict: dict[str, Any],
    ) -> "MetaCommander":
        classdict = dict(classdict)
        subcmds: dict[str, dict[str, Any]] = {}
        for name, func in list(classdict.items()):
            if name.startswith("do_"):
                name = name[3:]
                subcmd: dict[str, Any] = {"name": name, "func": func, "options": []}
                if hasattr(func, "options"):
                    subcmd["options"] = func.options
                subcmds[name] = subcmd
        classdict["_argparse_subcmds"] = subcmds
        return type.__new__(cls, classname, bases, classdict)


class Application(ShellCmd, metaclass=MetaCommander):
    """chimera build manager"""

    version: str = CHIMERA_VERSION
    epilog: str = ""
    default_args: list[str] = ["--help"]
    project: Project
    parser: argparse.ArgumentParser
    options: argparse.Namespace
    _argparse_subcmds: dict[str, Any]

    def __init__(self) -> None:
        self.project = Project()
        self.log = logging.getLogger(self.__class__.__name__)

    def parse_args(self) -> argparse.ArgumentParser:
        return argparse.ArgumentParser(
            formatter_class=argparse.RawDescriptionHelpFormatter,
            description=self.__doc__,
            epilog=self.epilog,
        )

    def cmdline(self) -> None:
        self.parser = self.parse_args()
        self.parser.add_argument(
            "-v", "--version", action="version", version="%(prog)s " + self.version
        )
        subparsers = self.parser.add_subparsers(
            title="subcommands",
            description="valid subcommands",
            help="additional help",
            metavar="",
        )

        for name in sorted(self._argparse_subcmds.keys()):
            subcmd = self._argparse_subcmds[name]
            subparser = subparsers.add_parser(
                subcmd["name"], help=subcmd["func"].__doc__
            )
            for args, kwds in subcmd["options"]:
                subparser.add_argument(*args, **kwds)
            subparser.set_defaults(func=subcmd["func"])

        if len(sys.argv) <= 1:
            options = self.parser.parse_args(self.default_args)
        else:
            options = self.parser.parse_args()

        self.options = options
        options.func(self, options)

    # ------------------------------------------------------------------------
    # build

    @opt("--metal", "-m", "enable Metal backend (macOS)")
    @opt("--cuda", "-c", "enable CUDA backend (NVIDIA GPUs)")
    @opt("--vulkan", "-V", "enable Vulkan backend (cross-platform)")
    @opt("--sycl", "-y", "enable SYCL backend (Intel GPUs)")
    @opt("--hip", "-H", "enable HIP/ROCm backend (AMD GPUs)")
    @opt("--opencl", "-o", "enable OpenCL backend")
    @option(
        "--blas",
        help="enable BLAS backend (use GGML_BLAS_VENDOR env var for vendor)",
        action="store_true",
    )
    @option("--no-openmp", help="disable OpenMP", action="store_true")
    @opt("--cpu-only", "-C", "disable all GPU backends (CPU only)")
    @opt("-l", "--llama-cpp", "build llama.cpp only")
    @opt("-w", "--whisper-cpp", "build whisper.cpp only")
    @opt("-d", "--stable-diffusion", "build stable-diffusion.cpp only")
    @opt("-L", "--linenoise", "build linenoise only")
    @opt("-q", "--sqlite", "vendor SQLite amalgamation only")
    @opt("-Q", "--sqlite-vec", "vendor sqlite-vec amalgamation only")
    @opt("-a", "--all", "build all dependencies")
    @opt("-D", "--deps-only", "(retained for Makefile compatibility; no-op)")
    @option(
        "--no-sd-examples",
        help="skip building stable-diffusion.cpp examples (sd-cli, sd-server)",
        action="store_true",
    )
    @option(
        "--sd-shared-ggml",
        help="link stable-diffusion against llama.cpp's shared ggml "
        "(required for chimera; sets SD_USE_VENDORED_GGML=0)",
        action="store_true",
    )
    @option(
        "--llama-version",
        default=LLAMACPP_VERSION,
        help=f"llama.cpp version (default: {LLAMACPP_VERSION})",
    )
    @option(
        "--whisper-version",
        default=WHISPERCPP_VERSION,
        help=f"whisper.cpp version (default: {WHISPERCPP_VERSION})",
    )
    @option(
        "--sd-version",
        default=SDCPP_VERSION,
        help=f"stable-diffusion.cpp version (default: {SDCPP_VERSION})",
    )
    @option(
        "--linenoise-version",
        default=LINENOISE_VERSION,
        help=f"linenoise version/branch (default: {LINENOISE_VERSION})",
    )
    @option(
        "--sqlite-version",
        default=SQLITE_VERSION,
        help=f"SQLite version (default: {SQLITE_VERSION})",
    )
    @option(
        "--sqlite-vec-version",
        default=SQLITE_VEC_VERSION,
        help=f"sqlite-vec tag (default: {SQLITE_VEC_VERSION})",
    )
    def do_build(self, args: argparse.Namespace) -> None:
        """fetch + build third-party dependencies into thirdparty/<project>/"""
        if args.cpu_only:
            for k in (
                "GGML_METAL",
                "GGML_CUDA",
                "GGML_VULKAN",
                "GGML_SYCL",
                "GGML_HIP",
                "GGML_OPENCL",
            ):
                os.environ[k] = "0"
        else:
            if args.metal:
                os.environ["GGML_METAL"] = "1"
            if args.cuda:
                os.environ["GGML_CUDA"] = "1"
            if args.vulkan:
                os.environ["GGML_VULKAN"] = "1"
            if args.sycl:
                os.environ["GGML_SYCL"] = "1"
            if args.hip:
                os.environ["GGML_HIP"] = "1"
            if args.opencl:
                os.environ["GGML_OPENCL"] = "1"
            if args.blas:
                os.environ["GGML_BLAS"] = "1"
        if args.no_openmp:
            os.environ["GGML_OPENMP"] = "0"

        if args.sd_shared_ggml:
            os.environ["SD_USE_VENDORED_GGML"] = "0"

        builder_versions = {
            LlamaCppBuilder: args.llama_version,
            WhisperCppBuilder: args.whisper_version,
            StableDiffusionCppBuilder: args.sd_version,
            LinenoiseBuilder: args.linenoise_version,
            SqliteBuilder: args.sqlite_version,
            SqliteVecBuilder: args.sqlite_vec_version,
        }

        _builders: list[type[AbstractBuilder]] = []
        if args.all:
            _builders = [
                LlamaCppBuilder,
                WhisperCppBuilder,
                StableDiffusionCppBuilder,
                LinenoiseBuilder,
                SqliteBuilder,
                SqliteVecBuilder,
            ]
        else:
            if args.llama_cpp:
                _builders.append(LlamaCppBuilder)
            if args.whisper_cpp:
                _builders.append(WhisperCppBuilder)
            if args.stable_diffusion:
                _builders.append(StableDiffusionCppBuilder)
            if args.linenoise:
                _builders.append(LinenoiseBuilder)
            if args.sqlite:
                _builders.append(SqliteBuilder)
            if args.sqlite_vec:
                _builders.append(SqliteVecBuilder)

        if not _builders:
            self.log.error(
                "No builders selected; pass --all or one of --llama-cpp / "
                "--whisper-cpp / --stable-diffusion / --sqlite / --sqlite-vec"
            )
            return

        for BuilderClass in _builders:
            version = builder_versions.get(BuilderClass)
            builder = BuilderClass(version=version)
            kwargs: dict[str, Any] = {}
            if isinstance(builder, StableDiffusionCppBuilder) and args.no_sd_examples:
                kwargs["examples"] = False
            builder.build(**kwargs)

    # ------------------------------------------------------------------------
    # build_chimera
    #
    # One-shot end-to-end build: vendor third-party deps (with the selected
    # GPU backend, if any), then configure + build the chimera CLI via cmake.
    # The Makefile's `build` / `build-cuda` / `build-rocm` / `build-sycl` /
    # `build-vulkan` targets are thin wrappers over the same two phases, but
    # GNU make isn't always available on Windows. Driving both phases from
    # Python keeps the build a single command on every platform.

    @opt("--cuda", "-c", "enable CUDA backend (NVIDIA GPUs)")
    @opt("--rocm", "-r", "enable ROCm/HIP backend (AMD GPUs)")
    @opt("--sycl", "-y", "enable SYCL backend (Intel GPUs)")
    @opt("--vulkan", "-V", "enable Vulkan backend (cross-platform)")
    @opt("--metal", "-m", "enable Metal backend (macOS; default on Darwin)")
    @opt("--opencl", "-o", "enable OpenCL backend")
    @opt("--webui", "-W", "embed the upstream llama.cpp prebuilt web UI")
    @option(
        "--build-dir",
        "-B",
        default="build",
        help="cmake build directory (default: build)",
    )
    @option(
        "--jobs",
        "-j",
        type=int,
        default=None,
        help="parallel build jobs (default: cmake --build -j with no limit)",
    )
    @option(
        "--build-type",
        default="Release",
        choices=["Release", "Debug", "RelWithDebInfo", "MinSizeRel"],
        help="cmake build type (default: Release)",
    )
    def do_build_chimera(self, args: argparse.Namespace) -> None:
        """end-to-end build: vendor deps + configure + build chimera"""
        # Phase 1: pick exactly one GPU backend (or none) and forward it to
        # the deps build via the env vars LlamaCppBuilder/etc. already read.
        # Mutually exclusive because a single chimera binary statically links
        # one GPU backend archive set; mixing CUDA+ROCm at configure time
        # would only compile, not run.
        backend_flags = {
            "cuda": args.cuda,
            "rocm": args.rocm,
            "sycl": args.sycl,
            "vulkan": args.vulkan,
            "opencl": args.opencl,
        }
        selected = [name for name, on in backend_flags.items() if on]
        if len(selected) > 1:
            self.log.error(
                f"select at most one GPU backend; got: {', '.join(selected)}"
            )
            sys.exit(1)

        backend_env = {
            "cuda": "GGML_CUDA",
            "rocm": "GGML_HIP",
            "sycl": "GGML_SYCL",
            "vulkan": "GGML_VULKAN",
            "opencl": "GGML_OPENCL",
        }
        backend_cmake = {
            "cuda": "GGML_CUDA",
            "rocm": "GGML_HIP",
            "sycl": "GGML_SYCL",
            "vulkan": "GGML_VULKAN",
            "opencl": "GGML_OPENCL",
        }
        for name, env_var in backend_env.items():
            os.environ[env_var] = "1" if backend_flags[name] else "0"
        if args.metal:
            os.environ["GGML_METAL"] = "1"

        # chimera requires sd to share llama.cpp's ggml so we get a single
        # backend set linked once. Pin it here so users don't have to know.
        os.environ["SD_USE_VENDORED_GGML"] = "0"

        # Phase 2: run the deps build. Reuse the existing builder pipeline
        # by directly instantiating + invoking it on each project, mirroring
        # `do_build` with --all. We can't call do_build() through argparse
        # without re-parsing, and synthesizing a Namespace is more brittle
        # than this short explicit loop.
        for BuilderClass in (
            LlamaCppBuilder,
            WhisperCppBuilder,
            StableDiffusionCppBuilder,
            LinenoiseBuilder,
            SqliteBuilder,
            SqliteVecBuilder,
        ):
            BuilderClass().build()

        # Phase 3: configure + build chimera. -DGGML_<BACKEND>=ON lights up
        # the matching find_package + link block in the top-level CMakeLists.
        cmake_defs = [
            "-DSD_USE_VENDORED_GGML=OFF",
            f"-DCMAKE_BUILD_TYPE={args.build_type}",
        ]
        if selected:
            cmake_defs.append(f"-D{backend_cmake[selected[0]]}=ON")
        if args.webui:
            cmake_defs.append("-DCHIMERA_WEBUI_EMBED=ON")

        cwd = self.project.cwd
        self.cmd(
            f"cmake -S . -B {args.build_dir} " + " ".join(cmake_defs),
            cwd=cwd,
        )
        jobs_flag = f" -j{args.jobs}" if args.jobs else " -j"
        self.cmd(
            f"cmake --build {args.build_dir} --target chimera "
            f"--config {args.build_type}{jobs_flag}",
            cwd=cwd,
        )
        self.log.info(
            f"chimera build complete: {(cwd / args.build_dir / 'chimera').as_posix()}"
        )

    # ------------------------------------------------------------------------
    # info

    def do_info(self, args: argparse.Namespace) -> None:
        """show pinned + checked-out dependency versions"""
        pinned = {
            "llama.cpp": LLAMACPP_VERSION,
            "whisper.cpp": WHISPERCPP_VERSION,
            "stable-diffusion.cpp": SDCPP_VERSION,
            "linenoise": LINENOISE_VERSION,
        }
        print(f"chimera:               {CHIMERA_VERSION}")
        for name, ver in pinned.items():
            print(f"{name + ':':22s} pinned={ver}", end="")
            src_dir = self.project.src / name
            if not src_dir.exists():
                print("  (not cloned)")
                continue
            try:
                short = subprocess.run(
                    ["git", "rev-parse", "--short", "HEAD"],
                    cwd=src_dir,
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout.strip()
                tag = (
                    subprocess.run(
                        ["git", "tag", "--points-at", "HEAD"],
                        cwd=src_dir,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    .stdout.strip()
                    .split("\n")[0]
                )
                if tag:
                    print(f"  checked-out=tag:{tag} ({short})")
                else:
                    print(f"  checked-out=commit:{short}")
            except (subprocess.CalledProcessError, FileNotFoundError):
                print("  (unable to read git state)")

    # ------------------------------------------------------------------------
    # bump-check
    #
    # Headers in tools/server/ (server-context.h, server-http.h) are NOT part
    # of upstream llama.cpp's stable public API; they're internal to the
    # llama-server build and shift with refactors. chimera links the
    # libserver-context.a static library + compiles server-http.cpp directly,
    # so any change to these declarations can silently break our build or
    # change runtime behavior. This subcommand fetches the upstream copies at
    # a target ref and diffs them against whatever is currently vendored
    # under thirdparty/llama.cpp/include/, so the surprise lands on the
    # developer running the bump rather than on CI after the tag is pushed.

    @option(
        "--llama-version",
        default=LLAMACPP_VERSION,
        help=f"llama.cpp ref to compare against (default: {LLAMACPP_VERSION}).",
    )
    @option(
        "--sd-version",
        default=SDCPP_VERSION,
        help=f"stable-diffusion.cpp ref to compare against (default: {SDCPP_VERSION}). "
        "Accepts either a tag/SHA or the build-string format "
        "'master-<count>-<sha>'; the trailing SHA is extracted automatically.",
    )
    @option(
        "--skip-llama", action="store_true", help="skip llama.cpp comparison (SD only)"
    )
    @option(
        "--skip-sd",
        action="store_true",
        help="skip stable-diffusion.cpp comparison (llama only)",
    )
    @option(
        "--show-diff-lines",
        type=int,
        default=120,
        help="cap unified-diff output at this many lines (default: 120)",
    )
    def do_bump_check(self, args: argparse.Namespace) -> None:
        """compare vendored upstream headers against upstream refs (llama.cpp + SD)"""
        import difflib
        import re
        from urllib.request import Request, urlopen
        from urllib.error import HTTPError, URLError

        # SD versions are pinned as "master-<count>-<sha>" (e.g.
        # "master-596-90e87bc"). raw.githubusercontent.com doesn't accept
        # that whole string, only the trailing SHA. Extract it.
        def normalize_ref(version: str) -> str:
            m = re.match(r"^master-\d+-([0-9a-f]{7,40})$", version)
            return m.group(1) if m else version

        # Headers chimera vendors per upstream project. The same script
        # handles both repos by walking the table below. New entries are
        # one-line additions; new repos a couple more lines.
        comparisons: list[dict] = []
        if not args.skip_llama:
            comparisons.append(
                {
                    "name": "llama.cpp",
                    "repo": "ggml-org/llama.cpp",
                    "ref": normalize_ref(args.llama_version),
                    "ref_display": args.llama_version,
                    "vendored_dir": self.project.cwd
                    / "thirdparty"
                    / "llama.cpp"
                    / "include",
                    # All vendored upstream-internal headers chimera links
                    # against or compiles against. The server-* pair were
                    # the only entries historically; widening to common.h /
                    # arg.h / chat.h / mtmd.h / llama.h surfaces drift in
                    # the larger public + common surface chimera also pokes
                    # (common_params fields, llama_tokenize signature, mtmd
                    # helper protos, etc.) without any extra plumbing.
                    # sampling.h and mtmd-helper.h were added after the b9592
                    # bump silently broke common_sampler_types_from_names and
                    # mtmd_helper_bitmap_init_from_file (both called by
                    # chimera) -- bump-check missed them because mtmd.h, not
                    # mtmd-helper.h, was watched and sampling.h not at all.
                    "files": [
                        "include/llama.h",
                        "common/common.h",
                        "common/arg.h",
                        "common/chat.h",
                        "common/sampling.h",
                        "tools/mtmd/mtmd.h",
                        "tools/mtmd/mtmd-helper.h",
                        "tools/server/server-context.h",
                        "tools/server/server-http.h",
                    ],
                    # Build-system path probes (non-headers chimera depends
                    # on). See the build-system drift discussion at the end
                    # of this function. Only llama.cpp has webui layout
                    # drama today; SD's surface is small enough that the
                    # header-diff covers it.
                    "probes": [
                        (
                            "tools/server/server-http.cpp",
                            "required",
                            "vendored as src-aux + compiled into chimera",
                        ),
                        (
                            "scripts/ui-assets.cmake",
                            "required",
                            "ui.cpp/ui.h generator; chimera stages + runs it with `cmake -P`",
                        ),
                        (
                            "ui/apps/chat/ui.h.in",
                            "required",
                            "ui.h template consumed by ui-assets.cmake",
                        ),
                        (
                            "ui/apps/chat/ui.cpp.in",
                            "required",
                            "ui.cpp template consumed by ui-assets.cmake",
                        ),
                        (
                            "tools/ui/ui.h.in",
                            "info",
                            "post-v0.4.0 template location (b12359 had it; moved to ui/apps/chat/ by b12977)",
                        ),
                        (
                            "tools/ui/embed.cpp",
                            "info",
                            "b9318..v0.4.0 host asset-embed helper; replaced by the templates above",
                        ),
                        (
                            "scripts/xxd.cmake",
                            "info",
                            "pre-b9318 asset baker; removed upstream, chimera no longer needs it",
                        ),
                        (
                            "tools/server/public/index.html",
                            "info",
                            "pre-b9200 webui asset (oldest layout)",
                        ),
                        (
                            "tools/ui/ui.h",
                            "info",
                            "b9200..b9317 static ui header (removed at b9318; chimera now generates it)",
                        ),
                        (
                            "ui/apps/chat/dist/index.html",
                            "info",
                            "operator-built prebuilt webui asset (absent unless `npm run build` was run in ui/apps/chat/)",
                        ),
                    ],
                }
            )
        if not args.skip_sd:
            comparisons.append(
                {
                    "name": "stable-diffusion.cpp",
                    "repo": "leejet/stable-diffusion.cpp",
                    "ref": normalize_ref(args.sd_version),
                    "ref_display": args.sd_version,
                    "vendored_dir": self.project.cwd
                    / "thirdparty"
                    / "stable-diffusion.cpp"
                    / "include",
                    # SD's main C API header. Upstream puts it under `include/`
                    # (not at the repo root like the llama-server-internal
                    # headers); chimera flattens that on copy, so the vendored
                    # filename is just `stable-diffusion.h` while the upstream
                    # path is `include/stable-diffusion.h`.
                    "files": ["include/stable-diffusion.h"],
                    "probes": [],
                }
            )

        # Cheap "interesting symbol" extractor: catches struct/class/enum
        # declarations, handler_t members (the upstream split that broke
        # us last week was exactly a new handler_t field), and bare
        # function declarations. Not a real C++ parser; it surfaces the
        # surface-area changes a chimera dev needs to inspect.
        symbol_patterns = [
            re.compile(r"^\s*(?:struct|class|enum(?:\s+class)?)\s+(\w+)"),
            re.compile(r"^\s*handler_t\s+(\w+)\s*;"),
            re.compile(r"^\s*[\w:<>&*\s]+\s+(\w+)\s*\([^)]*\)\s*(?:const)?\s*[;{]"),
        ]

        def extract_symbols(text: str) -> set[str]:
            out: set[str] = set()
            for line in text.splitlines():
                for pat in symbol_patterns:
                    m = pat.match(line)
                    if m:
                        name = m.group(1)
                        if name and not name.startswith("_"):
                            out.add(name)
            return out

        def fetch_upstream(repo: str, ref: str, path: str) -> Optional[str]:
            url = f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"
            try:
                req = Request(url, headers={"User-Agent": "chimera-bump-check"})
                with urlopen(req, timeout=30) as resp:
                    return resp.read().decode("utf-8", errors="replace")
            except HTTPError as e:
                self.log.error(f"GET {url} -> HTTP {e.code}")
                return None
            except URLError as e:
                self.log.error(f"GET {url} -> {e}")
                return None

        def upstream_path_exists(repo: str, ref: str, path: str) -> bool:
            url = f"https://raw.githubusercontent.com/{repo}/{ref}/{path}"
            try:
                req = Request(
                    url, method="HEAD", headers={"User-Agent": "chimera-bump-check"}
                )
                with urlopen(req, timeout=30) as resp:
                    return resp.status == 200
            except HTTPError:
                return False
            except URLError as e:
                self.log.error(f"HEAD {url} -> {e}")
                return False

        if not comparisons:
            self.log.error("Both --skip-llama and --skip-sd were set; nothing to do.")
            sys.exit(2)

        total_changes = 0  # across all comparisons
        any_missing_required = False  # build-system-drift error across all

        for comp in comparisons:
            print(
                f"========== {comp['name']} @ {comp['ref_display']} (= {comp['repo']}@{comp['ref']}) =========="
            )
            print()

            vendored_dir = comp["vendored_dir"]
            if not vendored_dir.exists():
                self.log.error(
                    f"No vendored {comp['name']} headers found at {vendored_dir}. "
                    f"Run `make build` first."
                )
                sys.exit(2)

            comp_changes = 0
            for upstream_path in comp["files"]:
                basename = os.path.basename(upstream_path)
                vendored_path = vendored_dir / basename
                print(f"=== {basename} ===")
                if not vendored_path.exists():
                    print(f"  (no vendored copy at {vendored_path}; skipped)\n")
                    continue

                new_text = fetch_upstream(comp["repo"], comp["ref"], upstream_path)
                if new_text is None:
                    print("  (failed to fetch upstream copy; skipped)\n")
                    continue

                old_text = vendored_path.read_text(encoding="utf-8")
                if old_text == new_text:
                    print("  no changes")
                    print()
                    continue

                old_syms = extract_symbols(old_text)
                new_syms = extract_symbols(new_text)
                removed = sorted(old_syms - new_syms)
                added = sorted(new_syms - old_syms)
                comp_changes += 1

                if removed:
                    print(f"  removed symbols ({len(removed)}):")
                    for s in removed:
                        print(f"    - {s}")
                if added:
                    print(f"  added symbols ({len(added)}):")
                    for s in added:
                        print(f"    + {s}")
                if not removed and not added:
                    print("  symbol set unchanged; signatures or comments differ")

                diff = list(
                    difflib.unified_diff(
                        old_text.splitlines(keepends=True),
                        new_text.splitlines(keepends=True),
                        fromfile=f"vendored/{basename}",
                        tofile=f"upstream@{comp['ref']}/{basename}",
                        n=2,
                    )
                )
                cap = max(0, args.show_diff_lines)
                print(f"  unified diff ({len(diff)} lines, capped at {cap}):")
                for line in diff[:cap]:
                    sys.stdout.write("    " + line)
                if len(diff) > cap:
                    print(f"    ... ({len(diff) - cap} more lines elided)")
                print()

            total_changes += comp_changes

            # Route parity: a route llama-server gains at this ref must be
            # bound by chimera serve or listed in server_routes.UNBOUND.
            if comp["name"] == "llama.cpp":
                import server_routes

                print("=== llama-server routes ===")
                server_cpp = fetch_upstream(
                    comp["repo"], comp["ref"], "tools/server/server.cpp"
                )
                if server_cpp is None:
                    print("  (failed to fetch upstream server.cpp; skipped)\n")
                else:
                    unbound = server_routes.missing(server_cpp, self.project.cwd)
                    for method, path in unbound:
                        print(f"  unbound: {method.upper()} {path}")
                    if unbound:
                        total_changes += 1
                        print(
                            "  -> bind in chimera_serve.cpp or add to "
                            "server_routes.UNBOUND with a reason."
                        )
                    else:
                        print("  all bound or listed in server_routes.UNBOUND")
                    print()

            # --------------------------------------------------------------
            # Build-system drift probe (per-comparison). The header diff
            # above catches API drift. But chimera also depends on the
            # layout of certain *non-header* paths — the staging logic in
            # `_copy_headers` follows specific directory structure that
            # upstream can rearrange without touching any header.
            # Examples that have actually bitten:
            #   - around b9200, `tools/server/public/` was deleted and the
            #     webui moved to `tools/ui/` as a Vite project (no prebuilt
            #     assets in the tree). chimera's `_copy_headers` raised an
            #     IOError because the old path was hard-coded.
            #   - at b9318, `scripts/xxd.cmake` and the static `tools/ui/ui.h`
            #     were both deleted in favour of a host generator
            #     `tools/ui/embed.cpp`. `_copy_headers` raised again on the
            #     hard-coded xxd.cmake copy.
            #   - after v0.4.0, `tools/ui/embed.cpp` was deleted in favour of
            #     `scripts/ui-assets.cmake` + `tools/ui/ui.{h,cpp}.in`. Those
            #     three became "required".
            #   - by b12977 the templates moved to `ui/apps/chat/`, and
            #     ui-assets.cmake resolves them there.
            #
            # SD currently has no probes — its surface is small and the
            # header-diff covers it. Add entries to comp["probes"] above
            # if that ever changes.
            # --------------------------------------------------------------
            if not comp["probes"]:
                continue

            print(f"=== {comp['name']}: build-system drift ===")
            webui_layout: dict[str, bool] = {
                "old": False,
                "mid_header": False,
                "embed": False,
                "templates": False,
                "templates_tools": False,
                "assets": False,
            }
            comp_missing: list[str] = []
            for path, severity, desc in comp["probes"]:
                exists = upstream_path_exists(comp["repo"], comp["ref"], path)
                mark = "+" if exists else "-"
                print(f"  [{mark}] {severity:<8} {path}")
                print(f"      {desc}")
                if severity == "required" and not exists:
                    comp_missing.append(path)
                if path == "tools/server/public/index.html":
                    webui_layout["old"] = exists
                elif path == "tools/ui/ui.h":
                    webui_layout["mid_header"] = exists
                elif path == "tools/ui/embed.cpp":
                    webui_layout["embed"] = exists
                elif path == "ui/apps/chat/ui.h.in":
                    webui_layout["templates"] = exists
                elif path == "tools/ui/ui.h.in":
                    webui_layout["templates_tools"] = exists
                elif path == "ui/apps/chat/dist/index.html":
                    webui_layout["assets"] = exists

            print()
            if webui_layout["templates"]:
                print(
                    "  webui layout: ui/apps/chat (scripts/ui-assets.cmake fills ui/apps/chat/ui.{h,cpp}.in)"
                )
                if webui_layout["assets"]:
                    print(
                        "  → CHIMERA_WEBUI_EMBED=ON works (operator-built assets present in ui/apps/chat/dist/)."
                    )
                else:
                    print("  → CHIMERA_WEBUI_EMBED=ON needs assets first: run")
                    print(
                        "    `npm install && npm run build` inside ui/apps/chat/, then re-stage."
                    )
                    print(
                        "    CHIMERA_WEBUI_EMBED=OFF (default) is unaffected — chimera generates an empty stub."
                    )
            elif webui_layout["templates_tools"]:
                print(
                    "  webui layout: v0.4.1..b12359+ (templates in tools/ui/)"
                )
                print(
                    "  → chimera stages ui/apps/chat/. Pin at or after b12977."
                )
            elif webui_layout["embed"]:
                print(
                    "  webui layout: b9318..v0.4.0 (host tools/ui/embed.cpp generates ui.cpp/ui.h)"
                )
                print(
                    "  → chimera's ui-assets.cmake path does NOT match this ref. Pin at or after b12977."
                )
            elif webui_layout["mid_header"]:
                print(
                    "  webui layout: b9200..b9317 (static tools/ui/ui.h, xxd-baked assets)"
                )
                print(
                    "  → chimera's ui-assets.cmake path does NOT match this ref. Pin at or after b12977."
                )
            elif webui_layout["old"]:
                print(
                    "  webui layout: PRE-b9200 (prebuilt assets in tools/server/public/)"
                )
                print("  → chimera's ui-assets.cmake path does NOT match this ref.")
            else:
                print(f"  webui layout: UNRECOGNIZED — unexpected for {comp['repo']}.")
                print("  → investigate upstream layout changes before bumping.")
            print()

            if comp_missing:
                any_missing_required = True
                print(
                    f"BUILD-SYSTEM ERROR ({comp['name']}): {len(comp_missing)} required path(s) "
                    f"missing on {comp['repo']}@{comp['ref']}:"
                )
                for p in comp_missing:
                    print(f"  - {p}")
                print(
                    "  manage.py will fail when staging this ref. Update _copy_headers before bumping."
                )
                print()

        if any_missing_required:
            sys.exit(2)

        if total_changes == 0:
            print("clean: vendored headers match upstream at the requested refs.")
            return
        print(
            f"{total_changes} header or route change(s) across all comparisons. Audit:\n"
            f"  - chimera_serve.cpp bindings (handler_t fields, unbound routes)\n"
            f"  - chimera_sd.cpp / chimera_pin_check.cpp static_asserts\n"
            f"  - src/chimera/CMakeLists.txt link order / archive groups\n"
            f"  - server-http.cpp source copy under thirdparty/llama.cpp/src-aux/\n"
            f"Then rerun `make deps` (which forwards --llama-version / --sd-version) to restage."
        )
        sys.exit(2)

    # ------------------------------------------------------------------------
    # clean

    @opt("--reset", "-r", "also remove thirdparty/<dep>/{bin,lib,include}")
    @opt("--verbose", "-v", "verbose cleaning ops")
    def do_clean(self, args: argparse.Namespace) -> None:
        """remove build/ (and optionally thirdparty dep install dirs)"""
        verbose = args.verbose
        self.remove(self.project.cwd / "build", silent=not verbose)
        if args.reset:
            thirdparty = self.project.cwd / "thirdparty"
            for dep in [
                "llama.cpp",
                "whisper.cpp",
                "stable-diffusion.cpp",
                "linenoise",
            ]:
                dep_dir = thirdparty / dep
                for subdir in ["bin", "lib", "include"]:
                    self.remove(dep_dir / subdir, silent=not verbose)
        self.log.info("Clean complete")

    # ------------------------------------------------------------------------
    # download

    @opt("--llama", "-l", "download default Llama model")
    @opt("--whisper", "-w", "download Whisper model")
    @option(
        "--whisper-model",
        "-W",
        default="base.en",
        help="whisper model name (default: base.en)",
    )
    @option(
        "--models-dir",
        "-d",
        default="models",
        help="models directory (default: models)",
    )
    def do_download(self, args: argparse.Namespace) -> None:
        """download a test model for `chimera gen` / `chimera whisper`"""
        models_dir = Path(args.models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)

        if args.llama:
            model_name = "Llama-3.2-1B-Instruct-Q8_0.gguf"
            model_path = models_dir / model_name
            if model_path.exists():
                self.log.info(f"Model already exists: {model_path}")
            else:
                url = (
                    f"https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/"
                    f"resolve/main/{model_name}"
                )
                self.log.info(f"Downloading {model_name}...")
                urlretrieve(url, model_path)
                self.log.info(f"Downloaded to {model_path}")

        if args.whisper:
            model_name = args.whisper_model
            valid_models = [
                "tiny",
                "tiny.en",
                "tiny-q5_1",
                "tiny.en-q5_1",
                "tiny-q8_0",
                "base",
                "base.en",
                "base-q5_1",
                "base.en-q5_1",
                "base-q8_0",
                "small",
                "small.en",
                "small.en-tdrz",
                "small-q5_1",
                "small.en-q5_1",
                "small-q8_0",
                "medium",
                "medium.en",
                "medium-q5_0",
                "medium.en-q5_0",
                "medium-q8_0",
                "large-v1",
                "large-v2",
                "large-v2-q5_0",
                "large-v2-q8_0",
                "large-v3",
                "large-v3-q5_0",
                "large-v3-turbo",
                "large-v3-turbo-q5_0",
                "large-v3-turbo-q8_0",
            ]
            if model_name not in valid_models:
                self.log.error(f"Invalid whisper model: {model_name}")
                self.log.info(f"Available models: {', '.join(valid_models)}")
                return

            model_file = f"ggml-{model_name}.bin"
            model_path = models_dir / model_file
            if model_path.exists():
                self.log.info(f"Model already exists: {model_path}")
            else:
                if "tdrz" in model_name:
                    src = "https://huggingface.co/akashmjn/tinydiarize-whisper.cpp"
                else:
                    src = "https://huggingface.co/ggerganov/whisper.cpp"
                url = f"{src}/resolve/main/ggml-{model_name}.bin"
                self.log.info(f"Downloading ggml-{model_name}.bin...")
                urlretrieve(url, model_path)
                self.log.info(f"Downloaded to {model_path}")

        if not args.llama and not args.whisper:
            self.log.info("Specify --llama or --whisper to download models")


if __name__ == "__main__":
    Application().cmdline()
