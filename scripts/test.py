#!/usr/bin/env python3
"""
Smoke + end-to-end tests for chimera. Replaces the earlier scripts/test.sh.

Why Python instead of Bash: cross-platform (Windows included), real argparse,
per-test timing, easier multipart/JSON handling, and a single context manager
collapses the half-dozen spawn/poll/teardown blocks in the previous bash.

Smoke tests always run (no model files needed): exercise --version, --help,
and per-subcommand --help. They catch link-time regressions and CLI11
wiring breakage.

End-to-end tests run only when the matching model file is present under
models/. Missing models are reported as SKIP, not FAIL, so the test target
stays green on a fresh checkout.

A second tier of opt-in tests fires when adapter / aux-model fixtures are
pointed at via env vars (CHIMERA_TEST_LORA, CHIMERA_TEST_CONTROLNET +
CHIMERA_TEST_CONTROL_IMAGE, CHIMERA_TEST_PHOTOMAKER + CHIMERA_TEST_PM_ID_DIR).
See docs/dev/maintenance.md for the full table.

Every chimera command that takes `-t` runs with `-t 2` unless it sets its
own; CHIMERA_TEST_THREADS=N changes the cap, 0 removes it.

Usage:
  scripts/test.py                # smoke + e2e (where models available)
  scripts/test.py --smoke        # smoke only
  scripts/test.py --filter PAT   # run only tests whose name matches the regex
  scripts/test.py --exclude PAT  # skip tests whose name matches the regex
  scripts/test.py --slow-only    # only the tests listed in SLOW_TEST_RE
  scripts/test.py --no-slow      # skip the tests listed in SLOW_TEST_RE
  scripts/test.py --verbose      # stream subprocess output as it happens
  scripts/test.py --no-color     # disable ANSI escapes
  scripts/test.py --no-timing    # don't print the slowest-first table
  scripts/test.py --timings-out FILE        # write per-test timings as JSON
  scripts/test.py --timings-baseline FILE   # annotate every test line with the
                                            # delta vs a previously-captured
                                            # JSON; flag obvious regressions

Set CHIMERA=/path/to/chimera to test a non-default binary.

The JSON format produced by --timings-out (and consumed by
--timings-baseline) is documented in docs/dev/maintenance.md and
scripts/test_diff.py. Schema is intentionally simple: an array of
{name, status, duration_s} records plus a small metadata header.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import http.client
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import wave
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional


# ----------------------------------------------------------------------------
# Configuration: paths, fixtures, env vars.
# ----------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS = REPO_ROOT / "models"

# Model fixtures bundled under models/. We tolerate missing files: any test
# that depends on a missing model is SKIPped rather than FAILed.
GEN_MODEL = MODELS / "Llama-3.2-1B-Instruct-Q8_0.gguf"
EMBED_CANDIDATES = ["bge-small-en-v1.5-q8_0.gguf", "gte-small-q8_0.gguf"]
WHISPER_MODEL = MODELS / "ggml-base.en.bin"
WHISPER_WAV = REPO_ROOT / "build" / "whisper.cpp" / "samples" / "jfk.wav"
SD_CANDIDATES = [
    "sd_xl_turbo_1.0.q8_0.gguf",
    "v1-5-pruned-emaonly.q8_0.gguf",
    "z_image_turbo-Q6_K.gguf",
]
MTMD_TEXT_CANDIDATES = ["gemma-4-E4B-it-Q4_K_M.gguf", "gemma-4-E4B-it-Q5_K_M.gguf"]
# Thinking model for the chat reasoning-split test.
REASONING_MODEL = MODELS / "Qwen3-0.6B-Q8_0.gguf"
MTMD_MMPROJ = MODELS / "mmproj-gemma-4-E4B-it-BF16.gguf"
# Native decision models served by POST /v1/systemone; each is tested if present.
DECISION_MODELS = ["Laya-Q8_0.gguf", "Kev-4B-Q8_0.gguf", "lev-Q8_0.gguf",
                   "d1-omni-600M-Q8_0.gguf", "d1-3B-Q8_0.gguf"]
# Default --embeddings-mmproj fixture; CHIMERA_TEST_EMBED_VLM{,_MMPROJ} override.
EMBED_VLM = MODELS / "embeddinggemma-2-Q8_0.gguf"
EMBED_VLM_MMPROJ = MODELS / "mmproj-embeddinggemma-2-Q8_0.gguf"


def first_existing(model_dir: Path, names: list[str]) -> Optional[Path]:
    """Return the first candidate filename that exists, or None."""
    for name in names:
        p = model_dir / name
        if p.is_file():
            return p
    return None


EMBED_MODEL: Optional[Path] = first_existing(MODELS, EMBED_CANDIDATES)
# Five sentences; with chunk_tokens=8 every sentence is its own chunk.
RAG_MULTI_CHUNK_TEXT = (
    "Alpha beta gamma delta. Epsilon zeta eta theta iota. "
    "Kappa lambda mu nu xi omicron. Pi rho sigma tau upsilon phi. "
    "One two three four five six seven eight nine ten."
)
SD_MODEL: Optional[Path] = first_existing(MODELS, SD_CANDIDATES)
MTMD_TEXT_MODEL: Optional[Path] = first_existing(MODELS, MTMD_TEXT_CANDIDATES)


# ----------------------------------------------------------------------------
# Output + result tracking.
# ----------------------------------------------------------------------------


class Status:
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass
class Outcome:
    name: str
    status: str
    duration: float  # wall-clock seconds
    detail: str = ""  # extra context (FAIL diagnostics, SKIP reason)


_color_enabled = False  # set by main() once argparse has decided


def _ansi(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _color_enabled else s


def tag(status: str) -> str:
    if status == Status.PASS:
        return _ansi("32;1", "PASS")
    if status == Status.FAIL:
        return _ansi("31;1", "FAIL")
    if status == Status.SKIP:
        return _ansi("33;1", "SKIP")
    return status


# Names of the tests that take noticeably longer than the others. Used by
# --slow-only / --no-slow to split the suite into a quick "fast" tier for
# tight inner-loop iteration and a separate "slow" tier for the heavy
# vision / SD round trips. The regex matches against test names (see the
# `name=` argument to each `rec.pass_` / `maybe()` call). Update when a
# new test crosses the ~20-second mark.
SLOW_TEST_RE = re.compile(
    r"(gen --mmproj --image|sd img2img round-trip|sd sd_xl_turbo)"
)


# Thresholds for the inline regression annotation when --timings-baseline
# is in use. Any test that ran in the baseline AND in the current run gets
# a `Δ +N.NNs` suffix on its result line. We highlight regressions if the
# slowdown is BOTH absolutely (`REGRESSION_ABS_S`) and relatively
# (`REGRESSION_REL`) significant — both conditions must be true so that a
# 0.1s test going to 0.2s (100% but trivial in wall clock) doesn't crowd
# the output. Symmetric thresholds for speedups so improvements are
# visible too.
REGRESSION_ABS_S = 0.5
REGRESSION_REL = 0.20  # i.e. 20%


class Recorder:
    """Collects Outcome records, prints them live, and reports the summary.

    Keeping the printing inside the recorder (rather than in each test
    function) means every test reaches the terminal through the same
    formatting path, which makes --no-color / --verbose toggles one switch.
    """

    def __init__(
        self,
        *,
        name_filter: Optional[re.Pattern] = None,
        name_exclude: Optional[re.Pattern] = None,
        baseline: Optional[dict] = None,
    ) -> None:
        self.outcomes: list[Outcome] = []
        self._filter = name_filter
        self._exclude = name_exclude
        # baseline: { test_name -> duration_s } loaded from a prior run.
        # When set, _print appends a delta annotation to every PASS line
        # that has a matching baseline entry.
        self._baseline = baseline or {}

    def matches(self, name: str) -> bool:
        if self._filter is not None and self._filter.search(name) is None:
            return False
        if self._exclude is not None and self._exclude.search(name) is not None:
            return False
        return True

    def record(
        self, name: str, status: str, duration: float, detail: str = ""
    ) -> Outcome:
        outcome = Outcome(name=name, status=status, duration=duration, detail=detail)
        self.outcomes.append(outcome)
        self._print(outcome)
        return outcome

    def _baseline_annotation(self, name: str, duration: float) -> str:
        """Return a ` Δ +1.23s (+45%)` style suffix when a baseline timing
        exists for this test, else empty string. ANSI-colored when colors
        are on: red for regression, green for speedup."""
        if name not in self._baseline:
            return ""
        prev = self._baseline[name]
        if prev <= 0:
            return ""
        delta = duration - prev
        rel = delta / prev
        # Always annotate, but only colorize when both abs + rel exceed
        # the threshold. A "neutral" delta (within thresholds) is printed
        # without color so the noise floor is visible without dominating.
        is_regression = delta > REGRESSION_ABS_S and rel > REGRESSION_REL
        is_speedup = delta < -REGRESSION_ABS_S and rel < -REGRESSION_REL
        sign = "+" if delta >= 0 else ""
        text = f"  Δ {sign}{delta:.2f}s ({sign}{rel * 100:.0f}%)"
        if is_regression:
            return _ansi("31", text)
        if is_speedup:
            return _ansi("32", text)
        return _ansi("90", text)  # gray — visible but quiet

    def _print(self, o: Outcome) -> None:
        # Two-space indent matches the bash output convention so existing
        # log scrapers (and human muscle memory) keep working.
        annot = (
            self._baseline_annotation(o.name, o.duration)
            if o.status == Status.PASS
            else ""
        )
        print(f"  {tag(o.status)}  {o.name}{annot}")
        if o.detail:
            for line in o.detail.splitlines():
                print(f"        {line}")

    # Convenience wrappers — they let test functions write
    # `rec.pass_("...")` instead of `rec.record(..., Status.PASS, ...)`.
    def pass_(self, name: str, duration: float, detail: str = "") -> None:
        self.record(name, Status.PASS, duration, detail)

    def fail(self, name: str, duration: float, detail: str = "") -> None:
        self.record(name, Status.FAIL, duration, detail)

    def skip(self, name: str, reason: str) -> None:
        # Honor --filter for SKIPs too — otherwise `--filter X` floods the
        # output with SKIPs for unrelated unavailable fixtures.
        if not self.matches(name):
            return
        self.record(name, Status.SKIP, 0.0, reason)

    def summary(self, show_timing: bool) -> int:
        passed = sum(1 for o in self.outcomes if o.status == Status.PASS)
        failed = sum(1 for o in self.outcomes if o.status == Status.FAIL)
        skipped = sum(1 for o in self.outcomes if o.status == Status.SKIP)

        print()
        pass_color = "32" if passed else "32"
        fail_color = "32" if not failed else "31"
        print(
            f"summary: {_ansi(pass_color, f'pass={passed}')} "
            f"{_ansi(fail_color, f'fail={failed}')} "
            f"{_ansi('33', f'skip={skipped}')}"
        )

        if failed:
            failed_names = [o.name for o in self.outcomes if o.status == Status.FAIL]
            print(_ansi("31", "failed:"), "; ".join(failed_names))

        if show_timing:
            ran = [o for o in self.outcomes if o.status != Status.SKIP]
            ran.sort(key=lambda o: o.duration, reverse=True)
            if ran:
                print()
                print("timing (slowest first):")
                # Pad name column to the longest name for tidy alignment.
                width = max(len(o.name) for o in ran)
                for o in ran:
                    print(f"  {o.duration:7.2f}s  {o.name:<{width}}  [{o.status}]")

        return failed


# ----------------------------------------------------------------------------
# Subprocess helpers.
# ----------------------------------------------------------------------------

_verbose = False  # toggled by main()


# Sentinel returncode for "subprocess hit the timeout." Picked far outside
# any plausible real exit code (Unix exit-codes are 0–255 unsigned, signals
# fall in -1..-64 when reported by subprocess). Distinguishing this from
# "process actually exited -1" matters because the latter is a real
# program signal (SIGHUP) and the former is "we gave up waiting" — which
# usually means the timeout was too tight, not that the binary misbehaved.
TIMED_OUT = -1000


# Every model-loading subcommand defaults to all cores. Tests cap it so the
# suite can share the machine; CHIMERA_TEST_THREADS=0 removes the cap.
_TEST_THREADS = int(os.environ.get("CHIMERA_TEST_THREADS", "2"))
_THREADED = {"gen", "chat", "embed", "whisper", "sd", "serve", "search"}


def cap_threads(cmd: list) -> list:
    """Append `-t N` to a chimera command that takes it and sets none."""
    if _TEST_THREADS <= 0 or len(cmd) < 2 or "-t" in cmd or "--threads" in cmd:
        return cmd
    sub = str(cmd[1])
    if sub in _THREADED or (sub == "index" and len(cmd) > 2 and cmd[2] in ("create", "ingest")):
        return [*cmd, "-t", str(_TEST_THREADS)]
    return cmd


def run_silent(
    cmd: list,
    *,
    timeout: float = 600,
    stdin: Optional[bytes] = None,
    env: Optional[dict] = None,
) -> int:
    """Run `cmd`, suppress output (unless --verbose), return exit code.

    Returns TIMED_OUT (a sentinel int that no real process produces) when
    the timeout fires, so callers can surface a clearer failure message
    than the previous "got -1" — that diagnostic conflated timeouts with
    SIGHUP-killed processes.

    Used for the simple "exit-code-only" tests like `chimera --version` and
    `chimera gen ...`. If `--verbose` was passed we mirror stdout/stderr to
    the terminal so failures are easier to diagnose without re-running.
    """
    stdout = None if _verbose else subprocess.DEVNULL
    stderr = None if _verbose else subprocess.DEVNULL
    try:
        proc = subprocess.run(
            cap_threads(cmd),
            stdout=stdout,
            stderr=stderr,
            input=stdin,
            timeout=timeout,
            env=env,
        )
        return proc.returncode
    except subprocess.TimeoutExpired:
        return TIMED_OUT


def _check_rc(t: "TimedTest", rc: int, want: int, timeout: float) -> None:
    """Compare a returncode against the expected value, surfacing the
    timeout-vs-mismatch distinction in the failure message. Used by the
    smoke tests where conflating "took too long" with "wrong exit code"
    sends maintainers down the wrong diagnostic path."""
    if rc == TIMED_OUT:
        t.fail(f"timed out after {timeout:g}s (expected exit code {want})")
    elif rc != want:
        t.fail(f"want {want}, got {rc}")


def run_capture(
    cmd: list,
    *,
    timeout: float = 600,
    stdin: Optional[bytes] = None,
    env: Optional[dict] = None,
    combined: bool = False,
) -> tuple[int, str, str]:
    """Run `cmd`, capture stdout + stderr, return (rc, stdout, stderr)."""
    try:
        proc = subprocess.run(
            cap_threads(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if combined else subprocess.PIPE,
            input=stdin,
            timeout=timeout,
            env=env,
        )
        out = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
        err = proc.stderr.decode("utf-8", errors="replace") if proc.stderr else ""
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        return -1, "", "timeout"


def free_port() -> int:
    """Bind to an ephemeral port to discover a free one; release it before
    handing the number back. Same trick the bash version used via Python."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ----------------------------------------------------------------------------
# HTTP helpers (stdlib only — no `requests` dependency).
# ----------------------------------------------------------------------------


@dataclass
class HttpResponse:
    status: int
    body: str
    headers: dict  # case-insensitive; built from the response

    def json(self) -> object:
        return json.loads(self.body)


def _do_request(req: urllib.request.Request, timeout: float) -> HttpResponse:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8", errors="replace")
            headers = {k.lower(): v for k, v in r.headers.items()}
            return HttpResponse(status=r.status, body=body, headers=headers)
    except urllib.error.HTTPError as e:
        # 4xx / 5xx — still return the response so the test can inspect it.
        body = e.read().decode("utf-8", errors="replace") if e.fp else ""
        headers = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
        return HttpResponse(status=e.code, body=body, headers=headers)
    except (urllib.error.URLError, socket.timeout, ConnectionError) as e:
        return HttpResponse(status=0, body=str(e), headers={})


def http_get(url: str, *, timeout: float = 10) -> HttpResponse:
    return _do_request(urllib.request.Request(url, method="GET"), timeout)


def http_post_json(
    url: str, body: object, *, headers: Optional[dict] = None, timeout: float = 30
) -> HttpResponse:
    # bytes are sent as-is, for malformed-body tests.
    data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    return _do_request(req, timeout)


def http_request(
    url: str, *, method: str = "GET", data: Optional[bytes] = None,
    headers: Optional[dict] = None, timeout: float = 10,
) -> HttpResponse:
    """Raw request with caller-chosen headers (e.g. Origin, Host)."""
    req = urllib.request.Request(url, data=data, method=method)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    return _do_request(req, timeout)


def http_post_multipart(
    url: str,
    fields: Optional[dict] = None,
    files: Optional[dict] = None,
    *,
    timeout: float = 120,
) -> HttpResponse:
    """Build a multipart/form-data body by hand.

    `fields` is name -> str. `files` is name -> (filename, bytes) tuple or
    a Path (in which case we read the bytes and derive the filename).
    """
    boundary = "----chimeraTest" + uuid.uuid4().hex
    buf = io.BytesIO()
    nl = b"\r\n"

    def write_field(name: str, value: str) -> None:
        buf.write(f"--{boundary}".encode())
        buf.write(nl)
        buf.write(f'Content-Disposition: form-data; name="{name}"'.encode())
        buf.write(nl)
        buf.write(nl)
        buf.write(value.encode("utf-8"))
        buf.write(nl)

    def write_file(name: str, filename: str, data: bytes) -> None:
        buf.write(f"--{boundary}".encode())
        buf.write(nl)
        buf.write(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"'.encode()
        )
        buf.write(nl)
        buf.write(b"Content-Type: application/octet-stream")
        buf.write(nl)
        buf.write(nl)
        buf.write(data)
        buf.write(nl)

    for k, v in (fields or {}).items():
        write_field(k, str(v))
    for k, f in (files or {}).items():
        if isinstance(f, (str, Path)):
            p = Path(f)
            write_file(k, p.name, p.read_bytes())
        else:
            filename, data = f
            write_file(k, filename, data)
    buf.write(f"--{boundary}--".encode())
    buf.write(nl)

    req = urllib.request.Request(url, data=buf.getvalue(), method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    return _do_request(req, timeout)


# ----------------------------------------------------------------------------
# Chimera serve context manager — collapses the 5+ spawn-poll-teardown
# blocks the bash version had into one helper.
# ----------------------------------------------------------------------------


@dataclass
class ServeHandle:
    base_url: str
    port: int
    log_path: Path
    proc: subprocess.Popen


@contextlib.contextmanager
def chimera_serve(
    chimera: Path,
    extra_args: list,
    *,
    wait_for_sd: bool = False,
    readiness_path: str = "/health",
    startup_timeout: float = 120.0,
    env: Optional[dict] = None,
) -> Iterator[ServeHandle]:
    """Spawn chimera serve, wait until it answers requests, yield the URL.

    `wait_for_sd=True` polls /v1/images/generations instead of /health,
    because the SD context loads in-band after /health flips to 200 and
    image POSTs return 503 ("Loading model") until the SD context is ready.

    Teardown is graceful (terminate + 5s) then forceful (kill). The
    server's log file is removed unless the test failed and --verbose was
    set (in which case we print the tail before cleanup).
    """
    port = free_port()
    log_fd, log_path_str = tempfile.mkstemp(prefix="chimera-test-serve-", suffix=".log")
    os.close(log_fd)
    log_path = Path(log_path_str)
    cmd = [
        str(chimera),
        "serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu-layers",
        "0",
        *extra_args,
    ]

    with open(log_path, "wb") as log:
        proc = subprocess.Popen(cap_threads(cmd), stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, **env} if env else None)
    base = f"http://127.0.0.1:{port}"

    try:
        # Two readiness strategies:
        #   - /health: LLM is loaded. Used by every test that doesn't need SD.
        #   - POST /v1/images/generations with `{}`: SD is loaded. Returns 503
        #     "Loading model" while SD is still initializing; flips to 4xx
        #     (e.g. 400 "prompt is required") once the handler is live.
        deadline = time.monotonic() + startup_timeout
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"chimera serve exited before readiness "
                    f"(rc={proc.returncode}, log tail: {_tail(log_path, 5)!r})"
                )
            try:
                if wait_for_sd:
                    r = http_post_json(f"{base}/v1/images/generations", {}, timeout=2)
                    if r.status in (200, 400, 405, 415, 422):
                        ready = True
                        break
                else:
                    r = http_get(f"{base}{readiness_path}", timeout=2)
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready:
            raise RuntimeError(
                f"chimera serve didn't become ready within {startup_timeout}s "
                f"(log tail: {_tail(log_path, 10)!r})"
            )

        yield ServeHandle(base_url=base, port=port, log_path=log_path, proc=proc)

    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5.0)
        try:
            log_path.unlink(missing_ok=True)
        except Exception:
            pass


def _tail(path: Path, n_lines: int) -> str:
    try:
        with open(path, "rb") as f:
            data = f.read().decode("utf-8", errors="replace")
        return "\n".join(data.splitlines()[-n_lines:])
    except Exception:
        return ""


# ----------------------------------------------------------------------------
# A tiny tempfile helper so test blocks can request a scratch path without
# leaving files behind on early returns.
# ----------------------------------------------------------------------------


@contextlib.contextmanager
def scratch_dir(prefix: str = "chimera-test-") -> Iterator[Path]:
    d = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def scratch_file(prefix: str = "chimera-test-", suffix: str = "") -> Iterator[Path]:
    fd, path_str = tempfile.mkstemp(prefix=prefix, suffix=suffix)
    os.close(fd)
    path = Path(path_str)
    try:
        yield path
    finally:
        with contextlib.suppress(Exception):
            path.unlink()
        # Also clean SQLite WAL/SHM sidecar files if they were created.
        for sidecar in (
            path.with_name(path.name + "-wal"),
            path.with_name(path.name + "-shm"),
        ):
            with contextlib.suppress(Exception):
                sidecar.unlink()


# ----------------------------------------------------------------------------
# Test convenience: a decorator-like `timed` context manager that captures
# wall-clock and emits the right PASS/FAIL record.
# ----------------------------------------------------------------------------


class TimedTest:
    """Bracket a test block; on `.ok()` records PASS, on `.fail(...)`
    records FAIL with diagnostic detail. If the block falls through
    without calling either, treat that as PASS (some tests are pure
    "expected to not throw")."""

    def __init__(self, rec: Recorder, name: str) -> None:
        self.rec = rec
        self.name = name
        self.t0: float = 0.0
        self._resolved = False

    def __enter__(self) -> "TimedTest":
        self.t0 = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc is not None:
            self.fail(f"unexpected exception: {exc_type.__name__}: {exc}")
            return True  # swallow — one bad test shouldn't sink the runner
        if not self._resolved:
            self.ok()
        return False

    def independent(self) -> contextlib.AbstractContextManager:
        """Mark the body as skippable when filtered out; see maybe()."""
        return contextlib.nullcontext()

    def ok(self, detail: str = "") -> None:
        self._resolved = True
        self.rec.pass_(self.name, time.monotonic() - self.t0, detail)

    def fail(self, detail: str) -> None:
        self._resolved = True
        self.rec.fail(self.name, time.monotonic() - self.t0, detail)


class _BodySkipped(Exception):
    """Raised by _FilteredTest.independent() to leave the `with` block."""


class _FilteredTest:
    """Stand-in returned when --filter excludes a test. Records nothing."""

    def __enter__(self) -> "_FilteredTest":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return exc_type is _BodySkipped

    def independent(self) -> contextlib.AbstractContextManager:
        raise _BodySkipped

    def ok(self, detail: str = "") -> None:
        pass

    def fail(self, detail: str) -> None:
        pass


def maybe(rec: Recorder, name: str) -> "TimedTest | _FilteredTest":
    """Filter-aware TimedTest. A filtered-out test records nothing, but its
    body still runs, because later tests may need its side effects. When none
    do, skip the body too:

        with maybe(rec, name) as t, t.independent():
    """
    return TimedTest(rec, name) if rec.matches(name) else _FilteredTest()


def skip_if_unavailable(rec: Recorder, name: str, condition: bool, reason: str) -> bool:
    """Helper for the `if model_present else skip` pattern. Returns True if
    the test should proceed; False if it was SKIPped (and recorded)."""
    if not rec.matches(name):
        return False
    if condition:
        return True
    rec.skip(name, reason)
    return False


# ----------------------------------------------------------------------------
# Binary location.
# ----------------------------------------------------------------------------


def locate_chimera() -> Optional[Path]:
    """Find the built chimera binary. Same candidate list as the bash
    locate_chimera() so existing setups keep working."""
    candidates = [
        REPO_ROOT / "build" / "chimera",
        REPO_ROOT / "build" / "chimera.exe",
        REPO_ROOT / "build" / "Release" / "chimera.exe",
        REPO_ROOT / "build" / "Release" / "chimera",
        REPO_ROOT / "build" / "Debug" / "chimera.exe",
        REPO_ROOT / "build" / "Debug" / "chimera",
    ]
    env_override = os.environ.get("CHIMERA")
    if env_override:
        candidates.insert(0, Path(env_override))
    for c in candidates:
        if c.is_file():
            return c
    return None


# ----------------------------------------------------------------------------
# Test sections. Each section is a function that takes the recorder and
# whatever context it needs (chimera path, model paths, opts).
#
# The section structure mirrors the bash file so anyone diffing the two
# during the migration can find each block by name.
# ----------------------------------------------------------------------------

# ============================================================================
# Smoke tests
# ============================================================================


def smoke_tests(rec: Recorder, chimera: Path) -> None:
    """--version + --help variants. No model files needed; runs in <1s total."""
    for label, args in [
        ("chimera --version", ["--version"]),
        ("chimera --help", ["--help"]),
        ("gen --help", ["gen", "--help"]),
        ("chat --help", ["chat", "--help"]),
        ("tokenize --help", ["tokenize", "--help"]),
        ("embed --help", ["embed", "--help"]),
        ("whisper --help", ["whisper", "--help"]),
        ("sd --help", ["sd", "--help"]),
    ]:
        with maybe(rec, label) as t:
            rc = run_silent([str(chimera), *args], timeout=15)
            if rc != 0:
                t.fail(f"exit code {rc}")

    # Every llama-server route is bound or listed in server_routes.UNBOUND.
    # Reads the pinned clone, so it catches drift right after a bump.
    upstream = REPO_ROOT / "build" / "llama.cpp" / "tools" / "server" / "server.cpp"
    label = "serve binds every llama-server route (or lists it in UNBOUND)"
    if upstream.is_file():
        import server_routes

        with maybe(rec, label) as t:
            unbound = server_routes.missing(upstream.read_text(), REPO_ROOT)
            if unbound:
                t.fail(f"unbound: {unbound}")
    else:
        rec.skip(label, f"missing {upstream}")

    # C++ unit tests, built next to chimera by `make build`. Pins the upstream
    # common_params defaults that serve inherits (tests/unit/).
    unit = chimera.parent / f"chimera_unit_tests{chimera.suffix}"
    label = "unit: serve common_params defaults"
    if unit.is_file():
        with maybe(rec, label) as t:
            r = subprocess.run([str(unit)], capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                t.fail(f"exit {r.returncode}: {r.stderr.strip()}")
    else:
        rec.skip(label, f"missing {unit} (built by `make build`)")

    # `gen` without -m must fail at CLI parse. The bash version asserted
    # "non-zero exit" without pinning the exact code; the same loose check
    # here protects against the CLI11 wiring silently accepting the call.
    # CLI11 short-circuits before backend init, so 15s is plenty.
    with maybe(rec, "gen without -m exits non-zero") as t:
        rc = run_silent([str(chimera), "gen", "-p", "hi"], timeout=15)
        if rc == TIMED_OUT:
            t.fail("timed out after 15s (expected non-zero exit)")
        elif rc == 0:
            t.fail("expected non-zero exit, got 0")

    # Structured exit codes: 2 = BadInput. Only runs when the gen model is
    # actually present — without -m the call would fail earlier (above).
    # 60s timeout: this path runs backend init before the no-prompt check
    # fires, and CI runners without real GPU access can take several
    # seconds to time out the Metal/CUDA probe before falling back to CPU.
    if GEN_MODEL.is_file():
        with maybe(rec, "gen without prompt exits 2 (BadInput)") as t:
            rc = run_silent([str(chimera), "gen", "-m", str(GEN_MODEL)], timeout=60)
            _check_rc(t, rc, want=2, timeout=60)

    # Structured exit codes: 3 = Load (model file not found). The binary
    # initializes the backend BEFORE attempting to open the model, so on
    # CI macos-metal runners (no real GPU; Metal probes time out
    # ~5-10s before CPU fallback) this needs more than the CLI-parse
    # budget. 60s is comfortably above the observed worst case.
    with maybe(rec, "gen with missing model exits 3 (Load)") as t:
        rc = run_silent(
            [str(chimera), "gen", "-m", "/no/such/model.gguf", "-p", "hi"],
            timeout=60,
        )
        _check_rc(t, rc, want=3, timeout=60)

    # --image/--video require --mmproj. This guard fires in command_prompt
    # before any model load or backend init, so it needs no real model and
    # returns quickly with BadInput (2).
    with maybe(rec, "gen --video without --mmproj exits 2 (BadInput)") as t:
        rc = run_silent(
            [str(chimera), "gen", "-m", "/no/such/model.gguf",
             "--video", "/no/such/clip.mp4", "-p", "hi"],
            timeout=60,
        )
        _check_rc(t, rc, want=2, timeout=60)

    # --load-mode (llama.cpp b10107 replaced use_mmap/use_mlock with the
    # llama_load_mode enum). CLI11's IsMember validator fires at parse time,
    # before any model load, so an unknown name must exit non-zero without
    # touching the (nonexistent) model path.
    for sub, extra in [("gen", ["-p", "hi"]), ("embed", ["-i", "hi"])]:
        with maybe(rec, f"{sub} --load-mode bogus exits non-zero (CLI11 enum)") as t:
            rc = run_silent(
                [str(chimera), sub, "-m", "/no/such/model.gguf",
                 "--load-mode", "bogus", *extra],
                timeout=30,
            )
            if rc == TIMED_OUT:
                t.fail("timed out after 30s (expected non-zero exit)")
            elif rc == 0:
                t.fail("expected non-zero exit, got 0")

    # ...and every valid name must pass the validator and reach model load,
    # which then fails with Load (3) on the missing file. "auto", "mmap+mlock"
    # and "dio" in particular are reachable ONLY through --load-mode -- there is
    # no boolean for any of them -- so this is what proves the flag is actually
    # wired through.
    for mode in ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio"):
        with maybe(rec, f"gen --load-mode {mode} reaches model load (exit 3)") as t:
            rc = run_silent(
                [str(chimera), "gen", "-m", "/no/such/model.gguf",
                 "--load-mode", mode, "-p", "hi"],
                timeout=60,
            )
            _check_rc(t, rc, want=3, timeout=60)

    # --ref-image-args is a verbatim passthrough to sd_img_gen_params_t
    # (sd master-795 folded --increase-ref-index / --no-auto-resize-ref-image
    # into it). chimera does not validate the string -- sd warns on unknown
    # keys at generation time -- so all we can assert without a model is that
    # the flag parses and the run proceeds to model load. The composition and
    # override ordering are pinned in tests/external/smoke.cpp.
    with maybe(rec, "sd --ref-image-args parses and reaches model load (exit 3)") as t:
        rc = run_silent(
            [str(chimera), "sd", "-m", "/no/such/model.gguf", "-p", "hi",
             "-o", "/no/such/dir/out.png",
             "--ref-image-args", "ref_index_mode=increase,vlm_size=512"],
            timeout=60,
        )
        _check_rc(t, rc, want=3, timeout=60)

    # --backend / --params-backend / --auto-fit are the placement surface sd
    # exposes in place of the deprecated --clip-on-cpu / --vae-on-cpu /
    # --offload-to-cpu booleans. Like --ref-image-args they are verbatim
    # passthroughs that sd validates itself, so without a model all we can
    # assert is that they parse and the run proceeds to model load. The
    # composition against the boolean flags is pinned in
    # tests/external/smoke.cpp.
    for label, extra in [
        ("--backend", ["--backend", "diffusion=cpu,te=cpu"]),
        ("--params-backend", ["--params-backend", "te=cpu"]),
        ("--auto-fit", ["--auto-fit"]),
        ("--no-auto-fit", ["--no-auto-fit"]),
        ("--disable-prefetch / --disable-segmented-compute",
         ["--disable-prefetch", "--disable-segmented-compute"]),
        ("--tokenizer", ["--tokenizer", "main=/no/such/tokenizer.json"]),
        ("--params-backend with --offload-to-cpu",
         ["--offload-to-cpu", "--params-backend", "te=cpu"]),
    ]:
        with maybe(rec, f"sd {label} parses and reaches model load (exit 3)") as t:
            rc = run_silent(
                [str(chimera), "sd", "-m", "/no/such/model.gguf", "-p", "hi",
                 "-o", "/no/such/dir/out.png", *extra],
                timeout=60,
            )
            _check_rc(t, rc, want=3, timeout=60)

    # -v drops the sd stderr filter from SD_LOG_WARN to SD_LOG_DEBUG. sd.cpp
    # hands every level to the callback and installs no printer of its own, so
    # without this the INFO/DEBUG lines that carry weight residency
    # ("total params memory size = ... (VRAM x, RAM y)") and the model_manager
    # staging/release detail are dropped -- which makes a low-VRAM OOM
    # impossible to tell apart from a placement problem. A missing model is
    # enough to discriminate: the DEBUG line below precedes the load failure.
    _V_DEBUG_LINE = "threads for model loading"
    # Warned by upstream on every load; chimera demotes it to the -v tier.
    _UPSTREAM_GGML_LINE = "Using upstream GGML:"
    for label, argv in [
        ("sd -v", ["sd", "-v"]),
        ("-v sd", ["-v", "sd"]),
    ]:
        with maybe(rec, f"{label} echoes sd INFO/DEBUG to stderr") as t:
            _rc, _out, err = run_capture(
                [str(chimera), *argv, "-m", "/no/such/model.gguf", "-p", "hi",
                 "-o", "/no/such/dir/out.png"],
                timeout=60,
            )
            if _V_DEBUG_LINE not in err:
                t.fail(f"{label}: no sd DEBUG line on stderr; got: {err!r}")
            if _UPSTREAM_GGML_LINE not in err:
                t.fail(f"{label}: -v hid the upstream-ggml notice; got: {err!r}")

    with maybe(rec, "sd without -v stays at warnings and above") as t:
        _rc, _out, err = run_capture(
            [str(chimera), "sd", "-m", "/no/such/model.gguf", "-p", "hi",
             "-o", "/no/such/dir/out.png"],
            timeout=60,
        )
        if _V_DEBUG_LINE in err:
            t.fail(f"sd leaked a DEBUG line without -v: {err!r}")
        if _UPSTREAM_GGML_LINE in err:
            t.fail(f"sd printed the upstream-ggml notice without -v: {err!r}")
        # sd's own ERROR line must still pass the filter. Match the strerror
        # text, not sd's wording, which changed at master-898. POSIX, Windows.
        if not any(s in err for s in ("No such file or directory",
                                      "cannot find the path specified")):
            t.fail(f"sd swallowed the load error: {err!r}")


# ============================================================================
# End-to-end: gen + tokenize
# ============================================================================


def e2e_gen_tests(rec: Recorder, chimera: Path) -> None:
    if not GEN_MODEL.is_file():
        rec.skip("gen Llama-3.2-1B", f"missing {GEN_MODEL}")
        rec.skip("tokenize Llama-3.2-1B", f"missing {GEN_MODEL}")
        rec.skip("gen --prompt-file - (stdin)", f"missing {GEN_MODEL}")
        rec.skip("gen --stats prints its table to stderr", f"missing {GEN_MODEL}")
        return

    with maybe(rec, "gen Llama-3.2-1B") as t, t.independent():
        rc = run_silent(
            [str(chimera), "gen", "-m", str(GEN_MODEL), "-p", "Hello", "-n", "8"],
            timeout=120,
        )
        if rc != 0:
            t.fail(f"exit code {rc}")

    with maybe(rec, "tokenize Llama-3.2-1B") as t, t.independent():
        rc = run_silent(
            [str(chimera), "tokenize", "-m", str(GEN_MODEL), "-p", "hello world"],
            timeout=30,
        )
        if rc != 0:
            t.fail(f"exit code {rc}")

    with maybe(rec, "gen --prompt-file - (stdin)") as t, t.independent():
        rc = run_silent(
            [str(chimera), "gen", "-m", str(GEN_MODEL), "-f", "-", "-n", "4"],
            timeout=60,
            stdin=b"Hi\n",
        )
        if rc != 0:
            t.fail(f"exit code {rc}")

    # rat.py and cyllama's rwt.py parse this table into their run history, so
    # pin the rows, the stream (stderr) and the token count.
    with maybe(rec, "gen --stats prints its table to stderr") as t, t.independent():
        rc, out, err = run_capture(
            [str(chimera), "gen", "-m", str(GEN_MODEL), "-p", "Hello", "-n", "8", "--stats"],
            timeout=120,
        )
        rows = dict(re.findall(r"^\s+([A-Za-z/ ]+?)\s+\|\s+([0-9.]+)", err, re.MULTILINE))
        want = {"Prompt tokens", "Generated tokens", "Prompt eval time", "Generation time",
                "Prompt tokens/second", "Generation tokens/second"}
        if rc != 0:
            t.fail(f"exit code {rc}")
        elif set(rows) != want:
            t.fail(f"stats rows {sorted(rows)}, expected {sorted(want)}")
        elif not 0 < int(rows["Generated tokens"]) <= 8:
            t.fail(f"Generated tokens = {rows['Generated tokens']}, expected 1..8")
        elif float(rows["Generation tokens/second"]) <= 0:
            t.fail("Generation tokens/second is not positive")
        elif "tokens/second" in out:
            t.fail("stats table leaked into stdout")

    # --load-mode against a REAL model. The parse-level checks in
    # smoke_tests() only prove the validator accepts each name and the run
    # reaches model load; they cannot catch a mode that loads garbage or
    # fails at runtime. Each maps to a distinct llama.cpp weight-loading path
    # (llama_load_mode, reshaped in v0.3.0: "auto" and "mmap+mlock" joined the
    # enum and MLOCK stopped implying mmap), and "dio" (direct I/O) in
    # particular is a path chimera never exercised before the flag existed.
    # ~0.5s each on a 1.2G Q8_0, so all six are cheap to cover.
    for mode in ("auto", "none", "mmap", "mlock", "mmap+mlock", "dio"):
        with maybe(rec, f"gen --load-mode {mode} generates (real model)") as t, t.independent():
            rc, out, _ = run_capture(
                [str(chimera), "gen", "-m", str(GEN_MODEL), "-p", "Hello",
                 "-n", "8", "--load-mode", mode],
                timeout=120,
            )
            if rc != 0:
                t.fail(f"exit code {rc}")
            elif not out.strip():
                t.fail(f"--load-mode {mode} loaded but produced no output")


# ============================================================================
# End-to-end: embedding + vector store + search
# ============================================================================


def e2e_embed_tests(rec: Recorder, chimera: Path) -> None:
    if EMBED_MODEL is None:
        rec.skip("embed", f"no embedding model under {MODELS}/")
        rec.skip(
            "embedding cache (bit-identical round trip)",
            f"no embedding model under {MODELS}/",
        )
        rec.skip("vector store", f"no embedding model under {MODELS}/")
        rec.skip("search --mode lexical", f"no embedding model under {MODELS}/")
        rec.skip("search --mode hybrid", f"no embedding model under {MODELS}/")
        rec.skip("search default mode is hybrid", f"no embedding model under {MODELS}/")
        rec.skip(
            "search --mode <bogus> exits with BadInput",
            f"no embedding model under {MODELS}/",
        )
        return

    embed_label = f"embed {EMBED_MODEL.name}"
    with maybe(rec, embed_label) as t:
        rc = run_silent(
            [str(chimera), "embed", "-m", str(EMBED_MODEL), "-p", "a quick brown fox"],
            timeout=60,
        )
        if rc != 0:
            t.fail(f"exit code {rc}")

    # Embedding cache: two calls with the same input must produce byte-
    # identical output. The cache flag enables read-through caching; the
    # second call should be a hit, but we can't time-assert that without
    # extra plumbing — bit-equality is the structural invariant.
    with maybe(rec, "embedding cache (bit-identical round trip)") as t:
        with (
            scratch_file(suffix=".db") as cache_db,
            scratch_file() as out1,
            scratch_file() as out2,
        ):
            cmd = [
                str(chimera),
                "embed",
                "-m",
                str(EMBED_MODEL),
                "-p",
                "cache me",
                "--cache-embeddings",
                "--cache-db",
                str(cache_db),
            ]
            with open(out1, "wb") as fh:
                p1 = subprocess.run(
                    cap_threads(cmd), stdout=fh, stderr=subprocess.DEVNULL, timeout=60
                )
            with open(out2, "wb") as fh:
                p2 = subprocess.run(
                    cap_threads(cmd), stdout=fh, stderr=subprocess.DEVNULL, timeout=60
                )
            if p1.returncode != 0 or p2.returncode != 0:
                t.fail(f"embed exit codes: {p1.returncode}, {p2.returncode}")
            elif out1.read_bytes() != out2.read_bytes():
                t.fail("cached output differs from first call")

    # Vector store smoke: create, ingest, top-1 hit on a query that should
    # unambiguously prefer the WAV passage.
    with maybe(rec, "vector store (rag_test top hit on 'audio file formats')") as t:
        with (
            scratch_file(suffix=".db") as vec_db,
            scratch_file(suffix=".txt") as vec_doc,
        ):
            vec_doc.write_text(
                "The chimera serve subcommand exposes an OpenAI-compatible HTTP server.\n\n"
                "The whisper.cpp wrapper accepts WAV audio files only in the first cut.\n\n"
                "SQLite plus sqlite-vec is embedded for RAG and persistent chat history.\n"
            )
            env = {**os.environ, "CHIMERA_DB": str(vec_db)}
            rc_c = run_silent(
                [
                    str(chimera),
                    "index",
                    "create",
                    "-n",
                    "rag_test",
                    "-e",
                    str(EMBED_MODEL),
                    "--chunk-tokens",
                    "128",
                    "--chunk-overlap",
                    "16",
                ],
                env=env,
                timeout=60,
            )
            rc_i = run_silent(
                [str(chimera), "index", "ingest", "-n", "rag_test", "-f", str(vec_doc)],
                env=env,
                timeout=60,
            )
            if rc_c != 0 or rc_i != 0:
                t.fail(f"create/ingest exit codes: {rc_c}, {rc_i}")
            else:
                rc, hit, _ = run_capture(
                    [
                        str(chimera),
                        "search",
                        "-n",
                        "rag_test",
                        "-q",
                        "audio file formats",
                        "-k",
                        "1",
                    ],
                    env=env,
                    timeout=60,
                )
                if "wav audio files" not in hit.lower():
                    t.fail(f"top hit didn't mention wav: {hit!r}")

    # The cache writes through its own connection; embedding inside the
    # ingest transaction made the second chunk fail with "database is locked".
    with maybe(rec, "index ingest --cache-embeddings, multi-chunk, twice") as t:
        with (
            scratch_file(suffix=".db") as vec_db,
            scratch_file(suffix=".txt") as vec_doc,
        ):
            vec_doc.write_text(RAG_MULTI_CHUNK_TEXT)
            env = {**os.environ, "CHIMERA_DB": str(vec_db)}
            rc_c = run_silent(
                [str(chimera), "index", "create", "-n", "cached", "-e", str(EMBED_MODEL),
                 "--chunk-tokens", "8", "--chunk-overlap", "0"],
                env=env, timeout=60,
            )
            ingest = [str(chimera), "index", "ingest", "-n", "cached", "-f", str(vec_doc),
                      "--cache-embeddings"]
            rc_1, out_1, err_1 = run_capture(ingest, env=env, timeout=120)
            rc_2, _, err_2 = run_capture(ingest, env=env, timeout=120)  # cache hits
            if rc_c != 0 or rc_1 != 0 or rc_2 != 0:
                t.fail(f"exit codes create={rc_c} ingest={rc_1},{rc_2}: {(err_1 or err_2)[-200:]!r}")
            elif "ingested 1 chunk" in out_1:
                t.fail(f"text produced one chunk; test needs several: {out_1!r}")

    # Chunker termination. `chunk_by_sentences` walks back from a packed
    # chunk to apply overlap; when the window only fits one sentence at a
    # time, that walk-back lands on the sentence the chunk started with
    # and the pack repeats forever. A 10-token window over ~6-token
    # sentences with a positive overlap is the minimal reproduction --
    # before the fix this ingest never returned and grew the DB without
    # bound, so the timeout is the assertion.
    with maybe(rec, "sentence chunker terminates when overlap can't advance") as t:
        with (
            scratch_file(suffix=".db") as tiny_db,
            scratch_file(suffix=".txt") as tiny_doc,
        ):
            tiny_doc.write_text(
                "The red fox jumped over. The lazy dog slept on. "
                "The quick bird flew off. The old cat sat down.\n"
            )
            env = {**os.environ, "CHIMERA_DB": str(tiny_db)}
            rc_c = run_silent(
                [
                    str(chimera), "index", "create", "-n", "tiny_window",
                    "-e", str(EMBED_MODEL),
                    "--chunk-tokens", "10",
                    "--chunk-overlap", "4",
                ],
                env=env,
                timeout=60,
            )
            if rc_c != 0:
                t.fail(f"index create exit code {rc_c}")
            else:
                try:
                    rc_i = run_silent(
                        [
                            str(chimera), "index", "ingest",
                            "-n", "tiny_window", "-f", str(tiny_doc),
                        ],
                        env=env,
                        timeout=60,
                    )
                except subprocess.TimeoutExpired:
                    t.fail("ingest did not terminate within 60s (chunker looped)")
                else:
                    if rc_i != 0:
                        t.fail(f"index ingest exit code {rc_i}")

    # Hybrid / lexical search: deliberately rare proper-noun-like token so
    # the lexical leg has something semantic search wouldn't surface.
    with scratch_file(suffix=".db") as hyb_db, scratch_file(suffix=".txt") as hyb_doc:
        hyb_doc.write_text(
            "Audio file formats commonly used in machine learning include WAV, "
            "FLAC, and MP3. WAV is uncompressed and preferred for training.\n\n"
            "Image file formats vary widely. PNG is lossless. JPEG is lossy "
            "and not recommended for masks.\n\n"
            "The xyzzyfrobnoc protocol is a fictitious wire format invented "
            "for this regression test. It carries no real semantic content "
            "but is keyword-unique within this corpus.\n\n"
            "Photosynthesis converts light energy into chemical energy in plants.\n"
        )
        env = {**os.environ, "CHIMERA_DB": str(hyb_db)}
        rc_c = run_silent(
            [
                str(chimera),
                "index",
                "create",
                "-n",
                "hyb_test",
                "-e",
                str(EMBED_MODEL),
                "--chunk-tokens",
                "96",
                "--chunk-overlap",
                "12",
            ],
            env=env,
            timeout=60,
        )
        rc_i = run_silent(
            [str(chimera), "index", "ingest", "-n", "hyb_test", "-f", str(hyb_doc)],
            env=env,
            timeout=60,
        )
        setup_ok = rc_c == 0 and rc_i == 0

        with maybe(rec, "search --mode lexical (BM25 hits rare token)") as t:
            if not setup_ok:
                t.fail(f"hybrid setup failed (create={rc_c}, ingest={rc_i})")
            else:
                _, lex, _ = run_capture(
                    [
                        str(chimera),
                        "search",
                        "-n",
                        "hyb_test",
                        "-q",
                        "xyzzyfrobnoc",
                        "-k",
                        "1",
                        "--mode",
                        "lexical",
                    ],
                    env=env,
                    timeout=60,
                )
                if "xyzzyfrobnoc" not in lex.lower():
                    t.fail(f"lexical leg missed token: {lex!r}")

        with maybe(rec, "search --mode hybrid (RRF merge + rare-token recall)") as t:
            if not setup_ok:
                t.fail("hybrid setup failed")
            else:
                _, hyb, _ = run_capture(
                    [
                        str(chimera),
                        "search",
                        "-n",
                        "hyb_test",
                        "-q",
                        "xyzzyfrobnoc wire format",
                        "-k",
                        "3",
                        "--mode",
                        "hybrid",
                    ],
                    env=env,
                    timeout=60,
                )
                if "rrf=" not in hyb or "xyzzyfrobnoc" not in hyb.lower():
                    t.fail(f"hybrid output missing rrf=/token: {hyb!r}")

        with maybe(rec, "search default mode is hybrid") as t:
            if not setup_ok:
                t.fail("hybrid setup failed")
            else:
                _, default, _ = run_capture(
                    [
                        str(chimera),
                        "search",
                        "-n",
                        "hyb_test",
                        "-q",
                        "xyzzyfrobnoc wire format",
                        "-k",
                        "3",
                    ],
                    env=env,
                    timeout=60,
                )
                if "rrf=" not in default:
                    t.fail(f"default-mode output missing rrf=: {default!r}")

        with maybe(rec, "search --mode <bogus> exits with BadInput") as t:
            if not setup_ok:
                t.fail("hybrid setup failed")
            else:
                # combined=True merges stderr into stdout (subprocess.STDOUT),
                # so the relevant string lives in `out`, not `err`. The CLI11
                # validation message can go to either stream depending on
                # where the parser decided to print it, so we want the union.
                rc, out, _ = run_capture(
                    [
                        str(chimera),
                        "search",
                        "-n",
                        "hyb_test",
                        "-q",
                        "anything",
                        "--mode",
                        "nonsense",
                    ],
                    env=env,
                    timeout=30,
                    combined=True,
                )
                if "invalid --mode" not in out.lower():
                    t.fail(f"validation failed (rc={rc}, output: {out!r})")


# ============================================================================
# End-to-end: whisper CLI
# ============================================================================


def e2e_whisper_cli_test(rec: Recorder, chimera: Path) -> None:
    if not WHISPER_MODEL.is_file():
        rec.skip("whisper jfk.wav", f"missing {WHISPER_MODEL}")
        return
    if not WHISPER_WAV.is_file():
        rec.skip("whisper jfk.wav", f"missing {WHISPER_WAV} (run 'make deps' to fetch)")
        return
    with maybe(rec, "whisper jfk.wav") as t, t.independent():
        rc = run_silent(
            [str(chimera), "whisper", "-m", str(WHISPER_MODEL), "-i", str(WHISPER_WAV)],
            timeout=120,
        )
        if rc != 0:
            t.fail(f"exit code {rc}")


# ============================================================================
# End-to-end: SD CLI (txt2img, img2img, plus fixture-gated --lora /
# --control-net / --photo-maker).
# ============================================================================


def e2e_sd_cli_tests(rec: Recorder, chimera: Path) -> None:
    sd_label = f"sd {SD_MODEL.name}" if SD_MODEL else "sd"
    if SD_MODEL is None:
        rec.skip(sd_label, f"no diffusion model under {MODELS}/")
        rec.skip("sd img2img round-trip", f"no diffusion model under {MODELS}/")
        # The fixture-gated tests also need an SD base model; SKIP them
        # all with the same reason so the absent-base case is uniform.
        for label in ("sd --lora", "sd --control-net", "sd --photo-maker",
                      "sd --ref-image-args reaches sd's parser"):
            rec.skip(label, f"no diffusion model under {MODELS}/")
        return

    # --ref-image-args plumbing. build_ref_image_args() is unit-tested in
    # tests/external/smoke.cpp, but that only pins string COMPOSITION -- it
    # cannot prove chimera assigns the result to sd_img_gen_params_t
    # .ref_image_args or that sd reads it. A dropped assignment would pass
    # both the unit test and the field-level static_assert. So feed sd a key
    # it does not know and assert its warning comes back: sd resolves
    # ref_image_args unconditionally on the image-gen path (before any
    # reference image is touched), so plain txt2img is enough. The key is
    # deliberately bogus -- sd warns and continues, so the run still
    # succeeds and this stays a plumbing check, not a generation check.
    with maybe(rec, "sd --ref-image-args reaches sd's parser") as t, t.independent():
        with scratch_file(suffix=".png") as out:
            rc, combined, _ = run_capture(
                [
                    str(chimera), "sd", "-m", str(SD_MODEL),
                    "-p", "a red cube", "-o", str(out),
                    "-W", "256", "-H", "256", "-s", "1",
                    "--ref-image-args", "chimera_bogus_key=1",
                ],
                timeout=300,
                combined=True,
            )
            if rc != 0:
                t.fail(f"exit code {rc}")
            elif "chimera_bogus_key" not in combined:
                t.fail(
                    "sd never saw the --ref-image-args string "
                    "(expected an 'ignoring unknown reference image arg' warning)"
                )

    # We run SD twice (txt2img + img2img round-trip) instead of reusing the
    # first image as the img2img init. Costs ~10s more than the bash version
    # but keeps the two tests independent — a failure in one no longer
    # cascades into a SKIP of the other.
    with maybe(rec, sd_label) as t, t.independent():
        with scratch_file(suffix=".png") as out:
            rc = run_silent(
                [
                    str(chimera),
                    "sd",
                    "-m",
                    str(SD_MODEL),
                    "-p",
                    "a red cube",
                    "-o",
                    str(out),
                    "-W",
                    "256",
                    "-H",
                    "256",
                    "-s",
                    "2",
                ],
                timeout=300,
            )
            if rc != 0 or not out.is_file() or out.stat().st_size == 0:
                t.fail(f"rc={rc}, size={out.stat().st_size if out.exists() else 0}")

    with maybe(rec, "sd img2img round-trip") as t, t.independent():
        with scratch_file(suffix=".png") as src, scratch_file(suffix=".png") as dst:
            rc1 = run_silent(
                [
                    str(chimera),
                    "sd",
                    "-m",
                    str(SD_MODEL),
                    "-p",
                    "a red cube",
                    "-o",
                    str(src),
                    "-W",
                    "256",
                    "-H",
                    "256",
                    "-s",
                    "2",
                ],
                timeout=300,
            )
            if rc1 != 0 or not src.is_file() or src.stat().st_size == 0:
                t.fail("could not synthesize input image for img2img")
            else:
                rc2 = run_silent(
                    [
                        str(chimera),
                        "sd",
                        "-m",
                        str(SD_MODEL),
                        "-p",
                        "a blue cube",
                        "--init-image",
                        str(src),
                        "--strength",
                        "0.6",
                        "-o",
                        str(dst),
                        "-W",
                        "256",
                        "-H",
                        "256",
                        "-s",
                        "2",
                    ],
                    timeout=300,
                )
                if rc2 != 0 or not dst.is_file() or dst.stat().st_size == 0:
                    t.fail(
                        f"img2img rc={rc2}, size={dst.stat().st_size if dst.exists() else 0}"
                    )

    # ---- Fixture-gated: --lora ----
    lora = os.environ.get("CHIMERA_TEST_LORA")
    if not lora:
        rec.skip("sd --lora", "set CHIMERA_TEST_LORA=<path/to/lora.safetensors>")
    elif not Path(lora).is_file():
        rec.fail("sd --lora", 0.0, f"CHIMERA_TEST_LORA={lora} not found")
    else:
        with maybe(rec, "sd --lora (CHIMERA_TEST_LORA fixture)") as t, t.independent():
            with scratch_file(suffix=".png") as out:
                rc = run_silent(
                    [
                        str(chimera),
                        "sd",
                        "-m",
                        str(SD_MODEL),
                        "-p",
                        "a red cube",
                        "--lora",
                        lora,
                        "-W",
                        "256",
                        "-H",
                        "256",
                        "-s",
                        "2",
                        "-o",
                        str(out),
                    ],
                    timeout=600,
                )
                if rc != 0 or out.stat().st_size == 0:
                    t.fail(f"rc={rc}")

    # ---- Fixture-gated: --control-net + --control-image ----
    cn = os.environ.get("CHIMERA_TEST_CONTROLNET")
    cn_image = os.environ.get("CHIMERA_TEST_CONTROL_IMAGE")
    if not cn and not cn_image:
        rec.skip(
            "sd --control-net",
            "set CHIMERA_TEST_CONTROLNET=<path> + CHIMERA_TEST_CONTROL_IMAGE=<path>",
        )
    elif not cn or not cn_image:
        rec.fail(
            "sd --control-net",
            0.0,
            "need BOTH CHIMERA_TEST_CONTROLNET + CHIMERA_TEST_CONTROL_IMAGE",
        )
    elif not Path(cn).is_file():
        rec.fail("sd --control-net", 0.0, f"CHIMERA_TEST_CONTROLNET={cn} not found")
    elif not Path(cn_image).is_file():
        rec.fail(
            "sd --control-net", 0.0, f"CHIMERA_TEST_CONTROL_IMAGE={cn_image} not found"
        )
    else:
        with maybe(rec, "sd --control-net (CHIMERA_TEST_CONTROLNET fixture)") as t, t.independent():
            with scratch_file(suffix=".png") as out:
                rc = run_silent(
                    [
                        str(chimera),
                        "sd",
                        "-m",
                        str(SD_MODEL),
                        "-p",
                        "a cyberpunk skyline",
                        "--control-net",
                        cn,
                        "--control-image",
                        cn_image,
                        "-W",
                        "256",
                        "-H",
                        "256",
                        "-s",
                        "2",
                        "-o",
                        str(out),
                    ],
                    timeout=600,
                )
                if rc != 0 or out.stat().st_size == 0:
                    t.fail(f"rc={rc}")

    # ---- Fixture-gated: --photo-maker + --pm-id-images-dir ----
    pm = os.environ.get("CHIMERA_TEST_PHOTOMAKER")
    pm_dir = os.environ.get("CHIMERA_TEST_PM_ID_DIR")
    if not pm and not pm_dir:
        rec.skip(
            "sd --photo-maker",
            "set CHIMERA_TEST_PHOTOMAKER=<path> + CHIMERA_TEST_PM_ID_DIR=<dir>",
        )
    elif not pm or not pm_dir:
        rec.fail(
            "sd --photo-maker",
            0.0,
            "need BOTH CHIMERA_TEST_PHOTOMAKER + CHIMERA_TEST_PM_ID_DIR",
        )
    elif not Path(pm).is_file():
        rec.fail("sd --photo-maker", 0.0, f"CHIMERA_TEST_PHOTOMAKER={pm} not found")
    elif not Path(pm_dir).is_dir():
        rec.fail("sd --photo-maker", 0.0, f"CHIMERA_TEST_PM_ID_DIR={pm_dir} not a dir")
    else:
        with maybe(rec, "sd --photo-maker (CHIMERA_TEST_PHOTOMAKER fixture)") as t, t.independent():
            with scratch_file(suffix=".png") as out:
                rc = run_silent(
                    [
                        str(chimera),
                        "sd",
                        "-m",
                        str(SD_MODEL),
                        "-p",
                        "a portrait of img",
                        "--photo-maker",
                        pm,
                        "--pm-id-images-dir",
                        pm_dir,
                        "-W",
                        "256",
                        "-H",
                        "256",
                        "-s",
                        "2",
                        "-o",
                        str(out),
                    ],
                    timeout=600,
                )
                if rc != 0 or out.stat().st_size == 0:
                    t.fail(f"rc={rc}")


# ============================================================================
# End-to-end: MTMD vision pipeline
# ============================================================================


def e2e_mtmd_test(rec: Recorder, chimera: Path) -> None:
    label = "gen --mmproj --image (vision pipeline)"
    if not (
        MTMD_TEXT_MODEL is not None and MTMD_MMPROJ.is_file() and SD_MODEL is not None
    ):
        rec.skip(label, "missing gemma model, mmproj, or sd model")
        return
    with maybe(rec, label) as t, t.independent():
        with scratch_file(suffix=".png") as img:
            rc_sd = run_silent(
                [
                    str(chimera),
                    "sd",
                    "-m",
                    str(SD_MODEL),
                    "-p",
                    "a single red apple, centered, white background",
                    "-W",
                    "512",
                    "-H",
                    "512",
                    "-s",
                    "4",
                    "-o",
                    str(img),
                ],
                timeout=300,
            )
            if rc_sd != 0 or img.stat().st_size == 0:
                t.fail("failed to synthesize input image")
                return
            rc, out, _ = run_capture(
                [
                    str(chimera),
                    "gen",
                    "-m",
                    str(MTMD_TEXT_MODEL),
                    "--mmproj",
                    str(MTMD_MMPROJ),
                    "--image",
                    str(img),
                    "-p",
                    "Describe this image briefly.",
                    "-n",
                    "32",
                ],
                timeout=300,
            )
            stripped = "".join(out.split())
            if not stripped:
                t.fail("empty output")


# ============================================================================
# End-to-end: chat (persistent KV cache + --persist round-trip)
# ============================================================================


def e2e_chat_cli_tests(rec: Recorder, chimera: Path) -> None:
    if not GEN_MODEL.is_file():
        rec.skip(
            "chat persistent KV cache (recalls 'zephyrine')", f"missing {GEN_MODEL}"
        )
        rec.skip(
            "chat --persist + --list + --search round-trip", f"missing {GEN_MODEL}"
        )
        rec.skip("chat: special-token text in user input stays literal", f"missing {GEN_MODEL}")
        return

    with maybe(rec, "chat persistent KV cache (recalls 'zephyrine')") as t, t.independent():
        # -n 64: the 1B model often pads the recall reply with preamble.
        # --temp 0: sampled runs refuse to repeat the "password" ~1 in 5.
        rc, out, _ = run_capture(
            [str(chimera), "chat", "-m", str(GEN_MODEL), "-n", "64", "--temp", "0"],
            timeout=120,
            stdin=b"my secret password is zephyrine.\nrepeat my secret password exactly.\n/exit\n",
        )
        normalized = "".join(out.split()).lower()
        if "zephyrine" not in normalized:
            t.fail(f"reply: {out!r}")

    with maybe(rec, "chat --persist + --list + --search round-trip") as t, t.independent():
        with scratch_file(suffix=".db") as chat_db:
            run_capture(
                [
                    str(chimera),
                    "chat",
                    "-m",
                    str(GEN_MODEL),
                    "--db",
                    str(chat_db),
                    "--persist",
                    "-n",
                    "4",
                    "--color",
                    "never",
                ],
                timeout=120,
                stdin=b"my secret token is xyzzy42.\n/exit\n",
            )
            _, list_out, _ = run_capture(
                [str(chimera), "chat", "--db", str(chat_db), "--list"], timeout=30
            )
            _, search_out, _ = run_capture(
                [str(chimera), "chat", "--db", str(chat_db), "--search", "xyzzy42"],
                timeout=30,
            )
            if "#1" not in list_out or "[xyzzy42]" not in search_out:
                t.fail(f"list={list_out!r} search={search_out!r}")

    with maybe(rec, "chat: special-token text in user input stays literal") as t, t.independent():
        # Parsed, "<|eot_id|>" is 1 token; literal, it is several.
        with_tok = chat_assistant_rows(chimera, GEN_MODEL, "a <|eot_id|> b", 1)
        without = chat_assistant_rows(chimera, GEN_MODEL, "a b", 1)
        n_with, n_without = with_tok[0]["tokens_in"], without[0]["tokens_in"]
        if n_with - n_without < 3:
            t.fail(f"tokens_in {n_with} vs {n_without}: special token was parsed")

    name = "chat: <think> reasoning stored apart from content"
    if not REASONING_MODEL.is_file():
        rec.skip(name, f"missing {REASONING_MODEL}")
        return
    with maybe(rec, name) as t, t.independent():
        row = chat_assistant_rows(chimera, REASONING_MODEL, "What is 2+2?", 256)[0]
        if not row["reasoning"] or "<think>" in row["content"]:
            t.fail(f"content={row['content'][:120]!r} reasoning={row['reasoning'][:80]!r}")


def chat_assistant_rows(chimera: Path, model: Path, message: str, n_predict: int) -> list:
    """Run one persisted `chat` turn and return its assistant message rows."""
    with scratch_file(suffix=".db") as chat_db:
        run_capture(
            [str(chimera), "chat", "-m", str(model), "--db", str(chat_db), "--persist",
             "-n", str(n_predict), "--temp", "0", "--color", "never"],
            timeout=180,
            stdin=message.encode() + b"\n/exit\n",
        )
        conn = sqlite3.connect(chat_db)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(
                "SELECT content, reasoning, tokens_in FROM messages WHERE role = 'assistant'")]
        finally:
            conn.close()


# ============================================================================
# End-to-end: X-Chimera-Chat-Id header (server-side persistence)
# ============================================================================


def e2e_chat_id_header_tests(rec: Recorder, chimera: Path) -> None:
    names = [
        "X-Chimera-Chat-Id new chat -> header echoed",
        "X-Chimera-Chat-Id echo -> same id reused",
        "X-Chimera-Chat-Id unknown id -> 404",
        "X-Chimera-Chat-Id malformed -> 400",
        "X-Chimera-Chat-Id DB state (1 chat, 4 messages)",
        "persist: rejected request -> 4xx, no chat row",
    ]
    if not GEN_MODEL.is_file():
        for n in names:
            rec.skip(n, f"missing {GEN_MODEL}")
        return
    if not any(rec.matches(n) for n in names):
        return

    with scratch_file(suffix=".db") as chat_db:
        try:
            with chimera_serve(
                chimera,
                ["-m", str(GEN_MODEL), "--persist-chats", "--chat-db", str(chat_db)],
            ) as srv:
                first_id: Optional[str] = None
                # Case 1: no incoming header -> server assigns + echoes a new id.
                with maybe(rec, names[0]) as t:
                    r = http_post_json(
                        f"{srv.base_url}/v1/chat/completions",
                        {
                            "model": "any",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 4,
                            "stream": False,
                        },
                        timeout=120,
                    )
                    first_id = r.headers.get("x-chimera-chat-id", "").strip()
                    if not first_id:
                        t.fail(f"no X-Chimera-Chat-Id in response headers: {r.headers}")

                # Case 2: re-send with the captured id; same id must come back.
                with maybe(rec, names[1]) as t:
                    if not first_id:
                        t.fail("no first_id from case 1")
                    else:
                        r = http_post_json(
                            f"{srv.base_url}/v1/chat/completions",
                            {
                                "model": "any",
                                "messages": [
                                    {"role": "user", "content": "hi"},
                                    {"role": "assistant", "content": "hello"},
                                    {"role": "user", "content": "again"},
                                ],
                                "max_tokens": 4,
                                "stream": False,
                            },
                            headers={"X-Chimera-Chat-Id": first_id},
                            timeout=120,
                        )
                        echo = r.headers.get("x-chimera-chat-id", "").strip()
                        if echo != first_id:
                            t.fail(f"expected {first_id}, got {echo!r}")

                # Case 3: unknown id -> 404.
                with maybe(rec, names[2]) as t:
                    r = http_post_json(
                        f"{srv.base_url}/v1/chat/completions",
                        {
                            "model": "any",
                            "messages": [{"role": "user", "content": "x"}],
                            "max_tokens": 4,
                            "stream": False,
                        },
                        headers={"X-Chimera-Chat-Id": "9999999"},
                        timeout=30,
                    )
                    if r.status != 404:
                        t.fail(f"got HTTP {r.status}")

                # Case 4: malformed id -> 400.
                with maybe(rec, names[3]) as t:
                    r = http_post_json(
                        f"{srv.base_url}/v1/chat/completions",
                        {
                            "model": "any",
                            "messages": [{"role": "user", "content": "x"}],
                            "max_tokens": 4,
                            "stream": False,
                        },
                        headers={"X-Chimera-Chat-Id": "notanint"},
                        timeout=30,
                    )
                    if r.status != 400:
                        t.fail(f"got HTTP {r.status}")

                # Case 5: no header, upstream rejects the body. The DB-state
                # check below fails if this left an empty chat row.
                def count_chats() -> int:
                    conn = sqlite3.connect(str(chat_db))
                    try:
                        return conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0]
                    finally:
                        conn.close()

                with maybe(rec, names[5]) as t:
                    before = count_chats()
                    r = http_post_json(
                        f"{srv.base_url}/v1/chat/completions",
                        {"model": "any", "messages": "not-a-list", "stream": False},
                        timeout=30,
                    )
                    if not 400 <= r.status < 500:
                        t.fail(f"got HTTP {r.status}")
                    if r.headers.get("x-chimera-chat-id"):
                        t.fail(f"chat id issued for a rejected request: {r.headers}")
                    if (after := count_chats()) != before:
                        t.fail(f"chats went {before} -> {after}")

        except RuntimeError as e:
            for n in names[:4] + names[5:]:  # interactive cases; DB state below
                rec.fail(n, 0.0, str(e))

        # DB state: 1 chat + 4 messages (2 from case 1, 2 from case 2's
        # incremental save). Cases 3+4 are negative tests that must NOT
        # have created rows; this assertion catches it.
        with maybe(rec, names[4]) as t:
            try:
                conn = sqlite3.connect(str(chat_db))
                try:
                    chats = conn.execute("SELECT COUNT(*) FROM chats").fetchone()[0]
                    messages = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[
                        0
                    ]
                finally:
                    conn.close()
            except Exception as e:
                t.fail(f"sqlite query failed: {e}")
                return
            if (chats, messages) != (1, 4):
                t.fail(f"got chats={chats}, messages={messages} (expected 1, 4)")


# ============================================================================
# End-to-end: /v1/chats* read endpoints + --public-path
# ============================================================================


def e2e_chats_endpoints_tests(rec: Recorder, chimera: Path) -> None:
    names = [
        "GET /v1/chats lists persisted chats",
        "GET /v1/chats/:id returns chat + ordered messages",
        "GET /v1/chats/search returns FTS5-highlighted hit",
        "GET /v1/chats/99999 -> 400 (not 404)",
        "GET /v1/chats/search without q -> 400",
        "GET / with --public-path serves index.html",
    ]
    if not GEN_MODEL.is_file():
        for n in names:
            rec.skip(n, f"missing {GEN_MODEL}")
        return
    if not any(rec.matches(n) for n in names):
        return

    with scratch_file(suffix=".db") as chat_db, scratch_dir("chimera-pub-") as pub_dir:
        (pub_dir / "index.html").write_text(
            "<!DOCTYPE html><html><body>chimera-pub-marker</body></html>\n"
        )
        try:
            with chimera_serve(
                chimera,
                [
                    "-m",
                    str(GEN_MODEL),
                    "--persist-chats",
                    "--chat-db",
                    str(chat_db),
                    "--public-path",
                    str(pub_dir),
                ],
            ) as srv:
                # Seed two chats. The deliberately rare token guarantees a
                # unique FTS5 hit for the search assertion below.
                for prompt in (
                    "tell me about quibblefrond",
                    "explain photosynthesis briefly",
                ):
                    http_post_json(
                        f"{srv.base_url}/v1/chat/completions",
                        {
                            "model": "any",
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 4,
                            "stream": False,
                        },
                        timeout=120,
                    )

                with maybe(rec, names[0]) as t:
                    r = http_get(f"{srv.base_url}/v1/chats")
                    try:
                        d = r.json()
                    except Exception as e:
                        t.fail(f"non-JSON response: {r.body!r} ({e})")
                        d = {}
                    if d.get("object") != "list" or len(d.get("data", [])) < 2:
                        t.fail(f"got: {r.body!r}")

                with maybe(rec, names[1]) as t:
                    r = http_get(f"{srv.base_url}/v1/chats/1")
                    try:
                        d = r.json()
                    except Exception as e:
                        t.fail(f"non-JSON: {r.body!r} ({e})")
                        d = {}
                    ms = d.get("messages", [])
                    if not (
                        d.get("id") == 1
                        and ms
                        and ms[0].get("role") == "user"
                        and "quibblefrond" in ms[0].get("content", "")
                    ):
                        t.fail(f"got: {r.body!r}")

                with maybe(rec, names[2]) as t:
                    r = http_get(f"{srv.base_url}/v1/chats/search?q=quibblefrond")
                    try:
                        d = r.json()
                    except Exception as e:
                        t.fail(f"non-JSON: {r.body!r} ({e})")
                        d = {}
                    hits = d.get("hits", [])
                    if not any(
                        "[quibblefrond]" in h.get("snippet", "").lower() for h in hits
                    ):
                        t.fail(f"got: {r.body!r}")

                with maybe(rec, names[3]) as t:
                    r = http_get(f"{srv.base_url}/v1/chats/99999")
                    if r.status != 400:
                        t.fail(f"got HTTP {r.status}")

                with maybe(rec, names[4]) as t:
                    r = http_get(f"{srv.base_url}/v1/chats/search")
                    if r.status != 400:
                        t.fail(f"got HTTP {r.status}")

                with maybe(rec, names[5]) as t:
                    r = http_get(f"{srv.base_url}/")
                    ct = r.headers.get("content-type", "")
                    if (
                        r.status != 200
                        or "text/html" not in ct
                        or "chimera-pub-marker" not in r.body
                    ):
                        t.fail(
                            f"status={r.status} content-type={ct} body={r.body[:120]!r}"
                        )

        except RuntimeError as e:
            for n in names:
                rec.fail(n, 0.0, str(e))


# ============================================================================
# End-to-end: --alias replaces the -m path as the /v1/models id.
# ============================================================================


def e2e_model_alias_tests(rec: Recorder, chimera: Path) -> None:
    name = "--alias ' qwen3 , q3,' -> /v1/models id + aliases, no model path"
    if not rec.matches(name):
        return
    if not GEN_MODEL.is_file():
        rec.skip(name, f"missing {GEN_MODEL}")
        return
    try:
        with chimera_serve(
            chimera, ["-m", str(GEN_MODEL), "--alias", " qwen3 , q3,"]
        ) as srv:
            with maybe(rec, name) as t:
                r = http_get(f"{srv.base_url}/v1/models")
                d = r.json()["data"][0]
                # Upstream stores aliases in a std::set and uses its first
                # (lexicographically smallest) element as the id.
                if sorted(d["aliases"]) != ["q3", "qwen3"] or d["id"] != "q3":
                    t.fail(f"got id={d['id']!r} aliases={d['aliases']!r}")
                if str(GEN_MODEL) in r.body:
                    t.fail(f"model path leaked: {r.body[:200]!r}")
    except RuntimeError as e:
        rec.fail(name, 0.0, str(e))


# ============================================================================
# End-to-end: /v1/vector_stores with --cache-embeddings.
# ============================================================================


def e2e_rag_serve_tests(rec: Recorder, chimera: Path) -> None:
    labels = [
        "serve rag: create collection",
        "serve rag: multi-chunk ingest with --cache-embeddings",
        "serve rag: re-ingest served from the cache",
        "serve rag: hybrid search returns hits",
        "serve rag: duplicate collection -> 400 (store BadInput, not 500)",
        "serve rag: k over CHIMERA_MAX_RAG_K -> 400",
        "serve rag: k = 2^32 + 1 and 1e300 -> 400 (no wrap, no UB cast)",
    ]
    if not any(rec.matches(n) for n in labels):
        return
    if not (GEN_MODEL.is_file() and EMBED_MODEL):
        for n in labels:
            rec.skip(n, "needs GEN_MODEL + an embed model")
        return
    with scratch_file(suffix=".db") as db:
        try:
            with chimera_serve(chimera, [
                "-m", str(GEN_MODEL),
                "--enable-rag", str(EMBED_MODEL),
                "--cache-embeddings", "--rag-db", str(db),
            ]) as srv:
                vs = f"{srv.base_url}/v1/vector_stores"
                with maybe(rec, labels[0]) as t:
                    r = http_post_json(vs, {"name": "c", "chunk_tokens": 8, "chunk_overlap": 0})
                    if r.status != 201:
                        t.fail(f"HTTP {r.status}: {r.body[:200]!r}")
                for label in labels[1:3]:
                    with maybe(rec, label) as t:
                        r = http_post_json(f"{vs}/c/files", {"text": RAG_MULTI_CHUNK_TEXT},
                                           timeout=120)
                        n = r.json().get("chunks_inserted", 0) if r.status == 200 else 0
                        if r.status != 200 or n < 2:
                            t.fail(f"HTTP {r.status}, chunks={n}: {r.body[:200]!r}")
                with maybe(rec, labels[3]) as t:
                    r = http_post_json(f"{vs}/c/search", {"query": "lambda", "k": 3})
                    if r.status != 200 or not r.json().get("data"):
                        t.fail(f"HTTP {r.status}: {r.body[:200]!r}")
                with maybe(rec, labels[4]) as t:
                    r = http_post_json(vs, {"name": "c"})
                    if r.status != 400 or "already exists" not in r.body:
                        t.fail(f"HTTP {r.status}: {r.body[:200]!r}")
                with maybe(rec, labels[5]) as t:
                    r = http_post_json(f"{vs}/c/search", {"query": "lambda", "k": 5000})
                    if r.status != 400:
                        t.fail(f"HTTP {r.status}: {r.body[:200]!r}")
                with maybe(rec, labels[6]) as t:
                    for k in (4294967297, 1e300):
                        r = http_post_json(f"{vs}/c/search", {"query": "lambda", "k": k})
                        if r.status != 400 or "out of range" not in r.body:
                            t.fail(f"k={k}: HTTP {r.status}: {r.body[:200]!r}")
        except RuntimeError as e:
            for n in labels:
                rec.fail(n, 0.0, str(e))


# ============================================================================
# End-to-end: default --cors-origins blocks browser cross-origin access.
# ============================================================================


def e2e_cors_default_tests(rec: Recorder, chimera: Path) -> None:
    evil = {"Origin": "https://evil.example"}
    # (label, method, path, headers, body, expected status)
    cases = [
        ("cors: no Origin (curl, SDKs) -> 200",
         "GET", "/v1/models", {}, None, 200),
        ("cors: same-origin request -> 200",
         "GET", "/v1/models", {"Origin": "SELF"}, None, 200),
        ("cors: foreign Origin GET -> 403",
         "GET", "/v1/models", evil, None, 403),
        ("cors: foreign Origin text/plain POST /v1/chimera/shutdown -> 403",
         "POST", "/v1/chimera/shutdown",
         {**evil, "Content-Type": "text/plain"}, b"{}", 403),
        ("cors: no-Origin cross-site fetch -> 403",
         "GET", "/v1/models", {"Sec-Fetch-Site": "cross-site"}, None, 403),
        ("cors: rebinding Host header -> 403",
         "GET", "/v1/models", {"Host": "evil.example"}, None, 403),
    ]
    alive = "cors: server still up after rejected shutdown"
    labels = [c[0] for c in cases] + [alive]
    if not any(rec.matches(n) for n in labels):
        return
    if not GEN_MODEL.is_file():
        for n in labels:
            rec.skip(n, f"missing {GEN_MODEL}")
        return
    try:
        with chimera_serve(chimera, ["-m", str(GEN_MODEL)]) as srv:
            self_origin = f"http://127.0.0.1:{srv.port}"
            for label, method, path, headers, body, want in cases:
                if not rec.matches(label):
                    continue
                with maybe(rec, label) as t:
                    h = {k: (self_origin if v == "SELF" else v) for k, v in headers.items()}
                    r = http_request(srv.base_url + path, method=method,
                                     data=body, headers=h)
                    if r.status != want:
                        t.fail(f"got HTTP {r.status}, want {want}: {r.body[:160]!r}")
                    acao = r.headers.get("access-control-allow-origin")
                    if acao and acao != self_origin:
                        t.fail(f"Access-Control-Allow-Origin: {acao!r}")
            if rec.matches(alive):
                with maybe(rec, alive) as t:
                    time.sleep(0.5)
                    if http_get(f"{srv.base_url}/health").status != 200:
                        t.fail("server stopped")
    except RuntimeError as e:
        rec.fail("cors", 0.0, str(e))


def e2e_api_key_env_tests(rec: Recorder, chimera: Path) -> None:
    labels = [
        "api key: CHIMERA_API_KEY set, no bearer -> 401",
        "api key: CHIMERA_API_KEY set, matching bearer -> 200",
    ]
    if not any(rec.matches(n) for n in labels):
        return
    if not GEN_MODEL.is_file():
        for n in labels:
            rec.skip(n, f"missing {GEN_MODEL}")
        return
    try:
        with chimera_serve(chimera, ["-m", str(GEN_MODEL)],
                           env={"CHIMERA_API_KEY": "sk-test-env"}) as srv:
            for label, headers, want in (
                (labels[0], {}, 401),
                (labels[1], {"Authorization": "Bearer sk-test-env"}, 200),
            ):
                with maybe(rec, label) as t:
                    r = http_request(f"{srv.base_url}/v1/models", headers=headers)
                    if r.status != want:
                        t.fail(f"got HTTP {r.status}, want {want}: {r.body[:160]!r}")
    except RuntimeError as e:
        for n in labels:
            rec.fail(n, 0.0, str(e))


# ============================================================================
# End-to-end: llama-server route aliases (non-/v1 spellings + 403 stubs).
# ============================================================================


def e2e_upstream_route_aliases(rec: Recorder, chimera: Path) -> None:
    msgs = {"messages": [{"role": "user", "content": "Hi"}]}
    # (label, method, path, body, check(resp, base_url) -> error or None)

    def same_as(twin: str, body: object = None, drop: tuple = ()):
        def check(r: HttpResponse, base: str) -> Optional[str]:
            t = http_get(base + twin) if body is None else http_post_json(base + twin, body)
            a, b = r.json(), t.json()
            for k in drop:
                for d in (a, b):
                    for item in d.get("data", []):
                        item.pop(k, None)
            return None if a == b else f"differs from {twin}: {r.body[:200]!r}"
        return check

    def has_key(key: str):
        def check(r: HttpResponse, base: str) -> Optional[str]:
            d = r.json()
            first = d[0] if isinstance(d, list) else d
            return None if key in first else f"no {key!r}: {r.body[:200]!r}"
        return check

    def embed_dim_as_v1():
        # Legacy shape nests one pooled vector: [{"embedding": [[...]]}].
        # Matching /v1's dimension shows both hit the dedicated model.
        def check(r: HttpResponse, base: str) -> Optional[str]:
            got = len(r.json()[0]["embedding"][0])
            t = http_post_json(base + "/v1/embeddings", {"input": "fixed input"})
            want = len(t.json()["data"][0]["embedding"])
            return None if got == want else f"dim {got} != /v1/embeddings dim {want}"
        return check

    def status(code: int):
        def check(r: HttpResponse, base: str) -> Optional[str]:
            return None if r.status == code else f"got HTTP {r.status}"
        check.code = code
        return check

    cases = [
        ("GET /models == GET /v1/models", "GET", "/models", None,
         same_as("/v1/models", drop=("created",))),
        ("POST /completion (legacy shape)", "POST", "/completion",
         {"prompt": "Hello", "n_predict": 1}, has_key("content")),
        ("POST /completions (legacy shape)", "POST", "/completions",
         {"prompt": "Hello", "n_predict": 1}, has_key("content")),
        ("POST /embedding (legacy shape, dedicated model)", "POST", "/embedding",
         {"content": "fixed input"}, embed_dim_as_v1()),
        ("POST /embeddings (legacy shape, dedicated model)", "POST", "/embeddings",
         {"content": "fixed input"}, embed_dim_as_v1()),
        ("POST /responses", "POST", "/responses",
         {"input": "Hi", "max_output_tokens": 16}, has_key("output")),
        ("POST /chat/completions/input_tokens == /v1 twin", "POST",
         "/chat/completions/input_tokens", msgs,
         same_as("/v1/chat/completions/input_tokens", msgs)),
        ("POST /responses/input_tokens == /v1 twin", "POST",
         "/responses/input_tokens", {"input": "Hi"},
         same_as("/v1/responses/input_tokens", {"input": "Hi"})),
        ("GET /tools -> 403", "GET", "/tools", None, status(403)),
        ("POST /tools -> 403", "POST", "/tools", {}, status(403)),
        ("GET /tools/tasks/events -> 403", "GET", "/tools/tasks/events", None, status(403)),
        ("POST /tools/tasks -> 403", "POST", "/tools/tasks", {}, status(403)),
        ("GET /storage/settings -> 403", "GET", "/storage/settings", None, status(403)),
        ("POST /storage/settings -> 403", "POST", "/storage/settings", {}, status(403)),
        ("GET /cors-proxy -> 403", "GET", "/cors-proxy", None, status(403)),
        ("POST /cors-proxy -> 403", "POST", "/cors-proxy", {}, status(403)),
        ("POST /v1/systemone (not a decision model) -> 501", "POST", "/v1/systemone",
         {"state": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}},
         status(501)),
        ("POST /tts (not an audio-generation model) -> 501", "POST", "/tts",
         {"input": "hello"}, status(501)),
        ("POST /tokenize malformed JSON -> 400", "POST", "/tokenize",
         b'{"content": ', status(400)),
    ]
    audio_label = "POST /audio/transcriptions routes to whisper (400 on bad response_format)"
    labels = [c[0] for c in cases] + [audio_label]
    if not any(rec.matches(n) for n in labels):
        return
    if not (GEN_MODEL.is_file() and EMBED_MODEL and WHISPER_MODEL.is_file()
            and WHISPER_WAV.is_file()):
        for n in labels:
            rec.skip(n, "needs GEN_MODEL + an embed model + whisper model + jfk.wav")
        return
    try:
        with chimera_serve(chimera, [
            "-m", str(GEN_MODEL),
            "--enable-embeddings", str(EMBED_MODEL),
            "--enable-audio", str(WHISPER_MODEL),
        ]) as srv:
            base = srv.base_url
            for label, method, path, body, check in cases:
                with maybe(rec, label) as t:
                    r = (http_get(base + path) if method == "GET"
                         else http_post_json(base + path, body, timeout=60))
                    if r.status != getattr(check, "code", 200):
                        t.fail(f"got HTTP {r.status}: {r.body[:200]!r}")
                    else:
                        err = check(r, base)
                        if err:
                            t.fail(err)
            with maybe(rec, audio_label) as t:
                r = http_post_multipart(
                    base + "/audio/transcriptions",
                    fields={"response_format": "yaml"},
                    files={"file": WHISPER_WAV},
                )
                if r.status != 400:
                    t.fail(f"expected HTTP 400, got {r.status}: {r.body[:200]!r}")
    except RuntimeError as e:
        for n in labels:
            rec.fail(n, 0.0, str(e))


# ============================================================================
# End-to-end: /slots + /lora-adapters (two server passes — one without
# --slot-save-path and one with it, mirroring the bash structure).
# ============================================================================


def e2e_slots_lora_tests(rec: Recorder, chimera: Path) -> None:
    pass1_names = [
        "GET /slots returns JSON array of slot status",
        "POST /slots/0?action=save without --slot-save-path -> 501",
        "GET /lora-adapters (no --lora) returns []",
        "POST /lora-adapters [] -> 200",
    ]
    pass2_names = [
        "POST /slots/0?action=save with --slot-save-path -> 200 + file written",
        "POST /slots/0?action=restore -> 200",
        "POST /slots/0?action=restore of an older-format file -> 400, slot still usable",
        "POST /slots/0?action=restore of a file without checkpoint appendix (0.6.0 layout) -> 200",
    ]
    if not GEN_MODEL.is_file():
        for n in pass1_names + pass2_names:
            rec.skip(n, f"missing {GEN_MODEL}")
        return

    # Pass 1: no --slot-save-path, no --lora. Verifies the routes are bound
    # and report their unloaded shapes.
    if any(rec.matches(n) for n in pass1_names):
        try:
            with chimera_serve(chimera, ["-m", str(GEN_MODEL)]) as srv:
                with maybe(rec, pass1_names[0]) as t:
                    r = http_get(f"{srv.base_url}/slots")
                    try:
                        d = r.json()
                    except Exception as e:
                        t.fail(f"non-JSON: {r.body!r} ({e})")
                        d = []
                    if not (isinstance(d, list) and d and "id" in d[0]):
                        t.fail(f"got: {r.body!r}")

                with maybe(rec, pass1_names[1]) as t:
                    r = http_post_json(
                        f"{srv.base_url}/slots/0?action=save",
                        {"filename": "x.bin"},
                        timeout=30,
                    )
                    if r.status != 501:
                        t.fail(f"got HTTP {r.status}")

                with maybe(rec, pass1_names[2]) as t:
                    r = http_get(f"{srv.base_url}/lora-adapters")
                    try:
                        d = r.json()
                    except Exception as e:
                        t.fail(f"non-JSON: {r.body!r} ({e})")
                        d = None
                    if d != []:
                        t.fail(f"got: {r.body!r}")

                with maybe(rec, pass1_names[3]) as t:
                    r = http_post_json(f"{srv.base_url}/lora-adapters", [], timeout=30)
                    if r.status != 200:
                        t.fail(f"got HTTP {r.status}")

        except RuntimeError as e:
            for n in pass1_names:
                rec.fail(n, 0.0, str(e))

    # Pass 2: real --slot-save-path. Drive a small completion so the slot
    # has KV state to serialize, then save -> restore.
    if not any(rec.matches(n) for n in pass2_names):
        return
    with scratch_dir("chimera-slot-") as slot_dir:
        try:
            with chimera_serve(
                chimera,
                [
                    "-m",
                    str(GEN_MODEL),
                    "--slot-save-path",
                    str(slot_dir),
                ],
            ) as srv:
                http_post_json(
                    f"{srv.base_url}/v1/chat/completions",
                    {
                        "model": "any",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 4,
                        "stream": False,
                    },
                    timeout=120,
                )

                with maybe(rec, pass2_names[0]) as t:
                    r = http_post_json(
                        f"{srv.base_url}/slots/0?action=save",
                        {"filename": "snap.bin"},
                        timeout=60,
                    )
                    snap = slot_dir / "snap.bin"
                    if r.status != 200 or not (
                        snap.is_file() and snap.stat().st_size > 0
                    ):
                        t.fail(f"HTTP {r.status}, file_exists={snap.is_file()}")

                with maybe(rec, pass2_names[1]) as t:
                    r = http_post_json(
                        f"{srv.base_url}/slots/0?action=restore",
                        {"filename": "snap.bin"},
                        timeout=60,
                    )
                    if r.status != 200:
                        t.fail(f"got HTTP {r.status}")

                with maybe(rec, pass2_names[2]) as t:
                    # Header is (magic u32, version u32); a file from before a
                    # LLAMA_STATE_SEQ_VERSION bump differs only in the version.
                    data = bytearray((slot_dir / "snap.bin").read_bytes())
                    version = int.from_bytes(data[4:8], "little")
                    data[4:8] = (version - 1).to_bytes(4, "little")
                    (slot_dir / "old.bin").write_bytes(bytes(data))
                    r = http_post_json(
                        f"{srv.base_url}/slots/0?action=restore",
                        {"filename": "old.bin"},
                        timeout=60,
                    )
                    if r.status != 400:
                        t.fail(f"restore: got HTTP {r.status}: {r.body[:200]!r}")
                    r = http_post_json(
                        f"{srv.base_url}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
                        timeout=120,
                    )
                    if r.status != 200:
                        t.fail(f"chat after failed restore: HTTP {r.status}")

                with maybe(rec, pass2_names[3]) as t:
                    # 0.7.0 appends optional "SCKP" checkpoint / "SDFT" draft
                    # blocks after the llama state; a dense model without a
                    # draft writes neither, which is the 0.6.0 layout.
                    data = (slot_dir / "snap.bin").read_bytes()
                    if b"SCKP" in data or b"SDFT" in data:
                        t.fail("snapshot has an appendix; not a 0.6.0 layout")
                    r = http_post_json(
                        f"{srv.base_url}/slots/0?action=restore",
                        {"filename": "snap.bin"},
                        timeout=60,
                    )
                    if r.status != 200:
                        t.fail(f"got HTTP {r.status}: {r.body[:200]!r}")

        except RuntimeError as e:
            for n in pass2_names:
                rec.fail(n, 0.0, str(e))


# ============================================================================
# End-to-end: OpenAI-shape token counting + resumable stream sessions
# ============================================================================


def e2e_stream_session_tests(rec: Recorder, chimera: Path) -> None:
    names = [
        "POST /v1/chat/completions/input_tokens -> input_tokens > 0",
        "POST /v1/responses/input_tokens -> input_tokens > 0",
        "POST /v1/streams/lookup finds a live X-Conversation-Id stream",
        "DELETE /v1/stream -> 204 and ends the X-Conversation-Id stream",
        "SIGTERM exits serve during an X-Conversation-Id stream",
    ]
    if not GEN_MODEL.is_file():
        for n in names:
            rec.skip(n, f"missing {GEN_MODEL}")
        return
    if not any(rec.matches(n) for n in names):
        return
    try:
        with chimera_serve(chimera, ["-m", str(GEN_MODEL)]) as srv:
            for name, path, body in [
                (names[0], "/v1/chat/completions/input_tokens",
                 {"messages": [{"role": "user", "content": "Hello world"}]}),
                (names[1], "/v1/responses/input_tokens", {"input": "Hello world"}),
            ]:
                with maybe(rec, name) as t:
                    r = http_post_json(f"{srv.base_url}{path}", body)
                    n_tok = r.json().get("input_tokens", 0) if r.status == 200 else 0
                    if n_tok <= 0:
                        t.fail(f"HTTP {r.status}: {r.body[:200]!r}")

            if rec.matches(names[2]) or rec.matches(names[3]):
                conv = "chimera-test-" + uuid.uuid4().hex
                c, resp = _start_conv_stream(srv.port, conv)
                try:
                    with maybe(rec, names[2]) as t:
                        r = http_post_json(
                            f"{srv.base_url}/v1/streams/lookup", {"conversation_ids": [conv]}
                        )
                        ids = [e.get("conversation_id") for e in r.json()] if r.status == 200 else []
                        if ids != [conv]:
                            t.fail(f"HTTP {r.status}: {r.body[:200]!r}")

                    with maybe(rec, names[3]) as t:
                        req = urllib.request.Request(
                            f"{srv.base_url}/v1/stream?conv_id={conv}", method="DELETE"
                        )
                        r = _do_request(req, 10)
                        t0 = time.monotonic()
                        resp.read()
                        drain = time.monotonic() - t0
                        if r.status != 204 or drain > 10:
                            t.fail(f"HTTP {r.status}, stream drained in {drain:.1f}s")
                finally:
                    c.close()

        # Before llama.cpp-stream-cancel-on-shutdown.patch, the producer kept
        # draining a terminated task loop and SIGTERM never returned.
        if rec.matches(names[4]):
            with chimera_serve(chimera, ["-m", str(GEN_MODEL)]) as srv:
                with maybe(rec, names[4]) as t:
                    c, _ = _start_conv_stream(srv.port, "chimera-test-" + uuid.uuid4().hex)
                    try:
                        srv.proc.terminate()
                        try:
                            srv.proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            t.fail("still running 10s after SIGTERM")
                    finally:
                        c.close()
    except RuntimeError as e:
        for n in names:
            rec.fail(n, 0.0, str(e))


def _start_conv_stream(port: int, conv: str):
    """Start a long streaming chat tagged with X-Conversation-Id.

    Such a request is not cancelled by client disconnect, only by DELETE
    /v1/stream. ignore_eos keeps it running (~100 s on CPU).
    """
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    c.request(
        "POST",
        "/v1/chat/completions",
        json.dumps({
            "messages": [{"role": "user", "content": "Count to 5000."}],
            "max_tokens": 4000,
            "stream": True,
            "ignore_eos": True,
        }),
        {"Content-Type": "application/json", "X-Conversation-Id": conv},
    )
    resp = c.getresponse()
    resp.read(200)  # generation has started
    return c, resp


# ============================================================================
# End-to-end: POST /v1/audio/detect-language
# ============================================================================


def e2e_detect_language_test(rec: Recorder, chimera: Path) -> None:
    label = "POST /v1/audio/detect-language (well-formed {language, duration})"
    if not (GEN_MODEL.is_file() and WHISPER_MODEL.is_file() and WHISPER_WAV.is_file()):
        rec.skip(
            label, f"needs {GEN_MODEL.name} + {WHISPER_MODEL.name} + {WHISPER_WAV.name}"
        )
        return
    if not rec.matches(label):
        return
    try:
        with chimera_serve(
            chimera, ["-m", str(GEN_MODEL), "--enable-audio", str(WHISPER_MODEL)]
        ) as srv:
            with maybe(rec, label) as t:
                r = http_post_multipart(
                    f"{srv.base_url}/v1/audio/detect-language",
                    files={"file": WHISPER_WAV},
                    timeout=60,
                )
                try:
                    d = r.json()
                except Exception as e:
                    t.fail(f"HTTP {r.status} non-JSON: {r.body!r} ({e})")
                    return
                lang = d.get("language", "")
                dur = d.get("duration", 0)
                # The .en model gives noise for non-English lang tokens, so
                # we don't assert "en" — only that the wire format is sane:
                # a 2-letter alphabetic code + positive duration.
                ok = (
                    isinstance(lang, str)
                    and len(lang) == 2
                    and lang.isalpha()
                    and isinstance(dur, (int, float))
                    and dur > 0
                )
                if not ok:
                    t.fail(f"got body: {r.body!r}")
    except RuntimeError as e:
        rec.fail(label, 0.0, str(e))


# ============================================================================
# Image-serve gating: CLI enum validators (step 5d, no serve spawn)
# ============================================================================


def e2e_image_serve_enum_validators(rec: Recorder, chimera: Path) -> None:
    # The validators fire before model load; we can use any path for -m
    # because CLI11's IsMember check kicks in first. We point at GEN_MODEL
    # (a known-good file) just so the negative result is unambiguous.
    if not GEN_MODEL.is_file():
        for label in (
            "serve --sd-rng bogus_rng exits non-zero (CLI11 enum)",
            "serve --sd-sampler-rng bogus_srng exits non-zero (CLI11 enum)",
            "serve --sd-prediction bogus_pred exits non-zero (CLI11 enum)",
            "serve --sd-lora-apply-mode bogus_lam exits non-zero (CLI11 enum)",
        ):
            rec.skip(label, f"missing {GEN_MODEL}")
        return

    for flag, val in [
        ("--sd-rng", "bogus_rng"),
        ("--sd-sampler-rng", "bogus_srng"),
        ("--sd-prediction", "bogus_pred"),
        ("--sd-lora-apply-mode", "bogus_lam"),
    ]:
        label = f"serve {flag} {val} exits non-zero (CLI11 enum)"
        with maybe(rec, label) as t:
            # Port=1 is privileged; this would fail-to-bind even if the
            # validator were silently stripped. So we use a free port to
            # make sure the only reason for non-zero exit is the enum check.
            rc = run_silent(
                [
                    str(chimera),
                    "serve",
                    "-m",
                    str(GEN_MODEL),
                    flag,
                    val,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(free_port()),
                    "--gpu-layers",
                    "0",
                ],
                timeout=10,
            )
            if rc == 0:
                t.fail("expected non-zero exit (validator absent?)")


# ============================================================================
# Image-serve gating: per-request 400s for ControlNet / PhotoMaker / LoRA
# (steps 5b, 5e, 6). One server spawn, no `--sd-control-net /
# --sd-photo-maker / --sd-lora` — every opt-in path must 400 with the
# missing-flag hint.
# ============================================================================

# 1x1 PNG used as a placeholder image where multipart fields require one
# but the test only cares about gate behavior. Base64-decoded inline so
# the test runner stays self-contained.
_TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAA"
    "C0lEQVR42mNkAAIAAAUAAeImBZsAAAAASUVORK5CYII="
)


def _tiny_png_bytes() -> bytes:
    import base64

    return base64.b64decode(_TINY_PNG_B64)


def _png_header_only(width: int, height: int) -> bytes:
    """PNG signature + IHDR declaring width x height + an empty IDAT.

    Enough for a header probe (stb's header scan stops at the first IDAT,
    and fails without one); a decoder that trusts it would allocate
    width * height * channels bytes before failing.
    """
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return (struct.pack(">I", len(data)) + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", b"")


def e2e_image_serve_gating(rec: Recorder, chimera: Path) -> None:
    names = [
        "5e pm_id_images without --sd-photo-maker -> 400 + named-flag hint",
        "5e pm_id_image_set without --sd-photo-maker -> 400 + named-flag hint",
        "5b control_image without --sd-control-net -> 400 + named-flag hint",
        "6 loras without --sd-lora -> 400 + named-flag hint",
        "6 GET /v1/images/lora-adapters (no --sd-lora) returns []",
        "steps over CHIMERA_MAX_IMAGE_STEPS -> 400",
        "hires target over CHIMERA_MAX_IMAGE_DIM -> 400",
        "hires_upscale_model (a server path) -> 400",
        # Above CHIMERA_MAX_IMAGE_DIM, below stb's own ~1 GB guard.
        "init image header declaring 8192x8192 -> 415 before decode",
    ]
    if not (GEN_MODEL.is_file() and SD_MODEL is not None):
        for n in names:
            rec.skip(n, f"needs {GEN_MODEL.name} + an SD model")
        return
    if not any(rec.matches(n) for n in names):
        return
    try:
        with chimera_serve(
            chimera,
            ["-m", str(GEN_MODEL), "--enable-image", str(SD_MODEL)],
            wait_for_sd=True,
            startup_timeout=240.0,
        ) as srv:
            base = srv.base_url

            # Each must fail before generate() takes the sd mutex.
            bounded = [
                (names[5], {"prompt": "x", "steps": 100000}, "steps"),
                (names[6], {"prompt": "x", "hires": True, "hires_width": 8192}, "hires"),
                (names[7], {"prompt": "x", "hires_upscale_model": "/etc/hosts"},
                 "hires_upscale_model"),
            ]
            for label, body, word in bounded:
                with maybe(rec, label) as t:
                    r = http_post_json(f"{base}/v1/images/generations", body, timeout=30)
                    if r.status != 400 or word not in r.body:
                        t.fail(f"HTTP {r.status}, body={r.body[:200]!r}")

            with maybe(rec, names[8]) as t:
                r = http_post_multipart(
                    f"{base}/v1/images/edits",
                    fields={"prompt": "x"},
                    files={"image": ("huge.png", _png_header_only(8192, 8192))},
                    timeout=30,
                )
                if r.status != 415 or "the limit is" not in r.body:
                    t.fail(f"HTTP {r.status}, body={r.body[:200]!r}")

            with maybe(rec, names[0]) as t:
                r = http_post_json(
                    f"{base}/v1/images/generations",
                    {
                        "prompt": "x",
                        "pm_id_images": ["AAAA"],
                    },
                    timeout=30,
                )
                if r.status != 400 or "--sd-photo-maker" not in r.body:
                    t.fail(f"HTTP {r.status}, body={r.body!r}")

            with maybe(rec, names[1]) as t:
                r = http_post_json(
                    f"{base}/v1/images/generations",
                    {
                        "prompt": "x",
                        "pm_id_image_set": "foo",
                    },
                    timeout=30,
                )
                if r.status != 400 or "--sd-photo-maker" not in r.body:
                    t.fail(f"HTTP {r.status}, body={r.body!r}")

            # ControlNet gating runs via /v1/images/edits (the natural
            # multipart endpoint). The handler decodes the init `image`
            # before calling maybe_attach_control, so we must supply a
            # valid PNG for both `image` and `control_image`.
            with maybe(rec, names[2]) as t:
                png = _tiny_png_bytes()
                r = http_post_multipart(
                    f"{base}/v1/images/edits",
                    fields={"prompt": "x"},
                    files={
                        "image": ("tiny.png", png),
                        "control_image": ("tiny.png", png),
                    },
                    timeout=60,
                )
                if r.status != 400 or "--sd-control-net" not in r.body:
                    t.fail(f"HTTP {r.status}, body={r.body!r}")

            with maybe(rec, names[3]) as t:
                r = http_post_json(
                    f"{base}/v1/images/generations",
                    {
                        "prompt": "x",
                        "loras": [{"name": "foo", "scale": 0.7}],
                    },
                    timeout=30,
                )
                if r.status != 400 or "--sd-lora" not in r.body:
                    t.fail(f"HTTP {r.status}, body={r.body!r}")

            with maybe(rec, names[4]) as t:
                r = http_get(f"{base}/v1/images/lora-adapters")
                try:
                    d = r.json()
                except Exception as e:
                    t.fail(f"non-JSON: {r.body!r} ({e})")
                    d = None
                if d != []:
                    t.fail(f"got: {r.body!r}")

    except RuntimeError as e:
        for n in names:
            rec.fail(n, 0.0, str(e))


def e2e_image_serve_aliases(rec: Recorder, chimera: Path) -> None:
    """Second server pass with two --sd-lora aliases registered. Tests the
    listing + unknown-name path. Adapter files don't have to exist — SD
    only opens them at generate() time, and these tests fire before that."""
    names = [
        "6 GET /v1/images/lora-adapters lists registered aliases (names only)",
        "6 loras unknown name -> 400 listing known aliases",
    ]
    if not (GEN_MODEL.is_file() and SD_MODEL is not None):
        for n in names:
            rec.skip(n, f"needs {GEN_MODEL.name} + an SD model")
        return
    if not any(rec.matches(n) for n in names):
        return
    try:
        with chimera_serve(
            chimera,
            [
                "-m",
                str(GEN_MODEL),
                "--enable-image",
                str(SD_MODEL),
                "--sd-lora",
                "alpha=/nonexistent/alpha.safetensors",
                "--sd-lora",
                "beta=/nonexistent/beta.safetensors",
            ],
            wait_for_sd=True,
            startup_timeout=240.0,
        ) as srv:
            base = srv.base_url

            with maybe(rec, names[0]) as t:
                r = http_get(f"{base}/v1/images/lora-adapters")
                try:
                    d = r.json()
                except Exception as e:
                    t.fail(f"non-JSON: {r.body!r} ({e})")
                    d = []
                names_present = {
                    item.get("name") for item in d if isinstance(item, dict)
                }
                has_path = any("path" in item for item in d if isinstance(item, dict))
                if names_present != {"alpha", "beta"} or has_path:
                    t.fail(f"got: {r.body!r}")

            with maybe(rec, names[1]) as t:
                r = http_post_json(
                    f"{base}/v1/images/generations",
                    {
                        "prompt": "x",
                        "loras": [{"name": "gamma", "scale": 0.5}],
                    },
                    timeout=30,
                )
                ok = (
                    r.status == 400
                    and "not registered" in r.body
                    and "alpha" in r.body
                    and "beta" in r.body
                )
                if not ok:
                    t.fail(f"HTTP {r.status}, body={r.body!r}")

    except RuntimeError as e:
        for n in names:
            rec.fail(n, 0.0, str(e))


# ============================================================================
# Image-serve success paths (fixture-gated; each spawns its own server).
# Each block fires independently so a developer with only one fixture set
# still gets that test run.
# ============================================================================


def _check_b64_image(body: str) -> bool:
    """Return True iff `body` parses as JSON {"data":[{"b64_json":"..."}]}
    with at least one ~100-byte image. Any real PNG clears that easily."""
    import base64

    try:
        d = json.loads(body)
    except Exception:
        return False
    data = d.get("data") or []
    if not data:
        return False
    b64 = (data[0] or {}).get("b64_json", "")
    if not b64:
        return False
    try:
        return len(base64.b64decode(b64)) > 100
    except Exception:
        return False


def e2e_image_serve_success_paths(rec: Recorder, chimera: Path) -> None:
    # ---- LoRA ----
    label = "serve loras success path"
    lora = os.environ.get("CHIMERA_TEST_LORA")
    if not lora:
        rec.skip(label, "set CHIMERA_TEST_LORA=<path/to/lora.safetensors>")
    elif not Path(lora).is_file():
        rec.fail(label, 0.0, f"CHIMERA_TEST_LORA={lora} not found")
    elif rec.matches(label):
        try:
            with chimera_serve(
                chimera,
                [
                    "-m",
                    str(GEN_MODEL),
                    "--enable-image",
                    str(SD_MODEL),
                    "--sd-lora",
                    f"test={lora}",
                ],
                wait_for_sd=True,
                startup_timeout=240.0,
            ) as srv:
                pass_label = (
                    "serve loras success (CHIMERA_TEST_LORA fixture, 200 + b64 image)"
                )
                with maybe(rec, pass_label) as t:
                    r = http_post_json(
                        f"{srv.base_url}/v1/images/generations",
                        {
                            "prompt": "a red cube",
                            "loras": [{"name": "test", "scale": 0.7}],
                            "size": "256x256",
                            "steps": 2,
                        },
                        timeout=600,
                    )
                    if not (r.status == 200 and _check_b64_image(r.body)):
                        t.fail(f"HTTP {r.status}, first 200 chars: {r.body[:200]!r}")
        except RuntimeError as e:
            rec.fail(label, 0.0, str(e))

    # ---- ControlNet ----
    label = "serve control_image success path"
    cn = os.environ.get("CHIMERA_TEST_CONTROLNET")
    cn_image = os.environ.get("CHIMERA_TEST_CONTROL_IMAGE")
    if not cn and not cn_image:
        rec.skip(
            label,
            "set CHIMERA_TEST_CONTROLNET=<path> + CHIMERA_TEST_CONTROL_IMAGE=<path>",
        )
    elif not cn or not cn_image:
        rec.fail(
            label, 0.0, "need BOTH CHIMERA_TEST_CONTROLNET + CHIMERA_TEST_CONTROL_IMAGE"
        )
    elif not Path(cn).is_file():
        rec.fail(label, 0.0, f"CHIMERA_TEST_CONTROLNET={cn} not found")
    elif not Path(cn_image).is_file():
        rec.fail(label, 0.0, f"CHIMERA_TEST_CONTROL_IMAGE={cn_image} not found")
    elif rec.matches(label):
        try:
            with chimera_serve(
                chimera,
                [
                    "-m",
                    str(GEN_MODEL),
                    "--enable-image",
                    str(SD_MODEL),
                    "--sd-control-net",
                    cn,
                ],
                wait_for_sd=True,
                startup_timeout=240.0,
            ) as srv:
                pass_label = "serve control_image success (CHIMERA_TEST_CONTROLNET fixture, 200 + b64 image)"
                with maybe(rec, pass_label) as t:
                    r = http_post_multipart(
                        f"{srv.base_url}/v1/images/edits",
                        fields={
                            "prompt": "a cyberpunk skyline",
                            "control_strength": "0.7",
                            "size": "256x256",
                            "steps": "2",
                        },
                        files={"image": cn_image, "control_image": cn_image},
                        timeout=600,
                    )
                    if not (r.status == 200 and _check_b64_image(r.body)):
                        t.fail(f"HTTP {r.status}, first 200 chars: {r.body[:200]!r}")
        except RuntimeError as e:
            rec.fail(label, 0.0, str(e))

    # ---- PhotoMaker ----
    label = "serve pm_id_image_set success path"
    pm = os.environ.get("CHIMERA_TEST_PHOTOMAKER")
    pm_dir = os.environ.get("CHIMERA_TEST_PM_ID_DIR")
    if not pm and not pm_dir:
        rec.skip(
            label, "set CHIMERA_TEST_PHOTOMAKER=<path> + CHIMERA_TEST_PM_ID_DIR=<dir>"
        )
    elif not pm or not pm_dir:
        rec.fail(
            label, 0.0, "need BOTH CHIMERA_TEST_PHOTOMAKER + CHIMERA_TEST_PM_ID_DIR"
        )
    elif not Path(pm).is_file():
        rec.fail(label, 0.0, f"CHIMERA_TEST_PHOTOMAKER={pm} not found")
    elif not Path(pm_dir).is_dir():
        rec.fail(label, 0.0, f"CHIMERA_TEST_PM_ID_DIR={pm_dir} not a dir")
    elif rec.matches(label):
        subdirs = sorted(p.name for p in Path(pm_dir).iterdir() if p.is_dir())
        if not subdirs:
            rec.fail(label, 0.0, "no subdirectories under CHIMERA_TEST_PM_ID_DIR")
        else:
            pm_set = subdirs[0]
            try:
                with chimera_serve(
                    chimera,
                    [
                        "-m",
                        str(GEN_MODEL),
                        "--enable-image",
                        str(SD_MODEL),
                        "--sd-photo-maker",
                        pm,
                        "--sd-pm-id-dir",
                        pm_dir,
                    ],
                    wait_for_sd=True,
                    startup_timeout=240.0,
                ) as srv:
                    pass_label = (
                        f"serve pm_id_image_set success "
                        f"(CHIMERA_TEST_PHOTOMAKER fixture, set='{pm_set}', 200 + b64 image)"
                    )
                    with maybe(rec, pass_label) as t:
                        r = http_post_json(
                            f"{srv.base_url}/v1/images/generations",
                            {
                                "prompt": "a portrait of img",
                                "pm_id_image_set": pm_set,
                                "size": "256x256",
                                "steps": 2,
                            },
                            timeout=600,
                        )
                        if not (r.status == 200 and _check_b64_image(r.body)):
                            t.fail(
                                f"HTTP {r.status}, first 200 chars: {r.body[:200]!r}"
                            )
            except RuntimeError as e:
                rec.fail(label, 0.0, str(e))


# ============================================================================
# Audio input validation — malformed WAV headers + unsupported formats
# ============================================================================


def _wav_with_declared_data_size(declared: int, payload: bytes = b"", *,
                                 rate: int = 16000, bits: int = 16) -> bytes:
    """A structurally valid RIFF/WAVE whose `data` chunk lies about its size.

    Used to prove the parser bounds `chunk_size` against what the stream
    actually holds before it allocates: `declared` near 2**32 previously
    reached `pcm_bytes.resize(declared)` straight from the wire.
    Pass `declared=len(payload)` for an honest header.
    """
    fmt = struct.pack(
        "<HHIIHH",
        1,                    # PCM
        1,                    # mono
        rate,                 # sample rate
        rate * bits // 8,     # byte rate
        bits // 8,            # block align
        bits,                 # bits per sample
    )
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", declared) + payload
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _wav_prefix(path: Path, seconds: float) -> bytes:
    """The first `seconds` of a 16-bit mono PCM WAV, as a WAV file."""
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        pcm = w.readframes(int(rate * seconds))
    return _wav_with_declared_data_size(len(pcm), pcm, rate=rate)


def e2e_audio_input_validation(rec: Recorder, chimera: Path) -> None:
    labels = [
        "POST /v1/audio/transcriptions rejects an over-declared WAV data chunk",
        "POST /v1/audio/transcriptions rejects an unknown response_format",
        "POST /v1/audio/transcriptions rejects a 1 Hz WAV header",
        "POST /v1/audio/transcriptions rejects audio over the duration cap",
        "POST /v1/audio/transcriptions segment ends stay within the audio",
    ]
    if not (GEN_MODEL.is_file() and WHISPER_MODEL.is_file() and WHISPER_WAV.is_file()):
        for label in labels:
            rec.skip(label, f"needs {GEN_MODEL.name} + {WHISPER_MODEL.name} + {WHISPER_WAV.name}")
        return
    if not any(rec.matches(label) for label in labels):
        return
    try:
        with chimera_serve(
            chimera, ["-m", str(GEN_MODEL), "--enable-audio", str(WHISPER_MODEL)]
        ) as srv:
            # A 4 GiB - 1 `data` chunk in a ~50 byte upload. The old parser
            # sized a vector from that number; the fix is a 4xx, and the
            # server staying up for the next request is half the assertion.
            with maybe(rec, labels[0]) as t:
                r = http_post_multipart(
                    f"{srv.base_url}/v1/audio/transcriptions",
                    files={"file": ("evil.wav", _wav_with_declared_data_size(0xFFFFFFFF))},
                    timeout=60,
                )
                if r.status not in (400, 413, 415):
                    t.fail(f"expected 4xx, got HTTP {r.status}: {r.body[:200]!r}")

            with maybe(rec, labels[1]) as t:
                r = http_post_multipart(
                    f"{srv.base_url}/v1/audio/transcriptions",
                    fields={"response_format": "yaml"},
                    files={"file": WHISPER_WAV},
                    timeout=120,
                )
                if r.status != 400:
                    t.fail(f"expected HTTP 400, got {r.status}: {r.body[:200]!r}")

            # 1 Hz -> 16000x resample amplification; must fail in the parser.
            with maybe(rec, labels[2]) as t:
                pcm = bytes(64 * 1024)
                r = http_post_multipart(
                    f"{srv.base_url}/v1/audio/transcriptions",
                    files={"file": ("slow.wav",
                                    _wav_with_declared_data_size(len(pcm), pcm, rate=1))},
                    timeout=60,
                )
                if r.status != 415 or "sample rate" not in r.body:
                    t.fail(f"expected 415 naming the sample rate, got {r.status}: {r.body[:200]!r}")

            # 4 h + 1 s at 1 kHz 8-bit: 14.4 MB, under the byte cap.
            with maybe(rec, labels[3]) as t:
                pcm = bytes([128]) * (4 * 3600 * 1000 + 1000)
                r = http_post_multipart(
                    f"{srv.base_url}/v1/audio/transcriptions",
                    files={"file": ("long.wav",
                                    _wav_with_declared_data_size(len(pcm), pcm, rate=1000, bits=8))},
                    timeout=120,
                )
                if r.status != 413:
                    t.fail(f"expected HTTP 413, got {r.status}: {r.body[:200]!r}")

            # With beam search, whisper.cpp v1.9.5 ended these cuts 0.1 s late.
            # Greedy decoding and the uncut clip do not trigger it.
            with maybe(rec, labels[4]) as t:
                for seconds in (2.5, 4.0):
                    r = http_post_multipart(
                        f"{srv.base_url}/v1/audio/transcriptions",
                        fields={"response_format": "verbose_json", "beam_size": "5"},
                        files={"file": ("cut.wav", _wav_prefix(WHISPER_WAV, seconds))},
                        timeout=120,
                    )
                    if r.status != 200:
                        t.fail(f"{seconds} s: HTTP {r.status}: {r.body[:200]!r}")
                        break
                    ends = [seg["end"] for seg in r.json()["segments"]]
                    if not ends or max(ends) > seconds:
                        t.fail(f"{seconds} s clip: segment ends {ends}")
                        break
    except RuntimeError as e:
        for label in labels:
            rec.fail(label, 0.0, str(e))


# ============================================================================
# Main
# ============================================================================

# Section table — the order here is the order tests run in. Keeping the
# order deterministic matters because some tests share state (e.g. all
# the GEN_MODEL-driven blocks share the gen model's warmup cost on disk
# cache).
def e2e_moe_slot_env_tests(rec: Recorder, chimera: Path) -> None:
    names = [
        "serve --cpu-moe --n-cpu-moe 2 answers a chat request",
        "serve LLAMA_ARG_SLOT_SAVE_PATH env enables slot save",
        "gen --moe-cache-mib -1 rejected",
    ]
    if not GEN_MODEL.is_file():
        for n in names:
            rec.skip(n, f"missing {GEN_MODEL}")
        return
    chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}

    if rec.matches(names[0]):
        try:
            # Dense model: the patterns match nothing, but the overrides
            # list must still reach the loader null-terminated.
            with chimera_serve(chimera, ["-m", str(GEN_MODEL), "--cpu-moe",
                                         "--n-cpu-moe", "2"]) as srv:
                with maybe(rec, names[0]) as t:
                    r = http_post_json(f"{srv.base_url}/v1/chat/completions", chat, timeout=120)
                    if r.status != 200:
                        t.fail(f"HTTP {r.status}: {r.body[:200]!r}")
        except RuntimeError as e:
            rec.fail(names[0], 0.0, str(e))

    if rec.matches(names[1]):
        with scratch_dir("chimera-slot-env-") as slot_dir:
            try:
                with chimera_serve(chimera, ["-m", str(GEN_MODEL)],
                                   env={"LLAMA_ARG_SLOT_SAVE_PATH": str(slot_dir)}) as srv:
                    with maybe(rec, names[1]) as t:
                        http_post_json(f"{srv.base_url}/v1/chat/completions", chat, timeout=120)
                        r = http_post_json(f"{srv.base_url}/slots/0?action=save",
                                           {"filename": "snap.bin"}, timeout=60)
                        if r.status != 200 or not (slot_dir / "snap.bin").is_file():
                            t.fail(f"HTTP {r.status}: {r.body[:200]!r}")
            except RuntimeError as e:
                rec.fail(names[1], 0.0, str(e))

    with maybe(rec, names[2]) as t:
        rc, _, _ = run_capture([str(chimera), "gen", "-m", str(GEN_MODEL), "-p", "x",
                                "--moe-cache-mib", "-1"], timeout=30)
        if rc == 0:
            t.fail("exit 0")


# ============================================================================
# End-to-end: native decision models on POST /v1/systemone.
# ============================================================================

SYSTEMONE_REQUEST = {
    "state": "Customer message: I was charged twice for my order last week "
             "and nobody has replied.",
    "questions": {
        "route": {
            "type": "choice",
            "instructions": "Which team should handle this?",
            "criteria": {"billing": None, "shipping": None, "technical": None},
        },
        "angry": {"type": "noul", "instructions": "Is the customer angry?"},
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this?",
            "criteria": ["can wait", "this week", "today", "right now"],
        },
    },
}


def check_systemone_answers(d: dict) -> Optional[str]:
    """Return an error string if `d` is not a well-formed answer to SYSTEMONE_REQUEST."""
    a = d.get("answers", {})
    if set(a) != {"route", "angry", "urgency"}:
        return f"answer ids: {sorted(a)}"
    route, angry, urg = a["route"], a["angry"], a["urgency"]
    p = route["probabilities"]
    if set(p) != {"billing", "shipping", "technical"} or abs(sum(p.values()) - 1) > 1e-3:
        return f"route probabilities: {p}"
    if route["choice"] != max(p, key=p.get):
        return f"route choice {route['choice']!r} is not the argmax of {p}"
    # The state is unambiguous; a wrong answer means mis-wired label tokens.
    if route["choice"] != "billing":
        return f"route choice {route['choice']!r}, expected 'billing'"
    if not 0 <= angry["noul"] <= 1:
        return f"noul out of [0, 1]: {angry['noul']}"
    if not 0 <= urg["score"] <= 3 or len(urg["legend"]) != 4:
        return f"score: {urg}"
    if abs(sum(urg["probabilities"].values()) - 1) > 1e-3:
        return f"score probabilities: {urg['probabilities']}"
    if d.get("usage", {}).get("input_tokens", 0) <= 0:
        return f"usage: {d.get('usage')}"
    return None


def e2e_decision_model_tests(rec: Recorder, chimera: Path) -> None:
    for fname in DECISION_MODELS:
        model = MODELS / fname
        names = [
            f"{fname}: /v1/models output_modalities == ['decisions']",
            f"{fname}: POST /v1/systemone choice/noul/score answers",
            f"{fname}: POST /v1/systemone unknown question type -> 400",
        ]
        if not any(rec.matches(n) for n in names):
            continue
        if not model.is_file():
            for n in names:
                rec.skip(n, f"missing {model}")
            continue
        try:
            with chimera_serve(chimera, ["-m", str(model)]) as srv:
                with maybe(rec, names[0]) as t:
                    d = http_get(f"{srv.base_url}/v1/models").json()["data"][0]
                    out = d.get("architecture", {}).get("output_modalities")
                    if out != ["decisions"]:
                        t.fail(f"got {out!r}")
                with maybe(rec, names[1]) as t:
                    r = http_post_json(f"{srv.base_url}/v1/systemone",
                                       SYSTEMONE_REQUEST, timeout=300)
                    err = (f"HTTP {r.status}: {r.body[:200]!r}" if r.status != 200
                           else check_systemone_answers(r.json()))
                    if err:
                        t.fail(err)
                with maybe(rec, names[2]) as t:
                    r = http_post_json(f"{srv.base_url}/v1/systemone", {
                        "state": "x",
                        "questions": {"q": {"type": "bogus", "instructions": "?"}},
                    })
                    if r.status != 400:
                        t.fail(f"got HTTP {r.status}: {r.body[:200]!r}")
        except RuntimeError as e:
            for n in names:
                rec.fail(n, 0.0, str(e))


# ============================================================================
# End-to-end: --embeddings-mmproj / --embeddings-pooling on the dedicated
# embedding context.
# ============================================================================


def solid_png(w: int, h: int, rgb: tuple) -> bytes:
    """Return a solid-color RGB PNG."""
    row = b"\x00" + bytes(rgb) * w
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (len(data).to_bytes(4, "big") + tag + data
                + zlib.crc32(tag + data).to_bytes(4, "big"))
    ihdr = w.to_bytes(4, "big") + h.to_bytes(4, "big") + b"\x08\x02\x00\x00\x00"
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(row * h)) + chunk(b"IEND", b""))


def e2e_embed_mmproj_tests(rec: Recorder, chimera: Path) -> None:
    flag_cases = [
        ("serve --embeddings-mmproj without --enable-embeddings exits 2 (BadInput)",
         ["--embeddings-mmproj", "x.gguf"], 2),
        ("serve --embeddings-pooling bogus exits non-zero (CLI11 enum)",
         ["--enable-embeddings", "x.gguf", "--embeddings-pooling", "bogus"], None),
    ]
    for label, extra, want in flag_cases:
        with maybe(rec, label) as t:
            rc = run_silent([str(chimera), "serve", "-m", "missing.gguf", *extra,
                             "--host", "127.0.0.1", "--port", str(free_port())],
                            timeout=10)
            if (rc != want) if want is not None else rc == 0:
                t.fail(f"exit {rc}")

    name = "serve --embeddings-mmproj: image content part changes the embedding"
    if not rec.matches(name):
        return
    vlm = os.environ.get("CHIMERA_TEST_EMBED_VLM")
    proj = os.environ.get("CHIMERA_TEST_EMBED_VLM_MMPROJ")
    if not (vlm or proj) and EMBED_VLM.is_file() and EMBED_VLM_MMPROJ.is_file():
        vlm, proj = str(EMBED_VLM), str(EMBED_VLM_MMPROJ)
    if not (vlm or proj):
        rec.skip(name, f"missing {EMBED_VLM.name} + {EMBED_VLM_MMPROJ.name}, or set "
                       "CHIMERA_TEST_EMBED_VLM=<vlm.gguf> + "
                       "CHIMERA_TEST_EMBED_VLM_MMPROJ=<mmproj.gguf>")
        return
    if not (vlm and proj and Path(vlm).is_file() and Path(proj).is_file()):
        rec.fail(name, 0.0, "CHIMERA_TEST_EMBED_VLM / _MMPROJ partially set or missing")
        return
    if not GEN_MODEL.is_file():
        rec.skip(name, f"missing {GEN_MODEL}")
        return
    img = "data:image/png;base64," + base64.b64encode(
        solid_png(32, 32, (200, 30, 30))).decode()
    text = {"type": "text", "text": "What is this: "}
    try:
        with chimera_serve(chimera, [
            "-m", str(GEN_MODEL), "--enable-embeddings", vlm,
            "--embeddings-mmproj", proj, "--embeddings-pooling", "mean",
        ]) as srv:
            with maybe(rec, name) as t:
                r = http_post_json(f"{srv.base_url}/v1/embeddings", {"input": [
                    {"content": [text, {"type": "image_url", "image_url": {"url": img}}]},
                    {"content": [text]},
                    "What is this: ",
                ]}, timeout=120)
                if r.status != 200:
                    t.fail(f"HTTP {r.status}: {r.body[:200]!r}")
                else:
                    e = [x["embedding"] for x in r.json()["data"]]
                    if e[0] == e[1]:
                        t.fail("image part did not change the embedding")
                    if e[1] != e[2]:
                        t.fail("text content part differs from the plain string")
    except RuntimeError as e:
        rec.fail(name, 0.0, str(e))


_SECTIONS = [
    ("smoke", smoke_tests),
    ("gen", e2e_gen_tests),
    ("embed", e2e_embed_tests),
    ("whisper", e2e_whisper_cli_test),
    ("sd", e2e_sd_cli_tests),
    ("mtmd", e2e_mtmd_test),
    ("chat", e2e_chat_cli_tests),
    ("chat_id_header", e2e_chat_id_header_tests),
    ("chats_endpoints", e2e_chats_endpoints_tests),
    ("slots_lora", e2e_slots_lora_tests),
    ("moe_slot_env", e2e_moe_slot_env_tests),
    ("model_alias", e2e_model_alias_tests),
    ("cors_default", e2e_cors_default_tests),
    ("api_key_env", e2e_api_key_env_tests),
    ("rag_serve", e2e_rag_serve_tests),
    ("upstream_route_aliases", e2e_upstream_route_aliases),
    ("decision_models", e2e_decision_model_tests),
    ("embed_mmproj", e2e_embed_mmproj_tests),
    ("stream_session", e2e_stream_session_tests),
    ("detect_language", e2e_detect_language_test),
    ("audio_input_validation", e2e_audio_input_validation),
    ("image_serve_enum_validators", e2e_image_serve_enum_validators),
    ("image_serve_gating", e2e_image_serve_gating),
    ("image_serve_aliases", e2e_image_serve_aliases),
    ("image_serve_success_paths", e2e_image_serve_success_paths),
]


def parse_args(argv: list) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run chimera's smoke + end-to-end test suite.",
    )
    p.add_argument(
        "--smoke", action="store_true", help="Run smoke tests only (skip end-to-end)."
    )
    p.add_argument(
        "--filter", metavar="REGEX", help="Run only tests whose name matches REGEX."
    )
    p.add_argument(
        "--exclude",
        metavar="REGEX",
        help="Skip tests whose name matches REGEX. Composes with "
        "--filter (a test must pass both: match --filter, not "
        "match --exclude).",
    )
    slow_group = p.add_mutually_exclusive_group()
    slow_group.add_argument(
        "--slow-only",
        action="store_true",
        help="Run only the heavy tests listed in "
        "SLOW_TEST_RE (the vision + SD round-trips). "
        "Convenience for `--filter <SLOW_TEST_RE>`.",
    )
    slow_group.add_argument(
        "--no-slow",
        action="store_true",
        help="Skip the heavy tests listed in SLOW_TEST_RE. "
        "Convenience for `--exclude <SLOW_TEST_RE>`.",
    )
    p.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output. Forced off if stdout isn't a TTY.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Stream chimera subprocess stdout/stderr to the terminal.",
    )
    p.add_argument(
        "--no-timing",
        action="store_true",
        help="Don't print the timing table at the end of the summary.",
    )
    p.add_argument(
        "--timings-out",
        metavar="FILE",
        help="Write per-test timings as JSON to FILE after the run "
        "completes. Schema: { schema, generated_at, "
        "chimera_binary, chimera_version, llamacpp_version, "
        "tests: [{name, status, duration_s}, ...] }. Suitable "
        "input for --timings-baseline and scripts/test_diff.py.",
    )
    p.add_argument(
        "--timings-baseline",
        metavar="FILE",
        help="Load a previously-captured timings JSON and annotate "
        "every test line with the wall-clock delta vs the "
        "baseline. Tests not present in the baseline are "
        "unmarked; tests with both abs and rel deltas above "
        "the regression threshold are highlighted in red.",
    )
    return p.parse_args(argv)


# ----------------------------------------------------------------------------
# Timings JSON I/O. The schema is kept intentionally flat — a top-level
# metadata header plus an array of records — so external tools can ingest
# it with one json.load() and no further mapping. Schema version starts
# at 1; bump and update the consumer in scripts/test_diff.py if you ever
# need to break it.

TIMINGS_SCHEMA = 1


def _query_chimera_versions(chimera: Path) -> dict:
    """Best-effort `chimera --version` parse. Returns {} if it fails for
    any reason — the timings file is still useful without it."""
    try:
        rc, out, _ = run_capture([str(chimera), "--version"], timeout=10)
    except Exception:
        return {}
    if rc != 0:
        return {}
    meta: dict = {}
    # Output is one heading line "chimera X.Y.Z" plus indented
    # "  <component>: <version>" lines. Parse loosely.
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("chimera "):
            meta["chimera_version"] = line.split(" ", 1)[1].strip()
        elif ":" in line:
            k, v = line.split(":", 1)
            k = k.strip().lower()
            v = v.strip()
            # Normalise the two we care most about; ignore the rest.
            if k in ("llama.cpp", "llamacpp"):
                meta["llamacpp_version"] = v
            elif k in ("whisper.cpp", "whispercpp"):
                meta["whispercpp_version"] = v
            elif k in ("stable-diffusion.cpp", "sdcpp"):
                meta["sdcpp_version"] = v
            elif k == "sqlite":
                meta["sqlite_version"] = v
    return meta


def write_timings_json(path: Path, chimera: Path, outcomes: list) -> None:
    import datetime

    meta = _query_chimera_versions(chimera)
    doc = {
        "schema": TIMINGS_SCHEMA,
        "generated_at": datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "chimera_binary": str(chimera),
        **meta,
        "tests": [
            {"name": o.name, "status": o.status, "duration_s": round(o.duration, 3)}
            for o in outcomes
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"timings written to {path}")


def load_timings_baseline(path: Path) -> dict:
    """Return { test_name -> duration_s } from a timings JSON, ignoring
    SKIP and FAIL rows (a baseline of "skipped because fixture missing"
    is a useless reference). Raises FileNotFoundError / ValueError to
    let main() surface a clean error."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "tests" not in doc:
        raise ValueError(f"{path}: not a timings-JSON document")
    schema = doc.get("schema")
    if schema not in (TIMINGS_SCHEMA, None):
        # Forward-compat: tolerate unknown but mention it.
        print(
            f"warning: {path}: schema={schema}, expected {TIMINGS_SCHEMA}",
            file=sys.stderr,
        )
    out = {}
    for row in doc.get("tests", []):
        if row.get("status") != Status.PASS:
            continue
        name = row.get("name")
        dur = row.get("duration_s")
        if isinstance(name, str) and isinstance(dur, (int, float)):
            out[name] = float(dur)
    return out


def main(argv: list) -> int:
    args = parse_args(argv)

    global _color_enabled, _verbose
    _color_enabled = (
        not args.no_color and sys.stdout.isatty() and not os.environ.get("NO_COLOR")
    )
    _verbose = args.verbose

    chimera = locate_chimera()
    if chimera is None:
        print(
            f"FAIL: chimera binary not found under {REPO_ROOT}/build/", file=sys.stderr
        )
        print(
            "      searched: build/chimera, build/chimera.exe, "
            "build/{Release,Debug}/chimera[.exe]",
            file=sys.stderr,
        )
        print("      (run 'make build' first, or set CHIMERA=...)", file=sys.stderr)
        return 1

    name_filter: Optional[re.Pattern] = None
    if args.filter:
        try:
            name_filter = re.compile(args.filter)
        except re.error as e:
            print(f"FAIL: invalid --filter regex: {e}", file=sys.stderr)
            return 1
    if args.slow_only:
        # --slow-only narrows the active filter; if the user also passed
        # --filter the intersection is what runs (a test must match both).
        if name_filter is None:
            name_filter = SLOW_TEST_RE
        else:
            name_filter = re.compile(
                f"(?=.*(?:{name_filter.pattern}))(?=.*(?:{SLOW_TEST_RE.pattern}))"
            )

    name_exclude: Optional[re.Pattern] = None
    if args.exclude:
        try:
            name_exclude = re.compile(args.exclude)
        except re.error as e:
            print(f"FAIL: invalid --exclude regex: {e}", file=sys.stderr)
            return 1
    if args.no_slow:
        # Union with any user-supplied --exclude so both take effect.
        if name_exclude is None:
            name_exclude = SLOW_TEST_RE
        else:
            name_exclude = re.compile(
                f"(?:{name_exclude.pattern})|(?:{SLOW_TEST_RE.pattern})"
            )

    baseline: Optional[dict] = None
    if args.timings_baseline:
        try:
            baseline = load_timings_baseline(Path(args.timings_baseline))
            print(f"baseline: {len(baseline)} test(s) from {args.timings_baseline}")
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
            print(
                f"FAIL: --timings-baseline {args.timings_baseline}: {e}",
                file=sys.stderr,
            )
            return 1

    rec = Recorder(
        name_filter=name_filter, name_exclude=name_exclude, baseline=baseline
    )

    print("== smoke ==")
    _SECTIONS[0][1](rec, chimera)

    if not args.smoke:
        print()
        print("== end-to-end ==")
        for _, fn in _SECTIONS[1:]:
            fn(rec, chimera)

    failed = rec.summary(show_timing=not args.no_timing)

    if args.timings_out:
        try:
            write_timings_json(Path(args.timings_out), chimera, rec.outcomes)
        except OSError as e:
            print(f"warning: failed to write timings JSON: {e}", file=sys.stderr)

    return 1 if failed > 0 else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
