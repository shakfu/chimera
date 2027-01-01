"""Tests for how scripts/test.py treats tests that --filter leaves out."""

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("chimera_runner", ROOT / "scripts" / "test.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


def recorder(pattern: str) -> "runner.Recorder":
    return runner.Recorder(name_filter=re.compile(pattern))


def test_filtered_independent_body_does_not_run():
    rec, ran = recorder("other"), []
    with runner.maybe(rec, "name") as t, t.independent():
        ran.append(1)
    assert ran == [] and rec.outcomes == []


def test_filtered_body_others_depend_on_still_runs():
    rec, ran = recorder("other"), []
    with runner.maybe(rec, "name"):
        ran.append(1)
    assert ran == [1] and rec.outcomes == []


def test_selected_independent_body_runs_and_records():
    rec, ran = recorder("name"), []
    with runner.maybe(rec, "name") as t, t.independent():
        ran.append(1)
    with runner.maybe(rec, "name raises") as t, t.independent():
        raise ValueError("boom")
    with runner.maybe(rec, "name fails") as t, t.independent():
        t.fail("bad")
    assert ran == [1]
    assert [o.status for o in rec.outcomes] == [
        runner.Status.PASS, runner.Status.FAIL, runner.Status.FAIL]
