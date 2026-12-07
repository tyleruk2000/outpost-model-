"""The do-it checks of "How a model learns", one test each."""

import json
from dataclasses import replace

from modellab.courses import checks
from modellab.fine_tuning import NATIVE_MARKER
from modellab.model_tree import build
from modellab.training.runs import RunInfo

TESTED_CHECKS = {"datasets_ready", "fine_tune_finished", "model_tree_ready", "scratch_runs_finished"}


def run_check(lab, name, params=None):
    return checks.CHECKS[name].run(lab.app.state, checks.CHECKS[name].validate(params or {}))


def test_check_datasets_ready(lab):
    from test_courses import make_dataset

    result = run_check(lab, "datasets_ready", {"min_count": 2})
    assert result["passed"] is False and "0 finished datasets" in result["says"]
    make_dataset(lab)
    assert "1 finished dataset;" in run_check(lab, "datasets_ready", {"min_count": 2})["says"]
    make_dataset(lab)
    assert run_check(lab, "datasets_ready", {"min_count": 2})["passed"] is True


def test_check_fine_tune_finished(lab, monkeypatch):
    plain = RunInfo(id="aaaaaaaaaaaa", kind="gpt", config={}, status="finished", step=500, total_steps=500, error=None,
                    created_at="2026-12-06T10:00:00+00:00", checkpoints=[500])
    tuned = replace(plain, id="bbbbbbbbbbbb", config={NATIVE_MARKER: {"version": 1}}, status="running", step=10, total_steps=50)
    listed = [plain]
    monkeypatch.setattr(lab.app.state.worker.store, "list", lambda read_only=False: listed)
    assert run_check(lab, "fine_tune_finished")["says"] == "The lab holds no fine-tune yet."
    listed = [tuned, plain]
    busy = run_check(lab, "fine_tune_finished")
    assert busy["passed"] is False and "still running, at update 10" in busy["says"]
    listed = [replace(tuned, status="finished", step=50), plain]
    done = run_check(lab, "fine_tune_finished", {"min_steps": 25})
    assert done["passed"] is True and done["found"]["id"] == "bbbbbbbbbbbb"
    assert run_check(lab, "fine_tune_finished", {"min_steps": 51})["passed"] is False


def test_check_scratch_runs_finished(lab, monkeypatch):
    # The two runs course 2 compares: finished, trained from scratch, each with a saved step.
    old = RunInfo(id="aaaaaaaaaaaa", kind="gpt", config={}, status="finished", step=24, total_steps=24, error=None,
                  created_at="2026-12-06T10:00:00+00:00", checkpoints=[0, 24], steps_available=[0, 24])
    listed = [old]
    monkeypatch.setattr(lab.app.state.worker.store, "list", lambda read_only=False: listed)
    one = run_check(lab, "scratch_runs_finished", {"min_count": 2})
    assert one == {"passed": False, "found": None, "says": "The lab holds one finished run trained from scratch; this step asks for 2."}
    # A fine-tune, a run still training and a run with no saved step left do not count.
    listed = [replace(old, id="bbbbbbbbbbbb", config={NATIVE_MARKER: {"version": 1}}), replace(old, id="cccccccccccc", status="running"),
              replace(old, id="dddddddddddd", checkpoints=[], steps_available=[]), old]
    assert run_check(lab, "scratch_runs_finished", {"min_count": 2})["passed"] is False
    listed = [replace(old, id="eeeeeeeeeeee", step=200, total_steps=200), *listed]
    two = run_check(lab, "scratch_runs_finished", {"min_count": 2})
    assert two["passed"] is True and two["found"] == {"kind": "run", "id": "eeeeeeeeeeee", "step": 200}
    assert two["says"] == "Found 2 finished runs trained from scratch; the newest has 200 updates."


def test_check_model_tree_ready(lab):
    assert run_check(lab, "model_tree_ready")["passed"] is False
    folder = lab.data_dir / build.FOLDER / "0123456789abcdef0123456789abcdef"
    folder.mkdir(parents=True)
    (folder / "tree.json").write_text(json.dumps({"id": folder.name, "made_at": "2026-12-06T10:00:00+00:00", "fine_tune_run": "bbbbbbbbbbbb",
                                                  "private": False, "dataset": "Notes", "recipe": {"rank": 4}}))
    result = run_check(lab, "model_tree_ready")
    assert result["passed"] is True and "rank 4" in result["says"] and result["found"]["id"] == folder.name
