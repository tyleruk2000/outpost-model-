"""The web fixture for a training run's loop drawn as a flow (lab-e5i phase 7), made by the lab's own server code.

Every run in `web/src/features/runs/trainingFlowFixture.json` is trained here through the real
routes on the built-in sample with a tiny GPT, and read back through the routes the run page
reads (`/api/runs/{id}`, `/metrics`, `/phases`):

- `finished`: phase timing on, the starting weights saved, evaluations, checkpoints and
  snapshots at their intervals.
- `untimed`: the same with phase timing off (the default), so the loop has no phase times.
- `running`, `paused`, `stopped`: one longer run read while it trained, after Pause, and after
  Stop (which saves a checkpoint at the step it stopped).
- `failed`: a run whose eighth batch cannot be read (the test makes `get_batch` raise an
  `OSError` then, standing for a token file that went away), so the run fails there.

Each read is cut to the fields the flow reads; the per-step rows keep their step and loss.
Times are from the machine that made it, so the drift test compares shapes, not times.

Without `MODELLAB_WRITE_TRAINING_FLOW_FIXTURE=1` the runs are trained again and their shape is
compared with the saved file. With it the file is written again:

    cd server && MODELLAB_WRITE_TRAINING_FLOW_FIXTURE=1 uv run --offline pytest tests/test_training_flow_fixture.py -q
"""

import json
import os
from pathlib import Path

from test_runs_api import get_run, sample_config, start, wait_for, wait_for_status

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "runs" / "trainingFlowFixture.json"
ABOUT = ("Made by the lab's own server code (server/tests/test_training_flow_fixture.py): tiny GPT runs on the built-in "
         "sample trained through the real routes and read back as the run page reads them, cut to the fields the flow "
         "reads. Times are from the machine that made it. Remake it with MODELLAB_WRITE_TRAINING_FLOW_FIXTURE=1.")
CONFIG_KEPT = ("steps", "eval_interval", "checkpoint_interval", "snapshot_interval", "measure_phases", "save_initial",
               "learning_rate", "grad_clip")
SMALL = {"n_layer": 1, "n_head": 2, "n_embd": 16, "block_size": 16, "batch_size": 4, "warmup_steps": 0}


def _read(lab, run_id: str) -> dict:
    run = get_run(lab.client, run_id)
    metrics = lab.client.get(f"/api/runs/{run_id}/metrics").json()
    phases = lab.client.get(f"/api/runs/{run_id}/phases").json()
    return {
        "run": {"id": run["id"], "kind": run["kind"], "status": run["status"], "step": run["step"],
                "total_steps": run["total_steps"], "error": run["error"], "checkpoints": run["checkpoints"],
                "snapshots": run.get("snapshots", []), "config": {key: run["config"].get(key) for key in CONFIG_KEPT}},
        "steps": [{"step": row["step"], "loss": row["loss"]} for row in metrics["steps"]],
        "evals": [{"step": row["step"], "train_loss": row["train_loss"], "val_loss": row["val_loss"]} for row in metrics["evals"]],
        "saved": metrics.get("saved"),
        "phases": [{key: row[key] for key in ("start_step", "step", "steps", "seconds", "elapsed_s")} for row in phases],
    }


def _make(lab, monkeypatch) -> dict:
    timed = sample_config(lab, **SMALL, steps=24, eval_interval=10, checkpoint_interval=12, snapshot_interval=5,
                          measure_phases=True, save_initial=True)
    runs = {}
    run_id = start(lab, timed)["id"]
    wait_for_status(lab.client, run_id, "finished", "failed")
    runs["finished"] = _read(lab, run_id)
    run_id = start(lab, {**timed, "measure_phases": False, "save_initial": False})["id"]
    wait_for_status(lab.client, run_id, "finished", "failed")
    runs["untimed"] = _read(lab, run_id)

    # One long run, read while it trains, then paused, then stopped.
    run_id = start(lab, {**timed, "steps": 100_000, "snapshot_interval": 0, "checkpoint_interval": 50_000})["id"]
    wait_for(lambda: get_run(lab.client, run_id)["step"] >= 12, timeout=120)
    runs["running"] = _read(lab, run_id)
    assert lab.client.post(f"/api/runs/{run_id}/pause").status_code == 200
    wait_for_status(lab.client, run_id, "paused")
    runs["paused"] = _read(lab, run_id)
    assert lab.client.post(f"/api/runs/{run_id}/stop").status_code == 200
    wait_for_status(lab.client, run_id, "stopped", "finished", "failed")
    runs["stopped"] = _read(lab, run_id)

    from modellab.training import loop
    real = loop.get_batch
    calls = []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 8:
            raise OSError("the token file went away")
        return real(*args, **kwargs)

    monkeypatch.setattr(loop, "get_batch", failing)
    run_id = start(lab, {**timed, "steps": 24, "save_initial": False})["id"]
    wait_for_status(lab.client, run_id, "finished", "failed")
    runs["failed"] = _read(lab, run_id)
    return {"about": ABOUT, "runs": runs}


def _shape(read: dict) -> dict:
    """What the drift check compares: what the flow draws, without times, losses or the steps a live read caught."""
    run = read["run"]
    return {"status": run["status"], "error": None if run["error"] is None else run["error"]["code"],
            "config": run["config"], "has_steps": bool(read["steps"]), "has_evals": bool(read["evals"]),
            "saved": sorted(read["saved"]) if read["saved"] else None, "timed": bool(read["phases"]),
            "phase_keys": sorted(read["phases"][0]["seconds"]) if read["phases"] else None}


def test_the_web_fixture_is_made_by_the_server(lab, monkeypatch):
    made = _make(lab, monkeypatch)
    runs = made["runs"]
    finished = runs["finished"]
    assert finished["run"]["status"] == "finished" and finished["run"]["step"] == 24
    assert [row["step"] for row in finished["evals"]] == [10, 20, 24]
    assert finished["run"]["checkpoints"] == [0, 12, 24] and finished["run"]["snapshots"] == [5, 10, 15, 20]
    assert sum(row["steps"] for row in finished["phases"]) == 24
    assert runs["untimed"]["phases"] == [] and runs["untimed"]["run"]["config"]["measure_phases"] is False
    assert runs["running"]["run"]["status"] == "running" and runs["running"]["steps"]
    assert runs["paused"]["run"]["status"] == "paused"
    stopped = runs["stopped"]["run"]
    assert stopped["status"] == "stopped" and stopped["checkpoints"][-1] == stopped["step"]
    failed = runs["failed"]["run"]
    assert failed["status"] == "failed" and failed["step"] == 7 and "the token file went away" in failed["error"]["message"]
    if os.environ.get("MODELLAB_WRITE_TRAINING_FLOW_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT
    assert set(saved["runs"]) == set(runs)
    for name, read in runs.items():
        assert set(saved["runs"][name]) == set(read), name
        assert _shape(saved["runs"][name]) == _shape(read), name
    assert saved["runs"]["finished"]["run"]["checkpoints"] == finished["run"]["checkpoints"]
    assert [row["step"] for row in saved["runs"]["finished"]["evals"]] == [10, 20, 24]
