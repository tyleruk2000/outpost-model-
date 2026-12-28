"""The web fixture for "Swap one activation" (lab-asr.5 phase 2), made by the lab's own server code.

Every reply in `web/src/features/interventions/interventionsFixture.json` is made here
through the real routes, on a small GPT trained in the tests (two layers, two heads, 32
wide, a character tokeniser, 240 updates on the tests' authored text): the overview, a
usable pair's check and a refused one's, the corrupted-prompt search, the job while it
runs (held inside its first batch by an injected slow step) and when its map is ready,
the saved map, the list of saved maps, Storage's catalogue of them, a stopped job, and the
reply for a job a restart forgot. No figure in it is about a real model.

Without `MODELLAB_WRITE_INTERVENTIONS_FIXTURE=1` everything is made again and compared with
the saved file: the same facts (states, checks and their outcomes, the maps' shapes,
counts) and the same field names everywhere the screen reads. Values are not compared:
the margins come from training on the machine that ran the test, and timings are
measurements. With it the file is written:

    cd server && MODELLAB_WRITE_INTERVENTIONS_FIXTURE=1 uv run --offline pytest tests/test_interventions_fixture.py -q -n0
"""

import json
import os
import socket
from pathlib import Path

import pytest

from conftest import running_lab, wait_until
from test_edge_fixture import names
from test_interventions_job import CLEAN, CORRUPTED, FINAL
from test_interventions_routes import Gate, release_gates  # noqa: F401 (the autouse fixture)
from test_model_prompt_forward import pin
from test_model_targets import make_run

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "interventions" / "interventionsFixture.json"
PREFIX = "/api/interventions"
ABOUT = ("Made by the lab's own server code (server/tests/test_interventions_fixture.py) through its real routes, "
         "on a GPT trained in the tests: 2 layers, 2 heads, 32 wide, a character tokeniser, 240 updates on the "
         "tests' authored text, CPU. The pair is “ab cab a” and “ab cab c”. Every margin, share and time is what "
         "the code computed on the machine that made this file, under whatever else it was doing; none is a figure "
         "about a real model. Remake it with MODELLAB_WRITE_INTERVENTIONS_FIXTURE=1.")


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the interventions fixture tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _make(lab, run: str) -> dict:
    client = lab.client
    exact = pin(lab.data_dir, run, FINAL)
    pair = {"run_id": run, "step": FINAL, "expected_revision": exact["expected_revision"], "clean": CLEAN,
            "corrupted": CORRUPTED}
    out = {"about": ABOUT, "real_model": False}
    out["overview_empty"] = client.get(f"{PREFIX}/overview").json()
    out["check"] = client.post(f"{PREFIX}/check", json=pair).json()
    out["check_refused"] = client.post(f"{PREFIX}/check", json={**pair, "corrupted": CLEAN + "a"}).json()
    out["suggest"] = client.post(f"{PREFIX}/suggest", json={key: value for key, value in pair.items()
                                                            if key != "corrupted"}).json()
    with pytest.MonkeyPatch.context() as slow:
        gate = Gate(slow)
        ticket = client.post(f"{PREFIX}/start", json=pair).json()["ticket"]
        assert gate.entered.wait(60)
        out["job_running"] = client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
        out["job_busy"] = client.post(f"{PREFIX}/start", json=pair).json()
        gate.release.set()
        lab.app.state.interventions.wait(120)

    def settled():
        status = client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
        return status if status["state"] not in ("running", "stopping") else None
    out["job_ready"] = wait_until(settled, 120)
    out["saved"] = client.post(f"{PREFIX}/save", json={"ticket": ticket}).json()
    out["job_saved"] = client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
    out["job_saved"].pop("result", None)  # the same map as job_ready's
    out["records"] = client.get(f"{PREFIX}/records").json()
    out["record"] = client.get(f"{PREFIX}/records/{out['saved']['id']}").json()
    out["storage"] = client.get("/api/deletions/intervention-map").json()
    out["overview_kept"] = client.get(f"{PREFIX}/overview").json()

    with pytest.MonkeyPatch.context() as slow:
        gate = Gate(slow)
        stopped = client.post(f"{PREFIX}/start", json=pair).json()["ticket"]
        assert gate.entered.wait(60)
        out["job_stopping"] = client.post(f"{PREFIX}/cancel", json={"ticket": stopped}).json()
        gate.release.set()
        lab.app.state.interventions.wait(120)
    out["job_stopped"] = wait_until(lambda: (lambda s: s if s["state"] == "stopped" else None)(
        client.post(f"{PREFIX}/status", json={"ticket": stopped}).json()), 120)
    out["job_not_found"] = client.post(f"{PREFIX}/status", json={"ticket": "x" * 32}).json()
    for key in ("job_running", "job_ready", "job_saved", "job_stopping", "job_stopped"):
        out[key]["ticket"] = "fixture-ticket-" + key  # a capability, not to be kept in a file
    return out


def _checks(reply: dict) -> list:
    return [(check["name"], check["outcome"]) for check in reply["checks"]]


def facts(made: dict) -> dict:
    """What must be the same on any machine: states, checks, the maps' shapes and the counts."""
    result = made["job_ready"]["result"]
    maps = result["maps"]
    return {
        "check": (made["check"]["usable"], _checks(made["check"]), made["check"]["plan"]["runs"]),
        "check_refused": (made["check_refused"]["usable"], _checks(made["check_refused"])),
        "suggest": made["suggest"]["suggestion"]["candidates"],
        "states": [made[key]["state"] for key in ("job_running", "job_ready", "job_saved", "job_stopping",
                                                  "job_stopped")],
        "busy": made["job_busy"]["error"]["code"],
        "map_shapes": {name: (len(maps[name]["rows"]), len(maps[name]["columns"])) for name in
                       ("resid", "outputs", "heads")} | {"head_by_position": len(maps["head_by_position"])},
        "progress": (made["job_ready"]["done"], made["job_ready"]["total"]),
        "reverse": len(result["reverse"]), "ablations": len(result["ablations"]),
        "records": len(made["records"]["maps"]), "storage": len(made["storage"]),
        "kept": made["overview_kept"]["kept"]["maps"], "not_found": made["job_not_found"]["error"]["code"],
    }


def fields(made: dict) -> dict:
    """The field names the screen reads."""
    return {key: names(value) for key, value in made.items() if key not in ("about", "real_model")}


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Trained before the test refuses connections: the training worker talks to the lab over a local socket."""
    folder = tmp_path_factory.mktemp("interventions-fixture")
    with running_lab(folder) as lab:
        run, *_ = make_run(lab, config={
            "n_layer": 2, "n_head": 2, "n_embd": 32, "batch_size": 8, "steps": FINAL, "learning_rate": 1e-2,
            "checkpoint_interval": FINAL, "snapshot_interval": 0, "eval_interval": FINAL,
        })
    return folder, run


def test_the_web_fixture_is_made_by_the_server_through_its_routes(trained):
    folder, run = trained
    with running_lab(folder) as lab:
        made = _make(lab, run)
    found = facts(made)
    assert found["check"][0] is True and found["states"] == ["running", "ready", "saved", "stopping", "stopped"]
    assert found["busy"] == "intervention_busy" and found["not_found"] == "intervention_job_not_found"
    assert found["records"] == found["storage"] == found["kept"] == 1
    assert made["record"]["maps"] == made["job_ready"]["result"]["maps"]
    if os.environ.get("MODELLAB_WRITE_INTERVENTIONS_FIXTURE") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    assert facts(saved) == found
    assert fields(saved) == fields(made)
