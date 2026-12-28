"""The web fixtures for section 8 of "Swap one activation" (the copying task, lab-asr.5 phase 4),
made by the lab's own server code through its real routes.

`copyingFixture.json` is made on the barely trained copying run (`conftest.COPYING_CONFIG`):
the dataset reply, the copying reply for that run and for a run not trained on the copying
text, the average while it runs (held inside its first patched run by an injected slow step),
stopped, and ready, where too few written pairs pass for an average to be drawn.

`copyingTrainedFixture.json` holds a ready average on a run that learned to copy, and a ready map
of the pair "Check a pair the lab writes" fills in, with the probe beside it (section 6): the Tiny
preset trained through Train with the lesson's suggestion (2,000 updates at a learning rate of
0.001) on the fixed form, seed 0, which takes minutes,
so that writer and its comparison are `-m slow`.

As for `test_interventions_fixture.py`, without `MODELLAB_WRITE_INTERVENTIONS_FIXTURE=1` each
is made again and compared with the saved file by facts and field names, not values:

    cd server && MODELLAB_WRITE_INTERVENTIONS_FIXTURE=1 uv run --offline pytest tests/test_interventions_copying_fixture.py -q -n0 -m "slow or not slow"
"""

import json
import os
import socket
import threading
from pathlib import Path
from shutil import copytree

import pytest

from conftest import copying_run, running_lab, wait_until
from modellab.interventions import copying, job
from test_edge_fixture import names
from test_interventions_copying_job import saved

REPO = Path(__file__).resolve().parents[2]
FOLDER = REPO / "web" / "src" / "features" / "interventions"
FIXTURE = FOLDER / "copyingFixture.json"
TRAINED = FOLDER / "copyingTrainedFixture.json"
PREFIX = "/api/interventions"
ABOUT = ("Made by the lab's own server code (server/tests/test_interventions_copying_fixture.py) through its real "
         "routes, on a GPT trained in the tests on the lab's copying text (fixed form, seed 0): 2 layers, 2 heads, "
         "32 wide, a character tokeniser, 20 updates, CPU, so it has not learned to copy. Every margin, share, "
         "accuracy and time is what the code computed on the machine that made this file; none is a figure about "
         "a real model. Remake it with MODELLAB_WRITE_INTERVENTIONS_FIXTURE=1.")
ABOUT_TRAINED = ("Made by the lab's own server code (server/tests/test_interventions_copying_fixture.py) through its "
                 "real routes, on a GPT trained through Train in the test on the lab's copying text (fixed form, "
                 "seed 0): the Tiny preset with Train's defaults and the lesson's suggestion, 2,000 updates at a learning rate of 0.001, CPU. Every margin, share, accuracy "
                 "and time is what the code computed on the machine that made this file. Remake it with "
                 "MODELLAB_WRITE_INTERVENTIONS_FIXTURE=1 and -m slow.")
TICKETS = ("average_running", "average_stopping", "average_stopped", "average_ready")


def _ready(client, ticket):
    return wait_until(lambda: (lambda s: s if s["state"] not in ("running", "stopping") else None)(
        client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()), 600)


def _no_connections(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the copying fixture tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _make(lab, run: str, other: str) -> dict:
    client = lab.client
    body = saved(lab, run)
    out = {"about": ABOUT, "real_model": False}
    out["dataset"] = client.post(f"{PREFIX}/copying-dataset", json={"form": "fixed", "seed": 0}).json()
    out["copying_run"] = client.get(f"{PREFIX}/copying", params={"run_id": run}).json()
    out["copying_other"] = client.get(f"{PREFIX}/copying", params={"run_id": other}).json()
    with pytest.MonkeyPatch.context() as slow:
        entered, release = threading.Event(), threading.Event()
        original = job.capture

        def held(*args, **kwargs):
            entered.set()
            release.wait(60)
            return original(*args, **kwargs)

        slow.setattr(job, "capture", held)
        ticket = client.post(f"{PREFIX}/average", json=body).json()["ticket"]
        assert entered.wait(60)
        out["average_running"] = client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()
        out["average_stopping"] = client.post(f"{PREFIX}/cancel", json={"ticket": ticket}).json()
        release.set()
        lab.app.state.interventions.wait(120)
    out["average_stopped"] = _ready(client, ticket)
    out["average_ready"] = _ready(client, client.post(f"{PREFIX}/average", json=body).json()["ticket"])
    for key in TICKETS:
        out[key]["ticket"] = "fixture-ticket-" + key  # a capability, not to be kept in a file
    return out


def facts(made: dict) -> dict:
    """What must be the same on any machine: states, the run's provenance, shapes and counts."""
    ready = made["average_ready"]["result"]
    return {
        "dataset": (made["dataset"]["title"], made["dataset"]["vocab_size"], made["dataset"]["steps"]),
        "copying": (made["copying_run"]["copying"]["form"], made["copying_other"]["copying"]),
        "pair": made["copying_run"]["pair"],
        "states": [made[key]["state"] for key in TICKETS],
        "drawn": ready["average"]["resid"]["mean"] is not None,
        "shapes": (len(ready["probe"]["accuracy"]), len(ready["probe"]["accuracy"][0]),
                   len(ready["average"]["written"]), ready["average"]["position_labels"]),
    }


def fields(made: dict) -> dict:
    return {key: names(value) for key, value in made.items() if key not in ("about", "real_model")}


def _compare(path: Path, made: dict) -> None:
    if os.environ.get("MODELLAB_WRITE_INTERVENTIONS_FIXTURE") == "1":
        path.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    kept = json.loads(path.read_text(encoding="utf-8"))
    assert kept["about"] == made["about"] and facts(kept) == facts(made)
    assert fields(kept) == fields(made)


def test_the_copying_fixture_is_made_by_the_server_through_its_routes(copying_files, intervention_files, tmp_path,
                                                                      monkeypatch):
    folder = tmp_path / "data"
    copytree(copying_files[0], folder)
    for part in ("runs", "datasets", "tokenisers"):
        copytree(intervention_files[0] / part, folder / part, dirs_exist_ok=True)
    _no_connections(monkeypatch)
    with running_lab(folder) as lab:
        made = _make(lab, copying_files[1], intervention_files[1])
    found = facts(made)
    assert found["states"] == ["running", "stopping", "stopped", "ready"] and found["copying"] == ("fixed", None)
    assert found["drawn"] is False
    _compare(FIXTURE, made)


@pytest.mark.slow
def test_the_trained_copying_fixture_is_made_by_the_server_through_its_routes(tmp_path):
    from modellab.kinds.gpt_kind import GPTKind

    defaults = {field["name"]: field["default"] for field in GPTKind().settings()["fields"]}
    with running_lab(tmp_path / "data") as lab:
        run, _ = copying_run(lab, {**defaults, **copying.SUGGESTED["fixed"], "seed": 0, "device": "cpu",
                                   "eval_interval": 1_000, "checkpoint_interval": 1_000}, timeout=900)
        client = lab.client
        made = {"about": ABOUT_TRAINED, "real_model": False,
                "average_ready": _ready(client, client.post(f"{PREFIX}/average", json=saved(lab, run)).json()["ticket"])}
        pair = copying.check_pair()
        made["map_ready"] = _ready(client, client.post(f"{PREFIX}/start", json={
            **saved(lab, run), "clean": pair["clean"], "corrupted": pair["corrupted"]}).json()["ticket"])
    made["average_ready"]["ticket"] = "fixture-ticket-average_ready"
    made["map_ready"]["ticket"] = "fixture-ticket-map_ready"
    assert made["map_ready"]["state"] == "ready" and made["map_ready"]["result"]["readings"]["probe"] is not None
    assert made["average_ready"]["state"] == "ready" and made["average_ready"]["result"]["average"]["resid"]["mean"]
    if os.environ.get("MODELLAB_WRITE_INTERVENTIONS_FIXTURE") == "1":
        TRAINED.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    kept = json.loads(TRAINED.read_text(encoding="utf-8"))
    assert kept["about"] == ABOUT_TRAINED and fields(kept) == fields(made)
    ready = kept["average_ready"]["result"]
    assert ready["average"]["usable"] >= ready["average"]["min_usable"]
    assert len(ready["probe"]["accuracy"]) == len(made["average_ready"]["result"]["probe"]["accuracy"])


def test_the_saved_trained_fixture_is_a_ready_average_with_its_maps_drawn():
    """Without the slow writer, the saved file still has the shape the screen's tests read."""
    kept = json.loads(TRAINED.read_text(encoding="utf-8"))
    assert kept["about"] == ABOUT_TRAINED
    result = kept["average_ready"]["result"]
    assert kept["average_ready"]["state"] == "ready" and result["average"]["usable"] >= result["average"]["min_usable"]
    assert result["average"]["resid"]["mean"] is not None and result["average"]["heads"]["p10"] is not None
    mapped = kept["map_ready"]["result"]
    assert kept["map_ready"]["state"] == "ready" and mapped["usable"] is True
    assert mapped["readings"]["probe"] is not None and mapped["readings"]["probe_reason"] is None
    assert len(mapped["readings"]["probe"]["accuracy"]) == len(mapped["maps"]["resid"]["rows"])
