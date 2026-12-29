"""The web fixture for the narrow-model screen (lab-6t3, phase 4), made by the lab's own server code.

Every reply in `web/src/features/narrow/narrowFixture.json` is made here through the real
routes: the overview and the baselines on the built-in sample as they are; a run of Tiny
trained for 20 updates a seed (both splits, seeds 0, 1 and 2) on this machine, its checks
on 12 development cases only, and its test read on four items written here in place of
the authored test, which no test reads; so no score of the run means anything. A stopped
run and the refusals the screen shows are made the same way, and so is the reference arm's
section, against the scripted stand-in for Ollama (`narrow_script.answer`), not a model.

Without `MODELLAB_WRITE_NARROW_FIXTURE=1` everything is made again and compared with the
saved file: the same field names everywhere, and the same values where the code is
deterministic (the overview's counts, the baselines, every refusal's code and words). With
it the file is written again:

    cd server && MODELLAB_WRITE_NARROW_FIXTURE=1 uv run --offline pytest tests/test_narrow_fixture.py -q -n0
"""

import json
import os
import socket
import time
from pathlib import Path

import httpx
import pytest

import narrow_script
from conftest import running_lab
from fakes.ollama import FakeOllama
from modellab.narrow import authored, evaluate, jobs

FIXTURE = Path(__file__).parents[2] / "web" / "src" / "features" / "narrow" / "narrowFixture.json"
STAND_IN = [
    {"id": "t1", "part": "slip", "query": "my car vattery", "slip": "vattery", "word": "battery", "kind": "first_key"},
    {"id": "t2", "part": "slip", "query": "spare battrey", "slip": "battrey", "word": "battery", "kind": "swap"},
    {"id": "t3", "part": "clean_rare", "query": "zzqx flurble"},
    {"id": "t4", "part": "nonsense", "query": "qq zz"},
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the narrow lesson tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _wait(client, run_id):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        reply = client.get(f"/api/narrow/runs/{run_id}").json()
        if reply["state"] not in jobs.RUNNING:
            return reply
        time.sleep(0.1)
    raise AssertionError("timed out")


def make(data_dir: Path, frozen_file: Path) -> dict:
    with running_lab(data_dir) as lab:
        narrow = lab.app.state.narrow
        narrow._cache["cases"] = narrow.cases()[:12]
        narrow.items = lambda: STAND_IN
        narrow.completion_words = lambda: narrow.split().train[:3]  # never the test words
        client = lab.client
        made = {"real_model": False, "about": __doc__.split("\n\n")[0]}
        made["overview_empty"] = client.get("/api/narrow").json()
        made["baselines"] = client.get("/api/narrow/baselines").json()
        made["runs_empty"] = client.get("/api/narrow/runs").json()
        started = client.post("/api/narrow/runs", json={"steps": 20, "seeds": 3, "splits": ["new", "known"]})
        made["run_started"] = started.json()
        made["run_complete"] = _wait(client, started.json()["id"])
        run_id = started.json()["id"]
        made["refused_not_frozen"] = client.post(f"/api/narrow/runs/{run_id}/score", json={"part": "test"}).json()
        frozen_file.write_text(json.dumps({"candidate": {"name": "tiny-2000"},
                                           "authored_sha256": authored.file_sha256()}), encoding="utf-8")
        made["run_scored"] = client.post(f"/api/narrow/runs/{run_id}/score", json={"part": "test"}).json()
        made["refused_second_read"] = client.post(f"/api/narrow/runs/{run_id}/score", json={"part": "test"}).json()
        made["answer"] = client.post(f"/api/narrow/runs/{run_id}/answer", json={"word": "vattery"}).json()
        made.update(_run_before(client, narrow))
        stopping = client.post("/api/narrow/runs", json={"steps": 8000, "seeds": 1, "splits": ["new"]}).json()
        deadline = time.monotonic() + 120
        while not (client.get(f"/api/narrow/runs/{stopping['id']}").json().get("progress") or {}).get("step"):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        made["run_training"] = client.get(f"/api/narrow/runs/{stopping['id']}").json()
        made["refused_busy"] = client.post("/api/narrow/runs", json={"steps": 10, "seeds": 1,
                                                                    "splits": ["new"]}).json()
        client.post(f"/api/narrow/runs/{stopping['id']}/stop")
        made["run_stopped"] = _wait(client, stopping["id"])
        made["runs"] = client.get("/api/narrow/runs").json()
        made["overview"] = client.get("/api/narrow").json()
        made.update(_reference(client, narrow))
        return made


def _run_before(client, narrow) -> dict:
    """A run trained on the lines of 28 December 2026, as a run saved before 29 December 2026 was (lab-jr5): the
    lab is given those lines while it starts and trains, then today's again, so the run names the earlier lines
    and is listed, opened and scored on development with its own."""
    narrow._cache["lines-new"] = narrow.lines("new", before=True)
    started = client.post("/api/narrow/runs", json={"steps": 20, "seeds": 1, "splits": ["new"]}).json()
    _wait(client, started["id"])
    del narrow._cache["lines-new"]
    return {"run_before": client.post(f"/api/narrow/runs/{started['id']}/score", json={"part": "dev"}).json()}


def _reference(client, narrow) -> dict:
    """The reference arm's states against the stand-in: before a press, listed, going, done and refused."""
    pause = {"seconds": 0.0}

    def script(body):
        time.sleep(pause["seconds"])
        return narrow_script.answer(body)

    fake = FakeOllama(models=["qwen3:0.6b", "qwen3:1.7b"], script=script)
    narrow.reference.transport = httpx.MockTransport(fake)
    page = {"X-Modellab-Page": "1"}
    made = {"reference_empty": client.get("/api/narrow/reference").json()}
    made["reference_listed"] = client.post("/api/narrow/reference/connect", headers=page).json()
    pause["seconds"] = 0.05
    client.post("/api/narrow/reference/runs", json={"model": "qwen3:0.6b"}, headers=page)
    deadline = time.monotonic() + 60
    while not (client.get("/api/narrow/reference").json()["running"] or {}).get("done"):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    made["reference_running"] = client.get("/api/narrow/reference").json()
    pause["seconds"] = 0.0
    while client.get("/api/narrow/reference").json()["running"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    made["reference_done"] = client.get("/api/narrow/reference").json()
    fake.models.remove("qwen3:1.7b")
    made["refused_reference_missing"] = client.post("/api/narrow/reference/runs", json={"model": "qwen3:1.7b"},
                                                    headers=page).json()
    fake.running = False
    made["refused_reference_down"] = client.post("/api/narrow/reference/connect", headers=page).json()
    return made


def _shape(value):
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [_shape(value[0])] if value else []
    return type(value).__name__ if value is not None else None


DETERMINISTIC = ("baselines", "refused_not_frozen", "refused_second_read", "refused_busy", "refused_reference_missing",
                 "refused_reference_down")


def test_the_fixture_is_made_by_the_routes_and_matches_the_saved_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    frozen_file = tmp_path / "frozen.json"
    monkeypatch.setattr(evaluate, "FROZEN_FILE", frozen_file)
    made = make(tmp_path / "data", frozen_file)
    if os.environ.get("MODELLAB_WRITE_NARROW_FIXTURE") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(made, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved.keys() == made.keys()
    for key in made:
        if key in DETERMINISTIC:
            assert made[key] == saved[key], key
    for part in ("word_list", "split", "kinds", "first_rows", "dev_cases", "candidates", "authored"):
        assert made["overview"][part] == saved["overview"][part], part
    # A run trained on the earlier lines says so, in the list and opened, and scores on development (lab-jr5).
    assert made["run_before"]["lines_from"] == "before" and made["run_before"]["dev"] is not None
    assert {entry["id"]: entry["lines_from"] for entry in made["runs"]}[made["run_before"]["id"]] == "before"
    assert made["run_complete"]["lines_from"] == "now"


def test_the_fixture_holds_every_state_the_screen_needs():
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["real_model"] is False
    assert saved["run_started"]["state"] == "queued"
    assert saved["run_training"]["state"] == "training" and saved["run_training"]["progress"]["step"]
    assert saved["run_complete"]["state"] == "complete" and saved["run_scored"]["test"]["read"] == 1
    assert saved["run_stopped"]["state"] == "stopped"
    assert saved["run_before"]["lines_from"] == "before" and saved["run_before"]["dev"] is not None
    assert saved["run_complete"]["lines_from"] == "now"
    assert saved["refused_not_frozen"]["error"]["code"] == "narrow_not_frozen"
    assert saved["refused_second_read"]["error"]["code"] == "narrow_second_read"
    assert saved["refused_busy"]["error"]["code"] == "narrow_busy"
    assert saved["reference_empty"]["listed"] is None and saved["reference_listed"]["listed"]["usable"]
    assert saved["reference_running"]["running"]["done"] > 0
    assert saved["reference_done"]["latest"]["qwen3:0.6b"]["state"] == "complete"
    assert saved["refused_reference_missing"]["error"]["code"] == "narrow_reference_missing"
    assert saved["refused_reference_down"]["error"]["code"] == "ollama_connection"
    # The stand-in read scored completion on three training words, never the test words.
    assert saved["run_scored"]["test"]["completion"]["words"] == 3
    # No authored item's text is in the fixture.
    text = json.dumps(saved)
    assert all(query not in text for query in authored.queries() if len(query) > 12)
