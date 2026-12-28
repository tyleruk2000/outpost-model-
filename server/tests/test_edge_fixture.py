"""The web fixture for the speed, size and quality screen (lab-4gh.9 phase 4), made by the lab's own server code.

Every reply in `web/src/features/edge/edgeFixture.json` is made here through the real routes:
the overview, the plan, the job, a whole bench of two tiny GPTs trained in the tests (each
variant measured in real child processes on the machine that made the file), the saved
benches, Storage's catalogue of benches, and, with the tests' fake Ollama written by hand,
the Agents lab's Connect and one reference reply. No figure in it is about a real model, and
the Ollama figures are no Ollama's.

Without `MODELLAB_WRITE_EDGE_FIXTURE=1` everything is made again and compared with the saved
file: the same facts (states, variants, settings, counts) and the same field names everywhere
the screen reads. Values are not compared: they are measurements, and which variants can run
depends on the machine (8-bit compute needs a quantised engine). With it the file is written:

    cd server && MODELLAB_WRITE_EDGE_FIXTURE=1 uv run --offline pytest tests/test_edge_fixture.py -q -n0
"""

import json
import os
import socket
from pathlib import Path

import httpx
import pytest

from conftest import TINY_RUN_CONFIG, train_to_completion, wait_until
from fakes.ollama import FakeOllama, ndjson
from modellab.edge import bench
from modellab.hosts import PAGE_HEADER
from test_edge_ollama_reference import DONE, MODEL, PS_ROW, SHOW

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "edge" / "edgeFixture.json"
REPETITIONS, WARM = 2, 2
ABOUT = ("Made by the lab's own server code (server/tests/test_edge_fixture.py) through its real routes: a bench of "
         "two tiny GPTs trained in the tests on the built-in sample with the character tokeniser (30 updates, and 6 "
         "updates at a shorter context), with 2 new processes and 2 warm replies per variant instead of the lab's 3 "
         "and 5, to keep the test short. Every size, time, memory figure and loss is what the code measured on the "
         "machine that made this file, under whatever else it was doing; none is a figure about a real model. The "
         "Ollama model list and reply come from the tests' fake Ollama, written by hand: no Ollama ran. Remake it "
         "with MODELLAB_WRITE_EDGE_FIXTURE=1.")


@pytest.fixture(autouse=True)
def short_ladder_and_no_connections(monkeypatch):
    monkeypatch.setattr(bench, "REPETITIONS", REPETITIONS)
    monkeypatch.setattr(bench, "WARM_REPLIES", WARM)

    def refuse(*args, **kwargs):
        raise AssertionError("the edge fixture tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _second_run(trained_run, lab) -> dict:
    config = {**TINY_RUN_CONFIG, "dataset_id": trained_run["config"]["dataset_id"],
              "tokeniser_id": trained_run["config"]["tokeniser_id"], "steps": 6, "warmup_steps": 1,
              "eval_interval": 6, "block_size": 32, "n_embd": 32}
    return lab.client.get(f"/api/runs/{train_to_completion(lab, config)}").json()


def _make(lab, run_ids: list[str], monkeypatch) -> dict:
    client = lab.client
    out = {"about": ABOUT, "ollama": "the tests' fake, written by hand", "real_model": False}
    out["overview"] = client.get("/api/edge/overview").json()
    out["plan"] = client.get("/api/edge/plan", params={"run_ids": run_ids}).json()
    job_id = client.post("/api/edge/benches", json={"run_ids": run_ids}).json()["job_id"]
    out["job_running"] = client.get(f"/api/edge/jobs/{job_id}").json()

    def finished():
        status = client.get(f"/api/edge/jobs/{job_id}").json()
        return status if status["state"] != "running" else None
    out["job_completed"] = wait_until(finished, 900)
    bench_id = out["job_completed"]["bench_id"]
    out["bench"] = client.get(f"/api/edge/benches/{bench_id}").json()
    out["benches"] = client.get("/api/edge/benches").json()
    out["storage"] = client.get("/api/deletions/edge-bench").json()

    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)
    models = FakeOllama(models=["qwen3:0.6b", "qwen3:1.7b"])
    lab.app.state.agents.client.transport = httpx.MockTransport(models)
    out["connect"] = client.post("/api/agents/connect").json()
    loaded = []
    reference = FakeOllama(show=SHOW, ps=lambda names: list(loaded), script=lambda body: (
        loaded.append(PS_ROW), ndjson(*({"model": MODEL, "message": {"role": "assistant", "content": piece},
                                         "done": False} for piece in ("The ", "rest")), DONE))[1])
    lab.app.state.edge_ollama.transport = httpx.MockTransport(reference)
    out["ollama_reference"] = client.post("/api/edge/ollama-reference",
                                          json={"model": MODEL, "prompt": "Being ready means"},
                                          headers={PAGE_HEADER: "1"}).json()
    return out


def names(value):
    """Every key, everywhere: a dict's keys and each value's names; a list's items merged into one."""
    if isinstance(value, dict):
        return {key: names(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        merged: dict = {}
        for item in value:
            found = names(item)
            if isinstance(found, dict):
                for key, inner in found.items():
                    merged[key] = inner if key not in merged or not isinstance(merged[key], dict) else (
                        {**merged[key], **inner} if isinstance(inner, dict) else merged[key])
        return merged or "list"
    return "value"


def _row(made: dict, variant_id: str) -> dict:
    return next(row for row in made["bench"]["variants"] if row["id"] == variant_id)


def facts(made: dict) -> dict:
    """What must be the same on any machine: states, the variants made everywhere, settings and counts."""
    saved = made["bench"]
    first = saved["runs"][0]["run_id"]
    return {
        "job": (made["job_completed"]["state"], made["job_completed"]["stage"]),
        "variants": [row["id"] for row in saved["variants"]],
        "made_everywhere": [row["id"] for row in saved["variants"] if row["available"] and row["id"] != "int8-dynamic"],
        "repetitions": {row["id"]: len(row["timing"]["repetitions"]) for row in saved["variants"]
                        if row["available"] and row["id"] != "int8-dynamic"},
        "settings": {key: saved["settings"][key] for key in ("device", "threads", "prompt_source", "max_new_tokens",
                                                             "temperature", "repetitions", "warm_replies")},
        "runs": len(saved["runs"]), "quality_runs": len(saved["quality"]),
        "first_run_quality": sorted(key for key in saved["quality"][first]["variants"] if key != "int8-dynamic"),
        "size_comparison": len(saved["size_comparison"]["runs"]),
        "benches": len(made["benches"]), "storage": len(made["storage"]),
        "connect": [model["name"] for model in made["connect"]["models"]],
        "reference": (made["ollama_reference"]["loaded_before"], made["ollama_reference"]["metrics"],
                      made["ollama_reference"]["reply"]),
    }


def fields(made: dict) -> dict:
    """The field names the screen reads, where they do not depend on the machine."""
    saved = made["bench"]
    first = saved["runs"][0]["run_id"]
    return {
        "overview": names({key: value for key, value in made["overview"].items() if key != "runs"}),
        "overview_run": names(made["overview"]["runs"]),
        "plan": names(made["plan"]), "job": names(made["job_completed"]),
        "bench": sorted(saved), "settings": names(saved["settings"]), "conditions": names(saved["conditions"]),
        "runs": names(saved["runs"]), "f32": names(_row(made, "f32")), "int4": names(_row(made, "int4-storage")),
        "quality": names({key: value for key, value in saved["quality"][first].items() if key != "variants"}),
        "quality_f32": names(saved["quality"][first]["variants"]["f32"]),
        "quality_int4": names(saved["quality"][first]["variants"]["int4-storage"]),
        "size_comparison": names(saved["size_comparison"]), "benches": names(made["benches"]),
        "storage": names(made["storage"]), "connect": names(made["connect"]),
        "reference": names(made["ollama_reference"]),
    }


def test_the_web_fixture_is_made_by_the_server_through_its_routes(trained_run, trained_lab, monkeypatch):
    second = _second_run(trained_run, trained_lab)
    made = _make(trained_lab, [trained_run["id"], second["id"]], monkeypatch)
    found = facts(made)
    assert found["job"] == ("completed", "saving")
    assert found["made_everywhere"] == ["f32", "f16", "bf16", "int8-storage", "int4-storage"]
    assert set(found["repetitions"].values()) == {REPETITIONS}
    assert found["size_comparison"] == 2 and found["connect"] == ["qwen3:0.6b", "qwen3:1.7b"]
    # The exact request each child was sent is kept with its measurements.
    f32 = _row(made, "f32")
    assert f32["timing"]["request"]["mode"] == "timing" and f32["timing"]["request"]["variant"] == "f32"
    assert f32["timing"]["request"]["prompt"] == made["bench"]["settings"]["prompt_ids"]
    quality_f32 = made["bench"]["quality"][trained_run["id"]]["variants"]["f32"]
    assert quality_f32["request"]["mode"] == "quality" and quality_f32["request"]["variant"] == "f32"
    if os.environ.get("MODELLAB_WRITE_EDGE_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    saved_facts = facts(saved)
    # Whether 8-bit compute ran is the machine's, not the code's; the rest is the same everywhere.
    assert saved_facts == found
    assert fields(saved) == fields(made)
