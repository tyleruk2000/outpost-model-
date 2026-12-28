"""The web fixture for the Inside a reply screen (lab-asr.3 phase 4), made by the lab's own server code.

Every reply in `web/src/features/inference/inferenceFixture.json` is made here through the
real routes: the setup, a plan, the distribution of one prompt, a job's status while it
runs and once it has finished, one saved record of each section that has a job (2, 3,
5, 6, 8 and 9, each measured in a real child process on the machine that made the file),
the list of records and Storage's catalogue of them. The runs are two tiny GPTs trained in
the tests on the built-in sample, one with the character tokeniser and one with a
byte-pair tokeniser of 300 tokens (section 9 needs a vocabulary that can write `{`). No
figure in it is about a real model. Nothing is sent to Ollama.

`sampling_reference` holds what the page's sampling arithmetic must reproduce (phase 6's
`samplingMath.ts`): for the distribution's logits, read as float64, the server's own
`sampling_lab.distribution` and `sampling_lab.apply` under the design's three default
columns, and the same for a small hand-written row with tied scores, on the documented
tie order (probability, then score, then id); and `random`, seeded random rows under random
settings (review of phase 6), leaving out only rows where top-k cuts through equal scores,
whose order `torch.topk` does not define.

Without `MODELLAB_WRITE_INFERENCE_FIXTURE=1` everything is made again and compared with
the saved file: the same facts (states, sections, settings, counts) and the same field
names everywhere the screen reads, and the sampling reference recomputed from the saved
logits: its cut sets, counts and settings exactly and its numbers within 1e-12 (see
`same_reference`; torch's float64 `exp` on Linux gives some last bits other than the Mac's,
measured on GitHub's run of 28 December). Timings are not compared: they are measurements. With it the file is
written:

    cd server && MODELLAB_WRITE_INFERENCE_FIXTURE=1 uv run --offline pytest tests/test_inference_fixture.py -q -n0
"""

import json
import math
import os
import random
import socket
import sys
import threading
from pathlib import Path

import pytest
import torch

from conftest import TINY_RUN_CONFIG, fit_bpe_tokeniser, train_to_completion, wait_until
from modellab.edge import bench, quality
from modellab.errors import LabError
import httpx

from fakes.ollama import FakeOllama, tag
from modellab.hosts import PAGE_HEADER
from modellab.inference import host, jobs, limits, sampling_lab, store
from test_edge_fixture import names

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "inference" / "inferenceFixture.json"
SHORT = {2: 1, 3: 1, 5: 1, 6: 1}
ABOUT = ("Made by the lab's own server code (server/tests/test_inference_fixture.py) through its real routes: one "
         "record of each measured section, on two tiny GPTs trained in the tests on the built-in sample (a "
         "character tokeniser, and a byte-pair tokeniser of 300 tokens for section 9), with one repetition after "
         "the warm-up instead of the lab's 5 (3 for section 6) and small settings, to keep the test short. Every "
         "time and load average is what the code measured on the machine that made this file, under whatever else "
         "it was doing; none is a figure about a real model. Nothing was sent to Ollama. The other states are the "
         "routes' own replies with one thing made to happen by the test: each stage held until its status was read; "
         "Stop pressed while measuring; a child stopped after 0.05 seconds, with the load average read as 99, 0.5 or "
         "not reported; a run said to be private; a child that wrote no result; the run's held-back text said to be "
         "gone; MPS said to be absent; a record limit of 1,000 bytes; the "
         "records' count at its bound; a speed, size and quality bench said to be running; and a plan whose work was "
         "said to take 10,000 seconds. Section 9's Ollama row (`ollama`) was answered by the tests' scripted "
         "stand-in for Ollama (server/tests/fakes/ollama.py), not by a model: its replies, counts and times are "
         "the stand-in's. Remake it with MODELLAB_WRITE_INFERENCE_FIXTURE=1.")
# The design's three columns of section 7: (temperature, top-k, top-p).
COLUMNS = ((1.0, None, 1.0), (0.7, None, 0.9), (1.5, 20, 1.0))
TIES = [2.0, 1.0, 1.0, 1.0, 0.5, -1.0]
TIE_SETTINGS = ((1.0, None, 0.5), (1.0, 2, 1.0), (0.5, None, 0.9))
SECTIONS = (
    (2, "char", {}),
    (3, "char", {"prompt_length": 8, "max_new_tokens": 8, "temperature": 0.9, "top_k": 5, "seed": 2}),
    (5, "char", {"prompt_length": 16, "position": 6}),
    (6, "char", {"batch_sizes": [1, 2, 4], "prompt_length": 8, "reply_length": 4, "uneven_prompts": True,
                 "uneven_replies": True}),
    (8, "char", {"settings": [{"temperature": 0.0}, {"temperature": 1.0, "top_p": 0.9}], "seeds": 3,
                 "max_new_tokens": 10, "prompt_length": 6}),
    (9, "bpe", {"cards": 2, "max_new_tokens": 30}),
)


@pytest.fixture(autouse=True)
def short_jobs_and_no_connections(monkeypatch):
    monkeypatch.setattr(jobs, "REPETITIONS", SHORT)

    def refuse(*args, **kwargs):
        raise AssertionError("the inference fixture tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _bpe_run(trained_run, lab) -> dict:
    tokeniser = fit_bpe_tokeniser(lab, trained_run["config"]["dataset_id"], 300)
    config = {**TINY_RUN_CONFIG, "dataset_id": trained_run["config"]["dataset_id"], "tokeniser_id": tokeniser.id,
              "steps": 6, "warmup_steps": 1, "eval_interval": 6}
    return lab.client.get(f"/api/runs/{train_to_completion(lab, config)}").json()


def _wait(client, job_id):
    def finished():
        status = client.get(f"/api/inference/jobs/{job_id}").json()
        return status if status["state"] != "running" else None
    return wait_until(finished, 900)


def reference(logits: list[float], settings) -> list[dict]:
    """The server's sampling arithmetic in float64 for each `(temperature, top_k, top_p)`."""
    row = torch.tensor(logits, dtype=torch.float32).double()
    return [{"temperature": t, "top_k": k, "top_p": p, **sampling_lab.distribution(row, t, k, p),
             "probabilities": sampling_lab.apply(row, t, k, p).tolist()} for t, k, p in settings]


def random_reference() -> list[dict]:
    """Seeded random rows (as float32 numbers, as the route sends them), each under one
    random setting, with the server's arithmetic: greedy and near-greedy temperatures, top-k
    of 1 to past the vocabulary, top-p from 1e-9 to 1, and rows with equal scores. A row
    where top-k would cut through equal scores is skipped: which of them `torch.topk` keeps
    is not defined, so no browser can be held to it."""
    rng = random.Random(2026)
    cases: list[dict] = []
    while len(cases) < 160:
        V = rng.choice((1, 2, 3, 5, 8, 20, 40))
        kind = rng.choice(("normal", "peaked", "flat", "ties"))
        if kind == "ties":
            values = [float(rng.randint(-2, 2)) for _ in range(V)]
        else:
            values = [rng.gauss(0, {"normal": 2.0, "peaked": 8.0, "flat": 0.05}[kind]) for _ in range(V)]
        logits = torch.tensor(values, dtype=torch.float32).tolist()
        temperature = rng.choice((0.0, 1e-5, 1e-4, 0.05, 0.3, 0.7, 1.0, 1.5, 2.0))
        top_k = rng.choice((None, None, 1, 2, 3, 5, 20, V, V + 5))
        top_p = rng.choice((1.0, 1.0, 0.9, 0.75, 0.5, 0.25, 0.01, 1e-9, 0.999))
        ordered = sorted(logits, reverse=True)
        if top_k is not None and top_k < V and ordered[top_k - 1] == ordered[top_k]:
            continue
        cases.append({"logits": logits, **reference(logits, [(temperature, top_k, top_p)])[0]})
    return cases


def same_reference(saved: list[dict], made: list[dict]) -> bool:
    """The same cut sets and settings exactly, every number within 1e-12.

    Another platform's float64 `exp` may differ in its last bit: GitHub's Linux runner
    gave the columns' top probability 0.13888291205804437 where the Mac gave
    0.13888291205804432, two units in the last place. Each number here is a softmax over at
    most 57 tokens and a few sums and divisions, so each platform is within about
    (57 + 4) * 2**-53, under 1e-14, of the exact value, and the two within 2e-14 of each
    other; 1e-12 is fifty times that and the web test (`samplingMath.test.ts`) uses the
    same bound. The page prints these numbers to three significant figures."""
    def close(a, b):
        if isinstance(a, float) or isinstance(b, float):
            return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
        if isinstance(a, list):
            return isinstance(b, list) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[key], b[key]) for key in a)
        return a == b
    return close(saved, made)


def _make(lab, runs: dict, monkeypatch) -> dict:
    client = lab.client
    out = {"about": ABOUT, "real_model": False, "runs": {kind: run["id"] for kind, run in runs.items()}}
    out["setup"] = client.get("/api/inference/setup").json()
    out["plan"] = client.post("/api/inference/plan", json={"section": 3, "run_id": runs["char"]["id"]}).json()
    out["distribution"] = client.post("/api/inference/distribution", json={"run_id": runs["char"]["id"]}).json()
    out["sampling_reference"] = {"columns": reference(out["distribution"]["logits"], COLUMNS),
                                 "ties": {"logits": TIES, "settings": reference(TIES, TIE_SETTINGS)},
                                 "random": random_reference()}
    out["records"] = {}
    for section, kind, settings in SECTIONS:
        started = client.post("/api/inference/jobs", json={"section": section, "run_id": runs[kind]["id"],
                                                            "settings": settings})
        assert started.status_code == 200, started.text
        job_id = started.json()["job_id"]
        status = _wait(client, job_id)
        assert status["state"] == "completed", status
        if section == 2:
            out["job_completed"] = status
        out["records"][str(section)] = client.get(f"/api/inference/records/{status['record_id']}").json()
    out["record_list"] = client.get("/api/inference/records").json()
    out["storage"] = client.get("/api/deletions/inference-record").json()
    char = runs["char"]["id"]
    out["plan_refused"] = _plan_refusals(lab, char, monkeypatch)
    out["job_stages"], out["job_stopped"], out["start_refused"], out["setup_while_measuring"] = _stages(
        lab, char, monkeypatch)
    # A running job's status, read while its child measures (the stage held, so it is the same on every machine).
    out["job_running"] = out["job_stages"]["measuring"]
    out["job_timed_out"] = _timeouts(lab, char, monkeypatch)
    out["job_failed"] = _failures(lab, char, monkeypatch)
    # States the page must show that this machine does not have of itself: MPS absent (as on
    # GitHub's Linux runner), and a run whose held-back text is gone (phase 5).
    with monkeypatch.context() as patch:
        patch.setattr(jobs, "devices", lambda: ["cpu"])
        out["setup_without_mps"] = client.get("/api/inference/setup").json()
    with monkeypatch.context() as patch:
        _held_back_gone(patch)
        out["distribution_refused"] = {"no_held_back": _error(client.post("/api/inference/distribution",
                                                                          json={"run_id": char}))}
    out["ollama"] = _ollama(lab, monkeypatch)
    return out


def _scripted(body: dict) -> dict:
    """The stand-in's reply: with the schema, the card's record; without, the record in a Markdown fence,
    except for the second card, whose count it gets wrong."""
    text = body["messages"][0]["content"]
    name, count = text.split("Name: ")[1].split(".")[0], int(text.split("Count: ")[1].split(".")[0])
    record = json.dumps({"name": name, "count": count + (1 if body["options"]["seed"] == 1 else 0)})
    return {"model": body["model"], "message": {"role": "assistant",
                                                "content": record if "format" in body else f"```json\n{record}\n```"},
            "done": True, "done_reason": "stop", "eval_count": 12, "prompt_eval_count": 40,
            "eval_duration": 90_000_000, "total_duration": 150_000_000}


def _ollama(lab, monkeypatch) -> dict:
    """Section 9's Ollama row through its routes, against the scripted stand-in: the look, a row asked,
    and each way it can end otherwise."""
    client, service, page = lab.client, lab.app.state.inference_ollama, {PAGE_HEADER: "1"}
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)
    out = {}

    def use(fake):
        service.transport = httpx.MockTransport(fake)

    def row(body):
        job_id = client.post("/api/inference/ollama/jobs", json=body, headers=page).json()["job_id"]
        service.wait(30)
        return client.get(f"/api/inference/ollama/jobs/{job_id}").json()

    use(FakeOllama(models=["qwen3:0.6b", "qwen3:1.7b", "llama3:8b"], script=_scripted,
                   show={"capabilities": ["completion", "thinking"]}))
    out["look"] = client.post("/api/inference/ollama/look", headers=page).json()
    out["completed"] = row({"model": "qwen3:0.6b", "cards": 5, "temperature": 0.0})
    use(FakeOllama(models=["llama3:8b"]))
    out["look_none"] = client.post("/api/inference/ollama/look", headers=page).json()
    use(FakeOllama(running=False))
    out["look_refused"] = _error(client.post("/api/inference/ollama/look", headers=page))
    changing = FakeOllama(show={"capabilities": ["completion"]})

    def swap(body):
        changing.models = [tag("qwen3:0.6b", digest="e" * 64)]
        return _scripted(body)
    changing.script = swap
    use(changing)
    out["failed"] = row({"model": "qwen3:0.6b", "cards": 1})
    with monkeypatch.context() as patch:
        patch.setattr(lab.app.state.edge, "busy", lambda: True)
        out["start_refused"] = _error(client.post("/api/inference/ollama/jobs", json={"model": "qwen3:0.6b"},
                                                  headers=page))
    return out


def _held_back_gone(patch) -> None:
    """The run's held-back text is no longer in the lab: its dataset cannot be read."""
    def gone(*args, **kwargs):
        raise LabError("dataset_not_found", "That dataset is not in the lab.", "Choose another dataset.", status=404)

    patch.setattr(quality, "_inputs", gone)


def _error(reply) -> dict:
    assert reply.status_code >= 400, reply.text
    return {"status": reply.status_code, **reply.json()}


def _plan_refusals(lab, run_id: str, monkeypatch) -> dict:
    """The plan's refusals, one for each reason a page can meet, and a plan with no room left."""
    client = lab.client

    def plan(body):
        return client.post("/api/inference/plan", json={"run_id": run_id, **body})

    refused = {
        "bad_setting": _error(plan({"section": 8, "settings": {"seeds": 99}})),
        "unknown_setting": _error(plan({"section": 3, "settings": {"beam": 2}})),
        "unknown_field": _error(plan({"section": 3, "beams": 2})),
        "top_k_past_vocabulary": _error(plan({"section": 3, "settings": {"top_k": 100000}})),
        "past_the_context": _error(plan({"section": 3, "settings": {"prompt_length": 64}})),
        "prompt_too_short": _error(plan({"section": 2, "text": "ab"})),
        "step_not_saved": _error(plan({"section": 3, "step": 999999})),
        "run_not_in_lab": _error(client.post("/api/inference/plan", json={"section": 3, "run_id": "f" * 12})),
        "section_without_a_job": _error(plan({"section": 7})),
    }
    with monkeypatch.context() as patch:
        patch.setattr(limits, "predicted_seconds", lambda *args: 10000.0)
        refused["limit_past_the_ceiling"] = _error(plan({"section": 6}))
    with monkeypatch.context() as patch:
        patch.setattr(store, "MAX_RECORDS", store.kept(lab.data_dir)["records"])
        no_room = plan({"section": 3})
        assert no_room.status_code == 200 and no_room.json()["room"], no_room.text
        refused["no_room"] = no_room.json()
    return refused


def _hold(patch, module, name: str):
    """Hold `module.name` until released: returns (reached, release)."""
    reached, release = threading.Event(), threading.Event()
    original = getattr(module, name)

    def held(*args, **kwargs):
        reached.set()
        assert release.wait(120), f"{name} was never released"
        return original(*args, **kwargs)

    patch.setattr(module, name, held)
    return reached, release


def _stages(lab, run_id: str, monkeypatch):
    """A section's status at each stage while it runs, Stop pressed while measuring, and the refusals meanwhile."""
    client = lab.client
    stages, refused = {}, {}
    with monkeypatch.context() as patch:
        holds = {"opening": _hold(patch, jobs, "open_step"),
                 "reading held-back text": _hold(patch, jobs, "held_back_rows"),
                 "measuring": _hold(patch, host, "run_section")}
        job_id = client.post("/api/inference/jobs", json={"section": 3, "run_id": run_id}).json()["job_id"]
        for stage, (reached, release) in holds.items():
            assert reached.wait(120), stage
            stages[stage] = client.get(f"/api/inference/jobs/{job_id}").json()
            assert stages[stage]["stage"] == stage and stages[stage]["state"] == "running"
            if stage == "measuring":
                refused["busy"] = _error(client.post("/api/inference/jobs", json={"section": 5, "run_id": run_id}))
                setup = client.get("/api/inference/setup").json()
                # The page follows a running section it did not start by this ID.
                assert setup["busy"]["job"] == {"id": job_id, "section": 3}
                stopped = client.post(f"/api/inference/jobs/{job_id}/stop")
                assert stopped.status_code == 200
            release.set()
        status = _wait(client, job_id)
    assert status["state"] == "cancelled", status
    with monkeypatch.context() as patch:
        patch.setattr(lab.app.state.edge, "busy", lambda: True)
        refused["excluded"] = _error(client.post("/api/inference/jobs", json={"section": 5, "run_id": run_id}))
        refused["excluded_setup"] = client.get("/api/inference/setup").json()["busy"]
    return stages, status, refused, {"busy": setup["busy"]}


def _timeouts(lab, run_id: str, monkeypatch) -> dict:
    """A section stopped at its limit, with the machine busy, not busy, and not reporting its load."""
    original = host.run_section
    out = {}
    for name, load in (("busy", [99.0, 80.0, 70.0]), ("not_busy", [0.5, 0.4, 0.3]), ("load_unknown", None)):
        with monkeypatch.context() as patch:
            patch.setattr(host, "run_section", lambda *args, **kwargs: original(*args, **{**kwargs, "timeout": 0.05}))
            patch.setattr(jobs, "load_average", lambda load=load: load)
            started = lab.client.post("/api/inference/jobs", json={"section": 6, "run_id": run_id})
            out[name] = _wait(lab.client, started.json()["job_id"])
        assert out[name]["state"] == "failed" and out[name]["error"]["code"] == "inference_timeout", out[name]
    return out


NO_RESULT = "import sys\nsys.stdout.buffer.write(b'I'); sys.stdout.buffer.flush(); sys.stdin.buffer.read()\n"


def _failures(lab, run_id: str, monkeypatch) -> dict:
    """A section that failed, for each kind of reason: the person's data, the child, the record's bounds."""
    original = host.run_section
    cases = {
        "private_unconfirmed": lambda patch: patch.setattr(bench, "is_private", lambda run: True),
        "child_wrote_no_result": lambda patch: patch.setattr(
            host, "run_section", lambda *args, **kwargs: original(*args, **kwargs,
                                                                   program=[sys.executable, "-c", NO_RESULT])),
        "record_too_large": lambda patch: patch.setattr(store, "MAX_RECORD_BYTES", 1000),
        "no_room": lambda patch: patch.setattr(store, "MAX_RECORDS", store.kept(lab.data_dir)["records"]),
        "no_held_back": _held_back_gone,
    }
    out = {}
    for name, arrange in cases.items():
        with monkeypatch.context() as patch:
            arrange(patch)
            started = lab.client.post("/api/inference/jobs", json={"section": 5, "run_id": run_id})
            out[name] = _wait(lab.client, started.json()["job_id"])
        assert out[name]["state"] == "failed", out[name]
    return out


def facts(made: dict) -> dict:
    """What must be the same on any machine: states, sections, settings, prompt sources and counts."""
    records = made["records"]
    nine = records["9"]["result"]
    return {
        "job": (made["job_completed"]["state"], made["job_completed"]["stage"], made["job_completed"]["section"]),
        "sections": sorted(records),
        "settings": {number: record["settings"] for number, record in records.items()},
        "sources": {number: record["prompt"]["source"] for number, record in records.items()},
        "repetitions": {number: len(record["result"].get("repetitions", [])) for number, record in records.items()},
        "plan": (made["plan"]["section"], made["plan"]["settings"]),
        "distribution": (made["distribution"]["prompt"]["source"], made["distribution"]["vocab_size"],
                         len(made["distribution"]["logits"])),
        "feasible": nine["feasibility"]["feasible"], "tally": nine["tally"],
        "records": len(made["record_list"]), "storage": len(made["storage"]),
        "plan_refused": {name: (reply.get("status"), reply.get("error", {}).get("code"), reply.get("room") is not None)
                         for name, reply in made["plan_refused"].items()},
        "stages": {name: (status["state"], status["stage"]) for name, status in made["job_stages"].items()},
        "stopped": made["job_stopped"]["state"],
        "start_refused": {name: reply.get("error", {}).get("code") for name, reply in made["start_refused"].items()},
        "timed_out": {name: (status["state"], status["error"]["code"])
                      for name, status in made["job_timed_out"].items()},
        "failed": {name: (status["state"], status["error"]["code"]) for name, status in made["job_failed"].items()},
        "devices": (made["setup"]["devices"][0], made["setup_without_mps"]["devices"]),
        "distribution_refused": {name: (reply["status"], reply["error"]["code"])
                                 for name, reply in made["distribution_refused"].items()},
        "ollama": ([entry["name"] for entry in made["ollama"]["look"]["installed"]],
                   made["ollama"]["completed"]["state"], made["ollama"]["completed"]["result"]["tally"],
                   made["ollama"]["look_none"]["installed"], made["ollama"]["look_refused"]["error"]["code"],
                   made["ollama"]["failed"]["error"]["code"], made["ollama"]["start_refused"]["error"]["code"]),
    }


def fields(made: dict) -> dict:
    """The field names the screen reads."""
    return {key: names(value) for key, value in made.items() if key not in ("about", "runs")}


def test_the_web_fixture_is_made_by_the_server_through_its_routes(trained_run, trained_lab, monkeypatch):
    runs = {"char": trained_run, "bpe": _bpe_run(trained_run, trained_lab)}
    made = _make(trained_lab, runs, monkeypatch)
    found = facts(made)
    assert found["job"] == ("completed", "saving", 2)
    assert found["feasible"] is True and found["tally"]["forced"]["cut_off"] == 0
    assert found["tally"]["forced"]["valid"] == found["tally"]["replies"] == 2
    assert found["stages"] == {stage: ("running", stage) for stage in ("opening", "reading held-back text",
                                                                        "measuring")}
    assert found["stopped"] == "cancelled"
    assert found["start_refused"] == {"busy": "inference_busy", "excluded": "inference_excluded",
                                      "excluded_setup": None}
    assert made["start_refused"]["excluded_setup"] == {"section": False, "job": None,
                                                       "excluded": "A speed, size and quality bench is running"}
    assert made["setup_while_measuring"]["busy"]["section"] is True
    assert made["setup_while_measuring"]["busy"]["job"]["section"] == 3
    assert "The machine was busy" in made["job_timed_out"]["busy"]["error"]["message"]
    assert "The machine was not busy" in made["job_timed_out"]["not_busy"]["error"]["message"]
    assert "does not report its load" in made["job_timed_out"]["load_unknown"]["error"]["message"]
    assert found["failed"] == {"private_unconfirmed": ("failed", "private_training_data"),
                               "child_wrote_no_result": ("failed", "inference_failed"),
                               "record_too_large": ("failed", "inference_record_too_large"),
                               "no_room": ("failed", "inference_no_room"),
                               "no_held_back": ("failed", "inference_no_held_back")}
    assert found["devices"] == ("cpu", ["cpu"])
    assert found["distribution_refused"] == {"no_held_back": (409, "inference_no_held_back")}
    assert "no longer in the lab" in made["job_failed"]["no_held_back"]["error"]["message"]
    assert {name: code for name, (_status, code, _room) in found["plan_refused"].items()} == {
        "bad_setting": "inference_bad_request", "unknown_setting": "inference_bad_request",
        "unknown_field": "invalid_request", "top_k_past_vocabulary": "inference_bad_request",
        "past_the_context": "inference_too_long", "prompt_too_short": "inference_prompt_too_short",
        "step_not_saved": "inference_step_unavailable", "run_not_in_lab": "inference_run_unavailable",
        "section_without_a_job": "inference_bad_request", "limit_past_the_ceiling": "inference_too_long",
        "no_room": None}
    assert "minutes a section may take" in made["plan_refused"]["limit_past_the_ceiling"]["error"]["message"]
    text = json.dumps(made)
    assert "valid JSON" not in text and "identical" not in text.lower()
    # No machine path: the test's scratch folders name the machine and its user.
    assert "pytest-of-" not in text and str(Path.home()) not in text and "/var/folders/" not in text
    assert str(trained_lab.data_dir) not in text and str(trained_lab.data_dir.parent.name) not in text
    if os.environ.get("MODELLAB_WRITE_INFERENCE_FIXTURE") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    assert facts(saved) == found
    assert fields(saved) == fields(made)
    # The sampling reference is the server's arithmetic on the saved logits: cut sets exactly,
    # numbers within `same_reference`'s bound (torch's float64 exp differs between platforms).
    assert same_reference(saved["sampling_reference"]["columns"], reference(saved["distribution"]["logits"], COLUMNS))
    assert same_reference(saved["sampling_reference"]["ties"]["settings"], reference(TIES, TIE_SETTINGS))
    assert same_reference(saved["sampling_reference"]["random"], random_reference())
