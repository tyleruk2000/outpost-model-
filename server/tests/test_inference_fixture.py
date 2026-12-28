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
tie order (probability, then score, then id).

Without `MODELLAB_WRITE_INFERENCE_FIXTURE=1` everything is made again and compared with
the saved file: the same facts (states, sections, settings, counts) and the same field
names everywhere the screen reads, and the sampling reference recomputed from the saved
logits exactly. Timings are not compared: they are measurements. With it the file is
written:

    cd server && MODELLAB_WRITE_INFERENCE_FIXTURE=1 uv run --offline pytest tests/test_inference_fixture.py -q -n0
"""

import json
import os
import socket
from pathlib import Path

import pytest
import torch

from conftest import TINY_RUN_CONFIG, fit_bpe_tokeniser, train_to_completion, wait_until
from modellab.inference import jobs, sampling_lab
from test_edge_fixture import names

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "inference" / "inferenceFixture.json"
SHORT = {2: 1, 3: 1, 5: 1, 6: 1}
ABOUT = ("Made by the lab's own server code (server/tests/test_inference_fixture.py) through its real routes: one "
         "record of each measured section, on two tiny GPTs trained in the tests on the built-in sample (a "
         "character tokeniser, and a byte-pair tokeniser of 300 tokens for section 9), with one repetition after "
         "the warm-up instead of the lab's 5 (3 for section 6) and small settings, to keep the test short. Every "
         "time and load average is what the code measured on the machine that made this file, under whatever else "
         "it was doing; none is a figure about a real model. Nothing was sent to Ollama. Remake it with "
         "MODELLAB_WRITE_INFERENCE_FIXTURE=1.")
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


def _make(lab, runs: dict) -> dict:
    client = lab.client
    out = {"about": ABOUT, "real_model": False, "runs": {kind: run["id"] for kind, run in runs.items()}}
    out["setup"] = client.get("/api/inference/setup").json()
    out["plan"] = client.post("/api/inference/plan", json={"section": 3, "run_id": runs["char"]["id"]}).json()
    out["distribution"] = client.post("/api/inference/distribution", json={"run_id": runs["char"]["id"]}).json()
    out["sampling_reference"] = {"columns": reference(out["distribution"]["logits"], COLUMNS),
                                 "ties": {"logits": TIES, "settings": reference(TIES, TIE_SETTINGS)}}
    out["records"] = {}
    for section, kind, settings in SECTIONS:
        started = client.post("/api/inference/jobs", json={"section": section, "run_id": runs[kind]["id"],
                                                            "settings": settings})
        assert started.status_code == 200, started.text
        job_id = started.json()["job_id"]
        if section == 2:
            out["job_running"] = client.get(f"/api/inference/jobs/{job_id}").json()
        status = _wait(client, job_id)
        assert status["state"] == "completed", status
        if section == 2:
            out["job_completed"] = status
        out["records"][str(section)] = client.get(f"/api/inference/records/{status['record_id']}").json()
    out["record_list"] = client.get("/api/inference/records").json()
    out["storage"] = client.get("/api/deletions/inference-record").json()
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
    }


def fields(made: dict) -> dict:
    """The field names the screen reads."""
    return {key: names(value) for key, value in made.items() if key not in ("about", "runs")}


def test_the_web_fixture_is_made_by_the_server_through_its_routes(trained_run, trained_lab):
    runs = {"char": trained_run, "bpe": _bpe_run(trained_run, trained_lab)}
    made = _make(trained_lab, runs)
    found = facts(made)
    assert found["job"] == ("completed", "saving", 2)
    assert found["feasible"] is True and found["tally"]["forced"]["cut_off"] == 0
    assert found["tally"]["forced"]["valid"] == found["tally"]["replies"] == 2
    text = json.dumps(made)
    assert "valid JSON" not in text and "identical" not in text.lower()
    if os.environ.get("MODELLAB_WRITE_INFERENCE_FIXTURE") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and saved["real_model"] is False
    assert facts(saved) == found
    assert fields(saved) == fields(made)
    # The sampling reference is the server's arithmetic on the saved logits, exactly.
    assert saved["sampling_reference"]["columns"] == reference(saved["distribution"]["logits"], COLUMNS)
    assert saved["sampling_reference"]["ties"]["settings"] == reference(TIES, TIE_SETTINGS)
