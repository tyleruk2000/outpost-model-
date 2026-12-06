"""The by-hand programs in examples/reproduce_by_hand print what the screens show.

docs/reproduce-by-hand.md tells a learner to run these programs beside the Model
microscope, Follow one example and the Outpost recorder. Each test here runs one as a
saved file in a fresh Python, with only the arguments the guide names, and compares
what it prints with the routes those screens call for the same selection. The
bundled Coding laboratory program is rerun against the output the screen shows.
"""

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import TINY_RUN_CONFIG
from test_runs_api import sample_config, start, wait_for_status

from modellab.recorder.capture import CaptureStore

SERVER = Path(__file__).resolve().parents[1]
EXAMPLES = SERVER.parent / "examples"
FOLDER = EXAMPLES / "reproduce_by_hand"


@pytest.fixture(scope="module")
def run(trained_lab) -> dict:
    """A default GPT with full checkpoints at 2 and 4, so a saved step has a next update."""
    config = sample_config(trained_lab, **{**{k: TINY_RUN_CONFIG[k] for k in ("n_layer", "n_head", "n_embd")},
                                           "steps": 4, "checkpoint_interval": 2, "eval_interval": 2, "warmup_steps": 1,
                                           "batch_size": 4})  # the Follow capture takes up to 4 rows
    finished = wait_for_status(trained_lab.client, start(trained_lab, config)["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    assert 2 in finished["checkpoints"]
    return finished


def program(name: str, *arguments) -> list[str]:
    """Run examples/reproduce_by_hand/<name>.py as the guide says: from the server folder."""
    env = {key: value for key, value in os.environ.items() if key != "MODELLAB_DATA"}
    done = subprocess.run([sys.executable, str(FOLDER / f"{name}.py"), *map(str, arguments)], cwd=SERVER, env=env,
                          capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def numbers(line: str) -> list[float]:
    """Every number on a printed line, after its label."""
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", line.partition(":")[2])]


def post(lab, path: str, body: dict) -> dict:
    response = lab.client.post(path, json=body)
    assert response.status_code in (200, 202), response.text  # 202: a background job has started
    return response.json()


def source(lab, run: dict, step: int) -> dict:
    """The pinned save every microscope request names, as the screen gets it from model-state."""
    state = post(lab, f"/api/runs/{run['id']}/model-state", {"step": step, "confirm_private": False})
    return {"run_id": run["id"], "step": step, "expected_revision": state["revision"], "confirm_private": False}


def tokeniser_sha256(lab, run: dict, step: int) -> str:
    return post(lab, f"/api/runs/{run['id']}/model-state", {"step": step, "confirm_private": False})["tokeniser"]["sha256"]


def training_ids(lab, run: dict) -> list[int]:
    config = run["config"]
    folder = lab.data_dir / "datasets" / config["dataset_id"] / "encoded" / config["tokeniser_id"]
    manifest = json.loads((folder / "manifest.json").read_text())
    data = b"".join((folder / shard["file"]).read_bytes() for shard in manifest["splits"]["train"]["shards"])
    return list(memoryview(data).cast("H"))


def test_the_microscope_program_prints_the_microscope_numbers(trained_lab, run):
    step, position, layer, head = 4, 5, 1, 1
    ids = training_ids(trained_lab, run)[:12]
    printed = program("microscope", trained_lab.data_dir, run["id"], step, ",".join(map(str, ids)), position, layer, head)
    pinned = source(trained_lab, run, step)

    window = post(trained_lab, "/api/model-tensors/window", {"primary": pinned, "name": "tok_emb.weight", "array": "weight",
                                                              "row": 0, "column": 0, "rows": 8, "columns": 8})["primary"]
    assert numbers(printed[0]) == [window["values"][0]]
    stats = window["statistics"]
    assert numbers(printed[1]) == [stats["minimum"], stats["maximum"]]
    assert numbers(printed[2]) == pytest.approx([stats["mean"], stats["population_stddev"]], rel=1e-9)
    row = post(trained_lab, "/api/model-tensors/window", {"primary": pinned, "name": "tok_emb.weight", "array": "weight",
                                                           "row": ids[0], "column": 0, "rows": 1, "columns": 8})["primary"]
    assert numbers(printed[3]) == row["values"]

    observe = {"primary": pinned, "input": {"kind": "ids", "ids": ids, "tokeniser_sha256": tokeniser_sha256(trained_lab, run, step)}, "position": position, "window_policy": "require_fit"}
    attention = post(trained_lab, "/api/model-prompt/observe", {**observe, "view": {"kind": "attention", "layer": layer, "head": head}})
    weights = attention["primary"]["evidence"]["weights"][position][: position + 1]
    assert numbers(printed[4]) == pytest.approx(weights, abs=1e-6)
    prediction = post(trained_lab, "/api/model-prompt/observe", {**observe, "view": {"kind": "prediction"}})
    chance = prediction["primary"]["evidence"]["probabilities"][ids[position + 1]]
    assert numbers(printed[5]) == pytest.approx([chance, -math.log(chance)], abs=1e-6)

    ticket = post(trained_lab, "/api/model-token-frequencies/start", {"source": pinned, "split": "train", "scope": "exact"})
    request = {"source": pinned, "split": "train", "scope": "exact", "token": ticket["token"]}
    deadline = time.monotonic() + 60
    while post(trained_lab, "/api/model-token-frequencies/status", request)["state"] != "ready":
        assert time.monotonic() < deadline, "the count did not finish"
        time.sleep(0.05)
    counted = post(trained_lab, "/api/model-token-frequencies/result", request)
    assert numbers(printed[6]) == [counted["counts"][ids[position + 1]], counted["observed_ids"]]


def test_the_follow_program_prints_the_captured_update(trained_lab, run):
    step, width = 2, 16
    printed = program("follow_one_example", trained_lab.data_dir, run["id"], step, 0, width)
    pinned = source(trained_lab, run, step)
    first = training_ids(trained_lab, run)[0]
    ticket = post(trained_lab, "/api/model-debugger/start-window", {
        "source": pinned, "include_arithmetic": True, "chosen_window": {"version": 1, "start": 0, "width": width},
        "probe": {"name": "tok_emb.weight", "row": first, "column": 0, "rows": 1, "columns": 8,
                  "layer": 0, "head": 0, "batch_row": 0, "position": 0},
    })
    deadline = time.monotonic() + 120
    while (status := post(trained_lab, "/api/model-debugger/status", {"source": pinned, "token": ticket["token"]}))["phase"] != "ready":
        assert status["error"] is None and time.monotonic() < deadline, status
        time.sleep(0.1)
    record = status["capture"]["record"]
    st7, st8, block, dot, neuron, chance, loss, gradient, adamw, change, after = map(numbers, printed)
    near = {"abs": 1e-5}
    assert st7[0] == record["embedding"]["token_values"][0]
    assert st8[0] == pytest.approx(record["forward"]["residual_in"][0], **near)
    assert block == pytest.approx(record["forward"]["residual_out"], **near)
    assert dot[0] == pytest.approx(record["arithmetic"]["dot_products"][0], **near)
    assert dot[2] == pytest.approx(record["arithmetic"]["scaled_scores"][0], **near)
    target = record["prediction"]["target"]
    assert chance == pytest.approx([record["prediction"]["logits"][target], record["prediction"]["target_probability"]], **near)
    assert loss == pytest.approx([record["loss"]["per_position"][0][0], record["loss"]["mean_nats"]], **near)
    assert gradient == pytest.approx([record["gradient"]["norm_before"], record["gradient"]["scale"]], rel=1e-5)
    adam = record["optimiser"]
    assert adamw[0] == pytest.approx(adam["learning_rate"], rel=1e-12)
    assert adamw[1:] == pytest.approx([adam["arithmetic"]["decayed_term"], adam["arithmetic"]["adaptive_term"]], rel=1e-4)
    assert change[0] == pytest.approx(record["weights"]["maximum_absolute_change"], rel=1e-4)
    assert after[0] == pytest.approx(record["evaluation"]["mean_nats"], **near)


def test_the_recorder_program_prints_the_recorded_sizes_and_token_totals(trained_lab, tmp_path):
    store = CaptureStore(trained_lab.data_dir / "captures")
    session = store.create("authored-by-hand", {"model": "authored-fixture:local", "source_revision": "Authored fixture"})
    session.begin("one", "Café hours?")
    connection = object()
    session.attach(connection)
    body = json.dumps({"messages": [{"role": "user", "content": "Café hours?"}]}, ensure_ascii=False).encode()
    exchange = session.start_exchange(connection, "POST", "/api/chat", body)
    exchange.headers(200)
    reply = (b'{"message":{"content":"16:30"},"done":false}\n'
             b'{"done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":3}\n')
    exchange.write(reply)
    exchange.finish("complete", None, {"usage": {"prompt_eval_count": 12, "eval_count": 3}, "terminal_observed": True,
                                       "stop_reason": "stop"})
    session.detach(connection)
    session.finish("one", "complete")

    printed = program("recorder_exchange", trained_lab.data_dir / "captures" / "authored-by-hand")
    shown = trained_lab.client.get("/api/recorder/sessions/authored-by-hand").json()
    [recorded] = shown["capture"]["exchanges"]
    assert numbers(printed[0]) == [recorded["request_bytes"], recorded["response_bytes"]] == [len(body), len(reply)]
    assert numbers(printed[1]) == [recorded["usage"]["prompt_eval_count"], recorded["usage"]["eval_count"]]
    assert printed[2] == "visible reply: 16:30"


def test_the_coding_laboratory_program_prints_its_recorded_output():
    """The numbers on the Coding laboratory screen come from this program, recorded once; rerun it."""
    recorded = json.loads((EXAMPLES / "coding-laboratory" / "tiny_model.output.json").read_text())
    done = subprocess.run([sys.executable, "-I", str(EXAMPLES / "coding-laboratory" / "tiny_model.py")],
                          capture_output=True, text=True, timeout=60, check=True)
    for now, then in zip(done.stdout.splitlines(), recorded["stdout"].splitlines(), strict=True):
        assert now.partition(":")[0] == then.partition(":")[0]
        assert numbers(now) == pytest.approx(numbers(then), abs=1e-6), (now, then)
