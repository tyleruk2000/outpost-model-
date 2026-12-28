"""Snippets: the "Reproduce this in Python" programs print what their panels show.

Every case asks `POST /api/snippets/{name}` for a program, runs it in a separate
Python (one subprocess for all of them, each program in a namespace of its own, so a
failure names its case), parses what it prints, and compares it with what the panel's
own route answers for the same inputs, to within `TOLERANCE`. The cases cover what
changes the code a template writes: a model with break-it switches off (no MLP, no
position table, no layer norm), a snapshot and a full checkpoint, a prompt as text and
as ids, switched-off parts, and every step of the walkthrough. `SCREEN_CASES` ask as the
screens ask, with every field the panel holds and null for a choice not made yet.
"""

import ast
import os
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import pytest
from conftest import TINY_RUN_CONFIG, copy_trained_run, running_lab
from test_runs_api import start, wait_for_status

from modellab.inspect import neurons
from modellab.tokenisers.store import load_tokeniser
from modellab.training import loop
from modellab.training.runs import RunStore
from modellab.snippets.templates import MAX_TEXT_CHARS, OPERATIONS

SERVER = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-3
PROMPT = "First Citizen:\nBefore we"
LONG_TEXT = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n\n"
    "First Citizen:\nYou are all resolved rather to die than to famish?\n\nAll:\nResolved. resolved.\n"
)
QUOTED_PROMPT = 'Single and double quotes, \'\'\' and """, a backslash \\ and {braces}.\nSecond line.'
ALLOWED_IMPORTS = {"modellab.lab", "torch", "math", "json"}


# The runs: the shared trained run, and one built without parts, with snapshots.


@pytest.fixture(scope="module")
def runs(trained_lab, trained_run, bpe_run) -> dict:
    """`full`: every part, a checkpoint at 30; `bare`: no MLP, no position table and no
    layer norm, checkpoints at 10 and 20 and snapshots at 5 and 15. The full run's
    neuron index is built (from a few windows), for the neuron's raises and lowers."""
    config = {**TINY_RUN_CONFIG, "dataset_id": trained_run["config"]["dataset_id"],
              "tokeniser_id": trained_run["config"]["tokeniser_id"], "steps": 20, "warmup_steps": 2,
              "eval_interval": 10, "checkpoint_interval": 10, "snapshot_interval": 5,
              "use_mlp": False, "use_position": False, "use_layer_norm": False}
    bare = wait_for_status(trained_lab.client, start(trained_lab, config)["id"], "finished", "failed")
    assert bare["status"] == "finished", bare["error"]
    assert bare["snapshots"] == [5, 15] and bare["checkpoints"] == [10, 20]
    # A valid small vocabulary, with look-ahead and replacement instead of residual addition.
    dataset = post(trained_lab, "/api/datasets", {"name": "Two characters", "sources": [
        {"type": "text", "title": "Letters", "text": "ab" * 2048},
    ]})
    tokeniser = post(trained_lab, "/api/tokenisers", {"type": "char", "dataset_id": dataset["id"]})
    config = {**TINY_RUN_CONFIG, "dataset_id": dataset["id"], "tokeniser_id": tokeniser["id"],
              "steps": 2, "eval_interval": 1, "warmup_steps": 1, "n_embd": 8,
              "use_residual": False, "use_causal_mask": False}
    with pytest.MonkeyPatch.context() as patch:
        # Record non-default settings, then run the copied programs after the defaults return.
        patch.setattr(loop, "SAMPLE_TOKENS", 7)
        patch.setattr(loop, "SAMPLE_TEMPERATURE", 0.55)
        small = wait_for_status(trained_lab.client, start(trained_lab, config)["id"], "finished", "failed")
    assert small["status"] == "finished", small["error"]
    causal = wait_for_status(trained_lab.client, start(trained_lab, {**config, "use_residual": True, "use_causal_mask": True})["id"], "finished", "failed")
    assert causal["status"] == "finished", causal["error"]
    # An old evaluation with a retained sample but no generation settings or weights.
    store = RunStore(trained_lab.data_dir)
    legacy = store.create("gpt", config)
    store.append_metric(legacy.id, {
        "type": "run.eval", "step": 1, "sample": "saved before settings were recorded", "train_loss": 2, "val_loss": 2,
    })
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(neurons, "MAX_WINDOWS", 20)
        for run in (trained_run, small):
            response = trained_lab.client.post(f"/api/runs/{run['id']}/neurons/build", json={})
            assert response.status_code == 200, response.json()
            deadline = time.monotonic() + 60
            while trained_lab.client.get(f"/api/runs/{run['id']}/neurons/status").json()["state"] == "building":
                assert time.monotonic() < deadline, "the neuron index did not build"
                time.sleep(0.05)
    return {"full": trained_run, "bare": bare, "bpe": bpe_run, "small": small, "causal": causal, "legacy": {"id": legacy.id, "steps_available": []}}


def post(lab, path: str, body: dict) -> dict:
    response = lab.client.post(path, json=body)
    assert response.status_code == 200, response.json()
    return response.json()


# What the programs print, and comparing it with the routes.


def parse(output: str) -> dict:
    """Each printed `label: value` line as {label: value}, minus infinity allowed."""
    found = {}
    for line in output.splitlines():
        label, _, value = line.partition(": ")
        assert label not in found, f"Repeated output label: {label}"
        found[label] = eval(value, {"__builtins__": {}, "inf": math.inf})
    return found


def close(got, want, path="value") -> None:
    """`got` equals `want` to within TOLERANCE, number by number; None in `want` is minus infinity."""
    if want is None:
        assert got == -math.inf, f"{path}: {got!r} is not minus infinity"
    elif isinstance(want, (list, tuple)):
        assert isinstance(got, (list, tuple)) and len(got) == len(want), f"{path}: {got!r} against {want!r}"
        for index, (one, other) in enumerate(zip(got, want, strict=True)):
            close(one, other, f"{path}[{index}]")
    elif isinstance(want, float) or isinstance(got, float):
        assert got == pytest.approx(want, abs=TOLERANCE), f"{path}: {got!r} against {want!r}"
    else:
        assert got == want, f"{path}: {got!r} against {want!r}"


def pairs(candidates: list[dict]) -> list[tuple]:
    return [(c["id"], c["text"], c["prob"]) for c in candidates]


def stream(lab, body: dict) -> list[dict]:
    """The steps `/api/generate` streams for `body`."""
    with lab.client.stream("POST", "/api/generate", json=body) as response:
        assert response.status_code == 200
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    assert "done" in events[-1], events[-1]
    return events[:-1]


# The cases: (name, run, request, check). `check(printed, lab, run, body)` asks the
# panel's route and compares.


def tokens_output(shown):
    ids = [token["id"] for token in shown["tokens"]]
    position = shown["position"]
    return {
        "ids": ids,
        "tokens": (len(ids), shown["arch"]["block_size"]),
        "chosen": (position, ids[position], shown["tokens"][position]["text"]),
    }


def check_tokens(printed, lab, run, body):
    shown = post(lab, "/api/inspect", {**body, "parts": []})
    for label, value in tokens_output(shown).items():
        close(printed[label], value)


def check_embeddings(printed, lab, run, body):
    shown = post(lab, "/api/inspect", {**body, "parts": ["embeddings"]})
    p, vectors = shown["position"], shown["embeddings"]
    close(printed["token"], vectors["token"][p])
    if vectors["position"] is None:
        assert "position" not in printed and "sum" not in printed
    else:
        close(printed["position"], vectors["position"][p])
        close(printed["sum"], vectors["sum"][p])


def check_neighbours(printed, lab, run, body):
    shown = post(lab, "/api/inspect", {**body, "parts": []})
    token = shown["tokens"][shown["position"]]["id"]
    near = post(lab, f"/api/runs/{run['id']}/neighbours", {"step": body.get("step"), "token_id": token, "k": 10})
    close(printed["nearest"], [(n["text"], n["similarity"]) for n in near])


def check_vocab_map(printed, lab, run, body):
    shown = post(lab, "/api/inspect", {**body, "parts": []})
    step = body.get("step") or run["steps_available"][-1]
    points = lab.client.get(f"/api/runs/{run['id']}/vocab-map", params={"step": step}).json()
    token = shown["tokens"][shown["position"]]["id"]
    close(printed["point"], [points[token]["x"], points[token]["y"]])
    close(printed["points"], [(point["id"], point["text"], point["x"], point["y"]) for point in points])


def check_attention_row(printed, lab, run, body):
    shown = post(lab, "/api/inspect", {**body, "parts": ["attention_row"]})
    row = shown["attention_row"][body.get("layer", 0)][body.get("head", 0)]
    close(printed["attention"], row)
    index = max(range(len(row)), key=lambda i: (row[i], -i))
    token = shown["tokens"][index]
    close(printed["strongest"], (index, token["id"], token["text"]))
    if body.get("ids") == [48, 49]:
        assert row == [0.5, 0.5]


def check_attention_grid(printed, lab, run, body):
    shown = post(lab, "/api/inspect", {**prompt_of(body), "parts": ["attention_row"]})
    expected = {f"layer {layer} head {head}": row for layer, heads in enumerate(shown["attention_row"])
                for head, row in enumerate(heads)}
    assert list(printed) == list(expected)
    for label, row in expected.items():
        close(printed[label], row)


def check_logit_lens(printed, lab, run, body):
    shown = post(lab, "/api/inspect", {**body, "parts": ["layers"]})
    layers = shown["layers"]
    for stage, (guesses, trace) in enumerate(zip(layers["lens"], layers["answer"]["trace"], strict=True)):
        norms = layers["resid_norm"][stage]
        close(printed[f"stage {stage} guesses"], pairs(guesses))
        close(printed[f"stage {stage} answer"], (layers["answer"]["token"]["id"], trace["rank"], trace["prob"]))
        close(printed[f"stage {stage} size"], (norms[shown["position"]], sum(norms) / len(norms)))


def check_odds(printed, lab, run, body):
    fields = {key: body[key] for key in ("temperature", "top_k", "ablation") if key in body}
    shown = post(lab, "/api/inspect", {**prompt_of(body), "parts": ["odds"], **fields})
    close(printed["raw"], pairs(shown["odds"]["raw"]))
    close(printed["adjusted"], pairs(shown["odds"]["adjusted"]))


def check_ablation(printed, lab, run, body):
    settings = {key: body[key] for key in ("ablation", "temperature", "top_k") if key in body}
    shown = post(lab, "/api/inspect", {**prompt_of(body), "parts": ["odds"], **settings})
    close(printed["adjusted"], pairs(shown["odds"]["adjusted"]))
    close(printed["switched off"], pairs(shown["odds"]["raw"]))
    close(printed["whole model"], pairs(shown["odds"]["baseline"]))


def check_patch(printed, lab, run, body):
    """Against the lesson's own hooks (`interventions/hooks.py`) on a copy of the model.
    `test_interventions_reproduce.py` compares the program with a saved map's numbers."""
    import copy

    from modellab.interventions.hooks import Patch, capture, patched_logits
    from modellab.interventions.metric import margin, restored_share
    from modellab.lab import open_lab

    model = copy.deepcopy(open_lab(lab.data_dir).load(run["id"], step=body["step"]).model).eval()
    site = body["patch"]
    a, b = site["answers"]
    clean, corrupted = capture(model, body["ids"]), capture(model, site["corrupted_ids"])
    head = body.get("head") if site["kind"] == "head" else None
    patched = patched_logits(model, site["corrupted_ids"], clean,
                             [[Patch(site["kind"], body["layer"], tuple(site["positions"]), head)]])[0]
    good, bad, moved = margin(clean.logits, a, b), margin(corrupted.logits, a, b), margin(patched, a, b)
    close(printed["clean margin"], good)
    close(printed["corrupted margin"], bad)
    close(printed["patched margin"], moved)
    close(printed["restored share"], restored_share(moved, clean=good, corrupted=bad))


def check_attribution(printed, lab, run, body):
    shown = post(lab, "/api/inspect/attribution", {**prompt_of(body), "candidate": body.get("candidate")})
    for contribution in shown["contributions"]:
        component = contribution["component"]
        label = {
            "embed": "embeddings",
            "head": f"layer {component['layer']} head {component['head']}",
            "attn_bias": f"layer {component['layer']} attention bias",
            "mlp": f"layer {component['layer']} MLP",
        }[component["kind"]]
        close(printed[label], contribution[body.get("measure", "logit")], label)
    if body.get("measure") == "logit_minus_mean":
        assert len(printed) == len(shown["contributions"])
        return
    assert len(printed) == len(shown["contributions"]) + 2
    close(printed["bias"], shown["bias"])
    close(printed["logit"], shown["logit"])


def check_surprise(printed, lab, run, body):
    request = {key: body[key] for key in ("run_id", "step", "text", "ids", "run2", "step2") if key in body}
    shown = post(lab, "/api/inspect/surprise", request)
    close(printed["mean loss"], shown["mean_loss"])
    close(printed["perplexity"], shown["perplexity"])
    close(printed["uniform loss"], shown["uniform_loss"])
    tokens = shown["tokens"]
    scored = [(i, t) for i, t in enumerate(tokens) if t["loss"] is not None]
    expected = sorted(scored, key=lambda pair: (-pair[1]["loss"], pair[0]))[:10]  # the panel's ten hardest
    close(printed["most surprising"], [(i, t["token"]["text"], t["loss"]) for i, t in expected])
    if body.get("selected") is not None:  # the screen sends null when no token is chosen
        i = body["selected"]
        for label, rows in (("chosen", tokens), ("second chosen", shown["second"])):
            if rows is None:
                continue
            row = rows[i]
            got = printed[label]
            assert got["index"] == i and got["token"] == row["token"]
            for field in ("context", "rank", "expected"):
                assert got[field] == row[field]
            for key in ("loss", "prob"):
                if row[key] is None:
                    assert got[key] is None
                else:
                    close(got[key], row[key])
            if i:
                close(got["bits"], row["loss"] / math.log(2))
        if i == 3 and body.get("step") == 5:
            assert i not in [index for index, _ in expected[:5]]
    for label, rows in (("losses in nats", tokens), ("second losses in nats", shown["second"])):
        if rows is not None:
            assert printed[label][0] is None
            close(printed[label][1:], [t["loss"] for t in rows[1:]])
    if shown["second"] is not None:
        sign = -1 if body.get("run2", run["id"]) == run["id"] and body["step2"] < body["step"] else 1
        close(printed["second mean loss"], shown["second_mean_loss"])
        close(printed["mean change in nats"], sign * shown["difference_mean"])
        if body.get("selected"):
            i = body["selected"]
            close(printed["chosen change in nats"], sign * (shown["second"][i]["loss"] - tokens[i]["loss"]))



def check_neuron(printed, lab, run, body):
    active = post(lab, f"/api/runs/{run['id']}/neurons/active", {**prompt_of(body, run_id=False), "layer": body["layer"]})
    close(printed["most active"], [(n["neuron"], n["activation"]) for n in active["neurons"]])
    params = {"layer": body["layer"], "neuron": body["neuron"], "step": body.get("step")}
    one = lab.client.get(f"/api/runs/{run['id']}/neurons", params={k: v for k, v in params.items() if v is not None})
    assert one.status_code == 200, one.json()
    close(printed["positive projections"], [(t["text"], t["logit"]) for t in one.json()["raises"]])
    close(printed["negative projections"], [(t["text"], t["logit"]) for t in one.json()["lowers"]])


def check_calculation(printed, lab, run, body):
    shown = post(lab, f"/api/runs/{run['id']}/neurons/calculation", {
        **prompt_of(body, run_id=False), "layer": body["layer"], "neuron": body["neuron"],
    })
    for name in ("inputs", "weights", "products", "weighted_sum", "bias", "pre_activation", "activation"):
        assert printed[name] == pytest.approx(shown[name], abs=1e-6)


def check_trace_step(printed, lab, run, body):
    shown = post(lab, "/api/inspect/trace", {**prompt_of(body), "head": body.get("head", 0)})
    op = body["operation"]
    [found] = [s for s in shown["steps"] if s["id"] == op and s["layer"] in (None, body.get("layer", 0))]
    output = found["output"]
    if op == "qkv":
        close([printed["query"], printed["key"], printed["value"]], output["values"])
    elif op in ("unembed", "softmax_out"):
        close(printed["top"], list(zip(output["labels"], output["values"], strict=True)))
    else:
        close(printed["out"], output["values"])


def check_generate(printed, lab, run, body):
    settings = {key: body[key] for key in ("temperature", "top_k", "seed", "forced", "ablation", "use_cache") if key in body}
    steps = stream(lab, {**prompt_of(body), "max_new_tokens": body["new_tokens"], **settings})
    generated_ids = [step["token"]["id"] for step in steps]
    close(printed["new tokens"], generated_ids)
    close(printed["cache used"], [step["cache_used"] for step in steps])
    if body.get("ablation"):
        assert all(step["ablated"] for step in steps)
    tokeniser = load_tokeniser(lab.data_dir, run["config"]["tokeniser_id"])
    close(printed["text"], tokeniser.decode(generated_ids))


def check_one_step(printed, lab, run, body):
    request = {key: body[key] for key in ("seed", "weight") if key in body}
    request["step"] = body.get("step") or None
    shown = post(lab, f"/api/runs/{run['id']}/one-step", {**request, "steps": body.get("train_steps", 1)})
    close(printed["loss"], shown["forward"]["loss"])
    close(printed["gradient size"], shown["backward"]["total_norm"])
    close(printed["loss after"], shown["after"]["loss_after"])
    if "weight" in body:
        close(printed["weight"], (shown["update"]["value"], shown["update"]["new_value"]))


def check_loss_curve(printed, lab, run, body):
    evals = lab.client.get(f"/api/runs/{run['id']}/metrics").json()["evals"]
    [row] = [row for row in evals if row["step"] == body["step"]]
    close(printed["train loss"], row["train_loss"])
    close(printed["val loss"], row["val_loss"])


def check_timeline(printed, lab, run, body):
    shown = post(lab, f"/api/runs/{run['id']}/timeline/attention", {**prompt_of(body, run_id=False),
                 **{key: body[key] for key in ("layer", "head", "steps") if key in body}})
    assert list(printed) == [f"step {step}" for step in shown["steps"]]
    visible = shown["position"] + 1 if run["config"].get("use_causal_mask", True) else len(shown["tokens"])
    assert shown["visible_positions"] == visible
    close(shown["uniform_entropy"], math.log(visible))
    for step, row, entropy in zip(shown["steps"], shown["rows"], shown["entropy"], strict=True):
        close(printed[f"step {step}"], (row, entropy), f"step {step}")


def check_timeline_map(printed, lab, run, body):
    shown = lab.client.get(f"/api/runs/{run['id']}/timeline/vocab-map",
                           params={"steps": body["step"], "reference_step": body["reference_step"]}).json()
    close(printed["points"], [(p["id"], p["x"], p["y"]) for p in shown["frames"][0]])
    close(printed["spread"], shown["explained"][0])
    close(printed["fit"], shown["fit"][0])


def check_saved_sample(printed, lab, run, body):
    rows = lab.client.get(f"/api/runs/{run['id']}/metrics").json()["evals"]
    row = next(row for row in rows if row["step"] == body["step"])
    assert printed["saved sample"] == row["sample"]
    if row["step"] in run["steps_available"]:
        settings = row["sample_settings"]
        if run["config"]["steps"] == 2:
            assert (settings["max_new_tokens"], settings["temperature"]) == (7, 0.55)
        assert printed["regenerated sample"] == row["sample"]
    else:
        assert "regenerated sample" not in printed


def prompt_of(body: dict, run_id: bool = True) -> dict:
    """The fields of `body` the panels' routes take for the prompt."""
    keys = ("run_id", "step", "text", "ids", "position") if run_id else ("step", "text", "ids", "position")
    return {key: body[key] for key in keys if key in body}


IDS = [3, 18, 1, 40, 2, 7, 11]  # within the character vocabulary of the sample
ZERO_PARTS = {"components": [{"kind": "head", "layer": 0, "head": 1}, {"kind": "mlp", "layer": 1}], "mode": "zero"}
MEAN_BLOCK = {"components": [{"kind": "block", "layer": 0}], "mode": "mean"}
BARE_OPERATIONS = ["tok_emb", "qkv", "scores", "mask", "softmax", "mix", "proj", "add_attn", "unembed", "softmax_out"]

SCREEN_CASES = [
    ("surprise", "full", {"step": 30, "ids": IDS * 3, "selected": None}, check_surprise),
    ("odds", "full", {"step": 30, "ids": IDS, "position": 6, "temperature": 1, "top_k": None}, check_odds),
    ("attribution", "full", {"step": 30, "ids": IDS, "position": 6, "candidate": None, "measure": "logit"}, check_attribution),
    ("generate", "full", {"step": 30, "ids": IDS, "new_tokens": 20, "temperature": 1, "top_k": None, "seed": 0,
                          "use_cache": False, "ablation": ZERO_PARTS}, check_generate),
    ("timeline", "full", {"step": 30, "steps": [30], "ids": IDS[:3], "position": 2, "layer": 0, "head": 0}, check_timeline),
    ("one_step", "full", {"step": None, "seed": 1, "train_steps": 1,
                          "weight": {"parameter": "blocks.0.mlp.proj.bias", "index": [17]}}, check_one_step),
    ("neuron_calculation", "full", {"step": 30, "ids": IDS, "layer": 0, "neuron": 0, "position": 6}, check_calculation),
]

CASES = [
    ("attribution", "full", {"text": PROMPT, "candidate": 2, "measure": "logit_minus_mean"}, check_attribution),
    *[("surprise", "bare", {"step": first, "step2": other, "selected": chosen, "text": "A good model helps us."}, check_surprise)
      for first, other, chosen in ((5, 20, 3), (20, 5, 3), (5, 20, 0))],
    *[("surprise", "bare", {"step": 5, "selected": n-1, "ids": ([1, 2, 3] * ((n+2)//3))[:n]}, check_surprise)
      for n in (4096, 4097, 20000)],
    ("generate", "bare", {"step": 5, "ids": ([1, 2, 3] * 1366)[:4097], "new_tokens": 3, "seed": 3}, check_generate),
    ("surprise", "bare", {"step": 20, "run2": "full", "step2": 30, "selected": 1, "text": "Hi"}, check_surprise),
    ("loss_curve", "bare", {"step": 10}, check_loss_curve),
    ("attention_row", "bare", {"ids": [48, 49], "step": 5, "position": 1}, check_attention_row),
    *[("attention_grid", "bare", {"text": "abcde", "position": 2, "step": step}, check_attention_grid) for step in (5, 20)],
    *[("logit_lens", "bare", {"text": "abcde", "position": 2, "step": step}, check_logit_lens) for step in (5, 20)],
    *[("odds", "bare", {"text": "abcde", "position": 2, "step": step}, check_odds) for step in (5, 20)],
    ("neighbours", "small", {"text": "ab"}, check_neighbours),
    ("odds", "small", {"text": "ab"}, check_odds),
    ("ablation", "causal", {"text": "ab", "ablation": MEAN_BLOCK}, check_ablation),
    *[("trace_step", "small", {"text": "ab", "operation": op}, check_trace_step) for op in ("unembed", "softmax_out")],
    ("surprise", "bare", {"text": "Hi"}, check_surprise),
    *[("timeline", "bare", {"text": "abcde", "position": 2, "layer": 0, "head": 0, **options}, check_timeline)
      for options in ({"steps": [15, 5, 15]}, {"steps": [5]}, {})],
    ("timeline", "small", {"text": "aba", "position": 0, "layer": 0, "head": 0, "steps": [2]}, check_timeline),
    ("tokens", "full", {"text": PROMPT}, check_tokens),
    ("tokens", "bare", {"ids": IDS, "position": 2, "step": 5}, check_tokens),
    ("tokens", "full", {"text": QUOTED_PROMPT, "position": 4}, check_tokens),
    ("embeddings", "full", {"text": PROMPT, "position": 3}, check_embeddings),
    ("embeddings", "bare", {"text": PROMPT, "step": 5}, check_embeddings),
    ("neighbours", "full", {"text": PROMPT}, check_neighbours),
    ("vocab_map", "full", {"text": PROMPT}, check_vocab_map),
    ("vocab_map", "bare", {"ids": IDS, "step": 15}, check_vocab_map),
    ("attention_row", "full", {"text": PROMPT, "layer": 1, "head": 1, "position": 6}, check_attention_row),
    ("attention_row", "bare", {"ids": IDS, "layer": 1, "head": 0}, check_attention_row),
    ("logit_lens", "full", {"text": PROMPT}, check_logit_lens),
    ("logit_lens", "bare", {"ids": IDS, "position": 4, "step": 10}, check_logit_lens),
    ("odds", "full", {"text": PROMPT, "temperature": 0.7, "top_k": 5}, check_odds),
    ("odds", "full", {"text": PROMPT, "temperature": 0}, check_odds),
    ("odds", "full", {"text": PROMPT, "position": 5, "ablation": MEAN_BLOCK}, check_odds),
    ("odds", "bare", {"ids": IDS, "temperature": 1.5}, check_odds),
    ("ablation", "full", {"text": PROMPT, "ablation": ZERO_PARTS, "temperature": 0.4, "top_k": 2}, check_ablation),
    ("ablation", "bare", {"ids": IDS, "ablation": {"components": [{"kind": "block", "layer": 1}], "mode": "zero"}}, check_ablation),
    ("patch", "full", {"step": 30, "ids": IDS, "layer": 1, "patch": {
        "corrupted_ids": [3, 18, 5, 40, 2, 7, 11], "answers": [2, 7], "kind": "resid", "positions": [2]}}, check_patch),
    ("patch", "bare", {"step": 20, "ids": IDS, "layer": 1, "head": 1, "patch": {
        "corrupted_ids": [3, 18, 5, 40, 2, 7, 11], "answers": [2, 7], "kind": "head", "positions": [2, 6]}}, check_patch),
    ("attribution", "full", {"text": PROMPT}, check_attribution),
    ("attribution", "full", {"text": PROMPT, "position": 4, "candidate": 2}, check_attribution),
    ("attribution", "bare", {"ids": IDS, "step": 15}, check_attribution),
    ("surprise", "full", {"text": PROMPT}, check_surprise),
    ("surprise", "full", {"text": LONG_TEXT}, check_surprise),
    ("surprise", "bare", {"ids": IDS * 12}, check_surprise),
    ("neuron_calculation", "full", {"text": PROMPT, "layer": 1, "neuron": 7, "position": 3}, check_calculation),
    ("neuron_calculation", "small", {"ids": [1, 2], "layer": 0, "neuron": 1}, check_calculation),
    ("neuron", "full", {"text": PROMPT, "layer": 1, "neuron": 7, "position": 3}, check_neuron),
    *[("trace_step", "full", {"text": PROMPT, "operation": op, "layer": 1, "head": 1, "position": 5}, check_trace_step)
      for op in OPERATIONS if not op.startswith("replace")],
    *[("trace_step", "bare", {"ids": IDS, "operation": op, "layer": 0, "head": 1}, check_trace_step)
      for op in BARE_OPERATIONS],
    ("generate", "full", {"text": PROMPT, "new_tokens": 15, "temperature": 0.8, "top_k": 10, "seed": 3}, check_generate),
    ("generate", "full", {"text": PROMPT, "new_tokens": 6, "seed": 1, "forced": {"2": 5}, "ablation": ZERO_PARTS}, check_generate),
    # Force the two separate UTF-8 byte tokens for é. Each alone displays as a replacement character.
    ("generate", "bpe", {"ids": [65], "new_tokens": 2, "forced": {"0": 195, "1": 169}}, check_generate),
    ("generate", "bare", {"ids": IDS * 10, "new_tokens": 8, "temperature": 0, "step": 5, "use_cache": False}, check_generate),
    ("generate", "full", {"ids": IDS * 9, "new_tokens": 5, "seed": 1, "use_cache": True}, check_generate),
    ("generate", "small", {"text": "abba", "new_tokens": 5, "seed": 1, "use_cache": True}, check_generate),
    ("neuron", "small", {"text": "abba", "layer": 0, "neuron": 1}, check_neuron),
    *[("trace_step", "small", {"ids": [1, 2, 1], "position": 0, "operation": op}, check_trace_step)
      for op in ("replace_attn", "replace_mlp", "softmax", "mix")],
    ("timeline_map", "bare", {"step": 5, "reference_step": 15}, check_timeline_map),
    ("timeline_map", "full", {"step": 30, "reference_step": 30}, check_timeline_map),
    ("saved_sample", "full", {"step": 30}, check_saved_sample),
    ("saved_sample", "small", {"step": 1}, check_saved_sample),
    ("saved_sample", "small", {"step": 2}, check_saved_sample),
    ("saved_sample", "legacy", {"step": 1}, check_saved_sample),
    ("one_step", "full", {"step": 30, "train_steps": 2, "weight": {"parameter": "blocks.0.attn.qkv.weight", "index": [3, 5]}},
     check_one_step),
    ("one_step", "full", {"step": 0, "seed": 5}, check_one_step),
    ("one_step", "bare", {"step": 10}, check_one_step),
    ("loss_curve", "full", {"step": 30}, check_loss_curve),
    ("loss_curve", "bare", {"step": 20}, check_loss_curve),
    ("timeline", "bare", {"text": PROMPT, "layer": 1, "head": 1, "steps": [5, 10, 15, 20]}, check_timeline),
    # Requests shaped as the screens send them (read from the pages' own requests): every
    # field the panel holds, with null for a choice not made yet.
    *SCREEN_CASES,
]


def case_id(case) -> str:
    name, run, body, _ = case
    detail = ",".join(f"{key}={value}" for key, value in body.items() if key not in ("text", "ids", "ablation"))
    detail += f"-{len(body.get('text', body.get('ids', [])))}-tokens"
    if len(body.get("text", "")) > len(PROMPT):
        detail += "long"
    if name == "saved_sample":
        detail += str(body["step"])
    return f"{name}-{run}-{detail}" if detail else f"{name}-{run}"


IDS_OF_CASES = [case_id(case) for case in CASES]
assert len(set(IDS_OF_CASES)) == len(IDS_OF_CASES), "two cases share an id"

RUNNER = """
import contextlib, io, json, sys, traceback
import torch
programs = json.load(open(sys.argv[1]))
results = {}
for case, code in programs.items():
    previous_grad = not case.startswith("one_step")
    torch.set_grad_enabled(previous_grad)  # training snippets may follow an inspection or a user's no_grad
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(code, case, "exec"), {"__name__": "__main__"})
        assert torch.is_grad_enabled() == previous_grad, "the snippet changed the caller's gradient mode"
        results[case] = {"out": out.getvalue(), "error": None}
    except Exception:
        results[case] = {"out": out.getvalue(), "error": traceback.format_exc()}
json.dump(results, open(sys.argv[2], "w"))
"""


@pytest.fixture(scope="module")
def executed(trained_lab, runs, tmp_path_factory) -> dict:
    """Every case's program, its request and what it printed, all run in one subprocess."""
    folder = tmp_path_factory.mktemp("snippets")
    programs, bodies, refused = {}, {}, {}
    for case, (name, run, body, _) in zip(IDS_OF_CASES, CASES, strict=True):
        bodies[case] = {"run_id": runs[run]["id"], **body}
        if "run2" in body:
            bodies[case]["run2"] = runs[body["run2"]]["id"]
        response = trained_lab.client.post(f"/api/snippets/{name}", json=bodies[case])
        if response.status_code != 200:
            refused[case] = {"out": "", "error": f"{response.status_code}: {response.json()}"}
            continue
        programs[case] = response.json()
    (folder / "programs.json").write_text(json.dumps({case: answer["code"] for case, answer in programs.items()}))
    (folder / "runner.py").write_text(RUNNER)
    started = time.monotonic()
    # Without MODELLAB_DATA: each program names the data folder itself.
    env = {key: value for key, value in os.environ.items() if key != "MODELLAB_DATA"}
    done = subprocess.run(
        [sys.executable, str(folder / "runner.py"), str(folder / "programs.json"), str(folder / "results.json")],
        cwd=SERVER, env=env, capture_output=True, text=True, timeout=300, check=False,
    )
    assert done.returncode == 0, done.stderr
    results = json.loads((folder / "results.json").read_text())
    return {"programs": programs, "bodies": bodies, "results": results | refused, "seconds": time.monotonic() - started}


@pytest.mark.parametrize("case", CASES, ids=IDS_OF_CASES)
def test_the_snippet_prints_what_the_panel_shows(case, executed, trained_lab, runs):
    _, run, _, check = case
    key = case_id(case)
    result = executed["results"][key]
    assert result["error"] is None, f"{key} failed:\n{executed['programs'].get(key, {}).get('code', '')}\n{result['error']}"
    printed = parse(result["out"])
    check(printed, trained_lab, runs[run], executed["bodies"][key])


def test_every_template_has_a_case_and_is_listed(trained_lab):
    listed = trained_lab.client.get("/api/snippets").json()
    assert sorted(listed) == sorted({name for name, *_ in CASES})


def test_snippets_are_short_and_import_only_the_lab_torch_and_math(executed):
    for case, answer in executed["programs"].items():
        code = answer["code"]
        tree = ast.parse(code)
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        assert imported <= ALLOWED_IMPORTS, (case, imported)
        lines = code.splitlines()
        assert len(lines) <= 30, (case, len(lines), code)
        preamble = lines[0]
        assert preamble.startswith("# In Terminal, from the server folder of this Model lab checkout,"), case
        assert "run uv run --offline --no-sync python <filename>.py." in preamble, case
        assert "This program opens the lab data folder named below." in preamble, case
        assert answer["expects"].startswith("Prints"), case


def test_generated_tokens_run_as_a_saved_file(tmp_path, trained_files):
    with running_lab(tmp_path / "learner's lab data") as lab:
        run = copy_trained_run(trained_files, lab)
        body = {"run_id": run["id"], "step": run["steps_available"][-1], "text": PROMPT, "position": 6}
        snippet = post(lab, "/api/snippets/tokens", body)
        expected = tokens_output(post(lab, "/api/inspect", {**body, "parts": []}))

    practice = tmp_path / "learner's practice files"
    practice.mkdir()
    programme = practice / "tokens.py"
    programme.write_bytes(snippet["code"].encode("utf-8"))
    env = {key: value for key, value in os.environ.items() if key != "MODELLAB_DATA"}
    done = subprocess.run(
        [sys.executable, str(programme)], cwd=SERVER, env=env,
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert done.returncode == 0, done.stderr
    assert parse(done.stdout) == expected


# Hostile and odd requests.


HOSTILE = [
    'a"b\'c',
    "line one\nline two\r\n",
    "back\\slash \\n not a newline",
    '"""triple""" and \'\'\'single\'\'\'',
    "{run_id} {{braces}} %s %(x)s",
    "\x00 nul   separator \U0001f600",
    "print('owned') #",
]


@pytest.mark.parametrize("text", HOSTILE)
def test_text_is_written_as_one_string_literal(trained_lab, runs, text):
    response = trained_lab.client.post("/api/snippets/tokens", json={"run_id": runs["full"]["id"], "text": text})
    assert response.status_code == 200, response.json()
    code = response.json()["code"]
    tree = ast.parse(code)
    strings = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
    assert text in strings
    calls = [node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    assert "exec" not in calls and "eval" not in calls


def test_a_hostile_text_runs_and_reproduces_the_tokens(trained_lab, runs, executed):
    """Quotes, backslashes, braces and a line break remain ordinary text in the copied program."""
    case = next(case for case in CASES if case[2].get("text") == QUOTED_PROMPT)
    key = case_id(case)
    result = executed["results"][key]
    assert result["error"] is None
    check_tokens(parse(result["out"]), trained_lab, runs["full"], executed["bodies"][key])


def test_a_long_text_is_written_as_ids_and_a_very_long_one_refused(trained_lab, runs):
    long = LONG_TEXT * (MAX_TEXT_CHARS // len(LONG_TEXT) + 1)
    code = post(trained_lab, "/api/snippets/surprise", {"run_id": runs["full"]["id"], "text": long})["code"]
    assert repr(long) not in code and len(code.splitlines()) <= 30
    ast.parse(code)
    response = trained_lab.client.post("/api/snippets/surprise", json={"run_id": runs["full"]["id"], "text": long * 30})
    assert response.status_code == 400 and response.json()["error"]["code"] == "text_too_long"


@pytest.mark.parametrize(
    ("name", "body", "status", "code"),
    [
        ("no_such_panel", {}, 404, "snippet_not_found"),
        ("tokens", {"run_id": "../../etc", "text": "a"}, 422, "invalid_request"),
        ("tokens", {"run_id": "ffffffffffff", "text": "a"}, 404, "run_not_found"),
        ("attention_row", {"layer": True, "text": "a"}, 422, "invalid_request"),
        ("attention_row", {"layer": "1", "text": "a"}, 422, "invalid_request"),
        ("attention_row", {"layer": 9, "text": "a"}, 400, "bad_layer"),
        ("odds", {"temperature": "nan", "text": "a"}, 422, "invalid_request"),
        ("odds", {"text": "a", "something": "else"}, 422, "invalid_request"),
        ("tokens", {"text": "a", "ids": [1]}, 400, "bad_prompt"),
        ("tokens", {"ids": [10**9]}, 400, "bad_token"),
        ("tokens", {"text": "a", "step": 7}, 404, "checkpoint_not_found"),
        ("trace_step", {"text": "a"}, 400, "bad_operation"),
        ("trace_step", {"text": "a", "operation": "import os"}, 422, "invalid_request"),
        ("trace_step", {"text": "a", "operation": "replace_mlp"}, 400, "bad_operation"),
        ("ablation", {"text": "a"}, 400, "bad_ablation"),
        ("ablation", {"text": "a", "ablation": {"components": [{"kind": "head", "layer": 0}], "mode": "zero"}}, 400, "bad_ablation"),
        ("ablation", {"text": "a", "ablation": {"components": [], "mode": "evil()"}}, 422, "invalid_request"),
        ("generate", {"text": "a", "forced": {"99": 1}}, 400, "bad_position"),
        ("one_step", {"weight": {"parameter": "x'); import os; ('", "index": [0]}}, 422, "invalid_request"),
        ("one_step", {"weight": {"parameter": "no.such.weight", "index": [0]}}, 400, "bad_weight"),
        ("timeline", {"text": "a", "steps": [3]}, 400, "bad_steps"),
        ("saved_sample", {"step": 3}, 404, "evaluation_not_found"),
        ("timeline_map", {"step": 30, "reference_step": 3}, 400, "bad_reference_step"),
        ("surprise", {"ids": [3]}, 400, "bad_prompt"),
    ],
)
def test_requests_the_panels_would_refuse_are_refused(trained_lab, runs, name, body, status, code):
    response = trained_lab.client.post(f"/api/snippets/{name}", json={"run_id": runs["full"]["id"], **body})
    assert response.status_code == status, response.json()
    assert response.json()["error"]["code"] == code


def test_a_model_without_a_part_has_no_snippet_for_it(trained_lab, runs):
    bare = runs["bare"]["id"]
    response = trained_lab.client.post("/api/snippets/neuron", json={"run_id": bare, "text": "a"})
    assert response.json()["error"]["code"] == "ability_unavailable"
    response = trained_lab.client.post("/api/snippets/trace_step", json={"run_id": bare, "text": "a", "operation": "pos_emb"})
    assert response.json()["error"]["code"] == "bad_operation"
    response = trained_lab.client.post("/api/snippets/one_step", json={"run_id": bare, "step": 5})
    assert response.json()["error"]["code"] == "needs_full_checkpoint"


def test_loss_chart_needs_an_evaluation_at_that_step(trained_lab, runs):
    response = trained_lab.client.post("/api/snippets/loss_curve", json={"run_id": runs["bare"]["id"], "step": 5})
    assert response.status_code == 404 and response.json()["error"]["code"] == "evaluation_not_found"


@pytest.mark.parametrize(("name", "run", "options", "description"), [
    ("neighbours", "small", {}, "up to 10 other tokens"),
    # Layers and heads are named from 0, as every screen names them (DESIGN.md).
    ("attention_row", "full", {"layer": 1, "head": 1}, "in layer 1, head 1 (both counted from 0)"),
    ("neuron", "full", {"layer": 1, "neuron": 7}, "neurons of layer 1 (counted from 0)"),
    ("odds", "small", {}, "up to 20"),
    ("ablation", "causal", {}, "up to 20"),
    ("trace_step", "small", {"operation": "unembed"}, "up to 50 next-token scores"),
    ("trace_step", "small", {"operation": "softmax_out"}, "up to 50 next-token probabilities"),
    ("surprise", "bare", {"text": "Hi"}, "up to ten scored tokens"),
    ("timeline_map", "bare", {}, "saved step 5, aligned to step 15"),
    ("attribution", "full", {"measure": "logit_minus_mean"}, "minus its average push"),
    # The chart's faint update-batch line is not printed; it says where that number can be recomputed.
    ("loss_curve", "full", {}, "one step from that checkpoint with the run's own batch"),
])
def test_description_matches_executed_selection(name, run, options, description, executed):
    case = next(c for c in CASES if c[:2] == (name, run) and all(c[2].get(k) == v for k, v in options.items()))
    key = case_id(case)
    result = executed["results"][key]
    assert result["error"] is None, result["error"]
    assert description in executed["programs"][key]["expects"].lower()
    printed = parse(result["out"])
    if name == "neighbours":
        assert len(printed["nearest"]) == 2
    if name in ("odds", "ablation", "trace_step"):
        for candidates in printed.values():
            assert len(candidates) == 3
    if name == "surprise":
        assert len(printed["most surprising"]) == 1
    if name == "timeline_map":
        assert "interpolat" in executed["programs"][key]["expects"].lower()
