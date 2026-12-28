"""A section's child process (lab-asr.3 phase 4): it runs the section's own code, sets its own threads, and is stopped.

Each test starts the real child (`python -B -P -m modellab.inference.worker`) on a small
random model sent as bytes, as the job does, and needs no model files.
"""

import ast
import json
import os
import sys
import time
from pathlib import Path

import pytest
import torch

from modellab.edge import variants
from modellab.errors import LabError
from modellab.inference import cache_lab, cards, constrained, host, json_grammar, protocol, worker
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.ngram.core import FitCancelled
from modellab.tokenisers.char import CharTokeniser
from prerequisites import needs_mps

TEXT = 'the quick brown fox jumps over the lazy dog. {"name":"Ada","count":3} Name: Count: JSON: 0123456789 AJ'
PACKAGE = Path(__file__).resolve().parents[1] / "modellab" / "inference"


def model_for(vocab_size: int, preset: str = "tiny", **change) -> GPT:
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=vocab_size, **{**PRESETS[preset], **change}))
    with torch.no_grad():
        model.tok_emb.weight.normal_(0.0, 0.05)
    return model.eval()


def ids(length: int, vocab: int, seed: int = 1) -> list[int]:
    return torch.randint(0, vocab, (length,), generator=torch.Generator().manual_seed(seed)).tolist()


def request(model, section: int, inputs: dict, *, repetitions: int = 1, threads: int = 1, device: str = "cpu"):
    return {"section": section, "config": {field: getattr(model.config, field) for field in worker.CONFIG_FIELDS},
            "device": device, "threads": threads, "repetitions": repetitions, "inputs": inputs}


def weights(model) -> bytes:
    return variants.make_file(model, "f32", {"made_by": "test"})[0]


def run(model, section, inputs, **kwargs):
    return host.run_section(request(model, section, inputs, **kwargs), weights(model), check_stop=lambda: None,
                            timeout=600)


def test_the_child_runs_the_sections_own_code_and_reports_its_threads():
    model = model_for(40)
    prompt = ids(30, 40)
    done = run(model, 5, {"prompt": prompt, "position": 10, "replacement": (prompt[10] + 1) % 40}, threads=4)
    result = done.report["result"]
    assert result["machine"]["threads"] == 4 and done.report["child"]["threads"] == 4
    assert result["positions"] == {"rebuild": 30, "reuse": 20}
    # Keys and values before the change are exactly equal: the child ran `changed_prompt` itself.
    assert all(value == 0.0 for row in result["difference"]["keys"] for value in row[:10])
    assert done.started_to_ready_ms > 0 and done.ready_to_reply_ms > 0
    expected = cache_lab.changed_prompt(model, prompt, position=10, replacement=(prompt[10] + 1) % 40, repetitions=1)
    assert result["difference"] == expected["difference"]


def test_a_reply_in_the_child_is_the_same_reply_as_in_process():
    model = model_for(40)
    prompt = ids(8, 40)
    settings = {"max_new_tokens": 12, "temperature": 0.9, "top_k": 5, "seed": 4}
    result = run(model, 3, {"prompt": prompt, **settings}, repetitions=1).report["result"]
    here = cache_lab.reply_both_ways(model, prompt, repetitions=1, **settings)
    tokens = [[step["token"] for step in rep["steps"]] for rep in result["repetitions"]]
    assert tokens == [[step["token"] for step in rep["steps"]] for rep in here["repetitions"]]
    # The record carries the measured gap beside the largest logit, never a word for "the same".
    assert set(result["same"]) == {"tokens_equal", "parted_at", "worst_gap", "gap_by_step"}
    assert set(result["same"]["worst_gap"]) == {"gap", "step", "largest_logit"}
    assert "identical" not in json.dumps(result).lower()


def test_section_9_in_the_child_writes_the_forced_replies_written_in_process():
    tokeniser = CharTokeniser.train(TEXT)
    model = model_for(tokeniser.vocab_size, block_size=96)
    made = cards.cards(seed=0, count=2)
    prompts = [constrained.encode_prompt(tokeniser, card["prompt"])["ids"] for card in made]
    texts = [tokeniser.token_text(index) for index in range(tokeniser.vocab_size)]
    inputs = {"prompts": prompts, "token_texts": texts, "unknown_id": tokeniser.unknown_id,
              "grammar": {"kind": "shape", "fields": [list(field) for field in cards.SHAPE]}, "max_new_tokens": 40,
              "temperature": 1.0, "top_k": None}
    result = run(model, 9, inputs).report["result"]
    assert result["feasibility"]["feasible"] is True and len(result["replies"]) == 2
    constraint = constrained.Constraint(json_grammar.ShapeGrammar(cards.SHAPE), constrained.token_texts(tokeniser))
    for seed, (prompt, reply) in enumerate(zip(prompts, result["replies"], strict=True)):
        forced = constrained.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=40, temperature=1.0,
                                          seed=seed)
        assert reply["forced"]["tokens"] == forced["tokens"] and reply["forced"]["complete"] is True
        assert reply["forced"]["wall_ms"] > 0 and reply["free"]["wall_ms"] > 0
        step = reply["forced"]["steps"][0]
        assert {"allowed_share", "wanted", "allowed_top", "budget_removed", "mask_ms", "first_visit_ms"} <= set(step)


def test_a_vocabulary_that_cannot_write_the_shape_is_answered_not_run():
    tokeniser = CharTokeniser.train("abc def")
    model = model_for(tokeniser.vocab_size)
    inputs = {"prompts": [[1, 2, 3]], "token_texts": [tokeniser.token_text(i) for i in range(tokeniser.vocab_size)],
              "unknown_id": tokeniser.unknown_id, "grammar": {"kind": "any"}, "max_new_tokens": 20,
              "temperature": 1.0, "top_k": None}
    result = run(model, 9, inputs).report["result"]
    assert result["feasibility"]["feasible"] is False and result["replies"] == []
    assert "{" in result["feasibility"]["message"]


@pytest.mark.parametrize("change", [
    {"section": 4}, {"device": "cuda"}, {"threads": 2}, {"threads": True}, {"repetitions": 0},
    {"inputs": {"prompt": [999], "position": 0, "replacement": 1}}, {"config": {"vocab_size": 40}},
])
def test_the_child_refuses_a_bad_request_with_a_fixed_code(change):
    model = model_for(40)
    sent = {**request(model, 5, {"prompt": ids(10, 40), "position": 2, "replacement": 1}), **change}
    with pytest.raises(LabError) as refused:
        host.run_section(sent, weights(model), check_stop=lambda: None, timeout=600)
    assert refused.value.code == "inference_request", refused.value.code


def test_weights_that_are_not_the_model_are_refused():
    model = model_for(40)
    sent = request(model, 5, {"prompt": ids(10, 40), "position": 2, "replacement": 1})
    with pytest.raises(LabError) as refused:
        host.run_section(sent, weights(model_for(41)), check_stop=lambda: None, timeout=600)
    assert refused.value.code == "inference_unreadable"


def test_a_child_that_never_becomes_ready_is_reported_as_not_started():
    model = model_for(40)
    with pytest.raises(LabError) as refused:
        host.run_section(request(model, 5, {}), b"x", check_stop=lambda: None, timeout=60, startup=0.001)
    assert refused.value.code == "inference_not_started"
    assert str(protocol.ERRORS["inference_not_started"][0]).count(f"{int(host.STARTUP_SECONDS)} seconds") == 1


def _slow_section(model):
    # Section 6 at these settings takes seconds even on a fast machine (every batch size,
    # three repetitions, each reply again alone); the tests stop it long before.
    return request(model, 6, {"prompts": [ids(24, 40, seed) for seed in range(16)], "batch_sizes": [1, 2, 4, 8, 16],
                              "prompt_length": 24, "reply_length": 24, "uneven_prompts": False,
                              "uneven_replies": False}, repetitions=3)


def test_the_limit_kills_the_child_and_says_so():
    model = model_for(40, "small")
    started = time.monotonic()
    with pytest.raises(LabError) as ended:
        host.run_section(_slow_section(model), weights(model), check_stop=lambda: None, timeout=0.05)
    assert ended.value.code == "inference_timeout"
    assert time.monotonic() - started < 120  # the start-up allowance, not the section


def test_stop_kills_the_child_at_once():
    model = model_for(40, "small")
    calls = {"count": 0}

    def check_stop():
        calls["count"] += 1
        if calls["count"] > 40:  # a few polls after the child is ready
            raise FitCancelled

    with pytest.raises(FitCancelled):
        host.run_section(_slow_section(model), weights(model), check_stop=check_stop, timeout=600)


@needs_mps
def test_on_mps_the_child_moves_the_model_to_the_device():
    model = model_for(40)
    result = run(model, 5, {"prompt": ids(20, 40), "position": 3, "replacement": 1}, device="mps").report["result"]
    assert result["machine"]["device"].startswith("mps")


def test_without_mps_the_child_refuses_it(monkeypatch):
    if torch.backends.mps.is_available():
        pytest.skip("MPS is available here, so the child does not refuse it")
    model = model_for(40)
    with pytest.raises(LabError) as refused:
        run(model, 5, {"prompt": ids(20, 40), "position": 3, "replacement": 1}, device="mps")
    assert refused.value.code == "inference_no_device"


def test_only_the_child_sets_a_thread_count():
    calls = []
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr in ("set_num_threads", "set_num_interop_threads"):
                calls.append(path.name)
    assert sorted(set(calls)) == ["worker.py"]


# Stand-in children for the endings a real child should never reach: each writes the
# ready byte, then misbehaves. They read their whole input first, as the real one does.
_READ = "import os, sys\nsys.stdout.buffer.write(b'I'); sys.stdout.buffer.flush(); sys.stdin.buffer.read()\n"
MISBEHAVING = {
    "killed": (_READ + "os.kill(os.getpid(), 9)\n", "inference_failed"),
    "garbage": (_READ + "sys.stdout.buffer.write(b'not json at all')\n", "inference_failed"),
    "a list": (_READ + "sys.stdout.buffer.write(b'[1, 2]')\n", "inference_failed"),
    "another section": (_READ + "sys.stdout.buffer.write(b'{\"section\": 6, \"result\": {}}')\n", "inference_failed"),
    "an unknown code": (_READ + "sys.stdout.buffer.write(b'{\"error\": \"rm -rf\"}')\n", "inference_failed"),
    "a failed exit": (_READ + "sys.stdout.buffer.write(b'{\"section\": 5, \"result\": {}}'); sys.exit(3)\n",
                      "inference_failed"),
    "too much": (_READ + f"sys.stdout.buffer.write(b'x' * {protocol.MAX_REPLY_BYTES + 1})\n", "inference_budget"),
    "ended before ready": ("import sys; sys.exit(0)\n", "inference_not_started"),
}


@pytest.fixture
def children(monkeypatch):
    """Every child started in the test, by process (and group) ID."""
    started = []
    spawn = host.subprocess.Popen

    def counted(*args, **kwargs):
        process = spawn(*args, **kwargs)
        started.append(process.pid)
        return process

    monkeypatch.setattr(host.subprocess, "Popen", counted)
    return started


def _all_gone(pids: list[int]) -> bool:
    for pid in pids:
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            continue
        return False
    return True


@pytest.mark.parametrize("ending", sorted(MISBEHAVING))
def test_a_child_that_misbehaves_is_a_fixed_error_and_leaves_no_process(ending, children):
    script, code = MISBEHAVING[ending]
    model = model_for(40)
    sent = request(model, 5, {"prompt": ids(10, 40), "position": 2, "replacement": 1})
    with pytest.raises(LabError) as ended:
        host.run_section(sent, weights(model), check_stop=lambda: None, timeout=60,
                         program=[sys.executable, "-c", script])
    assert ended.value.code == code, ended.value.code
    assert ended.value.message == protocol.ERRORS[code][0]  # never the child's own words
    assert len(children) == 1 and _all_gone(children)


@pytest.mark.parametrize("ending", ["finished", "limit", "stop"])
def test_the_real_child_leaves_no_process_however_it_ends(ending, children):
    model = model_for(40, "small")
    if ending == "finished":
        run(model, 5, {"prompt": ids(10, 40), "position": 2, "replacement": 1})
    elif ending == "limit":
        with pytest.raises(LabError):
            host.run_section(_slow_section(model), weights(model), check_stop=lambda: None, timeout=0.05)
    else:
        calls = {"count": 0}

        def check_stop():
            calls["count"] += 1
            if calls["count"] > 40:
                raise FitCancelled

        with pytest.raises(FitCancelled):
            host.run_section(_slow_section(model), weights(model), check_stop=check_stop, timeout=600)
    assert len(children) == 1 and _all_gone(children)
