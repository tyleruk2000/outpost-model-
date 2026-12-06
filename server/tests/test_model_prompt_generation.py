"""Explicit microscope generation against an independently opened native GPT."""

import json

import pytest
import torch

from modellab.errors import LabError
from modellab.inspect.model_prompt_generation import GenerationCalculation
from modellab.inspect.model_prompt_types import GeneratePrompt
from modellab.model.gpt import GPT
from modellab.model import sampling
from modellab.training.loop import model_config
from test_model_prompt_forward import native_file, pin, read, saved_runs  # noqa: F401


def plan(folder, run, settings, text=("ab " * 11)[:31]):
    return GeneratePrompt.model_validate_json(json.dumps({
        "primary": pin(folder, run, 0), "input": {"kind": "text", "text": text}, "settings": settings,
    }))


def reference(folder, run):
    saved = torch.load(native_file(folder, run, 0), map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = GPT(model_config(saved["config"], saved["config"]["vocab_size"])).eval()
        model.load_state_dict(saved["model"])
    return model


def test_explicit_seeded_native_choices_keep_exact_windows_and_full_probabilities(saved_runs):
    folder, run, *_ = saved_runs
    seed = 2**63 - 1
    body = plan(folder, run, {"mode": "sample", "steps": 3, "seed": str(seed), "temperature": 0.7, "top_k": 4})
    native = reference(folder, run)
    calculation = GenerationCalculation(body)
    rng = torch.get_rng_state().clone()
    capture = json.loads(calculation.finish((read(folder, calculation, body.primary),)))
    assert torch.equal(torch.get_rng_state(), rng)
    assert capture["settings"]["seed"] == str(seed)
    assert len(capture["steps"]) == 3
    sequence = list(capture["input"]["ids"])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.inference_mode():
        for index, step in enumerate(capture["steps"]):
            retained = sequence[-native.config.block_size:]
            assert step["ids"] == retained and step["index"] == index
            assert step["first"] == len(sequence) - len(retained) and step["total"] == len(sequence)
            logits = native(torch.tensor([retained]))[0][0, -1]
            keep = logits.topk(4).indices
            modified = torch.full_like(logits, -torch.inf)
            modified[keep] = logits[keep]
            adjusted = (modified / 0.7).softmax(dim=-1)
            assert step["logits"] == logits.tolist()
            assert step["probabilities"] == logits.softmax(dim=-1).tolist()
            assert step["adjusted"] == adjusted.tolist()
            ends = adjusted.cumsum(dim=-1)
            point = torch.rand((), generator=generator) * ends[-1]
            choice = int(torch.searchsorted(ends, point, right=True))
            assert step["token"]["id"] == choice
            assert step["draw"] == {"point": float(point), "lower": float(ends[choice - 1]) if choice else 0,
                                    "upper": float(ends[choice]), "sampled_id": choice}
            assert step["selected_base_probability"] == float(logits.softmax(dim=-1)[choice])
            assert step["selected_probability"] == float(adjusted[choice])
            sequence.append(choice)
    assert capture["accumulated_ids"] == sequence
    assert capture["steps"][2]["first"] == 1


def test_greedy_tie_has_actual_lowest_id_and_no_random_choice_display(saved_runs):
    folder, run, *_ = saved_runs
    body = plan(folder, run, {"mode": "greedy", "steps": 1}, text="cab")

    def tied(weights):
        # Deliberately degenerate all logits in this negative fixture.
        weights["head.weight"].zero_()

    calculation = GenerationCalculation(body)
    capture = json.loads(calculation.finish((read(folder, calculation, body.primary, modify=tied),)))
    result, = capture["steps"]
    assert result["token"]["id"] == 0 and result["draw"] is None
    assert result["adjusted"] == [1.0] + [0.0] * (len(result["logits"]) - 1)
    assert len(set(result["probabilities"])) == 1
    assert result["selected_probability"] == 1.0


def test_nonfinite_generation_refuses_before_sampling(saved_runs, monkeypatch):
    folder, run, *_ = saved_runs
    body = plan(folder, run, {"mode": "sample", "steps": 1, "seed": "0", "temperature": 1.0, "top_k": None},
                text="cab")

    def corrupt(weights):
        weights["tok_emb.weight"].fill_(float("nan"))

    def forbidden(*args, **kwargs):
        pytest.fail("sample called on a non-finite distribution")

    monkeypatch.setattr(sampling, "sample", forbidden)
    with pytest.raises(LabError) as denied:
        read(folder, GenerationCalculation(body), body.primary, modify=corrupt)
    assert denied.value.code == "prompt_nonfinite"


def test_native_observer_does_not_change_the_default_sampler_or_cache(saved_runs):
    from modellab.ngram.store import checked_tokeniser

    folder, run, *_ = saved_runs
    saved = torch.load(native_file(folder, run, 0), weights_only=True, map_location="cpu")
    tokeniser = checked_tokeniser(saved["tokeniser_bytes"])
    kept = tokeniser.encode("cab")
    native = reference(folder, run)
    ordinary = list(sampling.generate(native, tokeniser, kept, max_new_tokens=4, seed=71, use_cache=True))
    seen = []

    def record(step, ids, logits, adjusted):
        seen.append((step, ids, logits.clone(), adjusted.clone()))

    observed = list(sampling.generate(native, tokeniser, kept, max_new_tokens=4, seed=71, use_cache=True,
                                      observe_decision=record))
    strip_time = lambda rows: [{key: value for key, value in row.items() if key != "ms"} for row in rows]
    assert strip_time(ordinary) == strip_time(observed)
    assert all(item["cache_used"] for item in observed)
    for step, ids, logits, adjusted in seen:
        assert tuple(kept) == ids
        assert logits.shape == adjusted.shape == (tokeniser.vocab_size,)
        kept.append(step["token"]["id"])


def test_native_top_k_tie_uses_the_real_cutoff_and_draw(saved_runs):
    folder, run, *_ = saved_runs
    body = plan(folder, run, {"mode": "sample", "steps": 1, "seed": "71", "temperature": 1.0, "top_k": 3},
                text="cab")

    def tied(weights):
        weights["head.weight"].zero_()

    calculation = GenerationCalculation(body)
    capture = json.loads(calculation.finish((read(folder, calculation, body.primary, modify=tied),)))
    result, = capture["steps"]
    logits = torch.zeros(len(result["logits"]), dtype=torch.float32)
    kept = logits.topk(3).indices
    adjusted_logits = torch.full_like(logits, -torch.inf)
    adjusted_logits[kept] = 0
    probabilities = adjusted_logits.softmax(dim=-1)
    ends = probabilities.cumsum(dim=-1)
    point = torch.rand((), generator=torch.Generator().manual_seed(71)) * ends[-1]
    choice = int(torch.searchsorted(ends, point, right=True))
    assert result["adjusted"] == probabilities.tolist()
    assert result["token"]["id"] == choice
    assert result["draw"]["sampled_id"] == choice


def test_generation_preflights_all_javascript_token_offsets(saved_runs, monkeypatch):
    from modellab.inspect import checkpoint_decode

    folder, run, *_ = saved_runs
    source = pin(folder, run, 0)
    saved = torch.load(native_file(folder, run, 0), map_location="cpu", weights_only=True)
    from hashlib import sha256

    def request(total):
        return GeneratePrompt.model_validate({
            "primary": source,
            "input": {"kind": "ids", "ids": [1, 2], "tokeniser_sha256": sha256(saved["tokeniser_bytes"]).hexdigest(),
                      "supplied_window": {"first": total - 2, "total": total}},
            "settings": {"mode": "greedy", "steps": 2},
        })

    maximum = 2**53 - 1
    body = request(maximum - 2)
    calculation = GenerationCalculation(body)
    allowed = json.loads(calculation.finish((read(folder, calculation, body.primary),)))
    assert allowed["steps"][-1]["total"] == maximum - 1
    body = request(maximum - 1)
    decode = []

    def unexpected(*args):
        decode.append(True)
        return saved["model"]

    monkeypatch.setattr(checkpoint_decode, "cpu_weights", unexpected)
    with pytest.raises(LabError) as refused:
        read(folder, GenerationCalculation(body), body.primary)
    assert refused.value.code == "prompt_window_invalid"
    assert decode == []


def test_a_full_128_token_input_on_a_256_context_model_can_generate_several_steps(saved_runs, monkeypatch):
    """lab-06k: generation was refused after one step from a full 128-token input when the
    model's own context is larger, because a step would read 129 tokens. The model reads
    up to its own context, as Chat does; multiply-adds and the 2 MiB evidence still bound it."""
    from types import SimpleNamespace

    folder, run, *_ = saved_runs
    body = plan(folder, run, {"mode": "greedy", "steps": 4})
    build = SimpleNamespace(block_size=256, vocab_size=64, n_embd=32, n_layer=2, use_mlp=True)
    fake = SimpleNamespace(source=SimpleNamespace(architecture=build),
                           retained=SimpleNamespace(ids=tuple(range(128)), total=128))
    calculation = GenerationCalculation(body)
    monkeypatch.setattr(calculation._planner, "prepare", lambda manifest, frozen: fake)
    assert calculation.prepare(None, None) is fake
    # The multiply-add limit still refuses a model too large to step through.
    huge = SimpleNamespace(source=SimpleNamespace(architecture=SimpleNamespace(
        block_size=256, vocab_size=8192, n_embd=512, n_layer=8, use_mlp=True)), retained=fake.retained)
    monkeypatch.setattr(calculation._planner, "prepare", lambda manifest, frozen: huge)
    with pytest.raises(LabError, match="multiply-adds"):
        calculation.prepare(None, None)
