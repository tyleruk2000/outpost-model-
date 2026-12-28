"""The work a section's child does, counted before it starts, against the real calls (lab-asr.3 phase 4).

`limits.work` counts each section's loops from the shapes and settings; the time limit
rests on those counts. Here each section's own function runs in process on a small
random model while hooks count every forward call (block 0's `qkv` layer runs once a call,
in `GPT.forward` and in `batched_forward` alike), the positions each call ran (rows times
columns) and every pick (`sampling.sample`), and the counts must be equal, so a change to
a section's loops fails here until the work is counted again.
"""

import pytest
import torch

from modellab.inference import batched, cache_lab, cards, constrained, jobs, json_grammar, limits, sampling_lab
from modellab.model import sampling
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.tokenisers.char import CharTokeniser

TEXT = 'the quick brown fox jumps over the lazy dog. {"name":"Ada","count":3} THE END!'


def model_for(vocab_size: int, preset: str = "tiny", **change) -> GPT:
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=vocab_size, **{**PRESETS[preset], **change}))
    with torch.no_grad():
        model.tok_emb.weight.normal_(0.0, 0.05)
    return model.eval()


def ids(length: int, vocab: int, seed: int = 1) -> list[int]:
    return torch.randint(0, vocab, (length,), generator=torch.Generator().manual_seed(seed)).tolist()


class Counted:
    def __init__(self, model, monkeypatch):
        self.calls = self.positions = self.picks = 0
        original = sampling.sample

        def counted_sample(*args, **kwargs):
            self.picks += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(sampling, "sample", counted_sample)
        model.blocks[0].attn.qkv.register_forward_hook(self._hook)

    def _hook(self, _module, inputs, _output):
        self.calls += 1
        self.positions += inputs[0].shape[0] * inputs[0].shape[1]  # rows x columns


def _run(section: int, model, inputs: dict, repetitions: int):
    if section == 2:
        return cache_lab.first_and_second(model, inputs["prompt"], repetitions=repetitions)
    if section == 3:
        return cache_lab.reply_both_ways(model, inputs["prompt"], max_new_tokens=inputs["max_new_tokens"],
                                         temperature=inputs["temperature"], top_k=inputs["top_k"],
                                         seed=inputs["seed"], repetitions=repetitions)
    if section == 5:
        return cache_lab.changed_prompt(model, inputs["prompt"], position=inputs["position"],
                                        replacement=inputs["replacement"], repetitions=repetitions)
    if section == 6:
        return batched.batching(model, inputs["prompts"], batch_sizes=inputs["batch_sizes"],
                                prompt_length=inputs["prompt_length"], reply_length=inputs["reply_length"],
                                uneven_prompts=inputs["uneven_prompts"], uneven_replies=inputs["uneven_replies"],
                                repetitions=repetitions)
    return sampling_lab.seed_sweep(model, inputs["prompt"], settings=inputs["settings"], seeds=inputs["seeds"],
                                   max_new_tokens=inputs["max_new_tokens"])


def _cases(vocab: int, block: int) -> list:
    return [
        (2, {"prompt": ids(block - 2, vocab)}),
        (3, {"prompt": ids(5, vocab), "max_new_tokens": 9, "temperature": 0.9, "top_k": 5, "seed": 3}),
        (5, {"prompt": ids(20, vocab), "position": 7, "replacement": 2}),
        (6, {"prompts": [ids(12, vocab, seed) for seed in range(4)], "batch_sizes": [1, 2, 4], "prompt_length": 12,
             "reply_length": 6, "uneven_prompts": False, "uneven_replies": False}),
        (6, {"prompts": [ids(12, vocab, seed) for seed in range(4)], "batch_sizes": [1, 4], "prompt_length": 12,
             "reply_length": 6, "uneven_prompts": True, "uneven_replies": True}),
        (8, {"prompt": ids(6, vocab), "settings": [dict(entry) for entry in jobs.DEFAULT_SETTINGS_8], "seeds": 3,
             "max_new_tokens": 8}),
    ]


@pytest.mark.parametrize("case", range(6))
def test_the_work_counted_before_a_section_equals_its_real_calls(case, monkeypatch):
    model = model_for(23, block_size=32)
    section, inputs = _cases(23, 32)[case]
    repetitions = 2
    counted = Counted(model, monkeypatch)
    _run(section, model, inputs, repetitions)
    work = limits.work(section, model.config, inputs, repetitions).counts()
    assert (counted.calls, counted.positions, counted.picks) == (work["forward_calls"], work["positions"],
                                                                 work["picks"])
    assert work["block_calls"] == work["forward_calls"] * model.config.n_layer
    assert work["pick_entries"] == work["picks"] * model.config.vocab_size


def test_section_9s_work_is_at_most_what_was_counted(monkeypatch):
    tokeniser = CharTokeniser.train(TEXT)
    model = model_for(tokeniser.vocab_size, block_size=96)
    made = cards.cards(seed=0, count=3)
    prompts = [constrained.encode_prompt(tokeniser, card["prompt"])["ids"] for card in made]
    inputs = {"prompts": prompts, "max_new_tokens": 40}
    counted = Counted(model, monkeypatch)
    constraint = constrained.Constraint(json_grammar.ShapeGrammar(cards.SHAPE), constrained.token_texts(tokeniser))
    forced_steps = 0
    for seed, prompt in enumerate(prompts):
        forced = constrained.forced_reply(model, tokeniser, constraint, prompt, max_new_tokens=40, temperature=1.0,
                                          seed=seed)
        forced_steps += len(forced["steps"])
        constrained.free_reply(model, tokeniser, prompt, max_new_tokens=40, temperature=1.0, seed=seed)
    work = limits.work(9, model.config, inputs, 0).counts()
    # A forced reply stops when its object closes; the work counts it at its limit.
    assert counted.calls <= work["forward_calls"] and counted.picks <= work["picks"]
    assert counted.calls == 3 * 40 + forced_steps
    assert work["mask_entries"] >= forced_steps * model.config.vocab_size


def test_the_limit_grows_with_the_work_and_has_rates_for_every_device():
    small, large = model_for(50).config, model_for(50, "small").config
    inputs = {"prompt": list(range(20)), "position": 3, "replacement": 1}
    for device, threads in (("cpu", 1), ("cpu", 4), ("mps", 1)):
        assert set(limits.RATES[limits.rate_key(device, threads)]) == set(limits.SECTIONS)
        for section in limits.SECTIONS:
            used = limits.rates(device, threads, section)
            key = limits.rate_key(device, threads)
            assert list(used) == ([key, "cpu-1"] if key in limits.UP_TO_MEDIUM else [key])
            for rates in used.values():
                assert set(rates) == {"forward_calls", "block_calls", "multiply_adds", "picks", "pick_entries",
                                      "mask_entries"}
                assert all(rate >= 0 for rate in rates.values()) and any(rate > 0 for rate in rates.values())
            counted = limits.work(section, small, {"prompt": list(range(20)), "position": 3, "replacement": 1,
                                                   "max_new_tokens": 4, "temperature": 1.0, "top_k": None,
                                                   "seed": 0}, 1).counts() if section in (3, 5) else None
            if counted:  # the larger of the device's own prediction and the one thread's
                assert limits.predicted_seconds(device, threads, section, counted) == max(
                    sum(counted[kind] * rate for kind, rate in rates.items()) for rates in used.values())
        low, _ = jobs.limit_seconds(5, small, inputs, device, threads)
        high, _ = jobs.limit_seconds(5, large, inputs, device, threads)
        # On MPS a call cost the same whatever the model's size (Tiny took as long as Medium).
        assert jobs.BASE_SECONDS < low <= high and (low < high or device == "mps")
    assert limits.rate_key("mps", 4) == "mps" and limits.rate_key("cpu", 4) == "cpu-4"


def test_settings_whose_limit_is_too_long_are_refused_saying_what_to_make_smaller():
    # Larger than any shape measured: twelve layers of Medium's width, 16,384 tokens.
    config = GPTConfig(vocab_size=16384, n_layer=12, n_head=6, n_embd=288, block_size=256, dropout=0.0)
    inputs = {"prompts": [list(range(64))] * 16, "batch_sizes": [1, 2, 4, 8, 16], "prompt_length": 64,
              "reply_length": 64, "uneven_prompts": False, "uneven_replies": False}
    with pytest.raises(jobs.LabError) as refused:
        jobs.limit_seconds(6, config, inputs, "cpu", 1)
    assert refused.value.code == "inference_too_long" and refused.value.status == 422
    assert "more than the 30 minutes a section may take" in refused.value.message
    assert refused.value.hint == "Choose fewer or smaller batch sizes, or shorter prompts and replies."
    smaller = {**inputs, "batch_sizes": [1, 2, 4], "prompts": [list(range(32))] * 4, "prompt_length": 32,
               "reply_length": 32}
    assert jobs.limit_seconds(6, config, smaller, "cpu", 1)[0] <= jobs.MAX_LIMIT_SECONDS
    # Section 6 at its caps runs on the largest shape each device was measured with: Medium
    # with 8,192 tokens at one thread, Medium with 100 tokens at four threads and on MPS.
    for vocab, device, threads in ((8192, "cpu", 1), (100, "cpu", 4), (100, "mps", 1)):
        measured = GPTConfig(vocab_size=vocab, **PRESETS["medium"], dropout=0.0)
        assert jobs.limit_seconds(6, measured, inputs, device, threads)[0] <= jobs.MAX_LIMIT_SECONDS


def test_a_stop_at_the_limit_says_whether_the_machine_was_busy(monkeypatch):
    monkeypatch.setattr(jobs.os, "cpu_count", lambda: 12)
    busy = jobs.timeout_error(6, 412.4, [63.2, 50.0, 40.0])
    assert busy.code == "inference_timeout" and busy.status == 503
    assert busy.message == ("Section 6 ran past its time limit of 412 seconds and was stopped; nothing was kept. "
                            "The machine was busy: its load average was 63.2 against 12 hardware threads, so other "
                            "processes were waiting for the processor and slowed the section.")
    quiet = jobs.timeout_error(8, 90.0, [3.1, 3.0, 2.0])
    assert quiet.message.endswith("The machine was not busy (load average 3.1 against 12 hardware threads), so this "
                                  "section needs more time than its limit allows here.")
    unknown = jobs.timeout_error(8, 90.0, None)
    assert "does not report its load" in unknown.message


class _CardTokeniser:
    """`vocab_size` tokens, writing each character of a record card as one token (the longest prompts)."""

    def __init__(self, vocab_size: int):
        self.inner = CharTokeniser.train(TEXT + "".join(card["prompt"] for card in cards.cards(count=32)))
        self.vocab_size, self.unknown_id = vocab_size, None

    def encode(self, text: str) -> list[int]:
        return self.inner.encode(text)

    def token_text(self, index: int) -> str:
        return "x"


def _largest_vocabulary(preset: str) -> int:
    """The most tokens a model of `preset` may have and still open in the lesson (32 MiB of 32-bit weights)."""
    from modellab.edge.protocol import MAX_WEIGHT_BYTES

    def parameters(vocab: int) -> int:
        return GPT(GPTConfig(vocab_size=vocab, dropout=0.0, **PRESETS[preset])).parameter_count()

    per_token = parameters(3) - parameters(2)
    return min(8192, (MAX_WEIGHT_BYTES // 4 - parameters(2)) // per_token + 2)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_sections_defaults_fit_under_the_ceiling_for_every_preset_and_vocabulary(preset):
    # A default the lab refuses is a fault: with no setting changed, every section must
    # plan on every preset, at every vocabulary size a run of it can have and still open
    # here (the tokenisers allow up to 8,192 tokens), on the CPU at one and four threads
    # and on MPS.
    for vocab in sorted({60, 300, 2000, 4096, _largest_vocabulary(preset)}):
        config = GPTConfig(vocab_size=vocab, dropout=0.0, **PRESETS[preset])
        rows = jobs.Rows("held-back text", [[1] * (config.block_size + 1)] * 16)
        for device, threads in (("cpu", 1), ("cpu", 4), ("mps", 1)):
            for section in limits.SECTIONS:
                request = jobs.check_body({"section": section, "run_id": "0" * 12, "threads": threads})
                inputs, _settings, _prompt = jobs.prepare(request, config, _CardTokeniser(vocab),
                                                          None if section == 9 else rows)
                limit, _ = jobs.limit_seconds(section, config, inputs, device, threads)
                assert limit <= jobs.MAX_LIMIT_SECONDS, (preset, vocab, device, threads, section)


def test_a_context_too_short_for_a_record_card_is_refused_saying_so():
    config = GPTConfig(vocab_size=60, dropout=0.0, **{**PRESETS["tiny"], "block_size": 16})
    request = jobs.check_body({"section": 9, "run_id": "0" * 12})
    with pytest.raises(jobs.LabError) as refused:
        jobs.prepare(request, config, _CardTokeniser(60), None)
    assert refused.value.code == "inference_too_long"
    assert refused.value.message.startswith("The longest record card is ")
    assert refused.value.message.endswith("tokens, which leaves no room for a reply in this model's context of 16.")
    assert refused.value.hint == "Choose a run with a longer context, or type a shorter prompt."
