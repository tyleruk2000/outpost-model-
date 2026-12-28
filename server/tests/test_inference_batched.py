"""The inference lesson's batched forward pass and batch measures
(`modellab/inference/batched.py`), phase 2.

Every model here is a small random GPT built in the test, on the CPU, so nothing needs
model files. Timings are recorded, never asserted: the machine is shared.
"""

import dataclasses
import inspect
import json
import math

import pytest
import torch

from modellab.inference import batched, cache_lab
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from prerequisites import needs_mps

VOCAB = 40


def model_for(preset: str, seed: int = 0, **switches) -> GPT:
    torch.manual_seed(seed)
    model = GPT(GPTConfig(vocab_size=VOCAB, **PRESETS[preset], **switches))
    # As in the cache tests: larger token embeddings make a random model's guesses
    # depend on the context, so a wrong mask or position changes the logits visibly.
    with torch.no_grad():
        model.tok_emb.weight.normal_(0.0, 0.05)
    return model.eval()


def prompts(lengths: list[int], seed: int = 1) -> list[list[int]]:
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (length,), generator=generator).tolist() for length in lengths]


def gpt_logits_with_cache(model: GPT, idx: torch.Tensor, steps: int) -> tuple[list[torch.Tensor], list]:
    """`GPT.forward` with the cache: the prefill, then `steps` greedy decode steps."""
    cache: list = []
    outputs = []
    with torch.no_grad():
        logits, _ = model(idx, cache=cache)
        outputs.append(logits)
        for _ in range(steps):
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)  # (B, 1)
            logits, _ = model(nxt, cache=cache)
            outputs.append(logits)
    return outputs, cache


def batched_logits_with_cache(model: GPT, idx: torch.Tensor, steps: int) -> tuple[list[torch.Tensor], list]:
    """The same through `batched_forward`, on an unpadded batch."""
    B, T = idx.shape
    positions = torch.arange(T).expand(B, T)
    key_mask = torch.ones(B, T, dtype=torch.bool)
    cache: list = []
    outputs = []
    with torch.no_grad():
        logits = batched.batched_forward(model, idx, positions, key_mask, cache)
        outputs.append(logits)
        for step in range(steps):
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            key_mask = torch.cat([key_mask, torch.ones(B, 1, dtype=torch.bool)], dim=1)
            logits = batched.batched_forward(model, nxt, torch.full((B, 1), T + step), key_mask, cache)
            outputs.append(logits)
    return outputs, cache


SWITCHES_OFF = [{}, {"use_position": False}, {"use_residual": False}, {"use_layer_norm": False},
                {"use_mlp": False}, {"tie_weights": False}, {"dropout": 0.1}]


# Drift guard 1: bit for bit with `GPT.forward` on unpadded batches


@pytest.mark.parametrize("preset", ["tiny", "small", "medium"])
@pytest.mark.parametrize("switches", SWITCHES_OFF, ids=lambda s: ",".join(f"{k}={v}" for k, v in s.items()) or "default")
@pytest.mark.parametrize("B", [1, 3])
def test_an_unpadded_batch_is_bit_for_bit_the_models_own_forward(preset, switches, B):
    model = model_for(preset, **switches)
    T = 7
    idx = torch.tensor(prompts([T] * B))
    # Without the cache: one call over the whole batch.
    with torch.no_grad():
        expected, _ = model(idx)
        got = batched.batched_forward(model, idx, torch.arange(T).expand(B, T), torch.ones(B, T, dtype=torch.bool))
    assert torch.equal(got, expected)
    # With the cache: the prefill and three decode steps, and the caches themselves.
    expected_steps, expected_cache = gpt_logits_with_cache(model, idx, steps=3)
    got_steps, got_cache = batched_logits_with_cache(model, idx, steps=3)
    for want, have in zip(expected_steps, got_steps, strict=True):
        assert torch.equal(have, want)
    for (k_want, v_want), (k_have, v_have) in zip(expected_cache, got_cache, strict=True):
        assert torch.equal(k_have, k_want) and torch.equal(v_have, v_want)


# Drift guard 3: every field of `GPTConfig` is one `batched.py` declares it handles


def test_every_config_field_is_handled_or_refused_by_name():
    # A new switch in `gpt.py` fails here until `batched.py` handles or refuses it.
    assert {field.name for field in dataclasses.fields(GPTConfig)} == set(batched.HANDLED_CONFIG)


def test_the_handled_config_says_how_each_field_is_handled():
    assert all(isinstance(how, str) and how for how in batched.HANDLED_CONFIG.values())


# Drift guard 4: no edits, no capture


def test_edits_and_capture_are_not_accepted():
    parameters = set(inspect.signature(batched.batched_forward).parameters)
    assert parameters == {"model", "idx", "positions", "key_mask", "cache"}


def test_a_model_without_the_causal_mask_is_refused_by_name():
    model = model_for("tiny", use_causal_mask=False)
    idx = torch.tensor(prompts([4]))
    with pytest.raises(ValueError, match="use_causal_mask"):
        batched.batched_forward(model, idx, torch.arange(4).expand(1, 4), torch.ones(1, 4, dtype=torch.bool))


def test_shapes_that_do_not_agree_are_refused():
    model = model_for("tiny")
    idx = torch.tensor(prompts([4, 4]))
    with pytest.raises(ValueError, match="positions"):
        batched.batched_forward(model, idx, torch.arange(3).expand(2, 3), torch.ones(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="key mask"):
        batched.batched_forward(model, idx, torch.arange(4).expand(2, 4), torch.ones(2, 5, dtype=torch.bool))


def test_a_position_past_the_context_is_refused():
    model = model_for("tiny")  # context 64
    idx = torch.tensor(prompts([2]))
    with pytest.raises(ValueError, match="context"):
        batched.batched_forward(model, idx, torch.tensor([[63, 64]]), torch.ones(1, 2, dtype=torch.bool))


# Left padding, written out


def test_left_padding_by_hand():
    # Prompts of lengths 2 and 4: the shorter one gets 2 pad columns on the left, and its
    # real tokens positions 0 and 1 from column 2 on.
    batch = batched.left_pad([[7, 8], [1, 2, 3, 4]], pad_id=0)
    assert batch.idx.tolist() == [[0, 0, 7, 8], [1, 2, 3, 4]]
    assert batch.positions.tolist() == [[0, 0, 0, 1], [0, 1, 2, 3]]
    assert batch.key_mask.tolist() == [[False, False, True, True], [True, True, True, True]]
    assert batch.pads == [2, 0]


def test_left_padding_to_a_wider_width():
    batch = batched.left_pad([[5], [6, 7]], width=3)
    assert batch.idx.tolist() == [[0, 0, 5], [0, 6, 7]]
    assert batch.pads == [2, 1]
    with pytest.raises(ValueError):
        batched.left_pad([[1, 2, 3]], width=2)
    with pytest.raises(ValueError):
        batched.left_pad([[1], []])


# Drift guard 2: ragged rows against each prompt alone


def alone_logits(model: GPT, prompt: list[int], tokens: list[int]) -> list[torch.Tensor]:
    """Each step's last-position logits for `prompt` alone with the cache, fed `tokens`."""
    reply = cache_lab.run_reply(model, prompt, max_new_tokens=len(tokens), feed=tokens)
    return reply.logits


@pytest.mark.parametrize("preset", ["tiny", "small"])
def test_ragged_rows_match_each_prompt_alone_at_every_step(preset):
    model = model_for(preset)
    rows = prompts([5, 12, 20])
    together = batched.write_together(model, rows, reply_lengths=[6, 6, 6])
    for row, prompt in enumerate(rows):
        tokens = together.tokens[row]
        expected = alone_logits(model, prompt, tokens)
        for step, (want, have) in enumerate(zip(expected, together.logits[row], strict=True)):
            assert not torch.isnan(have).any()
            # Not bitwise: the padded row sums longer score rows in a different order.
            # The review's sketch measured at most 4.5e-7 with these lengths; 1e-5 leaves
            # room for a trained run's larger logits (phase 1 measured up to 3.8e-6 for
            # cached against uncached on Medium).
            assert (have - want).abs().max() < 1e-5, f"row {row}, step {step}"
        # Greedy both ways, so the tokens agree too (decision 8).
        assert tokens == [int(want.argmax()) for want in expected]


def test_every_real_position_of_a_ragged_prefill_matches_its_prompt_alone():
    # Not only the last column: each real column's logits against the same prompt alone
    # through `GPT.forward`, and the positions the position table is given.
    model = model_for("tiny")
    rows = prompts([3, 9, 1])
    batch = batched.left_pad(rows)
    seen = []
    hook = model.pos_emb.register_forward_hook(lambda module, inputs, output: seen.append(inputs[0].clone()))
    with torch.no_grad():
        ours = batched.batched_forward(model, batch.idx, batch.positions, batch.key_mask)
    hook.remove()
    assert seen[0].tolist() == [[0] * 6 + [0, 1, 2], list(range(9)), [0] * 9]
    for row, prompt in enumerate(rows):
        with torch.no_grad():
            alone, _ = model(torch.tensor([prompt]))
        real = ours[row, batch.pads[row]:]
        # Measured by the review: at most 1.2e-6 here (Tiny) and 1.9e-6 on Small.
        assert (real - alone[0]).abs().max() < 1e-5
        assert torch.equal(real.argmax(dim=-1), alone[0].argmax(dim=-1))


def test_no_real_position_reads_a_pad_bit_for_bit():
    # What the key mask promises: a pad key's weight is exactly 0, so whatever the pad
    # columns hold (any ids, any positions), every real column's logits and every real
    # key and value in the cache are the same to the bit, in the prefill and in the
    # decode steps after it. The pad columns themselves are computed and do change.
    model = model_for("tiny")
    rows = prompts([3, 9, 1])
    batch = batched.left_pad(rows)
    generator = torch.Generator().manual_seed(5)
    idx, positions = batch.idx.clone(), batch.positions.clone()
    for row, pad in enumerate(batch.pads):
        idx[row, :pad] = torch.randint(0, VOCAB, (pad,), generator=generator)
        positions[row, :pad] = torch.randint(0, model.config.block_size, (pad,), generator=generator)

    def run(idx, positions):
        cache, outputs, key_mask = [], [], batch.key_mask
        with torch.no_grad():
            logits = batched.batched_forward(model, idx, positions, key_mask, cache)
            outputs.append(logits)
            nxt_position = torch.tensor([[len(prompt)] for prompt in rows])
            for step in range(3):
                nxt = torch.tensor([[11 + step]] * len(rows))  # the same new tokens both times
                key_mask = torch.cat([key_mask, torch.ones(len(rows), 1, dtype=torch.bool)], dim=1)
                outputs.append(batched.batched_forward(model, nxt, nxt_position + step, key_mask, cache))
        return outputs, cache

    plain, plain_cache = run(batch.idx, batch.positions)
    changed, changed_cache = run(idx, positions)
    for row, pad in enumerate(batch.pads):
        assert torch.equal(plain[0][row, pad:], changed[0][row, pad:])
        for step in range(1, 4):
            assert torch.equal(plain[step][row], changed[step][row])
        for (k_a, v_a), (k_b, v_b) in zip(plain_cache, changed_cache, strict=True):
            assert torch.equal(k_a[row, :, pad:], k_b[row, :, pad:]) and torch.equal(v_a[row, :, pad:], v_b[row, :, pad:])
    assert not torch.equal(plain[0][0, :6], changed[0][0, :6])


def test_a_ragged_batch_runs_to_the_edge_of_the_context():
    # The longest prompt and reply fill the context exactly; a shorter row finishes early.
    # Each row's every step against its prompt alone without the cache.
    model = model_for("tiny")  # context 64
    rows = prompts([3, 9, 1])
    reply_lengths = [64 - 9, 10, 64 - 9]
    together = batched.write_together(model, rows, reply_lengths=reply_lengths)
    assert [len(tokens) for tokens in together.tokens] == reply_lengths
    assert together.steps[-1]["key_slots"] == 3 * 63
    for row, prompt in enumerate(rows):
        sequence = list(prompt)
        for step, token in enumerate(together.tokens[row]):
            with torch.no_grad():
                alone, _ = model(torch.tensor([sequence]))
            # Measured by the review: at most 7.2e-7.
            assert (together.logits[row][step] - alone[0, -1]).abs().max() < 1e-5
            assert int(alone[0, -1].argmax()) == token
            sequence.append(token)
    with pytest.raises(ValueError, match="context"):
        batched.write_together(model, rows, reply_lengths=[64 - 8, 1, 1])


def test_a_fully_padded_first_column_gives_no_nan_in_any_layer():
    # Every row is padded at column 0, so in every layer the first column's query sees
    # only itself, and no real query sees its key.
    model = model_for("tiny")
    rows = prompts([3, 6])
    batch = batched.left_pad(rows, width=8)
    assert not batch.key_mask[:, 0].any()
    cache: list = []
    with torch.no_grad():
        logits = batched.batched_forward(model, batch.idx, batch.positions, batch.key_mask, cache)
    assert not torch.isnan(logits).any()
    for k, v in cache:
        assert not torch.isnan(k).any() and not torch.isnan(v).any()
    for row, prompt in enumerate(rows):
        with torch.no_grad():
            want, _ = model(torch.tensor([prompt]))
        assert (logits[row, -1] - want[0, -1]).abs().max() < 1e-5


def test_what_the_models_own_forward_gets_wrong_on_a_ragged_batch():
    # The reason `batched.py` exists: left-padded through `GPT.forward`, the short row's
    # real tokens get the wrong positions and attend to the pads.
    model = model_for("tiny")
    rows = prompts([3, 9])
    batch = batched.left_pad(rows)
    with torch.no_grad():
        theirs, _ = model(batch.idx)
        ours = batched.batched_forward(model, batch.idx, batch.positions, batch.key_mask)
        alone, _ = model(torch.tensor([rows[0]]))
    assert (ours[0, -1] - alone[0, -1]).abs().max() < 1e-5
    assert (theirs[0, -1] - alone[0, -1]).abs().max() > 1e-3


# Writing together


def test_write_together_counts_positions_and_padding():
    model = model_for("tiny")
    rows = prompts([2, 4])
    together = batched.write_together(model, rows, reply_lengths=[3, 1])
    # Static batching: both rows run 3 steps; row 1 stops being read after its 1 token.
    assert [len(tokens) for tokens in together.tokens] == [3, 1]
    assert [step["computed_positions"] for step in together.steps] == [8, 2, 2]  # B x columns, then B x 1
    assert [step["key_slots"] for step in together.steps] == [8, 10, 12]
    assert [step["masked_key_slots"] for step in together.steps] == [2, 2, 2]
    assert together.pads == [2, 0]
    for step in together.steps:
        assert step["forward_ms"] >= 0 and step["pick_ms"] >= 0


def test_write_together_stays_inside_the_context():
    model = model_for("tiny")  # context 64
    with pytest.raises(ValueError, match="context"):
        batched.write_together(model, prompts([60, 10]), reply_lengths=[5, 5])
    with pytest.raises(ValueError):
        batched.write_together(model, prompts([4]), reply_lengths=[0])
    with pytest.raises(ValueError):
        batched.write_together(model, prompts([4, 4]), reply_lengths=[3])


def test_write_together_refuses_a_model_without_the_causal_mask():
    model = model_for("tiny", use_causal_mask=False)
    with pytest.raises(ValueError, match="use_causal_mask"):
        batched.write_together(model, prompts([4]), reply_lengths=[2])


# The padding shares and the spread of lengths, worked by hand


def test_padding_shares_by_hand():
    # Prompts 2 and 4 long, replies 3 and 1 long (as above).
    # Prefill: 2 pad positions of 2 x 4 = 8.
    # Decode steps 1 and 2: keys 5 then 6 per row, so 2 x 5 + 2 x 6 = 22 key slots, of
    #   which row 0's 2 pad keys at each step are masked: 4 of 22.
    # Endings: 2 rows x 3 steps = 6 row-steps; row 1 finished after 1, so 2 of 6 wasted.
    shares = batched.padding_shares(prompt_lengths=[2, 4], reply_lengths=[3, 1])
    assert shares == {
        "prefill": {"pad_positions": 2, "positions": 8, "share": 0.25},
        "decode": {"masked_key_slots": 4, "key_slots": 22, "share": 4 / 22},
        "endings": {"row_steps_after_end": 2, "row_steps": 6, "share": 2 / 6},
    }


def test_padding_shares_are_zero_for_equal_lengths():
    shares = batched.padding_shares(prompt_lengths=[5, 5, 5], reply_lengths=[4, 4, 4])
    assert [shares[part]["share"] for part in ("prefill", "decode", "endings")] == [0.0, 0.0, 0.0]


def test_padding_shares_with_a_single_step_reply_have_no_decode_slots():
    shares = batched.padding_shares(prompt_lengths=[2, 4], reply_lengths=[1, 1])
    assert shares["decode"] == {"masked_key_slots": 0, "key_slots": 0, "share": 0.0}


def test_padding_shares_match_what_write_together_counted():
    model = model_for("tiny")
    lengths, replies = [3, 7, 5], [4, 2, 4]
    together = batched.write_together(model, prompts(lengths), reply_lengths=replies)
    shares = batched.padding_shares(prompt_lengths=lengths, reply_lengths=replies)
    decode = together.steps[1:]
    assert shares["decode"]["key_slots"] == sum(step["key_slots"] for step in decode)
    assert shares["decode"]["masked_key_slots"] == sum(step["masked_key_slots"] for step in decode)
    assert shares["prefill"]["pad_positions"] == sum(together.pads)
    assert shares["prefill"]["positions"] == together.steps[0]["computed_positions"]


def test_spread_lengths_from_a_quarter_to_all_of_it():
    # 32 over 4 rows: from 8 to 32 in equal steps of 8.
    assert batched.spread_lengths(32, 4) == [8, 16, 24, 32]
    # 10 over 3 rows: 2.5, 6.25, 10, rounded half to even: 2, 6, 10.
    assert batched.spread_lengths(10, 3) == [2, 6, 10]
    assert batched.spread_lengths(9, 1) == [9]
    # Never below one token.
    assert batched.spread_lengths(2, 4) == [1, 1, 2, 2]


# Throughput and waiting, from hand-made rows


def test_one_after_another_summary_by_hand():
    # Two replies, two steps each; the step times are forward + pick.
    replies = [
        [{"forward_ms": 3.0, "pick_ms": 1.0}, {"forward_ms": 1.0, "pick_ms": 1.0}],  # 4, then 2: 6 ms
        [{"forward_ms": 2.0, "pick_ms": 0.0}, {"forward_ms": 1.5, "pick_ms": 0.5}],  # 2, then 2: 4 ms
    ]
    summary = batched.summarise_alone(replies)
    assert summary["total_ms"] == 10.0
    assert summary["tokens"] == 4
    assert summary["tokens_per_second"] == pytest.approx(400.0)
    # The second reply's first token comes after the whole first reply: 6 + 2.
    assert summary["first_token_ms"] == [4.0, 8.0]


def test_together_summary_by_hand():
    steps = [{"forward_ms": 5.0, "pick_ms": 1.0}, {"forward_ms": 2.0, "pick_ms": 0.5},
             {"forward_ms": 2.5, "pick_ms": 0.5}]
    summary = batched.summarise_together(steps, reply_lengths=[3, 2])
    assert summary["total_ms"] == 11.5
    assert summary["tokens"] == 5  # tokens read: 3 + 2, not the 6 row-steps computed
    assert summary["tokens_per_second"] == pytest.approx(5 / 0.0115)
    assert summary["first_token_ms"] == [6.0, 6.0]  # every reply waits for the one prefill
    assert summary["step_wait_ms"] == [2.5, 3.0]


# The section, end to end on a random model


def test_batching_section_records_everything_and_agrees_with_alone():
    model = model_for("tiny")
    result = batched.batching(model, prompts([16] * 4), batch_sizes=[1, 2, 4], prompt_length=16, reply_length=6,
                              uneven_prompts=True, uneven_replies=True, repetitions=2)
    assert result["machine"]["threads"] == torch.get_num_threads()
    assert result["settings"]["batch_sizes"] == [1, 2, 4]
    # One warm-up per batch size, then the repetitions, each with both ways.
    for size in (1, 2, 4):
        reps = [rep for rep in result["repetitions"] if rep["batch_size"] == size]
        assert [rep["warmup"] for rep in reps] == [True, False, False]
        for rep in reps:
            for way in ("together", "alone"):
                assert rep[way]["load_before"] is None or len(rep[way]["load_before"]) == 3
                assert "load_after" in rep[way]
    by_size = {entry["batch_size"]: entry for entry in result["summary"]["by_batch_size"]}
    assert set(by_size) == {1, 2, 4}
    # The alone runs' step times are kept as two columns per reply, to keep records small.
    last = result["repetitions"][-1]
    assert [len(reply["forward_ms"]) for reply in last["alone"]["replies"]] == batched.spread_lengths(6, 4)
    assert [len(reply["pick_ms"]) for reply in last["alone"]["replies"]] == batched.spread_lengths(6, 4)
    largest = by_size[4]
    assert largest["prompt_lengths"] == [4, 8, 12, 16]
    assert largest["reply_lengths"] == batched.spread_lengths(6, 4)
    assert largest["same"]["tokens_equal"] is True
    assert largest["same"]["worst_gap"]["gap"] < 1e-5
    assert largest["padding"]["prefill"]["share"] > 0
    assert len(largest["together"]["first_token_ms"]["median"]) == 4
    # The record is plain JSON and holds no tensors.
    json.dumps(result)


def test_a_greedy_pick_that_flips_is_reported_not_hidden(monkeypatch):
    # Greedy picks together and alone are not guaranteed equal: the logits differ by
    # rounding, so a near tie can tip one way in the batch and the other alone. Stand in
    # for that by making one alone run draw a different token at step 2 of reply 1: the
    # summary must say the tokens parted there, and the gap must still be measured at
    # every position (the alone run is fed the batch's tokens, so it stays comparable).
    real_run_reply = batched.run_reply

    def flipping_run_reply(model, ids, **kwargs):
        reply = real_run_reply(model, ids, **kwargs)
        if len(ids) == 8:  # reply 1 of the batch of 2 (prompt lengths 2 and 8)
            reply.rows[2]["drawn"] = (reply.rows[2]["drawn"] + 1) % VOCAB
        return reply

    monkeypatch.setattr(batched, "run_reply", flipping_run_reply)
    model = model_for("tiny")
    result = batched.batching(model, prompts([8] * 2), batch_sizes=[2], prompt_length=8, reply_length=5,
                              uneven_prompts=True, repetitions=1)
    same = result["summary"]["by_batch_size"][0]["same"]
    assert same["tokens_equal"] is False
    assert same["parted_at"] == 2
    assert len(same["worst_gap_by_reply"]) == 2 and same["worst_gap"]["gap"] < 1e-5


def test_batching_with_too_few_prompts_is_refused():
    model = model_for("tiny")
    with pytest.raises(ValueError, match="prompts"):
        batched.batching(model, prompts([16] * 2), batch_sizes=[4], prompt_length=16, reply_length=4)
    with pytest.raises(ValueError, match="tokens"):
        batched.batching(model, prompts([8] * 4), batch_sizes=[4], prompt_length=16, reply_length=4)


@needs_mps
def test_a_ragged_batch_runs_on_mps_without_nan():
    # Gaps on MPS are shown as measured, never asserted; only that it runs and stays finite.
    model = model_for("tiny").to("mps")
    result = batched.batching(model, prompts([12] * 3), batch_sizes=[3], prompt_length=12, reply_length=4,
                              uneven_prompts=True, uneven_replies=True, repetitions=1)
    assert result["machine"]["device"].startswith("mps")
    assert math.isfinite(result["summary"]["by_batch_size"][0]["same"]["worst_gap"]["gap"])
