"""The multiply-add estimate of a generation follows what the sampler really runs.

`forward_macs` is the lab's one estimate of a GPT forward pass (the microscope, Runs
scoring and Knowledge use it). `generation_macs` adds it up step by step with the rule
`model/sampling.py _next_logits` follows: with the key-value cache, only the positions
not yet cached run through the model; once the text passes the context, or without the
cache, the whole window runs every step. These tests check the estimate against the
positions each real step reports it computed and reused.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from modellab.inspect.model_prompt_forward import forward_macs, generation_macs, step_macs
from modellab.generation_limits import GENERATION_MAX_MACS, GPT_LIMITS
from modellab.inspect.model_prompt_types import MAX_MACS
from modellab.model.gpt import GPT, PRESETS, GPTConfig
from modellab.tokenisers.bpe import MAX_VOCAB_SIZE as BPE_MAX
from modellab.tokenisers.word import MAX_VOCAB_SIZE as WORD_MAX
from modellab.model.sampling import generate
from modellab.tokenisers.char import CharTokeniser


def _model(**switches) -> tuple[GPT, CharTokeniser]:
    torch.manual_seed(0)
    tokeniser = CharTokeniser(list("abcdefgh"))
    config = GPTConfig(vocab_size=tokeniser.vocab_size, n_layer=2, n_head=2, n_embd=16, block_size=12, **switches)
    return GPT(config).eval(), tokeniser


def _reported(model, tokeniser, ids, steps, use_cache) -> int:
    """The estimate rebuilt from the positions each real step computed and reused."""
    total = 0
    for step in generate(model, tokeniser, ids, max_new_tokens=steps, use_cache=use_cache, seed=1):
        read = step["computed_positions"] + step["reused_positions"]
        total += forward_macs(model.config, read, cached=step["reused_positions"])
    return total


@pytest.mark.parametrize("prompt", [1, 5, 12, 20])
@pytest.mark.parametrize("use_cache", [True, False])
def test_the_estimate_matches_the_positions_the_sampler_ran(prompt, use_cache):
    model, tokeniser = _model()
    ids = [index % tokeniser.vocab_size for index in range(prompt)]
    steps = 15  # crosses the 12-token context from every short prompt
    assert generation_macs(model.config, prompt, steps, use_cache=use_cache) == _reported(model, tokeniser, ids, steps, use_cache)


def test_without_the_cache_it_is_the_sum_the_microscope_uses():
    build = SimpleNamespace(n_layer=3, n_embd=24, vocab_size=50, block_size=10, use_mlp=False)
    expected = sum(forward_macs(build, min(4 + index, 10)) for index in range(9))
    assert generation_macs(build, 4, 9, use_cache=False) == expected


def test_a_cached_step_runs_only_its_new_positions():
    build = SimpleNamespace(n_layer=2, n_embd=8, vocab_size=10, block_size=64, use_mlp=True)
    # One new position reading 6: 12 C^2 + 2 * 6 * C per layer, then one row of logits.
    assert forward_macs(build, 6, cached=5) == 2 * (12 * 8**2 + 2 * 6 * 8) + 8 * 10
    assert forward_macs(build, 6, cached=0) == forward_macs(build, 6)
    assert list(step_macs(build, 5, 2, use_cache=True)) == [forward_macs(build, 5), forward_macs(build, 6, cached=5)]


WEB = Path(__file__).resolve().parents[2] / "web/src"
FULL_REQUEST = GPT_LIMITS.max_new_tokens.maximum  # 500, the most one generation request may ask for


def _preset(name: str, vocab_size: int, **changes) -> SimpleNamespace:
    """A run of the preset `name` with every part switched on (the MLP is the costly part)."""
    shape = {key: PRESETS[name][key] for key in ("n_layer", "n_embd", "block_size")}
    return SimpleNamespace(**{**shape, **changes}, vocab_size=vocab_size, use_mlp=True)


def _worst(build) -> int:
    """A full request at its worst: 500 tokens after an input past the context, without the
    cache, so every step runs the whole window."""
    return generation_macs(build, build.block_size + 1, FULL_REQUEST, use_cache=False)


def test_every_preset_writes_a_full_request_at_its_worst_within_the_generation_limit():
    """The generation limit is sized from the largest preset at the largest documented
    vocabulary (byte-pair and whole-word tokenisers stop at 8,192 tokens), and is the
    round number just above it."""
    for name in PRESETS:
        for vocab in (2, 100, 1024, BPE_MAX, WORD_MAX):
            assert _worst(_preset(name, vocab)) <= GENERATION_MAX_MACS, (name, vocab)
    worst = _worst(_preset("medium", max(BPE_MAX, WORD_MAX)))
    assert worst == FULL_REQUEST * forward_macs(_preset("medium", 8192), 256) == 1_179_648_000_000
    assert GENERATION_MAX_MACS - worst < 100_000_000_000
    # The other users of the estimate keep their own, smaller limit.
    assert MAX_MACS == 600_000_000 < GENERATION_MAX_MACS


def test_a_model_larger_than_the_presets_passes_the_generation_limit():
    assert _worst(_preset("medium", 30, n_layer=8, n_embd=384)) > GENERATION_MAX_MACS
    assert _worst(_preset("medium", 8192, block_size=1024)) > GENERATION_MAX_MACS


def test_the_lessons_that_generate_fit_the_generation_limit_on_the_course_run():
    """Course 1's reply-budget step and "Continue my phrase" cannot pass the generation
    limit on the run the course trains (the Tiny preset with a 64-token context,
    `training/routes.py start_training_lesson`), whatever its tokeniser and however long
    the input: no step costs more than a pass over the whole window at 8,192 tokens."""
    writes = (WEB / "content/courses/writes.ts").read_text()
    continuing = (WEB / "features/courses/widgets/Continue.tsx").read_text()
    small, large = map(int, re.search(r'kind: "budget", prompt: SAMPLE_OPENING, budgets: \[(\d+), (\d+)\]', writes).groups())
    new_tokens = int(re.search(r"export const NEW_TOKENS = (\d+);", continuing).group(1))
    assert (small, large) == (100, 500)
    window = forward_macs(_preset("tiny", max(BPE_MAX, WORD_MAX), block_size=64), 64)
    assert large * window <= GENERATION_MAX_MACS and new_tokens * window <= GENERATION_MAX_MACS


def test_the_cache_is_cheaper_only_while_the_text_fits_the_context():
    build = SimpleNamespace(n_layer=2, n_embd=64, vocab_size=300, block_size=64, use_mlp=True)
    # Past the context the sampler recomputes the whole window, cache or not.
    assert generation_macs(build, 80, 10, use_cache=True) == generation_macs(build, 80, 10, use_cache=False)
    assert generation_macs(build, 10, 10, use_cache=True) < generation_macs(build, 10, 10, use_cache=False)


@pytest.mark.parametrize(("count", "said"), [
    (640_000_000, "640 million"),
    (999_999_999, "1 billion"),  # rounded up to a thousand million, said in the next unit
    (1_000_000_000, "1 billion"),
    (1_450_000_000, "1.5 billion"),
    (999_950_000_000, "1 trillion"),
    (999_999_999_999, "1 trillion"),
    (1_000_000_000_000, "1 trillion"),
    (1_179_648_000_000, "1.2 trillion"),
    (1_200_000_000_000, "1.2 trillion"),
    (2_013_000_000_000, "2.1 trillion"),
    (12_345_600_000_000_000, "12,345.6 trillion"),
])
def test_an_amount_is_rounded_up_and_never_says_a_thousand_of_a_unit(count, said):
    from modellab.chat.routes import _amount

    assert _amount(count) == said


def test_a_character_tokeniser_fits_the_medium_preset_up_to_8743_distinct_characters():
    """A character tokeniser has no cap: its vocabulary is its distinct characters plus the
    unknown token. The Medium preset's full request at its worst fits up to 8,743 of them
    (a vocabulary of 8,744); a text with more is the one way a preset can pass the limit,
    as `docs/chat-and-generation.md` says."""
    assert CharTokeniser([chr(0x4E00 + n) for n in range(8_743)]).vocab_size == 8_744
    assert _worst(_preset("medium", 8_744)) <= GENERATION_MAX_MACS < _worst(_preset("medium", 8_745))
    docs = (Path(__file__).resolve().parents[2] / "docs/chat-and-generation.md").read_text()
    assert "8,743 distinct characters" in docs
