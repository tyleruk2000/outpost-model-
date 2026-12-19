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


def _lesson_run(vocab_size: int) -> SimpleNamespace:
    """The run course 1 trains (`training/routes.py start_training_lesson`): the Tiny
    preset with a 64-token context, every part switched on."""
    return SimpleNamespace(**{key: PRESETS["tiny"][key] for key in ("n_layer", "n_embd")},
                           block_size=64, vocab_size=vocab_size, use_mlp=True)


def test_the_lessons_that_generate_fit_the_limit_on_the_course_run():
    """Course 1's two generating steps, with their built-in settings, cannot pass the limit
    on the run the course trains, whatever byte-pair or whole-word tokeniser it reads (at
    most 8,192 tokens) and however many tokens it makes of the text (at most one per byte)."""
    writes = (WEB / "content/courses/writes.ts").read_text()
    continuing = (WEB / "features/courses/widgets/Continue.tsx").read_text()
    opening = re.search(r'const SAMPLE_OPENING = "(.*)";', writes).group(1)
    small, large = map(int, re.search(r'kind: "budget", prompt: SAMPLE_OPENING, budgets: \[(\d+), (\d+)\]', writes).groups())
    new_tokens = int(re.search(r"export const NEW_TOKENS = (\d+);", continuing).group(1))
    starters = set(re.findall(r'kind: "continue", starter: "([^"]+)"', writes))
    assert small < large and starters
    for vocab in (100, 300, 1024, BPE_MAX, WORD_MAX):
        build = _lesson_run(vocab)
        for length in range(1, len(opening.encode()) + 1):
            assert generation_macs(build, length, large, use_cache=True) <= MAX_MACS, (vocab, length)
        for starter in starters:
            for length in range(1, len(starter.encode()) + 1):
                assert generation_macs(build, length, new_tokens, use_cache=True) <= MAX_MACS, (vocab, length)
    # The bound behind this: no step costs more than a pass over the whole 64-token window.
    assert large * forward_macs(_lesson_run(BPE_MAX), 64) <= MAX_MACS


def test_the_cache_is_cheaper_only_while_the_text_fits_the_context():
    build = SimpleNamespace(n_layer=2, n_embd=64, vocab_size=300, block_size=64, use_mlp=True)
    # Past the context the sampler recomputes the whole window, cache or not.
    assert generation_macs(build, 80, 10, use_cache=True) == generation_macs(build, 80, 10, use_cache=False)
    assert generation_macs(build, 10, 10, use_cache=True) < generation_macs(build, 10, 10, use_cache=False)
