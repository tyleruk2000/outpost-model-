"""Every generation setting's limits, defined once per kind of model (lab-koq, lab-hhq.1).

A screen that lets a model write offers the same four settings: temperature, top-k,
the seed and the most new tokens to write. Each route validates them with the limits
here, and `GET /api/limits` (`limits_routes.py`) reports them to the web app, so a
field, its explanation and the server's check cannot disagree.

The limits are those the samplers really support:

- `GPT_LIMITS`: the lab's own GPT, sampled by `model/sampling.py` (Chat, Explore, the
  microscope, snippets and the OpenAI-compatible route).
- `NGRAM_LIMITS`: the count models of the N-gram lab, sampled by `ngram/core.py continuation`,
  which uses the same `adjust` for temperature.
- `OLLAMA_LIMITS`: the options the lab passes to a local Ollama model (`knowledge/ollama.py`).

Where one route needs other limits, the difference is a named record below, with the
reason beside it.
"""

from dataclasses import dataclass, replace
from typing import Any

from pydantic import Field

from modellab.model.sampling import GREEDY_BELOW, MAX_TEMPERATURE
from modellab.ngram.core import DEFAULT_NEW_TOKENS as NGRAM_DEFAULT_NEW_TOKENS
from modellab.ngram.limits import MAX_VOCAB as NGRAM_MAX_VOCAB

# A JSON number is read by the browser as a 64-bit float, exact only up to this.
LARGEST_EXACT_IN_A_BROWSER = 2**53 - 1


@dataclass(frozen=True)
class Limit:
    """One setting's allowed values: `minimum` to `maximum` inclusive (no maximum when
    None), and the default a route uses when the request leaves it out (None: the route
    has no single default, as when it depends on the model)."""

    minimum: int | float
    maximum: int | float | None
    default: int | float | None
    whole: bool = True

    def field(self, default: Any = ..., **extra) -> Any:
        """A pydantic `Field` that refuses a value outside this limit.

        `default` overrides this limit's own default (`None` for an optional setting);
        leave it out to use the limit's default.
        """
        chosen = self.default if default is ... else default
        return Field(default=chosen, **self._bounds(), **extra)

    def required(self, **extra) -> Any:
        """A pydantic `Field` with no default that refuses a value outside this limit."""
        return Field(**self._bounds(), **extra)

    def _bounds(self) -> dict:
        bounds: dict = {"ge": self.minimum}
        if self.maximum is not None:
            bounds["le"] = self.maximum
        if not self.whole:
            bounds["allow_inf_nan"] = False
        return bounds

    def allows(self, value: int | float) -> bool:
        """Whether `value` is within this limit."""
        return self.minimum <= value and (self.maximum is None or value <= self.maximum)

    def advertised(self) -> dict:
        """This limit as `GET /api/limits` reports it. A whole number the browser could
        not hold exactly (beyond 2^53 - 1) is sent as a decimal string."""
        def exact(value):
            if self.whole and value is not None and abs(value) > LARGEST_EXACT_IN_A_BROWSER:
                return str(value)
            return value
        return {"minimum": exact(self.minimum), "maximum": exact(self.maximum),
                "default": exact(self.default), "whole": self.whole}


@dataclass(frozen=True)
class GenerationLimits:
    """The four sampling settings of one kind of model.

    `top_k` 0 keeps every token. `top_k_beyond_vocabulary`: a top-k at or above the
    model's vocabulary size keeps every token too, so the sampler accepts it; the page
    says so rather than refusing it. `greedy_below`: temperatures under it are treated
    as 0 (`sampling.py adjust`), or None where the sampler has no such rule.
    """

    temperature: Limit
    top_k: Limit
    seed: Limit
    max_new_tokens: Limit
    greedy_below: float | None
    top_k_beyond_vocabulary: bool

    def advertised(self) -> dict:
        """These limits as `GET /api/limits` reports them."""
        return {"temperature": self.temperature.advertised(), "top_k": self.top_k.advertised(),
                "seed": self.seed.advertised(), "max_new_tokens": self.max_new_tokens.advertised(),
                "greedy_below": self.greedy_below, "top_k_beyond_vocabulary": self.top_k_beyond_vocabulary}


# torch.Generator would take seeds up to 2**64 - 1. The bound is the largest signed
# 64-bit integer instead, for safety: such a seed fits every integer type it can pass
# through on the way, signed or not.
MAX_GPT_SEED = 2**63 - 1

GPT_LIMITS = GenerationLimits(
    # Finite and at most MAX_TEMPERATURE: far beyond 1 every token is about equally
    # likely, so higher would show nothing new (`sampling.py`).
    temperature=Limit(0, MAX_TEMPERATURE, 1.0, whole=False),
    # No fixed maximum: `adjust` keeps every token for 0 and for any k at or above the
    # vocabulary size, and the vocabulary differs from model to model.
    top_k=Limit(0, None, None),
    seed=Limit(0, MAX_GPT_SEED, 0),
    # One request writes at most 500 tokens; Chat's default reply is 100.
    max_new_tokens=Limit(1, 500, 100),
    greedy_below=GREEDY_BELOW,
    top_k_beyond_vocabulary=True,
)

# The most estimated multiply-adds one generation request (`POST /api/generate`) may need
# on the lab's own GPT (`chat/routes.py work`), estimated with `inspect/model_prompt_forward.py
# generation_macs`. Sized so every preset (`model/gpt.py PRESETS`) can write a full request
# (owner's decision of 19 December 2026), and a model larger than the presets is refused.
# The worst case is the Medium preset (6 layers, width 288, context 256) at the largest
# capped vocabulary (8,192 tokens, the cap of the byte-pair and whole-word tokenisers; a
# character tokeniser has no cap: its vocabulary is its distinct characters plus the unknown
# token, and Medium fits up to 8,743 characters, a vocabulary of 8,744): 500 tokens (`GPT_LIMITS.max_new_tokens`) after an input past the context without
# the cache, so every step runs the whole 256-token window:
# 500 * (6 * (12 * 256 * 288**2 + 2 * 256**2 * 288) + 256 * 288 * 8192) = 1,179,648,000,000.
# Rounded up to 1.2 trillion. Separate from the 600 million (`inspect/model_prompt_types.py
# MAX_MACS`) that the microscope, Runs scoring and the Knowledge lab keep to. Chat keeps to
# no limit: a reply is a ceiling that ends at its first line break.
GENERATION_MAX_MACS = 1_200_000_000_000

# Named difference: the microscope's prompt route (`inspect/model_prompt_types.py
# Sample`) has a separate greedy mode, so its sample mode starts above the greedy
# range and needs a top-k of at least 1 (leaving it out keeps every token), up to the
# largest vocabulary that route accepts (its MAX_VOCAB; `tests/test_generation_limits.py`
# checks the two agree). It records every step's full evidence, so it writes at most 8
# steps, and its seed travels as a decimal string, so it is never rounded on the way.
MICROSCOPE_SAMPLE_LIMITS = replace(
    GPT_LIMITS,
    temperature=Limit(GREEDY_BELOW, MAX_TEMPERATURE, None, whole=False),
    top_k=Limit(1, 2048, None),
    seed=Limit(0, MAX_GPT_SEED, None),
    max_new_tokens=Limit(1, 8, None),
    top_k_beyond_vocabulary=False,
)

NGRAM_LIMITS = GenerationLimits(
    # The same `adjust` as the GPT, so the same scale and the same maximum.
    temperature=Limit(0, MAX_TEMPERATURE, 1.0, whole=False),
    # The largest vocabulary an N-gram model may have (`ngram/limits.py MAX_VOCAB`).
    top_k=Limit(0, NGRAM_MAX_VOCAB, None),
    # Named difference: the N-gram lab passes the seed straight to torch.Generator,
    # which takes any 64-bit pattern, signed or not (`ngram/core.py continuation`).
    seed=Limit(-(2**63), 2**64 - 1, 0),
    # A count model writes a token in microseconds, so one request may write more.
    max_new_tokens=Limit(1, 4096, NGRAM_DEFAULT_NEW_TOKENS),
    greedy_below=GREEDY_BELOW,
    top_k_beyond_vocabulary=True,
)

OLLAMA_LIMITS = GenerationLimits(
    # The options the lab passes to Ollama (`knowledge/ollama.py _options`). The code
    # records no reason for these ranges.
    temperature=Limit(0, 2, None, whole=False),
    top_k=Limit(0, 2048, None),
    seed=Limit(0, 2**31 - 1, None),
    # Ollama is asked for 256 tokens unless the request names a number.
    max_new_tokens=Limit(1, 2048, 256),
    greedy_below=None,
    top_k_beyond_vocabulary=False,
)

# Named difference: the Knowledge lab sends one set of settings to whichever answer
# model is chosen, the lab's GPT or Ollama, so its temperature, top-k and seed are the
# ranges both accept: Ollama's (a top-k of at least 1; leaving it out keeps every
# token). Its reply limit is each model's own (`KNOWLEDGE_NATIVE_NEW_TOKENS` for the
# GPT, Ollama's for Ollama), and it chooses the reply length from the model when the
# request leaves it out.
# Its defaults are greedy (temperature 0) and seed 0 (`knowledge/generation_types.py`).
KNOWLEDGE_LIMITS = replace(OLLAMA_LIMITS, temperature=Limit(0, 2, 0.0, whole=False), top_k=Limit(1, 2048, None),
                    seed=Limit(0, 2**31 - 1, 0), max_new_tokens=Limit(1, 2048, None))
KNOWLEDGE_NATIVE_NEW_TOKENS = GPT_LIMITS.max_new_tokens.maximum
# The context Ollama is asked to allocate, in tokens (`knowledge/ollama.py _options`);
# the Knowledge lab asks for 4,096 unless the person chooses another.
OLLAMA_CONTEXT = Limit(256, 32768, 4096)

KINDS: dict[str, GenerationLimits] = {
    "gpt": GPT_LIMITS,
    "microscope_sample": MICROSCOPE_SAMPLE_LIMITS,
    "ngram": NGRAM_LIMITS,
    "ollama": OLLAMA_LIMITS,
    "knowledge": KNOWLEDGE_LIMITS,
}


def advertised() -> dict:
    """Every kind's generation limits, as `GET /api/limits` reports them."""
    shown = {name: limits.advertised() for name, limits in KINDS.items()}
    shown["knowledge"]["native_max_new_tokens"] = KNOWLEDGE_NATIVE_NEW_TOKENS
    shown["knowledge"]["num_ctx"] = OLLAMA_CONTEXT.advertised()
    return shown


