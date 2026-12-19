"""Explicit bounded generation with evidence from the native sampling loop."""

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict

import torch

from modellab.inspect.checkpoint import Manifest, Source
from modellab.inspect.model_prompt_forward import (
    PreparedPrompt, PromptCalculation, _encode, _limit, _piece, _problem, _source_incomplete, _values, generation_macs,
)
from modellab.inspect.model_prompt_types import (
    MAX_GENERATION_BYTES, MAX_MACS, MAX_STREAM_TOTAL, Decision, GeneratePrompt, GenerationEvidence,
    ObservePrompt, PredictionView, Sample, SampleInterval,
)
from modellab.model import sampling
from modellab.model.gpt import GPT
from modellab.tokenisers.store import ReadyTokeniser


class GenerationCalculation:
    """One exact save and a new private draw stream from the submitted IDs."""

    def __init__(self, request: GeneratePrompt):
        self.request = request
        self._planner = PromptCalculation(ObservePrompt(
            primary=request.primary, input=request.input, window_policy=request.window_policy,
            view=PredictionView(kind="prediction"),
        ))
        self._plan: PreparedPrompt | None = None

    @property
    def sources(self) -> tuple[Source, ...]:
        return self._planner.sources

    def prepare(self, manifest: Manifest, frozen: ReadyTokeniser) -> PreparedPrompt:
        plan = self._planner.prepare(manifest, frozen)
        build = plan.source.architecture
        settings = self.request.settings
        if plan.retained.total + settings.steps > MAX_STREAM_TOTAL:
            raise _problem("prompt_window_invalid", "The generated text would exceed the supported position range.",
                           "Choose an input with a smaller supplied token offset.")
        if isinstance(settings, Sample) and settings.top_k is not None and settings.top_k > build.vocab_size:
            raise _problem("prompt_top_k_invalid", "Top-k exceeds the size of this vocabulary.",
                           "Use a smaller top-k or use all vocabulary pieces.")
        length = len(plan.retained.ids)
        # Each step reads up to the model's own context, as Chat does. The input is at most
        # 128 tokens (`MAX_CONTEXT`), but a later step may read more on a model whose context
        # is larger; the multiply-add limit and the 2 MiB evidence limit bound it (lab-06k).
        # It runs without the key-value cache (`evaluate`), so every step runs its whole window.
        if generation_macs(build, length, settings.steps, use_cache=False) > MAX_MACS:
            raise _limit("This generation exceeds 600 million estimated multiply-adds.")
        self._plan = plan
        return plan

    def evaluate(self, model: GPT, plan: PreparedPrompt, check_stop: Callable[[], None]) -> GenerationEvidence:
        settings = self.request.settings
        random = isinstance(settings, Sample)
        choices: list[Decision] = []
        tokeniser = plan.tokeniser

        def observe(step, ids, logits, adjusted):
            check_stop()
            index = step["index"]
            total = plan.retained.total + index
            selected = _piece(tokeniser, step["token"]["id"])
            recorded = step["sampling_evidence"]
            interval = SampleInterval(recorded["point"], recorded["lower"], recorded["upper"], recorded["sampled_id"]) if random else None
            choices.append(Decision(
                index, ids, total - len(ids), total, selected, _values(logits), _values(logits.softmax(dim=-1)),
                _values(adjusted), recorded["prob"], recorded["base_prob"], interval,
                tuple(_piece(tokeniser, candidate["id"]) for candidate in step["candidates"]),
            ))

        check_stop()
        try:
            with ExitStack() as hooks, torch.inference_mode():
                for block in model.blocks:
                    handle = block.register_forward_pre_hook(lambda _module, _inputs: check_stop())
                    hooks.callback(handle.remove)
                steps = sampling.generate(
                    model, tokeniser, list(plan.retained.ids),
                    max_new_tokens=settings.steps, seed=int(settings.seed) if random else 0,
                    temperature=settings.temperature if random else 0.0, top_k=settings.top_k if random else None,
                    use_cache=False, record_draw=True, observe_decision=observe,
                )
                for _ in steps:
                    check_stop()
        except sampling.NonFiniteDistribution as error:
            raise _problem("prompt_nonfinite", "The saved model produced a non-finite generation distribution.",
                           "Choose a different saved step or input.", status=409) from error
        check_stop()
        return GenerationEvidence(plan.source, tuple(choices), plan.retained.ids + tuple(item.token.id for item in choices))

    def finish(self, arms: tuple[GenerationEvidence, ...]) -> bytes:
        plan = self._plan
        if plan is None or len(arms) != 1 or arms[0].source != plan.source:
            raise _source_incomplete()
        arm, = arms
        if len(arm.steps) != self.request.settings.steps:
            raise _source_incomplete()
        return _encode({
            "version": 1, "mode": "cpu_eval_uncached", "dtype": "float32",
            "input": asdict(plan.retained), "settings": self.request.settings.model_dump(),
            **asdict(arm),
        }, MAX_GENERATION_BYTES, "2 MiB")
