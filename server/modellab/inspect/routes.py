"""HTTP routes for Explore: inspect a prompt (with parts switched off, if asked),
split an answer into what each part added, score a text's surprise token by token,
build and read the index of what each MLP neuron responds to, map the vocabulary,
find a token's neighbours, and follow a head, the map and a passage's surprise across
a run's saved steps (the timeline)."""

import asyncio
from contextlib import suppress
from threading import Event
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, Field

from modellab.inspect import attribution, neuron_lesson, neurons, service, surprise, timeline, trace, training_lesson
from modellab.generation_limits import GPT_LIMITS
from modellab.catalogue.owner import run_in_threadpool

router = APIRouter()

Part = Literal["embeddings", "attention_row", "attention_layer", "layers", "odds"]


class SwitchedOff(BaseModel):
    """One part to switch off: a head of a layer, a layer's MLP, or a whole block
    (its heads, its attention bias and its MLP)."""

    kind: Literal["head", "mlp", "block"]
    layer: int
    head: int | None = None  # which head, for kind "head" only


class AblationRequest(BaseModel):
    """The parts to switch off, and what replaces each: zeros, or its average over the prompt."""

    components: list[SwitchedOff] = Field(max_length=service.MAX_SWITCHED_OFF)
    mode: Literal["zero", "mean"]

    def requested(self) -> dict:
        """As `service.switch_off` takes it."""
        return self.model_dump()


class InspectRequest(BaseModel):
    """A prompt to run through one checkpoint, and which views of it to return."""

    run_id: str
    step: int | None = None  # None: the latest checkpoint
    # The prompt, as text or as token ids (exactly one): ids are used as they are,
    # so tokens a model wrote are shown as it wrote them, not as the text re-encodes.
    text: str | None = None
    ids: list[int] | None = None
    position: int | None = None  # None: the last token
    parts: list[Part] = []
    layer: int = 0  # for attention_layer
    head: int = 0  # for attention_layer
    temperature: float = GPT_LIMITS.temperature.field()
    top_k: int | None = GPT_LIMITS.top_k.field()
    ablation: AblationRequest | None = None  # None: the whole model


class AttributionRequest(BaseModel):
    """A prompt, a token in it and a candidate next token, to split the candidate's score by part."""

    run_id: str
    step: int | None = None  # None: the latest checkpoint
    text: str | None = None  # the prompt, as text or as token ids (exactly one)
    ids: list[int] | None = None
    position: int | None = None  # None: the last token
    candidate: int | None = None  # None: the model's likeliest next token
    compare: bool = False  # also split the runner-up's score


class TraceRequest(BaseModel):
    """A prompt to follow through one checkpoint's forward pass, for one token and head."""

    run_id: str
    step: int | None = None  # None: the latest checkpoint
    text: str | None = None  # the prompt, as text or as token ids (exactly one)
    ids: list[int] | None = None
    position: int | None = None  # None: the last token
    head: int = 0  # the head the attention steps show


class SurpriseRequest(BaseModel):
    """A text to score token by token on one checkpoint, and optionally a second to compare."""

    run_id: str
    step: int | None = None  # None: the latest checkpoint
    text: str | None = None  # the text, as text or as token ids (exactly one)
    ids: list[int] | None = None
    # The checkpoint to compare with: `run2` (None for the same run) at `step2` (None
    # for its latest). Neither given: no comparison.
    step2: int | None = None
    run2: str | None = None


class NeuronsBuildRequest(BaseModel):
    """Which checkpoint to build the neuron index of."""

    step: int | None = None  # None: the latest checkpoint


class ActiveNeuronsRequest(BaseModel):
    """A prompt, a token in it and a layer, to list the neurons most active there."""

    step: int | None = None  # None: the latest checkpoint
    text: str | None = None  # the prompt, as text or as token ids (exactly one)
    ids: list[int] | None = None
    position: int | None = None  # None: the last token
    layer: int = 0


class NeuronCalculationRequest(ActiveNeuronsRequest):
    """A single hidden neuron's complete calculation at the chosen token."""

    layer: int
    neuron: int


class EncodeRequest(BaseModel):
    """Text to cut into tokens with a run's own tokeniser."""

    text: str
    step: int | None = None  # None: the latest checkpoint


class NeighboursRequest(BaseModel):
    """Which token to find the nearest neighbours of, at which checkpoint."""

    step: int | None = None
    token_id: int
    k: int = Field(default=service.DEFAULT_NEIGHBOURS, ge=1)  # more than 50 is cut to 50


class TimelineAttentionRequest(BaseModel):
    """A prompt, a token in it and a head, to follow across a run's saved steps."""

    text: str | None = None  # the prompt, as text or as token ids (exactly one)
    ids: list[int] | None = None
    position: int | None = None  # None: the last token
    layer: int = 0
    head: int = 0
    steps: list[int] | None = None  # None: the timeline's first steps (see `timeline`)


class TimelineSurpriseRequest(BaseModel):
    """A passage to score at each of a run's saved steps."""

    text: str | None = None  # the passage, as text or as token ids (exactly one)
    ids: list[int] | None = None
    steps: list[int] | None = None  # None: the timeline's first steps (see `timeline`)


class TimelineChancesRequest(BaseModel):
    """A prompt and the candidate next-token ids to follow across a run's saved steps."""

    text: str | None = None  # the prompt, as text or as token ids (exactly one)
    ids: list[int] | None = None
    position: int | None = None  # None: the last token
    candidates: list[int] | None = None  # None: the likeliest at the first step answered
    steps: list[int] | None = None  # None: the timeline's first steps (see `timeline`)


@router.post("/api/inspect")
def inspect(body: InspectRequest, request: Request) -> dict:
    """Tokens, shape and the parts asked for, for one prompt on one checkpoint."""
    return service.inspect(
        request.app.state.data_dir,
        body.run_id,
        body.step,
        body.text,
        body.position,
        list(body.parts),
        ids=body.ids,
        layer=body.layer,
        head=body.head,
        temperature=body.temperature,
        top_k=body.top_k,
        ablation=body.ablation.requested() if body.ablation is not None else None,
    )


@router.post("/api/inspect/attribution")
def inspect_attribution(body: AttributionRequest, request: Request) -> dict:
    """`{candidate, logit, prob, sum, bias, contributions, runner_up, approximation, ...}`:
    how much each part of the model pushed one candidate's score up or down."""
    return attribution.attribute(
        request.app.state.data_dir,
        body.run_id,
        body.step,
        body.text,
        body.ids,
        body.position,
        body.candidate,
        body.compare,
    )


@router.post("/api/inspect/trace")
def inspect_trace(body: TraceRequest, request: Request) -> dict:
    """`{tokens, position, steps, truncated}`: every operation of the forward pass for
    one token, with its numbers and its line of code (the Walkthrough)."""
    return trace.walkthrough(
        request.app.state.data_dir, body.run_id, body.step, body.text, body.ids, body.position, body.head
    )


@router.post("/api/inspect/surprise")
def inspect_surprise(body: SurpriseRequest, request: Request) -> dict:
    """`{tokens, unknown, mean_loss, perplexity, uniform_loss, windows, stride, second, ...}`:
    how unexpected the model found each token of the whole text, read in windows."""
    return surprise.score_text(
        request.app.state.data_dir, body.run_id, body.step, body.text, body.ids, body.step2, body.run2
    )


@router.post("/api/runs/{run_id}/training-lesson")
def inspect_training_lesson(
    run_id: str, body: training_lesson.TrainingLessonRequest, request: Request, response: Response
) -> dict:
    """Compare the same prompt on two exact, settled lesson checkpoints."""
    response.headers["Cache-Control"] = "no-store"
    return training_lesson.compare(request.app.state.data_dir, run_id, body)


@router.post("/api/runs/{run_id}/neurons/build")
def neurons_build(run_id: str, body: NeuronsBuildRequest, request: Request) -> dict:
    """Start building the checkpoint's neuron index in the background; its status
    (`{"state", "done", "total", "windows", "error"}`), with `neurons.progress` events."""
    return neurons.build(request.app.state.data_dir, request.app.state.bus, run_id, body.step)


@router.post("/api/runs/{run_id}/neurons/stop")
def neurons_stop(run_id: str, body: NeuronsBuildRequest, request: Request) -> dict:
    """Stop this checkpoint’s build at its next boundary and return its status."""
    return neurons.stop(request.app.state.data_dir, run_id, body.step, bus=request.app.state.bus)


@router.get("/api/runs/{run_id}/neurons/layer")
def neurons_layer(run_id: str, layer: int, request: Request, step: int | None = None) -> dict:
    """Read every measured firing count in one layer of the selected index."""
    return neurons.layer_rates(request.app.state.data_dir, run_id, step, layer)


@router.get("/api/runs/{run_id}/neurons/status")
def neurons_status(run_id: str, request: Request, step: int | None = None) -> dict:
    """`{"state": "none" | "building" | "stopping" | "ready", "done", "total", "windows", "error"}`."""
    return neurons.status(request.app.state.data_dir, run_id, step, bus=request.app.state.bus)


@router.get("/api/runs/{run_id}/neurons")
def neurons_one(run_id: str, layer: int, neuron: int, request: Request, step: int | None = None) -> dict:
    """`{"firing_rate", "examples", "raises", "lowers", ...}`: what one neuron responds to."""
    return neurons.neuron(request.app.state.data_dir, run_id, step, layer, neuron)


@router.post("/api/runs/{run_id}/neurons/active")
def neurons_active(run_id: str, body: ActiveNeuronsRequest, request: Request) -> dict:
    """`{"tokens", "position", "layer", "built", "neurons"}`: the neurons most active at one token."""
    return neurons.active(
        request.app.state.data_dir, run_id, body.step, body.text, body.ids, body.position, body.layer
    )


@router.post("/api/runs/{run_id}/neurons/calculation")
def neuron_calculation(run_id: str, body: NeuronCalculationRequest, request: Request) -> dict:
    """Read one real input vector and weight row, their products, bias and GELU result."""
    return neuron_lesson.calculate(request.app.state.data_dir, run_id, **body.model_dump())


@router.post("/api/runs/{run_id}/encode")
def encode(run_id: str, body: EncodeRequest, request: Request) -> dict:
    """`{tokens, unknown}`: the text as the run's model reads it, from its adapter's
    tokeniser, so this works for a model that brings its own tokeniser too."""
    return service.encode(request.app.state.data_dir, run_id, body.step, body.text)


@router.get("/api/runs/{run_id}/vocab")
def vocab(run_id: str, request: Request, step: int | None = None) -> list[dict]:
    """Every token of the run's model, in id order, from its adapter's tokeniser."""
    return service.vocab(request.app.state.data_dir, run_id, step)


@router.get("/api/runs/{run_id}/vocab-map")
def vocab_map(run_id: str, request: Request, step: int | None = None) -> list[dict]:
    """Every token of the vocabulary as a point in 2-D (PCA of the embedding table)."""
    return service.vocab_map(request.app.state.data_dir, run_id, step)


@router.post("/api/runs/{run_id}/neighbours")
def neighbours(run_id: str, body: NeighboursRequest, request: Request) -> list[dict]:
    """The tokens whose embeddings are most like `token_id`'s, most similar first."""
    return service.neighbours(request.app.state.data_dir, run_id, body.step, body.token_id, body.k)


async def _until_gone(request: Request, read, *args):
    """Run a timeline read off the event loop, telling it to stop opening saved steps
    once the page stops waiting (the person cancelled or left), as the native
    fine-tuning routes do: each request can open a dozen saved models."""
    gone = Event()

    async def watch_connection():
        while (await request.receive())["type"] != "http.disconnect":
            pass
        gone.set()

    watcher = asyncio.create_task(watch_connection())
    try:
        return await run_in_threadpool(read, *args, stopped=gone.is_set)
    finally:
        # A managed lab's worker outlives a cancelled request: stop its sweep too.
        gone.set()
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


@router.post("/api/runs/{run_id}/timeline/attention")
async def timeline_attention(run_id: str, body: TimelineAttentionRequest, request: Request) -> dict:
    """`{tokens, position, rows, entropy, uniform_entropy, steps, all_steps, missing, ...}`:
    one head's attention row for one token, at each step asked for."""
    return await _until_gone(
        request, timeline.attention,
        request.app.state.data_dir, run_id, body.text, body.ids, body.position, body.layer, body.head, body.steps,
    )


@router.get("/api/runs/{run_id}/timeline/vocab-map")
async def timeline_vocab_map(
    run_id: str,
    request: Request,
    steps: Annotated[list[int] | None, Query()] = None,
    reference_step: int | None = None,  # None: the run's final step; send back the first response's
) -> dict:
    """`{steps, frames, explained, fit, tokens, shown, of, chosen_by, reference_step,
    all_steps, missing, unreadable}`: the vocabulary map at each step asked for, turned
    to match the reference step's."""
    return await _until_gone(request, timeline.vocab_map, request.app.state.data_dir, run_id, steps, reference_step)


@router.post("/api/runs/{run_id}/timeline/chances")
async def timeline_chances(run_id: str, body: TimelineChancesRequest, request: Request) -> dict:
    """`{tokens, position, candidates, candidate_tokens, chances, others, steps, all_steps,
    missing, unreadable}`: the same candidates' next-token chances at each step asked for."""
    return await _until_gone(
        request, timeline.chances,
        request.app.state.data_dir, run_id, body.text, body.ids, body.position, body.candidates, body.steps,
    )


@router.post("/api/runs/{run_id}/timeline/surprise")
async def timeline_surprise(run_id: str, body: TimelineSurpriseRequest, request: Request) -> dict:
    """`{tokens, unknown, uniform_loss, mean_loss, losses, steps, all_steps, missing}`:
    each token's surprise at each step asked for."""
    return await _until_gone(request, timeline.surprise, request.app.state.data_dir, run_id, body.text, body.ids, body.steps)
