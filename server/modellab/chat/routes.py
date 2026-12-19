"""HTTP routes that stream a trained model's writing, one token at a time.

`POST /api/generate` continues a text; the step-through and inference views use it.
`POST /api/chat` lays a conversation out as a script ("You: ...", "Model: ...") and
lets the model write its next line; its first event says exactly what the model was
given to read (see `chat`). Both run on the CPU, like inspection, and both
answer with a `text/event-stream`: one JSON object per `data:` line, as
`/api/events` frames them. Each step of generation is one event, then a final
`{"done": true, "text", "total_ms"}`; generation's also says `"ablated"`, whether any
part of the model was switched off for it (an `ablation`, as Explore takes one, that
names at least one part).

Everything that can be wrong with a request is checked before the stream starts, so
it is refused as an ordinary error. Something that goes wrong while the model is
writing ends the stream with an `{"error": {...}}` event instead.

On the lab's own GPT both keep to the lab's limit of 600 million estimated
multiply-adds a request (`MAX_MACS`, as the microscope, Runs scoring and the Knowledge
lab do), estimated before the stream as the sampler will run it (`work`). Generation
refuses a request over it with `generation_work_limit`, saying how many tokens fit;
chat lowers its reply limit to fit and says so in its first event, and refuses only
when not one token fits (`_fit_reply`). Another kind of model is not estimated.
Runs with training input marked private require `"confirm_private": true` before
either route loads the weights or starts its stream. This includes an initial
save. A model trained on the dataset may repeat parts of its writing word for word.
"""

import json
import re
from collections.abc import Iterator
from time import monotonic_ns
from typing import Literal, TypedDict

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from modellab.datasets.provenance import require_private_training_confirmation
from modellab.errors import LabError
from modellab.inspect.routes import AblationRequest
from modellab.inspect.service import switch_off
from modellab.kinds.base import GeneratingAdapter, require_ability, require_generating
from modellab.kinds.registry import load_adapter
from modellab.model.edits import Ablation
from modellab.generation_limits import GPT_LIMITS
from modellab.inspect.model_prompt_forward import step_macs
from modellab.inspect.model_prompt_types import MAX_MACS
from modellab.model.sampling import GenStep
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.prompt import prompt_ids
from modellab.training.runs import RunStore

from modellab.chat.inspector import ChatTrace, generation_record, router as inspector_router, verified_chat_input
from modellab.chat.measurements import ChatActivity, ReplyMeasurement, milliseconds

router = APIRouter()
router.include_router(inspector_router)

DEVICE = "cpu"
# The GPT's generation limits, defined once in `generation_limits.py`.
MAX_SEED = GPT_LIMITS.seed.maximum
MAX_NEW_TOKENS = GPT_LIMITS.max_new_tokens.maximum
DECIMALS = 4  # candidate scores and probabilities are rounded to this many places


class GenerateOptions(BaseModel):
    """Which checkpoint writes, and how it samples. Shared by generation and chat."""

    run_id: str
    step: int | None = None  # None: the latest saved step
    format: Literal["checkpoint", "snapshot"] | None = None
    max_new_tokens: int = GPT_LIMITS.max_new_tokens.field()
    temperature: float = GPT_LIMITS.temperature.field()
    top_k: int | None = GPT_LIMITS.top_k.field()  # None or 0: keep every token
    seed: int = GPT_LIMITS.seed.field()
    use_cache: bool = True
    confirm_private: bool = Field(default=False, strict=True)
    # Step index -> the token id to take there instead of the sampled one.
    forced: dict[int, int] = {}


class GenerateRequest(GenerateOptions):
    """A text to continue, as text or as token ids (exactly one of the two).

    Ids are for carrying on from tokens the model wrote: they are used as they are,
    where text would be cut into tokens afresh, perhaps differently.
    """

    text: str | None = None
    ids: list[int] | None = None
    expected_revision: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    # Parts of the model to switch off while it writes; None: the whole model. It then
    # writes without the key-value cache, and each step says so.
    ablation: AblationRequest | None = None


class Message(BaseModel):
    """One line of a conversation.

    A model's reply may carry `ids`, the tokens it wrote (as the `done` event of its
    reply gave them): the prompt then holds those tokens as they were, where its text
    would be cut into tokens afresh, perhaps differently.
    """

    role: Literal["you", "model"]
    text: str
    ids: list[int] | None = None


class ChatRequest(GenerateOptions):
    """A conversation that ends with the person's message, for the model to answer."""

    messages: list[Message]
    inspect_reply: bool = False
    measure_inference: bool = Field(default=False, strict=True)


def _empty_prompt() -> LabError:
    return LabError("empty_prompt", "The prompt is empty.", "Type some text for the model to continue.")


def _check_privacy(request: Request, options: GenerateOptions) -> None:
    if not options.confirm_private:
        run = RunStore(request.app.state.data_dir).get(options.run_id, measure=False)
        require_private_training_confirmation(run.config)


def _prepare(
    request: Request, options: GenerateOptions, text: str | None, given_ids: list[int] | None = None,
    *, measurement: ReplyMeasurement | None = None,
) -> tuple[GeneratingAdapter, list[int]]:
    """Load the model, tokenise `text` (or check `given_ids`) and check the options,
    all before streaming.

    Raises `bad_prompt`, `empty_prompt`, `bad_position`, `bad_token`,
    `not_a_generator` and the errors of `load_adapter`. A prompt longer than the
    context is fine: generation reads only its last `block_size` tokens.
    """
    if text == "" and given_ids is None:
        raise _empty_prompt()
    selection = {"format": options.format} if options.format is not None else {}
    if measurement is None:
        loaded = load_adapter(request.app.state.data_dir, options.run_id, options.step, DEVICE, host_owned=True, **selection)
    else:
        started = monotonic_ns()
        loaded = load_adapter(request.app.state.data_dir, options.run_id, options.step, DEVICE, on_cache=measurement.cache_result, host_owned=True, **selection)
        measurement.model_load_ms = milliseconds(monotonic_ns() - started)
    adapter = require_generating(loaded)
    vocab_size = adapter.describe()["vocab_size"]
    ids = prompt_ids(adapter.tokeniser, vocab_size, text, given_ids)
    _check_forced(options, vocab_size)
    return adapter, ids


def _check_forced(options: GenerateOptions, vocab_size: int) -> None:
    for index, token_id in options.forced.items():
        if not 0 <= index < options.max_new_tokens:
            raise LabError(
                "bad_position",
                f"There is no step {index} to force; this generation's steps are numbered "
                f"0 to {options.max_new_tokens - 1}.",
                "Force a token at one of the steps being generated.",
            )
        if not 0 <= token_id < vocab_size:
            raise LabError(
                "bad_token",
                f"There is no token {token_id}; this vocabulary's ids run from 0 to {vocab_size - 1}.",
                "Choose a token from the vocabulary.",
            )


class Work(TypedDict):
    """The estimated multiply-adds of writing every requested token, and how many of the
    first tokens fit in the lab's limit (`MAX_MACS`, 600 million)."""

    estimate: int
    fits: int
    first: int  # the first token's share of the estimate


def work(adapter: GeneratingAdapter, ids: list[int], options: GenerateOptions, ablated: bool = False) -> Work | None:
    """How much calculation writing `options.max_new_tokens` after `ids` needs, for the
    lab's own GPT; None for any other kind, whose calculation the lab does not know.

    The estimate is `forward_macs` step by step, as the sampler runs it (`step_macs`):
    the cache is used only when asked for, with the causal mask, and with nothing
    switched off (`GPTAdapter.generate`).
    """
    from modellab.kinds.gpt_kind import GPTAdapter

    if not isinstance(adapter, GPTAdapter):
        return None
    config = adapter.model.config
    cache = options.use_cache and config.use_causal_mask and not ablated
    costs = list(step_macs(config, len(ids), options.max_new_tokens, use_cache=cache))
    estimate, fits = 0, 0
    for cost in costs:
        estimate += cost
        fits += estimate <= MAX_MACS
    return Work(estimate=estimate, fits=fits, first=costs[0])


def _millions(count: int) -> str:
    return f"{-(-count // 1_000_000):,} million"


def _over_limit(message: str, hint: str) -> LabError:
    return LabError("generation_work_limit", message, hint, status=413)


def _refuse_generation(found: Work, input_tokens: int, options: GenerateOptions) -> LabError:
    message = (f"Writing {options.max_new_tokens} new tokens after this {input_tokens}-token input needs about "
               f"{_millions(found['estimate'])} estimated multiply-adds on this model, more than the lab's limit "
               f"of {_millions(MAX_MACS)}.")
    if found["fits"]:
        return _over_limit(message, f"Ask for at most {found['fits']} new tokens, or use a shorter input or a smaller model.")
    return _over_limit(message, "Not even one new token fits after this input: use a shorter input or a smaller model.")


def _steps(
    adapter: GeneratingAdapter, ids: list[int], options: GenerateOptions, ablation: Ablation | None = None
) -> Iterator[GenStep]:
    # Only an adapter that can switch parts off takes an ablation (`require_ability`
    # has checked it is one).
    extra = {} if ablation is None else {"ablation": ablation}
    if isinstance(options, ChatRequest) and options.inspect_reply:
        from modellab.kinds.gpt_kind import GPTAdapter
        if isinstance(adapter, GPTAdapter):
            extra["record_draw"] = True
            extra["record_candidate_mass"] = True
    return adapter.generate(
        ids,
        **extra,
        max_new_tokens=options.max_new_tokens,
        temperature=options.temperature,
        top_k=options.top_k,
        seed=options.seed,
        use_cache=options.use_cache,
        forced=options.forced,
    )


def _rounded(step: GenStep) -> GenStep:
    """`step` with its floats rounded, which keeps each event short."""
    return {
        **step,
        "ms": round(step["ms"], 3),
        "candidates": [
            {**candidate, "logit": round(candidate["logit"], DECIMALS), "prob": round(candidate["prob"], DECIMALS)}
            for candidate in step["candidates"]
        ],
    }


def _event(payload: dict) -> str:
    # NaN and infinity are not JSON; raising here ends the stream with an error event.
    return f"data: {json.dumps(payload, allow_nan=False)}\n\n"


def _error_event(error: Exception) -> str:
    if not isinstance(error, LabError):
        error = LabError(
            "generation_failed",
            f"Generation stopped with an error: {error}",
            "Try again; if it happens again, try another checkpoint or fewer tokens.",
        )
    return _event({"error": {"code": error.code, "message": error.message, "hint": error.hint}})


def _stream(events: Iterator[str]) -> StreamingResponse:
    # A plain iterator is run in a worker thread, a step at a time. If the browser goes
    # away the response stops asking for steps, and since generation is lazy, the
    # model stops writing.
    return StreamingResponse(events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/api/generate")
def generate(body: GenerateRequest, request: Request) -> StreamingResponse:
    """Continue `text` (or `ids`): one event per new token, then the whole text."""
    if body.expected_revision is not None:
        if body.text is not None or body.step is None or body.step < 0 or not body.ids or len(body.ids) > 1024:
            raise LabError("bad_prompt", "A recorded continuation needs a saved step and up to 1,024 exact input IDs.", status=422)
        pin = ChatTrace(run_id=body.run_id, step=body.step, revision=body.expected_revision, ids=body.ids,
                        format=body.format, confirm_private=body.confirm_private)
        with verified_chat_input(pin, request) as (checked, ids):
            adapter = require_generating(checked)
            _check_forced(body, adapter.describe()["vocab_size"])
    else:
        _check_privacy(request, body)
        adapter, ids = _prepare(request, body, body.text, body.ids)
    ablation = None
    if body.ablation is not None:
        # Checked before the stream, like everything else.
        adapter = require_ability(adapter, "components")
        ablation, understood = switch_off(adapter, body.ablation.requested())
        if understood["count"] == 0:
            # Nothing switched off is the whole model, written as usual (with the cache).
            ablation = None
    # The lab's multiply-add limit, before the stream: the person asked for this many
    # tokens, so too many is refused, saying how many fit (as the microscope does).
    found = work(adapter, ids, body, ablated=ablation is not None)
    if found is not None and found["fits"] < body.max_new_tokens:
        raise _refuse_generation(found, len(ids), body)

    def events() -> Iterator[str]:
        try:
            new_ids: list[int] = []
            total_ms = 0.0
            for step in _steps(adapter, ids, body, ablation):
                new_ids.append(step["token"]["id"])
                total_ms += step["ms"]
                event = _rounded(step)
                if body.ablation is not None:
                    event["ablated"] = ablation is not None  # even Stop can keep a reproducible partial draw
                yield _event(event)
            # The prompt as it was typed, then what was written. The new tokens are
            # decoded together, since one character can be split across two of them.
            # A prompt given as ids is decoded with them, for the same reason.
            if body.text is not None:
                text = body.text + adapter.tokeniser.decode(new_ids)
            else:
                text = adapter.tokeniser.decode(ids + new_ids)
            done = {"done": True, "text": text, "total_ms": round(total_ms, 3), "ablated": ablation is not None}
            yield _event(done)
        except Exception as error:
            yield _error_event(error)

    response = _stream(events())
    if body.expected_revision is not None:
        response.headers["Cache-Control"] = "no-store"
    return response


class Segment(TypedDict):
    """One part of the script the model reads, in order: a run of its token ids.

    `kind` is "system" for a plain line before the conversation (the chat API's system
    messages), "you" and "model" for a line of the conversation, and "cue" for the
    "Model:" the script ends with, where the reply begins. `turn` is the line's place
    in what it came from: a system line's among the system texts given, a message's
    among the messages, and the cue's the place the reply will take (one past the last
    message). `start` is the segment's first token, as an offset into the prompt's ids,
    and `tokens` how many it holds.
    """

    kind: Literal["system", "you", "model", "cue"]
    turn: int
    tokens: int
    start: int


def _segment(segments: list[Segment], kind: str, turn: int, tokens: int) -> None:
    start = segments[-1]["start"] + segments[-1]["tokens"] if segments else 0
    segments.append(Segment(kind=kind, turn=turn, tokens=tokens, start=start))


def context(segments: list[Segment], window: int) -> dict:
    """What the model will read of a script made of `segments`, for the prompt event:
    the segments, the `window` (the model's context length, `block_size`), the `total`
    tokens, and how many at the front it cannot see, `dropped`.

    The model reads at most `window` tokens, the last ones (`model/sampling.py`
    `_next_logits` cuts the sequence to `sequence[-block_size:]`), so a longer script
    loses its start: `dropped` is `max(0, total - window)` for the first token of the
    reply. Every token the model then writes is added to the end and, once the window
    is full, pushes one more off the front.
    """
    total = sum(segment["tokens"] for segment in segments)
    return {"segments": segments, "window": window, "total": total, "dropped": max(0, total - window)}


def _one_line(text: str) -> str:
    # Each message must stay on its own line of the script: a newline inside one would
    # start what looks like another speaker's line, and the reply ends at a newline.
    return re.sub(r"\r\n|\r|\n", " ", text)


def chat_prompt(messages: list[Message]) -> str:
    """The conversation laid out as a script, ending where the model's line begins.

    `[you "Hi", model "Hello", you "How?"]` becomes
    `"You: Hi\\nModel: Hello\\nYou: How?\\nModel:"`; a newline inside a message
    becomes a space. A small model has never seen a
    chat; it has seen plenty of text, and a script is text whose next line is plainly
    the model's to write.
    """
    lines = "".join(
        f"{'You' if message.role == 'you' else 'Model'}: {_one_line(message.text)}\n" for message in messages
    )
    return lines + "Model:"


# [excerpt: chat_context]
def chat_prompt_ids(
    tokeniser: Tokeniser, vocab_size: int, messages: list[Message]
) -> tuple[str, list[int], list[Segment]]:
    """The script `chat_prompt` lays out, as text, as the token ids the model reads,
    and as the segments those ids are made of (one per message, then the cue).

    Each line is encoded on its own: "You: …\n", and "Model: …\n" for a reply given as
    text. A reply given with its `ids` is "Model:", those ids exactly as the model wrote
    them, then the newline. Lines end at a newline, which every lab tokeniser keeps as
    a token of its own, so with replies as text this is the same as encoding the whole
    script at once. Raises `bad_token` for an id outside the vocabulary and
    `bad_messages` for ids on your own message or holding a line break.

    Nothing is kept between requests: the whole conversation is laid out again for
    every reply, and this script is all the model will know of it.
    """
    text, ids, segments = "", [], []
    for turn, message in enumerate(messages):
        if message.ids is None:
            line = f"{'You' if message.role == 'you' else 'Model'}: {_one_line(message.text)}\n"
            line_ids = tokeniser.encode(line)
            text, ids = text + line, ids + line_ids
            _segment(segments, message.role, turn, len(line_ids))
            continue
        if message.role != "model":
            raise LabError(
                "bad_messages",
                "Only the model's replies can be sent as token ids.",
                "Send your own messages as text.",
            )
        reply = prompt_ids(tokeniser, vocab_size, None, message.ids) if message.ids else []
        written = tokeniser.decode(reply)
        if "\n" in written:
            raise LabError(
                "bad_messages",
                "A reply's token ids hold a line break, which would start another line of the script.",
                "Send the reply's ids up to the line break, as its done event gave them.",
            )
        text += f"Model:{written}\n"
        line_ids = tokeniser.encode("Model:") + reply + tokeniser.encode("\n")
        ids += line_ids
        _segment(segments, "model", turn, len(line_ids))
    # The cue: the script ends where the model's line begins, and the reply follows it.
    cue = tokeniser.encode("Model:")
    _segment(segments, "cue", len(messages), len(cue))
    return text + "Model:", ids + cue, segments


# [/excerpt]


def check_conversation(messages: list[Message]) -> None:
    """Raise unless `messages` end with the person's message, and it is not blank.

    Raises `empty_prompt` for no messages or a blank last one, and `bad_messages` for a
    conversation that ends with the model's line (there is nothing for it to answer).
    """
    if not messages:
        raise _empty_prompt()
    if messages[-1].role != "you":
        raise LabError(
            "bad_messages",
            "The conversation ends with the model's message, so there is nothing for it to answer.",
            "Write your message last.",
        )
    if messages[-1].text.strip() == "":
        raise LabError("empty_prompt", "Your message is empty.", "Type a message for the model to answer.")


def script_with_system(
    tokeniser: Tokeniser, vocab_size: int, messages: list[Message], system: list[str] | None = None
) -> tuple[str, list[int], list[Segment]]:
    """The script `chat_prompt_ids` lays out, with each non-blank `system` text before it
    on a plain line of its own: the prompt as text, its token ids and its segments (each
    system line, each message, then the cue). Each system line is encoded on its own, so
    the conversation's ids are the same with or without them; only their places move.
    """
    prompt, ids, segments = chat_prompt_ids(tokeniser, vocab_size, messages)
    preamble = "".join(f"{_one_line(text)}\n" for text in system or [] if text.strip())
    if not preamble:
        return prompt, ids, segments
    before: list[Segment] = []
    before_ids: list[int] = []
    for turn, text in enumerate(system or []):
        if text.strip():
            line_ids = tokeniser.encode(f"{_one_line(text)}\n")
            before_ids += line_ids
            _segment(before, "system", turn, len(line_ids))
    # The conversation's segments now start after the system lines.
    shift = len(before_ids)
    segments = before + [{**segment, "start": segment["start"] + shift} for segment in segments]
    return preamble + prompt, before_ids + ids, segments


def prepare_chat(
    request: Request, options: GenerateOptions, messages: list[Message], system: list[str] | None = None,
    *, measurement: ReplyMeasurement | None = None,
) -> tuple[GeneratingAdapter, str, list[int], list[Segment]]:
    """Check the conversation and the options, load the model and lay the script out,
    all before anything is streamed: the adapter, the prompt as text, its token ids and
    the segments they are made of (each system line, each message, then the cue).

    `system` holds text to put before the script, each on a plain line of its own with
    no speaker (the chat API's system messages; blank ones are left out). Lines end at a
    newline, which every lab tokeniser keeps as a token of its own, so those lines are
    encoded on their own and the ids are the same as for the whole text at once. Raises
    the errors of `check_conversation`, `_prepare` and `chat_prompt_ids`.
    """
    started = monotonic_ns() if measurement else None
    check_conversation(messages)
    preamble = "".join(f"{_one_line(text)}\n" for text in system or [] if text.strip())
    adapter, _ = _prepare(request, options, preamble + chat_prompt(messages), measurement=measurement)
    prompt, ids, segments = script_with_system(adapter.tokeniser, adapter.describe()["vocab_size"], messages, system)
    if measurement:
        measurement.token_preparation_ms = milliseconds(monotonic_ns() - started) - measurement.model_load_ms
    return adapter, prompt, ids, segments


def reply_steps(adapter: GeneratingAdapter, ids: list[int], options: GenerateOptions) -> Iterator[GenStep]:
    """The steps of the model's reply to the script `ids`: up to `options.max_new_tokens`,
    ending with the first step whose token holds a newline.

    Lazy, like generation itself: a caller that stops asking stops the model.
    """
    for step in _steps(adapter, ids, options):
        yield step
        # The script's next line would be the person's, so the reply ends at the
        # first newline. The step that wrote it is still given.
        if "\n" in step["token"]["text"]:
            return


def reply_of(tokeniser: Tokeniser, new_ids: list[int]) -> tuple[str, list[int]]:
    """The reply in the tokens `new_ids` the model has written so far: its text, up to
    any newline, and its own ids, without the token that ends the line.

    The ids are what to send back as this reply's `ids` next time, so the model reads
    what it wrote.
    """
    written = tokeniser.decode(new_ids)
    # "Model:" is followed by a space, as every line of the script is.
    reply = written.split("\n", 1)[0].removeprefix(" ")
    reply_ids = new_ids[:-1] if new_ids and "\n" in tokeniser.decode(new_ids[-1:]) else new_ids
    return reply, reply_ids


class _ChatStream(StreamingResponse):
    def __init__(self, events: Iterator[str], activity: ChatActivity, measurement: ReplyMeasurement | None):
        super().__init__(events, media_type="text/event-stream", headers={"Cache-Control": "no-store"})
        self.activity = activity
        self.measurement = measurement

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.activity.close()
            if self.measurement:
                self.measurement.close()


def _fit_reply(adapter: GeneratingAdapter, ids: list[int], body: ChatRequest) -> tuple[ChatRequest, dict]:
    """`body` with its reply limit lowered to what fits the lab's multiply-add limit, and
    what the prompt event says of it: `max_new_tokens` (the limit used),
    `output_lowered_from` (the one asked for, or None) and `estimated_multiply_adds`
    (None for a kind whose calculation the lab does not know).

    A chat reply's limit is a ceiling, not a length: the reply ends at its first line
    break, and the limit only stops a model that never writes one. So, like the Knowledge
    lab's reply budget, it is lowered to fit and the prompt event says so. It is refused
    when not one token fits, or when a forced step would fall past the lowered limit.
    """
    found = work(adapter, ids, body)
    if found is None:
        return body, {"max_new_tokens": body.max_new_tokens, "output_lowered_from": None, "estimated_multiply_adds": None}
    if found["fits"] == 0:
        raise _over_limit(
            f"Even one new token after this {len(ids)}-token conversation needs about "
            f"{_millions(found['first'])} "
            f"estimated multiply-adds on this model, more than the lab's limit of {_millions(MAX_MACS)}.",
            "Start a new conversation or send a shorter message, or choose a smaller model.")
    if found["fits"] >= body.max_new_tokens:
        return body, {"max_new_tokens": body.max_new_tokens, "output_lowered_from": None,
                      "estimated_multiply_adds": found["estimate"]}
    if any(index >= found["fits"] for index in body.forced):
        raise _refuse_generation(found, len(ids), body)
    lowered = body.model_copy(update={"max_new_tokens": found["fits"]})
    return lowered, {"max_new_tokens": found["fits"], "output_lowered_from": body.max_new_tokens,
                     "estimated_multiply_adds": work(adapter, ids, lowered)["estimate"]}


@router.post("/api/chat")
def chat(body: ChatRequest, request: Request) -> StreamingResponse:
    """The model's reply to the conversation: first the exact prompt it was given, then
    one event per token until it starts a new line, then the reply on its own.

    The first event is everything the model reads: `prompt` (the script as text),
    `ids` (its tokens), `segments` (which tokens are which line, `Segment`), `window`
    (the model's context length), `total` (how many tokens the script is) and
    `dropped` (how many at its front the model cannot see as it writes the first token
    of the reply; see `context`), then `max_new_tokens` (the reply limit used),
    `output_lowered_from` and `estimated_multiply_adds` (see `_fit_reply`).
    """
    _check_privacy(request, body)
    activity = ChatActivity()
    measurement = None
    try:
        if body.measure_inference:
            state = request.app.state
            measurement = ReplyMeasurement(activity, lambda: (state.worker.active_run_id is not None, state.knowledge.busy()))
        adapter, prompt, ids, segments = prepare_chat(request, body, body.messages, measurement=measurement)
        read = context(segments, adapter.describe()["block_size"])
        body, limit = _fit_reply(adapter, ids, body)
    except BaseException:
        activity.close()
        if measurement:
            measurement.close()
        raise

    def events() -> Iterator[str]:
        first = {"prompt": prompt, "ids": ids, **read, **limit}
        if body.inspect_reply:
            first["generation"] = generation_record(adapter, body)
        if measurement:
            first["measurement"] = measurement.snapshot(len(ids))
        yield _event(first)
        try:
            new_ids: list[int] = []
            total_ms = 0.0
            if measurement:
                measurement.generation_started = monotonic_ns()
            for step in reply_steps(adapter, ids, body):
                new_ids.append(step["token"]["id"])
                total_ms += step["ms"]
                if measurement:
                    measurement.token_completed()
                event = _rounded(step)
                # Decode the accumulated IDs together so a later byte can complete
                # a character. The tokeniser uses U+FFFD for incomplete UTF-8.
                event["reply_prefix"], _ = reply_of(adapter.tokeniser, new_ids)
                if measurement:
                    event["measurement"] = measurement.snapshot(len(ids))
                yield _event(event)
            reply, reply_ids = reply_of(adapter.tokeniser, new_ids)
            done = {"done": True, "text": reply, "ids": reply_ids, "total_ms": round(total_ms, 3)}
            if body.inspect_reply:
                done["stop_reason"] = "newline" if len(reply_ids) < len(new_ids) else "token_limit"
            if measurement:
                done["measurement"] = measurement.snapshot(len(ids), complete=True)
            yield _event(done)
        except Exception as error:
            yield _error_event(error)

    return _ChatStream(events(), activity, measurement)
