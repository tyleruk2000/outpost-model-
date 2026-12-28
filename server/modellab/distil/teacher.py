"""The teacher's labelling call, and the read-out of its probabilities over the seven labels.

Every call goes through the lab's one Ollama transport (`knowledge/ollama_transport.py`):
a numeric loopback address only, no proxy settings, no redirects, its own named limits
(`DISTIL_LABEL` for a labelling call, `EDGE_METADATA` for the metadata calls, which answer
from what the daemon holds), and generation only when the operator has said Ollama runs
with cloud features off (`MODELLAB_OLLAMA_LOCAL_ONLY=1`). The body is sent byte for byte
with `stream_chat`, which passes `logprobs` and `top_logprobs` through unchanged, and the
reply's bytes are kept as they arrived. Nothing is downloaded or unloaded.

**The hard label** is read from the reply itself: the request holds the reply to a JSON
object whose one field `label` is one of the seven (`task.REPLY_FORMAT`, Ollama's
`format`), so the reply is parsed and its `label` taken. A reply that does not parse as
that object (cut off at the token limit, say) has no label: it is unreadable.

**How the label distribution is read** (the design's rule, so two builders get the same
number). At the answer position, the token where the label's value starts in the reply
(after `{"label": "`; `value_position`), each of the 20 likeliest tokens is decoded from its
`bytes`, stripped of leading spaces and punctuation and lower-cased; its probability counts
towards a label when the piece is a non-empty start of exactly one label's name ("w",
"Wat" and " water" all count for `water`; "weather" and "contacts" are not starts of a
name and count for none). A piece that starts two names (possible only with an edited
label set) counts for none and is listed in `ambiguous`. The seven sums are kept raw and
renormalised. `unmatched` is the probability on no label: the listed tokens that start no
label, plus the mass beyond the 20 listed (`unlisted`). A reading whose unmatched mass is
above a half is unreadable.

The teacher's licence (`/api/show` `license`) is not read into any record here; a later
phase reads and quotes it.
"""

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from time import perf_counter

import httpx

from modellab.distil.task import LABELS, labelling_request
from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama
from modellab.knowledge.ollama_transport import (DISTIL_LABEL, EDGE_METADATA, MAX_METADATA_BYTES, large_reply,
                                                 local_only_required, not_running, reply_error, whole_characters)

UNREADABLE_ABOVE = 0.5
MAX_ERROR_CHARACTERS = 500
METRICS = ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration", "eval_count",
           "eval_duration")
DETAILS = ("family", "parameter_size", "quantization_level")


def sha256(data: bytes) -> str:
    """The SHA-256 of the bytes, in hex."""
    return hashlib.sha256(data).hexdigest()


def encode(request: dict) -> bytes:
    """The exact bytes sent for a request: compact JSON, UTF-8."""
    return json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---- the read-out ----


@dataclass(frozen=True)
class Reading:
    """The teacher's probabilities over the labels at the token where the label starts, and how much of it was read."""

    raw: dict[str, float]  # probability on each label, summed over the tokens that start it
    listed: float  # the probability the 20 listed tokens cover
    unlisted: float  # 1 - listed: beyond the top 20
    unmatched: float  # on no label: listed tokens that start no label, and the unlisted mass
    distribution: dict[str, float] | None  # raw renormalised over the labels; None when all are zero
    top: str | None
    top_p: float | None
    entropy: float | None  # of `distribution`, natural log (nats)
    readable: bool
    ambiguous: list[str] = field(default_factory=list)
    tokens: list[dict] = field(default_factory=list)  # each listed token: text, logprob, label


def token_text(alternative: dict) -> str:
    """A token's text, decoded from its `bytes` when they are given."""
    raw = alternative.get("bytes")
    if isinstance(raw, list) and all(isinstance(b, int) and 0 <= b < 256 for b in raw):
        return bytes(raw).decode("utf-8", errors="replace")
    token = alternative.get("token")
    return token if isinstance(token, str) else ""


def _piece(text: str) -> str:
    """Leading spaces and punctuation stripped, lower-cased."""
    start = 0
    while start < len(text) and not text[start].isalnum():
        start += 1
    return text[start:].lower()


# [excerpt: distil_read_labels]
def label_of(text: str, labels: tuple[str, ...] = LABELS) -> tuple[str | None, bool]:
    """The one label `text` is a start of, and whether it started more than one."""
    piece = _piece(text)
    if not piece:
        return None, False
    starts = [label for label in labels if label.startswith(piece)]
    return (starts[0], False) if len(starts) == 1 else (None, len(starts) > 1)


def read_labels(first: dict, labels: tuple[str, ...] = LABELS) -> Reading:
    """The label distribution at one answer position: `first` is one entry of the reply's `logprobs`."""
    alternatives = first.get("top_logprobs") or []
    raw = {label: 0.0 for label in labels}
    listed, ambiguous, tokens = 0.0, [], []
    for alternative in alternatives:
        logprob = alternative.get("logprob")
        if not isinstance(logprob, (int, float)) or not math.isfinite(logprob):
            raise reply_error()
        p = math.exp(logprob)
        listed += p
        text = token_text(alternative)
        label, two = label_of(text, labels)
        if label is not None:
            raw[label] += p
        if two:
            ambiguous.append(text)
        tokens.append({"text": text, "logprob": logprob, "label": label})
    listed = min(listed, 1.0)
    on_labels = min(sum(raw.values()), 1.0)
    unmatched = 1.0 - on_labels
    if on_labels > 0:
        distribution = {label: value / on_labels for label, value in raw.items()}
        top = max(labels, key=lambda label: (distribution[label], -labels.index(label)))
        top_p = distribution[top]
        entropy = -sum(p * math.log(p) for p in distribution.values() if p > 0)
        entropy = max(entropy, 0.0)
    else:
        distribution = top = top_p = entropy = None
    return Reading(raw=raw, listed=listed, unlisted=1.0 - listed, unmatched=unmatched, distribution=distribution,
                   top=top, top_p=top_p, entropy=entropy,
                   readable=distribution is not None and unmatched <= UNREADABLE_ABOVE,
                   ambiguous=ambiguous, tokens=tokens)
# [/excerpt: distil_read_labels]


# ---- the calls ----


@dataclass(frozen=True)
class Call:
    """One labelling call: the exact request and reply, the label read from it, the reading and the times."""

    query: str
    temperature: float
    request: bytes  # the exact body sent
    request_sha256: str
    reply_bytes: bytes  # the exact bytes received
    content: str
    first: dict | None  # the reply's first `logprobs` entry, as it came
    label: str | None  # the hard label: the parsed reply's `label`, None when it does not parse as one
    position: int | None  # the index in the reply's `logprobs` of the token where the label's value starts
    answer: dict | None  # the reply's `logprobs` entry at `position`, as it came
    reading: Reading | None  # the distribution at `position`; None without log-probabilities there
    metrics: dict  # Ollama's counts and durations (nanoseconds), as it reported them
    lab_ms: float  # the lab's own clock, sending to the last byte


def _whole(value):
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _refused(raw: bytes | bytearray, status: int) -> LabError:
    try:
        said = json.loads(raw).get("error")
    except (ValueError, AttributeError, UnicodeDecodeError):
        said = None
    words = str(said)[:MAX_ERROR_CHARACTERS] if said else f"Ollama answered with HTTP status {status}."
    return LabError("distil_teacher_refused", f"Ollama refused the labelling call: {words}",
                    "Check that the teacher model is installed in Ollama. The lab does not download models.", 502)


def _metadata(session: httpx.Client, method: str, path: str, payload=None) -> tuple[int, dict]:
    body = bytearray()
    with session.stream(method, path, json=payload) as response:
        for chunk in response.iter_bytes():
            body.extend(chunk)
            if len(body) > MAX_METADATA_BYTES:
                raise large_reply()
        status = response.status_code
    try:
        data = whole_characters(json.loads(body))
    except (ValueError, RecursionError, UnicodeDecodeError):
        if status != 200:
            return status, {}
        raise reply_error() from None
    if not isinstance(data, dict):
        raise reply_error()
    return status, data


def _short(name):
    if not isinstance(name, str):
        return None
    return name.removeprefix("registry.ollama.ai/").removeprefix("library/")


def hard_label(content: str, labels: tuple[str, ...] = LABELS) -> str | None:
    """The label of a reply held to `task.REPLY_FORMAT`: its `label` when it parses as that object."""
    try:
        data = json.loads(content)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    label = data.get("label")
    return label if isinstance(label, str) and label in labels else None


_VALUE_START = re.compile(r'\{\s*"label"\s*:\s*"')


def value_position(positions: list, content: str) -> int | None:
    """The index of the generated token in which the label's value starts, or None.

    The tokens' texts, joined, are the reply's content; the value starts just after
    `{"label": "`. The token holding that character may also hold the opening quote
    (`' "w'`): the read-out strips leading punctuation, so it is still read."""
    match = _VALUE_START.match(content)
    if match is None or not isinstance(positions, list):
        return None
    start, offset = match.end(), 0
    for index, entry in enumerate(positions):
        if not isinstance(entry, dict):
            return None
        offset += len(token_text(entry))
        if offset > start:
            return index
    return None


def token_view(call: Call) -> dict | None:
    """The teacher's listed tokens at the position where the label's value starts, each with its probability and
    the label it was counted for (None: it starts no label, so its mass is unmatched), and what the read-out made of
    them. None when the reply had no reading there. For the page's view of one labelling reply."""
    reading = call.reading
    if reading is None:
        return None
    return {"position": call.position, "label": call.label, "content": call.content,
            "tokens": [{"text": token["text"], "logprob": token["logprob"], "p": math.exp(token["logprob"]),
                        "label": token["label"]} for token in reading.tokens],
            "raw": reading.raw, "listed": reading.listed, "unlisted": reading.unlisted,
            "unmatched": reading.unmatched, "distribution": reading.distribution, "top": reading.top,
            "top_p": reading.top_p, "entropy": reading.entropy, "readable": reading.readable,
            "ambiguous": reading.ambiguous}


def read_reply(query: str, temperature: float, body: bytes, received: bytes, status: int, lab_ms: float) -> Call:
    """A labelling call from the exact bytes sent and received: the hard label, its position and the reading there.

    Used by `Teacher.label` as each reply arrives, and by the funnel on the replies a
    generation job journalled, so a set is cleaned again from its record without a call."""
    if status != 200:
        raise _refused(received, status)
    try:
        data = whole_characters(json.loads(received))
    except (ValueError, RecursionError, UnicodeDecodeError):
        raise reply_error() from None
    if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
        raise reply_error()
    if data.get("error"):
        raise _refused(received, status)
    content = data["message"].get("content")
    if not isinstance(content, str):
        raise reply_error()
    positions = data.get("logprobs")
    first = positions[0] if isinstance(positions, list) and positions and isinstance(positions[0], dict) else None
    label = hard_label(content)
    position = value_position(positions, content) if label is not None and first is not None else None
    answer = positions[position] if position is not None else None
    if answer is not None and not isinstance(answer, dict):
        raise reply_error()
    return Call(query=query, temperature=temperature, request=body, request_sha256=sha256(body),
                reply_bytes=received, content=content, first=first, label=label, position=position,
                answer=answer, reading=read_labels(answer) if answer is not None else None,
                metrics={key: _whole(data.get(key)) for key in METRICS}, lab_ms=lab_ms)


class Teacher:
    """Labelling calls to the configured local Ollama; `transport` is a test's stand-in."""

    def __init__(self, transport=None):
        self.transport = transport

    def label(self, model: str, query: str, *, temperature: float = 0) -> Call:
        """Send one labelling request (refused unless Ollama is attested local-only) and read the reply as a `Call`."""
        local_only_required()
        body = encode(labelling_request(model, query, temperature=temperature))
        received = bytearray()
        sent = perf_counter()
        try:
            with ollama.client(DISTIL_LABEL, self.transport) as session, \
                    ollama.stream_chat(session, body, DISTIL_LABEL, received) as (status, chunks):
                for _ in chunks:
                    pass
        except httpx.HTTPError:
            raise not_running(ollama.configured_endpoint()) from None
        lab_ms = round((perf_counter() - sent) * 1000, 3)
        return read_reply(query, temperature, body, bytes(received), status, lab_ms)

    def describe(self, model: str) -> dict:
        """What Ollama reports about the teacher: version, details, digest, and what it holds in memory.

        Refuses a model with any cloud or remote field. The licence text is not kept."""
        try:
            with ollama.client(EDGE_METADATA, self.transport) as session:
                status, version = _metadata(session, "GET", "/api/version")
                if status != 200:
                    raise reply_error()
                status, shown = _metadata(session, "POST", "/api/show", {"model": model})
                if status == 404:
                    raise LabError("distil_teacher_missing", f"Ollama on this computer has no model called {model}.",
                                   "The lab does not download models; pull it in Ollama yourself.", 404)
                if status != 200:
                    raise reply_error()
                if ollama.remote_fields(shown):
                    raise LabError("distil_teacher_remote", f"{model} runs on Ollama's servers, not on this computer.",
                                   "Choose a model stored on this computer.", 422)
                status, tags = _metadata(session, "GET", "/api/tags")
                if status != 200:
                    raise reply_error()
                status, running = _metadata(session, "GET", "/api/ps")
                if status != 200:
                    raise reply_error()
        except httpx.HTTPError:
            raise not_running(ollama.configured_endpoint()) from None
        entry = next((row for row in ollama.installed_models(tags.get("models") or [])
                      if _short(row.get("name")) == _short(model)), None)
        details = shown.get("details") if isinstance(shown.get("details"), dict) else {}
        info = shown.get("model_info") if isinstance(shown.get("model_info"), dict) else {}
        rows = running.get("models") if isinstance(running.get("models"), list) else []
        memory = next(({key: _whole(row.get(key)) for key in ("size", "size_vram")} for row in rows
                       if isinstance(row, dict) and _short(model) in (_short(row.get("name")), _short(row.get("model")))),
                      None)
        return {
            "model": model,
            "version": version.get("version") if isinstance(version.get("version"), str) else None,
            "digest": entry.get("digest") if entry and isinstance(entry.get("digest"), str) else None,
            "parameter_count": _whole(info.get("general.parameter_count")),
            **{key: details.get(key) if isinstance(details.get(key), str) else None for key in DETAILS},
            "capabilities": [c for c in shown.get("capabilities") or [] if isinstance(c, str)],
            "memory": memory,
            "loaded": [_short(row.get("name")) for row in rows if isinstance(row, dict)],
        }
