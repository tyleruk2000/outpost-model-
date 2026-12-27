"""One reply timed in the local Ollama, for reference beside the person's own GPT (lab-4gh.9, phase 3).

Only when the person presses **Time one reply in Ollama**; nothing else in the lesson
contacts Ollama. Every call goes through the lab's one Ollama transport
(`knowledge/ollama_transport.py`): a numeric loopback address only, no proxy settings,
no redirects, its own named limits (`EDGE_REFERENCE` for the reply, `EDGE_METADATA` for
the two metadata calls), and generation only when the operator has said Ollama runs with
cloud features off (`MODELLAB_OLLAMA_LOCAL_ONLY=1`).

The calls, in order, and nothing else (no list of models, no download, no unload; the
design's decision 2 is never to unload a model other work shares):

1. `/api/show`: the model's details as Ollama reports them (`parameter_size`,
   `quantization_level`) and its capabilities; a model with any cloud or remote field
   is refused here, before any generation.
2. `/api/ps`: whether the model was already in memory before the reply. Only that: a
   model another lab loaded with other options (a larger context, say) may be loaded
   again for this reply, which Ollama's `load_duration` shows, so "loaded before" is not
   "no load was timed".
3. `/api/chat`: one streamed reply, greedy (temperature 0), at most 64 tokens as the
   bench makes, with `think: false` for a model that can think, so the 64 tokens are the
   answer's.
4. `/api/ps`: what Ollama holds for the model now (`size`, `size_vram`).

Ollama's own counts and durations (`knowledge/ollama.py` METRICS, nanoseconds as it
reports them) are returned as they came, a value that is not a whole number left out as
None. The lab's own clock over the loopback (first byte, first text, last byte) is
returned beside them, labelled as the lab's. No quality figure is made: Ollama's model
reads another tokeniser's tokens and was trained on other text, so its loss would not
compare with the person's GPT. Nothing is saved; the reply is the record.

A reference refuses to start while a bench runs and a bench refuses while a reference
runs (each would change the other's timings), through the lock the bench shares with the
Model tree, so neither can start between the other's check and its start. A training run,
the knowledge-base lab or a tree growing is recorded, not refused, as the bench does.
"""

import json
import os
import sys
import platform
import threading
from datetime import UTC, datetime
from time import perf_counter

import httpx

from modellab.edge import bench, host
from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama
from modellab.knowledge.ollama import METRICS
from modellab.knowledge.ollama_transport import (EDGE_METADATA, EDGE_REFERENCE, MAX_METADATA_BYTES, large_reply,
                                                 local_only_required, not_running, reply_error, whole_characters)

VERSION = 1
NEW_TOKENS = bench.MAX_NEW_TOKENS
DETAILS = ("family", "format", "parameter_size", "quantization_level")
MEMORY = ("size", "size_vram", "context_length")
MAX_ERROR_CHARACTERS = 500


def _whole(value):
    """A count or a duration Ollama reported, kept only as a whole number it could mean."""
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _text(value):
    return value if isinstance(value, str) and len(value) <= 256 else None


def _metadata(session: httpx.Client, method: str, path: str, payload=None) -> tuple[int, dict]:
    """One metadata reply, read within MAX_METADATA_BYTES; its status and its JSON object."""
    body = bytearray()
    with session.stream(method, path, json=payload) as response:
        for chunk in response.iter_bytes():
            body.extend(chunk)
            if len(body) > MAX_METADATA_BYTES:
                raise large_reply()
        status = response.status_code
    try:
        data = whole_characters(json.loads(body))
    except (ValueError, RecursionError):
        if status != 200:
            return status, {}
        raise reply_error() from None
    if not isinstance(data, dict):
        raise reply_error()
    return status, data


def _short(name):
    """A tag as `/api/ps` lists it: a library model without `registry.ollama.ai/library/`."""
    if not isinstance(name, str):
        return None
    name = name.removeprefix("registry.ollama.ai/")
    return name.removeprefix("library/")


def _memory(running: dict, model: str) -> dict | None:
    rows = running.get("models") or []
    if not isinstance(rows, list):
        raise reply_error()
    wanted = _short(model)
    row = next((r for r in rows if isinstance(r, dict) and wanted in (_short(r.get("name")), _short(r.get("model")))),
               None)
    return None if row is None else {key: _whole(row.get(key)) for key in MEMORY}


def _lines(chunks, mark):
    """Complete lines of the streamed reply as they arrive; `mark` notes the first byte."""
    pending = b""
    for chunk in chunks:
        mark()
        pending += chunk
        *complete, pending = pending.split(b"\n")
        yield from complete
    if pending.strip():
        yield pending


class OllamaReference:
    """Times one reply in the configured local Ollama when the person asks; one at a time."""

    def __init__(self, transport=None, *, admission=None, excluded=None, observe=None):
        """`excluded()` names, as a sentence, work that refuses a reference (a bench running), or None;
        `observe()` gives `{"training", "knowledge", "tree"}` for the record; `admission` is the
        lock the bench shares, so a reference and a bench cannot both start at once."""
        self.transport = transport
        self.admission = admission or threading.Lock()
        self.excluded = excluded or (lambda: None)
        self.observe = observe or (lambda: {"training": False, "knowledge": False, "tree": False})
        self.lock = threading.Lock()
        self.running = False

    def busy(self) -> bool:
        with self.lock:
            return self.running

    def time_reply(self, model: str, prompt: str) -> dict:
        """Check, then make the four calls; refuses a second reference while one runs."""
        local_only_required()
        if not ollama.local_tag(model):
            raise LabError("edge_ollama_model", "Choose a model Ollama has installed on this computer.",
                           "Use a full local tag such as qwen3:0.6b, as Connect lists it.", 422)
        with self.admission:
            reason = self.excluded()
            if reason:
                raise LabError("edge_excluded", f"{reason}, so a reply cannot be timed in Ollama now.",
                               "Wait for it to finish, or stop it, then try again.", status=409)
            with self.lock:
                if self.running:
                    raise LabError("edge_reference_busy", "A reply is already being timed in Ollama.",
                                   "Wait for it to finish, then try again.", status=409)
                self.running = True
        try:
            return self._time(model, prompt)
        finally:
            with self.lock:
                self.running = False

    def _time(self, model: str, prompt: str) -> dict:
        address = ollama.configured_endpoint()
        load_before, overlap_before = host.load_average(), self.observe()
        try:
            with ollama.client(EDGE_METADATA, self.transport) as session:
                status, shown = _metadata(session, "POST", "/api/show", {"model": model})
                if status == 404:
                    raise LabError("edge_ollama_missing", f"Ollama on this computer has no model called {model}.",
                                   "Choose a model Connect lists. The lab does not download models.", 404)
                if status != 200:
                    raise LabError("ollama_connection", "Ollama refused to describe the model.",
                                   "Check the model in Ollama and try again.", 502)
                if ollama.remote_fields(shown):
                    raise LabError("edge_ollama_remote", f"{model} runs on Ollama's servers, not on this computer.",
                                   "Choose a model stored on this computer.", 422)
                status, running = _metadata(session, "GET", "/api/ps")
                if status != 200:
                    raise reply_error()
                memory_before = _memory(running, model)
            capabilities = [c for c in shown.get("capabilities") or [] if isinstance(c, str)]
            details = shown.get("details") if isinstance(shown.get("details"), dict) else {}
            request = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": True,
                       **({"think": False} if "thinking" in capabilities else {}),
                       "options": {"temperature": 0, "num_predict": NEW_TOKENS}}
            clock, reply = self._chat(request)
            with ollama.client(EDGE_METADATA, self.transport) as session:
                status, running = _metadata(session, "GET", "/api/ps")
                memory_after = _memory(running, model) if status == 200 else None
        except httpx.HTTPError:
            raise not_running(address) from None
        return {
            "version": VERSION, "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "address": address, "model": model, "request": request, "capabilities": capabilities,
            "details": {key: _text(details.get(key)) for key in DETAILS},
            "loaded_before": memory_before is not None, "memory_before": memory_before, "memory_after": memory_after,
            "metrics": reply["metrics"], "done_reason": reply["done_reason"],
            "reply": {"content": reply["content"], "thinking": reply["thinking"]},
            "lab_clock": clock,
            "conditions": {"load_before": load_before, "load_after": host.load_average(), "platform": sys.platform,
                           "machine": platform.machine(), "cpu_count": os.cpu_count(),
                           "overlap": {"before": overlap_before, "after": self.observe()}},
        }

    def _chat(self, request: dict) -> tuple[dict, dict]:
        body = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        reply = {"content": "", "thinking": "", "done": False, "done_reason": None, "metrics": None}
        clock = {"first_byte_ms": None, "first_token_ms": None, "total_ms": None}
        received = bytearray()
        sent = perf_counter()

        def now():
            return round((perf_counter() - sent) * 1000, 3)

        def mark():
            if clock["first_byte_ms"] is None:
                clock["first_byte_ms"] = now()

        try:
            with ollama.client(EDGE_REFERENCE, self.transport) as session, \
                    ollama.stream_chat(session, body, EDGE_REFERENCE, received) as (status, chunks):
                if status != 200:
                    for _ in chunks:
                        pass
                    raise _refused(received, status)
                for line in _lines(chunks, mark):
                    _read_event(line, reply, clock, now)
        except httpx.HTTPError:
            # The connection failed or the read wait ended first; the overall limit is the transport's own error.
            raise not_running(ollama.configured_endpoint()) from None
        clock["total_ms"] = now()
        if not reply["done"]:
            raise LabError("edge_ollama_unfinished", "Ollama's reply ended before it said it was done.",
                           "Check that Ollama is still answering, then try again.", 502)
        return clock, reply


def _read_event(line: bytes, reply: dict, clock: dict, now) -> None:
    """One line of the streamed reply into `reply`; the first text sets the lab's first-token time."""
    if not line.strip():
        return
    try:
        event = whole_characters(json.loads(line))
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise reply_error() from None
    if not isinstance(event, dict) or not isinstance(event.get("message") or {}, dict):
        raise reply_error()
    if event.get("error"):
        raise _refused(json.dumps(event).encode(), 200)
    message = event.get("message") or {}
    content, thinking = message.get("content") or "", message.get("thinking") or ""
    if not isinstance(content, str) or not isinstance(thinking, str):
        raise reply_error()
    if (content or thinking) and clock["first_token_ms"] is None:
        clock["first_token_ms"] = now()
    reply["content"] += content
    reply["thinking"] += thinking
    if event.get("done") is True:
        reply.update(done=True, done_reason=_text(event.get("done_reason")),
                     metrics={key: _whole(event.get(key)) for key in METRICS})


def _refused(raw: bytes | bytearray, status: int) -> LabError:
    """Ollama's own words for a refusal, where it gave any."""
    try:
        said = json.loads(raw).get("error")
    except (ValueError, AttributeError):
        said = None
    words = str(said)[:MAX_ERROR_CHARACTERS] if said else f"Ollama answered with HTTP status {status}."
    return LabError("edge_ollama_refused", f"Ollama refused the reply: {words}",
                    "Check the model in Ollama, or try a shorter prompt.", 502)
