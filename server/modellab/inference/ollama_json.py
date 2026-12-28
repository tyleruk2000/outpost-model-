"""Section 9's black-box row: the same record cards sent to a Qwen3 model in the local Ollama, with and without a JSON schema.

The rest of section 9 forces the person's own GPT token by token with the lesson's own
grammar, so every step can be shown. Ollama's API, as the lab uses it, returns text and
not scores, so that cannot be done to a Qwen3 model. What can be done is to ask it from
the outside: each card twice, once as a plain request and once with the record's JSON
schema in Ollama's `format` field, with the same seed and settings, and to count the
replies with the same checkers. How Ollama makes a reply fit the schema is not said here,
because the lab does not read Ollama's code: the row is a measurement of one model at one
version, nothing more.

Nothing is sent to Ollama until the person presses a button: **Look for Ollama** lists
which of the two Qwen3 tags this lesson knows are installed (`look`), and **Ask Ollama**
starts the row (`OllamaJsonRow.start`). Every call goes through the agents lab's
`AgentOllama`, so the lab's one Ollama transport keeps its guards: a numeric loopback
address only, no proxy settings, no redirects, and generation only when the operator has
said Ollama runs with cloud features off (`MODELLAB_OLLAMA_LOCAL_ONLY=1`).

Each request, both ways (`request_body`):

- one user message: the instruction below, then the card exactly as the person's GPT
  reads it (`Name: Ada. Count: 3.` and a line `JSON: `). A chat model given only the card
  would have no way to know the keys without the schema, so both ways are told them in
  words; the only difference between the two requests is `format`;
- `stream: false`, `think: false` (Qwen3 can think; the reply measured is the answer);
- `options`: `seed` (the card's index, as section 9's replies use), `temperature` and
  `num_predict` (the most tokens Ollama may write).

The checks are section 9's own (`constrained.py`), none of them Ollama's: **valid** is the
free reply's rule both ways (leading spaces removed, the first JSON value read, and only an
object counts), so the two ways are counted alike; **whole** says whether the whole reply
was one JSON object (`json.loads`), the forced replies' rule; **shaped** and **right** as
in section 9, so right, shaped and valid nest.

The model's digest is read before the first call and after the last; if it changed, the
row is refused, as the agents lab refuses a run whose model changed. Nothing is saved: the
lab keeps the most recent row in memory, as the edge lesson keeps its Ollama reference.
"""

import json
import threading
import time
from datetime import UTC, datetime

from modellab.agents.ollama_tools import AgentOllama
from modellab.catalogue import owner as catalogue_owner
from modellab.edge.host import load_average
from modellab.errors import LabError
from modellab.inference import cards, constrained, json_grammar
from modellab.ngram.core import FitCancelled
from modellab.ngram.service import Job

VERSION = 1
# The two Qwen3 tags this lesson names; any other installed model is not offered.
TAGS = ("qwen3:0.6b", "qwen3:1.7b")
DEFAULT_CARDS = 16
MAX_CARDS = cards.CARD_COUNT
DEFAULT_TEMPERATURE = 1.0
MAX_TEMPERATURE = 2.0
# `{"name":"Quin","count":1000}` is about 12 Qwen3 tokens; 64 leaves room for a reply that
# writes on, as section 9's default reply length does for the person's GPT.
DEFAULT_NUM_PREDICT = 64
MAX_NUM_PREDICT = 256
MAX_REPLY_CHARACTERS = 2_000
INSTRUCTION = ("Write the record below as one JSON object with the keys name (text) and count "
               "(a whole number). Reply with the JSON object only.")
WAYS = ("plain", "schema")


def schema(fields: list[tuple[str, str]] = cards.SHAPE) -> dict:
    """The record's JSON schema, as sent in Ollama's `format`: exactly these keys, each of its kind."""
    kinds = {json_grammar.TEXT: "string", json_grammar.WHOLE_NUMBER: "integer", json_grammar.TRUE_FALSE: "boolean"}
    return {"type": "object", "properties": {key: {"type": kinds[kind]} for key, kind in fields},
            "required": [key for key, _ in fields], "additionalProperties": False}


def prompt(card: dict) -> str:
    """The one user message for a card: the instruction, a blank line, then the card as the GPT reads it."""
    return f"{INSTRUCTION}\n\n{card['prompt']}"


def request_body(model: str, card: dict, *, seed: int, temperature: float, num_predict: int, way: str) -> dict:
    """One chat request; `way` "schema" adds the record's schema in `format`, "plain" leaves it out."""
    if way not in WAYS:
        raise ValueError(f"way must be one of {WAYS}")
    body = {"model": model, "messages": [{"role": "user", "content": prompt(card)}], "stream": False,
            "think": False, "options": {"seed": seed, "temperature": temperature, "num_predict": num_predict}}
    if way == "schema":
        body["format"] = schema()
    return body


def check(content: str, values: dict) -> dict:
    """Section 9's checks of one reply: valid (the free rule), whole (one object, read whole), shaped and right."""
    value = constrained.free_value(content)
    shaped = constrained.has_shape(value, cards.SHAPE)
    return {"valid": value is not None, "whole": constrained.forced_value(content) is not None,
            "shaped": shaped, "right": shaped and constrained.is_right(value, values)}


def tally(replies: list[dict]) -> dict:
    """For each way, how many replies were valid, whole, shaped and right, of how many."""
    out = {}
    for way in WAYS:
        rows = [reply[way]["checks"] for reply in replies if reply.get(way) is not None]
        out[way] = {"replies": len(rows), **{name: sum(row[name] for row in rows)
                                             for name in ("valid", "whole", "shaped", "right")}}
    return out


def _whole(value):
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _reply(answer: dict) -> dict:
    """What one call gave: the reply's text (cut to MAX_REPLY_CHARACTERS) and Ollama's own counts, or its error."""
    reply = answer.get("reply") or {}
    message = reply.get("message") if isinstance(reply.get("message"), dict) else {}
    content = message.get("content") if isinstance(message.get("content"), str) else ""
    return {"content": content[:MAX_REPLY_CHARACTERS], "cut": len(content) > MAX_REPLY_CHARACTERS,
            "error": answer.get("error"), "status": answer.get("status"), "wall_ms": answer.get("wall_ms"),
            "done_reason": reply.get("done_reason") if isinstance(reply.get("done_reason"), str) else None,
            "eval_count": _whole(reply.get("eval_count")), "prompt_eval_count": _whole(reply.get("prompt_eval_count")),
            "eval_duration": _whole(reply.get("eval_duration")), "total_duration": _whole(reply.get("total_duration"))}


def look(transport=None) -> dict:
    """Which of TAGS the local Ollama has installed, with its version and each tag's digest. Sends no generation."""
    found = AgentOllama(transport).models()
    listed = {model["name"]: model for model in found["models"]}
    return {"address": found["address"], "version": found["version"],
            "local_only_attested": found["local_only_attested"], "tags": list(TAGS),
            "installed": [{"name": tag, "digest": listed[tag]["digest"], "size": listed[tag]["size"],
                           "parameter_size": listed[tag]["parameter_size"],
                           "quantization": listed[tag]["quantization"]} for tag in TAGS if tag in listed]}


def check_body(body: dict) -> dict:
    """The row's settings, defaults filled in; a bad one refused with what to change."""
    if not isinstance(body, dict) or set(body) - {"model", "cards", "temperature", "num_predict"}:
        raise LabError("inference_bad_request", "The request has settings the Ollama row does not have.",
                       "Send only the model, the number of cards, the temperature and the token limit.", status=422)
    model = body.get("model")
    if model not in TAGS:
        raise LabError("inference_ollama_model", f"Choose one of {', '.join(TAGS)}.",
                       "These are the two Qwen3 models the lesson names; the lab downloads nothing.", status=422)

    def whole(name, default, low, high):
        value = body.get(name, default)
        if type(value) is not int or not low <= value <= high:
            raise LabError("inference_bad_request", f"{name.replace('_', ' ').capitalize()} must be a whole number "
                           f"from {low} to {high}.", "Change it and try again.", status=422)
        return value

    temperature = body.get("temperature", DEFAULT_TEMPERATURE)
    if type(temperature) not in (int, float) or not 0 <= temperature <= MAX_TEMPERATURE:
        raise LabError("inference_bad_request", f"The temperature must be from 0 to {MAX_TEMPERATURE:g}.",
                       "Change it and try again.", status=422)
    return {"model": model, "cards": whole("cards", DEFAULT_CARDS, 1, MAX_CARDS), "temperature": float(temperature),
            "num_predict": whole("num_predict", DEFAULT_NUM_PREDICT, 1, MAX_NUM_PREDICT)}


def run_row(settings: dict, job: Job, *, transport=None, observe=None) -> dict:
    """Ask the model about each card both ways, in the order plain then schema; the result the page shows."""
    client = AgentOllama(transport)
    model = settings["model"]
    found = client.models()
    digest = next((m["digest"] for m in found["models"] if m["name"] == model), None)
    if digest is None:
        raise LabError("inference_ollama_missing", f"Ollama on this computer has no model called {model}.",
                       "Install it with Ollama yourself, or choose the other one. The lab downloads nothing.",
                       status=404)
    made = cards.cards(seed=0, count=settings["cards"])
    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    load_before, overlap_before = load_average(), observe() if observe else None
    replies = []
    total = 2 * len(made)
    started = time.monotonic()
    for seed, card in enumerate(made):
        row = {"seed": seed, "prompt": card["prompt"], "values": card["values"]}
        for way in WAYS:
            job.check_stop()
            job.progress("asking", done=2 * seed + WAYS.index(way), total=total)
            body = request_body(model, card, seed=seed, temperature=settings["temperature"],
                                num_predict=settings["num_predict"], way=way)
            called = client.chat(body)
            answer = _reply(called)
            if answer["error"]:
                raise LabError("inference_ollama_refused", f"Ollama refused a reply: {answer['error']}",
                               "Check the model in Ollama, then try again.", status=502)
            # A reply the lab cannot read as Ollama's JSON is not the model's text: counted, it
            # would pass for a reply that failed every check.
            message = called["reply"].get("message") if isinstance(called.get("reply"), dict) else None
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                raise LabError("inference_ollama_unreadable", "Ollama sent a reply the lab could not read as a chat answer.",
                               "Check that the address is Ollama's and that it is up to date, then try again.", status=502)
            row[way] = answer | {"checks": check(answer["content"], card["values"])}
        replies.append(row)
    job.check_stop()
    after = client.digest(model)
    if after != digest:
        raise LabError("inference_ollama_changed", f"{model} changed in Ollama while the row was asked.",
                       "Ask again: every reply of a row must come from the same model.", status=409)
    return {"version": VERSION, "made_at": datetime.now(UTC).isoformat(timespec="seconds"), "started_at": started_at,
            "seconds": round(time.monotonic() - started, 1), "address": found["address"],
            "ollama_version": found["version"], "model": model, "digest": digest, "settings": settings,
            "instruction": INSTRUCTION, "schema": schema(), "example_request": request_body(
                model, made[0], seed=0, temperature=settings["temperature"],
                num_predict=settings["num_predict"], way="schema"),
            "replies": replies, "tally": tally(replies),
            "conditions": {"load_before": load_before, "load_after": load_average(),
                           "overlap": {"before": overlap_before, "after": observe() if observe else None}}}


class OllamaJsonRow:
    """The most recent Ollama row: running with its progress, finished with its result, failed or stopped.

    One at a time. It refuses while `excluded()` names other work (an Inside a reply
    section, a speed bench, a tree growing or other Ollama work, each would change the
    other's timings or share the model), through `admission`, the lock those share."""

    def __init__(self, *, transport=None, excluded=None, observe=None, admission=None):
        self.transport = transport
        self.excluded = excluded or (lambda: None)
        self.observe = observe
        self.admission = admission or threading.Lock()
        self._host = catalogue_owner.current()
        self.lock = threading.Lock()
        self.job = None
        self.worker = None
        self.closed = False

    def busy(self) -> bool:
        """True while a row is being asked."""
        with self.lock:
            return self.worker is not None

    def look(self) -> dict:
        """Which of the lesson's Qwen3 tags are installed (only when the person presses Look for Ollama)."""
        return look(self.transport)

    def start(self, body: dict) -> str:
        """Start a row; return its job's ID. Refuses a bad request, a second row, and excluded work."""
        settings = check_body(body)
        with self.admission, self.lock:
            if self.closed or self.worker is not None:
                raise LabError("inference_ollama_busy", "The Ollama row is already being asked.",
                               "Wait for it to finish, or stop it and try again.", status=409)
            reason = self.excluded()
            if reason:
                raise LabError("inference_excluded", f"{reason}, so the Ollama row cannot be asked now.",
                               "Wait for it to finish, or stop it, then try again.", status=409)
            job = Job(self.lock, "starting", None)
            job.status["model"] = settings["model"]
            thread = threading.Thread(target=self._run, args=(job, settings), name="inference-ollama", daemon=True)
            self.job, self.worker = job, thread
            try:
                catalogue_owner.start_thread(thread, host=self._host or catalogue_owner.current())
            except BaseException:
                self.job = self.worker = None
                raise
            return job.id

    def _run(self, job, settings):
        outcome, error = "completed", None
        try:
            job.complete(run_row(settings, job, transport=self.transport, observe=self.observe))
        except FitCancelled:
            outcome = "cancelled"
        except Exception as exc:
            outcome = "failed"
            error = ({"code": exc.code, "message": exc.message, "hint": exc.hint} if isinstance(exc, LabError)
                     else {"code": "inference_ollama_failed", "message": f"The Ollama row failed ({exc}).",
                           "hint": "Check that Ollama is running, then try again."})
        finally:
            with self.lock:
                if job.stop.is_set() and not job.completed:
                    outcome, error = "cancelled", None
                job.status.update(state=outcome, elapsed_seconds=time.monotonic() - job.started)
                if error:
                    job.status["error"] = error
                self.worker = None

    def status(self, job_id: str, *, stop: bool = False) -> dict:
        """The row's state and progress, with its result once it has finished; optionally ask it to stop."""
        with self.lock:
            job = self.job
            if not job or job.id != job_id:
                raise LabError("inference_job_not_found", "This Ollama row is no longer kept.",
                               "Only the most recent row is kept, until the lab stops. Ask again.", status=404)
            if stop and job.status["state"] == "running" and not job.completed:
                job.stop.set()
            return {"id": job.id, "elapsed_seconds": time.monotonic() - job.started, **json.loads(json.dumps(job.status))}

    def latest(self) -> dict | None:
        """The most recent row's job ID and state, so a page opened again finds it; None before any."""
        with self.lock:
            return None if self.job is None else {"id": self.job.id, "state": self.job.status["state"]}

    def reset(self):
        """Forget the last row (after the data folder was reset)."""
        with self.lock:
            self.job = None

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the running row's thread to end (for tests and shutdown)."""
        with self.lock:
            worker = self.worker
        if worker:
            worker.join(timeout)

    def shutdown(self):
        """Stop a running row and wait for its thread."""
        with self.lock:
            self.closed = True
            worker = self.worker
            if worker and not self.job.completed:
                self.job.stop.set()
        if worker:
            worker.join()
