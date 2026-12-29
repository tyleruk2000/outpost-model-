"""A prompted local chat model as a reference arm, on the development slips only (lab-6t3, phase 5).

A Qwen3 model in the Ollama on this computer is asked to correct each development slip,
one call a slip, with one fixed prompt (`PROMPT`, written before any call and kept with its
SHA-256). Its offer is right when it is the word the slip was made from, as for every other
arm on the development cases (`evaluate.development`). It is a **reference**, never a
candidate: it is not given the library's word list, it never enters the pass rule, and its
figures are set beside the rule's on the same development slips only.

**It never sees the authored test.** The design asked for one more read of the authored test
for this arm; the lesson's rule since the one read of 28 December 2026 is that the authored
test is never scored again, so this module has no path to it: it imports nothing that reads
it, and it is given only `NarrowLab.reference_cases()`, the development slips made by code,
which hold no word of a query the read scores (`examples.development_cases` leaves out the 3
a development word's slips share with them: 2 test words' slips and a word of a nonsense
string), so no authored slip is sent. Its
figures are therefore not comparable with the one read's, and the page says so.

**Connecting out.** Only when the person presses a button, only to the configured loopback
Ollama, through the agents lab's client (`agents/ollama_tools.py`, the lab's one Ollama
transport with its guards and its `AGENTS` limits), and only when the operator has said
Ollama runs with cloud features off (`MODELLAB_OLLAMA_LOCAL_ONLY=1`). Nothing is downloaded:
a model must already be listed by Ollama, and only the two the design names may be chosen.

**Time per answer**, against Outpost's 140 ms wait after typing stops (as recorded on 25
December): the lab's own clock from sending a call to its last byte (`wall_ms`), and
Ollama's own `total_duration` beside it. As the lesson's other timings, each case is sent
once after `WARM_UP` warm-up calls (the first development slips again, not scored), with the
load average before and after.

**What is kept.** The latest measurement of each model, in memory, until the lab stops or
its data is reset; nothing is written to the data folder. The lesson's recorded measurement
is a committed file (`server/tests/fixtures/narrow/reference.json`, reduced for the page by
`reduce`).
"""

import hashlib
import json
import statistics
import threading
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime

from modellab.agents.ollama_tools import AgentOllama
from modellab.errors import LabError
from modellab.evaluation import stats
from modellab.knowledge import ollama_transport as ollama

from . import rule, slips
from .words import WordList, split

THREAD = "narrow-reference"
MODELS = ("qwen3:0.6b", "qwen3:1.7b")
WARM_UP = 5
OUTPOST_WAIT_MS = 140
NUM_PREDICT = 24
MAX_SAID = 64
EXAMPLE_ROWS = 12
SAID = ("right word", "another word", "nothing", "unreadable")
PROMPT = ("You correct a spelling slip in one word typed into the search box of a home library. Reply with the word "
          "the person meant, spelt correctly in lower case, as JSON: {\"word\": \"...\"}. If you cannot tell which "
          "word was meant, reply {\"word\": \"\"}.")
REPLY_FORMAT = {"type": "object", "properties": {"word": {"type": "string"}}, "required": ["word"]}


def prompt_sha256() -> str:
    return hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()


def request_body(model: str, typed: str) -> dict:
    """The one chat request for a typed word: the fixed prompt, the word alone, thinking off, temperature 0."""
    return {"model": model, "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": typed}],
            "stream": False, "think": False, "format": REPLY_FORMAT,
            "options": {"temperature": 0, "seed": 0, "num_predict": NUM_PREDICT}}


def read_offer(content) -> tuple[str | None, bool]:
    """The offer in a reply's text, and whether the text could be read: `{"word": ""}` is nothing; a reply that is
    not that object, or whose word is not one word of letters, is unreadable and offers nothing."""
    try:
        data = json.loads(content) if isinstance(content, str) else None
    except (ValueError, RecursionError):
        data = None
    word = data.get("word") if isinstance(data, dict) else None
    if not isinstance(word, str):
        return None, False
    if not word.strip():
        return None, True
    found = split(word)
    if len(found) != 1 or found[0] != word.strip().lower():
        return None, False
    return found[0], True


def _ms(nanoseconds) -> float | None:
    return round(nanoseconds / 1e6, 3) if type(nanoseconds) is int and nanoseconds >= 0 else None


def _spread(values: list[float]) -> dict | None:
    if not values:
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


def summarise(rows: list[dict], listed: WordList) -> dict:
    """Every figure of one measurement, from its rows alone: right of n with its interval, against the rule on the
    same slips (`stats.paired_shared`, the model first), what it said, by kind, and the times against 140 ms."""
    right = {row["id"]: row["offer"] == row["word"] for row in rows}
    rule_right = {row["id"]: rule.correct(row["slip"], listed) == row["word"] for row in rows}
    said = {name: sum(1 for row in rows if row["said"] == name) for name in SAID}
    offered = [row["offer"] for row in rows if row["offer"] is not None]
    walls = [row["wall_ms"] for row in rows]
    totals = [row["ollama_ms"] for row in rows if row["ollama_ms"] is not None]
    return {
        "n": len(rows),
        "rate": asdict(stats.rate(sum(right.values()), len(rows), unit="cases")),
        "rule": asdict(stats.rate(sum(rule_right.values()), len(rows), unit="cases")),
        "against_rule": asdict(stats.paired_shared(right, rule_right, unit="cases")),
        "said": said,
        "not_offerable": sum(1 for word in offered if word not in listed.offerable),
        "unchanged": sum(1 for row in rows if row["offer"] == row["slip"]),
        "by_kind": {kind: {"k": sum(right[row["id"]] for row in rows if row["kind"] == kind),
                           "n": sum(1 for row in rows if row["kind"] == kind)} for kind in slips.KINDS},
        "wall_ms": _spread(walls),
        "ollama_ms": _spread(totals),
        "within_wait": sum(1 for value in walls if value <= OUTPOST_WAIT_MS),
        "ollama_within_wait": sum(1 for value in totals if value <= OUTPOST_WAIT_MS),
    }


def reduce(record: dict, listed: WordList) -> dict:
    """The page's copy of a committed measurement: its provenance, the prompt, and each model's summary, settings,
    conditions and first rows (development slips only)."""
    return {
        "about": record["about"],
        "provenance": record["provenance"],
        "prompt": record["prompt"],
        "models": {model: {"summary": summarise(run["rows"], listed), "settings": run["settings"],
                           "conditions": run["conditions"], "state": run["state"],
                           "first_rows": [{key: row[key] for key in ("slip", "word", "kind", "offer", "said")}
                                          | {"rule": rule.correct(row["slip"], listed)}
                                          for row in run["rows"][:EXAMPLE_ROWS]]}
                   for model, run in record["runs"].items()},
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def _refused(code: str, message: str, hint: str, status: int = 409) -> LabError:
    return LabError(code, message, hint, status)


class Reference:
    """The prompted reference arm of one `NarrowLab`: one measurement at a time, in a thread, Stop between calls."""

    def __init__(self, lab, *, transport=None, load: Callable[[], dict] | None = None):
        self.lab = lab
        self.transport = transport
        self.load = load or lab.load
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._running: dict | None = None  # the measurement going now, its rows growing
        self._latest: dict[str, dict] = {}
        self._listed: dict | None = None
        self._closed = False

    def _client(self) -> AgentOllama:
        return AgentOllama(self.transport)

    def view(self) -> dict:
        """What the page reads; nothing here contacts Ollama."""
        with self._lock:
            running = self._public(self._running) if self._running else None
            latest = {model: self._public(found) for model, found in self._latest.items()}
            listed = json.loads(json.dumps(self._listed)) if self._listed else None
        return {"models": list(MODELS), "prompt": PROMPT, "prompt_sha256": prompt_sha256(),
                "cases": len(self.lab.reference_cases()), "warm_up": WARM_UP, "outpost_wait_ms": OUTPOST_WAIT_MS,
                "local_only_attested": ollama.local_only_attested(), "address": ollama.configured_endpoint(),
                "listed": listed, "running": running, "latest": latest}

    def _public(self, found: dict) -> dict:
        copy = {key: value for key, value in found.items() if key != "rows"}
        copy["done"] = len(found["rows"])
        copy["rows"] = list(found["rows"])
        copy.setdefault("summary", None)
        return copy

    def connect(self) -> dict:
        """List the models Ollama holds now, by the person's press; only the two the design names can be chosen."""
        found = self._client().models()
        listed = {"at": _now(), "address": found["address"], "version": found["version"],
                  "local_only_attested": found["local_only_attested"],
                  "installed": [model["name"] for model in found["models"]],
                  "usable": [model for model in found["models"] if model["name"] in MODELS]}
        with self._lock:
            self._listed = listed
        return self.view()

    def start(self, body: dict) -> dict:
        model = body.get("model")
        if model not in MODELS:
            raise _refused("narrow_reference_refused", f"The reference arm is {' or '.join(MODELS)}.",
                           "Choose one of the two.", 422)
        cases = list(self.lab.reference_cases())
        limit = body.get("limit", len(cases))
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= len(cases):
            raise _refused("narrow_reference_refused", f"Cases must be a whole number from 1 to {len(cases)}.",
                           "Choose fewer cases.", 422)
        ollama.local_only_required()
        with self._lock:
            if self._closed:
                raise _refused("narrow_closed", "The lab is stopping, so nothing can start.", "Start the lab again.",
                               503)
            if self._running is not None:
                raise _refused("narrow_reference_busy", "A reference measurement is going, and the lesson makes "
                               "one at a time.", "Wait for it to finish, or stop it, then try again.")
        found = self._client().models()  # by the press: the model as Ollama holds it now
        entry = next((m for m in found["models"] if m["name"] == model), None)
        if entry is None:
            raise _refused("narrow_reference_missing", f"Ollama on this computer has no model called {model}.",
                           "The lab does not download models; pull it in Ollama yourself, or choose the other.", 404)
        record = {"model": model, "state": "running", "error": None, "started": _now(), "ended": None,
                  "of": limit, "warm_up": [],
                  "settings": {"prompt_sha256": prompt_sha256(), "temperature": 0, "seed": 0,
                               "num_predict": NUM_PREDICT, "think": False, "format": "JSON, one field: word",
                               "cases": limit, "warm_up": WARM_UP, "given_word_list": False},
                  "conditions": {"digest": entry.get("digest"), "size": entry.get("size"),
                                 "parameter_size": entry.get("parameter_size"),
                                 "quantization": entry.get("quantization"), "ollama_version": found["version"],
                                 "address": found["address"], "load_start": self.load(), "load_end": None},
                  "rows": []}
        with self._lock:
            if self._running is not None:
                raise _refused("narrow_reference_busy", "A reference measurement is going, and the lesson makes "
                               "one at a time.", "Wait for it to finish, or stop it, then try again.")
            self._running = record
            self._stop.clear()
            self._thread = threading.Thread(target=self._measure, args=(record, cases[:limit]), name=THREAD,
                                            daemon=True)
            self._thread.start()
        return self.view()

    def stop(self) -> dict:
        with self._lock:
            if self._running is not None:
                self._stop.set()
        return self.view()

    def reset(self) -> None:
        with self._lock:
            self._latest.clear()
            self._listed = None

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._stop.set()
            thread = self._thread
        if thread is not None:
            thread.join()

    def _call(self, model: str, typed: str) -> dict:
        sent = self._client().chat(request_body(model, typed))
        if sent["error"] is not None:
            raise _refused("narrow_reference_failed", f"Ollama refused a call: {sent['error']}",
                           "Check the model in Ollama, then measure again.", 502)
        reply = sent["reply"] or {}
        message = reply.get("message") if isinstance(reply.get("message"), dict) else {}
        content = message.get("content") if isinstance(message.get("content"), str) else None
        offer, readable = read_offer(content)
        return {"said_text": (content or "")[:MAX_SAID], "offer": offer, "readable": readable,
                "wall_ms": sent["wall_ms"], "ollama_ms": _ms(reply.get("total_duration")),
                "load_ms": _ms(reply.get("load_duration")),
                "eval_count": reply.get("eval_count") if type(reply.get("eval_count")) is int else None}

    def _measure(self, record: dict, cases) -> None:
        state, error = "complete", None
        try:
            for case in cases[:WARM_UP]:
                if self._stop.is_set():
                    break
                record["warm_up"].append({"slip": case.slip, **self._call(record["model"], case.slip)})
            for case in cases:
                if self._stop.is_set():
                    state = "stopped"
                    break
                made = self._call(record["model"], case.slip)
                said = ("unreadable" if not made["readable"] else "nothing" if made["offer"] is None
                        else "right word" if made["offer"] == case.word else "another word")
                row = {"id": case.id, "slip": case.slip, "word": case.word, "kind": case.kind, "said": said,
                       **made}
                with self._lock:
                    record["rows"].append(row)
            if self._stop.is_set() and len(record["rows"]) < len(cases):
                state = "stopped"
        except LabError as failure:
            state, error = "failed", {"code": failure.code, "message": failure.message, "hint": failure.hint}
        except Exception:  # noqa: BLE001 - a measurement never leaves the lesson busy
            state, error = "failed", {"code": "narrow_reference_failed", "message": "The measurement stopped on "
                                      "an error; the calls answered are kept.", "hint": "Measure again."}
        finally:
            load_end = self.load()
            try:
                summary = summarise(list(record["rows"]), self.lab.listed()) if record["rows"] else None
            except Exception:  # noqa: BLE001 - the rows are kept even if their figures cannot be made
                summary = None
            with self._lock:
                record.update(state=state, error=error, ended=_now(), summary=summary)
                record["conditions"]["load_end"] = load_end
                self._latest[record["model"]] = record
                self._running = None
