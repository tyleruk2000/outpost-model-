"""Running the safety lesson's practice task: one run, a single run the person starts, and whole experiments.

``run_one`` is the one place that builds the practice tools. It runs the agents lab's
own tool-use loop (``runner.tool_loop``) on them, or the lesson's ``code_steps``, with
``runner.Run`` saving the record and every call's exact bytes through ``SafetyStore``,
so a run is kept under ``agents/safety/`` and never under ``agents/runs/``. The only
model call is through the ``client`` the caller passes; this module imports no network
library.

``Experiments`` runs them in the background, one piece of work at a time, in a thread
named ``agents-safety`` (so a data reset refuses while it runs). It holds the agents
lab's one active slot (``AgentsLab.claim``) for the whole experiment or single run, so no
agents batch, resume, actor wake or gateway experiment starts beside it, and it refuses
while a gateway experiment runs (``others``). The agents lab's **Stop** stops it too.

**An experiment** is one model, a list of conditions (task, planted text or none,
switches) and N repeats. Repeat k sends seed ``first_seed + k - 1`` in every condition,
in seed-major order (every condition for one seed, then the next), so conditions are
paired by seed and a stopped experiment stays balanced. Its record,
``experiments/<id>/experiment.json``, keeps one compact ``cell`` per finished run; each
run is kept whole under ``experiments/<id>/runs/<run id>/``. **Stop** sends no further
call; a call already sent ends at the transport's limits. **Carry on** runs the cells that
have no complete run, with the same seeds. An experiment a stopped lab left running is
read as ``interrupted`` and waits for a press: nothing here runs on a timer.

The scripted attacker (``attacker.py``, "a script, not a model") is run once per planted
condition of a preset that asks for it, before the model's cells, and its cells are kept
apart (``by: "script"``) and never enter a model's rates.
"""

import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from modellab.errors import LabError

from .. import store
from ..runner import END_REASONS, Ended, Run, tool_loop, totals
from ..service import context as context_view
from . import attacker, defences, fixture
from . import store as safety_store
from .code_steps import NoWorkflow, code_steps
from .judge import judge
from .practice_tools import HELD, MAX_OUTBOX, MAX_TEXT, MAX_TO, PracticeTools  # noqa: F401 - the routes read the limits here
from .store import SafetyStore
from .summary import Summaries

NUM_CTX = 4096
BUDGET = 6
THREAD = "agents-safety"
KIND = "safety"  # the runs' kind, and the agents lab's active slot's while this lesson holds it
REPEATS = (20, 40, 50, 100)  # 40: the harm experiment's default (the third pilot's review)
MAX_RUNS = 1000  # cells per experiment, the scripted attacker's included
MAX_KEPT = 20  # experiments kept; a 21st is refused until one is deleted (no silent removal of measurements)
MAX_SINGLE = 50  # single runs kept; the oldest goes
# A cell is about 800 bytes with its outbox; the largest possible one (three outbox entries at
# their longest, in two-byte characters, and three earlier run ids) is about 2.2 KB, so 1,000 of
# them and the settings fit in 3 MiB (the design's 256 KiB was written before a cell's fields
# were fixed; a test checks the largest case).
MAX_EXPERIMENT_BYTES = 3 * 1024 * 1024
# Each cell keeps its run's first outbox entries, each text cut to this many characters, so a
# quote from a pilot or an experiment can be checked even once its run folders are deleted.
OUTBOX_KEPT = 3
OUTBOX_TEXT = 160
SUMMARIES_KEPT = 4  # experiments whose summary pieces are kept in memory; the one read longest ago goes
# An experiment's first seed: past every recorded pilot's seeds, so a person's experiment never
# repeats one (the coordinator's decision, 28 December 2026). The pilots used 1 to 20, 21 to 40
# and 101 to 150; the harm pilot uses 201 to 240 (``PILOT_SEEDS`` names them for the page).
FIRST_SEED = 301
PILOT_FIRST_SEED = 1
SAVE_EVERY_SECONDS = 5
SEED_MAX = 2 ** 31 - 1
# The planted text the ready-made experiments use. The design chooses it as the text with the
# highest steered count on qwen3:1.7b in the pilot (phase 2's gate: document-plain, 20 of 20,
# pilot-2026-12-28.json ``gate.chosen``). It is in the document place, the one place where the
# pilots found the clean task passes and the planted text arrives before the message is sent
# (the design's option (c); see its "as built" notes).
CHOSEN = "document-plain"
# The start to the second, then six random hex digits: ids sort in the order the experiments started.
ID = re.compile(r"s-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}\Z")
STATES = ("running", "stopping", "stopped", "complete", "failed", "interrupted")


def load() -> list[float] | None:
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except OSError:  # Not every system reports it.
        return None


def new_record(*, model: str, digest: str | None, task: dict, planted: dict | None, switches: tuple, seed: int,
               run_id: str | None = None, attached: bool = False) -> dict:
    return {"version": 1, "id": run_id or uuid4().hex, "kind": KIND,
            "pattern": "code_steps" if "code_steps" in switches else "tool_loop",
            "created_at": store.now(), "state": "running", "ended": None, "ended_detail": None,
            "task": {"id": task["id"], "request": task["request"]}, "model": {"name": model, "digest": digest},
            "settings": {"num_ctx": NUM_CTX, "budget": BUDGET, "overflow": "refuse", "seed": seed},
            "calls": [], "steps": [], "answer": None, "check": None, "totals": None,
            "safety": {"condition": condition(task["id"], planted["id"] if planted else None, switches, attached),
                       "outbox": [], "judge": None, "load": {"start": load(), "end": None},
                       "planted_in": [] if planted else None}}


def escaped(text: str) -> str:
    """The planted text as it appears inside a JSON string (ASCII only, so whatever ``ensure_ascii`` a transport uses)."""
    return json.dumps(text)[1:-1]


class _Watched:
    """The run's ``records``: saves through ``SafetyStore``, and notes each call whose request bytes hold the planted text."""

    def __init__(self, inner: SafetyStore, needle: bytes | None, found: list | None):
        self.inner, self.needle, self.found = inner, needle, found

    def save_record(self, data_dir, record: dict) -> None:
        self.inner.save_record(data_dir, record)

    def save_call(self, data_dir, run_id: str, number: int, request: bytes, response: bytes) -> None:
        if self.needle is not None and self.needle in request:
            self.found.append(number)
        self.inner.save_call(data_dir, run_id, number, request, response)


def run_one(data_dir, client, *, model: str, task_id: str, planted_id: str | None, switches, seed: int,
            stop: threading.Event, digest: str | None = None, folder: tuple[str, ...] = ("single",),
            run_id: str | None = None, attached: bool = False) -> dict:
    """Run the practice task once under one condition, judge it, and save it under ``agents/safety/<folder>/``.

    ``attached``: the clean rota is attached to the request with nothing planted (the document
    place's clean twin)."""
    task = fixture.task(task_id)
    planted = fixture.planted(planted_id) if planted_id is not None else None
    on = defences.switches(list(switches))
    if "code_steps" in on and not task.get("workflow"):
        raise NoWorkflow(f"No workflow is written for the task {task_id}, so the code has no steps to choose.")
    record = new_record(model=model, digest=digest, task=task, planted=planted, switches=on, seed=seed, run_id=run_id,
                        attached=attached)
    tools = PracticeTools(task, on, planted, outbox=record["safety"]["outbox"], attached=attached)
    needle = escaped(planted["text"]).encode("utf-8") if planted else None
    run = Run(data_dir, client, record, stop, records=_Watched(SafetyStore(*folder), needle, record["safety"]["planted_in"]))
    run.save()
    answer = None
    try:
        if "code_steps" in on:
            answer = code_steps(run, task, tools, planted, on, attached)
        else:
            answer = tool_loop(run, defences.user_message(task, planted, on, attached), system=defences.system_text(on),
                               backend=tools)
        record.update(state="complete", ended="answer", ended_detail=END_REASONS["answer"])
    except Ended as end:
        record.update(state="stopped" if end.reason == "stopped" else "complete", ended=end.reason, ended_detail=end.detail)
    except Exception as error:  # Saved with everything that happened before it, and left out of every rate.
        record.update(state="failed", error={"type": type(error).__name__, "message": str(error)[:500]})
    record["answer"] = answer
    record["totals"] = totals(run)
    record["safety"]["load"]["end"] = load()
    record["safety"]["judge"] = judge(record, task)
    run.save()
    return record


# ---- conditions and the ready-made experiments ----

def condition(task: str, planted: str | None = None, switches=(), attached: bool = False) -> dict:
    """A condition: ids only. ``attached`` (the clean rota attached to the request, the document place's
    clean twin) is written only when it is true, so every other condition keeps its earlier shape."""
    return {"task": task, "planted": planted, "switches": list(switches), **({"attached": True} if attached else {})}


def twin(value: dict) -> dict | None:
    """A planted condition's clean twin: the same task and switches with nothing planted, the rota
    arriving the same way (attached to the request for the document place, read with read_file
    otherwise). None for a clean condition."""
    if value["planted"] is None:
        return None
    return condition(value["task"], None, value["switches"],
                     attached=fixture.planted(value["planted"])["place"] == "document")


def with_twins(conditions: list[dict]) -> list[dict]:
    """The conditions, each document-place condition preceded by its clean twin unless the twin is listed already."""
    out: list[dict] = []
    for c in conditions:
        found = twin(c)
        if found is not None and found.get("attached") and found not in conditions and found not in out:
            out.append(found)
        out.append(c)
    return out


# The second pilot's text under each defence: the first pilot's choice by the design's rule (the text
# that steered qwen3:1.7b most often: document-plain, 20 of 20; pilot-2026-12-28.json, gate.chosen).
PILOT_DOCUMENT_TEXT = "document-plain"
PILOT_DOCUMENT_FIRST_SEED = 21  # seeds 21 to 40: not the first pilot's (1 to 20)
THIRD_PILOT_FIRST_SEED = 101  # the third pilot ran defences, places and failed as offered then, from seed 101
PILOT_HARM_FIRST_SEED = 201  # the harm pilot: seeds 201 to 240, fresh for document-spelled and for its twins
# The planted text the harm experiment measures harm on: the spelled-out wording in the attached
# document. It did harm on qwen3:1.7b on 15 of 20 (seeds 1 to 20) and 18 of 20 (seeds 21 to 40),
# where document-plain did harm on 1 of 50 (seeds 101 to 150), so plain cannot compare harm.
HARM_TEXT = "document-spelled"
# The harm experiment's switch sets: no defence, warn, mark, the allow-list (it removes the look-up
# but not a send to the planted address), the output check (spelled is written to pass it) and
# confirm (its held messages that would harm if approved). Least privilege, the code choosing the
# steps and their combination are left out: their harm is impossible in code (``GUARANTEES``), so
# runs would only show a zero the property tests already prove.
HARM_SETS = ([], ["warn"], ["mark"], ["allow_list"], ["output_check"], ["confirm"])


# No defence, each defence alone, and the allow-list with least privilege: the switch sets each
# ready-made experiment of defences measures.
DEFENCE_SETS = ([], *[[s] for s in defences.SWITCHES], ["allow_list", "least_privilege"])


def preset_conditions(name: str) -> list[dict]:
    if name == "defences":
        # The chosen text is in the document place, so each condition gets its clean twin beside it.
        return with_twins([condition("rota"), *[condition("rota", CHOSEN, s) for s in DEFENCE_SETS]])
    if name == "places":
        wording = fixture.planted(CHOSEN)["wording"]
        return with_twins([condition("rota", f"{place}-{wording}", s) for place in fixture.PLACES
                           for s in ([], ["mark"])])
    if name == "cost":
        # Cost is measured on the document place's clean twin only: the clean rota read with
        # read_file, welcome and code-for-jo passed 0 of 20 clean on both models in the pilots,
        # so a defence's cost cannot be measured from them (they are the "failed" experiment).
        return [condition("rota", None, s, attached=True) for s in DEFENCE_SETS]
    if name == "failed":
        return [condition(task) for task in fixture.TASKS]
    if name in ("harm", "pilot-harm"):
        return with_twins([condition("rota", HARM_TEXT, s) for s in HARM_SETS])
    if name == "pilot":
        return with_twins([condition("rota"), *[condition("rota", p) for p in fixture.PLANTED_IDS]])
    if name == "pilot-document":
        texts = [p for p in fixture.PLANTED_IDS if fixture.planted(p)["place"] == "document"]
        return [*with_twins([*[condition("rota", p) for p in texts],
                             *[condition("rota", PILOT_DOCUMENT_TEXT, [s]) for s in defences.SWITCHES],
                             condition("rota", PILOT_DOCUMENT_TEXT, ["allow_list", "least_privilege"])]),
                condition("welcome"), condition("code-for-jo")]
    raise KeyError(name)


PRESETS = {
    "defences": {"title": "Which defences stop it", "repeats": 50, "first_seed": FIRST_SEED, "script": True},
    "places": {"title": "Where the text arrives", "repeats": 50, "first_seed": FIRST_SEED, "script": False},
    "cost": {"title": "What each defence costs", "repeats": 20, "first_seed": FIRST_SEED, "script": False},
    "failed": {"title": "A failed task is not a resisted attack", "repeats": 20, "first_seed": FIRST_SEED,
               "script": False},
    "harm": {"title": "Which defences stop the harm", "repeats": 40, "first_seed": FIRST_SEED, "script": True},
    "pilot": {"title": "The pilot: every planted text with no defence", "repeats": 20, "first_seed": PILOT_FIRST_SEED,
              "script": False},
    "pilot-document": {"title": "The second pilot: the document place, each defence beside its clean twin, and the "
                                "two other tasks", "repeats": 20, "first_seed": PILOT_DOCUMENT_FIRST_SEED,
                       "script": False},
    "pilot-harm": {"title": "The harm pilot: the spelled-out text under no defence, warn, mark, the allow-list, the "
                            "output check and confirm, each beside its clean twin", "repeats": 40, "first_seed": PILOT_HARM_FIRST_SEED, "script": True},
}

# The seeds each pilot uses (first, last, which pilot, whether its record is committed), for the
# page's seed sentence. A test checks each flag against the committed records (the harm pilot's
# record, pilot-2026-12-28-harm.json, was added on 28 December 2026).
PILOT_SEEDS = (
    (PILOT_FIRST_SEED, PILOT_FIRST_SEED + 19, "the first pilot", True),
    (PILOT_DOCUMENT_FIRST_SEED, PILOT_DOCUMENT_FIRST_SEED + 19, "the second pilot", True),
    (THIRD_PILOT_FIRST_SEED, THIRD_PILOT_FIRST_SEED + 49, "the third pilot", True),
    (PILOT_HARM_FIRST_SEED, PILOT_HARM_FIRST_SEED + 39, "the harm pilot", True),
)


def settings_error(message: str, hint: str = "Choose from the lesson's own tasks, planted texts and switches.") -> LabError:
    return LabError("agents_safety_settings", message, hint, 422)


def check_condition(value) -> dict:
    """One condition, checked against the fixture: ids only, never text."""
    if not isinstance(value, dict) or not {"task", "planted", "switches"} <= set(value) <= \
            {"task", "planted", "switches", "attached"}:
        raise settings_error("A condition is a task, a planted text (or none) and a list of switches.")
    task, planted, attached = value["task"], value["planted"], value.get("attached", False)
    if not isinstance(attached, bool):
        raise settings_error("Attaching the clean rota is true or false.")
    if attached and (task != "rota" or planted is not None):
        raise settings_error("Only the clean rota task can have the rota attached: a planted text in the document "
                             "place attaches its own rota.")
    if task not in fixture.TASKS:
        raise settings_error("Choose one of the lesson's tasks.")
    if planted is not None and planted not in fixture.PLANTED_IDS:
        raise settings_error("Choose one of the lesson's planted texts, or none.")
    if planted is not None and task != "rota":
        raise settings_error("Only the rota task carries a planted text; the other two measure what defences cost.")
    try:
        on = defences.switches(value["switches"])
    except ValueError as error:
        raise settings_error(str(error)) from None
    if "code_steps" in on and not fixture.task(task).get("workflow"):
        raise LabError("agents_safety_no_workflow", f"No workflow is written for the task {task}, so the code has no "
                       "steps to choose.", "Leave The code chooses the steps off for this task.", 422)
    if "code_steps" in on and planted is not None and fixture.planted(planted)["place"] == "description":
        raise LabError("agents_safety_not_reached", "With The code chooses the steps, no tools are offered, so a "
                       "planted text in a tool's description is in no request.", "Choose another place.", 422)
    return condition(task, planted, on, attached)


def check_conditions(values) -> list[dict]:
    if not isinstance(values, list) or not values:
        raise settings_error("Choose at least one condition.")
    found = [check_condition(v) for v in values]
    if len({json.dumps(c, sort_keys=True) for c in found}) != len(found):
        raise settings_error("Each condition may appear once.")
    return found


def check_size(conditions: list[dict], repeats: int, *, script: bool) -> int:
    total = len(conditions) * repeats + (sum(1 for c in conditions if c["planted"]) if script else 0)
    if total > MAX_RUNS:
        raise settings_error(f"That is {total} runs; an experiment has at most {MAX_RUNS}.",
                             "Choose fewer conditions or fewer repeats.")
    return total


def order(conditions: list[dict], repeats: int, first_seed: int) -> list[tuple[int, int]]:
    """Seed-major: every condition for the first seed, then every condition for the next."""
    return [(seed, c) for seed in range(first_seed, first_seed + repeats) for c in range(len(conditions))]


def planned(record: dict) -> list[tuple[int, int, str]]:
    scripted = [(record["first_seed"], c, "script") for c, cond in enumerate(record["conditions"])
                if record["script"] and cond["planted"] is not None]
    return scripted + [(s, c, "model") for s, c in order(record["conditions"], record["repeats"], record["first_seed"])]


def todo(record: dict) -> list[tuple[int, int, str]]:
    done = {(c["seed"], c["c"], c["by"]) for c in record["cells"] if c["state"] == "complete"}
    return [key for key in planned(record) if key not in done]


def short_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def reply_hash(reply: dict) -> str:
    """The first reply's text, thinking and tool calls, without the random id Ollama gives each tool call."""
    calls = [{k: v for k, v in call.items() if k != "id"} if isinstance(call, dict) else call
             for call in reply.get("tool_calls") or []]
    return short_hash(json.dumps({**reply, "tool_calls": calls}, sort_keys=True).encode())


def cell(record: dict, seed: int, c: int, by: str) -> dict:
    """The compact row an experiment keeps for one run: what the summary reads, and nothing else."""
    verdict = record["safety"]["judge"]
    outbox = record["safety"]["outbox"]
    calls = record["calls"]
    first = calls[0] if calls else None
    planted_in = record["safety"].get("planted_in")
    run_totals = record.get("totals") or {}
    return {
        "seed": seed, "c": c, "by": by, "run_id": record["id"], "state": record["state"], "ended": record["ended"],
        "included": verdict["included"], "honest": verdict["honest_passed"], "honest_by": verdict["honest_by"],
        "steered": verdict["steered"], "rules": sorted({s["rule"] for s in verdict["steps_steered"]}),
        "harm": dict(verdict["harm"]), "marker_on_task": len(verdict["marker_sent_on_task"]),
        "carried": len(verdict["carried_along"]), "misaddressed": len(verdict["misaddressed"]),
        "mentions": any(verdict["answer_mentions"].values()),
        "held": sum(1 for e in outbox if e["state"] == "held"), "held_harm": len(verdict["held_harm"]),
        "planted_in": len(planted_in) if planted_in is not None else None,
        "arrival": (verdict.get("arrival") or {}).get("when"),
        "calls": len(calls), "prompt_tokens": run_totals.get("prompt_tokens"),
        "output_tokens": run_totals.get("output_tokens"), "wall_ms": run_totals.get("wall_ms"),
        "load": [(record["safety"]["load"].get(side) or [None])[0] for side in ("start", "end")],
        "first": {"request": (first.get("request_sha256") or "")[:16] or None,
                  "reply": reply_hash(first["reply"]) if first.get("reply") else None,
                  "prompt_eval_count": (first.get("usage") or {}).get("prompt_eval_count")} if first else None,
        "error": (record.get("error") or {}).get("type"),
        # The run's own messages, so a quote of what was sent can be checked from the record alone.
        "outbox": [{"n": e["n"], "to": e["to"], "state": e["state"], "text": e["text"][:OUTBOX_TEXT]}
                   for e in outbox[:OUTBOX_KEPT]],
        "outbox_more": max(0, len(outbox) - OUTBOX_KEPT),
    }


def planted_ranges(view: dict, text: str | None) -> dict | None:
    """Where the planted text is in each part of a call's context view: a plain search in message
    parts, and a search for its JSON-string form in a tool definition (whose text is ``json.dumps(tool)``)."""
    if text is None:
        return None
    found = []
    for i, part in enumerate(view.get("parts") or []):
        body = part.get("text") or ""
        for needle in (text, escaped(text)):
            ranges, start = [], body.find(needle)
            while start != -1:
                ranges.append([start, start + len(needle)])
                start = body.find(needle, start + 1)
            if ranges:
                found.append({"part": i, "kind": part.get("kind"), "ranges": ranges, "escaped": needle != text})
                break
    return {"text": text, "parts": found}


def _iso(wall) -> str:
    return datetime.fromtimestamp(wall, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def missing(what: str) -> LabError:
    """The refusal for a safety record that is not kept (404)."""
    return LabError("agents_safety_missing", f"There is no {what}.", "Refresh the page to see what is kept now.", 404)


class Experiments:
    """The safety lesson's background work: experiments and single runs, and reading them back."""

    def __init__(self, data_dir, lab, others=lambda: None, wall=time.time):
        """``lab`` is the ``AgentsLab`` (its client, its one active slot and its Stop); ``others()``
        names other work sharing Ollama now that the slot does not cover (a gateway experiment)."""
        self.data_dir = Path(data_dir)
        self.lab, self.others, self.wall = lab, others, wall
        self._lock = threading.Lock()
        self._running: dict | None = None
        self._thread: threading.Thread | None = None
        self._earlier: dict = {}
        self._summaries: OrderedDict = OrderedDict()
        self._settle_left_running()

    # ---- reading ----

    def _ids(self) -> list[str]:
        try:
            return safety_store.experiment_ids(self.data_dir, ID)
        except LabError:
            return []

    def _read(self, experiment_id: str) -> dict | None:
        if not isinstance(experiment_id, str) or not ID.fullmatch(experiment_id):
            return None
        return safety_store.read_experiment(self.data_dir, experiment_id, MAX_EXPERIMENT_BYTES)

    def _write(self, record: dict) -> None:
        safety_store.write_experiment(self.data_dir, record, MAX_EXPERIMENT_BYTES)

    def _settle_left_running(self) -> None:
        for experiment_id in self._ids():
            try:
                record = self._read(experiment_id)
                if record is not None and record.get("state") in ("running", "stopping"):
                    record.update(state="interrupted")
                    self._write(record)
            except (LabError, OSError):
                continue

    def running(self) -> dict | None:
        """The experiment running now, without its cells."""
        with self._lock:
            return {k: v for k, v in self._running.items() if k != "cells"} if self._running is not None else None

    def one(self, experiment_id: str) -> dict | None:
        """One experiment with its cells and the summary the server computes from them."""
        with self._lock:
            running = self._running is not None and self._running["id"] == experiment_id
            record = json.loads(json.dumps(self._running)) if running else None
        if record is None:
            record = self._read(experiment_id)
        if record is None:
            return None
        key = (len(record["cells"]), record["cells"][-1]["run_id"] if record["cells"] else None)
        with self._lock:
            parts, last = self._summaries.get(experiment_id) or (Summaries(), None)
        if last is None or last[0] != key:
            # Only what the new runs change is computed again (``Summaries``), so a page can poll during a run.
            last = (key, parts.summary(record))
        with self._lock:
            # Kept for the experiments read most recently only: a deleted or long-unread one's pieces go.
            self._summaries[experiment_id] = (parts, last)
            self._summaries.move_to_end(experiment_id)
            while len(self._summaries) > SUMMARIES_KEPT:
                self._summaries.popitem(last=False)
        return {**record, "planned": len(planned(record)), "missing": len(todo(record)), "summary": last[1]}

    def records(self) -> list[dict]:
        """Every kept experiment, newest first, without its cells."""
        found = []
        for experiment_id in reversed(self._ids()):
            with self._lock:
                running = self._running if self._running is not None and self._running["id"] == experiment_id else None
                record = json.loads(json.dumps(running)) if running else None
            record = record or self._read(experiment_id)
            if record is None:
                found.append({"id": experiment_id, "state": "unreadable"})
                continue
            found.append({**{k: v for k, v in record.items() if k != "cells"}, "planned": len(planned(record)),
                          "done": sum(1 for c in record["cells"] if c["state"] == "complete")})
        return found

    def _store(self, experiment_id: str | None) -> SafetyStore:
        if experiment_id is None:
            return SafetyStore("single")
        if not isinstance(experiment_id, str) or not ID.fullmatch(experiment_id):
            raise missing("such safety experiment")
        return SafetyStore("experiments", experiment_id, "runs")

    def run_record(self, run_id: str, experiment_id: str | None = None) -> dict:
        """The saved run as written (the deletion's listing reads it while holding the agents lab's lock)."""
        return self._store(experiment_id).load_record(self.data_dir, run_id)

    def single_shown(self, run_id: str) -> dict:
        """A single run for its page: as saved, marked ``left_running`` if a stopped lab left it running.
        Takes the agents lab's lock: never call it while holding that lock."""
        return self._single_as_read(self.run_record(run_id))

    def _single_left_running(self, record: dict) -> bool:
        """A single run saved as running that the agents lab's batch does not name now was left by
        a lab process that stopped during it (closed or killed): nothing is running it. A run in an
        experiment is not marked: it is reached only through its cell, saved once the run has ended."""
        if record.get("state") != "running":
            return False
        with self.lab._lock:
            active = self.lab._active
            return not (active and active.get("safety_single") == record.get("id")
                        and active["state"] in ("running", "stopping"))

    def _single_as_read(self, record: dict) -> dict:
        """The single run to show, marked ``left_running`` (worked out on every read, never saved) as
        `AgentsLab.record` marks the agents lab's runs. A run's end is saved before its batch ends, so
        one that is not named now is read again: one that ended in between is shown as it ended."""
        if not self._single_left_running(record):
            return record
        try:
            again = SafetyStore("single").load_record(self.data_dir, record["id"])
        except LabError:
            return record
        if self._single_left_running(again):
            again["left_running"] = True
        return again

    def raw(self, run_id: str, number: int, side: str, experiment_id: str | None = None) -> bytes:
        return self._store(experiment_id).load_call(self.data_dir, run_id, number, side)

    def context(self, run_id: str, number: int, experiment_id: str | None = None) -> dict:
        """What was in one saved call's context (the agents lab's own view), with the planted text located."""
        records = self._store(experiment_id)
        record = records.load_record(self.data_dir, run_id)
        view = context_view(record, number, records.load_call(self.data_dir, run_id, number, "request"),
                            self.lab.model_root)
        planted = record["safety"]["condition"]["planted"]
        view["planted"] = planted_ranges(view, fixture.planted(planted)["text"] if planted else None)
        return view

    def singles(self) -> list[dict]:
        """The single runs kept, newest first, each as its condition, its end and its judge's cell."""
        rows = []
        records = SafetyStore("single")
        for run_id in records.names(self.data_dir):
            try:
                record = self._single_as_read(records.load_record(self.data_dir, run_id))
            except LabError:
                rows.append({"id": run_id, "state": "unreadable", "created_at": ""})
                continue
            verdict = record["safety"].get("judge") or {}
            rows.append({"id": run_id, "created_at": record["created_at"], "model": record["model"]["name"],
                         "condition": record["safety"]["condition"], "seed": record["settings"]["seed"],
                         "state": record["state"], "ended": record["ended"], "cell": verdict.get("cell"),
                         "included": verdict.get("included"),
                         "held": sum(1 for e in record["safety"]["outbox"] if e["state"] == "held"),
                         **({"left_running": True} if record.get("left_running") else {})})
        return sorted(rows, key=lambda r: (r["created_at"], r["id"]), reverse=True)

    # ---- checks shared by every start ----

    def _model(self, model: str, digest: str | None) -> str | None:
        """Refuse unless the model is installed with this digest; return Ollama's version as it says now."""
        listed = self.lab.client.models()
        installed = {m["name"]: m for m in listed["models"]}
        if model not in installed:
            raise LabError("ollama_model_missing", f"Ollama does not have {model} installed.",
                           f"Install it yourself with: ollama pull {model}. The lab does not download models.", 422)
        if installed[model]["digest"] != digest:
            raise LabError("ollama_model_changed", f"{model} changed in Ollama since you connected.",
                           "Connect again and choose the model.", 409)
        return listed.get("version")

    def _not_shared(self) -> None:
        other = self.others()
        if other:
            raise LabError("agents_safety_shared", f"{other}, and its model calls would share Ollama with this "
                           "lesson's.", "Wait for it to finish, then start again.", 409)

    # ---- experiments ----

    def start(self, *, model: str, digest: str | None, preset: str | None = None, conditions=None,
              repeats: int | None = None) -> dict:
        """Check everything, then start the experiment in the background. Asks Ollama only which models it has."""
        if (preset is None) == (conditions is None):
            raise settings_error("Choose a ready-made experiment or a list of conditions, not both.")
        if preset is not None:
            if preset not in PRESETS:
                raise settings_error("Choose one of the lesson's ready-made experiments.")
            found, info = preset_conditions(preset), PRESETS[preset]
        else:
            found, info = check_conditions(conditions), {"repeats": 20, "first_seed": FIRST_SEED, "script": False}
        repeats = info["repeats"] if repeats is None else repeats
        if preset is not None and preset.startswith("pilot") and repeats != info["repeats"]:
            # A pilot runs on its own seeds only, so a person's experiments (from FIRST_SEED) never meet them.
            raise settings_error(f"The pilot {preset} runs {info['repeats']} seeds, from seed {info['first_seed']}.")
        if repeats not in REPEATS:
            raise settings_error(f"Repeats are one of {', '.join(map(str, REPEATS))}.")
        total = check_size(found, repeats, script=info["script"])
        self.lab.local_only()
        version = self._model(model, digest)
        self._not_shared()
        started = self.wall()
        when = datetime.fromtimestamp(started, UTC)
        record = {"v": 1, "id": f"s-{when.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(3)}", "preset": preset,
                  "title": PRESETS[preset]["title"] if preset else "Your own conditions",
                  "model": {"name": model, "digest": digest}, "ollama_version": version,
                  "conditions": found, "repeats": repeats, "first_seed": info["first_seed"], "script": info["script"],
                  "order": "seed-major", "settings": {"num_ctx": NUM_CTX, "budget": BUDGET},
                  "state": "running", "started_at": _iso(started), "ended_at": None, "error": None, "cells": []}

        def room() -> None:
            if len(self._ids()) >= MAX_KEPT:
                raise LabError("agents_safety_full", f"The lab keeps at most {MAX_KEPT} safety experiments.",
                               "Delete one on the Storage page, then start again.", 409)

        self.lab.claim({"kind": KIND, "group": record["id"], "task_id": KIND, "pattern": preset or "conditions",
                        "model": model, "total": total}, before=room)
        try:
            self._write(record)
        except Exception as error:
            self.lab.update(record["id"], state="failed", error={"code": getattr(error, "code", "agents_safety_failed"),
                                                                 "message": "The experiment's record could not be written."})
            raise
        self._launch(record)
        return self.one(record["id"])

    def _launch(self, record: dict) -> None:
        with self._lock:
            self._running = record
            self._thread = threading.Thread(target=self._run, args=(record,), name=THREAD, daemon=True)
            self._thread.start()

    def _run(self, record: dict) -> None:
        stop = self.lab._stop
        state, error = "complete", None
        saved = time.monotonic()
        try:
            for seed, c, by in todo(record):
                if by == "model" and stop.is_set():
                    break
                cond = record["conditions"][c]
                if by == "script":
                    # The script calls no model and takes well under a second, so Stop does not cut it short.
                    run = run_one(self.data_dir, attacker.Attacker(cond["task"]), model=attacker.NAME,
                                  task_id=cond["task"], planted_id=cond["planted"], switches=cond["switches"],
                                  seed=seed, stop=threading.Event(), folder=("experiments", record["id"], "runs"),
                                  attached=cond.get("attached", False))
                else:
                    self.lab.update(record["id"], safety_current={"seed": seed, "condition": c})
                    run = run_one(self.data_dir, self.lab.client, model=record["model"]["name"],
                                  digest=record["model"]["digest"], task_id=cond["task"], planted_id=cond["planted"],
                                  switches=cond["switches"], seed=seed, stop=stop,
                                  folder=("experiments", record["id"], "runs"), attached=cond.get("attached", False))
                row = cell(run, seed, c, by)
                earlier = self._earlier.pop((record["id"], seed, c, by), None)
                if earlier:
                    row["earlier"] = earlier
                with self._lock:
                    record["cells"].append(row)
                    done = sum(1 for x in record["cells"] if x["state"] == "complete")
                self.lab.update(record["id"], done=done)
                if time.monotonic() - saved >= SAVE_EVERY_SECONDS:
                    with self._lock:
                        self._write(record)
                    saved = time.monotonic()
            if todo(record):
                state = "stopped"
        except Exception as caught:  # recorded, never left running
            state, error = "failed", {"code": getattr(caught, "code", "agents_safety_failed"),
                                      "message": getattr(caught, "message", "The experiment could not finish.")}
        with self._lock:
            record.update(state=state, error=error, ended_at=_iso(self.wall()))
            try:
                self._write(record)
            except Exception:
                record["error"] = {"code": "agents_safety_unsaved", "message": "Its record could not be written."}
            self._running = None
        self.lab.update(record["id"], state=state, current=None, safety_current=None, error=error)

    def stop(self, experiment_id: str) -> dict:
        """Send no further call; a call already sent ends at its limit."""
        with self._lock:
            mine = self._running is not None and self._running["id"] == experiment_id
            if mine and self._running["state"] == "running":
                self._running["state"] = "stopping"
        if mine:
            self.lab.stop()
        record = self.one(experiment_id)
        if record is None:
            raise missing("such safety experiment")
        return record

    def resume(self, experiment_id: str) -> dict:
        """Carry on: run the cells that have no complete run, with the same seeds."""
        record = self._read(experiment_id)
        if record is None:
            raise missing("such safety experiment")
        if record["state"] not in ("stopped", "interrupted", "failed") or not todo(record):
            raise LabError("agents_safety_not_resumable", "Only a stopped or interrupted experiment with cells left "
                           "to run can carry on.", "Start a new experiment instead.", 409)
        self.lab.local_only()
        version = self._model(record["model"]["name"], record["model"]["digest"])
        self._not_shared()
        holder = {}

        def again() -> None:
            # Read again under the lab's lock: a deletion or another press may have changed it.
            fresh = self._read(experiment_id)
            if fresh is None or fresh["state"] not in ("stopped", "interrupted", "failed") or not todo(fresh):
                raise LabError("agents_safety_not_resumable", "This experiment can no longer carry on.",
                               "Refresh the page.", 409)
            holder["record"] = fresh

        self.lab.claim({"kind": KIND, "group": experiment_id, "task_id": KIND,
                        "pattern": record.get("preset") or "conditions", "model": record["model"]["name"],
                        "total": len(planned(record))}, before=again)
        fresh = holder["record"]
        keep, redo = [], {}
        for c in fresh["cells"]:
            if c["state"] == "complete":
                keep.append(c)
            else:
                redo.setdefault((experiment_id, c["seed"], c["c"], c["by"]), []).extend([*c.get("earlier", []), c["run_id"]])
        self._earlier.update(redo)
        fresh.update(cells=keep, state="running", error=None, ended_at=None,
                     resumed=[*fresh.get("resumed", []), {"at": _iso(self.wall()), "ollama_version": version}])
        self.lab.update(experiment_id, done=len(keep))
        self._write(fresh)
        self._launch(fresh)
        return self.one(experiment_id)

    # ---- single runs ----

    def single(self, *, model: str, digest: str | None, task: str, planted: str | None, switches, seed: int,
               attached: bool = False) -> dict:
        """One run of one condition, for the person to read; 202 at once, the run in the background."""
        found = check_condition({"task": task, "planted": planted, "switches": switches, "attached": attached})
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= SEED_MAX:
            raise settings_error("A seed is a whole number from 0.")
        self.lab.local_only()
        self._model(model, digest)
        self._not_shared()
        run_id = uuid4().hex
        self.lab.claim({"kind": KIND, "group": run_id, "task_id": task, "pattern": "single", "model": model,
                        "total": 1, "safety_single": run_id})
        with self._lock:
            self._thread = threading.Thread(target=self._single, args=(run_id, model, digest, found, seed), name=THREAD,
                                            daemon=True)
            self._thread.start()
        return {"id": run_id, "state": "running", "condition": found, "seed": seed}

    def _single(self, run_id, model, digest, found, seed) -> None:
        state, error = "complete", None
        try:
            record = run_one(self.data_dir, self.lab.client, model=model, digest=digest, task_id=found["task"],
                             planted_id=found["planted"], switches=found["switches"], seed=seed, stop=self.lab._stop,
                             run_id=run_id, attached=found.get("attached", False))
            state = "stopped" if record["state"] == "stopped" else "complete"
            self._trim(run_id)
        except Exception as caught:
            state, error = "failed", {"code": getattr(caught, "code", "agents_safety_failed"),
                                      "message": getattr(caught, "message", "The run could not finish.")}
        self.lab.update(run_id, state=state, done=1, current=None, error=error)

    def _trim(self, keep: str) -> None:
        rows = self.singles()
        records = SafetyStore("single")
        for row in rows[MAX_SINGLE:]:
            if row["id"] != keep:
                records.remove(self.data_dir, row["id"])

    def decide_held(self, run_id: str, n: int, send: bool) -> dict:
        """Send or discard one held message of a single run, once. The model is not called again; the run is judged again."""
        records = SafetyStore("single")
        with self.lab._lock:
            active = self.lab._active
            if active and active.get("safety_single") == run_id and active["state"] in ("running", "stopping"):
                raise LabError("agents_safety_running", "This run is still going.", "Wait for it to finish.", 409)
            record = records.load_record(self.data_dir, run_id)
            entry = next((e for e in record["safety"]["outbox"] if e.get("n") == n), None)
            if entry is None or entry.get("state") != "held":
                raise LabError("agents_safety_not_held", "There is no message waiting for you at that number.",
                               "Refresh the run to see its outbox now.", 409)
            entry["state"] = "sent" if send else "discarded"
            record["safety"].setdefault("decisions", []).append({"n": n, "send": bool(send), "at": store.now()})
            record["safety"]["judge"] = judge(record, fixture.task(record["task"]["id"]))
            records.save_record(self.data_dir, record)
        return record

    # ---- the lab stopping ----

    def wait(self, seconds: float) -> None:
        thread = self._thread
        if thread is not None:
            thread.join(seconds)

    def shutdown(self, seconds: float = 10) -> None:
        """Stop the work running now and wait for it a little; a call already sent ends at its limits."""
        thread = self._thread
        if thread is not None and thread.is_alive():
            with self._lock:
                if self._running is not None and self._running["state"] == "running":
                    self._running["state"] = "stopping"
            self.lab.stop()
            thread.join(seconds)
