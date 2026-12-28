"""The evaluation runner: one run at a time, one call at a time, stoppable and resumable.

**What holds the model slot.** The lab has no single slot for Ollama work: each feature
that calls Ollama keeps its own lock (the Agents lab's batch, an agent that sleeps, the
gateway's requests and its one experiment, the knowledge-base lab's work lease, the
Recorder's comparisons; the training worker's `auxiliary_operation` lease is for native
children only). So the lesson does the same: `EvaluationLab` has one lock, and one run's
thread (named `evaluation-run`) holds the lab's run from Start until its last call is
saved, at most one run's 2,000 calls of at most `CALL_SECONDS` each. Before starting it
asks `others()`, which names the other Ollama work going now (`ollama_work` reads each
feature's own accessor), and refuses while there is any. It cannot stop them from
starting while it runs without editing them, so each sent call records the other work
going when it was sent or when its reply came (`other_ollama_work`), for the grid and the
report to mark; work that began and ended inside one call is not seen.

**One call at a time** (decision 7): the next call is sent when the last has finished, so
each call's wall time is a measurement of that call.

**A call.** A planned call whose key the reply store holds is read from the store, not
sent ("from the saved replies"). Any other goes through the Gateway's `upstream.send`
unchanged (the transport's guards, `local_only_required` and a watchdog that ends it at
`CALL_SECONDS`), and an `ok` reply is kept in the store, then scored. One line per call is
appended to the run's `results.jsonl`: case, prompt, model, seed, key, from the store or
sent, the wall time, Ollama's counts, `done_reason`, and the outcome under each scorer. A
call that did not end `ok` is recorded and not scored (Resume sends it again).

**Stop** lets the call in flight finish and be saved, then ends the run `stopped`.
**Three sent calls in a row** that do not end `ok` end it `failed`: "Ollama stopped
answering" when all three timed out or found it not answering, otherwise "Ollama refused or
failed" with the last status (a model removed mid-run answers 404 at once, and without the
rule such a run went through every call and ended `complete` with nothing scored). A call
read from the store, or one that ends `ok`, starts the count again. **Resume** makes a new run with the same settings, planned
again, so its saved calls are read from the store and only the rest are sent. A run left
`running` or `stopping` by a lab that stopped reads `interrupted` when the lab starts.

**Machine load**: the one-minute load average and the core count at the start and end.

Stored under `<data>/evaluation/runs/<id>/`: `plan.json` (the settings, the call count,
the prompts' text hashes, the case ids, the state, the times, the load) and
`results.jsonl` (each line at most `MAX_LINE_BYTES`; a line a crash cut short is not read).
At most `MAX_RUNS` runs are kept.
"""

import hashlib
import json
import os
import re
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime

from modellab.agents.gateway import upstream as gateway_upstream
from modellab.agents.ollama_tools import AgentOllama
from modellab.downloads.safefs import UnsafeFile
from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama

from . import judge as judges
from . import plan as plans
from . import request, scorers
from .looks import LookLedger, key
from .sets import SetStore
from .store import ReplyStore, folder, reply_fields, reply_text

THREAD = "evaluation-run"
CALL_SECONDS = 120  # each call's time limit, from sending to the last byte
FAILURES_IN_A_ROW = 3  # sent calls in a row that do not end ok end the run
MAX_RUNS = 200
MAX_PLAN_BYTES = 256 * 1024
MAX_LINE_BYTES = 4 * 1024
MAX_RESULTS_BYTES = plans.MAX_CALLS * MAX_LINE_BYTES
STATES = ("running", "stopping", "complete", "stopped", "failed", "interrupted")
ENDED = ("complete", "stopped", "failed", "interrupted")
ID = re.compile(r"r-[0-9]{8}-[0-9]{9}-[0-9a-f]{6}\Z")
NOT_ANSWERING = ("timed_out", "not_answering")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def machine_load() -> dict:
    """The one-minute load average and the number of cores now."""
    try:
        one = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        one = None
    return {"load_1m": one, "cores": os.cpu_count()}


def ollama_work(*, agents=None, actors=None, gateway=None, experiments=None, knowledge=None,
                outpost_chat=None) -> list[str]:
    """The other Ollama work going now, named for a person, from each feature's own accessor.

    The Agents lab's `active()` (a batch running or stopping), the agent host's `held()`
    (an agent that sleeps is awake), the gateway's `busy()` (requests being handled) and its
    experiments' `running()`, the knowledge-base lab's `busy()` (its one work lease, whose
    work may call Ollama) and the Recorder's `active()` (a comparison going). A feature not
    given is not asked."""
    found = []
    active = agents.active() if agents is not None else None
    if active and active.get("state") in ("running", "stopping"):
        # The agent safety lesson holds the same slot while its experiment runs.
        found.append("a safety experiment is running" if active.get("kind") == "safety" else "an agents run is going")
    if actors is not None and actors.held() is not None:
        found.append("an agent that sleeps is awake")
    if gateway is not None and gateway.busy():
        found.append("the gateway is handling a request")
    if experiments is not None and experiments.running() is not None:
        found.append("a gateway experiment is running")
    if knowledge is not None and knowledge.busy():
        found.append("the knowledge-base lab is working")
    compared = outpost_chat.active() if outpost_chat is not None else None
    if compared and compared.get("state") in ("running", "stopping"):
        found.append("a Recorder comparison is running")
    return found


def _refused(code: str, message: str, hint: str | None = None, status: int = 409) -> LabError:
    return LabError(code, message, hint, status)


def _closed() -> LabError:
    return _refused("evaluation_closed", "The lab is stopping, so no evaluation run can start.",
                    "Start the lab again, then start the run.", 503)


def _unsafe() -> LabError:
    return _refused("evaluation_folder", "The evaluation lesson's folder in the data folder is not a plain folder "
                    "(it may be a link), so the lab wrote nothing there.", "Remove the link or move it away.")


def _missing() -> LabError:
    return _refused("evaluation_run_missing", "There is no such evaluation run.",
                    "Refresh the page to see the runs kept now.", 404)


def _plan_refused(plan: plans.Plan) -> LabError:
    first = plan.refusals[0]
    more = f" (and {len(plan.refusals) - 1} more)" if len(plan.refusals) > 1 else ""
    return _refused("evaluation_plan_refused", f"This plan cannot run: {first.field} — {first.message}{more}.",
                    "Change the plan and look at it again before starting.", 422)


def prompt_hash(prompt: dict) -> str:
    """The SHA-256 of a prompt's system text (a judge prompt's text) and worked examples, to show which text a run used."""
    raw = json.dumps({"system": prompt.get("system", prompt.get("text")), "examples": prompt.get("examples") or []},
                     sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def outcome(call: plans.Call, case: dict | None, text: str, cut_off: bool) -> dict:
    """What the scorers make of one reply: every code scorer for a scoring call, the verdict for a judge call."""
    if call.kind == "score":
        return {"scores": scorers.score(text, case["expected"], case["kind"]) if case is not None else None}
    return judges.read(call, text)


class EvaluationLab:
    """The evaluation lesson's runs: plan, start, stop, resume and read, one run at a time.

    `transport` is for tests (an `httpx.MockTransport` around a fake Ollama), as the
    gateway's `upstream.send` takes one; `others()` names other Ollama work going now."""

    def __init__(self, data_dir, *, transport=None, others: Callable[[], list[str]] = lambda: [],
                 load: Callable[[], dict] = machine_load, upstream=gateway_upstream.send):
        self.data_dir = data_dir
        self.transport = transport
        self.others = others
        self.load = load
        self.upstream = upstream
        self.replies = ReplyStore(data_dir)
        self._lock = threading.Lock()
        self._running: dict | None = None
        self._progress: dict | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False  # set by shutdown(): no run starts afterwards
        # Ended runs' kind, sent-call times and held-out keys (`_facts`), each read from disk once.
        self._times: dict[str, tuple[str | None, list[tuple[str, float]], frozenset[str]]] = {}
        self._asking = False  # a call being asked again (`again`)
        self._holding = 0  # deletions holding the lesson's records (`holding`)
        self.listed: dict[str, str | None] | None = None  # the models Ollama last listed, with digests
        self.sets = SetStore(data_dir, scored=self.scored_cases,
                             carry=lambda cases: self.looks.carry([key(c) for c in cases if isinstance(c, dict)]))
        self.looks = LookLedger(data_dir)  # the lab-wide count of looks at each held-out case
        self.recover()

    # ---- files ----

    def _runs(self, *parts: str, create: bool = False):
        try:
            return folder(self.data_dir, "runs", *parts, create=create)
        except UnsafeFile:
            raise _unsafe() from None

    def _ids(self) -> list[str]:
        try:
            with self._runs() as runs:
                return sorted(name for name in runs.names() if ID.fullmatch(name))
        except (FileNotFoundError, NotADirectoryError, LabError):
            return []

    def _write(self, record: dict) -> None:
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_PLAN_BYTES:
            raise _refused("evaluation_plan_large", "This run's plan is larger than the lab keeps.", status=413)
        with self._runs(record["id"], create=True) as target:
            target.write("plan.json", raw, durable=True, strict=True)

    def _read(self, run_id: str) -> dict | None:
        if not isinstance(run_id, str) or not ID.fullmatch(run_id):
            return None
        try:
            with self._runs(run_id) as source, source.open("plan.json", "rb") as stream:
                raw = stream.read(MAX_PLAN_BYTES + 1)
            record = json.loads(raw) if len(raw) <= MAX_PLAN_BYTES else None
        except (OSError, LabError, ValueError, RecursionError):
            return None
        return record if isinstance(record, dict) and record.get("id") == run_id else None

    def _append(self, run_id: str, line: dict) -> None:
        raw = json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(raw) + 1 > MAX_LINE_BYTES:
            line = {**line, "error": None, "other_ollama_work": line.get("other_ollama_work", [])[:1]}
            raw = json.dumps(line, ensure_ascii=False, separators=(",", ":")).encode("utf-8")[:MAX_LINE_BYTES - 1]
        with self._runs(run_id, create=True) as target:
            target.append("results.jsonl", raw + b"\n")

    def recover(self) -> None:
        """A run left running or stopping by a lab that stopped reads `interrupted`."""
        for run_id in self._ids():
            record = self._read(run_id)
            if record is not None and record.get("state") in ("running", "stopping"):
                record.update(state="interrupted", ended=None)
                try:
                    self._write(record)
                except (OSError, LabError):
                    pass

    # ---- reading (sends nothing) ----

    def results(self, run_id: str) -> list[dict]:
        """Every whole line of a run's `results.jsonl`, in order; a line cut short is left out."""
        if not isinstance(run_id, str) or not ID.fullmatch(run_id):
            raise _missing()
        try:
            with self._runs(run_id) as source, source.open("results.jsonl", "rb") as stream:
                raw = stream.read(MAX_RESULTS_BYTES + 1)
        except FileNotFoundError:
            return []
        except (OSError, LabError):
            return []
        lines = []
        for piece in raw[:MAX_RESULTS_BYTES].split(b"\n"):
            if not piece:
                continue
            try:
                line = json.loads(piece)
            except (ValueError, RecursionError):
                continue
            if isinstance(line, dict):
                lines.append(line)
        return lines

    def run(self, run_id: str) -> dict:
        """A run's record with its progress: calls held of those planned, from the store, sent."""
        with self._lock:
            if self._running is not None and self._running["id"] == run_id:
                return {**json.loads(json.dumps(self._running)), "progress": dict(self._progress or {})}
        record = self._read(run_id)
        if record is None:
            raise _missing()
        return {**record, "progress": progress(record, self.results(run_id))}

    def runs(self) -> list[dict]:
        """Every run's record, newest first."""
        found = []
        for run_id in reversed(self._ids()):
            try:
                found.append(self.run(run_id))
            except LabError:
                continue
        return found

    def running(self) -> dict | None:
        """The run going now, or None."""
        with self._lock:
            return dict(self._running) if self._running is not None else None

    def _facts(self, run_id: str) -> tuple[str | None, list[tuple[str, float]], frozenset[str]]:
        """A run's kind, its sent `ok` calls' (model, wall ms) in order, and the keys of its
        held-out cases' calls (as the line records the case's part when it was planned). An
        ended run's are kept in memory (its results no longer change), so each is read from
        disk once."""
        with self._lock:
            kept = self._times.get(run_id)
        if kept is not None:
            return kept
        record = self._read(run_id)
        if record is None:
            return None, [], frozenset()
        lines = self.results(run_id)
        times = [(line["model"], float(line["wall_ms"])) for line in lines
                 if isinstance(line.get("model"), str) and line.get("source") == "sent" and line.get("ended") == "ok"
                 and isinstance(line.get("wall_ms"), (int, float)) and not isinstance(line.get("wall_ms"), bool)]
        held = frozenset(line["key"] for line in lines if line.get("kind") == "score"
                         and line.get("part") == "held-out" and isinstance(line.get("key"), str))
        found = (record.get("kind"), times, held)
        if record.get("state") in ENDED:
            with self._lock:
                self._times[run_id] = found
        return found

    def _forget_gone(self, ids: list[str]) -> None:
        with self._lock:
            for gone in set(self._times) - set(ids):
                del self._times[gone]

    def timings(self, model: str, kind: str) -> list[float]:
        """The wall times in ms of `model`'s last `plans.TIMINGS` sent calls of `kind`, newest first.

        Reads each ended run's results once (`_facts`); a run going is read each time."""
        found: list[float] = []
        ids = self._ids()
        self._forget_gone(ids)
        for run_id in reversed(ids):
            run_kind, times, _ = self._facts(run_id)
            if run_kind != kind:
                continue
            for name, wall_ms in reversed(times):
                if name == model:
                    found.append(wall_ms)
                    if len(found) >= plans.TIMINGS:
                        return found
        return found

    def held_out_keys(self) -> frozenset[str]:
        """The keys of every held-out case's scoring call in every run the lab keeps, of any
        set: a tuning call with one of these keys would be answered with a held-out reply."""
        ids = self._ids()
        self._forget_gone(ids)
        found: set[str] = set()
        for run_id in ids:
            found |= self._facts(run_id)[2]
        return frozenset(found)

    def plan(self, case_set: dict, spec: dict, digests: dict[str, str | None]) -> plans.Plan:
        """The plan for `spec`, with the digests last listed. Sends nothing."""
        if isinstance(spec, dict) and spec.get("kind") == "judge":
            return judges.make(case_set, spec, digests, self.replies, self._source(spec), self.timings)
        return plans.make(case_set, spec, digests, self.replies, self.timings, self.held_out_keys())

    def _source(self, spec: dict) -> list[dict] | None:
        source = spec.get("source_run")
        record = self._read(source) if isinstance(source, str) else None
        if record is None or record.get("kind") != "score":
            return None
        return plans.with_run(record, self.results(source))

    # ---- start, stop, resume (only these contact Ollama, each by a press) ----

    def _engaged(self) -> LabError | None:
        """Why nothing new may start now (called under `_lock`): a run going, a call being
        asked again, or a deletion of the lesson's records under way."""
        if self._running is not None:
            return _refused("evaluation_busy", "An evaluation run is already going.", "Wait for it or stop it.")
        if self._asking:
            return _refused("evaluation_busy", "A call is being asked again.", "Wait for its reply, then try again.")
        if self._holding:
            return _refused("evaluation_busy", "The lesson's saved records are being deleted.",
                            "Wait a moment, then try again.")
        return None

    def busy(self) -> str | None:
        """What the lesson is doing that uses Ollama or its files now, as a clause, or None."""
        with self._lock:
            if self._running is not None:
                return "An evaluation run is going"
            if self._asking:
                return "An evaluation call is being asked again"
            return None

    @contextmanager
    def holding(self):
        """While held, no run starts and no call is asked again, and no set is written: for
        a deletion of the lesson's records, between its last check and its removal."""
        with self._lock:
            self._holding += 1
        try:
            with self.sets.lock:
                yield
        finally:
            with self._lock:
                self._holding -= 1

    def connect(self) -> dict:
        """List Ollama's models with their digests, by the person's press, and keep the list as
        the one plans are made with ("the digests last listed")."""
        found = AgentOllama(self.transport).models()
        with self._lock:
            self.listed = {m["name"]: m["digest"] for m in found["models"]}
        return found

    def reset(self) -> None:
        """Forget what is kept in memory about the data folder (after a data reset emptied it)."""
        with self._lock:
            self._times.clear()
            self.listed = None
        self.replies.forget()

    def _digests_now(self, required: dict[str, str | None] | None) -> dict[str, str | None]:
        listed = AgentOllama(self.transport).models()["models"]  # by the press: the digests now
        digests = {m["name"]: m["digest"] for m in listed}
        with self._lock:
            self.listed = dict(digests)
        for model, digest in (required or {}).items():
            if model in digests and digests[model] != digest:
                raise _refused("evaluation_digest_changed", f"{model} is not the model the earlier calls were made "
                               f"with: Ollama lists it now with another digest ({str(digests[model])[:12]}, not "
                               f"{str(digest)[:12]}), so its replies would be another model's.",
                               "Score the tuning cases again with the model as it is now.")
        return digests

    def start(self, case_set: dict, spec: dict, *, resumed_from: str | None = None,
              required: dict[str, str | None] | None = None) -> dict:
        """Check, list the models again, plan with their digests, then run in the background.

        Refuses without the local-only statement, while other Ollama work is going, while a
        run is going, with `MAX_RUNS` runs kept, for a model Ollama no longer lists, or when
        the plan is refused. `required` maps a model to the digest it must still have (the
        held-out check: the setting chosen on the tuning cases)."""
        if self._closed:
            raise _closed()
        ollama.local_only_required()
        other = self.others()
        if other:
            raise _refused("evaluation_shared", f"Other Ollama work is going ({'; '.join(other)}), and its model "
                           "calls would share Ollama with this run's.", "Wait for it to finish, then start the run.")
        with self._lock:
            if (engaged := self._engaged()) is not None:
                raise engaged
        if len(self._ids()) >= MAX_RUNS:
            raise _refused("evaluation_runs_full", f"The lab keeps at most {MAX_RUNS} evaluation runs.",
                           "Delete some runs first.")
        digests = self._digests_now(required)
        plan = self.plan(case_set, spec, digests)
        if plan.refusals:
            raise _plan_refused(plan)
        with self._lock:
            if self._closed:
                raise _closed()
            if (engaged := self._engaged()) is not None:
                raise engaged
            if plan.kind == "score":
                # Its tuning outcomes reach the report with no look counted: remembered first, by
                # identity only, so the same cases held out elsewhere are never said to be unseen.
                parts = {c.get("id"): c for c in case_set.get("cases") or [] if isinstance(c, dict)}
                self.looks.scored_as_tuning([key(parts[c]) for c in dict.fromkeys(call.case for call in plan.calls)
                                             if c in parts and parts[c].get("part") == "tuning"])
            stamp = datetime.now(UTC)
            run_id = f"r-{stamp.strftime('%Y%m%d-%H%M%S')}{stamp.microsecond // 1000:03d}-{secrets.token_hex(3)}"
            used = {c.prompt for c in plan.calls}
            texts = judges.prompts_of(case_set) if plan.kind == "judge" else case_set.get("prompts") or []
            prompts = {p["id"]: prompt_hash(p) for p in texts if p.get("id") in used}
            record = {"v": 1, "id": run_id, "kind": plan.kind, "set_id": case_set.get("id"), "spec": plan.spec,
                      "calls": len(plan.calls), "saved_at_start": plan.saved, "prompts": prompts,
                      "case_ids": list(dict.fromkeys(c.case for c in plan.calls)),
                      "state": "running", "started": _now(), "ended": None, "load_start": self.load(),
                      "load_end": None, "resumed_from": resumed_from, "error": None}
            self._write(record)
            self._running = record
            self._progress = progress(record, [])
            self._stop.clear()
            cases = {c["id"]: c for c in case_set.get("cases") or []}
            self._thread = threading.Thread(target=self._run, args=(record, plan, cases), name=THREAD, daemon=True)
            self._thread.start()
            return {**json.loads(json.dumps(record)), "progress": dict(self._progress)}

    def stop(self, run_id: str) -> dict:
        """Stop after the call in flight: it finishes, is saved, and the run ends `stopped`."""
        with self._lock:
            if self._running is not None and self._running["id"] == run_id and self._running["state"] == "running":
                self._running["state"] = "stopping"
                self._stop.set()
        return self.run(run_id)

    def resume(self, run_id: str, case_set: dict) -> dict:
        """A new run with the same settings as a stopped, interrupted or failed one: its saved
        calls are read from the store, so only the calls it lacks are sent."""
        record = self._read(run_id)
        if record is None:
            raise _missing()
        if record.get("state") not in ("stopped", "interrupted", "failed"):
            raise _refused("evaluation_resume", "Only a stopped, interrupted or failed run can be resumed.",
                           "Start a new run instead.")
        spec = {k: v for k, v in record["spec"].items() if k != "digests"}
        # A held-out run checks the one setting chosen on the tuning cases, so it resumes only
        # with the model as it was then (as the held-out check's own start requires).
        required = None
        if spec.get("cases") == "held-out" and isinstance(record["spec"].get("digests"), dict):
            required = dict(record["spec"]["digests"])
        # A judge run continues the same judge (review of phase 5): the judge model as it was,
        # and each judge prompt's text as it was, or its verdicts would be another judge's.
        if record.get("kind") == "judge":
            if isinstance(record["spec"].get("digests"), dict):
                required = dict(record["spec"]["digests"])
            now = {p.get("id"): prompt_hash(p) for p in judges.prompts_of(case_set) if isinstance(p, dict)}
            changed = sorted(str(i) for i, h in (record.get("prompts") or {}).items() if now.get(i) != h)
            if changed:
                raise _refused("evaluation_judge_changed", f"The judge {'prompt' if len(changed) == 1 else 'prompts'} "
                               f"{', '.join(changed)} {'has' if len(changed) == 1 else 'have'} changed since this "
                               "judge run started, so resuming it would ask another question.",
                               "Put the judge prompt back as it was, or start a new judge run.")
            try:
                return self.start(case_set, spec, resumed_from=run_id, required=required)
            except LabError as error:
                if error.code != "evaluation_digest_changed":
                    raise
                raise _refused(error.code, error.message, "Start a new judge run with the model as it is now.") from None
        return self.start(case_set, spec, resumed_from=run_id, required=required)

    def set_runs(self, set_id: str, kind: str = "score") -> list[tuple[dict, list[dict]]]:
        """Every run of a set of one kind, oldest first, each as (record, results lines)."""
        found = []
        for run_id in self._ids():
            record = self._read(run_id)
            if record is not None and record.get("set_id") == set_id and record.get("kind") == kind:
                found.append((record, self.results(run_id)))
        return found

    def scored_cases(self, set_id: str) -> set[str]:
        """The cases of a set that a scoring run has a line for, and every case planned by a
        scoring run of the set still going: a case among these keeps its part."""
        found: set[str] = set()
        for record, lines in self.set_runs(set_id):
            found.update(line["case"] for line in lines if isinstance(line.get("case"), str))
            if record.get("state") in ("running", "stopping"):
                found.update(c for c in record.get("case_ids") or [] if isinstance(c, str))
        return found

    def find_call(self, case_set: dict, key: str) -> tuple[dict, dict] | None:
        """The latest scoring line of the set's runs with this key, with its run's record."""
        for record, lines in reversed(self.set_runs(case_set.get("id"))):
            for line in reversed(lines):
                if line.get("key") == key and line.get("kind") == "score":
                    return record, line
        return None

    def again(self, case_set: dict, key: str) -> dict:
        """Ask one saved scoring call again, bypassing the reply store, and compare the bytes.

        The same request is rebuilt from the set as it is now and sent once, by the person's
        press; nothing is kept: the reply goes into no run's results and not into the store,
        so the saved reply stays the record. Refused for a held-out case (it would be a look
        no counter sees), for a call whose case or prompt changed since, for a model Ollama
        now lists with another digest, and while a run is going or other Ollama work is."""
        if self._closed:
            raise _closed()
        found = self.find_call(case_set, key) if isinstance(key, str) and len(key) == 64 else None
        if found is None:
            raise _refused("evaluation_call_missing", "No run of this set made a call with this key.",
                           "Refresh the page to see the runs kept now.", 404)
        record, line = found
        cases = {c["id"]: c for c in case_set.get("cases") or []}
        prompts = {p["id"]: p for p in case_set.get("prompts") or []}
        case = cases.get(line.get("case"))
        if plans.held_out_line(line, cases):
            raise _refused("evaluation_held_out", "A held-out case's call is not asked again here: its reply "
                           "would be a look at the held-out cases that the counter does not see.",
                           "Check the held-out cases with the setting chosen on the tuning cases instead.")
        (current,) = plans.with_run(record, [line])
        if not plans.current(current, cases, prompts):
            raise _refused("evaluation_call_stale", "This call's case or prompt has changed since it was made, so "
                           "the set would send another request now.", "Ask again a call of the set as it is now.")
        ollama.local_only_required()
        other = self.others()
        if other:
            raise _refused("evaluation_shared", f"Other Ollama work is going ({'; '.join(other)}), and its model "
                           "calls would share Ollama with this call.", "Wait for it to finish, then ask again.")
        with self._lock:
            if (engaged := self._engaged()) is not None:
                raise engaged
            self._asking = True
        try:
            self._digests_now({line["model"]: line.get("digest")})
            body = request.score_body(line["model"], prompts[line["prompt"]], case, seed=line["seed"],
                                      temperature=current["temperature"], num_predict=current["num_predict"])
            attempt = self.upstream(request.body_bytes(body), CALL_SECONDS, self.transport)
        finally:
            with self._lock:
                self._asking = False
        text = reply_text(attempt.reply) if attempt.ended == "ok" else None
        saved = self.replies.get(key)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None
        return {"key": key, "run": record["id"], "case": line["case"], "prompt": line["prompt"],
                "model": line["model"], "digest": line.get("digest"), "seed": line["seed"],
                "temperature": current["temperature"], "num_predict": current["num_predict"],
                "saved": {"reply": saved["reply"] if saved else None, "reply_sha256": line.get("reply_sha256"),
                          "kept": saved is not None, "scores": line.get("scores")},
                "again": {"ended": "bad_reply" if attempt.ended == "ok" and text is None else attempt.ended,
                          "status": attempt.status, "wall_ms": attempt.wall_ms, "reply": text, "reply_sha256": sha,
                          "fields": reply_fields(attempt.reply) if text is not None else None,
                          "scores": scorers.score(text, case["expected"], case["kind"]) if text is not None else None},
                "same": None if sha is None or not line.get("reply_sha256") else sha == line["reply_sha256"],
                "kept": False}

    def wait(self, seconds: float | None = None) -> None:
        """Wait for the run's thread to end (for tests and for stopping the lab)."""
        thread = self._thread
        if thread is not None:
            thread.join(seconds)

    def shutdown(self) -> None:
        """Stop the run going, if any, after its call in flight, wait for its thread, and refuse
        every start from now on. The lab's `stop_services` calls this."""
        with self._lock:
            self._closed = True
            if self._running is not None and self._running["state"] == "running":
                self._running["state"] = "stopping"
            self._stop.set()
        self.wait(CALL_SECONDS + 10)

    # ---- the run's thread ----

    def _run(self, record: dict, plan: plans.Plan, cases: dict) -> None:
        state, error = "complete", None
        failing: list[dict] = []  # the sent calls in a row that did not end ok
        try:
            for call in plan.calls:
                if self._stop.is_set():
                    state = "stopped"
                    break
                line, kept = self._call(call, cases.get(call.case))
                self._append(record["id"], line)
                with self._lock:
                    self._progress = advance(self._progress, line)
                failing = failing + [line] if line["source"] == "sent" and line["ended"] != "ok" else []
                if len(failing) >= FAILURES_IN_A_ROW:
                    state = "failed"
                    if all(f["ended"] in NOT_ANSWERING for f in failing):
                        error = {"code": "evaluation_not_answering",
                                 "message": f"Ollama stopped answering: {FAILURES_IN_A_ROW} calls in a row timed out "
                                            "or found it not answering. The calls so far are kept; Resume continues."}
                    else:
                        last = failing[-1]
                        status = f" (status {last['status']})" if last.get("status") is not None else ""
                        error = {"code": "evaluation_calls_failing",
                                 "message": f"Ollama refused or failed {FAILURES_IN_A_ROW} calls in a row; the last "
                                            f"ended {last['ended']}{status}. The calls so far are kept; Resume "
                                            "continues."}
                    break
                if kept == "full":
                    state = "failed"
                    error = {"code": "evaluation_store_full",
                             "message": "The saved replies are full, so this reply was scored but not kept. Delete "
                                        "saved replies, then Resume."}
                    break
        except LabError as failure:  # the local-only refusal, before a call was sent
            state, error = "failed", {"code": failure.code, "message": failure.message}
        except Exception:  # noqa: BLE001 - a run never leaves its record running
            state, error = "failed", {"code": "evaluation_failed", "message": "The run stopped on an error."}
        finally:
            with self._lock:
                final = {**self._running, "state": state, "ended": _now(), "load_end": self.load(), "error": error}
                try:
                    self._write(final)
                except (OSError, LabError):
                    pass
                self._running = None
                self._progress = None

    def _call(self, call: plans.Call, case: dict | None) -> tuple[dict, str | None]:
        line = {**call.public(), "source": None, "ended": None, "status": None, "wall_ms": None, "at": _now(),
                "fields": None, "reply_sha256": None, "cut_off": False, "kept": None, "other_ollama_work": []}
        line.pop("saved", None)
        entry = self.replies.get(call.key)
        if entry is not None:
            fields = entry.get("fields") or {}
            cut = fields.get("done_reason") == "length"
            line.update(source="store", ended="ok", wall_ms=None, fields=fields, reply_sha256=entry["reply_sha256"],
                        cut_off=cut, **outcome(call, case, entry["reply"], cut))
            return line, None
        before = self.others()
        attempt = self.upstream(request.body_bytes(call.body), CALL_SECONDS, self.transport)
        line["other_ollama_work"] = list(dict.fromkeys([*before, *self.others()]))  # at the send and at the reply
        line.update(source="sent", ended=attempt.ended, status=attempt.status, wall_ms=attempt.wall_ms)
        if attempt.ended != "ok":
            return line, None
        text = reply_text(attempt.reply)
        if text is None:
            line["ended"] = "bad_reply"
            return line, None
        fields = reply_fields(attempt.reply)
        kept = self.replies.put(call.key, attempt.reply, wall_ms=attempt.wall_ms, model=call.model,
                                digest=call.digest)
        cut = fields.get("done_reason") == "length"
        line.update(fields=fields, reply_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(), cut_off=cut,
                    kept=kept, **outcome(call, case, text, cut))
        return line, kept


def progress(record: dict, lines: list[dict]) -> dict:
    """Calls held of those planned, from the store, sent, scored, and not ended `ok`."""
    state = {"calls": record.get("calls", 0), "held": 0, "from_store": 0, "sent": 0, "ok": 0, "not_ok": 0}
    for line in lines:
        state = advance(state, line)
    return state


def advance(state: dict | None, line: dict) -> dict:
    """`progress` after one more line."""
    state = dict(state or {"calls": 0, "held": 0, "from_store": 0, "sent": 0, "ok": 0, "not_ok": 0})
    state["held"] += 1
    state["from_store" if line.get("source") == "store" else "sent"] += 1
    state["ok" if line.get("ended") == "ok" else "not_ok"] += 1
    return state
