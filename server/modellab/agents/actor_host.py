"""An agent that sleeps: the lab's server side. Creates actors, reads their state, takes
messages and timers into the mailbox, and starts each wake as its own process.

**One wake at a time across the agents lab.** A wake takes the agents lab's lock and sets
its ``_active`` (kind ``actor``) as a resume does, so the lab's busy refusal, its Stop,
the run deletion lock and the data reset (the thread is named ``agents-actor``) all
apply. The process holds the actor's ``.lock`` (``actor_state.take_lock``) for its whole
life, so a process left by a lab that was killed and a new wake can never run together.

**Asleep holds nothing.** Between wakes this object keeps no state of any actor: every
answer is read from the files. While a wake runs it keeps only the process's id, the
wake's number and its stop event.

**Connecting out.** Only ``wake`` (pressed as Send and wake, Deliver due timers or Wake
to carry on) contacts Ollama: it asks Ollama which models are installed, then starts the
process, which sends the chats. Creating, reading, leaving a message and discarding a
turn send nothing; starting the lab fires no timer.

**Who writes what.** The server writes ``actor_state.SERVER_FILES``; the wake's process
writes the wake files and its turn runs. The server changes a wake file or a turn run
only while it holds the actor's lock itself, with no wake running: to discard an
unfinished turn, to mark a turn's run ``interrupted`` once the process that ran it is
gone, and to close a wake a stopped lab left open.
"""

import json
import logging
import os
import signal
import struct
import threading
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from modellab import child_exchange
from modellab.downloads.safefs import UnsafeFile
from modellab.errors import LabError
from modellab.knowledge import ollama_transport

from . import actor_journal, actor_state, actor_turn, actor_worker, store
from .ollama_tools import local_only

WORKER = "modellab.agents.actor_worker"
WAKE_SECONDS = 900
# The process's start (Python and the lab's agents code importing) has its own limit, as
# for the model debugger (lab-016): a start on a loaded machine is not taken from the
# wake's 15 minutes, and a process that never starts is still stopped.
STARTUP_SECONDS = 120
MAX_REPLY = 64 * 1024
OUTCOMES = ("slept", "crashed", "stopped", "locked", "orphaned", "failed", "ended_with_lab")
TRIGGERS = ("message", "timer", "wake")
SHOWN_MESSAGES = 64
SHOWN_TURNS = 64
_log = logging.getLogger(__name__)


class _Stopped(Exception):
    pass


class _Failure(Exception):
    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def _iso(value: datetime) -> str:
    return value.isoformat(timespec="milliseconds")


def _seconds(start: str, end: str) -> float:
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


class ActorHost:
    """Actors' folders, their mailboxes and timers, and one wake process at a time."""

    def __init__(self, data_dir, lab, *, now=lambda: datetime.now(UTC), program=None, env=None):
        self.data_dir = Path(data_dir)
        self.lab = lab
        self.now = now
        self.program = list(program) if program is not None else child_exchange.module_program(WORKER)
        self.env = env
        # The running wake ({"name", "pid", "started_at", "wake", "stop", "thread"}), guarded by
        # the agents lab's lock. None while every actor is asleep.
        self._held: dict | None = None
        # Serialises the server's own writes (mailbox numbers, deliveries, wakes) between requests.
        self._files = threading.Lock()

    # ---- reading ----

    def held(self) -> dict | None:
        with self.lab._lock:
            return self._public_held()

    def _public_held(self) -> dict | None:
        held = self._held
        return {k: held[k] for k in ("name", "pid", "started_at", "wake")} if held else None

    def actors(self) -> list[dict]:
        out = []
        for name in actor_state.names(self.data_dir):
            try:
                view = self.state(name)
            except LabError as error:
                out.append({"name": name, "state": "damaged", "error": {"code": error.code, "message": error.message}})
                continue
            out.append({"name": name, "model": (view["actor"] or {}).get("model"), "created_at": (view["actor"] or {}).get("created_at"),
                        "state": view["state"], "held": view["held"], "pending": len(view["pending"]),
                        "due": sum(1 for t in view["timers"] if t["status"] == "due"), "damaged": view["damaged"]})
        return out

    def _read(self, name: str, file: str, damaged: list[str]):
        try:
            return actor_state.read(self.data_dir, name, file)
        except actor_state.StateDamaged:
            if file not in damaged:
                damaged.append(file)
            return actor_state.EMPTY.get(file, list)() if file != "actor.json" else None

    def _files_listed(self, name: str, damaged: list[str], open_run: str | None) -> list[dict]:
        out = []
        with actor_state.actor_folder(self.data_dir, name) as folder:
            for file in actor_state.FILES:
                out.append(self._file_row(folder, file, file, damaged, actor_state.MAX_BYTES[file]))
        try:
            mailbox = actor_state.actor_folder(self.data_dir, name, actor_state.MAILBOX)
        except LabError:
            mailbox = None
        if mailbox is not None:
            with mailbox:
                for file in sorted(f for f in mailbox.names() if not f.startswith("."))[-SHOWN_MESSAGES:]:
                    out.append(self._file_row(mailbox, file, f"{actor_state.MAILBOX}/{file}", damaged,
                                              actor_state.MAX_BYTES[actor_state.MAILBOX]))
        if open_run is not None:
            try:
                with store.folder(self.data_dir, "runs", store.check_id(open_run)) as folder:
                    row = self._file_row(folder, actor_journal.JOURNAL, actor_journal.JOURNAL, [],
                                         actor_journal.MAX_JOURNAL_BYTES)
                if row["bytes"] is not None:
                    out.append({**row, "path": f"agents/runs/{open_run}/{actor_journal.JOURNAL}", "file": "journal"})
            except (FileNotFoundError, LabError):
                pass
        return out

    @staticmethod
    def _file_row(folder, file: str, shown: str, damaged: list[str], bound: int) -> dict:
        try:
            size = folder.size(file)
        except UnsafeFile:  # a link or not a plain file: shown damaged, never followed
            if shown not in damaged:
                damaged.append(shown)
            size = None
        digest = None
        if size is not None and size <= bound:
            raw = folder.read(file)
            digest = store.sha256(raw) if raw is not None else None
        file_id = shown.replace("/", "-").removesuffix(".json") if shown.startswith(actor_state.MAILBOX) else shown
        return {"name": shown, "file": file_id, "bytes": size, "sha256": digest, "damaged": shown in damaged}

    def state(self, name: str) -> dict:
        """Everything the page shows of one actor, read from its files now. Sends nothing."""
        actor_state.check_name(name)
        if name not in actor_state.names(self.data_dir):
            raise actor_state.missing()
        damaged: list[str] = []
        actor = self._read(name, "actor.json", damaged)
        turns = self._read(name, "turns.json", damaged)
        timers = self._read(name, "timers.json", damaged)
        deliveries = self._read(name, "deliveries.json", damaged)
        wakes = self._read(name, "wakes.json", damaged)
        for file in ("conversation.json", "memory.json", "board.txt"):
            self._read(name, file, damaged)
        try:
            mailbox = actor_state.mailbox(self.data_dir, name)
        except actor_state.StateDamaged as error:
            damaged.append(error.file)
            mailbox = []
        with self.lab._lock:
            held = self._public_held()
            mine = held is not None and held["name"] == name
            # Tried only while this lab runs no wake, so the try can never make a starting wake find it held.
            other = None if held is not None else actor_state.lock_holder(self.data_dir, name)
        now = self.now()
        latest = {t["message"]: t for t in turns}
        ended = {t["message"] for t in turns if t["state"] != "open"}
        pending = [m["id"] for m in mailbox if m["id"] not in ended]
        shown = [m for m in mailbox if m["id"] in set(pending)] + [m for m in mailbox if m["id"] not in set(pending)][-SHOWN_MESSAGES:]
        messages = []
        for message in sorted(shown, key=lambda m: m["id"]):
            turn = latest.get(message["id"])
            messages.append({"id": message["id"], "kind": message.get("kind"), "text": message["text"], "at": message.get("at"),
                             "timer": message.get("timer"), "status": turn["state"] if turn else "waiting",
                             "turn": turn["turn"] if turn else None, "run_id": turn["run_id"] if turn else None,
                             "attempt": turn["attempt"] if turn else None, "ended": turn.get("ended") if turn else None,
                             "detail": turn.get("detail") if turn else None})
        delivered = {d["timer"]: d for d in deliveries}
        timer_rows = []
        for item in timers:
            due = datetime.fromisoformat(item["due_at"])
            if item["id"] in delivered:
                at = delivered[item["id"]]["at"]
                row = {"status": "delivered", "delivered_at": at, "message": delivered[item["id"]]["message"],
                       "late_s": round((datetime.fromisoformat(at) - due).total_seconds(), 3)}
            elif due <= now:
                row = {"status": "due", "due_for_s": round((now - due).total_seconds(), 3)}
            else:
                row = {"status": "waiting", "due_in_s": round((due - now).total_seconds(), 3)}
            timer_rows.append({**item, **row})
        open_turn = next((t for t in turns if t["state"] == "open"), None)
        wake_rows = []
        for wake in wakes:
            if wake.get("outcome") is None and not (mine and held["wake"] == wake.get("n")):
                # Begun by a lab that stopped before the wake ended (recorded so when the lab
                # next starts, if it can take the lock): its end time is not known.
                wake = {**wake, "outcome": "ended_with_lab"}
            wake_rows.append(wake)
        if damaged:
            state = "damaged"
        elif mine:
            state = "awake"
        elif other is not None:
            state = "locked"
        elif open_turn is not None:
            state = "crashed"
        else:
            state = "asleep"
        waiting_timers = sum(1 for t in timer_rows if t["status"] != "delivered")
        return {
            "actor": actor, "state": state, "damaged": damaged,
            "held": held if mine else None,
            "lock": {"held_by_other_process": other is not None, "pid": (other or {}).get("pid")},
            "files": self._files_listed(name, damaged, open_turn["run_id"] if open_turn else None),
            "sizes": actor_state.sizes(self.data_dir, name),
            "mailbox": messages, "mailbox_total": len(mailbox), "pending": pending,
            "timers": timer_rows, "deliveries": deliveries,
            "turns": turns[-SHOWN_TURNS:], "turns_total": len(turns), "open_turn": open_turn,
            "wakes": wake_rows, "totals": self._totals(actor, turns, wake_rows, now),
            "full": {"mailbox": len(pending) >= actor_state.MAX_WAITING, "timers": waiting_timers >= actor_state.MAX_TIMERS,
                     "memory": len(self._read(name, "memory.json", [])) >= actor_state.MAX_MEMORY,
                     "wakes": self._wakes_bytes(wakes) > actor_state.MAX_BYTES["wakes.json"] - 8 * 1024},
            "now": _iso(now),
        }

    @staticmethod
    def _wakes_bytes(wakes: list) -> int:
        return len(json.dumps(wakes, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

    def _totals(self, actor, turns: list[dict], wakes: list[dict], now: datetime) -> dict:
        """Totals over the files: awake from each wake's start and end (the server's clock; the
        running wake up to now), asleep the rest since creation; a wake that ended with the lab
        has no known end unless the lab ended it as it stopped, so it is counted apart
        (``end_unknown``, its time in ``unknown_s``) and not in either. Processor
        time from the wakes that reported; calls and tokens from the turn runs' records."""
        now_text = _iso(now)
        # A wake the lab ended as it stopped has its end; one a stopped lab left open has none.
        is_known = lambda w: w.get("outcome") != "ended_with_lab" or bool(w.get("ended_at"))  # noqa: E731
        started = sorted((w for w in wakes if w.get("started_at")), key=lambda w: datetime.fromisoformat(w["started_at"]))
        known = [w for w in started if is_known(w)]
        awake = sum(_seconds(w["started_at"], w.get("ended_at") or now_text) for w in known)
        # A wake with no recorded end: from its start until its process had surely gone (the
        # lab's start found the lock free and settled it), else the next wake's start, else now.
        unknown = 0.0
        for i, w in enumerate(started):
            if not is_known(w):
                end = w.get("settled_at") or (started[i + 1]["started_at"] if i + 1 < len(started) else now_text)
                unknown += max(_seconds(w["started_at"], end), 0.0)
        since = _seconds(actor["created_at"], now_text) if actor else 0.0
        cpu = [((w.get("report") or {}).get("measures") or {}).get("end_cpu_s") for w in wakes]
        sent = replayed = prompt = output = 0
        for turn in turns:
            try:
                record = store.load_record(self.data_dir, turn["run_id"])
            except (LabError, OSError, ValueError):
                continue
            for attempt in (record.get("actor") or {}).get("attempts") or []:
                sent += attempt.get("sent") or 0
                replayed += attempt.get("replayed") or 0
            for call in record.get("calls") or []:
                usage = call.get("usage") or {}
                prompt += usage.get("prompt_eval_count") or 0
                output += usage.get("eval_count") or 0
        return {"wakes": len(wakes), "end_unknown": len(wakes) - len(known),
                "awake_s": round(awake, 3), "unknown_s": round(unknown, 3), "asleep_s": round(max(since - awake - unknown, 0.0), 3),
                "cpu_s": round(sum(c for c in cpu if isinstance(c, (int, float))), 4),
                "cpu_wakes": sum(1 for c in cpu if isinstance(c, (int, float))),
                "calls_sent": sent, "calls_replayed": replayed, "prompt_tokens": prompt, "output_tokens": output}

    def file(self, name: str, file: str) -> bytes:
        """One file's bytes as they are on disk (``file`` in ``FILES``, ``mailbox-NNNNNN`` or
        ``journal``, the open turn's journal). Read only; a link is never followed."""
        try:
            return self._file(name, file)
        except UnsafeFile:
            raise LabError("actor_file", "This file is a link or not a plain file, so the lab does not read it.",
                           status=409) from None

    def _file(self, name: str, file: str) -> bytes:
        actor_state.check_name(name)
        if name not in actor_state.names(self.data_dir):
            raise actor_state.missing()
        if file == "journal":
            turns = actor_state.read(self.data_dir, name, "turns.json")
            open_turn = next((t for t in turns if t["state"] == "open"), None)
            if open_turn is None:
                raise LabError("actor_file", "This agent has no unfinished turn, so no journal to show.", status=404)
            with store.folder(self.data_dir, "runs", store.check_id(open_turn["run_id"])) as folder:
                raw = folder.read(actor_journal.JOURNAL) if (folder.size(actor_journal.JOURNAL) or 0) <= actor_journal.MAX_JOURNAL_BYTES else None
        elif file.startswith("mailbox-") and actor_state.MAILBOX_ID.fullmatch(file[8:]):
            with actor_state.actor_folder(self.data_dir, name, actor_state.MAILBOX) as folder:
                raw = folder.read(f"{file[8:]}.json") if (folder.size(f"{file[8:]}.json") or 0) <= actor_state.MAX_BYTES[actor_state.MAILBOX] else None
        elif file in actor_state.FILES:
            with actor_state.actor_folder(self.data_dir, name) as folder:
                raw = folder.read(file) if (folder.size(file) or 0) <= actor_state.MAX_BYTES[file] else None
        else:
            raise LabError("actor_file", "An agent keeps no file of this name.", status=404)
        if raw is None:
            raise LabError("actor_file", "This file is not there, or is larger than the lab reads.", status=404)
        return raw

    def check(self, name: str) -> dict:
        actor_state.check_name(name)
        if name not in actor_state.names(self.data_dir):
            raise actor_state.missing()
        return actor_turn.check_example(self.data_dir, name)

    # ---- changing the files (nothing is sent) ----

    def create(self, name: str, model: str, digest: str) -> dict:
        """Make the actor's folder and ``actor.json`` with the model chosen in Connect. Sends nothing."""
        with self._files:
            actor_state.create(self.data_dir, name, {"name": model, "digest": digest}, _iso(self.now()))
        return self.state(name)

    def _post(self, name: str, text: str) -> str:
        with self._files:
            return actor_state.post(self.data_dir, name, {"kind": "message", "text": text, "at": _iso(self.now())})

    def send(self, name: str, text: str, *, wake: bool, crash_at: str | None = None) -> dict:
        """Leave a message (``wake`` false: nothing is sent) or leave it and wake the actor."""
        actor_state.check_name(name)
        if name not in actor_state.names(self.data_dir):
            raise actor_state.missing()
        if not wake:
            ident = self._post(name, text)
            return {"message": ident, "wake": None, "actor": self.state(name)}
        posted: list[str] = []
        woke = self._wake(name, crash_at, "message", before=lambda: posted.append(
            actor_state.post(self.data_dir, name, {"kind": "message", "text": text, "at": _iso(self.now())})))
        return {"message": posted[0], "wake": woke, "actor": self.state(name)}

    def deliver(self, name: str, *, crash_at: str | None = None) -> dict:
        """Put one mailbox message per due timer, oldest first, and wake the actor."""
        actor_state.check_name(name)
        if name not in actor_state.names(self.data_dir):
            raise actor_state.missing()
        if not actor_state.due(self.data_dir, name, self.now()):
            raise LabError("actor_nothing_due", "No timer of this agent is due yet.", status=409)
        delivered: list[str] = []

        def before():
            delivered.extend(self._deliver(name))
            if not delivered:
                raise LabError("actor_nothing_due", "No timer of this agent is due yet.", status=409)
        woke = self._wake(name, crash_at, "timer", before=before)
        return {"delivered": delivered, "wake": woke, "actor": self.state(name)}

    def _deliver(self, name: str) -> list[str]:
        # deliveries.json is bounded; the oldest records of timers already dropped from
        # timers.json (their messages stay in the mailbox) make room for new ones.
        timers = {t["id"] for t in actor_state.read(self.data_dir, name, "timers.json")}
        deliveries = actor_state.read(self.data_dir, name, "deliveries.json")
        room = actor_state.MAX_DELIVERIES - len(actor_state.due(self.data_dir, name, self.now()))
        kept = list(deliveries)
        while len(kept) > room and any(d["timer"] not in timers for d in kept):
            kept.remove(next(d for d in kept if d["timer"] not in timers))
        if len(kept) != len(deliveries):
            actor_state.write(self.data_dir, name, "deliveries.json", kept)
        return actor_state.deliver(self.data_dir, name, self.now())

    def wake(self, name: str, *, crash_at: str | None = None) -> dict:
        """Wake the actor to handle what waits in its mailbox (Wake to carry on)."""
        actor_state.check_name(name)
        if name not in actor_state.names(self.data_dir):
            raise actor_state.missing()

        def before():
            if not actor_state.pending(self.data_dir, name):
                raise LabError("actor_nothing_waiting", "There is nothing in this agent's mailbox to handle.", status=409)
        before()  # refused before Ollama is asked anything, and again once the lab's lock is held
        return {"wake": self._wake(name, crash_at, "wake", before=before), "actor": self.state(name)}

    def stop(self, name: str) -> dict:
        """Stop the process now: the wake's process group is ended (SIGTERM, then SIGKILL)."""
        actor_state.check_name(name)
        with self.lab._lock:
            held = self._held
            if held is None or held["name"] != name:
                raise LabError("actor_asleep", "This agent is not awake, so there is no process to stop.", status=409)
            held["stop"].set()
            if self.lab._active and self.lab._active.get("kind") == "actor":
                self.lab._active["state"] = "stopping"
        return {"actor": self.state(name)}

    def discard(self, name: str) -> dict:
        """Discard the unfinished turn: its message is marked discarded and leaves the mailbox's
        waiting list. Every file is kept. Sends nothing."""
        actor_state.check_name(name)
        if name not in actor_state.names(self.data_dir):
            raise actor_state.missing()
        with self.lab._lock:
            if self._held is not None and self._held["name"] == name:
                raise LabError("actor_awake", "This agent is awake. Stop the process first.", status=409)
            lock = actor_state.take_lock(self.data_dir, name)
            if lock is None:
                raise self._locked(name)
            with lock:
                actor_state.note_holder(lock, {"pid": os.getpid(), "server": True})
                turns = actor_state.read(self.data_dir, name, "turns.json")
                open_turn = next((t for t in turns if t["state"] == "open"), None)
                if open_turn is None:
                    raise LabError("actor_no_open_turn", "This agent has no unfinished turn to discard.", status=409)
                at = _iso(self.now())
                detail = "Discarded by you; its files are kept. Send the message again to have it handled."
                actor_state.write(self.data_dir, name, "turns.json",
                                  [{**t, "state": "discarded", "ended": "discarded", "detail": detail, "ended_at": at}
                                   if t is open_turn else t for t in turns])
                try:
                    record = store.load_record(self.data_dir, open_turn["run_id"])
                except LabError:
                    record = None
                if record is not None and record.get("kind") == "actor":
                    record.update(state="complete", ended="discarded", ended_detail=detail)
                    store.save_record(self.data_dir, record)
        return {"discarded": open_turn["message"], "actor": self.state(name)}

    def _locked(self, name: str) -> LabError:
        holder = actor_state.lock_holder(self.data_dir, name) or {}
        pid = holder.get("pid")
        return LabError("actor_locked", f"An earlier process ({pid if pid else 'its id not known'}) still holds this agent.",
                        "It was started by a lab that stopped; it ends itself at its next step. Wait for it to finish, then wake the agent.",
                        409)

    # ---- waking ----

    def _child_env(self) -> dict[str, str]:
        if self.env is not None:
            return dict(self.env)
        # The lab's minimal environment and the two Ollama settings, read now (local_only()
        # has just checked the attestation; the address is checked to be numeric loopback).
        return {**child_exchange.lab_environment(), "MODELLAB_OLLAMA_URL": ollama_transport.configured_endpoint(),
                "MODELLAB_OLLAMA_LOCAL_ONLY": os.environ.get("MODELLAB_OLLAMA_LOCAL_ONLY", "")}

    def _check_model(self, name: str) -> dict:
        actor = actor_state.read(self.data_dir, name, "actor.json")
        model = actor["model"]
        installed = {m["name"]: m for m in self.lab.client.models()["models"]}
        if model.get("name") not in installed:
            raise LabError("ollama_model_missing", f"Ollama does not have {model.get('name')} installed.",
                           f"Install it yourself with: ollama pull {model.get('name')}. The lab does not download models.", 422)
        if installed[model["name"]]["digest"] != model.get("digest"):
            raise LabError("ollama_model_changed", f"{model['name']} changed in Ollama since this agent was made.",
                           "An agent keeps the model it was made with; make a new agent to use the new one.", 409)
        open_turn = next((t for t in actor_state.read(self.data_dir, name, "turns.json") if t["state"] == "open"), None)
        if open_turn is not None:
            try:
                record = store.load_record(self.data_dir, open_turn["run_id"])
            except LabError as error:
                if error.code != store.missing().code:
                    raise
                record = None
            if record is not None and record.get("model") != model:
                raise LabError("ollama_model_changed",
                               "The unfinished turn was begun with another model or digest, so it cannot be carried on with this one.",
                               "Discard the unfinished turn, then wake the agent.", 409)
        return model

    def _wake(self, name: str, crash_at: str | None, trigger: str, *, before) -> dict:
        """Check everything, run ``before`` (which posts or delivers) and start the wake's process."""
        if crash_at not in actor_turn.POINTS:
            raise LabError("actor_crash_point", "Choose one of the crash points the lab offers.", status=422)
        local_only()
        damaged = actor_state.damaged_files(self.data_dir, name)
        if damaged:
            raise actor_state.StateDamaged(damaged[0])
        with self.lab._lock:
            self._refuse_busy(name)
        model = self._check_model(name)  # asks Ollama which models are installed (the person pressed a button)
        env = self._child_env()
        with self.lab._lock:
            self._refuse_busy(name)
            if actor_state.lock_holder(self.data_dir, name) is not None:
                raise self._locked(name)
            with self._files:
                before()
                wakes = actor_state.read(self.data_dir, name, "wakes.json")
                number = (wakes[-1]["n"] + 1) if wakes and isinstance(wakes[-1].get("n"), int) else len(wakes) + 1
                wake = {"n": number, "id": uuid4().hex, "trigger": trigger, "crash_at": crash_at, "model": model,
                        "started_at": _iso(self.now()), "ended_at": None, "pid": None, "outcome": None}
                actor_state.write(self.data_dir, name, "wakes.json", [*wakes, wake])
            open_turn = next((t for t in actor_state.read(self.data_dir, name, "turns.json") if t["state"] == "open"), None)
            stop = threading.Event()
            self.lab._stop.clear()
            self.lab._active = {"group": wake["id"], "kind": "actor", "task_id": "actor", "pattern": "actor_turn",
                                "model": model["name"], "state": "running", "done": 0, "total": 1,
                                "run_ids": [open_turn["run_id"]] if open_turn else [], "error": None,
                                "current": open_turn["run_id"] if open_turn else None, "actor": name}
            thread = threading.Thread(target=self._run, args=(name, wake, crash_at, stop, env), name="agents-actor", daemon=True)
            self._held = {"name": name, "pid": None, "started_at": wake["started_at"], "wake": number, "stop": stop,
                          "thread": thread}
            thread.start()
        return wake

    def _refuse_busy(self, name: str) -> None:
        active = self.lab._active
        if self._held is not None and self._held["name"] == name:
            raise LabError("actor_awake", "This agent is awake already.", "Wait for it to go back to sleep, or stop it.", 409)
        if active and active["state"] in ("running", "stopping"):
            raise LabError("agents_busy", "An agent run is already going.", "Wait for it or stop it.", 409)

    def _run(self, name: str, wake: dict, crash_at: str | None, stop: threading.Event, env: dict) -> None:
        request = json.dumps({"version": 1, "data_dir": str(self.data_dir), "actor": name, "crash_at": crash_at,
                              "parent": os.getpid()}).encode("utf-8")
        seen: dict = {}
        started = perf_counter()

        def on_start(pid: int) -> None:
            seen["pid"] = pid
            with self.lab._lock:
                if self._held is not None:
                    self._held["pid"] = pid

        def on_ready() -> None:
            seen["ready"] = perf_counter()

        def on_exit(status: int) -> None:
            seen["status"], seen["exited"] = status, perf_counter()

        def check_stop() -> None:
            if stop.is_set() or self.lab._stop.is_set():
                raise _Stopped()

        report, error = None, None
        try:
            raw = child_exchange.exchange(
                self.program, (actor_worker.LENGTH.pack(len(request)), request), check_stop=check_stop,
                timeout=WAKE_SECONDS, max_input=actor_worker.LENGTH.size + actor_worker.MAX_REQUEST, max_output=MAX_REPLY,
                errors=_Failure, env=env, ready=actor_worker.READY, startup=STARTUP_SECONDS,
                on_ready=on_ready, on_start=on_start, on_exit=on_exit)
            report = self._report(raw)
            outcome = report["outcome"] if report is not None else "failed"
            if report is None:
                error = {"code": "actor_wake_reply", "message": "The wake's process ended without a report the lab could read."}
            elif report.get("error"):
                error = report["error"]
        except _Stopped:
            with self.lab._lock:
                by_lab = bool(self._held and self._held.get("lab_stopping"))
            outcome = "ended_with_lab" if by_lab else "stopped"
            if by_lab:
                error = {"code": "actor_ended_with_lab",
                         "message": "The lab was stopped while this wake ran, so it ended the wake's process."}
        except _Failure as failure:
            status = seen.get("status")
            # Ended by a signal the lab did not send: SIGKILL from a chosen crash point (the wake
            # records which point was chosen) or from anything outside the lab.
            if failure.kind == child_exchange.EXIT and isinstance(status, int) and status < 0:
                outcome = "crashed"
            elif failure.kind == child_exchange.EXIT and status == actor_worker.ORPHANED:
                outcome = "orphaned"
            else:
                outcome = "failed"
                error = {"code": f"actor_wake_{failure.kind}", "message": {
                    child_exchange.START: "The wake's process could not be started.",
                    child_exchange.TIMEOUT: f"The wake did not finish within {WAKE_SECONDS} seconds (or its process did not start within {STARTUP_SECONDS}), so its process was ended.",
                    child_exchange.BUDGET: "The wake's process wrote more than the lab reads.",
                    child_exchange.IO: "The lab could not talk to the wake's process.",
                    child_exchange.EXIT: "The wake's process ended without finishing.",
                }.get(failure.kind, "The wake failed.")}
        except Exception:
            _log.exception("A wake of %s failed", name)
            outcome, error = "failed", {"code": "actor_wake_failed", "message": "The wake failed."}
        self._close(name, wake, outcome, seen, started, report, error)

    @staticmethod
    def _report(raw: bytes) -> dict | None:
        try:
            report = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(report, dict) or report.get("version") != 1 or report.get("outcome") not in ("slept", "failed", "locked", "stopped") \
                or not isinstance(report.get("turns"), list):
            return None
        return report

    def _close(self, name: str, wake: dict, outcome: str, seen: dict, started: float, report: dict | None, error: dict | None) -> None:
        """Record how the wake ended, settle a turn its process left running, and let the lab go."""
        status = seen.get("status")
        ended = {"ended_at": _iso(self.now()), "outcome": outcome, "pid": seen.get("pid"), "exit_status": status,
                 "signal": -status if isinstance(status, int) and status < 0 else None,
                 "signal_name": _signal_name(-status) if isinstance(status, int) and status < 0 else None,
                 "cold_start_ms": round((seen["ready"] - started) * 1000, 1) if "ready" in seen else None,
                 "wall_ms": round((seen.get("exited", perf_counter()) - started) * 1000, 1),
                 "report": report, "error": error}
        try:
            with self._files:
                wakes = actor_state.read(self.data_dir, name, "wakes.json")
                actor_state.write(self.data_dir, name, "wakes.json",
                                  [{**w, **ended} if w.get("id") == wake["id"] else w for w in wakes])
        except Exception:
            _log.exception("Could not record the end of a wake of %s", name)
        if outcome in ("crashed", "stopped", "failed", "orphaned", "ended_with_lab"):
            how = "ended when the lab stopped" if outcome == "ended_with_lab" else \
                f"ended by {ended['signal_name']}" if ended["signal_name"] else f"ended ({outcome})"
            try:
                self._settle_turn(name, how)
            except Exception:
                _log.exception("Could not settle the unfinished turn of %s", name)
        with self.lab._lock:
            if self.lab._active and self.lab._active.get("group") == wake["id"]:
                self.lab._active.update(state="stopped" if outcome == "stopped" else "complete", done=1, current=None,
                                        error=error if outcome == "failed" else None)
            self._held = None

    def _settle_turn(self, name: str, how: str) -> None:
        """A turn's run that a dead process left saved as running is saved as interrupted, so
        the agents lab's list says what is true. Done holding the actor's lock (no process of
        the wake remains: its whole group was ended and collected)."""
        if not any(t["state"] == "open" for t in actor_state.read(self.data_dir, name, "turns.json")):
            return
        lock = actor_state.take_lock(self.data_dir, name)
        if lock is None:
            return
        with lock:
            actor_state.note_holder(lock, {"pid": os.getpid(), "server": True})
            for turn in actor_state.read(self.data_dir, name, "turns.json"):
                if turn["state"] != "open":
                    continue
                try:
                    record = store.load_record(self.data_dir, turn["run_id"])
                except LabError:
                    continue
                if record.get("kind") == "actor" and record.get("state") == "running":
                    detail = f"The wake's process {how} before this turn finished. The next wake carries it on."
                    record.update(state="interrupted", ended="process_ended", ended_detail=detail)
                    attempts = (record.get("actor") or {}).get("attempts") or []
                    if attempts and attempts[-1].get("ended") is None:
                        attempts[-1]["ended"] = "process_ended"
                    store.save_record(self.data_dir, record)

    def settle_left_awake(self) -> None:
        """At the lab's start: close each wake a stopped lab left open (``ended_with_lab``) and
        settle its turn, for every actor whose lock is free. Sends nothing; wakes nothing."""
        for name in actor_state.names(self.data_dir):
            try:
                with self.lab._lock:
                    if self._held is not None:
                        return
                    if actor_state.lock_holder(self.data_dir, name) is not None:
                        continue  # a process of the stopped lab is still running: left to end itself
                    with self._files:
                        wakes = actor_state.read(self.data_dir, name, "wakes.json")
                        if any(w.get("outcome") is None for w in wakes):
                            actor_state.write(self.data_dir, name, "wakes.json", [
                                {**w, "outcome": "ended_with_lab", "report": None, "settled_at": _iso(self.now()),
                                 "error": {"code": "actor_ended_with_lab",
                                           "message": "The lab stopped while this wake ran, so when its process ended is not known."}}
                                if w.get("outcome") is None else w for w in wakes])
                    self._settle_turn(name, "ended when the lab stopped")
            except (LabError, OSError, ValueError):
                _log.warning("Could not settle the agent %s left awake", name, exc_info=True)

    def shutdown(self) -> None:
        """Stop a running wake (its process group is ended) and wait for its thread."""
        with self.lab._lock:
            held = self._held
            if held is None:
                return
            held["lab_stopping"] = True
            held["stop"].set()
            thread = held["thread"]
        thread.join(10)
