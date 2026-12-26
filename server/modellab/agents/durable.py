"""Durable steps: the prompt chain with a step journal, an interruption and a resume.

Durable execution saves a workflow's progress after each step, so that a workflow stopped
part-way carries on from where it stopped instead of starting again. Temporal's
documentation (https://docs.temporal.io/temporal, read 6 December 2026): "Durable
Execution preserves the state and progress of a Workflow Execution as it runs, so that
after a failure the Workflow Execution resumes where it left off."

This is a small illustration of the idea, built by hand on the lab's prompt chain:

- **The journal.** ``journal.json`` in the run's own folder. After each model call
  finishes, the code adds one entry: the step's stable id (``extract``, ``formula``,
  ``write``), a SHA-256 of the step's exact inputs (model, digest, messages, options),
  the call's output, and the tokens and time it cost. The whole file is written to a new
  name and renamed into place, so a reader finds the old journal or the new one, never
  half of one. Each entry carries its own SHA-256, so a changed entry is found.
- **Resume replays.** On resume the same chain code runs again from the top. The code's
  own steps (reading the fixed facts, the gates, the calculator) run again: they change
  nothing and give the same result each time. A model call whose step is in the journal
  is not sent: its saved output is used (replayed). Only steps after the journal's last
  entry are run for real.
- **Determinism.** Before a step is replayed, its inputs are worked out again and their
  SHA-256 compared with the journal's. If they differ (the facts changed, or the code
  did), replaying would give a later step an output made for different inputs, so the
  resume is refused at that step and says so. Temporal's rule is the same in spirit: "A
  Workflow Definition must be deterministic to support replay."
- **The side effect, once.** The last step writes the answer to the run's ``notes.txt``.
  Before writing, the code records an *idempotency key* for it in the journal (the run's
  id and the step id). The write itself checks the file: if a line with that key is there
  already, it writes nothing. So a workflow stopped after the write but before the journal
  recorded it does not write the line twice on resume.
- **The interruption.** The person chooses a point. When the run reaches it, the
  workflow raises ``Interrupted``: the run's thread ends there and its in-memory state
  (the ``Run`` object, the open chain) is dropped. This is done in the lab's own process,
  not by killing a separate process. Resume starts a new thread that reads only the saved
  record and the journal from disk. A run left saved as ``running`` by a lab process that
  was closed or killed can be resumed the same way (``service.AgentsLab.resume``).
- **What is checked.** Each entry's own SHA-256 finds accidental damage only: anyone can
  recompute it. So ``Journal.load`` also checks each entry's fields and types, that the
  journal names this run, and that the write's key is this run's own.
- **Without the journal.** On a copy of the run, the chain starts again from the top
  with no journal and no key check. Its write goes to the copy's own ``scratch-notes.txt``,
  first filled with what the original's ``notes.txt`` held, so a repeated write shows
  there and never touches the real run's notes.

What a real engine adds and this does not: timers that survive a restart, retries with
back-off, versioning for changing workflow code while runs are under way, and workers on
many machines.
"""

import hashlib
import json

from modellab.errors import LabError

from . import store, workflows
from .runner import END_REASONS, Ended, Run

JOURNAL = "journal.json"
SCRATCH_FILE = "scratch-notes.txt"
MAX_JOURNAL_BYTES = 64 * 1024
MAX_ENTRIES = 8
MAX_NOTES_BYTES = 16 * 1024
# Where the person can stop the run: after each model call's journal entry, after the
# key is recorded (before the write), and after the write (before the journal records it).
POINTS = ("extract", "formula", "write", "key", "effect")
CALL_STEPS = ("extract", "formula", "write")

END_REASONS.update({
    "interrupted": "The lab interrupted the workflow at the point you chose. Resume it to carry on from the journal.",
    "journal_changed": "A journalled step's inputs are not the ones it was recorded with, so its output was not replayed.",
})


class Interrupted(Ended):
    """The workflow reached the point the person chose; its thread ends here."""

    def __init__(self, point: str):
        super().__init__("interrupted", END_REASONS["interrupted"])
        self.point = point


def damaged() -> LabError:
    return LabError("agents_journal_damaged", "This run's journal could not be read, so it cannot be resumed from it.",
                    "It may have been changed outside the lab or cut short. Run the workflow again.", 409)


def sha(value) -> str:
    """The SHA-256 of a value's canonical JSON (sorted keys, no spaces): what a journal entry's inputs are compared by."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def sealed(entry: dict) -> dict:
    """The entry with its own ``sha256`` over everything else in it, so a changed entry is found."""
    return {**entry, "sha256": sha({k: v for k, v in entry.items() if k != "sha256"})}


# The names this module used first, kept for its own code and its tests.
_sha, _sealed = sha, sealed


def _well_formed(entry: dict, run_id: str) -> bool:
    """An entry has the fields its kind needs, with the right types. The seal only shows an
    entry was not changed by accident: anyone can recompute a SHA-256, so the fields are
    checked too, and a write's key must be this run's own."""
    if not isinstance(entry.get("inputs_sha256"), str):
        return False
    if entry.get("step") in CALL_STEPS:
        return entry.get("kind") == "call" and isinstance(entry.get("output"), str) and isinstance(entry.get("calls"), list) \
            and all(isinstance(c, dict) for c in entry["calls"])
    return entry.get("step") == "note" and entry.get("kind") == "effect" and entry.get("key") == f"{run_id}/note" \
        and entry.get("state") in ("intent", "done")


# [excerpt: durable_journal]
class Journal:
    """The run's step journal: one entry per finished model call and one for the write.

    ``replay`` is False only for a copy resumed without the journal: then nothing is
    read or written here, every call is sent again, and the write is not checked."""

    def __init__(self, data_dir, run_id: str, entries: list[dict], *, replay: bool = True):
        self.data_dir, self.run_id, self.entries, self.replay = data_dir, run_id, entries, replay
        self.replayed: list[str] = []

    @classmethod
    def load(cls, data_dir, run_id: str) -> "Journal":
        """The saved journal, checked whole; a missing journal is an empty one."""
        try:
            with store.folder(data_dir, "runs", store.check_id(run_id)) as source:
                if (source.size(JOURNAL) or 0) > MAX_JOURNAL_BYTES:
                    raise damaged()
                raw = source.read(JOURNAL)
        except FileNotFoundError:
            raise store.missing() from None
        if raw is None:
            return cls(data_dir, run_id, [])
        try:
            saved = json.loads(raw)
        except ValueError:
            raise damaged() from None
        if not isinstance(saved, dict):
            raise damaged()
        entries = saved.get("entries")
        if saved.get("version") != 1 or saved.get("run") != run_id or not isinstance(entries, list) \
                or len(entries) > MAX_ENTRIES or not all(isinstance(e, dict) and _sealed(e) == e for e in entries):
            raise damaged()
        steps = [e.get("step") for e in entries]
        if len(set(steps)) != len(steps) or not all(_well_formed(e, run_id) for e in entries):
            raise damaged()
        return cls(data_dir, run_id, entries)

    def find(self, step: str) -> dict | None:
        return next((e for e in self.entries if e["step"] == step), None) if self.replay else None

    def put(self, entry: dict) -> None:
        """Add or replace one step's entry and write the whole journal into the run's folder."""
        if not self.replay:
            return
        others = [e for e in self.entries if e["step"] != entry["step"]]
        if len(others) >= MAX_ENTRIES:
            raise LabError("agents_journal_large", "This run's journal is longer than the lab keeps.", status=413)
        self.entries = [*others, _sealed(entry)]
        raw = json.dumps({"version": 1, "run": self.run_id, "entries": self.entries}, ensure_ascii=False).encode("utf-8")
        if len(raw) > MAX_JOURNAL_BYTES:
            raise LabError("agents_journal_large", "This run's journal is longer than the lab keeps.", status=413)
        try:
            # The run's own folder must exist already: the journal never makes a folder.
            with store.folder(self.data_dir, "runs", store.check_id(self.run_id)) as target:
                target.write(JOURNAL, raw, durable=True, strict=True)
        except FileNotFoundError:
            raise store.missing() from None
# [/excerpt: durable_journal]


def interrupt_check(run: Run, point: str) -> None:
    if run.record["settings"].get("interrupt_at") == point and run.record.get("durable", {}).get("attempt") == 1:
        raise Interrupted(point)


# [excerpt: durable_call]
def journalled_call(run: Run, item: dict, role: str, messages: list[dict], options: dict, send) -> str:
    """One model call through the journal: replayed if its step is there with the same inputs, sent otherwise."""
    journal: Journal = run.journal
    step = item["id"]
    inputs = _sha({"step": step, "role": role, "model": run.record["model"], "messages": messages, "options": options})
    entry = journal.find(step)
    if entry is not None:
        if entry["inputs_sha256"] != inputs:
            item.update(source="refused")
            raise Ended("journal_changed", f"The journal holds {step} for different inputs, so it was not replayed. "
                                           "The resume stops here; run the workflow again.")
        item.update(source="replayed", replayed=entry["calls"])
        journal.replayed.append(step)
        return entry["output"]
    first = len(run.record["calls"])
    text = send()
    made = [c for c in run.record["calls"][first:] if c["role"] == role]
    item.update(source="ran")
    journal.put({"step": step, "kind": "call", "inputs_sha256": inputs, "output": text,
                 "calls": [{"n": c["n"], "prompt_tokens": (c.get("usage") or {}).get("prompt_eval_count"),
                            "output_tokens": (c.get("usage") or {}).get("eval_count"), "wall_ms": c.get("wall_ms")} for c in made],
                 "at": store.now()})
    interrupt_check(run, step)
    return text
# [/excerpt: durable_call]


def _note_lines(raw: bytes | None) -> list[str]:
    return raw.decode("utf-8", errors="replace").splitlines() if raw else []


# [excerpt: durable_effect]
def write_once(run: Run, item: dict, line: str) -> None:
    """The side effect: one line in the run's notes, exactly once, keyed by an idempotency key.

    With the journal: the key is recorded in the journal before the write; the write checks
    the file for the key and adds nothing if it is there; the journal then records that it
    is done. Without the journal (a copy): the line is added to the copy's scratch file with
    no check, as a naive retry would."""
    journal: Journal = run.journal
    key = f"{run.record['id']}/note"
    name = workflows.NOTE_FILE if journal.replay else SCRATCH_FILE
    entry = journal.find("note")
    if entry is not None and entry.get("state") == "done":
        item.update(source="replayed", key=key, written=False)
        journal.replayed.append("note")
        return
    if journal.replay and entry is None:
        journal.put({"step": "note", "kind": "effect", "key": key, "state": "intent", "inputs_sha256": _sha(line), "at": store.now()})
        interrupt_check(run, "key")
    elif entry is not None and entry["inputs_sha256"] != _sha(line):
        item.update(source="refused")
        raise Ended("journal_changed", "The journal recorded the key for a different line, so nothing was written.")
    try:
        with store.folder(run.data_dir, "runs", store.check_id(run.record["id"])) as target:
            if (target.size(name) or 0) > MAX_NOTES_BYTES:
                raise LabError("agents_notes_large", "This run's notes file is larger than the lab keeps.", status=413)
            lines = _note_lines(target.read(name))
            tagged = f"{line}  [key {key}]"
            written = not (journal.replay and any(existing.endswith(f"[key {key}]") for existing in lines))
            if written:
                # The line and its key go into the file together, in one replacement of the whole file.
                target.write(name, ("\n".join([*lines, tagged]) + "\n").encode("utf-8"), durable=True, strict=True)
    except FileNotFoundError:
        raise store.missing() from None
    item.update(source="ran", key=key, written=written)
    interrupt_check(run, "effect")
    journal.put({"step": "note", "kind": "effect", "key": key, "state": "done", "inputs_sha256": _sha(line),
                 "written": written, "at": store.now()})
# [/excerpt: durable_effect]


def durable(run: Run, task: dict) -> str:
    """The prompt chain, journalled, then the write to the run's notes."""
    answer = workflows.chain(run, task)
    item = workflows.stage(run, "note", "The code writes the line to the notes", "tool", answer)
    if not workflows.one_line(answer):
        workflows.close(run, item, "failed", detail="Stopped: the answer is not one line of plain text, so it was not written.")
        raise Ended("gate", item["detail"])
    write_once(run, item, answer)
    name = workflows.NOTE_FILE if run.journal.replay else SCRATCH_FILE
    workflows.close(run, item, "done", f"{name} holds the line" if item.get("written") else
                    f"{name} already held the line with this key, so nothing was written again",
                    f"Idempotency key: {item['key']}" if run.journal.replay else "Written with no key check (no journal).")
    return answer


def read_notes(data_dir, run_id: str) -> dict:
    """The run's notes and scratch notes, line by line, read back from the files."""
    out = {}
    try:
        with store.folder(data_dir, "runs", store.check_id(run_id)) as source:
            for name in (workflows.NOTE_FILE, SCRATCH_FILE):
                if (source.size(name) or 0) > MAX_NOTES_BYTES:
                    raise LabError("agents_notes_large", "This run's notes file is larger than the lab keeps.", status=413)
                out[name] = _note_lines(source.read(name))
    except FileNotFoundError:
        raise store.missing() from None
    return out


def summary(record: dict, journal: Journal | None) -> dict:
    """What this attempt replayed and ran, and what the replayed calls cost when they first ran."""
    stages = record["workflow"]["stages"]
    replayed = [s for s in stages if s.get("source") == "replayed"]
    calls = [c for s in replayed for c in s.get("replayed") or []]
    return {"replayed": [s["id"] for s in replayed], "ran": [s["id"] for s in stages if s.get("source") == "ran"],
            "saved": {"model_calls": len(calls), "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
                      "output_tokens": sum(c.get("output_tokens") or 0 for c in calls),
                      "wall_ms": round(sum(c.get("wall_ms") or 0 for c in calls), 1)},
            "journal_entries": len(journal.entries) if journal is not None and journal.replay else None}


def begin(run: Run, *, replay: bool | None = None) -> None:
    """Start one attempt: load the journal from disk (a copy without the journal has none)."""
    record = run.record
    info = record.setdefault("durable", {"attempt": 0, "attempts": [], "mode": "journal"})
    replay = info["mode"] == "journal" if replay is None else replay
    info["attempt"] += 1
    run.journal = Journal.load(run.data_dir, record["id"]) if replay else Journal(run.data_dir, record["id"], [], replay=False)
    run.first_call = len(record["calls"])


def finish(run: Run) -> None:
    """Record this attempt: what it replayed and ran, its calls, its time, and its steps."""
    record = run.record
    info = record["durable"]
    attempt = {"n": info["attempt"], "mode": info["mode"], "state": record["state"], "ended": record["ended"],
               "calls": [c["n"] for c in record["calls"][run.first_call:]], "wall_ms": run.clock(),
               "stages": json.loads(json.dumps(record["workflow"]["stages"])), **summary(record, run.journal)}
    info["attempts"].append(attempt)
    record["totals"]["wall_ms"] = round(sum(a["wall_ms"] for a in info["attempts"]), 1)
