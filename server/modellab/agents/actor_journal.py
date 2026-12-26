"""An agent that sleeps: one turn's journal, in the turn run's own folder.

The same idea as the durable steps workflow's journal (``durable.py``), for a turn whose
steps are not fixed in advance: the model chooses how many calls and tool requests it
makes. Each finished model call adds an entry ``c1``, ``c2``...; each tool step an entry
``t1``, ``t2``... Every entry holds the SHA-256 of the step's exact inputs and what came
out of it, and is sealed with its own SHA-256. A side effect's entry holds its
idempotency key, first with the state ``intent`` (recorded before the write) and then
``done`` (after it).

The whole journal is written to a new name and renamed into place, flushed and synced,
so a process killed at any moment leaves the old journal or the new one. On the next
attempt the turn's code runs from the top: a step found here with the same inputs is
replayed (its saved output is used, nothing is sent), and one found with other inputs
stops the turn.
"""

import json
import re

from modellab.errors import LabError

from . import store
from .durable import damaged, sealed, sha

__all__ = ["JOURNAL", "MAX_ENTRIES", "MAX_JOURNAL_BYTES", "TurnJournal", "sha"]

JOURNAL = "journal.json"
MAX_ENTRIES = 40
MAX_JOURNAL_BYTES = 128 * 1024
CALL_STEP = re.compile(r"c[1-9][0-9]{0,2}\Z")
TOOL_STEP = re.compile(r"t[1-9][0-9]{0,2}\Z")


def _large() -> LabError:
    return LabError("agents_journal_large", "This turn's journal is longer than the lab keeps.", status=413)


def _well_formed(entry: dict, prefix: str | None) -> bool:
    """An entry has the fields its kind needs, with the right types; an effect's key names its own step."""
    step = entry.get("step")
    if not isinstance(step, str) or not isinstance(entry.get("inputs_sha256"), str) or not isinstance(entry.get("at"), str):
        return False
    if CALL_STEP.fullmatch(step):
        # ``requests`` and ``not_run`` (one tool runs per reply) are absent from journals
        # written before that rule.
        return entry.get("kind") == "call" and isinstance(entry.get("message"), dict) \
            and isinstance(entry.get("usage"), dict) and type(entry.get("call_n")) is int \
            and isinstance(entry.get("not_run", []), list)
    if not TOOL_STEP.fullmatch(step) or entry.get("kind") != "tool" or not isinstance(entry.get("verdict"), str) \
            or not isinstance(entry.get("content"), str):
        return False
    key, state = entry.get("key"), entry.get("state")
    if key is None:
        return state is None
    return isinstance(key, str) and key.endswith(f"/{step}") and (prefix is None or key.startswith(prefix)) \
        and state in ("intent", "done")


class TurnJournal:
    """A turn's step journal. ``replayed`` lists the steps this attempt took from it."""

    def __init__(self, data_dir, run_id: str, entries: list[dict]):
        self.data_dir, self.run_id, self.entries = data_dir, run_id, entries
        self.replayed: list[str] = []

    @classmethod
    def load(cls, data_dir, run_id: str, *, key_prefix: str | None = None) -> "TurnJournal":
        """The saved journal, checked whole; a missing journal is an empty one.

        ``key_prefix`` (``<actor>/<turn>/``) is the start every effect's key must have."""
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
                or len(entries) > MAX_ENTRIES or not all(isinstance(e, dict) and sealed(e) == e for e in entries):
            raise damaged()
        steps = [e.get("step") for e in entries]
        if len(set(steps)) != len(steps) or not all(_well_formed(e, key_prefix) for e in entries):
            raise damaged()
        return cls(data_dir, run_id, entries)

    def find(self, step: str) -> dict | None:
        return next((e for e in self.entries if e["step"] == step), None)

    def put(self, entry: dict) -> None:
        """Add or replace one step's entry, sealed, and write the whole journal into the run's folder."""
        others = [e for e in self.entries if e["step"] != entry["step"]]
        if len(others) >= MAX_ENTRIES:
            raise _large()
        entries = [*others, sealed(entry)]
        raw = json.dumps({"version": 1, "run": self.run_id, "entries": entries}, ensure_ascii=False).encode("utf-8")
        if len(raw) > MAX_JOURNAL_BYTES:
            raise _large()
        try:
            # The run's own folder must exist already: the journal never makes a folder.
            with store.folder(self.data_dir, "runs", store.check_id(self.run_id)) as target:
                target.write(JOURNAL, raw, durable=True, strict=True)
        except FileNotFoundError:
            raise store.missing() from None
        self.entries = entries
