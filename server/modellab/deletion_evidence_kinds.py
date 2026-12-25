"""Deleting Outpost chat case sets and comparisons, and knowledge-base evidence, through the
shared preview and confirmation.

Registered with `modellab.deletion` like every other kind (imported at the end of
`deletion_kinds.py`). The knowledge kinds are described in their own section below.

- `outpost-chat-set`: a case set, `outpost_chat/sets/<32 hex>.json` (outpost_chat/store.py),
  with every comparison made from it, `outpost_chat/runs/<32 hex>/`. The comparisons are
  listed first, so a removal cut short never leaves comparisons of a set that is gone.
- `outpost-chat-comparison`: one comparison and everything kept for it: its record, the
  person's grades and the exact request and response bytes of every reply.

These replaced the feature's own preview and delete routes on 18 December 2026, keeping
what they guaranteed:

- The preview changes nothing; a confirmation brings back the preview's token, which binds
  each item's place, files, bytes and file identities. A comparison that grows (a reply or a
  grade saved), or a new comparison of the set, makes the preview stale.
- While a comparison of the set (or the comparison itself) is running or stopping, the
  preview says so and the confirmation is refused (`OutpostChat._running`).
- The feature's custody lock (`OutpostChat._custody`) is held while the listing is read
  again and the files are removed. Starting a comparison saves its record under the same
  lock and reads the set again first, and saving a grade takes it too, so neither can start
  on, or write back into, what a confirmation is removing.

A case set or comparison whose record cannot be read can still be deleted: its name says so.
A comparison whose record cannot be read names no case set, so it is deleted on its own.
"""

from __future__ import annotations

import re

from modellab.deletion import Item, Kind, measure, register
from modellab.errors import LabError

_STAGING = (("outpost_chat", "sets"), ("outpost_chat", "runs"))


def _unknown(noun: str, item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {noun} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


def _count(n: int, one: str, many: str) -> str:
    return f"{n:,} {one if n == 1 else many}"


# ---------------------------------------------------------------- Outpost chat


def _comparison_name(record: dict) -> str:
    models = ", ".join(model["name"] for model in record["models"])
    when = str(record["created_at"])[:16].replace("T", " ")
    return f"Comparison of {models} from {when} ({_count(len(record['results']), 'reply', 'replies')})"


def _comparison_item(state, run_id: str, record: dict | None = None) -> Item:
    from modellab.outpost_chat import store

    if record is None:
        try:
            record = store.load_run(state.data_dir, run_id)
        except (LabError, KeyError, TypeError, ValueError):
            record = None
    try:
        name = _comparison_name(record) if record is not None else None
    except (KeyError, TypeError):
        name = None
    return Item("comparison", run_id, name or f"Comparison {run_id[:8]} (its record could not be read)",
                (store.ROOT, "runs", run_id))


def _comparisons_by_set(state) -> dict[str, list[tuple[str, dict]]]:
    """(id, record) of every readable comparison, by id, under the id of the set it was made
    from; each record is read once. A comparison whose record cannot be read names no set, so
    it is not listed here (it is deleted on its own)."""
    from modellab.outpost_chat import store

    found: dict[str, list[tuple[str, dict]]] = {}
    for name in sorted(store.names(state.data_dir, "runs")):
        if not store.ID.fullmatch(name):
            continue
        try:
            record = store.load_run(state.data_dir, name)
        except LabError:
            continue
        if isinstance(record, dict) and isinstance(record.get("set_id"), str):
            found.setdefault(record["set_id"], []).append((name, record))
    return found


def _comparisons_of(state, set_id: str) -> list[tuple[str, dict]]:
    """(id, record) of every readable comparison made from the set, by id."""
    return _comparisons_by_set(state).get(set_id, [])


def _set_place(state, set_id: str) -> tuple[str, ...]:
    from modellab.outpost_chat import store

    if not isinstance(set_id, str) or not store.ID.fullmatch(set_id):
        raise _unknown("case set", set_id)
    place = (store.ROOT, "sets", f"{set_id}.json")
    path = state.data_dir.joinpath(*place)
    if not path.exists() and not path.is_symlink():
        raise _unknown("case set", set_id)
    return place


def _set_listing(state, set_id: str, by_set: dict[str, list[tuple[str, dict]]] | None = None) -> list[Item]:
    """The set's comparisons, then the set. `by_set`: every comparison already read
    (`_comparisons_by_set`), so a list of every set reads each comparison once (lab-cr4)."""
    from modellab.outpost_chat import store

    place = _set_place(state, set_id)
    try:
        record = store.load_set(state.data_dir, set_id)
        name = f"Case set “{record['name']}” ({_count(len(record['cases']), 'case', 'cases')})"
    except LabError as error:
        if error.code == "outpost_chat_missing":
            raise _unknown("case set", set_id) from None
        name = None
    except (KeyError, TypeError, ValueError):
        name = None
    made = _comparisons_of(state, set_id) if by_set is None else by_set.get(set_id, [])
    comparisons = [_comparison_item(state, run_id, record) for run_id, record in made]
    return [*comparisons, Item("case set", set_id, name or f"Case set {set_id[:8]} (its record could not be read)", place)]


def _set_working(state, set_id: str) -> str | None:
    if state.outpost_chat._running(set_id=set_id):
        return "A comparison of this case set is running"
    return None


def _comparison_listing(state, run_id: str) -> list[Item]:
    from modellab.outpost_chat import store

    if not isinstance(run_id, str) or not store.ID.fullmatch(run_id):
        raise _unknown("comparison", run_id)
    path = state.data_dir / store.ROOT / "runs" / run_id
    if not path.exists() and not path.is_symlink():
        raise _unknown("comparison", run_id)
    return [_comparison_item(state, run_id)]


def _comparison_working(state, run_id: str) -> str | None:
    if state.outpost_chat._running([run_id]):
        return "This comparison is running"
    return None


def _custody(state, item_id: str):
    return state.outpost_chat._custody


def _set_catalogue(state) -> list[dict]:
    """Each case set at its own file's size; its comparisons are rows of their own, so no
    byte is counted twice. Deleting a set also deletes its comparisons, as its note says."""
    from modellab.outpost_chat import store

    rows = []
    by_set = _comparisons_by_set(state)
    for name in sorted(store.names(state.data_dir, "sets")):
        set_id = name.removesuffix(".json")
        if name == set_id or not store.ID.fullmatch(set_id):
            continue
        try:
            item = measure(state.data_dir, _set_listing(state, set_id, by_set)[-1])
        except LabError:
            continue
        if item is not None:
            count = len(by_set.get(set_id, []))
            row = {"id": set_id, "name": item.name, "bytes": item.bytes, "used_by": []}
            if count:
                row["note"] = f"Deleting it also deletes its {_count(count, 'comparison', 'comparisons')}."
            rows.append(row)
    return rows


def _comparison_catalogue(state) -> list[dict]:
    from modellab.outpost_chat import store

    rows = []
    for name in sorted(store.names(state.data_dir, "runs")):
        if not store.ID.fullmatch(name):
            continue
        try:
            item = measure(state.data_dir, _comparison_listing(state, name)[0])
        except LabError:
            continue
        if item is not None:
            rows.append({"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []})
    return rows


register(Kind("outpost-chat-set", "case set", _set_listing, working=_set_working, lock=_custody,
              catalogue=_set_catalogue, staging=_STAGING))
register(Kind("outpost-chat-comparison", "comparison", _comparison_listing, working=_comparison_working, lock=_custody,
              catalogue=_comparison_catalogue, staging=_STAGING))


# ---------------------------------------------------------------- knowledge-base evidence
# knowledge_bases/<collection>/<32 hex>/ (knowledge/store.py), each holding evidence.json and
# summary.json. What else goes is the store's own exact cascade (`KnowledgeStore.deletion_plan`,
# read from the other records' checked summaries): with a snapshot, every search of it and
# every answer attempt of it or of those searches; with a search, every answer attempt of it;
# an answer attempt goes alone. The cascade is listed first, in the store's order, and bound
# by the token like every item. Removal is the store's own receipted `KnowledgeStore.delete`
# (each record renamed to `.deleting-<hex>`, then removed; `KnowledgeStore.recover` finishes
# one cut short at start-up), given exactly the cascade that was previewed, which it checks
# against the plan once more. The knowledge service's lock is held throughout, as its own
# delete did, and nothing is removed while it prepares, searches, answers or previews.
#
# What uses it (`used_by`): nothing, as searched on 19 December 2026, when the owner decided
# that this deletion checks what else in the lab refers to the evidence and refuses while
# anything does. No saved record outside these three collections depends on them: the
# practice attempts, thinking, worked-steps and learn-or-look-up records under
# knowledge_bases/ build or keep their own text; the Change a note lesson keeps its
# readings in the page only; knowledge work status is in memory; Outpost chat, the
# recorder, the agents lab, datasets, runs and encoders never read this store. Course
# progress keeps what a passed do-it found (`found`, a snapshot or search id), but nothing
# reads that back for these kinds and the step stays passed, so it does not hold the
# evidence back (as it holds back no tokeniser or run). The refusal itself is the shared
# one (`deletion.confirm`, `deletion_in_use`); test_deletion_knowledge.py fails when code
# outside the knowledge package, or a page reading a course's `found`, starts naming it.
#
# Kept from the removed routes: a record whose files cannot be read, a damaged summary
# among the records that could refer to it, or an unfinished recovery record refuses the
# preview with the store's own error (`knowledge_storage_unavailable`,
# `knowledge_recovery_pending`), so nothing is deleted on a guess.

_KNOWLEDGE = {"snapshots": ("knowledge-snapshot", "document snapshot"),
              "searches": ("knowledge-search", "search receipt"),
              "comparisons": ("knowledge-comparison", "answer attempt")}
_EVIDENCE_ID = re.compile(r"[0-9a-f]{32}")


def _evidence_item(collection: str, item_id: str, damaged: bool = False) -> Item:
    from modellab.knowledge.store import COLLECTION

    noun = _KNOWLEDGE[collection][1]
    name = f"{noun[0].upper()}{noun[1:]} {item_id[:8]}" + (" (its saved file could not be read)" if damaged else "")
    return Item(noun, item_id, name, (COLLECTION, collection, item_id))


def _plan(state, collection: str, item_id: str) -> list[tuple[str, str]]:
    if not isinstance(item_id, str) or not _EVIDENCE_ID.fullmatch(item_id):
        raise _unknown(_KNOWLEDGE[collection][1], item_id)
    try:
        return state.knowledge.store.deletion_plan(collection, item_id)
    except LabError as error:
        if error.code == "knowledge_evidence_missing":
            raise _unknown(_KNOWLEDGE[collection][1], item_id) from None
        raise


def _evidence_listing(collection: str):
    def listing(state, item_id: str) -> list[Item]:
        plan = _plan(state, collection, item_id)
        return [*(_evidence_item(kind, item) for kind, item in plan), _evidence_item(collection, item_id)]
    return listing


def _evidence_working(state, item_id: str) -> str | None:
    service = state.knowledge
    if service._closing.is_set() or service.busy():
        return "The knowledge-base lab is working (preparing, searching or answering)"
    return None


def _evidence_lock(state, item_id: str):
    return state.knowledge._lock


def _evidence_delete(collection: str):
    def delete(state, item_id: str, items: list[Item]) -> None:
        # Exactly the previewed cascade: the store refuses unless its plan is still this.
        cascade = tuple(item.id for item in items if item.path[1:] != (collection, item_id))
        state.knowledge.store.delete(collection, item_id, cascade)
    return delete


def _evidence_note(state, collection: str, item_id: str) -> str | None:
    try:
        plan = _plan(state, collection, item_id)
    except LabError:
        return None
    counts = [(sum(kind == other for kind, _ in plan), _KNOWLEDGE[other][1]) for other in ("searches", "comparisons")]
    words = [_count(n, noun, f"{noun}s") for n, noun in counts if n]
    return f"Deleting it also deletes the {' and '.join(words)} made from it." if words else None


def _evidence_catalogue(collection: str):
    def catalogue(state) -> list[dict]:
        """Each record at its own folder's size (what the Storage row "Knowledge-base
        evidence" counts), so no byte is counted twice. One whose files cannot be read is
        listed too, and its preview says why it cannot be deleted."""
        from modellab.knowledge.store import COLLECTION

        folder = state.data_dir / COLLECTION / collection
        rows = []
        if not folder.is_dir() or folder.is_symlink():
            return rows
        for path in sorted(folder.iterdir()):
            if not _EVIDENCE_ID.fullmatch(path.name):
                continue
            try:
                state.knowledge.store.load(collection, path.name)
                damaged = False
            except LabError:
                damaged = True
            try:
                item = measure(state.data_dir, _evidence_item(collection, path.name, damaged))
            except LabError:
                continue
            if item is not None:
                row = {"id": item.id, "name": item.name, "bytes": item.bytes, "used_by": []}
                if not damaged and (note := _evidence_note(state, collection, path.name)) is not None:
                    row["note"] = note
                rows.append(row)
        return rows
    return catalogue


for _collection, (_name, _noun) in _KNOWLEDGE.items():
    register(Kind(_name, _noun, _evidence_listing(_collection), working=_evidence_working, lock=_evidence_lock,
                  delete=_evidence_delete(_collection), catalogue=_evidence_catalogue(_collection)))
