"""Deleting Outpost chat case sets and comparisons through the shared preview and confirmation.

Registered with `modellab.deletion` like every other kind (imported at the end of
`deletion_kinds.py`):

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


def _comparisons_of(state, set_id: str) -> list[tuple[str, dict]]:
    """(id, record) of every readable comparison made from the set, by id. A comparison whose
    record cannot be read names no set, so it is not listed here (it is deleted on its own)."""
    from modellab.outpost_chat import store

    found = []
    for name in sorted(store.names(state.data_dir, "runs")):
        if not store.ID.fullmatch(name):
            continue
        try:
            record = store.load_run(state.data_dir, name)
        except LabError:
            continue
        if isinstance(record, dict) and record.get("set_id") == set_id:
            found.append((name, record))
    return found


def _set_place(state, set_id: str) -> tuple[str, ...]:
    from modellab.outpost_chat import store

    if not isinstance(set_id, str) or not store.ID.fullmatch(set_id):
        raise _unknown("case set", set_id)
    place = (store.ROOT, "sets", f"{set_id}.json")
    path = state.data_dir.joinpath(*place)
    if not path.exists() and not path.is_symlink():
        raise _unknown("case set", set_id)
    return place


def _set_listing(state, set_id: str) -> list[Item]:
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
    comparisons = [_comparison_item(state, run_id, record) for run_id, record in _comparisons_of(state, set_id)]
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
    for name in sorted(store.names(state.data_dir, "sets")):
        set_id = name.removesuffix(".json")
        if name == set_id or not store.ID.fullmatch(set_id):
            continue
        try:
            item = measure(state.data_dir, _set_listing(state, set_id)[-1])
        except LabError:
            continue
        if item is not None:
            count = len(_comparisons_of(state, set_id))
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
