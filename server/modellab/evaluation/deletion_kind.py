"""The evaluation lesson's records as one deletable kind (`evaluation`), registered with
`modellab.deletion` by `deletion_kinds.py` (lab-asr.1, phase 3).

Three kinds of item, by id:

- `set.<set id>`: the set (`evaluation/sets/<id>.json`, with its own held-out look count), every run made on it (`evaluation/runs/<run id>/`, scoring and
  judge runs alike) and the saved replies those runs name that no other set's run names;
- `replies.<set id>`: only those saved replies; the set and its runs stay, with every
  outcome they recorded, and a resumed run or a judge run sends those calls again;
- `replies`: every saved reply (`evaluation/replies/`).

The lab-wide count of looks at each held-out case (`evaluation/looks.json`, `looks.py`) is
no item of this kind: deleting a set, every set or the replies leaves it, so no deletion can
lower a count (the same cases made again carry it). Only the data reset removes it.

(A set's id has no full stop, so the three forms cannot be confused.) The replies are
removed through the lab's one reply store (`EvaluationLab.replies`), never a second one, so
its count of what it keeps stays true; the set and the runs through the shared `remove`.
Nothing is deleted while a run is going or a call is being asked again, and while a
deletion checks and removes no run starts and no set is written (`EvaluationLab.holding`).
"""

from modellab.deletion import Item, Kind, measure, register, remove
from modellab.errors import LabError

from . import cases as case_sets
from .store import ROOT

NOUN = "evaluation record"


def _unknown(item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {NOUN} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


def _keys(lines: list[dict]) -> set[str]:
    found = set()
    for line in lines:
        if isinstance(line.get("key"), str):
            found.add(line["key"])
    return found


def _runs_by_set(lab) -> dict[str, list[tuple[str, set[str]]]]:
    """Every run's id and the reply keys its lines name, by the set it was made on."""
    found: dict[str, list[tuple[str, set[str]]]] = {}
    for run_id in lab._ids():
        record = lab._read(run_id)
        set_id = record.get("set_id") if record is not None else None
        found.setdefault(set_id, []).append((run_id, _keys(lab.results(run_id))))
    return found


def _own_keys(lab, set_id: str, runs: dict) -> list[str]:
    """The kept reply keys this set's runs name and no other set's run names."""
    mine = set().union(*(keys for _, keys in runs.get(set_id, [])))
    others = set().union(*(keys for other, entries in runs.items() if other != set_id for _, keys in entries))
    return sorted((mine - others) & lab.replies.keys())


def _reply_item(key: str) -> Item:
    return Item("saved evaluation reply", key, f"Saved evaluation reply {key[:12]}", (ROOT, "replies", key[:2],
                                                                                        f"{key}.json"))


def _listing(state, item_id: str) -> list[Item]:
    lab = state.evaluation
    if item_id == "replies":
        sizes = lab.replies.sizes()
        return [Item("saved evaluation replies", "replies",
                     f"Every saved evaluation reply ({sizes['replies']:,} kept), from every set's runs",
                     (ROOT, "replies"))]
    form, dot, set_id = item_id.partition(".")
    if not dot or form not in ("set", "replies") or not case_sets.ID.fullmatch(set_id) \
            or set_id not in lab.sets.ids():
        raise _unknown(item_id)
    runs = _runs_by_set(lab)
    replies = [_reply_item(key) for key in _own_keys(lab, set_id, runs)]
    if form == "replies":
        return replies
    try:
        name = lab.sets.get(set_id)["name"]
    except LabError:
        name = "(its file could not be read)"
    mine = [run_id for run_id, _ in runs.get(set_id, [])]
    return [*replies, *(Item("evaluation run", run_id, f"Evaluation run {run_id} of set {set_id}",
                             (ROOT, "runs", run_id)) for run_id in mine),
            Item("evaluation set", set_id, f"Evaluation set {name} ({set_id}), with its own count of looks at its "
                 "held-out cases. The lab-wide count of looks at each held-out case is kept: the same cases in "
                 "another set, or made again after every set is deleted, carry their count; only a data reset "
                 "removes it",
                 (ROOT, "sets", f"{set_id}.json"))]


def _working(state, item_id: str) -> str | None:
    return state.evaluation.busy()


def _lock(state, item_id: str):
    return state.evaluation.holding()


def _delete(state, item_id: str, items: list[Item]) -> dict:
    lab = state.evaluation
    if item_id == "replies":
        lab.replies.clear()
        return {"replies_removed": "all"}
    for item in items:  # a version 1 count of its cases moved to their questions first (`LookLedger.carry`)
        if item.kind == "evaluation set":
            try:
                cases = lab.sets.get(item.id)["cases"]
            except LabError:  # a set that cannot be read: its cases are not known
                cases = []
            lab.sets.carry(cases)
    keys = [item.id for item in items if item.kind == "saved evaluation reply"]
    removed = lab.replies.delete(keys)
    remove(state.data_dir, [item for item in items if item.kind != "saved evaluation reply"])
    return {"replies_removed": removed}


def _catalogue(state) -> list[dict]:
    lab = state.evaluation
    rows = []

    def add(item_id: str, name: str | None = None) -> None:
        try:
            items = [found for item in _listing(state, item_id) if (found := measure(state.data_dir, item))]
        except LabError:
            return
        if items:
            rows.append({"id": item_id, "name": name or items[-1].name, "bytes": sum(i.bytes for i in items),
                         "used_by": []})

    for set_id in lab.sets.ids():
        add(f"set.{set_id}")
        add(f"replies.{set_id}", f"Saved replies of set {set_id}'s runs that no other set's run names")
    add("replies")
    return rows


register(Kind("evaluation", NOUN, _listing, working=_working, lock=_lock, catalogue=_catalogue, delete=_delete,
              staging=((ROOT, "sets"), (ROOT, "runs"))))
