"""The narrow-model lesson's runs as a deletable kind, registered with `modellab.deletion` by `deletion_kinds.py`.

`narrow-run`: one run (`narrow/runs/<id>/`: its record, its weights, its development
scores, its test reads and its test counts). Nothing else names a run. A damaged run is
listed and deleted like any other. Nothing is deleted while the run trains or is scored,
and no run starts while a deletion checks and removes (`NarrowLab.holding`). Deleting a
run keeps the lab-wide look count: only the data reset clears it.
"""

from modellab.deletion import Item, Kind, measure, register
from modellab.errors import LabError

from .store import ROOT


def _unknown(run_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no narrow-model run {run_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


def _listing(state, run_id: str) -> list[Item]:
    lab = state.narrow
    if not lab.store.valid(run_id) or run_id not in lab.store.ids():
        raise _unknown(run_id)
    try:
        record = lab.store.record(run_id)
        name = (f"Narrow-model run {run_id} ({record['candidate']}, {len(record['seeds'])} seeds, "
                f"{' and '.join(record['splits'])} words)")
    except LabError as error:
        if error.status == 404:
            raise _unknown(run_id) from None
        name = f"Narrow-model run {run_id} (its record could not be read)"
    return [Item("narrow-model run", run_id, name, (*ROOT, run_id))]


def _working(state, run_id: str) -> str | None:
    return state.narrow.working_on(run_id)


def _lock(state, run_id: str):
    return state.narrow.holding()


def _catalogue(state) -> list[dict]:
    rows = []
    for run_id in state.narrow.store.ids():
        try:
            items = [found for item in _listing(state, run_id) if (found := measure(state.data_dir, item))]
        except LabError:
            continue
        if items:
            rows.append({"id": run_id, "name": items[-1].name, "bytes": sum(item.bytes for item in items),
                         "used_by": []})
    return rows


register(Kind("narrow-run", "narrow-model run", _listing, working=_working, lock=_lock, catalogue=_catalogue,
              staging=(ROOT,)))
