"""The distillation lesson's records as two deletable kinds, registered with `modellab.deletion` by `deletion_kinds.py`.

- `distil-set`: a synthetic set (`distil/sets/<id>/`: its plan, both journals, the funnel,
  the kept lines and the record of datasets saved from it). Each student made from it
  names it, so the preview lists those students first and they are deleted together (the
  design: refused alone while a student made from it exists, unless the preview lists and
  deletes them together). A dataset saved from it keeps its own copy of the lines and is
  not touched.
- `distil-student`: one student (`distil/students/<id>/`: its record, its copy of the
  lines it was trained on, its weights, its test reads and its scores). Nothing else
  names a student. A damaged student is listed and deleted like any other.

Nothing is deleted while the lesson works on it (a set being written, a student being
trained or scored), and while a deletion checks and removes nothing of the lesson starts
(`DistilLab.holding`). A link named like a set or a student is not one: it is never listed,
and its preview is refused without following it.
"""

from modellab.deletion import Item, Kind, measure, register
from modellab.errors import LabError

from .store import ROOT as SETS
from .students import ROOT as STUDENTS


def _unknown(noun: str, item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {noun} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


def _student_item(lab, student_id: str) -> Item:
    try:
        record = lab.students.store.record(student_id)
        name = (f"Distilled student {student_id} ({record['candidate']}, {len(record['plan'])} arms and seeds) of "
                f"set {record['set_id']}")
    except LabError as error:
        if error.status == 404:
            raise _unknown("distilled student", student_id) from None
        name = f"Distilled student {student_id} (its record could not be read)"
    return Item("distilled student", student_id, name, (*STUDENTS, student_id))


def _student_listing(state, student_id: str) -> list[Item]:
    lab = state.distil
    if not lab.students.store.valid(student_id) or student_id not in lab.students.store.ids():
        raise _unknown("distilled student", student_id)
    return [_student_item(lab, student_id)]


def _set_listing(state, set_id: str) -> list[Item]:
    lab = state.distil
    if not lab.sets.store.valid(set_id) or set_id not in lab.sets.store.ids():
        raise _unknown("synthetic set", set_id)
    record = lab.sets.store.read_plan(set_id)
    made = (record or {}).get("created")
    name = (f"Synthetic set {set_id}, written {str(made)[:16].replace('T', ' ')}" if record is not None
            else f"Synthetic set {set_id} (its plan could not be read)")
    students = [_student_item(lab, student_id) for student_id in lab.students.students_of(set_id)]
    return [*students, Item("synthetic set", set_id, name, (*SETS, set_id))]


def _set_working(state, set_id: str) -> str | None:
    lab = state.distil
    running = lab.sets.running()
    if running is not None and running["id"] == set_id:
        return "This set is being written"
    for student_id in lab.students.students_of(set_id):
        working = lab.students.working_on(student_id)
        if working:
            return f"{working} (it was made from this set)"
    return None


def _student_working(state, student_id: str) -> str | None:
    return state.distil.students.working_on(student_id)


def _lock(state, item_id: str):
    return state.distil.holding()


def _catalogue(state, ids, listing) -> list[dict]:
    rows = []
    for item_id in ids:
        try:
            items = [found for item in listing(state, item_id) if (found := measure(state.data_dir, item))]
        except LabError:
            continue
        if items:
            rows.append({"id": item_id, "name": items[-1].name, "bytes": sum(item.bytes for item in items),
                         "used_by": []})
    return rows


def _set_catalogue(state) -> list[dict]:
    return _catalogue(state, state.distil.sets.store.ids(), _set_listing)


def _student_catalogue(state) -> list[dict]:
    return _catalogue(state, state.distil.students.store.ids(), _student_listing)


register(Kind("distil-set", "synthetic set", _set_listing, working=_set_working, lock=_lock, catalogue=_set_catalogue,
              staging=(SETS,)))
register(Kind("distil-student", "distilled student", _student_listing, working=_student_working, lock=_lock,
              catalogue=_student_catalogue, staging=(STUDENTS,)))
