"""Train → Run elsewhere: the lab's adapters against Workers AI's recorded rules.

Phase 1 has one route and it is local: it reads the dated rules record and the lab's own
stores, and connects to nothing.
"""
from datetime import date

from fastapi import APIRouter, Request

from modellab.errors import LabError
from modellab.fine_tuning import qwen_saved

from . import eligibility, lab_adapters, rules as rules_record
from .saved import saved_adapters

router = APIRouter(prefix="/api/remote-run")
NONE_CAN_RUN = "Nothing this lab trains today can run on Workers AI."
SOME_CAN_RUN = "Some adapters this lab trains could be exported for Workers AI."


def _today() -> date:
    return date.today()


def _qwen_runs(data_dir):
    found = []
    for item in qwen_saved.list_runs(data_dir):
        saves = []
        if item["state"] == "completed":
            saves = list(qwen_saved.read_run(data_dir, item["operation_id"]).record["saves"])
        found.append(dict(operation_id=item["operation_id"], state=item["state"], saves=saves))
    return found


def _assessed(item, record):
    facts = item["facts"]
    shown = {key: value for key, value in item.items() if key != "facts"}
    return {**shown, "base": facts.base, "rank": list(facts.rank), "target_modules": list(facts.target_modules),
            "number_type": facts.number_type, "assessment": eligibility.assess(facts, record)}


@router.get("/adapters")
def adapters(request: Request):
    """Each kind of adapter the lab trains, the person's saved ones, the smallest real path and the rules."""
    try:
        record = rules_record.load()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise LabError("remote_run_rules_invalid", "The recorded Workers AI rules could not be read.",
                       "Restore server/modellab/remote_run/workers_ai_rules.json from the repository.",
                       status=500) from error
    data_dir = request.app.state.data_dir
    store = request.app.state.worker.store
    kinds = [_assessed(item, record) for item in lab_adapters.lab_kinds()]
    can_any = any(kind["assessment"]["verdict"] == "can_export" for kind in kinds)
    return dict(
        answer=SOME_CAN_RUN if can_any else NONE_CAN_RUN, can_any_run=can_any,
        lab_kinds=kinds, smallest_path=_assessed(lab_adapters.smallest_path(), record),
        saved=saved_adapters(lambda: store.list(read_only=True), data_dir, qwen=lambda: _qwen_runs(data_dir),
                             rules=record),
        rules=record.summary(_today()))
