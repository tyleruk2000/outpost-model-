"""Train → Run elsewhere: the lab's adapters against Workers AI's recorded rules, and the
local export of an eligible one (phases 1 and 2).

Every route here is local: it reads the dated rules record and the lab's own stores, or
writes an export into the data folder, and connects to nothing.
"""
from dataclasses import replace
from datetime import date

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from modellab.errors import LabError
from modellab.fine_tuning import qwen_saved

from . import eligibility, export, lab_adapters, peft_format, rules as rules_record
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


def _rules():
    try:
        return rules_record.load()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise LabError("remote_run_rules_invalid", "The recorded Workers AI rules could not be read.",
                       "Restore server/modellab/remote_run/workers_ai_rules.json from the repository.",
                       status=500) from error


@router.get("/adapters")
def adapters(request: Request):
    """Each kind of adapter the lab trains, the person's saved ones, the smallest real path and the rules."""
    record = _rules()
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


# ---------------------------------------------------------------- export (phase 2), local only

# How to read a saved adapter of each kind into an `export.LabAdapter`, for the kinds whose
# base Workers AI accepts. None does today: every kind the lab trains is refused for its
# base before any file is opened. Phase 4's Mistral adapter adds its reader here.
SOURCES: dict = {}
# The screen's words for each refusal (`eligibility.REASONS`), as RunElsewhere.tsx says them.
REFUSALS = {"wrong_base": "wrong base", "model_type_not_allowed": "model type not allowed",
            "rank_too_large": "rank too large", "file_too_large": "file too large"}


def _kinds() -> list[dict]:
    return lab_adapters.lab_kinds()


def _format() -> dict:
    return dict(file_names=list(export.NAMES), number_type=peft_format.NUMBER_TYPE, naming=peft_format.NAMING_RULE,
                unverified=peft_format.UNVERIFIED, folder="remote-run/exports/<id>/files")


@router.get("/exports")
def exports(request: Request):
    """The exports saved in the data folder (newest first), their bounds and what an export writes."""
    data_dir = request.app.state.data_dir
    return dict(exports=export.list_exports(data_dir), usage=export.usage(data_dir), format=_format(),
                writing=export.writing())


@router.get("/exports/{export_id}")
def one_export(export_id: str, request: Request):
    """One export's report, and whether its two files still have the SHA-256 it recorded."""
    return export.read_export(request.app.state.data_dir, export_id)


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    id: str = Field(pattern=r"^[A-Za-z0-9-]{1,64}$")
    step: int | None = Field(default=None, ge=0, le=1_000_000)


@router.post("/exports")
def make_export(body: ExportRequest, request: Request):
    """Export one saved adapter as the two files Workers AI's recorded rules ask for. Local:
    nothing is sent anywhere. Refused, before any file is opened, unless the adapter's
    recipe meets every recorded rule it can be checked against."""
    record = _rules()
    kind = next((item for item in _kinds() if item["id"] == body.source), None)
    if kind is None:
        raise LabError("remote_run_export_unknown_source", f"There is no kind of adapter {body.source!r}.",
                       "Choose an adapter listed on this page.", status=404)
    assessment = eligibility.assess(kind["facts"], record)
    if assessment["verdict"] != "can_export":
        failed = next(check for check in assessment["checks"] if check["outcome"] == "fail")
        name = kind["name"][0].lower() + kind["name"][1:]
        reason = REFUSALS[assessment["reason"]]
        raise LabError("remote_run_export_refused",
                       f"The {name} cannot be exported for Workers AI: {reason}. {failed['detail']}".strip(),
                       "Nothing was read or written. Only an adapter that meets every stated rule can be exported.",
                       status=409)
    reader = SOURCES.get(body.source)
    if reader is None:
        raise LabError("remote_run_export_unavailable", f"The lab cannot read a saved {kind['name'].lower()} for export yet.",
                       "Nothing was read or written.", status=409)
    adapter = reader(request.app.state, body.id, body.step)
    adapter = replace(adapter, source={**adapter.source, "name": kind["name"]})
    try:
        return export.export(request.app.state.data_dir, adapter, record)
    except export.ExportRefused as refused:
        return JSONResponse(status_code=refused.status, content={"error": {
            "code": refused.code, "message": refused.message, "hint": refused.hint, "checks": refused.checks}})
