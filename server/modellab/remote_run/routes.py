"""Train → Run elsewhere: the lab's adapters against Workers AI's recorded rules, the local
export of an eligible one (phases 1 and 2), and the deploy plan, deploy, comparison and
deletion (phase 3).

Every route here is local except three, each a POST that the person's own press sends with
the account ID and token they typed: `/exports/{id}/deploy`, `/compare` with `side`
"there", and `/deploys/{id}/delete`. Only those enter `cloudflare.connecting_allowed()`,
and, as every route that connects out, each needs the lab page's header (`require_page`).
The token is read from the body (never a header or the address), held as a `SecretStr`,
passed to the action and never written, logged or returned.
"""
from dataclasses import replace
from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from modellab.errors import LabError
from modellab.hosts import require_page
from modellab.fine_tuning import qwen_saved

from . import by_hand, cloudflare, deploys, eligibility, export, fixture, journey, lab_adapters, mistral_runs, peft_format, plan as plans
from . import rules as rules_record
from .run_here import run_here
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


@router.get("/journey")
def journey_steps(request: Request):
    """The path from training here to running there, as the lab's own list of steps, each with
    what this lab's records hold about it (phase 5). Local: it reads receipts and reports only."""
    return journey.journey(request.app.state.data_dir)


# ---------------------------------------------------------------- Mistral's files and runs (phase 4)


class Acknowledge(BaseModel):
    """The person's press: `acknowledge` must be true, and nothing else is accepted."""
    model_config = ConfigDict(extra="forbid")
    acknowledge: Literal[True]


@router.get("/mistral")
def mistral(request: Request):
    """The download's plan (files, sizes, the disk before and after), what is on disk, its
    progress, the saved Mistral runs and the commands that make one. Local: nothing is sent
    and no file's bytes are read but the receipts'."""
    data_dir = request.app.state.data_dir
    return dict(request.app.state.mistral_assets.status(), runs=mistral_runs.list_runs(data_dir),
                commands=mistral_runs.commands(data_dir))


@router.post("/mistral/download", dependencies=[Depends(require_page)])
def mistral_download(body: Acknowledge, request: Request):
    """Download Mistral's 12 pinned files through Downloads (14.5 GB). Connects out to
    huggingface.co only, on a press on Download, with no token and no account."""
    return request.app.state.mistral_assets.download()


# ---------------------------------------------------------------- export (phase 2), local only

# How to read a saved adapter of each kind into an `export.LabAdapter`, for the kinds whose
# base Workers AI accepts: the Mistral adapter (phase 4). Every other kind the lab trains is
# refused for its base before any file is opened.
SOURCES: dict = {"mistral": mistral_runs.lab_adapter}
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
    """The exports saved in the data folder (newest first), their bounds and what an export writes.
    Each export carries the commands for an upload by hand (`by_hand`), made from the record."""
    data_dir = request.app.state.data_dir
    record = _rules()
    listed = [dict(report, by_hand=by_hand.commands(report, record)) for report in export.list_exports(data_dir)]
    return dict(exports=listed, usage=export.usage(data_dir), format=_format(),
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


# ---------------------------------------------------------------- deploy plan, deploy, compare, delete (phase 3)

ACCOUNT_PATTERN = r"^[A-Za-z0-9]{1,64}$"
NO_RECORDED_RUN = ("No recorded run yet. When this part was written no real deploy to Cloudflare had been made: one needs "
                   "a Cloudflare account of your own. Until then this part shows the plan for the lab's test adapter, so the "
                   "requests can still be read.")


def _transport(request: Request):
    """The stand-in when there is one (tests, and the browser tests' lab); otherwise a real
    transport, which only the three sending routes may make."""
    found = getattr(request.app.state, "remote_run_transport", None)
    return found if found is not None else cloudflare.real_transport()


def _stand_in(request: Request) -> bool:
    """Whether this lab's requests to Cloudflare are answered by the stand-in, said on every
    reply that shows deploys, so a lab answering with it never looks like a real deploy."""
    return getattr(request.app.state, "remote_run_transport", None) is not None


def _sent_failure(error: deploys.SendFailed) -> JSONResponse:
    return JSONResponse(status_code=error.status, content={"error": {
        "code": error.code, "message": error.message, "hint": error.hint, "failure": error.failure,
        "requests": error.requests}})


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str = Field(pattern=ACCOUNT_PATTERN)


@router.post("/exports/{export_id}/plan")
def make_plan(export_id: str, body: PlanRequest, request: Request):
    """Every request a deploy of this export would send, made from the export's files as they
    are now and the recorded rules. Local: nothing is sent. The plan, with the account ID in
    its addresses, is held in memory for ten minutes so Deploy can send exactly it."""
    report, files = export.read_files(request.app.state.data_dir, export_id)
    try:
        made = plans.deploy(report, files, _rules(), body.account_id)
    except plans.PlanRefused as refused:
        raise LabError("remote_run_plan_refused", str(refused), "Nothing was sent.", status=409) from None
    deploys.hold_plan(made, body.account_id)
    return made


class DeployRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    api_token: SecretStr = Field(min_length=1, max_length=400)


@router.post("/exports/{export_id}/deploy", dependencies=[Depends(require_page)])
def deploy(export_id: str, body: DeployRequest, request: Request):
    """Send the held plan with this SHA-256 to Cloudflare: three requests, sent in the
    background and followed on `GET /deploys/{id}`. Connects out; only a press on Deploy."""
    if not export.ID.fullmatch(export_id):
        raise LabError("remote_run_export_not_found", f"There is no export {export_id!r}.", "Nothing was sent.", status=404)
    with cloudflare.connecting_allowed():
        transport = _transport(request)
    return deploys.start_deploy(request.app.state.data_dir, body.plan_sha256, body.api_token.get_secret_value(), transport,
                                export_id=export_id, stand_in=_stand_in(request))


@router.get("/deploys")
def list_deploys(request: Request):
    """The deploy records this lab keeps (no token, no account ID), newest first. Local."""
    return dict(deploys=deploys.list_records(request.app.state.data_dir), sending=deploys.sending(), stand_in=_stand_in(request),
                max_deploys=deploys.MAX_DEPLOYS,
                limits=dict(per_request_seconds=cloudflare.PER_REQUEST_SECONDS, per_action_seconds=cloudflare.PER_ACTION_SECONDS,
                            max_reply_bytes=cloudflare.MAX_REPLY_BYTES, connect_seconds=cloudflare.TIMEOUT.connect,
                            wait_seconds=cloudflare.TIMEOUT.read))


@router.get("/deploys/{record_id}")
def one_deploy(record_id: str, request: Request):
    return deploys.read_record(request.app.state.data_dir, record_id)


@router.post("/deploys/{record_id}/stop")
def stop_deploy(record_id: str, request: Request):
    """Stop a deploy before the next part it sends. Local; what was sent stays sent."""
    return deploys.stop(request.app.state.data_dir, record_id)


@router.post("/deploys/{record_id}/forget")
def forget_deploy(record_id: str, request: Request):
    """Remove the lab's record of a deploy. Local: it deletes nothing on Cloudflare."""
    return deploys.forget(request.app.state.data_dir, record_id)


class SecretRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    account_id: str = Field(pattern=ACCOUNT_PATTERN)
    api_token: SecretStr = Field(min_length=1, max_length=400)


@router.post("/deploys/{record_id}/delete", dependencies=[Depends(require_page)])
def delete_deploy(record_id: str, body: SecretRequest, request: Request):
    """Delete the deployed fine-tune from the account: list, find it by its recorded name,
    check its id, delete it. Connects out; only a press on Delete on Workers AI."""
    with cloudflare.connecting_allowed():
        transport = _transport(request)
    try:
        return deploys.delete(request.app.state.data_dir, record_id, body.account_id, body.api_token.get_secret_value(),
                              transport)
    except deploys.SendFailed as failed:
        return _sent_failure(failed)


class ComparePlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    deploy_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    prompt: str = Field(min_length=1, max_length=plans.MAX_PROMPT_BYTES)


@router.post("/compare/plan")
def compare_plan(body: ComparePlanRequest, request: Request):
    """The request Run on Workers AI would send for this prompt, with placeholders. Local."""
    record = deploys.read_record(request.app.state.data_dir, body.deploy_id)
    try:
        return plans.run(record["model_id"], record["finetune_name"], body.prompt, None)
    except plans.PlanRefused as refused:
        raise LabError("remote_run_prompt", str(refused), "Shorten the prompt.", status=422) from None


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    export_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    prompt: str = Field(min_length=1, max_length=plans.MAX_PROMPT_BYTES)
    side: str = Field(pattern=r"^(here|there)$")
    deploy_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    account_id: str | None = Field(default=None, pattern=ACCOUNT_PATTERN)
    api_token: SecretStr | None = Field(default=None, min_length=1, max_length=400)


@router.post("/compare", dependencies=[Depends(require_page)])
def compare(body: CompareRequest, request: Request):
    """Run the same prompt here (on the tiny stand-in model: local) or there (on Workers AI
    with the deployed fine-tune: connects out, only on a press on Run on Workers AI)."""
    data_dir = request.app.state.data_dir
    if body.side == "here":
        if body.api_token is not None or body.account_id is not None:
            raise LabError("remote_run_here_takes_no_token", "Run here sends nothing, so it takes no account ID or token.",
                           "Leave them out.", status=422)
        return run_here(data_dir, body.export_id, body.prompt)
    if body.deploy_id is None or body.account_id is None or body.api_token is None:
        raise LabError("remote_run_there_needs_account", "Run on Workers AI needs the deploy, your account ID and a token.",
                       "Type them, then press Run on Workers AI. Nothing was sent.", status=422)
    record = deploys.read_record(data_dir, body.deploy_id)
    if record["export_id"] != body.export_id:
        raise LabError("remote_run_deploy_other_export", "That deploy is of another export.", "Nothing was sent.", status=409)
    with cloudflare.connecting_allowed():
        transport = _transport(request)
    try:
        return deploys.run_there(data_dir, body.deploy_id, body.account_id, body.api_token.get_secret_value(), body.prompt,
                                 transport)
    except deploys.SendFailed as failed:
        return _sent_failure(failed)


def example_plan(record) -> dict:
    """The deploy plan for the lab's test adapter, with placeholders: made in memory, nothing written."""
    files = fixture.files(record)
    report = dict(id="0" * 32, source=dict(id=fixture.SOURCE_ID, step=fixture.STEP, name=fixture.NAME),
                  base=dict(model_id=record.accepted(fixture.adapter().base_repository)["model_id"]))
    return plans.deploy(report, files, record, None)


@router.get("/evidence")
def evidence(request: Request):
    """What a person with no account can read: a recorded real run when there is one (none
    yet), and the plan for the lab's test adapter, with placeholders. Local."""
    record = _rules()
    return dict(recorded=None, recorded_why=NO_RECORDED_RUN, example=dict(label=fixture.LABEL, plan=example_plan(record)),
                stand_in=_stand_in(request))


@router.get("/fake-cloudflare")
def fake_log(request: Request):
    """What the stand-in for Cloudflare was sent, without the token: only in the browser tests' lab."""
    fake = getattr(request.app.state, "remote_run_fake", None)
    if fake is None:
        raise LabError("not_found", "There is no such page.", None, status=404)
    return dict(received=fake.log(), finetunes=sorted(item["name"] for item in fake.finetunes.values()))
