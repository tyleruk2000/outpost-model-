"""The machine API for runs: queue a run a control lab sent, report it, give its rows
page by page, stop it.

Every route answers only for a run the asking control lab sent (`received.owned`):
anything else, the machine's own runs included, is `404 fleet_not_yours`, and a sent run
the machine's person has since deleted is `410 fleet_run_deleted`. Answers hold only the
fields of the design's operation table, in the shapes `fleet/schemas.py` reads: no path,
no host name, no name of the machine's own datasets, tokenisers or storage locations.
"""

from pathlib import Path

from fastapi import Request
from starlette.concurrency import run_in_threadpool

from modellab.errors import LabError
from modellab.fleet import protocol, received, schemas
from modellab.fleet.peer_auth import PeerRoutes, _invalid, controller, query, query_integer, read_json
from modellab.fleet.text import clean_text
from modellab.training.environment import read_environment

routes = PeerRoutes()

KIB = 1024
MIB = 1024 * KIB
PAGE_ROWS = schemas.PAGE_ROWS
METRICS_ROW_BYTES = 4 * MIB
HARDWARE_ROW_BYTES = 1 * MIB
PAGE_SLACK = 4 * KIB
"""A page's own fields around its rows; the answer caps equal the control lab's."""

REFUSED_SETTINGS = ("dataset_id", "tokeniser_id", "token_location_id", "checkpoint_location_id", "token_read_mode")
"""GPT settings a control lab may not send: the data is named by `data`, and a control
lab cannot choose another machine's storage."""
SETTINGS = frozenset({
    "n_layer", "n_head", "n_embd", "block_size", "dropout", "batch_size", "steps", "learning_rate", "warmup_steps",
    "weight_decay", "grad_clip", "seed", "sampling", "eval_interval", "checkpoint_interval", "save_initial",
    "snapshot_interval", "sample_prompt", "device", "measure_phases", "measure_weight_updates",
    "record_layer_gradients", "use_position", "use_causal_mask", "use_residual", "use_layer_norm", "use_mlp",
    "tie_weights",
})
"""GPT settings a control lab may send, written out rather than taken from the GPT kind's
fields, so a setting added to the kind later (one naming a folder, say) is refused until
it is added here on purpose; a test fails until every field is in this list or in
`REFUSED_SETTINGS`."""
SETTLING = ("queued", "running", "paused")


# ---------------------------------------------------------------- POST runs


def _check_run_body(body: object) -> dict:
    fields = {"request_id", "name", "controller_name", "settings", "data"}
    if type(body) is not dict or body.keys() != fields:
        raise _invalid("the body must be request_id, name, controller_name, settings and data")
    if type(body["request_id"]) is not str or protocol.IDENTITY.fullmatch(body["request_id"]) is None:
        raise _invalid("request_id must be 32 lowercase hex")
    for name in ("name", "controller_name"):
        if type(body[name]) is not str:
            raise _invalid(f"{name} must be text")
    data = body["data"]
    if (type(data) is not dict or data.keys() != {"train", "validation", "tokeniser"}
            or any(type(value) is not str or protocol.HEX64.fullmatch(value) is None for value in data.values())):
        raise _invalid("data must be train, validation and tokeniser, each 64 lowercase hex")
    settings = body["settings"]
    if type(settings) is not dict:
        raise _invalid("settings must be an object")
    for key in sorted(settings, key=str):
        if key in SETTINGS:
            continue
        shown = clean_text(str(key), 64)
        if key in REFUSED_SETTINGS:
            raise _invalid(f"settings.{shown} cannot be sent to a machine")
        raise _invalid(f"settings.{shown} is not a setting of a GPT run this machine accepts")
    return body


@routes.operation("POST", "runs", request_cap=64 * KIB, answer_cap=4 * KIB)
async def create_run(request: Request) -> dict:
    """Queue one GPT run, once per request id."""
    asking = controller(request)
    body = _check_run_body(await read_json(request))
    state = request.app.state
    try:
        run_id = await run_in_threadpool(
            received.admit, state.data_dir, state.worker, controller=asking, controller_name=body["controller_name"],
            request_id=body["request_id"], name=body["name"], settings=body["settings"], data=body["data"],
            threads=state.threads,
        )
    except LabError as error:
        # Every refusal leaves the machine in words that name nothing of it, also one
        # raised by the store on the way (`run_unreadable` names the data folder).
        plain = received.plain_error(error.code, error.message, error.hint, admitting=True)
        raise LabError(plain["code"], plain["message"], plain["hint"], status=error.status) from None
    return await run_in_threadpool(_state, state, run_id)


def _state(state, run_id: str) -> dict:
    return {"run_id": run_id, "status": _sent_run(state, run_id).status}


# ---------------------------------------------------------------- reading a sent run


def _run_id(request: Request) -> str:
    run_id = request.path_params.get("run_id")
    if type(run_id) is not str or protocol.RUN_ID.fullmatch(run_id) is None:
        raise received.not_yours()
    received.owned(request.app.state.data_dir, controller(request), run_id)
    return run_id


def _sent_run(state, run_id: str):
    """The run, which the caller has checked this control lab sent."""
    try:
        return state.worker.store.get(run_id, measure=False)
    except LabError as error:
        if error.code == "run_not_found":
            raise received.run_deleted() from None
        plain = received.plain_error(error.code, error.message, error.hint, admitting=False)
        raise LabError(plain["code"], plain["message"], plain["hint"], status=error.status) from None


@routes.operation("GET", "runs/{run_id}", request_cap=0, answer_cap=64 * KIB)
def run_report(run_id: str, request: Request) -> dict:
    """Status, step, error, latest losses, hardware summary, environment, what it trained on."""
    controller(request)
    run_id = _run_id(request)
    state = request.app.state
    return report(state.data_dir, _sent_run(state, run_id))


def _checked(read, value):
    """`value` as the control lab's reader would read it, or None when it would refuse it."""
    try:
        return read(value)
    except schemas._Invalid:
        return None


def report(data_dir: Path, run) -> dict:
    losses = None
    if run.last_train_loss is not None or run.last_val_loss is not None:
        losses = _checked(schemas._losses, {"train_loss": run.last_train_loss, "val_loss": run.last_val_loss})
    summary = run.hardware_summary if isinstance(run.hardware_summary, dict) else None
    if summary is not None:
        summary = _checked(schemas._hardware_summary, {key: summary.get(key) for key in (
            "peak_rss_bytes", "peak_gpu_bytes", "mean_tokens_per_s", "duration_s", "device")})
    environment = read_environment(data_dir, run.id)
    if environment is not None:
        environment = _checked(schemas._environment, environment)
    recorded = run.config.get("trained_on") or {}
    texts = recorded.get("text_sha256") or {}
    trained_on = schemas._trained_on({
        "text_sha256": {"train": texts.get("train"), "validation": texts.get("validation")},
        "tokeniser_sha256": recorded.get("tokeniser_sha256"),
        "dataset_private": recorded.get("dataset_private"),
    })
    error = None
    if isinstance(run.error, dict):
        error = received.plain_error(run.error.get("code"), run.error.get("message"), run.error.get("hint"),
                                     admitting=False)
    return {
        "run_id": run.id,
        "status": run.status,
        "step": run.step,
        "total_steps": run.total_steps,
        "error": error,
        "losses": losses,
        "hardware_summary": summary,
        "environment": environment,
        "trained_on": trained_on,
    }


# ---------------------------------------------------------------- pages of rows


def _page(request: Request, name: str, row_bytes: int) -> dict:
    controller(request)
    if set(query(request)) != {"after"}:
        raise _invalid("the query must be after=N")
    after = query_integer(request, "after")
    run_id = _run_id(request)
    state = request.app.state
    _sent_run(state, run_id)
    try:
        rows, more = received.read_page(state.data_dir, run_id, name, after, max_rows=PAGE_ROWS, max_bytes=row_bytes)
    except received.RowTooLarge:
        raise LabError("fleet_row_too_large", "One of this run's rows is larger than a page may be.",
                       "This is a bug in the machine's lab; the run's own page on the machine shows it.",
                       status=500) from None
    except received.RowsUnreadable:
        raise LabError("metrics_unreadable", "A line of this run's records is not a whole row, so it cannot be read.",
                       "The person at this machine can see the run's page there.", status=500) from None
    return {"rows": rows, "next": after + len(rows), "more": more}


@routes.operation("GET", "runs/{run_id}/metrics", request_cap=0, answer_cap=METRICS_ROW_BYTES + PAGE_SLACK)
def metrics(run_id: str, request: Request) -> dict:
    """Rows `after + 1` onwards of the run's `metrics.jsonl`."""
    return _page(request, "metrics.jsonl", METRICS_ROW_BYTES)


@routes.operation("GET", "runs/{run_id}/hardware", request_cap=0, answer_cap=HARDWARE_ROW_BYTES + PAGE_SLACK)
def hardware(run_id: str, request: Request) -> dict:
    """Rows `after + 1` onwards of the run's `hardware.jsonl` (`run.hardware` and `run.phases`)."""
    return _page(request, "hardware.jsonl", HARDWARE_ROW_BYTES)


# ---------------------------------------------------------------- stop


@routes.operation("POST", "runs/{run_id}/stop", request_cap=0, answer_cap=4 * KIB)
def stop(run_id: str, request: Request) -> dict:
    """The machine's ordinary stop; a settled run is answered as it is."""
    controller(request)
    run_id = _run_id(request)
    state = request.app.state
    if _sent_run(state, run_id).status in SETTLING:
        try:
            state.worker.stop(run_id)
        except LabError as error:
            if error.code not in ("run_not_active", "run_not_found"):
                plain = received.plain_error(error.code, error.message, error.hint, admitting=False)
                raise LabError(plain["code"], plain["message"], plain["hint"], status=error.status) from None
    return _state(state, run_id)
