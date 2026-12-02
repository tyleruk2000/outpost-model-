"""Reconstruct one local Chat decision from its recorded, retained context."""
import hashlib
import json
from contextlib import contextmanager
from threading import BoundedSemaphore
from typing import Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field

from modellab.datasets.provenance import require_private_training_confirmation
from modellab.errors import LabError
from modellab.inspect.service import check_head
from modellab.inspect.trace import trace
from modellab.kinds.base import require_ability
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.kinds.registry import read_step
from modellab.tokenisers.prompt import prompt_ids
from modellab.training.loop import step_file_version
from modellab.training.runs import RunStore

router = APIRouter()
_readers = BoundedSemaphore(1)


def revision(adapter):
    """Identify the actual loaded file version and vocabulary, including historical tokenisers."""
    version = getattr(adapter, "checkpoint_version", None)
    if version is None:
        return None
    record = [version, adapter.tokeniser.to_json()]
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def generation_record(adapter, options):
    """The effective request and saved inputs for this reply; a plugin may expose fewer internals."""
    receipt = dict(run_id=options.run_id, step=getattr(adapter, "checkpoint_step", options.step), revision=revision(adapter),
                   seed=options.seed, temperature=options.temperature, top_k=options.top_k, use_cache=options.use_cache,
                   max_new_tokens=options.max_new_tokens, forced=options.forced, native_gpt=isinstance(adapter, GPTAdapter))
    if getattr(adapter, "checkpoint_format", None) is not None:
        receipt["format"] = adapter.checkpoint_format
    return receipt


class ChatTrace(BaseModel):
    run_id: str
    step: int = Field(ge=0)
    format: Literal["checkpoint", "snapshot"] | None = None
    revision: str = Field(pattern="^[a-f0-9]{64}$")
    ids: list[int] = Field(min_length=1, max_length=1024)
    head: int = Field(default=0, ge=0)
    confirm_private: bool = Field(default=False, strict=True)


@contextmanager
def verified_chat_input(body: ChatTrace, request: Request):
    """Use the descriptor-checked save directly, with a revision check before and after each readout."""
    directory = request.app.state.data_dir
    store = RunStore(directory)
    run = store.get(body.run_id, measure=False, recover_placed=False)
    if not body.confirm_private:
        require_private_training_confirmation(run.config)
    if run.kind != "gpt":
        raise LabError("ability_unavailable", "This model does not expose the local GPT calculation.", status=409)
    options = {"format": body.format} if body.format is not None else {}
    try:
        adapter = read_step(store, run, body.step, "cpu", require_settled=True, **options)
    except (FileNotFoundError, LabError) as error:
        if body.format is not None and (isinstance(error, FileNotFoundError) or error.code == "checkpoint_not_found"):
            raise _changed() from error
        raise
    require_ability(adapter, "walkthrough")
    if not isinstance(adapter, GPTAdapter):
        raise LabError("ability_unavailable", "This model does not expose the local GPT calculation.", status=409)
    def assert_current():
        current_run = store.get(body.run_id, measure=False, recover_placed=False)
        if not body.confirm_private:
            require_private_training_confirmation(current_run.config)
        try:
            with store.open_step(current_run, body.step, require_settled=True, **options) as saved:
                current = step_file_version(saved.stat())
        except FileNotFoundError:
            current = None
        if current != getattr(adapter, "checkpoint_version", None):
            raise _changed()

    if revision(adapter) != body.revision:
        raise _changed()
    assert_current()
    if len(body.ids) > adapter.describe()["block_size"]:
        raise LabError("chat_window_too_long", "This input exceeds the saved model’s context window.", status=422)
    ids = prompt_ids(adapter.tokeniser, adapter.describe()["vocab_size"], None, body.ids)
    yield adapter, ids
    assert_current()


def _changed():
    return LabError("chat_checkpoint_changed", "This saved step no longer matches the version recorded for this reply.",
                    "The original draw is still shown in the conversation.", status=409)


@router.post("/api/chat/check-point")
def check_point(body: ChatTrace, request: Request, response: Response):
    """Check and decode the starting IDs of an explicit recorded continuation."""
    response.headers["Cache-Control"] = "no-store"
    with verified_chat_input(body, request) as (adapter, ids):
        return {"text": adapter.tokeniser.decode(ids), "arch": adapter.describe(),
                "tokens": [{"id": token, "text": adapter.tokeniser.token_text(token)} for token in ids]}


@router.post("/api/chat/inspect-token")
def inspect_token(body: ChatTrace, request: Request, response: Response):
    """One forward pass at the final retained position; it neither samples nor updates weights."""
    response.headers["Cache-Control"] = "no-store"
    if not _readers.acquire(blocking=False):
        raise LabError("chat_trace_busy", "The lab is already calculating a token’s path.",
                       "Try again when that calculation finishes.", status=409)
    try:
        return _trace_result(body, request)
    finally:
        _readers.release()


def _trace_result(body, request):
    with verified_chat_input(body, request) as (adapter, ids):
        check_head(adapter, body.head)
        position = len(ids) - 1
        return {"tokens": [{"id": token, "text": adapter.tokeniser.token_text(token)} for token in ids],
                "position": position, "steps": trace(adapter, ids, position, body.head), "truncated": False}
