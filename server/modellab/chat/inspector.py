"""Reconstruct one local Chat decision from its recorded, retained context."""
import hashlib
import json
from threading import BoundedSemaphore

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from modellab.datasets.provenance import require_private_training_confirmation
from modellab.errors import LabError
from modellab.inspect.service import check_head
from modellab.inspect.trace import trace
from modellab.kinds.base import require_ability
from modellab.kinds.gpt_kind import GPTAdapter
from modellab.kinds.registry import load_adapter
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
    return dict(run_id=options.run_id, step=getattr(adapter, "checkpoint_step", options.step), revision=revision(adapter),
                seed=options.seed, temperature=options.temperature, top_k=options.top_k, use_cache=options.use_cache,
                max_new_tokens=options.max_new_tokens, forced=options.forced)


class ChatTrace(BaseModel):
    run_id: str
    step: int = Field(ge=0)
    revision: str = Field(pattern="^[a-f0-9]{64}$")
    ids: list[int] = Field(min_length=1, max_length=1024)
    head: int = Field(default=0, ge=0)
    confirm_private: bool = Field(default=False, strict=True)


def _verified_input(body, request):
    directory = request.app.state.data_dir
    store = RunStore(directory)
    run = store.get(body.run_id, measure=False)
    if not body.confirm_private:
        require_private_training_confirmation(run.config)
    adapter = load_adapter(directory, body.run_id, body.step, "cpu")
    require_ability(adapter, "walkthrough")
    if not isinstance(adapter, GPTAdapter):
        raise LabError("ability_unavailable", "This model does not expose the local GPT calculation.", status=409)
    try:
        with store.open_step(run, body.step) as saved:
            current = step_file_version(saved.stat())
    except FileNotFoundError:
        current = None
    if current != getattr(adapter, "checkpoint_version", None) or revision(adapter) != body.revision:
        raise LabError("chat_checkpoint_changed", "This saved step no longer matches the version recorded for this reply.",
                       "The original draw is still shown in the conversation.", status=409)
    if len(body.ids) > adapter.describe()["block_size"]:
        raise LabError("chat_window_too_long", "This input exceeds the saved model’s context window.", status=422)
    ids = prompt_ids(adapter.tokeniser, adapter.describe()["vocab_size"], None, body.ids)
    return adapter, ids


@router.post("/api/chat/check-point")
def check_point(body: ChatTrace, request: Request):
    """Check the saved revision and decode the exact private handoff for Explore's prompt box."""
    adapter, ids = _verified_input(body, request)
    return {"text": adapter.tokeniser.decode(ids)}


@router.post("/api/chat/inspect-token")
def inspect_token(body: ChatTrace, request: Request):
    """One forward pass at the final retained position; it neither samples nor updates weights."""
    if not _readers.acquire(blocking=False):
        raise LabError("chat_trace_busy", "The lab is already calculating a token’s path.",
                       "Try again when that calculation finishes.", status=409)
    try:
        return _trace_result(body, request)
    finally:
        _readers.release()


def _trace_result(body, request):
    adapter, ids = _verified_input(body, request)
    check_head(adapter, body.head)
    position = len(ids) - 1
    return {"tokens": [{"id": token, "text": adapter.tokeniser.token_text(token)} for token in ids],
            "position": position, "steps": trace(adapter, ids, position, body.head), "truncated": False}
