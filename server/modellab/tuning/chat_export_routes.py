"""Export status for a saved chat lesson step, and the explicit Ollama import."""
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.errors import LabError
from . import chat_export

router = APIRouter(prefix='/api/chat-tuning', tags=['chat-tuning'])


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(max_length=200)
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


def _saved_step(request: Request, run_id: str, step: int):
    """Refuse anything but a saved step of an existing, unarchived chat lesson run."""
    store = request.app.state.worker.store
    try:
        run = store.get(run_id, measure=False, recover_placed=False)
    except LabError:
        raise LabError('chat_export_step', 'That run or saved step has no export.', status=404) from None
    if run.kind != 'chat_tuning' or run.archived or step not in run.steps_available:
        raise LabError('chat_export_step', 'That run or saved step has no export.', status=404)


@router.get('/runs/{run_id}/steps/{step}/export')
def export_status(request: Request, run_id: str, step: int):
    _saved_step(request, run_id, step)
    return chat_export.status(request.app.state.data_dir, run_id, step)


@router.post('/runs/{run_id}/steps/{step}/export/ollama-preview')
def ollama_preview(request: Request, run_id: str, step: int):
    _saved_step(request, run_id, step)
    return chat_export.preview(request.app.state.data_dir, run_id, step)


@router.post('/runs/{run_id}/steps/{step}/export/ollama-import')
def ollama_import(request: Request, run_id: str, step: int, body: ImportRequest):
    _saved_step(request, run_id, step)
    return chat_export.run_import(request.app.state.data_dir, run_id, step, name=body.name, sha256=body.sha256)
