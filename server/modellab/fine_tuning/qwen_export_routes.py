"""Export for an own-examples training run's save: the same three steps as the chat
lesson's export (``tuning/chat_export_jobs``), into ``qwen-export/<run>/step-<n>``.

Behind the same owner's switch and practice lab as preparation and training. Only a
completed run's save, checked against the run record, is merged. Import is the same
explicit previewed button as the lesson's; it adds one model to the person's Ollama.
"""
from fastapi import APIRouter, Request

from modellab.errors import LabError
from modellab.tuning import chat_export
from modellab.tuning.chat_export_jobs import Source
from modellab.tuning.chat_export_routes import ImportRequest, described, start
from . import qwen_saved
from .qwen_prepare_routes import PreparationRoute, _preparation, _uuid

router = APIRouter(prefix='/api/fine-tuning/qwen', tags=['qwen-examples'], route_class=PreparationRoute)


def _source(request: Request, operation_id: str, step: int):
    preparation = _preparation(request)
    status = preparation.status() if preparation is not None else None
    if preparation is None or not status['available']:
        raise LabError('qwen_training_unavailable', 'Training on your own examples is not available in this lab.',
                       'See the reasons on the page.', status=409)
    if not _uuid(operation_id):
        raise LabError('chat_export_step', 'That run or saved step has no export.', status=404)
    try:
        joined = qwen_saved.read_run(request.app.state.data_dir, operation_id)
    except (ValueError, OSError):
        joined = None
    if joined is None or joined.state != 'completed' or str(step) not in joined.record['saves']:
        raise LabError('chat_export_step', 'That run or saved step has no export.', status=404)
    return Source(chat_export.OWN_ROOT, operation_id, step), joined.record


def _adapter(request, operation_id, step):
    def read():
        return qwen_saved.read_save(request.app.state.data_dir, operation_id, str(step))[1]
    return read


def _path(request, operation_id, record, step):
    try:
        return qwen_saved._output_folder(request.app.state.data_dir, operation_id, record['child']) / f'step-{step}.safetensors'
    except ValueError:
        return None


@router.get('/training/{operation_id}/steps/{step}/export')
def own_export_status(request: Request, operation_id: str, step: int):
    source, record = _source(request, operation_id, step)
    return described(request, source, adapter_path=_path(request, operation_id, record, step))


@router.post('/training/{operation_id}/steps/{step}/export/steps/{action}', status_code=202)
def own_export_step(request: Request, operation_id: str, step: int, action: str):
    source, _ = _source(request, operation_id, step)
    return start(request, source, action, _adapter(request, operation_id, step))


@router.post('/training/{operation_id}/steps/{step}/export/ollama-preview')
def own_ollama_preview(request: Request, operation_id: str, step: int):
    source, _ = _source(request, operation_id, step)
    return chat_export.preview(request.app.state.data_dir, operation_id, step, source.root)


@router.post('/training/{operation_id}/steps/{step}/export/ollama-import')
def own_ollama_import(request: Request, operation_id: str, step: int, body: ImportRequest):
    source, _ = _source(request, operation_id, step)
    return chat_export.run_import(request.app.state.data_dir, operation_id, step, name=body.name,
                                  sha256=body.sha256, root=source.root)
