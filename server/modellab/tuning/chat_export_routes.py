"""Export for a saved chat lesson step or own-examples save: status, the merge, convert and
reference steps run from the app (``chat_export_jobs``), and the explicit Ollama import."""
import os
import stat
from pathlib import Path

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.errors import LabError
from . import chat_export
from .chat_export_jobs import ACTIONS, MAX_ADAPTER_BYTES, ExportJobs, Source, readiness

router = APIRouter(prefix='/api/chat-tuning', tags=['chat-tuning'])


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    name: str = Field(max_length=200)
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


def export_jobs(request: Request) -> ExportJobs:
    """The app's one export job service; made again when a data reset replaced the worker."""
    state = request.app.state
    current = getattr(state, 'chat_export_jobs', None)
    assets = getattr(getattr(state, 'qwen_preparation', None), 'asset_data_dir', None) or state.data_dir
    if (current is None or current.worker is not state.worker or current.data_dir != Path(state.data_dir)
            or current.asset_data_dir != Path(assets)):
        if current is not None and current.active() is not None:
            return current
        current = state.chat_export_jobs = ExportJobs(state.data_dir, state.worker, asset_data_dir=assets)
    return current


def _saved_step(request: Request, run_id: str, step: int):
    """Refuse anything but a saved step of an existing, unarchived chat lesson run."""
    store = request.app.state.worker.store
    try:
        run = store.get(run_id, measure=False, recover_placed=False)
    except LabError:
        raise LabError('chat_export_step', 'That run or saved step has no export.', status=404) from None
    if run.kind != 'chat_tuning' or run.archived or step not in run.steps_available:
        raise LabError('chat_export_step', 'That run or saved step has no export.', status=404)
    return store


def lesson_adapter(store, run_id, step):
    """The lesson step's saved file, read once as bytes (no link, bounded)."""
    def read():
        path = store.checkpoint_path(run_id, step)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            node = os.fstat(fd)
            if not stat.S_ISREG(node.st_mode) or node.st_size > MAX_ADAPTER_BYTES:
                raise LabError('chat_export_adapter', 'This saved step cannot be read.', status=409)
            return os.pread(fd, node.st_size + 1, 0)
        finally:
            os.close(fd)
    return read


def described(request: Request, source: Source, *, adapter_ready=True, adapter_path=None):
    """The export status with what the app can run now and the latest step job."""
    jobs = export_jobs(request)
    data_dir = request.app.state.data_dir
    result = chat_export.status(data_dir, source.run_id, source.step, source.root, adapter_path)
    result['actions'] = readiness(data_dir, source, adapter_ready, sandbox=jobs.sandbox,
                                  asset_data_dir=jobs.asset_data_dir)
    result['job'] = jobs.latest(source)
    return result


def start(request: Request, source: Source, action: str, adapter):
    if action not in ACTIONS:
        raise LabError('chat_export_action', 'That export step does not exist.', status=404)
    return export_jobs(request).start(source, action, adapter)


@router.get('/runs/{run_id}/steps/{step}/export')
def export_status(request: Request, run_id: str, step: int):
    store = _saved_step(request, run_id, step)
    return described(request, Source(chat_export.ROOT_NAME, run_id, step),
                     adapter_path=store.checkpoint_path(run_id, step) if hasattr(store, 'checkpoint_path') else None)


@router.post('/runs/{run_id}/steps/{step}/export/steps/{action}', status_code=202)
def export_step(request: Request, run_id: str, step: int, action: str):
    store = _saved_step(request, run_id, step)
    return start(request, Source(chat_export.ROOT_NAME, run_id, step), action, lesson_adapter(store, run_id, step))


@router.post('/export-jobs/{job_id}/stop')
def stop_export_step(request: Request, job_id: str):
    return export_jobs(request).request_stop(job_id)


@router.post('/runs/{run_id}/steps/{step}/export/ollama-preview')
def ollama_preview(request: Request, run_id: str, step: int):
    _saved_step(request, run_id, step)
    return chat_export.preview(request.app.state.data_dir, run_id, step)


@router.post('/runs/{run_id}/steps/{step}/export/ollama-import')
def ollama_import(request: Request, run_id: str, step: int, body: ImportRequest):
    _saved_step(request, run_id, step)
    return chat_export.run_import(request.app.state.data_dir, run_id, step, name=body.name, sha256=body.sha256)
