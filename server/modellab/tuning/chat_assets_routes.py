"""Fixed authored lesson setup/actions; app owner registers access middleware."""
from fastapi import APIRouter, Request

from . import chat_lesson_contract as c

router = APIRouter(prefix='/api/chat-tuning', tags=['chat-tuning'])


@router.get('/setup', response_model=c.Setup)
def setup(request: Request):
    runs = getattr(request.app.state, "chat_runs", None)
    return runs.setup() if runs is not None else request.app.state.chat_assets.setup()


@router.post('/assets/use-local', response_model=c.AssetStatus)
def use_local(request: Request, body: c.LocalAssetRequest):
    return request.app.state.chat_assets.use_local()


@router.post('/assets/download', response_model=c.DownloadStarted)
def download(request: Request, body: c.DownloadRequest):
    return request.app.state.chat_assets.download(body)


@router.post('/prepare', response_model=c.Preparation)
def prepare(request: Request, body: c.PrepareRequest):
    return request.app.state.chat_assets.prepare(body)
