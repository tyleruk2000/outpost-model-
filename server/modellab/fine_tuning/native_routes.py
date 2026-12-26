"""Explicit preview and start actions for a verified saved native GPT."""

import asyncio
from contextlib import suppress
from dataclasses import asdict
from threading import Event

from fastapi import APIRouter, Request

from modellab.fine_tuning import native
from modellab.inspect.model_state_routes import ModelStateRoute
from modellab.catalogue.owner import run_in_threadpool

router = APIRouter(prefix="/api/fine-tuning/native", route_class=ModelStateRoute)


async def _perform(request, operation, *args):
    cancelled = Event()

    async def watch_connection():
        while (await request.receive())["type"] != "http.disconnect":
            pass
        cancelled.set()

    watcher = asyncio.create_task(watch_connection())
    try:
        return await run_in_threadpool(operation, *args, cancelled.is_set)
    finally:
        cancelled.set()
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher


@router.post("/preview")
async def preview(body: native.PreviewRequest, request: Request):
    return await _perform(request, native.preview, request.app.state.data_dir, body)


@router.post("/runs")
async def start(body: native.StartRequest, request: Request):
    run = await _perform(request, native.start, request.app.state.worker, body)
    return asdict(run)
