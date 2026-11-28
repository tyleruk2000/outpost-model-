"""The FastAPI application: shared state, error handling and every router."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import APIRouter, FastAPI, Request

from modellab import events
from modellab.chat import routes as chat_routes
from modellab.config import available_devices, pick_device
from modellab.datasets import routes as datasets_routes
from modellab.errors import install_error_handler
from modellab.events import EventBus
from modellab.inspect import routes as inspect_routes
from modellab.kinds import registry
from modellab.kinds import routes as kinds_routes
from modellab.source import excerpts
from modellab.source import routes as source_routes
from modellab.tokenisers import routes as tokenisers_routes
from modellab.tokenisers.store import fail_interrupted_training
from modellab.training import routes as runs_routes
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker, mark_interrupted_runs

system_router = APIRouter()


@system_router.get("/api/system")
def system(request: Request) -> dict:
    return {
        "device": pick_device(),
        "devices": available_devices(),
        "torch_version": torch.__version__,
        "data_dir": str(request.app.state.data_dir),
    }


def create_app(data_dir: Path) -> FastAPI:
    """Build the app around `data_dir`, which holds all of its state and is created if missing."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        # Shutting down stops the run cleanly: it saves a checkpoint, is "stopped",
        # and can carry on next time. Waited for off the event loop, which keeps serving.
        await asyncio.to_thread(app.state.worker.shutdown)

    app = FastAPI(title="Model lab", lifespan=lifespan)
    app.state.data_dir = data_dir
    app.state.bus = EventBus()
    runs = RunStore(data_dir)
    app.state.worker = TrainingWorker(data_dir, app.state.bus, runs)
    install_error_handler(app)
    # Background work does not survive a restart; say so instead of showing it as running.
    fail_interrupted_training(data_dir)
    mark_interrupted_runs(runs)
    registry.register_builtin()
    # Read the code excerpts now, so a broken region fails here, not on a request.
    excerpts.all_excerpts()

    # Every router is registered here.
    app.include_router(system_router)
    app.include_router(events.router)
    app.include_router(datasets_routes.router)
    app.include_router(tokenisers_routes.router)
    app.include_router(kinds_routes.router)
    app.include_router(runs_routes.router)
    app.include_router(inspect_routes.router)
    app.include_router(chat_routes.router)
    app.include_router(source_routes.router)

    return app
