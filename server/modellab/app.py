"""The FastAPI application: shared state, error handling and every router."""

from pathlib import Path

import torch
from fastapi import APIRouter, FastAPI, Request

from modellab import events
from modellab.config import available_devices, pick_device
from modellab.datasets import routes as datasets_routes
from modellab.errors import install_error_handler
from modellab.events import EventBus
from modellab.kinds import registry
from modellab.kinds import routes as kinds_routes
from modellab.tokenisers import routes as tokenisers_routes
from modellab.tokenisers.store import fail_interrupted_training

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

    app = FastAPI(title="Model lab")
    app.state.data_dir = data_dir
    app.state.bus = EventBus()
    install_error_handler(app)
    # Background work does not survive a restart; say so instead of showing it as running.
    fail_interrupted_training(data_dir)
    registry.register_builtin()

    # Every router is registered here.
    app.include_router(system_router)
    app.include_router(events.router)
    app.include_router(datasets_routes.router)
    app.include_router(tokenisers_routes.router)
    app.include_router(kinds_routes.router)

    return app
