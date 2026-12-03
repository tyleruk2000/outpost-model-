"""Passive construction and shutdown shared by app startup and local reset."""
import time

from .chat_assets import ChatAssetService
from .chat_device_probe import check_training_device, dependency_fingerprint
from .chat_run import ChatRunService


def open_services(data_dir, worker, downloads):
    assets = ChatAssetService(data_dir, downloads=downloads)
    runs = ChatRunService(data_dir, worker, assets,
                          device_helper=check_training_device, dependencies=dependency_fingerprint)
    assets.prepare_authored = runs.prepare_authored
    return assets, runs


def close_assets(service, timeout: float = 5.0) -> None:
    """Cancel assets and await both synchronous and background writer ownership."""
    deadline = time.monotonic() + timeout
    service.close(timeout=max(0.0, deadline - time.monotonic()))
    while service.busy():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('Chat training assets are still stopping; writer ownership remains active.')
        time.sleep(min(0.01, remaining))

