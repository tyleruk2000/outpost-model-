"""Shared fixtures: every server test gets a real app on a temporary data directory."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modellab.app import create_app


@dataclass
class Lab:
    """A running app, a client for it, and the temporary data directory it owns."""

    app: FastAPI
    client: TestClient
    data_dir: Path


@pytest.fixture
def lab(tmp_path: Path):
    data_dir = tmp_path / "data"
    app = create_app(data_dir)
    with TestClient(app) as client:
        yield Lab(app=app, client=client, data_dir=data_dir)
