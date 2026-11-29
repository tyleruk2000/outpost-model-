"""Shared fixtures: every server test gets a real app on a temporary data directory."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modellab.app import create_app
from modellab.hosts import LOOPBACK_HOSTS

# The test client addresses every request to `testserver`; the loopback names stay
# allowed too, so tests can check what a browser on this machine sends.
TEST_HOSTS = (*LOOPBACK_HOSTS, "testserver")


@pytest.fixture(autouse=True)
def _datasets_read_in_the_build_thread(monkeypatch):
    """A dataset built in the background reads its files in a child process, which takes
    about a second to start; tests read in the build thread instead, except those that
    test the child (they ask for `child_reads`)."""
    from modellab.datasets import builds

    monkeypatch.setattr(builds, "READ_IN_CHILD", False)


@pytest.fixture
def child_reads(monkeypatch):
    """Background dataset builds read in a child process, as in the running lab."""
    from modellab.datasets import builds

    monkeypatch.setattr(builds, "READ_IN_CHILD", True)


@dataclass
class Lab:
    """A running app, a client for it, and the temporary data directory it owns."""

    app: FastAPI
    client: TestClient
    data_dir: Path


@pytest.fixture
def lab(tmp_path: Path):
    data_dir = tmp_path / "data"
    app = create_app(data_dir, allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        yield Lab(app=app, client=client, data_dir=data_dir)


# What the training-loop tests train on: the start of the built-in sample, which is
# small enough for a tiny model to learn by heart in a few hundred steps.
TRAIN_CHARS = 2000
VAL_CHARS = 500

# A tiny GPT run config; tests override single fields.
TINY_RUN_CONFIG = {
    "dataset_id": "000000000000",
    "tokeniser_id": "000000000000",
    "n_layer": 2,
    "n_head": 2,
    "n_embd": 64,
    "block_size": 64,
    "dropout": 0.0,
    "batch_size": 32,
    "steps": 60,
    "learning_rate": 3e-3,
    "warmup_steps": 10,
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "seed": 0,
    "sampling": "random",
    "eval_interval": 50,
    "checkpoint_interval": 250,
    "snapshot_interval": 0,
    "sample_prompt": "\n",
    "device": "cpu",
}


@pytest.fixture
def ctx_factory(tmp_path: Path):
    """Builds `TrainContext`s on one temporary `RunStore`, with the sample text and a
    character tokeniser.

    `make(run=None, *, resume_step=None, stop_after=None, **config)` returns
    `(ctx, rows)`: `rows` collects every row the loop reports (each is also written
    to the run's metrics.jsonl). Without `run` a new run is created from
    `TINY_RUN_CONFIG` updated with `config`. With `stop_after`, `should_stop` turns
    true once that step has been reported (at once for 0). The context's `data_dir`
    is the same temporary directory the `lab` fixture uses.
    """
    import torch

    from modellab.datasets.store import SAMPLE_PATH
    from modellab.kinds.base import TrainContext
    from modellab.tokenisers.char import CharTokeniser
    from modellab.training.runs import RunStore

    text = SAMPLE_PATH.read_text(encoding="utf-8")
    tokeniser = CharTokeniser.train(text)
    train_ids = torch.tensor(tokeniser.encode(text[:TRAIN_CHARS]))
    val_ids = torch.tensor(tokeniser.encode(text[TRAIN_CHARS : TRAIN_CHARS + VAL_CHARS]))
    data_dir = tmp_path / "data"
    store = RunStore(data_dir)

    def make(run=None, *, resume_step=None, stop_after=None, **config):
        if run is None:
            run = store.create("gpt", {**TINY_RUN_CONFIG, **config})
        rows: list[dict] = []

        def report(row: dict) -> None:
            store.append_metric(run.id, row)
            rows.append(row)

        def should_stop() -> bool:
            steps = [row["step"] for row in rows if row["type"] == "run.step"]
            last = steps[-1] if steps else 0
            return stop_after is not None and last >= stop_after

        ctx = TrainContext(
            run=run,
            store=store,
            data_dir=data_dir,
            tokeniser=tokeniser,
            train_ids=train_ids,
            val_ids=val_ids,
            device="cpu",
            report=report,
            wait_if_paused=lambda: None,
            should_stop=should_stop,
            resume_step=resume_step,
        )
        return ctx, rows

    return make


@pytest.fixture(scope="module")
def trained_lab(tmp_path_factory):
    """One app for each module of tests that read a trained model, so the run below is
    trained once per module. Tests may add runs to it but must not change the trained one.

    Per module rather than per session: while one app stayed alive for the whole
    session, the training tests after it ran about twice as slowly (probably the
    PyTorch thread pools of the request threads it keeps).
    """
    data_dir = tmp_path_factory.mktemp("trained") / "data"
    app = create_app(data_dir, allowed_hosts=TEST_HOSTS)
    with TestClient(app) as client:
        yield Lab(app=app, client=client, data_dir=data_dir)


@pytest.fixture(scope="module")
def trained_run(trained_lab) -> dict:
    """A tiny GPT trained for 30 steps on the sample with a character tokeniser."""
    # Imported here: test_runs_api imports this module.
    from test_runs_api import sample_config, start, wait_for_status

    config = sample_config(trained_lab, steps=30, warmup_steps=5, eval_interval=30)
    started = start(trained_lab, config)
    finished = wait_for_status(trained_lab.client, started["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    return finished


@pytest.fixture(scope="module")
def bpe_run(trained_lab) -> dict:
    """A tiny GPT trained for a few steps with a small byte-pair tokeniser (300 tokens).

    For prompts given as ids that are not the canonical encoding of their text: a
    merged token's two halves sent apart, or a byte that is half a character.
    """
    import time

    from test_runs_api import start, wait_for_status

    client = trained_lab.client
    dataset = client.post("/api/datasets", json={"name": "Sample"}).json()
    tokeniser = client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "bpe", "vocab_size": 300}).json()
    deadline = time.monotonic() + 60
    while client.get(f"/api/tokenisers/{tokeniser['id']}").json()["status"] == "training":
        assert time.monotonic() < deadline, "the byte-pair tokeniser did not finish training"
        time.sleep(0.05)
    config = {
        **TINY_RUN_CONFIG,
        "dataset_id": dataset["id"],
        "tokeniser_id": tokeniser["id"],
        "steps": 5,
        "warmup_steps": 1,
        "eval_interval": 5,
        "block_size": 16,
    }
    started = start(trained_lab, config)
    finished = wait_for_status(client, started["id"], "finished", "failed")
    assert finished["status"] == "finished", finished["error"]
    merges = client.get(f"/api/tokenisers/{tokeniser['id']}/merges").json()
    return {**finished, "merges": merges}
