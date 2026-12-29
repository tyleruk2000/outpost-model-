"""Shared fixtures: every server test gets a real app on a temporary data directory."""

import os
import shutil
import time
from collections import namedtuple
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from filelock import ReadWriteLock

from modellab.app import create_app
from modellab.hosts import LOOPBACK_HOSTS

# The test client addresses every request to `testserver`; the loopback names stay
# allowed too, so tests can check what a browser on this machine sends.
TEST_HOSTS = (*LOOPBACK_HOSTS, "testserver")

# For the test of the tests only (test_stated_disk_free.py): when set, every free-space
# reading in this test process reports this many bytes free, as on a nearly full machine.
MACHINE_DISK_FREE_ENV = "MODELLAB_TEST_MACHINE_DISK_FREE_BYTES"

# What the GPT-2 tests tell the product is free under their own temporary directories.
# The product refuses below 6 GiB plus each attempt's budget (gpt2_training.py,
# gpt2_prepare_jobs.py, examples/standard_tools/gpt2_product/supervision.py); those files
# are source-locked and read `shutil.disk_usage` directly, so the figure is given there.
STATED_DISK_FREE_BYTES = 64 * 1024**3
STATED_DISK_TOTAL_BYTES = 128 * 1024**3


DiskUsage = namedtuple("usage", "total used free")


def _machine_disk_usage(free: int):
    def usage(path):
        return DiskUsage(2 * free, free, free)

    return usage


def pytest_configure(config):
    forced = os.environ.get(MACHINE_DISK_FREE_ENV)
    if forced:
        shutil.disk_usage = _machine_disk_usage(int(forced))
    if hasattr(config, "workerinput"):
        # Tiny models fit on one thread. Leave CPUs for the other workers and their
        # children. Respect thread counts the person running the suite chose.
        from modellab.config import apply_torch_threads, torch_threads

        for name in ("MODELLAB_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ.setdefault(name, "1")
        apply_torch_threads(torch_threads())


def pytest_xdist_auto_num_workers(config):
    """One worker per two CPUs, and at least two.

    Each worker trains tiny models on one thread; the second CPU is for the child
    processes many tests start (dataset readers, tokeniser fits, model jobs). Two
    workers on a four-CPU machine was the original measured choice; on a Mac with
    twelve CPUs six workers took the suite from about 530 to about 230 seconds.
    """
    count = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
    return max(2, (count or 2) // 2)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item):
    if not hasattr(item.config, "workerinput"):
        return (yield)

    # xdist gives each local worker a subdirectory of this invocation's basetemp.
    # Cover setup and teardown too: either can start a real training or build thread.
    directory = Path(item.config.getoption("basetemp")).parent
    lock = ReadWriteLock(directory / "timing.sqlite")
    exclusive = item.get_closest_marker("serial") is not None
    with lock.write_lock() if exclusive else lock.read_lock():
        return (yield)


@pytest.fixture(autouse=True)
def _datasets_read_in_the_build_thread(monkeypatch):
    """A dataset built in the background reads its files in a child process, which takes
    about a second to start; tests read in the build thread instead, except those that
    test the child (they ask for `child_reads`)."""
    from modellab.datasets import builds

    monkeypatch.setattr(builds, "READ_IN_CHILD", False)


# The lab allows a continued-training proof 20 seconds (training/retention/continuation.py TIMEOUT_SECONDS).
# Until lab-l23 most of that was a child process starting Python and PyTorch, about 2 seconds
# of 2.6 on the owner's Mac on 20 December 2026, and with several suites running at once the
# proof tests failed, though nothing was wrong. The child's start now has a limit of its own
# (STARTUP_SECONDS) and is not counted; the 20 seconds are still CPU work measured on the wall
# clock, with no event to wait on instead, so tests allow more; the tests of the limit itself
# shorten the child's time directly.
PROOF_TIMEOUT_UNDER_TEST = 120


@pytest.fixture(autouse=True)
def _continued_training_proofs_tolerate_a_busy_machine(monkeypatch):
    """Returns the lab's own limit, for the test that checks it is still enforced."""
    from modellab.training.retention import continuation as retention_continuation

    lab_limit = retention_continuation.TIMEOUT_SECONDS
    monkeypatch.setattr(retention_continuation, "TIMEOUT_SECONDS", PROOF_TIMEOUT_UNDER_TEST)
    return lab_limit


@pytest.fixture
def stated_disk_free(monkeypatch, tmp_path_factory):
    """Free-space readings under this test's temporary directories report
    STATED_DISK_FREE_BYTES, whatever the machine has; readings elsewhere stay real.

    A test about refusing for low space patches `shutil.disk_usage` itself, which
    replaces this; one that wraps the reading it finds gets this figure underneath."""
    machine = shutil.disk_usage
    root = Path(os.path.realpath(tmp_path_factory.getbasetemp()))

    def usage(path):
        if isinstance(path, (str, os.PathLike)) and Path(os.path.realpath(path)).is_relative_to(root):
            return DiskUsage(STATED_DISK_TOTAL_BYTES, STATED_DISK_TOTAL_BYTES - STATED_DISK_FREE_BYTES,
                             STATED_DISK_FREE_BYTES)
        return machine(path)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    return STATED_DISK_FREE_BYTES


@pytest.fixture(autouse=True)
def _gpt2_tests_state_their_free_space(request):
    """The GPT-2 product refuses to start when the disk has under 6 GiB free plus the
    attempt's budget. Its tests state the free space (see `stated_disk_free`), so they
    pass or fail the same with 4 GiB free as with 70 (lab-trd)."""
    if request.module.__name__.rpartition(".")[2].startswith("test_gpt2_"):
        request.getfixturevalue("stated_disk_free")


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


@contextmanager
def running_lab(data_dir: Path, peer: str | None = "127.0.0.1"):
    """`peer`: the client's address, as the socket gives it. The default is this computer
    ("127.0.0.1"), as every request to a lab in its default mode is (it listens on loopback):
    the gateway and the lab-wide reset answer this computer only. `None` is TestClient's own
    name ("testclient"), which the lab counts as another computer."""
    app = create_app(data_dir, allowed_hosts=TEST_HOSTS)
    with (TestClient(app) if peer is None else TestClient(app, client=(peer, 50000))) as client:
        yield Lab(app=app, client=client, data_dir=data_dir)


@pytest.fixture
def lab(tmp_path: Path):
    with running_lab(tmp_path / "data") as app:
        yield app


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
    """Each module that reads a trained model gets its own app and working files."""
    with running_lab(tmp_path_factory.mktemp("trained") / "data") as app:
        yield app


def wait_until(predicate, timeout: float, interval: float = 0.02, message: str | None = None):
    """Call ``predicate`` until it returns something truthy, and return that.

    Fails with ``message`` (or the time waited) once ``timeout`` seconds have passed;
    the predicate is always asked at least once, and once more at the deadline."""
    deadline = time.monotonic() + timeout
    while True:
        result = predicate()
        if result:
            return result
        if time.monotonic() >= deadline:
            raise AssertionError(message or f"Timed out after {timeout} seconds")
        time.sleep(interval)


def train_to_completion(lab, config, timeout: float | None = None) -> str:
    """Train `config` through the lab and return the finished run's ID; `timeout`
    replaces the runs tests' 30-second wait for a caller that measured a longer run."""
    from test_runs_api import get_run, start, wait_for, wait_for_status

    started = start(lab, config)
    if timeout is None:
        finished = wait_for_status(lab.client, started["id"], "finished", "failed")
    else:
        finished = wait_for(lambda: (run := get_run(lab.client, started["id"]))["status"] in ("finished", "failed")
                            and run, timeout=timeout)
    assert finished["status"] == "finished", finished["error"]
    return finished["id"]


def wait_for_tokeniser(lab, tokeniser_id):
    """Return a real fit's ready catalogue entry, or fail with its recorded error."""
    from modellab.tokenisers.store import get_tokeniser

    def settled():
        info = get_tokeniser(lab.data_dir, tokeniser_id)
        return info if info.status != "training" else None

    info = wait_until(settled, timeout=60)
    assert info.status == "ready", info.error
    return info


def fit_bpe_tokeniser(lab, dataset_id, size):
    """Fit a tokeniser through the production child and ready publication path."""
    from modellab.tokenisers.store import create_tokeniser

    tokeniser = create_tokeniser(lab.data_dir, lab.app.state.bus, dataset_id, "bpe", size)
    return wait_for_tokeniser(lab, tokeniser.id)


@pytest.fixture(scope="session")
def trained_files(tmp_path_factory):
    """Keep only the files from training. The app and its worker threads close here."""
    from test_runs_api import sample_config

    data_dir = tmp_path_factory.mktemp("char-model")
    with running_lab(data_dir) as lab:
        config = sample_config(lab, steps=30, warmup_steps=5, eval_interval=30)
        run_id = train_to_completion(lab, config)
    return data_dir, run_id


@pytest.fixture(scope="session")
def bpe_files(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("bpe-model")
    with running_lab(data_dir) as lab:
        client = lab.client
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
        run_id = train_to_completion(lab, config)
    return data_dir, run_id


# The small GPT the "Swap one activation" tests patch (test_interventions_job.py,
# test_interventions_routes.py, test_interventions_fixture.py): 2 layers, 2 heads, 32
# wide, a character tokeniser, 40 updates at a learning rate of 0.03 on the authored
# text (seed 91), which tells "ab cab a" from "ab cab c" by a margin gap of about 19
# (1.0 is needed). Trained once per test process and copied by each module. Measured on
# 28 December 2026 at load 60 to 65: about 140 ms an update through the lab's worker, so
# the 240 updates it once took were 34 s, past the 30-second wait; 40 take 8 to 11 s.
# The wait here is 120 s so that a machine twice as loaded still finishes.
INTERVENTION_UPDATES = 40
INTERVENTION_CONFIG = {
    "n_layer": 2, "n_head": 2, "n_embd": 32, "batch_size": 8, "steps": INTERVENTION_UPDATES,
    "learning_rate": 3e-2, "checkpoint_interval": INTERVENTION_UPDATES, "snapshot_interval": 0,
    "eval_interval": INTERVENTION_UPDATES,
}


@pytest.fixture(scope="session")
def intervention_files(tmp_path_factory):
    """A data folder with the interventions tests' trained run and a 3-update private one."""
    from test_model_targets import make_run

    folder = tmp_path_factory.mktemp("interventions-run")
    with running_lab(folder) as lab:
        run, *_ = make_run(lab, config=INTERVENTION_CONFIG, timeout=120)
        private_run, *_ = make_run(lab, private=True, config={"steps": 3}, timeout=120)
    return folder, run, private_run


# The copying task's test run ("Swap one activation", phase 4): the fixed form's dataset made
# through the lesson's own route, its character tokeniser, and a few updates through Train.
# Measured on 28 December 2026 through Train on a busy Mac (load 30 to 45), with 32 wide
# models: no model had learned to copy after 200, 400, 700 or 1,200 updates (at most 5 of
# 100 written pairs' clean answers right, none usable), so the default tests use a barely
# trained run for the paths, refusals and the probe's shape, and the run that learns
# (2,000 updates of the Tiny preset, about 2.5 to 5 minutes) is in a slow test.
COPYING_CONFIG = {"n_layer": 2, "n_head": 2, "n_embd": 32, "block_size": 32, "batch_size": 8, "steps": 20,
                  "warmup_steps": 2, "checkpoint_interval": 20, "eval_interval": 20, "snapshot_interval": 0}


def copying_run(lab, config: dict | None = None, form: str = "fixed", timeout: float = 120) -> tuple[str, dict]:
    """A run trained on the copying text made by `POST /api/interventions/copying-dataset`."""
    made = lab.client.post("/api/interventions/copying-dataset", json={"form": form, "seed": 0})
    assert made.status_code == 200, made.text
    made = made.json()
    wait_for_tokeniser(lab, made["tokeniser_id"])
    run_id = train_to_completion(lab, {**TINY_RUN_CONFIG, **(config or COPYING_CONFIG), "dataset_id": made["dataset_id"],
                                       "tokeniser_id": made["tokeniser_id"]}, timeout=timeout)
    return run_id, made


@pytest.fixture(scope="session")
def copying_files(tmp_path_factory):
    """A data folder with a barely trained run on the copying text (`COPYING_CONFIG`)."""
    folder = tmp_path_factory.mktemp("copying-run")
    with running_lab(folder) as lab:
        run_id, made = copying_run(lab)
    return folder, run_id, made


def copy_trained_run(files, lab):
    """Copy the real checkpoint, tokeniser and sample, including encoded splits.

    Some modules build indexes beside the weights. Give them independent files.
    """
    from test_runs_api import get_run

    data_dir, run_id = files
    for folder in ("runs", "datasets", "tokenisers"):
        shutil.copytree(data_dir / folder, lab.data_dir / folder, dirs_exist_ok=True)
    return get_run(lab.client, run_id)


@pytest.fixture(scope="module")
def trained_run(trained_files, trained_lab) -> dict:
    """A tiny GPT trained for 30 steps on the sample with a character tokeniser."""
    return copy_trained_run(trained_files, trained_lab)


@pytest.fixture(scope="module")
def bpe_run(bpe_files, trained_lab) -> dict:
    """A tiny GPT trained with 300 byte-pair tokens, for tests of non-canonical ids."""
    run = copy_trained_run(bpe_files, trained_lab)
    merges = trained_lab.client.get(f"/api/tokenisers/{run['config']['tokeniser_id']}/merges").json()
    return {**run, "merges": merges}
