"""Only a settled writable host may release a managed practice catalogue."""
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import pytest
from fastapi.testclient import TestClient

from conftest import Lab, TEST_HOSTS
from modellab import app as app_module
from modellab.catalogue import admission
from modellab.errors import LabError
from modellab.lab import open_lab
from modellab.training import loop
from test_initial_checkpoint import small_config
from test_model_debugger_jobs import actual_capture, native_runs  # noqa: F401
from test_runs_api import start


@pytest.fixture
def root(tmp_path):
    from modellab.downloads.safefs import Folder

    parent = Path("/dev/shm") if sys.platform == "linux" else tmp_path
    with TemporaryDirectory(dir=parent if parent.is_dir() else tmp_path) as temporary:
        path = Path(temporary).resolve() / "managed"
        path.mkdir()
        with Folder.anchored(path) as opened:
            try:
                admission.require_local(opened)
            except admission.AdmissionUnavailable:
                pytest.skip("A known local filesystem is needed for managed admission")
        admission.enrol(path)
        yield path


@pytest.mark.parametrize("foreign", ["owner", "reader"])
def test_admission_precedes_any_eager_recovery(root, foreign, monkeypatch):
    temp = root / "runs" / "abcd12345678" / "metrics.tmp"
    temp.parent.mkdir(parents=True)
    temp.write_text("pending")
    calls = []
    monkeypatch.setattr(app_module.StorageService, "recover", lambda self: calls.append("recovery"))
    with getattr(admission, foreign)(root):
        with pytest.raises(LabError) as problem:
            app_module.create_app(root, allowed_hosts=TEST_HOSTS)
        assert problem.value.code == "retention_busy"
    assert not calls and temp.read_text() == "pending"


def test_failed_constructor_and_explicit_unstarted_close_release_election(root, monkeypatch):
    class Failed(Exception):
        pass

    def fail(self):
        raise Failed

    with monkeypatch.context() as patch:
        patch.setattr(app_module.StorageService, "recover", fail)
        with pytest.raises(Failed):
            app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    with pytest.raises(admission.AdmissionBusy):
        admission.owner(root)
    app.state.close_unstarted()
    app.state.close_unstarted()
    with admission.owner(root):
        pass
    with pytest.raises(LabError) as problem:
        with TestClient(app):
            pass
    assert problem.value.code == "retention_closed"


def test_real_training_thread_keeps_ownership_after_shutdown_timeout(root, monkeypatch):
    entered, finish = threading.Event(), threading.Event()
    original = loop.training_step
    def block(*args):
        entered.set()
        assert finish.wait(20)
        return original(*args)

    monkeypatch.setattr(loop, "training_step", block)
    monkeypatch.setattr(app_module, "STOP_RUN_SECONDS", 0.025)
    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    try:
        with TestClient(app) as client:
            lab = Lab(app, client, root)
            run_id = start(lab, small_config(lab))["id"]
            assert entered.wait(5)
            with pytest.raises(LabError) as problem:
                with open_lab(root)._training_worker():
                    pass
            assert problem.value.code == "retention_busy"
        with pytest.raises(admission.AdmissionBusy):
            admission.owner(root)
    finally:
        finish.set()
    deadline = time.monotonic() + 8
    while True:
        try:
            elected = admission.owner(root)
        except admission.AdmissionBusy:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        else:
            elected.close()
            break
    assert any((root / "runs" / run_id / "checkpoints").glob("step_*.pt"))


def test_managed_reset_respects_an_independent_reader(root):
    from test_reset_data import preview, reset

    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    # From this computer: the reset answers no other (test_gateway_local_only.py).
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        lab = Lab(app, client, root)
        result = client.post("/api/datasets", json={"name": "Practice"})
        dataset_id = result.json()["id"]
        path = root / "datasets" / dataset_id / "info.json"
        before = path.read_bytes()
        plan = preview(lab)
        with admission.reader(root):
            refused = reset(lab, plan)
            assert refused.status_code == 409, refused.text
            assert refused.json()["error"]["code"] == "retention_busy"
            assert path.read_bytes() == before
        assert reset(lab).status_code == 200
        assert not path.exists()


def test_debugger_worker_keeps_host_after_cancelled_timed_shutdown(root, monkeypatch):
    from contextlib import contextmanager

    from modellab.inspect.model_debugger_jobs import CaptureJobs

    entered, finish = threading.Event(), threading.Event()

    def produce(request, check, phase):
        entered.set()
        assert finish.wait(10)
        check()

    @contextmanager
    def admit():
        yield produce

    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    jobs = CaptureJobs(admit)
    app.state.debugger_jobs = jobs
    stop = jobs.shutdown
    monkeypatch.setattr(jobs, "shutdown", lambda: stop(timeout=0.025))
    try:
        with TestClient(app) as client:
            payload = {"source": {"run_id": "123456abcdef", "step": 0, "expected_revision": "0" * 64,
                                  "confirm_private": False},
                       "probe": {"name": "tok_emb.weight", "row": 0, "column": 0, "rows": 1, "columns": 1,
                                 "batch_row": 0, "position": 0, "layer": 0, "head": 0}}
            launched = client.post("/api/model-debugger/start", json=payload)
            assert launched.status_code == 202, launched.text
            assert entered.wait(5)
        with pytest.raises(admission.AdmissionBusy):
            admission.owner(root)
    finally:
        finish.set()
        stop(timeout=2)
    with admission.owner(root):
        assert not jobs.occupied


def test_failed_thread_launch_releases_the_reserved_work(root, monkeypatch):
    from modellab.catalogue import owner as catalogue_owner

    host = catalogue_owner.elect(root)
    thread = threading.Thread(target=lambda: None)

    def unavailable():
        raise RuntimeError("thread launch refused")

    monkeypatch.setattr(thread, "start", unavailable)
    with host.active(), pytest.raises(RuntimeError, match="launch refused"):
        catalogue_owner.start_thread(thread)
    host.close()
    with admission.owner(root):
        pass


def test_cancelled_offload_holds_owner_until_actual_return(root):
    import asyncio

    from modellab.catalogue import owner as catalogue_owner

    start, finish, returned = threading.Event(), threading.Event(), threading.Event()
    host = catalogue_owner.elect(root)

    def use_root():
        start.set()
        assert finish.wait(10)
        returned.set()

    async def check():
        try:
            with host.active():
                task = asyncio.create_task(catalogue_owner.run_in_threadpool(use_root))
                assert await asyncio.to_thread(start.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            host.close()
            with pytest.raises(admission.AdmissionBusy):
                admission.owner(root)
        finally:
            finish.set()
        assert await asyncio.to_thread(returned.wait, 5)

    asyncio.run(check())
    deadline = time.monotonic() + 5
    while True:
        try:
            with admission.owner(root):
                return
        except admission.AdmissionBusy:
            assert time.monotonic() < deadline
            time.sleep(.005)


def test_closed_host_refuses_direct_owned_lab_reads(root):
    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    owned = app.state.lab
    assert owned.runs() == []
    app.state.close_unstarted()
    with pytest.raises(LabError) as caught:
        owned.runs()
    assert caught.value.code == "retention_closed"


# Liveness bounds only, generous because a spawned child imports the lab, which took
# 6 to 7 seconds on a loaded Mac (18 December 2026). The child holds the owner until
# `finish` is set; it must outlive the second process that checks it is busy.
_SPAWN_SECONDS = 60


def _wait_in_spawned_child(entered, finish):
    entered.set()
    finish.wait(3 * _SPAWN_SECONDS)


def test_owner_survives_actual_spawned_child_and_blocks_another_process(root):
    import multiprocessing
    import os
    import subprocess
    import sys
    from pathlib import Path

    from modellab.catalogue import owner as catalogue_owner

    program = """
from pathlib import Path
import sys
from modellab.catalogue import admission
try:
    with admission.owner(Path(sys.argv[1])):
        print("elected")
except admission.AdmissionBusy:
    print("busy")
"""
    command = [sys.executable, "-c", program, str(root)]
    environment = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    ctx = multiprocessing.get_context("spawn")
    entered, finish = ctx.Event(), ctx.Event()
    process = ctx.Process(target=_wait_in_spawned_child, args=(entered, finish))
    host = catalogue_owner.elect(root)
    try:
        with host.active():
            process.start()
            assert entered.wait(_SPAWN_SECONDS)
            catalogue_owner.retain_child(process)
        host.close()
        result = subprocess.run(command, env=environment, text=True, capture_output=True, timeout=_SPAWN_SECONDS,
                                check=True)
        assert result.stdout.strip() == "busy"
    finally:
        finish.set()
        process.join(_SPAWN_SECONDS)
        if process.is_alive():
            process.kill()
            process.join()
    result = subprocess.run(command, env=environment, text=True, capture_output=True, timeout=_SPAWN_SECONDS, check=True)
    assert result.stdout.strip() == "elected"


def test_cancelled_sync_foreground_request_retains_actual_worker(root):
    import asyncio

    from httpx import ASGITransport, AsyncClient

    entered, finish, worker_done = threading.Event(), threading.Event(), threading.Event()
    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)

    @app.get("/api/practice/held-foreground")
    def work():
        entered.set()
        assert finish.wait(10)
        worker_done.set()
        return {"finished": True}

    app.router.routes.insert(0, app.router.routes.pop())

    async def check():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            task = asyncio.create_task(client.get("/api/practice/held-foreground"))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                app.state.close_unstarted()
                with pytest.raises(admission.AdmissionBusy):
                    admission.owner(root)
            finally:
                finish.set()
            assert await asyncio.to_thread(worker_done.wait, 5)

    asyncio.run(check())
    deadline = time.monotonic() + 5
    while True:
        try:
            with admission.owner(root):
                return
        except admission.AdmissionBusy:
            assert time.monotonic() < deadline
            time.sleep(.005)


def test_reset_rechecks_under_storage_lock_and_reopens_downloads_on_refusal(root, monkeypatch):
    from modellab import reset_data
    from test_reset_data import preview, reset

    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    # From this computer: the reset answers no other (test_gateway_local_only.py).
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        lab = Lab(app, client, root)
        assert client.post("/api/datasets", json={"name": "Practice"}).status_code == 200
        plan = preview(lab)
        info, = (root / "datasets").rglob("info.json")
        original_inventory = reset_data._inventory
        calls = 0

        def changed(data_dir):
            nonlocal calls
            calls += 1
            if calls == 2:
                info.write_bytes(info.read_bytes() + b"\n")
            return original_inventory(data_dir)

        with monkeypatch.context() as patch:
            patch.setattr(reset_data, "_inventory", changed)
            refused = reset(lab, plan)
        assert refused.status_code == 409 and refused.json()["error"]["code"] == "reset_preview_changed"
        assert info.is_file() and not app.state.downloads._closed
        assert client.get("/api/downloads").status_code == 200
        assert reset(lab).status_code == 200


def test_teardown_waits_for_the_admitted_reset(root):
    import asyncio

    from modellab.catalogue import owner as catalogue_owner

    reset_entered, release_reset, teardown_entered = (threading.Event() for _ in range(3))
    host = catalogue_owner.elect(root)

    def reset_work():
        with host.active(), host.quiesce():
            reset_entered.set()
            assert release_reset.wait(10)

    async def shutdown_work():
        async with host.teardown():
            teardown_entered.set()

    async def check():
        reset = threading.Thread(target=reset_work)
        reset.start()
        try:
            assert await asyncio.to_thread(reset_entered.wait, 5)
            teardown = asyncio.create_task(shutdown_work())
            deadline = time.monotonic() + 5
            while not host._closed:
                assert time.monotonic() < deadline
                await asyncio.sleep(0)
            assert not teardown.done() and not teardown_entered.is_set()
            with pytest.raises(admission.AdmissionBusy):
                admission.owner(root)
            with pytest.raises(LabError) as caught:
                with host.active():
                    pass
            assert caught.value.code == "retention_closed"
        finally:
            release_reset.set()
            await asyncio.to_thread(reset.join, 4)
        await asyncio.wait_for(teardown, timeout=4)

    asyncio.run(check())
    assert teardown_entered.is_set()
    with admission.owner(root):
        pass


def test_cancelled_ready_claim_keeps_host_until_claim_releases(root, actual_capture):
    import asyncio
    from contextlib import contextmanager

    from httpx import ASGITransport, AsyncClient

    from modellab.inspect.model_debugger_jobs import CaptureJobs, CompletedCapture

    ask, capture = actual_capture
    entered, finish, returned = (threading.Event() for _ in range(3))

    def verify_source():
        entered.set()
        assert finish.wait(10)
        returned.set()

    @contextmanager
    def admit():
        def produce(request, check, phase):
            return CompletedCapture(capture, verify_source)
        yield produce

    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    jobs = CaptureJobs(admit)
    app.state.debugger_jobs = jobs

    async def check():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            launch = await client.post("/api/model-debugger/start", json=ask.model_dump(mode="json"))
            assert launch.status_code == 202, launch.text
            payload = {"source": ask.source.model_dump(), "token": launch.json()["token"]}
            deadline = time.monotonic() + 5
            while jobs._job.phase != "ready":
                assert time.monotonic() < deadline
                await asyncio.sleep(.005)
            task = asyncio.create_task(client.post("/api/model-debugger/status", json=payload))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                app.state.close_unstarted()
                with pytest.raises(admission.AdmissionBusy):
                    admission.owner(root)
            finally:
                finish.set()
            assert await asyncio.to_thread(returned.wait, 5)
            while jobs.occupied:
                assert time.monotonic() < deadline
                await asyncio.sleep(.005)

    try:
        asyncio.run(check())
    finally:
        jobs.shutdown()
    deadline = time.monotonic() + 5
    while True:
        try:
            with admission.owner(root):
                return
        except admission.AdmissionBusy:
            assert time.monotonic() < deadline
            time.sleep(.005)


def test_independent_lab_stays_external_inside_an_owned_task(root):
    from modellab.kinds import registry
    from test_runs_api import wait_for_status

    app = app_module.create_app(root, allowed_hosts=TEST_HOSTS)
    host = app.state.lab._host
    with TestClient(app) as client:
        lab = Lab(app, client, root)
        run_id = start(lab, small_config(lab))["id"]
        wait_for_status(client, run_id, "finished")
        with host.exclusive():
            with host.active():
                outside = open_lab(root)
                for read in (outside.runs, lambda: outside.load(run_id, 2)):
                    with pytest.raises(LabError) as refused:
                        read()
                    assert refused.value.code == "retention_busy"
                loaded = registry.load_adapter(root, run_id, 2, host_owned=True)
                assert loaded.checkpoint_step == 2
            # The opt-in argument cannot create authority without a real host task.
            with pytest.raises(LabError) as refused:
                registry.load_adapter(root, run_id, 2, host_owned=True)
            assert refused.value.code == "retention_busy"


def test_rejected_async_dispatch_releases_unclaimed_work(root):
    import asyncio

    from modellab.catalogue import owner as catalogue_owner

    host = catalogue_owner.elect(root)
    queued = []
    touched = []

    async def rejected(function):
        queued.append(function)
        raise RuntimeError("dispatch failed before the worker could claim")

    async def check():
        with host.active(), pytest.raises(RuntimeError, match="before the worker could claim"):
            await catalogue_owner._offload(rejected, lambda: touched.append(True), (), {})

    asyncio.run(check())
    host.close()
    with admission.owner(root):
        delayed, = queued
        delayed()
    assert not touched
