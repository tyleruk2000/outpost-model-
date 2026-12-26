"""Subprocess admission with strict frames, no inherited credentials and bounded teardown."""

import ast
import selectors
import sys
import time

import pytest

from modellab.embeddings import optional
from modellab.errors import LabError
from test_retention_host import root as managed_root  # noqa: F401

RUN = "123456789abc"
WORKER = """
import json
import os
import sys
import time

mode = MODE
for raw in sys.stdin.buffer:
    request = json.loads(raw)
    op = request["op"]
    reply = {key: request[key] for key in ("version", "op", "run_id", "request_id", "expected_step")}
    reply.update(status="ok", completed_step=request["expected_step"] + (op == "update"), result={})
    if op == "ready":
        reply["result"] = {
            "isolated": sys.flags.isolated == 1,
            "no_site_env": os.getenv("PYTHONPATH") is None,
            "no_key": os.getenv("OPENAI_API_KEY") is None,
            "offline": os.getenv("HF_HUB_OFFLINE") == "1",
            "local_cache": os.getenv("HF_HOME", "").startswith(os.getcwd() + "/"),
        }
    if mode == "wrong_id":
        reply["request_id"] = "0" * 32
    if mode == "wrong_step":
        reply["completed_step"] += 1
    if mode == "boolean_version":
        reply["version"] = True
    if mode == "too_large":
        sys.stdout.buffer.write(b"x" * 65537)
        sys.stdout.flush()
        time.sleep(10)
        break
    if mode == "partial":
        sys.stdout.buffer.write(b'{"version":1')
        break
    if mode == "slow":
        from pathlib import Path
        Path("entered").write_text(str(os.getpid()))
        time.sleep(10)
    frame = json.dumps(reply)
    if mode == "duplicate_key":
        frame = frame.replace('{"version":', '{"version":1,"version":')
    if mode == "nonfinite":
        frame = frame.replace('"result": {', '"result": {"bad": NaN,')
    if mode == "duplicate_frame":
        sys.stdout.write(frame + "\\n" + frame + "\\n")
        sys.stdout.flush()
        break
    sys.stdout.write(frame + "\\n")
    sys.stdout.flush()
    if op == "close":
        break
"""


def fake_worker(tmp_path, monkeypatch, mode):
    """Register a disposable fixed launcher for this process integration test."""
    programme = tmp_path / "test_worker.py"
    programme.write_text("MODE = " + repr(mode) + "\n" + WORKER)
    monkeypatch.setattr(optional, "_WORKER", programme)
    monkeypatch.setenv("MODELLAB_MINILM_PYTHON", sys.executable)
    monkeypatch.setenv("OPENAI_API_KEY", "test sentinel")
    monkeypatch.setenv("PYTHONPATH", "canary")


def test_checked_in_optional_worker_can_be_parsed_before_the_optional_runtime_is_installed():
    ast.parse(optional._WORKER.read_bytes(), filename=str(optional._WORKER), feature_version=(3, 13))


def test_one_process_completes_whole_commands_in_a_private_offline_workspace(tmp_path, monkeypatch):
    fake_worker(tmp_path, monkeypatch, "good")
    with optional.MiniLMSession(tmp_path, RUN) as session:
        root = session.root
        assert root.is_dir() and root.stat().st_mode & 0o777 == 0o700
        assert session.exchange("ready", 0) == {
            "isolated": True, "no_site_env": True, "no_key": True, "offline": True, "local_cache": True,
        }
        assert session.exchange("start", 0) == {}
        assert session.exchange("update", 0) == {}
        assert session.exchange("save", 1) == {}
        assert session.exchange("close", 1) == {}
    assert not root.exists()


@pytest.mark.parametrize("mode", [
    "wrong_id", "wrong_step", "boolean_version", "too_large", "partial", "duplicate_key", "nonfinite",
    "duplicate_frame",
])
def test_invalid_worker_reply_is_refused_and_session_is_reaped(tmp_path, monkeypatch, mode):
    fake_worker(tmp_path, monkeypatch, mode)
    with optional.MiniLMSession(tmp_path, RUN) as session:
        with pytest.raises(LabError) as rejected:
            session.exchange("start", 0)
        assert rejected.value.code == "minilm_protocol"
        assert session._process.poll() is not None
        with pytest.raises(LabError):
            session.exchange("update", 0)


def test_deadline_and_cancellation_reap_inflight_child(tmp_path, monkeypatch):
    fake_worker(tmp_path, monkeypatch, "slow")
    with optional.MiniLMSession(tmp_path, RUN) as session:
        with pytest.raises(LabError) as expired:
            session.exchange("start", 0, timeout=0.05)
        assert expired.value.code == "minilm_timeout"
        assert session._process.poll() is not None
    with optional.MiniLMSession(tmp_path, RUN) as session:
        started = time.monotonic()

        def check_stop():
            if time.monotonic() - started > 0.05:
                raise InterruptedError

        with pytest.raises(InterruptedError):
            session.exchange("start", 0, check_stop=check_stop)
        assert session._process.poll() is not None


def test_missing_configured_runtime_refuses_without_allocating_job_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_MINILM_PYTHON", str(tmp_path / "absent"))
    with pytest.raises(LabError) as missing:
        optional.MiniLMSession(tmp_path, RUN)
    assert missing.value.code == "minilm_runtime"
    assert list(tmp_path.iterdir()) == []


def test_expires_a_reply_delivered_after_the_deadline(tmp_path, monkeypatch):
    fake_worker(tmp_path, monkeypatch, "good")

    class LateReadable(selectors.DefaultSelector):
        def select(self, timeout=None):
            ready = super().select(timeout)
            if any(key.events & selectors.EVENT_READ for key, _ in ready):
                time.sleep(0.15)
            return ready

    monkeypatch.setattr(optional.selectors, "DefaultSelector", LateReadable)
    with optional.MiniLMSession(tmp_path, RUN) as session:
        with pytest.raises(LabError) as expired:
            session.exchange("ready", 0, timeout=0.1)
        assert expired.value.code == "minilm_timeout"
        assert session._process.poll() is not None


def test_live_minilm_child_retains_managed_owner_after_its_caller_settles(tmp_path, managed_root, monkeypatch):
    from modellab.catalogue import admission as catalogue_admission, owner as catalogue_owner

    fake_worker(tmp_path, monkeypatch, "good")
    root = managed_root
    host = catalogue_owner.elect(root)
    assert host is not None
    with host.active():
        session = optional.MiniLMSession(root, RUN)
        try:
            session.exchange("ready", 0)
        except BaseException:
            session.close()
            raise
    process = session._process
    workspace = session.root
    try:
        host.close()
        assert process.poll() is None
        assert optional.active_session_count(root) == 1
        with pytest.raises(catalogue_admission.AdmissionBusy):
            with catalogue_admission.owner(root):
                pass
    finally:
        session.close()
        host.close()
    assert process.poll() is not None and not workspace.exists()
    assert optional.active_session_count(root) == 0
    with catalogue_admission.owner(root):
        pass



def test_managed_shutdown_retains_owner_until_its_minilm_session_is_disposed(tmp_path, managed_root, monkeypatch):
    from conftest import running_lab
    from modellab import app as app_module
    from modellab.catalogue import admission as catalogue_admission

    fake_worker(tmp_path, monkeypatch, "good")

    def stop(data_dir, *, include_training=True):
        optional.stop_local_sessions(data_dir, include_training=include_training, timeout=0.02)

    monkeypatch.setattr(app_module, "stop_local_sessions", stop)
    session = None
    try:
        with running_lab(managed_root) as lab:
            host = lab.app.state.worker._host
            assert host is not None
            with host.active():
                session = optional.MiniLMSession(managed_root, RUN)
                session.exchange("ready", 0)
            assert session._process.poll() is None
        assert session._process.poll() is not None
        assert session.root.is_dir()
        assert optional.active_session_count(managed_root) == 1
        with pytest.raises(catalogue_admission.AdmissionBusy):
            with catalogue_admission.owner(managed_root):
                pass
    finally:
        if session is not None:
            session.close()
    assert not session.root.exists()
    assert optional.active_session_count(managed_root) == 0
    with catalogue_admission.owner(managed_root):
        pass


def test_optional_export_command_is_bounded_and_counts_until_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_MINILM_PYTHON", str(tmp_path / "reader-not-used"))
    with optional.MiniLMExportSession(tmp_path, RUN) as session:
        root = session.root
        assert optional.active_session_count(tmp_path) == 1
        result = session.run_command([sys.executable, "-B", "-c", "print('complete')"], timeout=1)
        assert result == b"complete\n"
        with pytest.raises(LabError, match="returned invalid evidence"):
            session.run_command([sys.executable, "-B", "-c", "print('X' * 100000)"], timeout=1)
        with pytest.raises(LabError, match="time limit"):
            session.run_command([sys.executable, "-B", "-c", "import time; time.sleep(2)"], timeout=0.05)
        assert session._process is None
    assert not root.exists() and optional.active_session_count(tmp_path) == 0
