"""Private, durable capture state across requests and worker restarts."""
import errno
import os

import pytest


def test_turn_lifecycle_is_durable_and_identity_is_immutable(tmp_path):
    from modellab.recorder.capture import CaptureSession, CaptureStore

    store = CaptureStore(tmp_path / "captures")
    meta = {"model": "test-local:latest", "source_revision": "abc"}
    session = store.create("session-1", meta)
    meta["model"] = "other"
    session.begin("turn-a", "A question")
    with pytest.raises(ValueError):
        session.begin("turn-b", "Overlap")
    final = {"id": "reply-1", "sources": [{"name": "A"}]}
    session.finish("turn-a", "complete", final)
    with pytest.raises(ValueError):
        session.begin("turn-a", "Reuse")
    manifest = CaptureSession(store, "session-1").status()
    assert manifest["metadata"]["model"] == "test-local:latest"
    assert manifest["turns"][0]["outpost_result"] == final
    assert manifest["exchanges"] == []
    summary, = store.list()
    assert summary["id"] == manifest["id"]
    assert "turns" not in summary
    assert summary["turn_count"] == 1
    assert summary["exchange_count"] == 0
    assert os.stat(store.root / "session-1" / "manifest.json").st_mode & 0o077 == 0


def test_recovery_keeps_evidence_and_marks_interruption(tmp_path):
    from modellab.recorder.capture import CaptureStore

    store = CaptureStore(tmp_path / "captures")
    session = store.create("s", {"model": "local", "source_revision": "abc"})
    session.begin("t", "Question")
    store.recover()
    record = store.get("s")
    assert record["state"] == "interrupted"
    assert record["active_turn_id"] is None
    assert record["turns"][0]["state"] == "interrupted"
    store.recover()
    assert store.get("s") == record


def test_store_refuses_path_escape_and_never_deletes_link_targets(tmp_path):
    from modellab.recorder.capture import CaptureStore

    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep").write_text("private")
    store = CaptureStore(tmp_path / "captures")
    meta = {"model": "local", "source_revision": "abc"}
    for key in ("../victim", ".", "", "/tmp/thing", "s/t"):
        with pytest.raises(ValueError):
            store.create(key, meta)
    (store.root / "link").symlink_to(victim)
    with pytest.raises((ValueError, OSError)):
        store.delete("link")
    store.create("safe", meta)
    (store.root / "safe" / "inside").symlink_to(victim)
    store.delete("safe")
    assert (victim / "keep").read_text() == "private"
    store.create("other", meta)
    manifest = store.root / "other" / "manifest.json"
    manifest.unlink()
    manifest.symlink_to(victim / "keep")
    with pytest.raises((ValueError, OSError)):
        store.get("other")


def test_recovered_response_bytes_and_hardlink_refusal(tmp_path):
    from modellab.recorder.capture import CaptureStore

    store = CaptureStore(tmp_path / "recordings")
    session = store.create("s", {"model": "local", "source_revision": "abc"})
    session.begin("t", "Question")
    conn = object()
    session.attach(conn)
    exchange = session.start_exchange(conn, "POST", "/api/chat", b"request")
    exchange.headers(200)
    exchange.write(b"the available bytes")
    exchange.response.close()  # Worker exited before publishing its final manifest.
    with pytest.raises(ValueError):
        store.delete("s")
    store.recover()
    r = store.get("s")["exchanges"][0]
    assert r["state"] == "interrupted"
    with store.open_body("s", r["id"], "response") as f:
        assert f.read() == b"the available bytes"
    assert r["response_bytes"] == len(b"the available bytes")
    os.link(store.root / "s" / r["request_file"], tmp_path / "hardlink")
    with pytest.raises(ValueError):
        store.open_body("s", r["id"], "request")


def test_cancel_blocks_late_requests_until_outpost_and_old_exchange_settle(tmp_path):
    from modellab.recorder.capture import CaptureStore

    class Connection:
        def stop(self, reason):
            assert reason == "cancelled"

    store = CaptureStore(tmp_path / "captures")
    s = store.create("s", {"model": "local", "source_revision": "abc"})
    s.begin("old", "old turn")
    conn = Connection()
    s.attach(conn)
    s.cancel("old")
    with pytest.raises(ValueError):
        s.finish("old", "complete")
    with pytest.raises(ValueError):
        s.begin("next", "later")
    with pytest.raises(ValueError):
        s.attach(Connection())
    s.detach(conn)
    s.finish("old", "complete")
    s.begin("next", "later")
    with pytest.raises(ValueError):
        s.finish("old", "complete")
    assert s.status()["active_turn_id"] == "next"
    assert s.status()["turns"][0]["state"] == "cancelled"


@pytest.mark.parametrize("end", ["finish", "recover"])
def test_near_full_manifest_admits_only_turns_that_can_settle(tmp_path, monkeypatch, end):
    import json
    from modellab.recorder import capture

    store = capture.CaptureStore(tmp_path / "captures")
    sessions = [store.create(key, {"model": "local", "source_revision": "abc"})
                for key in ["s", "probe"]]
    probe = sessions[1]
    template = probe.begin("t", "x")
    wire_size = len(json.dumps(template, separators=(",", ":"))) - len("probe") + len("s")
    monkeypatch.setattr(capture, "MAX_MANIFEST_BYTES", 1024)
    s = sessions[0]
    near_full = "x" * (1024 - wire_size + 1)
    with pytest.raises(ValueError):
        s.begin("t", near_full)
    s.begin("t", "ordinary question")
    if end == "finish":
        r = s.finish("t", "complete", {"answer": "large result" * 1024})
        turn = r["turns"][0]
        assert turn["state"] == "partial" and turn["outpost_result"] is None
        assert "limit" in turn["result_error"]
    else:
        store.recover()
        assert store.get("s")["turns"][0]["state"] == "interrupted"
    store.delete("s")


def test_post_replace_sync_failure_preserves_visible_bodies_and_worker_state(tmp_path, monkeypatch):
    import stat
    from modellab.recorder.capture import CaptureStore

    store = CaptureStore(tmp_path / "captures")
    s = store.create("s", {"model": "local", "source_revision": "abc"})
    conn = object()
    s.attach(conn)
    fsync = os.fsync
    failed = False
    def fail_directory_once(fd):
        nonlocal failed
        if not failed and stat.S_ISDIR(os.fstat(fd).st_mode):
            failed = True
            raise OSError("injected directory sync failure")
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_directory_once)
    with pytest.raises(OSError):
        s.start_exchange(conn, "POST", "/api/chat", b"test bytes")
    record = store.get("s")
    assert record == s.status()
    exchange, = record["exchanges"]
    with store.open_body("s", exchange["id"], "request") as f:
        assert f.read() == b"test bytes"
    with store.open_body("s", exchange["id"], "response") as f:
        assert f.read() == b""


def test_crash_before_initial_manifest_publication_preserves_other_sessions(tmp_path):
    import subprocess
    import sys
    from modellab.recorder.capture import CaptureStore

    store = CaptureStore(tmp_path / "captures")
    store.create("healthy", {"model": "local", "source_revision": "abc"}).begin("t", "question")

    # Exit the child without unwinding finally blocks, just before the first
    # manifest rename. A raised exception would still run directory cleanup.
    code = """
import os, sys
from modellab.recorder.capture import CaptureStore
def crash(*args, **kwargs):
    os._exit(73)
os.replace = crash
CaptureStore(sys.argv[1]).create("other", {"model": "local", "source_revision": "abc"})
"""
    child = subprocess.run([sys.executable, "-c", code, str(store.root)], timeout=10)
    assert child.returncode == 73
    restarted = CaptureStore(store.root)
    assert [r["id"] for r in restarted.list()] == ["healthy"]
    restarted.recover()
    assert restarted.get("healthy")["state"] == "interrupted"


def test_scoped_recovery_changes_only_selected_session_and_refuses_invalid_ids(tmp_path):
    from modellab.recorder.capture import CaptureStore

    store = CaptureStore(tmp_path / "captures")
    for name in ("ours", "other"):
        s = store.create(name, {"model":"fixture:t", "source_revision":"rev"})
        s.begin("turn", "Question?")
    previous = store.get("other")
    store.recover("ours")
    assert store.get("ours")["turns"][0]["state"] == "interrupted"
    assert store.get("other") == previous
    (store.root / "linked").symlink_to(store.root / "other", target_is_directory=True)
    for bad in ("../other", "linked"):
        with pytest.raises((ValueError, OSError)):
            store.recover(bad)
    assert store.get("other") == previous
    store.recover()
    assert store.get("other")["turns"][0]["state"] == "interrupted"


def test_manifest_reader_reopens_replaced_inode_and_returns_published_snapshot(tmp_path, monkeypatch):
    from modellab.recorder.capture import CaptureStore
    store = CaptureStore(tmp_path/"captures")
    session = store.create("one", {"model":"fixture:local","source_revision":"fixture"})
    original = os.open
    opened = []
    def publish_before_validation(name, flags, *args, **kwargs):
        fd = original(name, flags, *args, **kwargs)
        if name == "manifest.json":
            opened.append(os.fstat(fd).st_ino)
            if len(opened) == 1:
                session.begin("new", "Published after the read opened")
                assert os.fstat(fd).st_nlink == 0
        return fd
    monkeypatch.setattr(os,"open",publish_before_validation)
    assert store.get("one")["active_turn_id"] == "new"
    assert len(opened) == 2 and opened[0] != opened[1]


@pytest.mark.parametrize("failure", ["directory", "fdopen", "fstat"])
def test_history_closes_manifest_descriptor_on_failure(tmp_path, monkeypatch, failure):
    from modellab.recorder.capture import CaptureStore

    store = CaptureStore(tmp_path / "captures")
    store.create("one", {"model": "local", "source_revision": "fixture"})
    manifest = store.root / "one" / "manifest.json"
    opened = []
    real_open, real_fstat = os.open, os.fstat

    def track_open(name, *args, **kwargs):
        fd = real_open(name, *args, **kwargs)
        if name == manifest.name:
            opened.append(fd)
        return fd

    monkeypatch.setattr(os, "open", track_open)
    if failure == "directory":
        manifest.unlink()
        manifest.mkdir()
    else:
        original = getattr(os, failure)

        def fail(fd, *args, **kwargs):
            if fd in opened:
                raise OSError(errno.EIO, failure)
            return original(fd, *args, **kwargs)

        monkeypatch.setattr(os, failure, fail)

    with pytest.raises((OSError, ValueError)) as refused:
        store.list()
    if failure != "directory":
        assert refused.value.errno == errno.EIO
    fd, = opened
    try:
        real_fstat(fd)
    except OSError as error:
        assert error.errno == errno.EBADF
    else:
        os.close(fd)
        pytest.fail(f"History left the manifest descriptor open after {failure}")


@pytest.mark.parametrize("replacement", ["hardlink","symlink","fifo","repeated"])
def test_reopened_metadata_keeps_private_file_checks_and_a_bounded_retry(tmp_path, monkeypatch, replacement):
    from modellab.recorder.capture import CaptureStore
    store = CaptureStore(tmp_path/"captures")
    store.create("one", {"model":"fixture:local","source_revision":"fixture"})
    folder = store.root/"one"
    path = folder/"manifest.json"
    outside = tmp_path/"other.json"
    content = path.read_bytes()
    outside.write_bytes(content)
    stage = folder/".new"
    attempts = []
    original = os.open
    def replace_during_open(name, flags, *args, **kwargs):
        if name == "manifest.json":
            attempts.append(name)
            assert len(attempts) <= 8, "Metadata opens must stop retrying."
        fd = original(name, flags, *args, **kwargs)
        if name == "manifest.json" and (len(attempts) == 1 or replacement == "repeated"):
            if replacement == "hardlink":
                os.link(outside,stage)
            elif replacement == "symlink":
                stage.symlink_to(outside)
            elif replacement == "fifo":
                os.mkfifo(stage)
            else:
                stage.write_bytes(content)
            os.replace(stage,path)
            assert os.fstat(fd).st_nlink == 0
        return fd
    monkeypatch.setattr(os,"open",replace_during_open)
    with pytest.raises((OSError,ValueError)):
        store.get("one")
    assert len(attempts) >= 2
    if replacement != "repeated":
        assert len(attempts) == 2


def test_raw_body_does_not_reopen_an_unlinked_inode(tmp_path, monkeypatch):
    from modellab.recorder.capture import CaptureStore
    store = CaptureStore(tmp_path/"captures")
    store.create("one", {"model":"fixture:local","source_revision":"fixture"})
    body = store.root/"one"/"exchange.response"
    body.write_bytes(b"first")
    replacement = body.with_suffix(".new")
    replacement.write_bytes(b"second")
    original = os.open
    calls = []
    def replace_before_validation(name, flags, *args, **kwargs):
        fd = original(name, flags, *args, **kwargs)
        if name == body.name:
            calls.append(name)
            if len(calls) == 1:
                os.replace(replacement,body)
        return fd
    monkeypatch.setattr(os,"open",replace_before_validation)
    with pytest.raises(ValueError):
        store.open_body("one","exchange","response")
    assert calls == [body.name]
