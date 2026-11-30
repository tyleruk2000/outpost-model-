"""Private, durable capture state across requests and worker restarts."""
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
