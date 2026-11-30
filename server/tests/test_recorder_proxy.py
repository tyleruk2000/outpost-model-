"""Wire protocol fixtures. These responses are test data, never model evidence."""
import http.client
import json
import socket
import socketserver
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest


MODEL = "fixture:local"
BODY = b'{ "model": "fixture:local", "messages": [{"role":"tool","content":"ok"}], "options":{"num_ctx":18000}, "tools": [], "stream":true }'
FIRST = '{"message":{"content":"café"},"done":false}\n'.encode()
LAST = b'{"done":true,"done_reason":"stop","prompt_eval_count":4,"eval_count":2}\n'


@contextmanager
def wire(tmp_path, responder):
    from modellab.recorder.capture import CaptureStore
    from modellab.recorder.proxy import RecorderServer

    calls = []

    class Upstream(socketserver.StreamRequestHandler):
        def handle(self):
            method, target, _ = self.rfile.readline().split()
            headers = http.client.parse_headers(self.rfile)
            body = self.rfile.read(int(headers.get("Content-Length", "0")))
            calls.append((method, target, headers, body))
            responder(self, target)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Upstream) as backend:
        thread = threading.Thread(target=backend.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            with tempfile.TemporaryDirectory(dir="/tmp") as sockets:
                store = CaptureStore(tmp_path / "captures")
                session = store.create("s", {"model": MODEL, "source_revision": "rev"})
                path = Path(sockets) / "model.sock"
                with RecorderServer(path, session, upstream_port=backend.server_address[1]) as proxy:
                    serving = threading.Thread(target=proxy.serve_forever, kwargs={"poll_interval": 0.01})
                    serving.start()
                    try:
                        yield path, session, calls, store
                    finally:
                        proxy.shutdown()
                        serving.join(2)
        finally:
            backend.shutdown()
            thread.join(2)


def send(path, route="/api/chat", body=BODY, extra=b"", frame=None):
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(3)
    sock.connect(str(path))
    method = b"POST" if body is not None else b"GET"
    data = body or b""
    headers, encoded = frame or (b"Content-Length: %d\r\n" % len(data), data)
    sock.sendall(method + b" /capture/s" + route.encode() + b" HTTP/1.1\r\nHost: local\r\n" +
                 headers + extra + b"\r\n" + encoded)
    response = http.client.HTTPResponse(sock)
    response.begin()
    return sock, response


def call(*args, **kwargs):
    sock, res = send(*args, **kwargs)
    with sock, res:
        return res.status, res.read()


def reply(handler, path):
    if path == b"/api/chat":
        handler.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/x-ndjson\r\n\r\n")
        data = FIRST + LAST
        for part in [data[:3], data[3:27], data[27:]]:
            handler.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
        handler.wfile.write(b"0\r\n\r\n")
    else:
        status = b"503 Missing" if path == b"/api/ps" else b"200 OK"
        handler.wfile.write(b"HTTP/1.1 " + status + b"\r\nContent-Length: 2\r\n\r\n{}")


def test_native_parity_discovery_errors_and_turn_ownership(tmp_path):
    with wire(tmp_path, reply) as (path, session, calls, store):
        assert call(path, "/api/version", None) == (200, b"{}")
        assert call(path, "/api/ps", None) == (503, b"{}")
        session.begin("turn-1", "question")
        assert call(path, "/api/tags", None) == (200, b"{}")
        chunks = b"%x\r\n" % len(BODY) + BODY + b"\r\n0\r\n\r\n"
        assert call(path, frame=(b"Transfer-Encoding: chunked\r\n", chunks)) == (200, FIRST + LAST)
        session.finish("turn-1", "complete", {"id": "reply"})
        exchanges = session.status()["exchanges"]
        assert [r["turn_id"] for r in exchanges] == [None, None, None, "turn-1"]
        assert [r["state"] for r in exchanges] == ["complete", "failed", "complete", "complete"]
        r = exchanges[-1]
        assert calls[-1][3] == (store.root / "s" / r["request_file"]).read_bytes() == BODY
        assert (store.root / "s" / r["response_file"]).read_bytes() == FIRST + LAST
        assert r["usage"] == {"prompt_eval_count": 4, "eval_count": 2}
        assert r["stop_reason"] == "stop"
        assert 0 <= r["first_byte_ms"] <= r["elapsed_ms"]


@pytest.mark.parametrize("route,body,extra", [
    ("/api/pull", BODY, b""), ("/api/chat?q=x", BODY, b""),
    ("/api/chat", b'{"model":"wrong"}', b""),
    ("/api/chat", BODY, b"Authorization: Bearer private\r\n"),
    ("/api/chat", BODY, b"Transfer-Encoding: chunked\r\n"),
    ("/api/chat", BODY, b"Content-Length: 2\r\n"),
])
def test_refused_before_forwarding(tmp_path, route, body, extra):
    with wire(tmp_path, reply) as (path, session, calls, _):
        assert 400 <= call(path, route, body, extra)[0] < 500
        assert calls == []


def test_bounds_and_preflight_space(tmp_path, monkeypatch):
    from modellab.recorder import capture, proxy

    with wire(tmp_path, reply) as (path, session, calls, _):
        with monkeypatch.context() as override:
            override.setattr(proxy, "MAX_REQUEST_BYTES", 5)
            assert call(path)[0] == 413
        monkeypatch.setattr(capture, "FREE_RESERVE_BYTES", 1 << 62)
        assert call(path)[0] == 507
        with pytest.raises(OSError):
            session.begin("t", "question")
        assert not calls


def test_short_response_and_redirect(tmp_path):
    def upstream(h, path):
        if path == b"/api/chat":
            h.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n" + FIRST)
        else:
            h.wfile.write(b"HTTP/1.1 307 Redirect\r\nLocation: https://invalid.test/\r\nContent-Length: 0\r\n\r\n")

    with wire(tmp_path, upstream) as (path, session, calls, _):
        sock, res = send(path)
        with sock, res, pytest.raises(http.client.IncompleteRead):
            res.read()
        assert call(path, "/api/version", None)[0] == 502
        exchanges = session.status()["exchanges"]
        assert [r["state"] for r in exchanges] == ["partial", "failed"]
        assert len(calls) == 2


def test_cancel_interrupts_a_silent_upstream(tmp_path):
    closed = threading.Event()

    def upstream(h, _):
        h.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" +
                      b"%x\r\n" % len(FIRST) + FIRST + b"\r\n")
        if not h.rfile.read(1):
            closed.set()

    with wire(tmp_path, upstream) as (path, session, calls, _):
        session.begin("old", "question")
        sock, res = send(path)
        with sock, res:
            assert res.read(len(FIRST)) == FIRST
            session.cancel("old")
            assert closed.wait(2)
            with pytest.raises(http.client.IncompleteRead):
                res.read()
        assert session.status()["turns"][0]["state"] == "cancelled"


def test_fragmented_compatibility_events_and_nested_tool_keys_are_preserved(tmp_path):
    payload = json.dumps({"model": MODEL, "tools": [{"properties": {"Model": {"type": "string"}}}],
                          "stream": True}).encode()
    chunks = [b'data: {"choices":[{"delta":{"tool_calls":[', b']}}]}\r\n\r\n',
              b'data: {"choices":[{"finish_reason":"tool_calls"}],\n',
              b'data: "usage":{"completion_tokens":4}}\n\n', b'data: [DO', b'NE]\n\n']

    def upstream(h, _):
        h.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        for part in chunks:
            h.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
        h.wfile.write(b"0\r\n\r\n")

    with wire(tmp_path, upstream) as (path, session, calls, _):
        assert call(path, "/v1/chat/completions", body=payload) == (200, b"".join(chunks))
        assert calls[0][3] == payload
        result = session.status()["exchanges"][0]
        assert result["phase"] == "setup"
        assert result["protocol"] == "compatibility"
        assert result["terminal_observed"] is True
        assert result["usage"] == {"completion_tokens": 4}
        assert result["stop_reason"] == "tool_calls"


def test_capture_limit_midstream_keeps_partial_bytes_and_prevents_complete_turn(tmp_path, monkeypatch):
    from modellab.recorder import capture

    monkeypatch.setattr(capture, "MAX_RESPONSE_BYTES", len(FIRST))
    def upstream(h, _):
        h.wfile.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
        for part in [FIRST, LAST]:
            h.wfile.write(b"%x\r\n" % len(part) + part + b"\r\n")
        h.wfile.write(b"0\r\n\r\n")

    with wire(tmp_path, upstream) as (path, session, calls, store):
        session.begin("t", "first")
        sock, res = send(path)
        with sock, res, pytest.raises(http.client.IncompleteRead) as failure:
            res.read()
        assert failure.value.partial == FIRST
        manifest = session.finish("t", "complete")
        assert manifest["turns"][0]["state"] == "partial"
        r = manifest["exchanges"][0]
        with store.open_body("s", r["id"], "response") as saved:
            assert saved.read() == FIRST
        assert r["response_bytes"] == len(FIRST)
        assert "byte limit" in r["error"]


def test_failed_manifest_before_forwarding_removes_unlisted_bodies(tmp_path, monkeypatch):
    with wire(tmp_path, reply) as (path, session, calls, store):
        def full(_):
            raise OSError("disk full")
        session.begin("t", "question")
        with monkeypatch.context() as override:
            override.setattr(store, "_save", full)
            assert call(path)[0] == 507
        assert calls == []
        assert [p.name for p in (store.root / "s").iterdir()] == ["manifest.json"]
        assert session.finish("t", "complete")["turns"][0]["state"] == "partial"


def test_malformed_stream_preserves_bytes_without_claiming_completion(tmp_path):
    data = b'{"message":{"content":"unfinished"}\n'

    def upstream(h, _):
        h.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(data) + data)

    with wire(tmp_path, upstream) as (path, session, _, _store):
        assert call(path) == (200, data)
        exchange = session.status()["exchanges"][0]
        assert exchange["state"] == "partial"
        assert exchange["terminal_observed"] is False
        assert exchange["summary_unavailable"] is True


def test_private_listener_refuses_nonloopback_and_foreign_paths(tmp_path):
    from modellab.recorder.proxy import RecorderServer

    target = tmp_path / "existing"
    target.write_text("owned by someone else")
    with pytest.raises(ValueError):
        RecorderServer(target, None, upstream_host="elsewhere.invalid")
    with pytest.raises(OSError):
        RecorderServer(target, None)
    assert target.read_text() == "owned by someone else"


def test_stop_wakes_pending_connection_without_waiting_for_idle_timeout(tmp_path, monkeypatch):
    from modellab.recorder.capture import CaptureStore
    from modellab.recorder.proxy import RecorderServer

    store = CaptureStore(tmp_path / "captures")
    session = store.create("s", {"model": MODEL, "source_revision": "abc"})
    attached = threading.Event()
    attach = session.attach
    def observed(conn):
        attach(conn)
        attached.set()
    monkeypatch.setattr(session, "attach", observed)
    with tempfile.TemporaryDirectory(dir="/tmp") as sockets:
        path = Path(sockets) / "model.sock"
        server = RecorderServer(path, session)
        serving = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        serving.start()
        client = socket.socket(socket.AF_UNIX)
        closed = threading.Event()
        def stop():
            server.shutdown()
            server.server_close()
            closed.set()
        try:
            client.connect(str(path))
            client.sendall(b"P")
            assert attached.wait(2)
            stopping = threading.Thread(target=stop)
            stopping.start()
            assert closed.wait(1)
        finally:
            client.close()
            serving.join(2)
            stopping.join(2)
        assert not path.exists()


@pytest.mark.parametrize("route,method_body,expected_state", [
    ("/api/tags", None, "complete"), ("/api/chat", BODY, "partial"),
])
@pytest.mark.parametrize("failed_step", ["admission", "upstream_status"])
def test_storage_loss_belongs_to_generation_owner_only(
        tmp_path, monkeypatch, route, method_body, expected_state, failed_step):
    with wire(tmp_path, reply) as (path, session, calls, store):
        session.begin("t", "question")
        save = store._save
        refused = False

        def fail_once(record):
            nonlocal refused
            exchanges = record["exchanges"]
            if not refused and exchanges and (failed_step == "admission" or exchanges[-1]["status"]):
                refused = True
                raise OSError("injected manifest write failure")
            save(record)
        monkeypatch.setattr(store, "_save", fail_once)
        assert call(path, route, method_body)[0] >= 500
        assert len(calls) == int(failed_step == "upstream_status")
        assert call(path)[0] == 200
        assert session.finish("t", "complete")["turns"][0]["state"] == expected_state


def test_upstream_model_error_followed_by_success_does_not_imply_capture_loss(tmp_path):
    attempts = []

    def upstream(h, path):
        attempts.append(path)
        if len(attempts) == 1:
            h.wfile.write(b"HTTP/1.1 503 Busy\r\nContent-Length: 0\r\n\r\n")
        else:
            reply(h, path)

    with wire(tmp_path, upstream) as (path, session, *_):
        session.begin("t", "question")
        assert call(path)[0] == 503
        assert call(path)[0] == 200
        assert session.finish("t", "complete")["turns"][0]["state"] == "complete"
