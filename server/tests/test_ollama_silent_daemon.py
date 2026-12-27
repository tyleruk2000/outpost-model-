"""What ends a request to a slow or silent daemon (lab-zsv review, lab-dte).

On the lab's own connections every socket wait of a synchronous Ollama request (the
connect, each write, each read) is cut to the time left before the request's overall
limit (``ollama_transport._DeadlineBackend``), so the overall limit ends the request
whatever the daemon does. Which wait ended it decides what the person reads:

- the read wait (``read_seconds``) ended first: "Ollama is not answering at ..."
  (``ollama_connection``), as before;
- the overall limit ended it: the caller's own time-limit message (``ollama_timeout``).

These tests prove it on real loopback sockets for the three limits lab-zsv added, the
edge lesson's reference reply (``EDGE_REFERENCE``, lab-4gh.9) and each caller, with the waits shortened (the callers read their ``Limits`` from module
globals, replaced here). The real limits are unchanged: every read wait is shorter
than its overall limit, so a silent daemon is still ended by the read wait.
"""

import base64
import dataclasses
import json
import select
import socket
import threading
import time
from uuid import uuid4

import httpcore
import pytest

from modellab.agents import ollama_tools
from modellab.agents.ollama_tools import AgentOllama
from modellab.edge import ollama_reference
from modellab.edge.ollama_reference import OllamaReference
from modellab.errors import LabError
from modellab.knowledge import ollama_transport
from modellab.outpost_chat import replay
from modellab.outpost_chat.replay import OutpostChat
from outpost_chat_fakes import request

# Room for a loaded test machine to schedule the client's thread after its wait ends.
# Measured on the owner's Mac with other agents at work, each request below ended within
# 0.02 s of the wait that ended it.
SLACK = 2.0
HEADERS = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"


class Daemon:
    """A loopback listener standing in for a slow Ollama.

    ``silent``: reads each request whole, then sends nothing. ``headers``: sends a small
    reply whose first 40 header bytes go one every ``gap`` seconds. ``body``: sends its
    headers at once, then a 200-byte body one byte every ``gap`` seconds. ``sip``: reads
    the request 64 KiB every ``gap`` seconds and never answers. ``deaf``: never
    accepts, so a connection waits in the listener's queue with its request unread.
    ``fast``: answers at once. Each connection records when the client closed it."""

    def __init__(self, mode, gap=0.1):
        self.mode, self.gap, self.done = mode, gap, threading.Event()
        self.listener = socket.create_server(("127.0.0.1", 0), backlog=8)
        self.port = self.listener.getsockname()[1]
        self.received, self.closed = [], []
        if mode != "deaf":
            threading.Thread(target=self._serve, name="slow-daemon", daemon=True).start()

    def _serve(self):
        self.listener.settimeout(0.05)
        while not self.done.is_set():
            try:
                conn, _ = self.listener.accept()
            except (TimeoutError, OSError):
                continue
            threading.Thread(target=self._take, args=(conn,), name="slow-daemon-conn", daemon=True).start()

    def _wait(self, conn, seconds):
        """Wait ``seconds``; True if the daemon was stopped or the client closed the connection."""
        ready, _, _ = select.select([conn], [], [], seconds)
        if ready and conn.recv(1) == b"":
            self.closed.append(time.monotonic())
            return True
        return self.done.is_set()

    def _take(self, conn):
        with conn:
            if self.mode == "sip":  # takes the request a little at a time, and never answers
                while not self.done.wait(self.gap):
                    if conn.recv(65536) == b"":
                        self.closed.append(time.monotonic())
                        return
                return
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(65536)
            head, _, body = data.partition(b"\r\n\r\n")
            length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n")
                           if line.lower().startswith(b"content-length:")), 0)
            while len(body) < length:
                body += conn.recv(65536)
            self.received.append(head.split(b"\r\n")[0])
            payload = b'{"message":"' + b"x" * 186 + b'"}'
            reply = HEADERS % len(payload) + payload
            try:
                if self.mode == "fast":
                    conn.sendall(reply)
                elif self.mode == "headers":
                    for byte in reply[:40]:
                        if self._wait(conn, self.gap):
                            return
                        conn.sendall(bytes([byte]))
                    conn.sendall(reply[40:])
                elif self.mode == "body":
                    start = len(reply) - len(payload)
                    conn.sendall(reply[:start])
                    for byte in reply[start:]:
                        if self._wait(conn, self.gap):
                            return
                        conn.sendall(bytes([byte]))
            except OSError:
                return
            while not self._wait(conn, 0.05):
                pass

    def stop(self):
        self.done.set()
        self.listener.close()


@pytest.fixture
def daemon(monkeypatch):
    made = []

    def start(mode="silent", gap=0.1):
        made.append(Daemon(mode, gap))
        monkeypatch.setenv("MODELLAB_OLLAMA_URL", f"http://127.0.0.1:{made[-1].port}")
        return made[-1]
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    yield start
    for each in made:
        each.stop()


def shorten(monkeypatch, name, read, overall):
    limits = dataclasses.replace(getattr(ollama_transport, name), read_seconds=read, overall_seconds=overall)
    for module in (ollama_tools, replay, ollama_reference):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, limits)
    return limits


def case():
    saved = request("grounded_request")
    return {"id": "c1", "request_base64": base64.b64encode(json.dumps(saved).encode()).decode("ascii"),
            "outpost_rule": None}


def agents_call(tmp_path, content=""):
    with pytest.raises(LabError) as ended:
        AgentOllama().chat({"model": "qwen3:0.6b", "messages": [{"role": "user", "content": content}],
                            "stream": False})
    return {"code": ended.value.code, "message": ended.value.message}


def warm_up(tmp_path):
    return OutpostChat(tmp_path, recorder=None)._warm_up({"id": uuid4().hex}, case(), 1, "qwen3:0.6b")["error"]


def replay_case(tmp_path):
    result = OutpostChat(tmp_path, recorder=None)._one({"id": uuid4().hex, "results": []}, case(), "qwen3:0.6b")
    assert result["state"] == "failed"
    return result["error"]


def edge_reference(tmp_path):
    # The reference's reply alone: its show and ps calls before it have their own, shorter limits.
    with pytest.raises(LabError) as ended:
        OllamaReference()._chat({"model": "qwen3:0.6b", "messages": [{"role": "user", "content": "x"}],
                                 "stream": True, "options": {"temperature": 0, "num_predict": 64}})
    return {"code": ended.value.code, "message": ended.value.message}


CALLERS = [("AGENTS", agents_call), ("WARM_UP", warm_up), ("REPLAY", replay_case), ("EDGE_REFERENCE", edge_reference)]
IDS = [name for name, _ in CALLERS]


def timed(call, tmp_path):
    started = time.monotonic()
    error = call(tmp_path)
    return error, time.monotonic() - started


def assert_overall_limit(error, name):
    limits = getattr(ollama_transport, name)
    assert error["code"] == "ollama_timeout"
    assert error["message"] == limits.too_slow().message


def test_every_read_wait_is_shorter_than_its_overall_limit():
    # So a silent daemon is ended by the read wait, inside the overall limit.
    for name, read, overall in (("REPLAY", 120, 15 * 60), ("WARM_UP", 120, 3 * 60), ("AGENTS", 180, 4 * 60),
                                ("EDGE_REFERENCE", 120, 4 * 60), ("EDGE_METADATA", 30, 60)):
        limits = getattr(ollama_transport, name)
        assert (limits.read_seconds, limits.overall_seconds) == (read, overall)
        assert limits.read_seconds < limits.overall_seconds


@pytest.mark.parametrize("name, call", CALLERS, ids=IDS)
def test_a_silent_daemon_is_ended_by_the_read_wait_and_reported_as_not_answering(tmp_path, daemon, monkeypatch,
                                                                                  name, call):
    shorten(monkeypatch, name, read=0.5, overall=60)
    server = daemon()
    error, took = timed(call, tmp_path)
    assert server.received and server.received[0].startswith(b"POST /api/chat ")
    assert 0.5 <= took < 0.5 + SLACK
    assert error["code"] == "ollama_connection" and error["message"].startswith("Ollama is not answering at ")


@pytest.mark.parametrize("name, call", CALLERS, ids=IDS)
def test_a_silent_daemon_is_ended_at_an_overall_limit_shorter_than_the_read_wait(tmp_path, daemon, monkeypatch,
                                                                                 name, call):
    shorten(monkeypatch, name, read=30, overall=0.5)
    server = daemon()
    error, took = timed(call, tmp_path)
    assert server.received
    assert 0.5 <= took < 0.5 + SLACK
    assert_overall_limit(error, name)


@pytest.mark.parametrize("name, call", CALLERS, ids=IDS)
def test_a_daemon_that_drips_its_headers_is_ended_at_the_overall_limit(tmp_path, daemon, monkeypatch, name, call):
    # 40 header bytes 0.1 s apart, each inside the 0.5 s read wait: about 4 s if let run
    # (measured 4.27 s before lab-dte).
    shorten(monkeypatch, name, read=0.5, overall=0.5)
    daemon("headers", gap=0.1)
    error, took = timed(call, tmp_path)
    assert 0.5 <= took < 0.5 + SLACK
    assert_overall_limit(error, name)


@pytest.mark.parametrize("name, call", CALLERS, ids=IDS)
def test_a_daemon_that_drips_its_body_is_ended_at_the_overall_limit_not_one_read_wait_later(tmp_path, daemon,
                                                                                            monkeypatch, name, call):
    # 200 body bytes 0.1 s apart, each inside the 1.5 s read wait. Before lab-dte the limit
    # was checked only after each piece, so it could run on for up to one read wait more.
    shorten(monkeypatch, name, read=1.5, overall=0.8)
    daemon("body", gap=0.1)
    error, took = timed(call, tmp_path)
    assert 0.8 <= took < 0.8 + SLACK
    assert_overall_limit(error, name)


def test_a_replay_ended_by_the_limit_while_the_body_drips_keeps_the_bytes_that_arrived(tmp_path, daemon, monkeypatch):
    shorten(monkeypatch, "REPLAY", read=1.5, overall=0.8)
    daemon("body", gap=0.1)
    result = OutpostChat(tmp_path, recorder=None)._one({"id": uuid4().hex, "results": []}, case(), "qwen3:0.6b")
    assert result["state"] == "failed" and result["http_status"] == 200
    assert result["error"]["code"] == "ollama_timeout"
    # The headers, then about one body byte each 0.1 s until the limit.
    assert 3 <= result["response_bytes"] < 200


@pytest.mark.parametrize("name, call", CALLERS, ids=IDS)
def test_a_daemon_that_accepts_and_never_answers_is_ended_by_whichever_wait_is_shorter(tmp_path, daemon, monkeypatch,
                                                                                       name, call):
    # The connection waits in the listener's queue: it opens, the small request is
    # written into the kernel's buffers, and nothing ever comes back.
    daemon("deaf")
    shorten(monkeypatch, name, read=30, overall=0.5)
    error, took = timed(call, tmp_path)
    assert 0.5 <= took < 0.5 + SLACK
    assert_overall_limit(error, name)
    shorten(monkeypatch, name, read=0.5, overall=30)
    error, took = timed(call, tmp_path)
    assert 0.5 <= took < 0.5 + SLACK
    assert error["code"] == "ollama_connection" and error["message"].startswith("Ollama is not answering at ")


def test_a_daemon_that_never_reads_a_large_request_is_ended_while_the_request_is_written(tmp_path, daemon,
                                                                                         monkeypatch):
    # 32 MiB is more than the loopback socket buffers hold on macOS or Linux, so the write itself waits.
    ended_in_write = []
    write = ollama_transport._DeadlineStream.write

    def watched(self, buffer, timeout=None):
        try:
            write(self, buffer, timeout)
        except httpcore.WriteTimeout:
            ended_in_write.append(True)
            raise

    monkeypatch.setattr(ollama_transport._DeadlineStream, "write", watched)
    shorten(monkeypatch, "AGENTS", read=30, overall=0.8)
    daemon("deaf")
    started = time.monotonic()
    error = agents_call(tmp_path, content="x" * (32 * 1024 * 1024))
    took = time.monotonic() - started
    assert ended_in_write == [True]
    assert 0.8 <= took < 0.8 + SLACK
    assert_overall_limit(error, "AGENTS")


def test_a_daemon_that_takes_a_large_request_a_little_at_a_time_is_ended_at_the_overall_limit(tmp_path, daemon,
                                                                                               monkeypatch):
    # Each send moves a little, so no single wait runs out; the time left is worked out
    # again before each one.
    shorten(monkeypatch, "AGENTS", read=30, overall=0.8)
    daemon("sip", gap=0.3)
    started = time.monotonic()
    error = agents_call(tmp_path, content="x" * (32 * 1024 * 1024))
    took = time.monotonic() - started
    assert 0.8 <= took < 0.8 + SLACK
    assert_overall_limit(error, "AGENTS")


def test_a_connect_that_stalls_is_ended_at_the_overall_limit(tmp_path, daemon, monkeypatch):
    # A loopback connect does not stall on its own on macOS or Linux, so this stands in:
    # a connect that takes the whole wait it is given (``CONNECT_SECONDS``, 5 s, unless
    # less time is left) and then fails as a stalled connect does.
    waits = []

    def stalled(address, timeout=None, source_address=None):
        waits.append(timeout)
        time.sleep(timeout)
        raise TimeoutError("timed out")

    monkeypatch.setattr(httpcore._backends.sync.socket, "create_connection", stalled)
    shorten(monkeypatch, "AGENTS", read=30, overall=0.5)
    daemon()
    error, took = timed(agents_call, tmp_path)
    assert len(waits) == 1 and 0.4 < waits[0] <= 0.5
    assert 0.5 <= took < 0.5 + SLACK
    assert_overall_limit(error, "AGENTS")


def test_a_reply_that_arrives_in_time_is_kept_whole(tmp_path, daemon, monkeypatch):
    shorten(monkeypatch, "AGENTS", read=30, overall=5)
    daemon("fast")
    reply = AgentOllama().chat({"model": "qwen3:0.6b", "messages": [], "stream": False})
    assert reply["status"] == 200 and reply["reply"] == {"message": "x" * 186}


def test_a_request_ended_by_the_limit_leaves_no_socket_pool_slot_or_thread_behind(daemon, monkeypatch):
    limits = dataclasses.replace(ollama_transport.AGENTS, read_seconds=0.5, overall_seconds=0.5)
    server = daemon("headers", gap=0.1)
    sockets = []
    connect = ollama_transport._DeadlineBackend.connect_tcp

    def recorded(self, *args, **kwargs):
        stream = connect(self, *args, **kwargs)
        sockets.append(stream.get_extra_info("socket"))
        return stream

    monkeypatch.setattr(ollama_transport._DeadlineBackend, "connect_tcp", recorded)
    threads = set(threading.enumerate())
    # The client stays open, so only the end of the request itself can free the connection.
    with ollama_transport.client(limits) as session:
        for _ in range(3):
            with pytest.raises(LabError) as ended:
                with ollama_transport.stream_chat(session, b"{}", limits, bytearray()) as (_, chunks):
                    list(chunks)
            assert ended.value.code == "ollama_timeout"
            assert session._transport.inner._pool.connections == []
        assert len(sockets) == 3 and all(each.fileno() == -1 for each in sockets)  # each one closed
        deadline = time.monotonic() + SLACK
        while len(server.closed) < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(server.closed) == 3  # and the daemon saw it closed
        made = {t for t in threading.enumerate() if t not in threads and not t.name.startswith("slow-daemon")}
        assert made == set()


def test_bytes_already_on_the_socket_when_the_limit_falls_are_taken_and_the_next_wait_fails():
    # A reply finishing at the very moment of the limit: its last bytes are kept.
    ours, theirs = socket.socketpair()
    with ours, theirs:
        due = ollama_transport._Due()
        stream = ollama_transport._DeadlineStream(httpcore._backends.sync.SyncStream(ours), due)
        due.ends = ollama_transport.monotonic() - 1
        theirs.sendall(b"last bytes")
        time.sleep(0.05)
        assert stream.read(65536, timeout=30) == b"last bytes"
        started = time.monotonic()
        with pytest.raises(httpcore.ReadTimeout):
            stream.read(65536, timeout=30)
        assert time.monotonic() - started < 0.05
        with pytest.raises(httpcore.WriteTimeout):
            stream.write(b"more", timeout=30)


def test_waits_are_cut_only_when_less_time_is_left_than_they_would_take():
    due = ollama_transport._Due()
    assert due.wait(120) == 120  # no request running: the caller's wait
    due.ends = ollama_transport.monotonic() + 1000
    assert due.wait(120) == 120  # a request progressing normally keeps its read wait
    assert 999 < due.wait(None) <= 1000
    due.ends = ollama_transport.monotonic() + 2
    assert 1.9 < due.wait(120) <= 2


def test_two_requests_at_once_on_one_client_each_keep_their_own_limit(daemon):
    # The time left is kept per thread: a second request started later on the same client
    # must not move the first one's limit (with one shared moment, both would end together).
    # The headers drip, so each request keeps working out new waits while the other runs.
    limits = dataclasses.replace(ollama_transport.AGENTS, read_seconds=30, overall_seconds=1.5)
    daemon("headers", gap=0.1)
    ended = {}

    def send(name):
        started = time.monotonic()
        with pytest.raises(LabError) as error:
            with ollama_transport.stream_chat(session, b"{}", limits, bytearray()) as (_, chunks):
                list(chunks)
        ended[name] = (error.value.code, started, time.monotonic())

    with ollama_transport.client(limits) as session:
        first = threading.Thread(target=send, args=("first",))
        first.start()
        time.sleep(1.0)
        second = threading.Thread(target=send, args=("second",))
        second.start()
        first.join(10)
        second.join(10)
    for code, started, finished in ended.values():
        assert code == "ollama_timeout" and 1.5 <= finished - started < 1.5 + SLACK
    # About 1 s apart, as they started; half that leaves room for scheduling.
    assert ended["second"][2] - ended["first"][2] > 0.5


def test_an_httpx_without_the_connection_pool_the_limit_relies_on_is_refused_by_name(monkeypatch):
    # A different httpx or httpcore must not quietly lose the limit, nor fail as an
    # AttributeError that a caller reports as Ollama not answering.
    class Elsewhere(ollama_transport.httpx.HTTPTransport):
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(ollama_transport.httpx, "HTTPTransport", Elsewhere)
    with pytest.raises(RuntimeError, match="connection pool"):
        ollama_transport.client(ollama_transport.AGENTS)


def test_the_lab_client_connects_through_the_deadline_backend():
    with ollama_transport.client(ollama_transport.AGENTS) as session:
        assert isinstance(session._transport.inner._pool._network_backend, ollama_transport._DeadlineBackend)


def whole_reference(tmp_path):
    # The whole reference, from its first call (/api/show, under EDGE_METADATA).
    with pytest.raises(LabError) as ended:
        OllamaReference().time_reply("qwen3:0.6b", "x")
    return {"code": ended.value.code, "message": ended.value.message}


@pytest.mark.parametrize("mode", ["silent", "headers"])
def test_the_references_metadata_calls_are_ended_at_their_own_overall_limit(tmp_path, daemon, monkeypatch, mode):
    shorten(monkeypatch, "EDGE_METADATA", read=30, overall=0.5)
    server = daemon(mode, gap=0.1)
    error, took = timed(whole_reference, tmp_path)
    assert server.received and server.received[0].startswith(b"POST /api/show ")
    assert 0.5 <= took < 0.5 + SLACK
    assert_overall_limit(error, "EDGE_METADATA")


def test_a_silent_daemon_ends_the_references_metadata_call_by_its_read_wait(tmp_path, daemon, monkeypatch):
    shorten(monkeypatch, "EDGE_METADATA", read=0.5, overall=60)
    daemon()
    error, took = timed(whole_reference, tmp_path)
    assert 0.5 <= took < 0.5 + SLACK
    assert error["code"] == "ollama_connection" and error["message"].startswith("Ollama is not answering at ")
