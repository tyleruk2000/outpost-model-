"""What ends a request to a daemon that takes it and then sends nothing (lab-zsv review).

The synchronous clients' overall limit (``ollama_transport._Deadline``) is checked once
the reply's headers have arrived and after each piece of the body. A daemon that reads
the request and then stays silent, as Ollama does while it writes a ``stream: false``
reply, never reaches those checks: the read wait (``read_seconds``) ends the request,
and each caller reports it as Ollama not answering. These tests prove that on a real
loopback socket, for the three limits lab-zsv added and each caller, with the waits
shortened (the callers read their ``Limits`` from module globals, replaced here).

Every limit's read wait is shorter than its overall limit, so a silent daemon is ended
inside the overall limit: by ``read_seconds`` plus the connect and the write, both
immediate on the loopback.
"""

import base64
import dataclasses
import json
import socket
import threading
import time
from uuid import uuid4

import pytest

from modellab.agents import ollama_tools
from modellab.agents.ollama_tools import AgentOllama
from modellab.errors import LabError
from modellab.knowledge import ollama_transport
from modellab.outpost_chat import replay
from modellab.outpost_chat.replay import OutpostChat
from outpost_chat_fakes import request

# Room for a loaded test machine to schedule the client's thread after its wait ends.
SLACK = 2.0


class Daemon:
    """A loopback listener that reads each request whole, then sends nothing until it is
    stopped; or, with ``drip``, sends a small reply whose first 40 header bytes go one
    every ``drip`` seconds and the rest at once."""

    def __init__(self, drip=None):
        self.drip, self.done = drip, threading.Event()
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        self.received = []
        threading.Thread(target=self._serve, name="silent-daemon", daemon=True).start()

    def _serve(self):
        self.listener.settimeout(0.05)
        while not self.done.is_set():
            try:
                conn, _ = self.listener.accept()
            except (TimeoutError, OSError):
                continue
            threading.Thread(target=self._take, args=(conn,), daemon=True).start()

    def _take(self, conn):
        with conn:
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(65536)
            head, _, body = data.partition(b"\r\n\r\n")
            length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n")
                           if line.lower().startswith(b"content-length:")), 0)
            while len(body) < length:
                body += conn.recv(65536)
            self.received.append(head.split(b"\r\n")[0])
            if self.drip is not None:
                reply = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
                try:
                    for byte in reply[:40]:
                        if self.done.wait(self.drip):
                            return
                        conn.sendall(bytes([byte]))
                    conn.sendall(reply[40:])
                except OSError:
                    return
            self.done.wait()

    def stop(self):
        self.done.set()
        self.listener.close()


@pytest.fixture
def daemon(monkeypatch):
    made = []

    def start(drip=None):
        made.append(Daemon(drip))
        monkeypatch.setenv("MODELLAB_OLLAMA_URL", f"http://127.0.0.1:{made[-1].port}")
        return made[-1]
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    yield start
    for each in made:
        each.stop()


def shorten(monkeypatch, name, read, overall):
    limits = dataclasses.replace(getattr(ollama_transport, name), read_seconds=read, overall_seconds=overall)
    for module in (ollama_tools, replay):
        if hasattr(module, name):
            monkeypatch.setattr(module, name, limits)


def case():
    saved = request("grounded_request")
    return {"id": "c1", "request_base64": base64.b64encode(json.dumps(saved).encode()).decode("ascii"),
            "outpost_rule": None}


def agents_call(tmp_path):
    with pytest.raises(LabError) as ended:
        AgentOllama().chat({"model": "qwen3:0.6b", "messages": [], "stream": False})
    return {"code": ended.value.code, "message": ended.value.message}


def warm_up(tmp_path):
    return OutpostChat(tmp_path, recorder=None)._warm_up({"id": uuid4().hex}, case(), 1, "qwen3:0.6b")["error"]


def replay_case(tmp_path):
    result = OutpostChat(tmp_path, recorder=None)._one({"id": uuid4().hex, "results": []}, case(), "qwen3:0.6b")
    assert result["state"] == "failed" and result["response_bytes"] == 0
    return result["error"]


CALLERS = [("AGENTS", agents_call), ("WARM_UP", warm_up), ("REPLAY", replay_case)]


def test_every_read_wait_is_shorter_than_its_overall_limit():
    # So a silent daemon is ended by the read wait, inside the overall limit.
    for name, read, overall in (("REPLAY", 120, 15 * 60), ("WARM_UP", 120, 3 * 60), ("AGENTS", 180, 4 * 60)):
        limits = getattr(ollama_transport, name)
        assert (limits.read_seconds, limits.overall_seconds) == (read, overall)
        assert limits.read_seconds < limits.overall_seconds


@pytest.mark.parametrize("name, call", CALLERS, ids=[name for name, _ in CALLERS])
def test_a_silent_daemon_is_ended_by_the_read_wait_and_reported_as_not_answering(tmp_path, daemon, monkeypatch,
                                                                                  name, call):
    shorten(monkeypatch, name, read=0.5, overall=60)
    server = daemon()
    started = time.monotonic()
    error = call(tmp_path)
    took = time.monotonic() - started
    assert server.received and server.received[0].startswith(b"POST /api/chat ")
    assert 0.5 <= took < 0.5 + SLACK
    assert error["code"] == "ollama_connection" and error["message"].startswith("Ollama is not answering at ")


@pytest.mark.parametrize("name, call", CALLERS, ids=[name for name, _ in CALLERS])
def test_the_overall_limit_is_not_checked_while_the_daemon_is_silent(tmp_path, daemon, monkeypatch, name, call):
    # An overall limit shorter than the read wait still waits the whole read wait: the
    # limit is first checked when the headers arrive, and here none do.
    shorten(monkeypatch, name, read=1.5, overall=0.1)
    daemon()
    started = time.monotonic()
    error = call(tmp_path)
    took = time.monotonic() - started
    assert 1.5 <= took < 1.5 + SLACK
    assert error["code"] == "ollama_connection"


@pytest.mark.xfail(strict=True, reason=(
    "lab-zsv's known gap, documented in Limits: the overall limit is not checked while the reply's headers "
    "are read, and httpx's read wait applies to each socket read, so a daemon that sends its headers a byte "
    "at a time outlasts both. Ollama writes its headers at once; closing the gap needs a watchdog that can "
    "end a blocked synchronous read, which is not a small change."))
def test_a_daemon_that_drips_its_headers_is_ended_within_one_read_wait_of_the_overall_limit(tmp_path, daemon,
                                                                                            monkeypatch):
    shorten(monkeypatch, "AGENTS", read=0.5, overall=0.5)
    daemon(drip=0.1)  # 40 header bytes 0.1 s apart, each inside the read wait: about 4 s
    started = time.monotonic()
    with pytest.raises(LabError) as ended:
        AgentOllama().chat({"model": "qwen3:0.6b", "messages": [], "stream": False})
    took = time.monotonic() - started
    assert ended.value.code == "ollama_timeout"  # caught only once the headers are in, at about 4 s
    assert took < 0.5 + 0.5 + SLACK
