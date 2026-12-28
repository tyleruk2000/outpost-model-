"""The gateway's time limit and concurrency on real loopback sockets (lab-4gh.8 phase 1).

A small listener plays Ollama: it answers after a set delay, stays silent, drips its
reply's body a byte at a time, or drips its headers a byte at a time. The gateway's
upstream call (``gateway/upstream.py``) must end every attempt within its limit plus
``SLACK``, report it ``timed_out`` (never ``not_answering``), and close its connection;
a refused connection is ``not_answering``. Then a burst released together by a
``Barrier`` through ``Gateway.handle`` admits exactly the bucket's capacity, and the
in-flight bound answers the ninth concurrent request 503.

Without the gateway's own watchdog the header drip below would run 40 x 0.25 s = 10 s past
a 1 s limit (the transport's known gap, lab-dte), so these bounds are what the watchdog buys.
"""

import json
import socket
import threading
import time

import pytest

from modellab.agents.gateway import core, upstream
from modellab.agents.gateway.core import Gateway

# Room for a loaded test machine to schedule the watchdog's thread and the woken read
# after the limit passes (the same allowance test_ollama_silent_daemon.py makes).
SLACK = 2.0
LIMIT = 1.0
REPLY = json.dumps({"model": "m", "message": {"role": "assistant", "content": "24"}, "done": True,
                    "eval_count": 1, "total_duration": 1000}).encode()


class Daemon:
    """``mode``: "answer" (after ``delay``), "silent", "drip_body" or "drip_headers" (one
    byte every ``drip`` seconds). ``hold`` (an Event) makes "answer" wait for it as well."""

    def __init__(self, mode="answer", delay=0.0, drip=0.25, hold=None):
        self.mode, self.delay, self.drip, self.hold = mode, delay, drip, hold
        self.done = threading.Event()
        self.closed_by_client = []
        self.received = 0
        self._lock = threading.Lock()
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.listener.listen(32)
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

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
            length = next(int(line.split(b":")[1]) for line in head.split(b"\r\n")
                          if line.lower().startswith(b"content-length:"))
            while len(body) < length:
                body += conn.recv(65536)
            with self._lock:
                self.received += 1
            reply = (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                     + str(len(REPLY)).encode() + b"\r\n\r\n" + REPLY)
            try:
                if self.mode == "answer":
                    if self.hold is not None:
                        self.hold.wait(10)
                    if not self.done.wait(self.delay):
                        conn.sendall(reply)
                elif self.mode == "silent":
                    conn.settimeout(15)
                    self.closed_by_client.append(conn.recv(1) == b"")  # the gateway's close, when it comes
                elif self.mode in ("drip_body", "drip_headers"):
                    start = reply.index(b"\r\n\r\n") + 4 if self.mode == "drip_body" else 0
                    conn.sendall(reply[:start])
                    for byte in reply[start:]:
                        if self.done.wait(self.drip):
                            return
                        conn.sendall(bytes([byte]))
            except OSError:
                return
            self.done.wait(15)

    def stop(self):
        self.done.set()
        self.listener.close()


@pytest.fixture
def daemon(monkeypatch):
    made = []

    def start(*args, **kwargs):
        server = Daemon(*args, **kwargs)
        made.append(server)
        monkeypatch.setenv("MODELLAB_OLLAMA_URL", f"http://127.0.0.1:{server.port}")
        return server

    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    yield start
    for server in made:
        server.stop()


def timed(seconds=LIMIT):
    started = time.monotonic()
    attempt = upstream.send(b'{"model":"m","messages":[],"stream":false}', seconds)
    return attempt, time.monotonic() - started


def test_an_answer_inside_the_limit_is_ok(daemon):
    daemon(delay=0.3)
    attempt, _ = timed()
    assert attempt.ended == "ok" and attempt.response == REPLY and attempt.reply["eval_count"] == 1


def test_an_answer_past_the_limit_is_timed_out_at_the_limit(daemon):
    # The answer comes after the limit plus SLACK, so ending inside LIMIT + SLACK proves the
    # limit ended the attempt, with the same allowance for a loaded machine as the tests below
    # (the 0.5 s this test allowed before is less than SLACK gives the others).
    daemon(delay=LIMIT + SLACK + 0.5)
    attempt, elapsed = timed()
    assert attempt.ended == "timed_out" and LIMIT - 0.05 <= elapsed <= LIMIT + SLACK, elapsed


@pytest.mark.parametrize("mode", ["silent", "drip_body", "drip_headers"])
def test_every_kind_of_slow_daemon_is_ended_within_the_limit_plus_slack(daemon, mode):
    server = daemon(mode)
    attempt, elapsed = timed()
    assert attempt.ended == "timed_out", attempt
    assert LIMIT - 0.05 <= elapsed <= LIMIT + SLACK, f"{mode}: {elapsed:.2f} s against a {LIMIT} s limit"
    if mode == "drip_body":
        assert 0 < len(attempt.response) < len(REPLY)  # the bytes that came are kept


def test_the_gateway_closes_its_connection_when_the_limit_ends_an_attempt(daemon):
    server = daemon("silent")
    timed()
    deadline = time.monotonic() + 5
    while not server.closed_by_client and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.closed_by_client == [True]


def test_a_refused_connection_is_not_answering(monkeypatch):
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.close()
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    attempt, elapsed = timed()
    assert attempt.ended == "not_answering" and elapsed < LIMIT


def body(n: int) -> bytes:
    return json.dumps({"model": "qwen3:1.7b", "stream": False,
                       "messages": [{"role": "user", "content": f"Greenhouse A has {48 + n} plants."}]}).encode()


def configured(data, **limit):
    gateway = Gateway(data)
    settings = json.loads(json.dumps(core.DEFAULTS))
    settings["route"] = {"first": {"name": "qwen3:1.7b", "digest": None}, "fallback": None}
    settings["limit"].update(limit)
    gateway.save_settings(settings)
    return gateway


def together(count, send):
    gate = threading.Barrier(count)
    answers = [None] * count

    def one(k):
        gate.wait(5)
        answers[k] = send(k)

    threads = [threading.Thread(target=one, args=(k,), name=f"agents-gateway-burst-{k}") for k in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    return answers


@pytest.fixture
def data(tmp_path):
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


def test_a_burst_of_eight_admits_exactly_the_buckets_capacity(daemon, data):
    server = daemon(delay=0.2)
    gateway = configured(data, capacity=3, refill_seconds=60)
    answers = together(8, lambda k: gateway.handle(body(k), "burst", "experiment"))
    outcomes = sorted(a.line["outcome"] for a in answers)
    assert outcomes == ["answered"] * 3 + ["limited"] * 5 and server.received == 3
    assert {a.headers.get("Retry-After") for a in answers if a.status == 429} == {"60"}


def test_the_ninth_concurrent_request_finds_the_gateway_full(daemon, data):
    hold = threading.Event()
    server = daemon(hold=hold)
    gateway = configured(data, capacity=10, refill_seconds=1)

    def send(k):
        answer = gateway.handle(body(k), "burst", "experiment", cache_mode="skip")
        if answer.status == 503:
            hold.set()  # let the eight with "Ollama" answer once the ninth has been turned away
        return answer

    answers = together(9, send)
    hold.set()
    statuses = sorted(a.status for a in answers)
    assert statuses == [200] * 8 + [503] and server.received == 8
    assert next(a for a in answers if a.status == 503).line["outcome"] == "full"


# ---- phase 2: the front door and an experiment, on real sockets ----


@pytest.fixture
def lab(tmp_path):
    """A lab whose client is this computer: the gateway answers nothing else."""
    from conftest import running_lab
    with running_lab(tmp_path / "data", peer="127.0.0.1") as app:
        yield app


def _route(lab, **limits):
    settings = json.loads(json.dumps(core.DEFAULTS))
    settings["route"] = {"first": {"name": "qwen3:1.7b", "digest": None}, "fallback": None}
    settings["limits"].update(limits)
    assert lab.client.put("/api/gateway/settings", json=settings).status_code == 200


def test_the_front_door_ends_a_silent_daemon_at_its_attempt_limit_with_the_gateways_headers(daemon, lab):
    daemon("silent")
    _route(lab, attempt_seconds=2, overall_seconds=5)
    started = time.monotonic()
    answer = lab.client.post("/api/gateway/chat", content=body(1),
                             headers={"content-type": "application/json", "x-gateway-caller": "my-script"})
    elapsed = time.monotonic() - started
    assert answer.status_code == 504 and answer.json()["error"]["code"] == "gateway_timed_out"
    assert 2 - 0.05 <= elapsed <= 2 + SLACK, elapsed
    assert answer.headers["x-gateway-attempts"] == "1" and answer.headers["x-gateway-cache"] == "miss"
    line = lab.client.get(f"/api/gateway/requests/{answer.headers['x-gateway-request']}").json()["request"]
    assert [a["ended"] for a in line["attempts"]] == ["timed_out"] and line["attempts"][0]["limit_s"] == 2


def test_the_burst_experiment_releases_its_requests_together_on_real_sockets(daemon, lab):
    server = daemon(delay=0.2)
    _route(lab)
    started = lab.client.post("/api/gateway/experiments", json={"kind": "burst", "size": 8})
    assert started.status_code == 202
    for _ in range(500):
        record = lab.client.get(f"/api/gateway/experiments/{started.json()['id']}").json()
        if record["state"] != "running":
            break
        time.sleep(0.02)
    summary = record["summary"]
    assert record["state"] == "complete" and summary["admitted"] == 3 and summary["limited"] == 5
    assert server.received == 3
    # Released together: every arrival within a second of the first (within milliseconds on a
    # quiet machine; the allowance is for a loaded test machine).
    assert max(r["offset_ms"] for r in summary["rows"]) < 1000
    # The three with the daemon overlapped: their span is shorter than their times added up.
    parallel = summary["parallel"]
    assert parallel["span_ms"] < parallel["attempt_ms_added"]
