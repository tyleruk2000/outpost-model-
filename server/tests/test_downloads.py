"""Downloads: the fetcher's streaming mode, the download manager and its routes.

Nothing here reaches the internet. Files are served by a small HTTP server on this
machine (`site`), which can cut a connection part way through a body, refuse ranges,
change a file's ETag between attempts, send slowly, stall, and state a size that is
wrong. It is on 127.0.0.1, which the fetcher refuses, so its address is added to the
fetcher's test-only `ALLOWED_PRIVATE_ENDPOINTS`. Time rules and waits are made short.
"""

import hashlib
import http.server
import re
import socket
import threading
import time
from dataclasses import dataclass, field

import pytest

from modellab.datasets import fetch as fe
from modellab.errors import LabError

# ---------------------------------------------------------------- the fixture site


@dataclass
class Served:
    """How the site serves one file."""

    data: bytes
    etag: str | None = '"v1"'
    ranges: bool = True  # honour Range
    if_range: bool = True  # honour If-Range (send the whole file when it names another version)
    drops: list[int] = field(default_factory=list)  # for each of the next requests, cut it after this many body bytes
    rate: float | None = None  # bytes a second
    length: int | None = None  # the Content-Length to claim, if not the true one
    no_length: bool = False  # say no length: the end is when the connection closes
    stall_after: int | None = None  # stop sending after this many body bytes, and hold the connection
    status: int | None = None  # answer with this status instead


@dataclass
class Site:
    base: str
    port: int
    files: dict[str, Served]
    requests: list[dict]

    def url(self, name: str) -> str:
        return f"{self.base}/{name}"


def _handler(files: dict[str, Served], requests: list[dict]):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            name = self.path.lstrip("/")
            requests.append({"path": self.path, "range": self.headers.get("Range"), "if_range": self.headers.get("If-Range")})
            if name.startswith("to/"):
                self.send_response(302)
                self.send_header("Location", "/" + name.removeprefix("to/"))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if name == "to-private":
                self.send_response(302)
                self.send_header("Location", "http://10.1.2.3/file")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            served = files.get(name)
            if served is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if served.status is not None:
                self.send_response(served.status)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            data, start = served.data, 0
            wanted = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range") or "")
            validator = self.headers.get("If-Range")
            fresh = validator is not None and served.if_range and validator != served.etag
            if wanted and served.ranges and not fresh:
                start = int(wanted.group(1))
                if start >= len(data):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(data)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
            else:
                self.send_response(200)
            body = data[start:]
            if not served.no_length:
                self.send_header("Content-Length", str(served.length if served.length is not None else len(body)))
            if served.etag:
                self.send_header("ETag", served.etag)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            drop = served.drops.pop(0) if served.drops else None
            sent = 0
            try:
                while sent < len(body):
                    piece = body[sent : sent + 16384]
                    if drop is not None and sent + len(piece) >= drop:
                        self.wfile.write(piece[: max(0, drop - sent)])
                        self.wfile.flush()
                        self.connection.shutdown(socket.SHUT_RDWR)
                        return
                    if served.stall_after is not None and sent >= served.stall_after:
                        time.sleep(3)
                        return
                    self.wfile.write(piece)
                    self.wfile.flush()
                    sent += len(piece)
                    if served.rate:
                        time.sleep(len(piece) / served.rate)
            except OSError:
                pass

    return Handler


@pytest.fixture(scope="module")
def _server():
    files: dict[str, Served] = {}
    requests: list[dict] = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _handler(files, requests))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    yield Site(base=f"http://127.0.0.1:{port}", port=port, files=files, requests=requests)
    server.shutdown()
    server.server_close()


@pytest.fixture
def site(_server, monkeypatch):
    _server.files.clear()
    _server.requests.clear()
    monkeypatch.setattr(fe, "ALLOWED_PRIVATE_ENDPOINTS", {("127.0.0.1", _server.port)})
    return _server


def payload(size: int, seed: int = 0) -> bytes:
    """`size` bytes that differ from place to place, so a misplaced range shows."""
    block = hashlib.sha256(str(seed).encode()).digest()
    out = bytearray()
    counter = 0
    while len(out) < size:
        out += hashlib.sha256(block + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:size])


FAST = fe.TimeRules(first_byte_seconds=2.0, min_bytes_per_second=1_000, speed_window_seconds=0.4, longest_seconds=None)


# ---------------------------------------------------------------- the fetcher's streaming mode


def test_a_stream_asks_for_the_rest_of_a_file_with_range_and_if_range(site):
    site.files["f.bin"] = Served(payload(100_000))
    with fe.open_stream(site.url("f.bin"), {"Range": "bytes=40000-", "If-Range": '"v1"'}, FAST) as answer:
        assert answer.status == 206
        assert answer.headers["content-range"] == "bytes 40000-99999/100000"
        body = b"".join(answer.chunks())
    assert body == site.files["f.bin"].data[40000:]
    assert site.requests[-1]["range"] == "bytes=40000-" and site.requests[-1]["if_range"] == '"v1"'


def test_a_stream_checks_every_redirect_as_a_fetch_does(site):
    site.files["f.bin"] = Served(b"x" * 10)
    with fe.open_stream(site.url("to/f.bin"), rules=FAST) as answer:
        assert answer.final_url == site.url("f.bin") and b"".join(answer.chunks()) == b"x" * 10
    with pytest.raises(LabError) as caught, fe.open_stream(site.url("to-private"), rules=FAST):
        pass
    assert "10.1.2.3, which is not a public internet address" in caught.value.message
    assert caught.value.retryable is False


def test_a_stream_gives_every_answer_to_the_caller(site):
    with fe.open_stream(site.url("missing"), rules=FAST) as answer:
        assert answer.status == 404


def test_a_stalled_stream_is_ended_as_something_to_try_again(site):
    site.files["f.bin"] = Served(payload(200_000), stall_after=32768)
    started = time.monotonic()
    with pytest.raises(LabError) as caught, fe.open_stream(site.url("f.bin"), rules=FAST) as answer:
        for _ in answer.chunks():
            pass
    assert "under 1 kB a second over 0.4 seconds" in caught.value.message
    assert caught.value.retryable is True and time.monotonic() - started < 2.5


def test_waiting_on_a_speed_limit_is_not_a_stall(site):
    site.files["f.bin"] = Served(payload(40000))
    strict = fe.TimeRules(first_byte_seconds=2.0, min_bytes_per_second=10_000_000, speed_window_seconds=0.2, longest_seconds=None)
    received = bytearray()
    with fe.open_stream(site.url("f.bin"), rules=strict) as answer:
        for chunk in answer.chunks():
            received += chunk
            with answer.held():
                time.sleep(0.25)  # longer than the window, at a speed far under the floor
    assert bytes(received) == site.files["f.bin"].data


def test_a_stream_can_be_stopped(site):
    site.files["f.bin"] = Served(payload(400_000), rate=100_000)
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    with pytest.raises(fe.FetchStopped), fe.open_stream(site.url("f.bin"), rules=FAST, should_stop=stop.is_set) as answer:
        for _ in answer.chunks():
            pass


def test_a_fetch_still_refuses_what_it_cannot_hold_and_says_how_large(site, monkeypatch):
    monkeypatch.setattr(fe, "MAX_BYTES", 1000)
    site.files["f.bin"] = Served(payload(5000))
    with pytest.raises(fe.TooLarge) as caught:
        fe.fetch(site.url("f.bin"))
    assert caught.value.size == 5000 and "larger than the limit" in caught.value.message
