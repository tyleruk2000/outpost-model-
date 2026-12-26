"""One attempt from the gateway to the local Ollama, ended by its own time limit.

Built on the lab's one Ollama transport (``knowledge/ollama_transport.py``): its
``client`` (the configured numeric loopback address, no proxy settings, no redirects, an
identity encoding), ``stream_chat`` (the exact bytes out, every byte back kept as it
arrives) and ``local_only_required``. The transport is not edited, and the agents lab's
``AgentOllama.chat`` is not reused: that call reports every failure, a timeout included, as
"not answering", and the gateway must tell the two apart.

**How an attempt of ``seconds`` is ended.** Three things, the first that fires wins:

1. the transport's waits, from a ``Limits`` whose ``read_seconds`` and ``overall_seconds``
   are both ``seconds`` (so a silent daemon is ended by the read wait);
2. the transport's overall check, after the headers and after each piece of the body;
3. this module's own **watchdog**, because neither of those ends a daemon that sends its
   headers, or its body, a byte at a time inside each read wait (the transport's known
   gap, ticket lab-dte). The attempt opens its connection through a network backend of its
   own that keeps the socket; a timer started as the attempt starts shuts that socket
   down (``shutdown(SHUT_RDWR)``, which wakes a read blocked on it, where closing it from
   another thread does not on Linux) when ``seconds`` have passed, and the attempt is
   reported ``timed_out``. The connect wait is also cut to what is left.

So every attempt through a real socket ends within ``seconds`` plus the time the system
takes to run the timer's thread and wake the read: measured by
``tests/test_gateway_sockets.py`` against a silent daemon, one dripping its body and one
dripping its headers. (A test that passes its own ``transport`` gets no watchdog: an
in-process fake has no socket to shut and never blocks.)

Outcomes (``Attempt.ended``): ``ok`` (200 and a JSON object), ``timed_out``,
``not_answering`` (connection refused, or broken without a reply), ``refused`` (4xx),
``server_error`` (5xx), ``too_large`` (over ``MAX_REPLY_BYTES``), ``bad_reply`` (200 but
not a JSON object).
"""

import json
import socket
import threading
from dataclasses import dataclass
from time import perf_counter

import httpcore
import httpx

from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama

MAX_REPLY_BYTES = 2 * 1024 * 1024  # as the agents lab's AGENTS budget
_TOO_SLOW, _TOO_LARGE = "gateway_attempt_time", "gateway_reply_large"


@dataclass(frozen=True)
class Attempt:
    ended: str
    status: int | None
    request: bytes
    response: bytes
    reply: dict | None
    wall_ms: float
    context_overflow: bool = False


def limits(seconds: float) -> ollama.Limits:
    return ollama.Limits(
        read_seconds=seconds, max_reply_bytes=MAX_REPLY_BYTES, overall_seconds=seconds,
        too_large=lambda: LabError(_TOO_LARGE, "Ollama's reply is larger than the gateway keeps.", status=502),
        too_slow=lambda: LabError(_TOO_SLOW, "The attempt ran out of time.", status=504))


class _Watch(httpcore.NetworkBackend):
    """A network backend that keeps the attempt's sockets, so the watchdog can shut them."""

    def __init__(self, seconds: float):
        self.inner = httpcore.SyncBackend()
        self.ends = perf_counter() + seconds
        self.expired = False
        self._lock = threading.Lock()
        self._sockets: list[socket.socket] = []
        self._timer = threading.Timer(seconds, self.fire)
        self._timer.daemon = True
        self._timer.name = "agents-gateway-watchdog"

    def start(self):
        self._timer.start()

    def cancel(self):
        self._timer.cancel()

    def fire(self):
        with self._lock:
            self.expired = True
            for sock in self._sockets:
                self._shut(sock)

    @staticmethod
    def _shut(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        left = max(0.001, self.ends - perf_counter())
        stream = self.inner.connect_tcp(host, port, min(timeout, left) if timeout is not None else left,
                                        local_address, socket_options)
        sock = stream.get_extra_info("socket")
        with self._lock:
            if sock is not None:
                self._sockets.append(sock)
                if self.expired:
                    self._shut(sock)
        return stream

    def connect_unix_socket(self, path, timeout=None, socket_options=None):  # pragma: no cover - never configured
        raise httpcore.ConnectError("the gateway connects only to a loopback address")

    def sleep(self, seconds):  # pragma: no cover - used only by retries, which are off
        self.inner.sleep(seconds)


class _Stream(httpx.SyncByteStream):
    def __init__(self, inner):
        self.inner = inner

    def __iter__(self):
        yield from self.inner

    def close(self):
        if hasattr(self.inner, "close"):
            self.inner.close()


class _Transport(httpx.BaseTransport):
    """``httpx.HTTPTransport``'s work, over a pool whose network backend is the watch."""

    def __init__(self, watch: _Watch):
        self.pool = httpcore.ConnectionPool(max_connections=1, network_backend=watch)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self.pool.handle_request(httpcore.Request(
            method=request.method,
            url=httpcore.URL(scheme=request.url.raw_scheme, host=request.url.raw_host, port=request.url.port,
                             target=request.url.raw_path),
            headers=request.headers.raw, content=request.stream, extensions=request.extensions))
        return httpx.Response(status_code=response.status, headers=response.headers,
                              stream=_Stream(response.stream), extensions=response.extensions)

    def close(self):
        self.pool.close()


_CONNECT = (httpx.ConnectError, httpcore.ConnectError, httpx.ConnectTimeout, httpcore.ConnectTimeout,
            ConnectionError)
_TIMEOUT = (httpx.TimeoutException, httpcore.TimeoutException, TimeoutError)


def send(body: bytes, seconds: float, transport=None) -> Attempt:
    """POST ``body`` to Ollama's ``/api/chat`` as one attempt of at most ``seconds``.

    Raises the transport's local-only refusal before anything is sent; every other
    failure is an ``Attempt`` with its outcome and every byte that arrived."""
    ollama.local_only_required()
    attempt_limits = limits(seconds)
    watch = None
    if transport is None:
        watch = _Watch(seconds)
        transport = _Transport(watch)
        watch.start()
    received = bytearray()
    status = None
    started = perf_counter()
    ended = None
    try:
        with ollama.client(attempt_limits, transport) as session, \
                ollama.stream_chat(session, body, attempt_limits, received) as (status, chunks):
            for _ in chunks:
                pass
    except LabError as error:
        if error.code == _TOO_SLOW:
            ended = "timed_out"
        elif error.code == _TOO_LARGE:
            ended = "too_large"
        else:
            raise
    except Exception as error:  # what a broken, refused or shut connection raises, in httpx's or httpcore's types
        if watch is not None and watch.expired:
            ended = "timed_out"
        elif isinstance(error, _CONNECT):
            ended = "not_answering"
        elif isinstance(error, _TIMEOUT):
            ended = "timed_out"
        else:
            ended = "not_answering"
    finally:
        if watch is not None:
            watch.cancel()
    wall_ms = round((perf_counter() - started) * 1000, 1)
    if ended is None and watch is not None and watch.expired:
        # The socket was shut as the last bytes came: a reply that ends at a closed
        # connection may be cut short, so it is not trusted.
        ended = "timed_out"
    reply = None
    overflow = False
    if ended is None:
        try:
            parsed = ollama.whole_characters(json.loads(bytes(received)))
        except (ValueError, RecursionError):
            parsed = None
        if status == 200:
            reply = parsed if isinstance(parsed, dict) and "error" not in parsed else None
            ended = "ok" if reply is not None else "bad_reply"
        elif 400 <= status < 500:
            ended = "refused"
            error_text = parsed.get("error") if isinstance(parsed, dict) else None
            overflow = isinstance(error_text, str) and ollama.CONTEXT_OVERFLOW.fullmatch(error_text) is not None
        elif status >= 500:
            ended = "server_error"
        else:
            ended = "bad_reply"
    return Attempt(ended, status, body, bytes(received), reply, wall_ms, overflow)
