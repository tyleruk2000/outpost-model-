"""The lab's one way to the operator-configured loopback Ollama.

Every Ollama call the lab makes goes through here: the knowledge-base lab and the
thinking lesson (``OllamaProvider`` in ``ollama.py``, asynchronous, reading bounded JSON
and NDJSON), Outpost chat's replay and the agents lab (synchronous, sending exact body
bytes with ``stream_chat`` and keeping the reply's bytes exactly as they arrive). Each
caller has the same guards: a numeric loopback address only (``endpoint``), no proxy
settings from the environment, no redirects, an identity encoding, and generation only
when the operator has said Ollama runs with cloud features off (``local_only_required``).
"""

import asyncio
from contextlib import aclosing, contextmanager
from dataclasses import dataclass
import ipaddress
import json
import os
import re
import threading
import time
from typing import Callable
from urllib.parse import urlsplit

import httpcore
import httpx

from modellab.errors import LabError


DEFAULT_URL = "http://127.0.0.1:11434"

# ---- every wait and byte budget for the local Ollama, with its reason ----
#
# Opening a loopback connection: it opens at once, or the daemon is not running.
CONNECT_SECONDS = 5
# The knowledge-base lab and the thinking lesson stream each reply and show it piece by
# piece, so a gap of a minute with no bytes means the daemon stopped answering.
IDLE_SECONDS = 60
# Their whole call, from the version check to the last piece, ends within the knowledge
# lab's experiment limit (``knowledge/limits.py`` EXPERIMENT_SECONDS is the same 180 s).
OVERALL_SECONDS = 180
# Their replies: JSON metadata (tags, show, version) and the streamed answer with its
# thinking, each bounded; one streamed line holds one small piece.
MAX_METADATA_BYTES = 2 * 1024 * 1024
MAX_STREAM_BYTES = 2 * 1024 * 1024
MAX_LINE_BYTES = 256 * 1024
MAX_ERROR_BYTES = 4096


@dataclass(frozen=True)
class Limits:
    """The waits and the reply budget of one synchronous caller.

    ``read_seconds`` is the wait for the next bytes. ``overall_seconds`` is the most one
    request may take in all, from sending it to its last byte, on the lab's monotonic
    clock. On the lab's own connections (``client`` with no transport given) every socket
    operation, the connect, each write and each read, waits no longer than the time left
    (``_DeadlineBackend``), so the limit ends the request whatever the daemon does: silent,
    headers or body a byte at a time, a request it never reads. When a wait ends at the
    limit the caller gets ``too_slow``; when the read wait ends first, the request fails
    as httpx's own timeout does, which each caller reports as Ollama not answering. The
    limit is also checked when the headers have arrived and after each piece of the body,
    which is all a transport given by a test has."""
    read_seconds: float
    max_reply_bytes: int
    overall_seconds: float
    too_large: Callable[[], LabError]
    too_slow: Callable[[], LabError]


def _too_slow(what: str, minutes: int, hint: str) -> Callable[[], LabError]:
    return lambda: LabError("ollama_timeout", f"Ollama did not finish {what} within {minutes} minutes, the lab's limit.",
                            hint, 504)


# Outpost chat's replay sends a recorded request (up to 4 MiB, Outpost's passages
# included) to a model that may first have to load, then streams the reply. It waits up
# to two minutes for the next bytes; the person's Stop ends a comparison, checked as each
# piece arrives. Every byte of the reply is kept as evidence, thinking included, up to
# 8 MiB. One request may take 15 minutes in all: up to two minutes for the model to load
# and read the prompt (the first bytes' wait), then Outpost's reply cap of 1,024 tokens
# at a little over one token a second, slower than a small model writes on a laptop's
# processor alone. A reply still going then is ended, with its bytes kept. The cap is not
# a setting the person can raise: the replay sends Outpost's recorded request unchanged,
# and Outpost asks every chat and answer for at most 1,024 tokens (``CHAT_MAX_TOKENS``
# and ``ANSWER_MAX_TOKENS`` in its server; the recorded fixtures here ask for 512).
REPLAY = Limits(
    read_seconds=120, max_reply_bytes=8 * 1024 * 1024, overall_seconds=15 * 60,
    too_large=lambda: LabError("outpost_chat_large", "Ollama's reply is larger than the lab keeps.", status=502),
    too_slow=_too_slow("this reply", 15, "Check that Ollama is still answering, or compare a smaller model. "
                                         "The bytes that arrived are saved with this comparison."))
# The warm-up sends the first case's settings with no messages, so Ollama only loads the
# model and answers, once loaded, with one small JSON object (about 200 bytes): the
# replay's two-minute wait for that answer, three minutes in all, and 64 KiB.
WARM_UP = Limits(
    read_seconds=REPLAY.read_seconds, max_reply_bytes=64 * 1024, overall_seconds=3 * 60,
    too_large=lambda: LabError("outpost_chat_large", "Ollama's reply to the warm-up is larger than the lab keeps.", status=502),
    too_slow=_too_slow("loading the model", 3, "Check that Ollama is still answering; the cases were sent without waiting longer."))
# The agents lab sends each call with ``stream: false``, so no byte arrives until the
# model has finished: the wait for the first byte covers the whole generation, three
# minutes, the model's loading included (the lab's own reply cap is NUM_PREDICT, 512
# tokens). The reply is one JSON object of at most 2 MiB, like the streamed budget
# above; over the loopback it arrives in well under a second, so four minutes in all is
# longer than any call the read wait lets through, and only a daemon that drips the
# reply reaches it.
AGENTS = Limits(
    read_seconds=180, max_reply_bytes=2 * 1024 * 1024, overall_seconds=4 * 60,
    too_large=lambda: LabError("ollama_reply_large", "Ollama returned more data than the lab keeps.",
                               "Try a smaller output limit.", 502),
    too_slow=_too_slow("this model call", 4, "Check that Ollama is still answering, or try a smaller model or context size."))
# The speed, size and quality lesson times one streamed reply of at most 64 tokens
# (``edge/bench.py`` MAX_NEW_TOKENS) in a model that may first have to load: the replay's
# two-minute wait for the first bytes (the load and the prompt), then 64 tokens, which at
# a little over one token a second take about another minute; four minutes in all. Each
# streamed line holds one small piece (about 200 bytes), so 64 of them and the final
# counts are some 15 KB; 1 MiB leaves room for a model that thinks despite ``think: false``
# until its 64 tokens are spent.
EDGE_REFERENCE = Limits(
    read_seconds=120, max_reply_bytes=1024 * 1024, overall_seconds=4 * 60,
    too_large=lambda: LabError("edge_ollama_large", "Ollama's reply is larger than the lab keeps for one reference reply.",
                               status=502),
    too_slow=_too_slow("this reference reply", 4, "Check that Ollama is still answering, or choose a smaller model."))
# Its metadata calls (``/api/show`` and ``/api/ps``) answer from what the daemon holds, at
# once over the loopback: half a minute for the bytes, a minute in all. Their bodies are
# read within MAX_METADATA_BYTES by the caller.
EDGE_METADATA = Limits(
    read_seconds=30, max_reply_bytes=MAX_METADATA_BYTES, overall_seconds=60,
    too_large=lambda: large_reply(),
    too_slow=lambda: LabError("ollama_timeout", "Ollama did not describe the model within a minute, the lab's limit.",
                              "Check that Ollama is still answering, then try again.", 504))

# The distillation lesson labels one query per call with ``stream: false`` and at most
# 16 tokens (``distil/task.py`` NUM_PREDICT), so the wait for the first byte covers the
# model's loading and the whole reply: a minute, where the design-time probes took 1.8 to
# 3.3 s with loading on this busy Mac; two minutes in all. The reply is one JSON object
# with at most 16 positions of 20 alternatives each (about 1.5 KB a position in the real
# replies of 28 December 2026, so about 25 KB at most); 64 KiB, where the largest of
# 1,923 measured replies was 10,826 bytes. Re-set from phase 2's labelling pass of 28
# December 2026 (1,923 calls, load average 65 to 85 on 12 cores): the slowest took 0.91 s
# on the lab's clock, and phase 1's slowest, with 1.9 s of loading, 2.3 s; four times that
# is 9.3 s. The wait for the first bytes is 30 s, to leave room for the teacher to load
# again after another program's model took its place (loads of up to 3.5 s were seen in
# the design-time probes); two minutes in all, for a daemon that drips its reply.
DISTIL_LABEL = Limits(
    read_seconds=30, max_reply_bytes=64 * 1024, overall_seconds=2 * 60,
    too_large=lambda: LabError("distil_teacher_large", "The teacher's reply is larger than the lab keeps for one label.",
                               "Check the model in Ollama; a label reply is a few kilobytes.", 502),
    too_slow=_too_slow("labelling this query", 2, "Check that Ollama is still answering, then try again."))
# A generation call of the same lesson asks the teacher for ten short queries with
# ``stream: false`` and at most 400 tokens (``distil/topics.py``), so again no byte arrives
# until the reply is written. Re-set from phase 2's generation pass of 28 December 2026
# (336 calls, load average 53 to 84 on 12 cores, a median of 1.9 s and 68 tokens a call,
# 38 tokens a second): the slowest call took 11.8 s, and four times that is 47 s, so a
# minute for the first bytes and two minutes in all. The largest reply was 2,367 bytes;
# 64 KiB.
DISTIL_GENERATE = Limits(
    read_seconds=60, max_reply_bytes=64 * 1024, overall_seconds=2 * 60,
    too_large=lambda: LabError("distil_teacher_large", "The teacher's reply is larger than the lab keeps for one "
                               "generation call.", "Check the model in Ollama; a reply of ten queries is about two "
                               "kilobytes.", 502),
    too_slow=_too_slow("writing these queries", 2, "Check that Ollama is still answering, then resume the set."))
# The same lesson's general requests ("what is 12 times 7") are sent as they are, with
# ``stream: false``, thinking off and at most 64 tokens (``distil/experiment.py``
# GENERAL_TOKENS), and no log-probabilities, so the reply is one small JSON object and its
# first byte comes when it is written. Their times were not recorded on 28 December 2026
# (phase 3 sent them under DISTIL_LABEL, sized for a 16-token label), so this is worked out
# from phase 2's generation pass on the same teacher, not measured: 64 tokens at the 38
# tokens a second it measured is 1.7 s, and with the longest load seen (3.5 s in the
# design-time probes) 5.2 s; four times that is 21 s, so 30 s for the first bytes and a
# minute in all. The longest of the 20 replies' text was under 300 characters; a reply
# holds that once, escaped, with Ollama's counts around it, so 16 KiB.
DISTIL_GENERAL = Limits(
    read_seconds=30, max_reply_bytes=16 * 1024, overall_seconds=60,
    too_large=lambda: LabError("distil_teacher_large", "The teacher's reply to a general request is larger than the "
                               "lab keeps for one.", "Check the model in Ollama; a reply of 64 tokens is under a "
                               "kilobyte.", 502),
    too_slow=lambda: LabError("ollama_timeout", "Ollama did not finish answering this request within a minute, the "
                              "lab's limit.", "Check that Ollama is still answering, then score the student again.",
                              504))

# The synchronous clients' clock for the overall limit, read on each request (a test sets its own).
monotonic = time.monotonic

PATHS = {"/api/version": "GET", "/api/tags": "GET", "/api/show": "POST", "/api/chat": "POST"}
CONTEXT_OVERFLOW = re.compile(r"request \([0-9]+ tokens\) exceeds the available context size \([0-9]+ tokens\), try increasing it")
TAG_PART = r"[A-Za-z0-9][A-Za-z0-9._-]*"
NAMESPACE = r"[A-Za-z0-9][A-Za-z0-9_-]*"
MODEL_TAG = re.compile(rf"(?:registry\.ollama\.ai/)?(?:{NAMESPACE}/)?{TAG_PART}:{TAG_PART}")
REMOTE_FIELDS = {"remote", "cloud", "remotehost", "remotemodel", "remotemodelname", "isremote", "iscloud"}


def endpoint(address: str) -> str:
    """Canonicalise a root-only numeric loopback URL before any request."""
    invalid = LabError("ollama_address", "Set Ollama to a numeric loopback address.",
                       "Use an address such as http://127.0.0.1:11434 in MODELLAB_OLLAMA_URL.", 422)
    if not re.fullmatch(r"https?://(?:\[[a-fA-F0-9:]+\]|[0-9.]+)(?::[1-9][0-9]{0,4})?/?", address):
        raise invalid
    try:
        url = urlsplit(address)
        ip = ipaddress.ip_address(url.hostname)
        port = url.port
    except ValueError:
        raise invalid from None
    # Reject IPv4-mapped IPv6 spellings as well as non-loopback addresses.
    if not ip.is_loopback or (ip.version == 6 and ip != ipaddress.IPv6Address("::1")):
        raise invalid
    host = f"[{ip}]" if ip.version == 6 else str(ip)
    return f"{url.scheme}://{host}" + (f":{port}" if port is not None else "")


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def whole_characters(value):
    """A parsed reply with each lone surrogate escape read as U+FFFD, the replacement character.

    JSON allows an escape for half of a UTF-16 pair ("\\ud800"); ``json.loads`` reads it into
    a string that no UTF-8 text can hold, so saving or sending it again would raise. The
    lab keeps such a reply and shows the replacement character where the half stood (the
    owner's decision, 26 December 2026); the reply's bytes are kept as received."""
    if isinstance(value, str):
        return _LONE_SURROGATE.sub("�", value)
    if isinstance(value, list):
        return [whole_characters(item) for item in value]
    if isinstance(value, dict):
        return {whole_characters(key): whole_characters(item) for key, item in value.items()}
    return value


def reply_error() -> LabError:
    return LabError("ollama_reply", "Ollama returned an incomplete or unfamiliar reply.",
                    "Check the local Ollama version and try again.", 502)


def large_reply() -> LabError:
    return LabError("ollama_reply_large", "Ollama returned more data than the lab can keep.",
                    "Try a shorter prompt or a smaller output limit.", 502)


def _timeout_error() -> LabError:
    return LabError("ollama_timeout", "The local Ollama request ran out of time.",
                    "Check Ollama or try a smaller context or output limit.", 504)


def _unique_keys(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("duplicate JSON key")
        obj[key] = value
    return obj


def _nonfinite(_value):
    raise ValueError("non-finite JSON number")


def _json_object(raw: bytes | bytearray) -> dict:
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys, parse_constant=_nonfinite)
    except (ValueError, RecursionError):
        raise reply_error() from None
    if not isinstance(data, dict):
        raise reply_error()
    return data


async def _watch_stop(check_stop):
    # Poll the worker's own cancellation check while the HTTP task is between bytes.
    # This needs no transport thread and preserves the worker's cancellation exception.
    while True:
        check_stop()
        await asyncio.sleep(0.05)


async def _run(target, operation, check_stop, seconds, transport):
    budget = asyncio.timeout(seconds)
    try:
        async with budget, httpx.AsyncClient(
            base_url=target,
            timeout=httpx.Timeout(IDLE_SECONDS, connect=CONNECT_SECONDS),
            trust_env=False,
            follow_redirects=False,
            headers={"Accept-Encoding": "identity"},
            transport=transport,
        ) as client:
            if check_stop is None:
                return await operation(client)
            request = asyncio.create_task(operation(client))
            stop = asyncio.create_task(_watch_stop(check_stop))
            try:
                done, _ = await asyncio.wait((request, stop), return_when=asyncio.FIRST_COMPLETED)
                if stop in done:
                    stop.result()  # Re-raise the worker's cancellation without translating it.
                check_stop()
                return request.result()
            finally:
                request.cancel()
                stop.cancel()
                await asyncio.gather(request, stop, return_exceptions=True)
    except TimeoutError:
        if budget.expired():
            raise _timeout_error() from None
        raise


def run(target, operation, check_stop=None, *, deadline=None, transport=None):
    """Run one provider operation in the calling worker, closing HTTP on any exit."""
    if check_stop is not None:
        check_stop()
    seconds = OVERALL_SECONDS if deadline is None else min(OVERALL_SECONDS, deadline - time.monotonic())
    if seconds <= 0:
        raise _timeout_error()
    return asyncio.run(_run(target, operation, check_stop, seconds, transport))


async def _chunks(client, path, payload=None):
    chat = path == "/api/chat"
    limit = MAX_STREAM_BYTES if chat else MAX_METADATA_BYTES
    mime = "application/x-ndjson" if chat else "application/json"
    try:
        async with client.stream(PATHS[path], path, json=payload, headers={"Accept": mime}) as response:
            encoding = response.headers.get("content-encoding", "identity").strip().lower()
            content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if response.status_code != 200:
                if chat and response.status_code in {400, 413}:
                    if encoding == "identity" and content_type == "application/json":
                        await _inspect_chat_rejection(response)
                    raise LabError("ollama_chat_rejected", "Ollama refused the chat request.",
                                   "Check the model and options, or try a smaller context and prompt.", 502)
                raise LabError("ollama_connection", "The local Ollama request was rejected.",
                               "Check the configured address and the selected model in Ollama.", 502)
            if encoding != "identity" or content_type != mime:
                raise reply_error()
            size = 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > limit:
                    raise large_reply()
                yield chunk
                # A buffered response can otherwise parse many frames without yielding to Stop.
                await asyncio.sleep(0)
    except LabError:
        raise
    except httpx.TimeoutException:
        raise _timeout_error() from None
    except Exception:
        # A transport exception can include the daemon's body or an invalid header.
        raise LabError("ollama_connection", "The lab could not read from local Ollama.",
                       "Check that your local Ollama process is running and try again.", 502) from None


async def metadata(client, path, payload=None) -> dict:
    content = bytearray()
    async with aclosing(_chunks(client, path, payload)) as chunks:
        async for chunk in chunks:
            content.extend(chunk)
    data = _json_object(content)
    if "error" in data:
        raise reply_error()
    return data


def _check_context_overflow(message):
    if isinstance(message, str) and CONTEXT_OVERFLOW.fullmatch(message):
        raise LabError("ollama_context_overflow", "Ollama refused the prompt because it exceeded the available context.",
                       "Use fewer or shorter passages, or choose a larger context size.", 422)


async def _inspect_chat_rejection(response):
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(body) + len(chunk) > MAX_ERROR_BYTES:
            return
        body.extend(chunk)
    try:
        data = _json_object(body)
    except LabError:
        return
    _check_context_overflow(data.get("error"))


def _chat_frame(raw):
    # A lone surrogate escape in the model's text reads as U+FFFD (lab-bl5), so the answer
    # can be shown and saved rather than refused.
    data = whole_characters(_json_object(raw))
    if "error" in data:
        _check_context_overflow(data["error"])
        raise reply_error()
    return data


async def chat_frames(client, payload):
    """Read complete UTF-8 JSON lines, counting bytes before decoding text."""
    pending = bytearray()
    async with aclosing(_chunks(client, "/api/chat", payload)) as chunks:
        async for chunk in chunks:
            lines = chunk.split(b"\n")
            for index, line in enumerate(lines):
                if len(pending) + len(line) > MAX_LINE_BYTES:
                    raise large_reply()
                pending.extend(line)
                if index < len(lines) - 1:
                    if pending.strip():
                        yield _chat_frame(pending)
                    pending.clear()
    if pending.strip():
        yield _chat_frame(pending)



# ---- which installed models are local ----

def local_tag(tag) -> bool:
    """A full local model tag such as ``qwen3:0.6b``; a name with a cloud or remote part is not."""
    if not isinstance(tag, str) or len(tag) > 256 or not MODEL_TAG.fullmatch(tag):
        return False
    return not (set(re.split(r"[/.:_-]", tag.casefold())) & {"cloud", "remote"})


def remote_fields(value) -> bool:
    """Whether any field, at any depth, marks the model as remote or cloud.

    A local tag may be a cloud alias. Check metadata from both the list and show calls."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            for key, field in item.items():
                normalised = key.replace("_", "").replace("-", "").casefold()
                if normalised in REMOTE_FIELDS and field is not None and field is not False and field != "":
                    return True
                pending.append(field)
    return False


def installed_models(entries) -> list[dict]:
    """The entries of an ``/api/tags`` list that are local models: cloud aliases left out."""
    return [entry for entry in entries if isinstance(entry, dict) and local_tag(entry.get("name"))
            and not remote_fields(entry)]


# ---- the operator's statement and the daemon's address ----

def configured_endpoint() -> str:
    """The canonical address from ``MODELLAB_OLLAMA_URL``, read now."""
    return endpoint(os.environ.get("MODELLAB_OLLAMA_URL", DEFAULT_URL))


def local_only_attested() -> bool:
    """Whether the operator set ``MODELLAB_OLLAMA_LOCAL_ONLY=1`` (a statement, not a check)."""
    return os.environ.get("MODELLAB_OLLAMA_LOCAL_ONLY") == "1"


def local_only_refusal() -> LabError:
    # An Ollama with cloud features on could send a request off the machine.
    return LabError("ollama_local_only", "Ollama generation requires local-only configuration.",
                    "Disable cloud features in your Ollama and set MODELLAB_OLLAMA_LOCAL_ONLY=1 before starting the lab.",
                    403)


def local_only_required() -> None:
    """Refuse generation unless the operator attested, now, that Ollama is local-only."""
    if not local_only_attested():
        raise local_only_refusal()


def not_running(address: str) -> LabError:
    return LabError("ollama_connection", f"Ollama is not answering at {address}.",
                    "Start Ollama on this computer (for example, open the Ollama app), then try again.", 502)


# ---- the synchronous half: exact bytes out, exact bytes back ----

class _Due(threading.local):
    """When the request now running on this thread must end, and whether its one late read was used.

    A client is used by one thread at a time (each caller makes its own), and the body of
    a reply is read on the thread that sent the request, so the moment is per thread."""
    ends: float | None = None
    late_read_used: bool = False

    def wait(self, timeout: float | None) -> float | None:
        """The caller's wait, or the time left if that is shorter (zero or less: none left)."""
        if self.ends is None:
            return timeout
        left = self.ends - monotonic()
        return left if timeout is None or left < timeout else timeout


class _DeadlineStream(httpcore.NetworkStream):
    """One connection whose every wait is cut to the time left before the request's limit.

    A wait cut short raises httpcore's own timeout, so httpcore closes the connection and
    drops it from the pool as it does after any timeout. Once the time is up, one more
    read is made that waits a millisecond, so bytes already on the socket as the limit
    falls (a reply finishing at that instant) are taken rather than lost; the next fails."""

    def __init__(self, inner: httpcore.NetworkStream, due: _Due):
        self.inner, self.due = inner, due

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        wait = self.due.wait(timeout)
        if wait is not None and wait <= 0:
            if self.due.late_read_used:
                raise httpcore.ReadTimeout("the overall limit")
            self.due.late_read_used = True
            wait = _LATE_READ_SECONDS
        return self.inner.read(max_bytes, wait)

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        # As httpcore's own write, one send at a time, but with the wait worked out again
        # before each send: a daemon that takes the request a little at a time cannot
        # stretch one wait into many.
        sock, buffer = self.inner.get_extra_info("socket"), memoryview(buffer)
        while buffer:
            wait = self.due.wait(timeout)
            if wait is not None and wait <= 0:
                raise httpcore.WriteTimeout("the overall limit")
            try:
                sock.settimeout(wait)
                buffer = buffer[sock.send(buffer):]
            except TimeoutError as error:
                raise httpcore.WriteTimeout(error) from error
            except OSError as error:
                raise httpcore.WriteError(error) from error

    def close(self) -> None:
        self.inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        wait = self.due.wait(timeout)
        if wait is not None and wait <= 0:
            raise httpcore.ConnectTimeout("the overall limit")
        return _DeadlineStream(self.inner.start_tls(ssl_context, server_hostname, wait), self.due)

    def get_extra_info(self, info: str):
        return self.inner.get_extra_info(info)


# The one read made after the limit has fallen: bytes already on the socket come back at
# once; a millisecond is long enough for the kernel to hand them over, and short enough
# that the limit is still kept.
_LATE_READ_SECONDS = 0.001


class _DeadlineBackend(httpcore.SyncBackend):
    """httpcore's own sockets, with the connect and every later wait cut to the time left."""

    def __init__(self, due: _Due):
        self.due = due

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        wait = self.due.wait(timeout)
        if wait is not None and wait <= 0:
            raise httpcore.ConnectTimeout("the overall limit")
        return _DeadlineStream(super().connect_tcp(host, port, wait, local_address, socket_options), self.due)


class _Deadline(httpx.BaseTransport):
    """Ends any request on a synchronous client that runs past its overall limit."""

    def __init__(self, inner: httpx.BaseTransport, limits: Limits, due: _Due | None = None):
        self.inner, self.limits, self.due = inner, limits, due if due is not None else _Due()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        ends = monotonic() + self.limits.overall_seconds
        self.due.ends, self.due.late_read_used = ends, False
        try:
            response = self.inner.handle_request(request)
        except httpx.TimeoutException:
            # A wait cut to the time left ends at the limit: that is the limit's message.
            # A read wait that ended first is httpx's, and the caller's to report.
            if monotonic() >= ends:
                raise self.limits.too_slow() from None
            raise
        if monotonic() > ends:
            response.close()
            raise self.limits.too_slow()
        return httpx.Response(response.status_code, headers=response.headers, extensions=response.extensions,
                              stream=_TimedStream(response.stream, ends, self.limits.too_slow))

    def close(self) -> None:
        self.inner.close()


class _TimedStream(httpx.SyncByteStream):
    def __init__(self, stream, ends: float, too_slow: Callable[[], LabError]):
        self.stream, self.ends, self.too_slow = stream, ends, too_slow

    def __iter__(self):
        try:
            for chunk in self.stream:
                yield chunk  # Given before the check, so the bytes kept are every byte read.
                if monotonic() > self.ends:
                    raise self.too_slow()
        except httpx.TimeoutException:
            if monotonic() >= self.ends:
                raise self.too_slow() from None
            raise

    def close(self) -> None:
        self.stream.close()


def _lab_transport(due: _Due) -> httpx.HTTPTransport:
    """httpx's own transport, its pool connecting through ``_DeadlineBackend``.

    httpx 0.29 takes no network backend, so the one its pool made is replaced before any
    connection exists (httpx and httpcore are pinned in ``uv.lock``; the silent-daemon
    tests fail if this stops taking effect)."""
    transport = httpx.HTTPTransport(trust_env=False)
    # Looked up with getattr, so a changed httpx fails here by name, not as an AttributeError
    # that a caller (``AgentOllama.models``) would report as Ollama not answering.
    pool = getattr(transport, "_pool", None)
    if not isinstance(pool, httpcore.ConnectionPool) or \
            not isinstance(getattr(pool, "_network_backend", None), httpcore.SyncBackend):
        raise RuntimeError("httpx's transport no longer has the connection pool the lab's time limit relies on")
    pool._network_backend = _DeadlineBackend(due)
    return transport


def client(limits: Limits, transport=None) -> httpx.Client:
    """A client for the configured address with the lab's guards and the caller's waits."""
    due = _Due()
    inner = transport if transport is not None else _lab_transport(due)
    return httpx.Client(base_url=configured_endpoint(), transport=_Deadline(inner, limits, due), trust_env=False,
                        follow_redirects=False, timeout=httpx.Timeout(limits.read_seconds, connect=CONNECT_SECONDS),
                        headers={"Accept-Encoding": "identity"})


@contextmanager
def stream_chat(session: httpx.Client, body: bytes, limits: Limits, received: bytearray):
    """POST ``body`` to ``/api/chat`` byte for byte; give the status and the reply's chunks.

    Each chunk is added to ``received`` before it is given, so the bytes kept are exactly
    the bytes read, and a reply over the caller's budget raises its ``too_large`` error
    with every byte read so far kept. A status other than 200 is given like any other, so
    the caller keeps Ollama's refusal as a reply."""
    with session.stream("POST", "/api/chat", content=body, headers={"Content-Type": "application/json"}) as response:
        def chunks():
            for chunk in response.iter_bytes():
                received.extend(chunk)
                if len(received) > limits.max_reply_bytes:
                    raise limits.too_large()
                yield chunk
        yield response.status_code, chunks()
