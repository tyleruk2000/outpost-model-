"""Bounded JSON and NDJSON reads from the one operator-configured loopback endpoint."""

import asyncio
from contextlib import aclosing
import ipaddress
import json
import re
import time
from urllib.parse import urlsplit

import httpx

from modellab.errors import LabError


CONNECT_SECONDS = 5
IDLE_SECONDS = 60
OVERALL_SECONDS = 180
MAX_METADATA_BYTES = 2 * 1024 * 1024
MAX_STREAM_BYTES = 2 * 1024 * 1024
MAX_LINE_BYTES = 256 * 1024
MAX_ERROR_BYTES = 4096
PATHS = {"/api/version": "GET", "/api/tags": "GET", "/api/show": "POST", "/api/chat": "POST"}
CONTEXT_OVERFLOW = re.compile(r"request \([0-9]+ tokens\) exceeds the available context size \([0-9]+ tokens\), try increasing it")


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
    data = _json_object(raw)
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
