"""The only module in the lab that sends anything to Cloudflare (lab-4gh.10, phase 3).

**Never by itself.** An `Action` is made only by a route the person pressed (Deploy, Run on
Workers AI, Delete on Workers AI), with the account ID and token they typed for it. The
transport is always passed in: the routes take it from `app.state.remote_run_transport`
(a stand-in, in the tests and the browser tests) or, when there is none, from
`real_transport()`, which refuses unless the call is inside `connecting_allowed()`, which
only those routes enter. So a test that forgets its stand-in fails instead of connecting.

**Bounded.** One `httpx.Client` per action, made for `https://api.cloudflare.com/client/v4/`
only (every address is checked before it is sent), following no redirect, ignoring proxy
settings from the environment, with httpx's own per-wait limits (connect 10 s; read, write
and pool 30 s) and two the lab adds: `PER_REQUEST_SECONDS` from just before a request is
sent to the end of its reply, and `PER_ACTION_SECONDS` for the whole action. An upload is
sent in chunks and a reply read in chunks, each checked against both deadlines and the
reply against `MAX_REPLY_BYTES`, so a slow trickle cannot hold a request open past its
deadline by more than one wait (30 s). Nothing retries.

**The token.** It is held by the action, sent only in the `Authorization` header, and
dropped when the action ends (`close`). Every reply text and error message passes through
`redact`, which replaces the token, the account ID and the fine-tune's id with
placeholders, before it can reach a record, a log or a reply. Python cannot wipe a string
from memory: dropping it means nothing in the lab refers to it any more.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import logging
import re
import threading
import time
from urllib.parse import quote

import httpx

from . import plan as plans
from .plan import HOST

API_BASE = f"https://{HOST}/client/v4/"
PER_REQUEST_SECONDS = 120.0
PER_ACTION_SECONDS = 300.0
MAX_REPLY_BYTES = 1024 * 1024
CHUNK = 64 * 1024
TIMEOUT = httpx.Timeout(connect=10.0, read=30.0, write=30.0, pool=30.0)
# What a token may be: printable characters with no spaces, at most 400 of them. Anything
# else is refused before any request, with an error that does not repeat it.
TOKEN = re.compile(r"[\x21-\x7e]{1,400}")
MAX_ERROR_CHARS = 500

_may_connect: ContextVar[bool] = ContextVar("remote_run_may_connect", default=False)


class _NotCloudflare(logging.Filter):
    """httpx logs every request's full address at INFO, and the account ID is in the address:
    a log line about a request to Cloudflare is dropped before any handler sees it."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            text = record.getMessage()
        except Exception:
            return False
        return HOST not in text


for _name in ("httpx", "httpcore.connection", "httpcore.http11", "httpcore.http2", "httpcore.proxy"):
    logging.getLogger(_name).addFilter(_NotCloudflare())


@contextmanager
def connecting_allowed():
    """Entered only by the routes the person pressed; nothing else may make a real transport."""
    token = _may_connect.set(True)
    try:
        yield
    finally:
        _may_connect.reset(token)


def real_transport() -> httpx.BaseTransport:
    if not _may_connect.get():
        raise RuntimeError("A real connection to Cloudflare is made only by a route the person pressed.")
    return httpx.HTTPTransport(retries=0)


class Failure(Exception):
    """A request that did not succeed. `message` has already been through `redact`."""

    def __init__(self, kind: str, message: str, *, request: int | None, status: int | None = None,
                 may_have_arrived: bool = True):
        super().__init__(message)
        self.kind, self.message, self.request, self.status = kind, message, request, status
        self.may_have_arrived = may_have_arrived

    def as_dict(self) -> dict:
        return dict(kind=self.kind, message=self.message, request=self.request, status=self.status,
                    may_have_arrived=self.may_have_arrived)


@dataclass
class Reply:
    status: int
    body: object
    milliseconds: float
    sent_bytes: int


def valid_token(token: str) -> bool:
    return isinstance(token, str) and TOKEN.fullmatch(token) is not None


class Action:
    """One action's requests, under one overall deadline, with one token."""

    def __init__(self, *, token: str, account_id: str, transport: httpx.BaseTransport,
                 clock=time.monotonic, stop: threading.Event | None = None,
                 per_request: float = PER_REQUEST_SECONDS, per_action: float = PER_ACTION_SECONDS):
        if transport is None:
            raise RuntimeError("An action needs its transport passed in.")
        if not valid_token(token):
            raise Failure("token_refused", "The token is not one the lab can send: it must be printable characters with no spaces.",
                          request=None, may_have_arrived=False)
        self._token, self._account = token, account_id
        self._finetune: str | None = None
        self._clock, self._stop = clock, stop
        self._per_request, self._per_action = per_request, per_action
        self._started = clock()
        self._client = httpx.Client(transport=transport, follow_redirects=False, trust_env=False, timeout=TIMEOUT)
        # Only the headers the plan shows: httpx's own (its name and version as User-Agent,
        # compression, keep-alive) are removed; Host and Content-Length are added per request.
        for name in list(self._client.headers):
            del self._client.headers[name]
        self._client.headers.update({name: value for name, value, _ in plans.CLIENT_HEADERS
                                     if name not in ("Host", "Content-Length")})

    # ------------------------------------------------------------ secrets

    def learn_finetune(self, finetune_id: str) -> None:
        self._finetune = finetune_id

    def redact(self, text: str) -> str:
        for secret, shown in ((self._token, "<token>"), (self._account, "<account>"), (self._finetune, "<finetune>")):
            if secret:
                text = text.replace(secret, shown).replace(quote(secret, safe=""), shown)
        return text

    def close(self) -> None:
        self._client.close()
        self._token = self._account = self._finetune = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ sending

    def _check(self, n: int, began: float, *, sending: bool = False) -> None:
        now = self._clock()
        # A stop ends what is still to be sent; a reply already coming is read to its end.
        if sending and self._stop is not None and self._stop.is_set():
            raise Failure("stopped", f"Stopped during request {n}. What was already sent may have reached Cloudflare.", request=n)
        if now - began > self._per_request:
            raise Failure("request_deadline", f"Request {n} took longer than {self._per_request:.0f} seconds, so the lab ended it. "
                          "What was already sent may have reached Cloudflare.", request=n)
        if now - self._started > self._per_action:
            raise Failure("action_deadline", f"The action took longer than {self._per_action:.0f} seconds, during request {n}, "
                          "so the lab ended it. What was already sent may have reached Cloudflare.", request=n)

    def send(self, n: int, method: str, path: str, *, json_bytes: bytes | None = None,
             multipart: tuple[str, bytes, bytes, bytes] | None = None) -> Reply:
        """Send one request and read its reply, both bounded. `path` is under `API_BASE`.
        `multipart` is (content type, bytes before the file, the file, bytes after)."""
        url = httpx.URL(API_BASE + path.lstrip("/"))
        if url.scheme != "https" or url.host != HOST or not url.path.startswith("/client/v4/") \
                or ".." in path or "//" in path or "?" in path or "#" in path or url.port is not None:
            raise Failure("address_refused", f"Request {n} would go to another address, so it was not sent.", request=n,
                          may_have_arrived=False)
        if self._stop is not None and self._stop.is_set():
            raise Failure("stopped", f"Stopped before request {n}; it was not sent.", request=n, may_have_arrived=False)
        began = self._clock()
        if began - self._started > self._per_action:
            raise Failure("action_deadline", f"The action took longer than {self._per_action:.0f} seconds before request {n}; "
                          "it was not sent.", request=n, may_have_arrived=False)
        headers = {"Authorization": f"Bearer {self._token}"}
        if json_bytes is not None:
            headers["Content-Type"] = "application/json"
            content, size = json_bytes, len(json_bytes)
        elif multipart is not None:
            content_type, head, data, tail = multipart
            headers["Content-Type"] = content_type
            size = len(head) + len(data) + len(tail)
            content = self._chunks(n, began, head, data, tail)
        else:
            content, size = None, 0
        if content is not None:
            headers["Content-Length"] = str(size)
        request = self._client.build_request(method, url, headers=headers, content=content)
        try:
            response = self._client.send(request, stream=True)
        except Failure:
            raise
        except httpx.ConnectError:
            raise Failure("unreachable", f"The lab could not reach {HOST} for request {n}. Nothing was sent.",
                          request=n, may_have_arrived=False) from None
        except httpx.TimeoutException:
            raise Failure("wait_limit", f"Request {n} waited longer than the lab allows for one step (connect 10 s, "
                          "send or read 30 s). What was already sent may have reached Cloudflare.", request=n) from None
        except httpx.HTTPError as error:
            raise Failure("transport", self.redact(f"Request {n} failed: {type(error).__name__}."), request=n) from None
        try:
            if 300 <= response.status_code < 400:
                raise Failure("redirect_refused", f"Cloudflare answered request {n} with a redirect ({response.status_code}); "
                              "the lab follows none.", request=n, status=response.status_code)
            raw = bytearray()
            try:
                for chunk in response.iter_bytes():
                    raw += chunk
                    if len(raw) > MAX_REPLY_BYTES:
                        raise Failure("reply_too_large", f"The reply to request {n} was larger than {MAX_REPLY_BYTES:,} bytes, "
                                      "so the lab stopped reading it.", request=n, status=response.status_code)
                    self._check(n, began)
            except httpx.TimeoutException:
                raise Failure("wait_limit", f"The reply to request {n} stopped for longer than 30 seconds.", request=n,
                              status=response.status_code) from None
            except httpx.HTTPError as error:
                raise Failure("transport", f"Reading the reply to request {n} failed: {type(error).__name__}.", request=n,
                              status=response.status_code) from None
            self._check(n, began)
        finally:
            response.close()
        try:
            body = json.loads(bytes(raw).decode("utf-8")) if raw else None
        except (UnicodeDecodeError, ValueError):
            body = None
        reply = Reply(response.status_code, body, (self._clock() - began) * 1000, size)
        if not 200 <= response.status_code < 300:
            raise Failure("refused_by_cloudflare", f"Cloudflare answered request {n} with {response.status_code}: "
                          f"{self.cloudflare_message(body)}", request=n, status=response.status_code)
        return reply

    def _chunks(self, n, began, head, data, tail):
        yield head
        for start in range(0, len(data), CHUNK):
            self._check(n, began, sending=True)
            yield data[start:start + CHUNK]
        self._check(n, began, sending=True)
        yield tail

    def cloudflare_message(self, body) -> str:
        """Cloudflare's own error text, if the reply holds any, cleaned of every secret and shortened."""
        found = []
        if isinstance(body, dict):
            for key in ("errors", "messages"):
                for item in body.get(key) or []:
                    if isinstance(item, dict) and isinstance(item.get("message"), str):
                        found.append(item["message"])
                    elif isinstance(item, str):
                        found.append(item)
        text = "; ".join(found) or "no message the lab could read"
        text = self.redact(text)
        return text if len(text) <= MAX_ERROR_CHARS else text[:MAX_ERROR_CHARS] + "…"
