"""Answer only requests addressed to this machine by its own name.

The server listens on 127.0.0.1, so nothing outside the machine can connect to it. A web
page open in the person's browser can, though, by "DNS rebinding": its site makes its
own name (say `evil.example`) point at 127.0.0.1, and the browser then treats the lab as
part of that site and lets the page read the lab's answers, the person's files among
them. Such a request still names the site in its `Host` header (and, from a script, in
its `Origin` header), so every request whose `Host` or `Origin` is not one of the lab's
own names is refused before any route sees it.
"""

import json
from collections.abc import Awaitable, Callable, Iterable
from urllib.parse import urlsplit

# The names this machine answers to on its own loopback address.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")

Scope = dict
Receive = Callable[[], Awaitable[dict]]
Send = Callable[[dict], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def host_name(host: str) -> str | None:
    """The name in a `Host` header (`127.0.0.1:8321` gives `127.0.0.1`, `[::1]:8321`
    gives `::1`), lower-cased, or None if the header is not a name with an optional port."""
    host = host.strip().lower()
    if host.startswith("["):
        # An IPv6 address is written in brackets, since it is full of colons itself.
        name, bracket, rest = host[1:].partition("]")
        if not bracket:
            return None
    else:
        name, colon, port = host.partition(":")
        rest = colon + port
    # After the name: nothing, or a colon and a port number.
    if rest and not (rest.startswith(":") and rest[1:].isdecimal()):
        return None
    # `localhost.` (with the root's dot) is the same name as `localhost`.
    return name.removesuffix(".") or None


def origin_name(origin: str) -> str | None:
    """The host name in an `Origin` header, or None if it names no http(s) host."""
    try:
        parts = urlsplit(origin.strip())
        parts.port  # noqa: B018 -- raises ValueError for a port that is not a number
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return None
    return parts.hostname.removesuffix(".")


class TrustedHostMiddleware:
    """Refuse any request (HTTP or WebSocket) whose `Host` is not one of `allowed`, with
    or without a port, and any request carrying an `Origin` whose host is not one of them.

    Starlette's own TrustedHostMiddleware is not used: it cuts the port off at the
    first colon, which turns `[::1]:8321` into `[`, and it does not look at `Origin`.
    A request with no `Origin` (the address bar, curl, the tests) passes on `Host` alone.
    """

    def __init__(self, app: ASGIApp, allowed: Iterable[str]):
        self.app = app
        self.allowed = {name.lower() for name in allowed}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope["headers"]}
        host = headers.get("host", "")
        if host_name(host) not in self.allowed:
            await refuse(
                scope,
                send,
                400,
                "bad_host",
                f"This request was addressed to {host!r}, which is not this machine's own name for the lab.",
                "Open the lab at http://127.0.0.1 with its port (or http://localhost). A request addressed "
                "to any other name is refused, so a web page cannot pose as the lab and read your files.",
            )
            return
        origin = headers.get("origin")
        if origin is not None and origin_name(origin) not in self.allowed:
            await refuse(
                scope,
                send,
                403,
                "bad_origin",
                f"This request came from a page at {origin!r}, which is not the lab.",
                "Use the lab from its own page, at http://127.0.0.1 with its port. Other sites may not use it.",
            )
            return
        await self.app(scope, receive, send)


async def refuse(scope: Scope, send: Send, status: int, code: str, message: str, hint: str) -> None:
    """Answer with a LabError-shaped body (a WebSocket is closed instead)."""
    if scope["type"] == "websocket":
        await send({"type": "websocket.close", "code": 1008})
        return
    body = json.dumps({"error": {"code": code, "message": message, "hint": hint}}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        }
    )
    await send({"type": "http.response.body", "body": body})
