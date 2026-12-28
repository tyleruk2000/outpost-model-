"""The gateway answers this computer only (the owner's decision, 28 December 2026).

Every gateway route refuses a request whose socket peer is not a loopback address,
whatever the lab's network mode, bind address, allowed hosts or access-token setting: the
front door (`POST /api/gateway/chat`), its overview and settings, the request log and the
kept bytes, the cache, the experiments, and the deletion of its records through the shared
deletion routes (`/api/deletions/agent-gateway/...`). The rest of the lab is reachable from
the network exactly as before.

**How this computer is told apart.** By the socket's peer address only (`access.loopback`,
the same test the access token and the lab's MCP server use), never by a header: the lab
runs uvicorn with `proxy_headers=False` (`__main__.py`), so `X-Forwarded-For`, `X-Real-IP`
and `Forwarded` do not change the peer, and `Host` does not either.

**What this means in a container.** Loopback is the container's own, so a program inside
it reaches the gateway; a request the lab sees arrive from the container network's gateway
address is refused (`docs/docker.md`; not tried in a container). In container mode the
refusal's hint says so, since the person reading it is on the Docker host.

A client the scope does not name (`client` None, which uvicorn gives for a Unix socket; the
lab listens on TCP only) is refused, never taken for this computer. Starlette's test client
names itself "testclient", which is refused too: the tests pass "127.0.0.1" for this computer.

It sits inside the access check (in network mode), so a remote caller without the token gets
the lab's usual sign-in refusal and learns nothing more; one that sent it, such as a signed-in
tab on another computer, is told why with this code.
"""
from starlette.types import ASGIApp, Receive, Scope, Send

from modellab.access import loopback
from modellab.hosts import refuse

# The path prefixes that are the gateway's: its own router and its deletion kind.
PREFIXES = ("/api/gateway", "/api/deletions/agent-gateway")
CODE = "gateway_this_computer_only"
MESSAGE = "The gateway answers this computer only: this request came from another computer on the network."
HINT = ("Send it from the computer the lab runs on (to 127.0.0.1 or localhost). The rest of the lab is "
        "reachable from the network as before; the gateway is not, by the owner's choice.")
CONTAINER_HINT = ("This lab runs in a container, so the gateway answers only programs inside the container. A browser on "
                  "the Docker host that the lab sees arrive from Docker's network address is refused as another computer "
                  "is; this was not tried in a container. The rest of the lab works as before.")


def is_gateway_path(path: str) -> bool:
    return any(path == prefix or path.startswith(prefix + "/") for prefix in PREFIXES)


class GatewayLocalOnlyMiddleware:
    """Refuse a gateway request from any peer that is not a loopback address (403)."""

    def __init__(self, app: ASGIApp, container: bool = False):
        self.app = app
        self.hint = CONTAINER_HINT if container else HINT

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] in ("http", "websocket") and is_gateway_path(scope.get("path", "")):
            peer = (scope.get("client") or ("unknown",))[0]
            if not loopback(peer):
                await refuse(scope, send, 403, CODE, MESSAGE, self.hint)
                return
        await self.app(scope, receive, send)
