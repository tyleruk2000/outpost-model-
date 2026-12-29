"""The gateway answers this computer only (the owner's decision, 28 December 2026).

Every gateway route refuses a request whose socket peer is not a loopback address,
whatever the lab's network mode, bind address, allowed hosts or access-token setting: the
front door (`POST /api/gateway/chat`), its overview and settings, the request log and the
kept bytes, the cache, the experiments, and the deletion of its records through the shared
deletion routes (`/api/deletions/agent-gateway/...`). The rest of the lab is reachable from
the network exactly as before.

**The lab-wide reset too** (the owner's decision, 29 December 2026). Deleting the lab's data
(`reset_data.py`: its preview, `GET /api/settings/reset-preview`, and the deletion, `POST
/api/settings/reset`) deletes the whole `agents` folder, the gateway's records with it, so it
is refused from another computer by this same check, with its own code and words. The preview
is refused as well, so the person learns it before typing the confirmation. Every other route
that deletes the gateway's records is the gateway's own (its cache, and the shared deletion of
its records that the Storage page and the Gateway tab offer).

**How this computer is told apart.** By the socket's peer address only (`access.loopback`,
the same test the access token and the lab's MCP server use), never by a header: the lab
runs uvicorn with `proxy_headers=False` (`__main__.py`), so `X-Forwarded-For`, `X-Real-IP`
and `Forwarded` do not change the peer, and `Host` does not either.

**What this means in a container.** Loopback is the container's own, so a program inside
it reaches the gateway; a request the lab sees arrive from the container network's gateway
address is refused (`docs/docker.md`; not tried in a container). In a container
(`MODELLAB_CONTAINER=1`, which compose.yaml sets in the default and the network mode) the
refusal's hint says so, since the person reading it is on the Docker host; the reset's hint
names the command that deletes lab data from inside the container (`delete_lab_data.py`),
which Settings shows as a command to copy.

A client the scope does not name (`client` None, which uvicorn gives for a Unix socket; the
lab listens on TCP only) is refused, never taken for this computer. Starlette's test client
names itself "testclient", which is refused too: the tests pass "127.0.0.1" for this computer.

It sits inside the access check (in network mode), so a remote caller without the token gets
the lab's usual sign-in refusal and learns nothing more; one that sent it, such as a signed-in
tab on another computer, is told why with this code.
"""
from starlette.types import ASGIApp, Receive, Scope, Send

from modellab.access import loopback
from modellab.delete_lab_data import COMMAND as DELETE_COMMAND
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
# The lab-wide reset's two routes: it deletes the gateway's records with the rest of the lab's data.
RESET_PATHS = frozenset({"/api/settings/reset-preview", "/api/settings/reset"})
RESET_CODE = "reset_this_computer_only"
RESET_MESSAGE = ("Lab data can be deleted from this computer only: the deletion includes the gateway's records, and "
                 "the gateway answers this computer only. This request came from another computer on the network.")
RESET_HINT = ("Delete lab data from the computer the lab runs on (at 127.0.0.1 or localhost). Nothing was deleted. "
              "The rest of Settings works from the network as before.")
RESET_CONTAINER_HINT = ("This lab runs in a container, so lab data can be deleted only by a program inside the container. "
                        "A browser on the Docker host that the lab sees arrive from Docker's network address is refused as "
                        "another computer is; this was not tried in a container. Nothing was deleted. To delete lab data, "
                        "run this on the Docker host in the lab's folder (the one with compose.yaml); it shows what will be "
                        f"removed and asks you to type the confirmation before it deletes anything: {DELETE_COMMAND}")


def is_gateway_path(path: str) -> bool:
    return any(path == prefix or path.startswith(prefix + "/") for prefix in PREFIXES)


def refusal(path: str, container: bool = False) -> tuple[str, str, str] | None:
    """The code, message and hint another computer is refused with on this path, or None if it is not refused here."""
    if is_gateway_path(path):
        return CODE, MESSAGE, CONTAINER_HINT if container else HINT
    if path in RESET_PATHS:
        return RESET_CODE, RESET_MESSAGE, RESET_CONTAINER_HINT if container else RESET_HINT
    return None


class GatewayLocalOnlyMiddleware:
    """Refuse a gateway request, or the lab-wide reset, from any peer that is not a loopback address (403)."""

    def __init__(self, app: ASGIApp, container: bool = False):
        self.app = app
        self.container = container

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        refused = refusal(scope.get("path", ""), self.container) if scope["type"] in ("http", "websocket") else None
        if refused is not None:
            peer = (scope.get("client") or ("unknown",))[0]
            if not loopback(peer):
                await refuse(scope, send, 403, *refused)
                return
        await self.app(scope, receive, send)
