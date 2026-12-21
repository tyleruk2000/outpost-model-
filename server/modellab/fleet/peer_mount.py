"""Where the machine API's operation modules are listed and mounted.

Each module makes a `peer_auth.PeerRoutes` named `routes` and is listed once in
`MODULES`; tasks 5 and 6 each add one line. Nothing here runs unless fleet access is
on (`MODELLAB_FLEET_PEER=1`): `app.py` calls both functions only then.
"""

from fastapi import FastAPI

from modellab.fleet import peer_auth, peer_routes
from modellab.fleet import peer_data_routes, peer_run_routes
from modellab.fleet.identity import FleetPeer
from modellab.fleet.protocol import NonceCache

MODULES = (
    peer_routes.routes,
    peer_data_routes.routes,
    peer_run_routes.routes,
)


def operations() -> tuple[peer_auth.PeerOperation, ...]:
    return tuple(operation for module in MODULES for operation in module.operations)


def add_peer_middleware(app: FastAPI, peer: FleetPeer) -> None:
    """Add `FleetPeerMiddleware`; call it after `AccessMiddleware` and before
    `TrustedHostMiddleware` are added, so it sits between them."""
    app.add_middleware(peer_auth.FleetPeerMiddleware, peer=peer, nonces=NonceCache(capacity=peer_auth.NONCE_CAPACITY),
                       limiter=peer_auth.FailureLimiter(), operations=operations())


def include_peer_routes(app: FastAPI) -> None:
    """Include every operation module's routes (before the web app's catch-all)."""
    for module in MODULES:
        app.include_router(module.router)
