"""A test helper (not a test file): build and sign a request to a machine's API, and
check a machine's signed answer, with nothing but `modellab.fleet.protocol`.

It is deliberately not the control lab's client (task 7 builds that): it signs the
exact bytes a test chooses, so a test can also send what a real client never would.

    request = sign_request(key, target=machine, method="POST", op="hello", body=b'{"controller_name":"Laptop"}')
    answer = request.send(client)
    assert answer_is_signed(answer, key=key, machine=machine, request=request)
"""

import time as _time
from dataclasses import dataclass, field

from modellab.fleet import protocol
from modellab.fleet.protocol import (
    FLEET_PROTOCOL, H_BODY, H_CONTROLLER, H_KEY, H_MACHINE, H_NONCE, H_PROTOCOL, H_SIGNATURE, H_TARGET, H_TIME,
    PEER_PREFIX,
)

_SIGNED = object()

CONTROLLER = "c0" * 16
"""The control lab identity tests sign with unless they choose another."""
HOST = "testserver"
"""The Host header Starlette's TestClient sends for its default base URL."""


@dataclass
class SignedRequest:
    method: str
    path: str
    query: str
    body: bytes
    headers: dict[str, str]
    nonce: str
    signature: str
    controller: str
    extra_headers: list[tuple[str, str]] = field(default_factory=list)

    @property
    def url(self) -> str:
        return self.path + (f"?{self.query}" if self.query else "")

    def header_list(self) -> list[tuple[str, str]]:
        return [*self.headers.items(), *self.extra_headers]

    def send(self, client, **kwargs):
        """Send through a Starlette TestClient (or any httpx-like client) exactly as signed."""
        return client.request(self.method, self.url, content=self.body if self.body else None,
                              headers=self.header_list(), **kwargs)


def sign_request(key: str, *, target: str | None, method: str = "GET", op: str | None = None, path: str | None = None, query: str = "",
                 body: bytes = b"", controller: str = CONTROLLER, host: str = HOST, time: str | int | None = None,
                 nonce: str | None = None, key_id: str | None = None, signed_body: bytes | None = None,
                 protocol_header: str = str(FLEET_PROTOCOL), target_header: object = _SIGNED) -> SignedRequest:
    """A request signed with `key` as the design's request text says.

    `target` is the identity of the machine the request is for, or None for an add's
    first hello (no target header, an empty field in the text). `target_header` sends
    another value in that header than the one signed (None: no header).

    `op` is the operation's path under `PEER_PREFIX` (`"hello"`, `"runs/0a1b2c3d4e5f"`);
    `path` gives the whole path instead. `signed_body` signs a different body from the
    one sent (to test the body check); `key_id` and `protocol_header` send other values
    in those headers than the key's own.
    """
    path = path if path is not None else PEER_PREFIX + (op or "")
    nonce = nonce or protocol.new_nonce()
    time_text = str(int(_time.time()) if time is None else time)
    digest = protocol.body_hash(body if signed_body is None else signed_body)
    text = protocol.request_text(method=method, host=host, path=path, query=query, time=time_text, nonce=nonce,
                                 controller=controller, target=target or "", body_sha256=digest)
    signature = protocol.sign(key, text)
    headers = {
        H_PROTOCOL: protocol_header,
        H_KEY: key_id if key_id is not None else protocol.short_key_id(key),
        H_CONTROLLER: controller,
        H_TIME: time_text,
        H_NONCE: nonce,
        H_BODY: digest,
        H_SIGNATURE: signature,
    }
    sent_target = target if target_header is _SIGNED else target_header
    if sent_target is not None:
        headers[H_TARGET] = sent_target
    if host != HOST:
        headers["host"] = host
    return SignedRequest(method=method, path=path, query=query, body=body, headers=headers, nonce=nonce,
                         signature=signature, controller=controller)


def answer_is_signed(response, *, key: str, machine: str, request: SignedRequest) -> bool:
    """Whether `response` carries the four answer headers, its body hashes to the body
    header, and its signature verifies over this request's nonce and signature."""
    headers = response.headers
    if headers.get(H_PROTOCOL) != str(FLEET_PROTOCOL) or headers.get(H_MACHINE) != machine:
        return False
    digest = headers.get(H_BODY)
    if digest != protocol.body_hash(response.content):
        return False
    if headers.get("content-length") != str(len(response.content)):
        return False
    text = protocol.answer_text(machine=machine, controller=request.controller, nonce=request.nonce,
                                request_signature=request.signature, status=response.status_code, body_sha256=digest)
    return protocol.verify(key, text, headers.get(H_SIGNATURE, ""))


def is_unsigned(response) -> bool:
    """No fleet answer header at all: what a caller without the key is given."""
    return not any(name.lower().startswith("x-modellab-fleet-") for name in response.headers)
