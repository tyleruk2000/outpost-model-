"""The fleet's signed messages: canonical texts, signing, verifying and replay memory.

A control lab and a machine share a fleet key. Every request the control lab sends and
every answer the machine gives carries an HMAC-SHA256 signature over a canonical text
built from the message's fields, so the key itself never crosses the network and no
byte that the text covers can change unnoticed.

This module is normative to the byte: it follows the section "The signature" of
`docs/superpowers/specs/2026-12-20-fleet-of-machines-design.md` as protocol 2 changes it
(`docs/superpowers/specs/2026-12-26-fleet-protocol-target-binding-design.md`: a request
names the machine it is for), and the test vectors
in `server/tests/fleet_vectors.json` let another implementation check itself. It is
pure: standard library only, no files, no network, no logging.

Every field is checked by a full match against its own alphabet before it is used, and
no alphabet holds the newline that joins the fields, so a joined text can be split
back into its fields one way only. Text fields must be exactly `str` (not a subclass,
whose own comparison could accept a value its alphabet refuses) and numbers exactly
`int` (not `bool`). Malformed input is refused with ValueError, never
repaired. No error message carries a key or the value that failed its check.
"""

import hashlib
import hmac
import re
import secrets
import threading
import time
from collections import OrderedDict
from typing import Literal

FLEET_PROTOCOL = 2
"""The shape of the machine API; two labs work together only when theirs are equal.
Protocol 2 added the target (the machine a request is for) to the request text."""

PEER_PREFIX = "/api/fleet/peer/v1/"
"""Kept at v1 in protocol 2: a protocol-1 machine refuses any other path as a bad
signature, but on this one it reaches its protocol check and says which protocol it speaks."""
TIME_WINDOW_S = 300
"""A request whose time differs from the machine's clock by more than this is refused."""
NONCE_TTL_S = 660
"""How long a machine remembers a nonce: the 600 s a request time can stay inside the
window, plus 60 s for a wall clock stepped by network time."""
NONCE_CAPACITY = 65_536

# Header names, lower case as ASGI gives them.
H_PROTOCOL = "x-modellab-fleet-protocol"
H_KEY = "x-modellab-fleet-key"
H_CONTROLLER = "x-modellab-fleet-controller"
H_TIME = "x-modellab-fleet-time"
H_NONCE = "x-modellab-fleet-nonce"
H_BODY = "x-modellab-fleet-body"
H_SIGNATURE = "x-modellab-fleet-signature"
H_MACHINE = "x-modellab-fleet-machine"
H_TARGET = "x-modellab-fleet-target"
"""On a request: the identity of the machine it is for (absent only on an add's first hello)."""

# Alphabets. Use these only with `fullmatch`: `match` or `search` would accept a
# longer value, and `$` would accept a trailing newline.
KEY_TEXT = re.compile(r"[0-9a-f]{64}")
SHORT_ID = re.compile(r"[0-9a-f]{12}")
IDENTITY = re.compile(r"[0-9a-f]{32}")
NONCE = re.compile(r"[0-9a-f]{32}")
TARGET = re.compile(r"(?:[0-9a-f]{32})?")
"""A request text's target field: a machine identity, or empty before it is known."""
TIME = re.compile(r"0|[1-9][0-9]{0,11}")
HEX64 = re.compile(r"[0-9a-f]{64}")
PATH = re.compile(r"/api/fleet/peer/v1/[a-z0-9]+(?:/[a-z0-9-]+)*")
QUERY = re.compile(r"(?:[a-z_]{1,32}=[0-9a-f]{1,64}(?:&[a-z_]{1,32}=[0-9a-f]{1,64})*)?")
RUN_ID = re.compile(r"[0-9a-f]{12}")
HOST = re.compile(r"[\x21-\x7e]+")
"""A Host header value: printable ASCII without spaces, at least one character."""

METHODS = ("GET", "POST", "PUT")

_REQUEST_LABEL = "modellab-fleet-request"
_ANSWER_LABEL = "modellab-fleet-answer"


def _checked(value: object, pattern: re.Pattern[str], name: str) -> str:
    """`value` if it is exactly a `str` that fully matches `pattern`; ValueError otherwise.

    The message names the field, never the value, which may be a secret or hostile.
    """
    if type(value) is not str or pattern.fullmatch(value) is None:
        raise ValueError(f"fleet message field {name} is malformed")
    return value


def _key_bytes(key_text: object) -> bytes:
    """The 32 bytes of a key given as its 64 lowercase hex characters."""
    if type(key_text) is not str or KEY_TEXT.fullmatch(key_text) is None:
        raise ValueError("fleet key must be 64 lowercase hex characters")
    return bytes.fromhex(key_text)


def _checked_bytes(value: object, name: str) -> bytes:
    if type(value) is not bytes:
        raise ValueError(f"{name} must be bytes")
    return value


def short_key_id(key_text: str) -> str:
    """The key's short id: the first 12 hex of SHA-256 of its 64-character text.

    Sent with every request to say which key signed it; it does not authenticate.
    """
    _key_bytes(key_text)
    return hashlib.sha256(key_text.encode("ascii")).hexdigest()[:12]


def body_hash(body: bytes) -> str:
    """SHA-256 of the exact body bytes as 64 hex (of `b""` when there is no body)."""
    return hashlib.sha256(_checked_bytes(body, "body")).hexdigest()


def parse_query(query: str) -> dict[str, str]:
    """A query string's pairs in order; ValueError unless it is in the fleet's form.

    The form is empty, or `name=hex` pairs joined by `&`: names of 1 to 32 characters
    from `a-z` and `_`, values of 1 to 64 lowercase hex characters, no name twice.
    Whether a value is a plain decimal without leading zeros is the route's check.
    """
    _checked(query, QUERY, "query")
    pairs: dict[str, str] = {}
    if query:
        for pair in query.split("&"):
            name, value = pair.split("=")
            if name in pairs:
                raise ValueError("fleet message field query names a key twice")
            pairs[name] = value
    return pairs


def request_text(
    *,
    method: str,
    host: str,
    path: str,
    query: str,
    time: str,
    nonce: str,
    controller: str,
    target: str,
    body_sha256: str,
) -> bytes:
    """The canonical text a request's signature covers: eleven fields joined by newlines.

    The fields, in order: `modellab-fleet-request`, the protocol (`2`), the method, the
    Host header as sent, the raw path, the raw query without `?` (or empty), the time
    header's text, the nonce, the controller's identity, the target (the identity of
    the machine the request is for, or empty for an add's first hello, sent before it is
    known) and the body's SHA-256. There is no trailing newline. Raises ValueError if
    any field is outside its alphabet.
    """
    if type(method) is not str or method not in METHODS:
        raise ValueError("fleet message field method is malformed")
    parse_query(query)
    fields = (
        _REQUEST_LABEL,
        str(FLEET_PROTOCOL),
        method,
        _checked(host, HOST, "host"),
        _checked(path, PATH, "path"),
        query,
        _checked(time, TIME, "time"),
        _checked(nonce, NONCE, "nonce"),
        _checked(controller, IDENTITY, "controller"),
        _checked(target, TARGET, "target"),
        _checked(body_sha256, HEX64, "body_sha256"),
    )
    return "\n".join(fields).encode("ascii")


def answer_text(
    *,
    machine: str,
    controller: str,
    nonce: str,
    request_signature: str,
    status: int,
    body_sha256: str,
) -> bytes:
    """The canonical text an answer's signature covers: eight fields joined by newlines.

    The fields, in order: `modellab-fleet-answer`, the protocol (`2`), the machine's
    identity, the controller id from the request, the request's nonce, the request's
    signature, the HTTP status as three digits and the answer body's SHA-256. Covering
    the request's nonce and signature binds the answer to that one request. Raises
    ValueError if any field is outside its alphabet or the status is not 100 to 599.
    """
    if type(status) is not int or not 100 <= status <= 599:
        raise ValueError("fleet message field status is malformed")
    fields = (
        _ANSWER_LABEL,
        str(FLEET_PROTOCOL),
        _checked(machine, IDENTITY, "machine"),
        _checked(controller, IDENTITY, "controller"),
        _checked(nonce, NONCE, "nonce"),
        _checked(request_signature, HEX64, "request_signature"),
        f"{status:03d}",
        _checked(body_sha256, HEX64, "body_sha256"),
    )
    return "\n".join(fields).encode("ascii")


def sign(key_text: str, text: bytes) -> str:
    """HMAC-SHA256 of `text` under the key's 32 decoded bytes, as 64 lowercase hex."""
    key = _key_bytes(key_text)
    return hmac.new(key, _checked_bytes(text, "text"), hashlib.sha256).hexdigest()


def verify(key_text: str, text: bytes, signature: str) -> bool:
    """Whether `signature` is the key's signature of `text`.

    False, without an exception, for any signature that is not exactly 64 lowercase
    hex characters; otherwise a constant-time comparison. A malformed key or a text
    that is not bytes is a mistake in the caller and raises ValueError.
    """
    expected = sign(key_text, text)
    if type(signature) is not str or HEX64.fullmatch(signature) is None:
        return False
    return hmac.compare_digest(expected, signature)


def new_nonce() -> str:
    """A fresh nonce: 16 random bytes as 32 lowercase hex."""
    return secrets.token_hex(16)


def check_time(sent: int, now: int) -> int | None:
    """`sent - now` in whole seconds when it is outside ±TIME_WINDOW_S, else None.

    The sign says which clock is ahead: positive when the sender's is.
    """
    if type(sent) is not int or type(now) is not int:
        raise ValueError("times must be whole seconds")
    difference = sent - now
    return difference if abs(difference) > TIME_WINDOW_S else None


class NonceCache:
    """The nonces a machine has accepted recently, so a recorded request is refused.

    Each nonce is held for `ttl` seconds of the monotonic clock. When the cache is
    full of unexpired nonces it answers "full" rather than forgetting one, because
    forgetting an unexpired nonce would let its request be replayed. The memory is
    lost when the lab restarts; the design's defence for that is that every machine
    operation is idempotent. Safe to use from several threads.
    """

    def __init__(self, capacity: int = NONCE_CAPACITY, ttl: float = NONCE_TTL_S, clock=time.monotonic):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a whole number of at least 1")
        if not isinstance(ttl, (int, float)) or isinstance(ttl, bool) or not ttl > 0:
            raise ValueError("ttl must be a positive number of seconds")
        self._capacity = capacity
        self._ttl = ttl
        self._clock = clock
        self._lock = threading.Lock()
        # nonce -> the clock reading after which it is forgotten. The clock only moves
        # forward and the ttl is fixed, so insertion order is expiry order.
        self._held: OrderedDict[str, float] = OrderedDict()

    def admit(self, nonce: str) -> Literal["new", "seen", "full"]:
        """Hold `nonce` and answer "new", or answer "seen" or "full" and hold nothing new.

        Raises ValueError for a nonce that is not 32 lowercase hex.
        """
        _checked(nonce, NONCE, "nonce")
        with self._lock:
            now = self._clock()
            while self._held:
                oldest, until = next(iter(self._held.items()))
                if until >= now:
                    break
                del self._held[oldest]
            if nonce in self._held:
                return "seen"
            if len(self._held) >= self._capacity:
                return "full"
            self._held[nonce] = now + self._ttl
            return "new"

    def __repr__(self) -> str:
        return f"NonceCache(held={len(self._held)}, capacity={self._capacity}, ttl={self._ttl})"
