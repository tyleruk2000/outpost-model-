"""Bounded, temporary browser references to verified managed saved sources."""
from collections.abc import Callable
from dataclasses import dataclass, field
from math import ceil
from secrets import token_urlsafe
from time import monotonic
from weakref import WeakKeyDictionary

from modellab import storage
from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.training.retention.plan import SaveIdentity

MAX_PER_TAB = 6
_MAX_TABS = 32
_MAX_REFERENCES = 128
_MAX_RECEIPTS = 128
_RECEIPT_SECONDS = 30
_LEASE_SECONDS = 90
_ENGAGEMENT_SECONDS = 600
_owners = WeakKeyDictionary()


@dataclass(frozen=True)
class VerifiedSource:
    """Bind a saved version to its revision, consent and revalidation operation."""

    source: SaveIdentity
    revision: str
    confirm_private: bool
    verify: Callable[[], None]


@dataclass(frozen=True)
class _Receipt:
    tab: str
    verified: VerifiedSource
    expires: float


@dataclass
class _Lease:
    token: str
    sources: tuple[VerifiedSource, ...]
    deadline: float
    expires: float


@dataclass
class _State:
    receipts: dict[str, _Receipt] = field(default_factory=dict)
    leases: dict[str, _Lease] = field(default_factory=dict)
    generation: int = 0

    def expire(self, now):
        for token, receipt in tuple(self.receipts.items()):
            if now >= receipt.expires:
                del self.receipts[token]
        for tab, lease in tuple(self.leases.items()):
            if now >= lease.expires:
                del self.leases[tab]
                self.generation += 1


def _unavailable():
    return LabError("checkpoint_protection_unavailable", "This saved selection could not be protected.",
                    "Select and verify its exact saved revision again.", status=409)


def _capacity():
    return LabError("checkpoint_protection_capacity", "The lab is already protecting too many saved selections.",
                    "Release an unused selection or wait for it to expire.", status=409)


def require_managed(data_dir):
    """Require the live owner of this managed catalogue before protecting files."""
    host = catalogue_owner.current(data_dir)
    if host is None:
        raise _unavailable()
    host.verify()
    return host


def _state(data_dir):
    host = require_managed(data_dir)
    state = _owners.get(host)
    if state is None:
        state = _State()
        _owners[host] = state
    state.expire(monotonic())
    return state


def _verify(sources, confirm_private):
    if not confirm_private and any(item.confirm_private for item in sources):
        raise LabError("private_training_data", "Confirm use of this private saved selection.",
                       "Review the selected sources and confirm.", status=403)
    for item in sources:
        item.verify()


def _remaining(expires, now):
    return max(0, ceil((expires - now) * 1000))


def issue(data_dir, tab, verified: VerifiedSource):
    """Remember one already verified public revision under its explicit tab."""
    if verified.source.version is None:
        raise _unavailable()
    with storage.transfer_lock:
        state = _state(data_dir)
        if len(state.receipts) >= _MAX_RECEIPTS:
            raise _capacity()
        verified.verify()
        token = token_urlsafe(24)
        now = monotonic()
        state.receipts[token] = _Receipt(tab, verified, now + _RECEIPT_SECONDS)
        return {"receipt": token, "expires_in_ms": _RECEIPT_SECONDS * 1000}


def acquire(data_dir, tab, tokens, confirm_private):
    """Replace this tab's protection only after its complete new selection verifies."""
    if not 1 <= len(tokens) <= MAX_PER_TAB or len(set(tokens)) != len(tokens):
        raise _unavailable()
    with storage.transfer_lock:
        state = _state(data_dir)
        receipts = tuple(state.receipts.get(token) for token in tokens)
        if any(receipt is None or receipt.tab != tab for receipt in receipts):
            raise _unavailable()
        sources = tuple(receipt.verified for receipt in receipts)
        if len({item.source for item in sources}) != len(sources):
            raise _unavailable()
        if (len(state.leases) - int(tab in state.leases) >= _MAX_TABS
                or len(sources) + sum(len(lease.sources) for key, lease in state.leases.items() if key != tab) > _MAX_REFERENCES):
            raise _capacity()
        _verify(sources, confirm_private)
        now = monotonic()
        if any(now >= receipt.expires for receipt in receipts):
            raise _unavailable()
        lease = _Lease(token_urlsafe(24), sources, now + _ENGAGEMENT_SECONDS, now + _LEASE_SECONDS)
        state.leases[tab] = lease
        for token in tokens:
            del state.receipts[token]
        state.generation += 1
        return {"lease": lease.token, "expires_in_ms": _remaining(lease.expires, now)}


def renew(data_dir, tab, token, confirm_private):
    """Recheck only bounded records and descriptors within the hard lifetime."""
    with storage.transfer_lock:
        state = _state(data_dir)
        lease = state.leases.get(tab)
        if lease is None or lease.token != token:
            raise _unavailable()
        try:
            _verify(lease.sources, confirm_private)
        except LabError as error:
            if error.code != "private_training_data":
                del state.leases[tab]
                state.generation += 1
            raise
        now = monotonic()
        if now >= lease.expires:
            state.expire(now)
            raise _unavailable()
        expires = min(lease.deadline, now + _LEASE_SECONDS)
        if expires != lease.expires:
            lease.expires = expires
            state.generation += 1
        return {"lease": lease.token, "expires_in_ms": _remaining(lease.expires, now)}


def release(data_dir, tab, token):
    """Release only this tab's capability and perform no storage work."""
    with storage.transfer_lock:
        state = _state(data_dir)
        lease = state.leases.get(tab)
        if lease is None or lease.token != token:
            return {"released": False}
        del state.leases[tab]
        state.generation += 1
        return {"released": True}


def protected(data_dir, run_id):
    """Read unexpired exact references for this owner without starting any work."""
    with storage.transfer_lock:
        host = catalogue_owner.current(data_dir)
        state = _owners.get(host) if host is not None else None
        if state is None:
            return 0, frozenset()
        host.verify()
        state.expire(monotonic())
        return state.generation, frozenset(item.source for lease in state.leases.values() for item in lease.sources
                                           if item.source.run_id == run_id)


def invalidate(data_dir, run_id, *, format=None, after=None, sources=None):
    """Revoke references affected by an explicit existing retirement action.

    `sources`, when given, is a set of (format, step) pairs: only references to
    exactly those removed files are revoked, so other selections stay protected.
    """
    with storage.transfer_lock:
        host = catalogue_owner.current(data_dir)
        state = _owners.get(host) if host is not None else None
        if state is None:
            return
        host.verify()

        def affected(item):
            source = item.source
            return (source.run_id == run_id and (format is None or source.format == format)
                    and (after is None or source.step > after)
                    and (sources is None or (source.format, source.step) in sources))

        for token, receipt in tuple(state.receipts.items()):
            if affected(receipt.verified):
                del state.receipts[token]
        for tab, lease in tuple(state.leases.items()):
            if any(affected(item) for item in lease.sources):
                del state.leases[tab]
                state.generation += 1


def clear(data_dir):
    """Forget this catalogue's capabilities after its explicit reset succeeds."""
    with storage.transfer_lock:
        host = catalogue_owner.current(data_dir)
        state = _owners.get(host) if host is not None else None
        if state is not None:
            state.receipts.clear()
            if state.leases:
                state.leases.clear()
                state.generation += 1
