"""Bind one explicit policy proposal to the exact facts seen in its passive preview.

The confirmed data is internal. This module has no HTTP route or mutation caller.
"""
import hashlib
import json
import re
import secrets
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from weakref import WeakKeyDictionary

from modellab import retention_host, storage
from modellab.errors import LabError
from modellab.training import retention_preview
from modellab.training.checkpoint_retention import LimitingPolicy, Policy, SaveIdentity, plan_retention

MAX_PROPOSALS = 32
TTL_SECONDS = 60
_TOKEN = re.compile(r"[A-Za-z0-9_-]{32}")
_pending = WeakKeyDictionary()
_pending_lock = threading.Lock()


@dataclass(frozen=True)
class Confirmation:
    """The reviewed policy and exact removals that the original preview disclosed."""

    policy: Policy
    removals: tuple[SaveIdentity, ...]
    evidence_sha256: str
    observed: retention_preview.ObservedInventory


@dataclass(frozen=True)
class _Proposal:
    run_id: str
    policy: Policy
    removals: tuple[SaveIdentity, ...]
    evidence_sha256: str
    expires: float


def _changed():
    return LabError("retention_confirmation_changed", "The saved-file preview has changed or expired.",
                    "Check the current saved files and confirm a fresh preview.", status=409)


def _capacity():
    return LabError("retention_confirmation_capacity", "Too many saved-file previews are waiting for confirmation.",
                    "Wait for an earlier preview to expire and try again.", status=409)


def _unavailable():
    return LabError("retention_confirmation_unavailable", "This saved-file preview cannot be confirmed.",
                    "Check the original location, current inventory and recorded policy.", status=409)


def _host(data_dir):
    host = retention_host.current(data_dir)
    if host is None:
        raise _unavailable()
    host.verify()
    return host


def _active_proposals(host, now):
    state = _pending.setdefault(host, {})
    for token, proposal in tuple(state.items()):
        if proposal.expires <= now:
            del state[token]
    return state


def _source_key(source):
    return source.step, source.format, source.version or ()


def _inventory_evidence(observed):
    original = observed.inventory
    return original.model_copy(update={
        "saves": tuple(sorted(original.saves, key=lambda save: _source_key(save.source))),
        "operations": tuple(sorted(original.operations, key=_source_key)),
        "browser_selections": tuple(sorted(original.browser_selections, key=_source_key)),
    }).model_dump(mode="json")


def _evidence(observed, policy):
    facts = {
        "catalogue": observed.catalogue,
        "local": observed.local,
        "record_versions": observed.record_versions,
        "payload_folders": observed.payload_folders,
        "policy_status": observed.policy_status,
        "policy": policy.model_dump(mode="json"),
        "operations": observed.operation_generation,
        "browser": observed.browser_generation,
        "inventory": _inventory_evidence(observed),
    }
    return hashlib.sha256(json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _confirmation(observed, policy):
    if not observed.supported:
        raise _unavailable()
    plan = plan_retention(observed.inventory, policy)
    if isinstance(policy, LimitingPolicy) and (observed.recorded_policy is None or plan.held.exact_bytes is None):
        raise _unavailable()
    return Confirmation(policy, tuple(row.save.source for row in plan.entries if row.remove),
                        _evidence(observed, policy), observed)


def propose(data_dir, run_id: str, policy: Policy):
    """Pair a passive full-inventory preview with a bounded, single-use proposal."""
    host = _host(data_dir)
    with _pending_lock:
        if len(_active_proposals(host, monotonic())) >= MAX_PROPOSALS:
            raise _capacity()
    observed = retention_preview.observe(data_dir, run_id)
    confirmation = _confirmation(observed, policy)
    preview = observed.view(policy)
    with _pending_lock:
        now = monotonic()
        state = _active_proposals(host, now)
        if len(state) >= MAX_PROPOSALS:
            raise _capacity()
        token = secrets.token_urlsafe(24)
        while token in state:
            token = secrets.token_urlsafe(24)
        state[token] = _Proposal(run_id, policy, confirmation.removals, confirmation.evidence_sha256, now + TTL_SECONDS)
    return preview, token


@contextmanager
def claim(data_dir, run_id: str, token: str):
    """Consume a proposal before rechecking it under exclusive managed admission."""
    host = _host(data_dir)
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        raise _changed()
    with _pending_lock:
        proposal = _active_proposals(host, monotonic()).pop(token, None)
    if proposal is None or proposal.run_id != run_id:
        raise _changed()
    # The caller holds the worker guard. Keep the current exact plan and its
    # independent-reader fence for the entire eventual policy operation.
    with host.exclusive(), storage.transfer_lock:
        try:
            current = _confirmation(retention_preview.observe(data_dir, run_id), proposal.policy)
        except LabError as error:
            raise _changed() from error
        if (proposal.expires <= monotonic() or current.evidence_sha256 != proposal.evidence_sha256
                or current.removals != proposal.removals):
            raise _changed()
        yield current
