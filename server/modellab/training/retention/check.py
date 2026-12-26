"""The deliberate "Check continued training" action, and the short-lived proof it holds.

A preview never runs a model. Only this action proves, in a fresh CPU process, that
the run's latest full checkpoint can continue training exactly; only then may a
proposal mark an older full checkpoint for removal. The proof is held here, in
memory, for its own lifetime (`retention_continuation.PROOF_SECONDS`), bound to its
managed Host and run, and is lost at restart. Eligibility (D3, D5) is decided in
`retention_eligibility` before any model is run.
"""
import secrets
import threading
from dataclasses import dataclass
from time import monotonic
from weakref import WeakKeyDictionary

from modellab.catalogue import owner as catalogue_owner, runtime as catalogue_runtime
from modellab.errors import LabError
from modellab.kinds.gpt_kind import GPTKind
from modellab.training.retention import continuation as retention_continuation, eligibility as retention_eligibility, policy as retention_policy, preview as retention_preview
from modellab.training.retention.plan import SaveIdentity

MAX_CHECKS = 8
_TOKEN_BYTES = 24
_checks = WeakKeyDictionary()
_lock = threading.Lock()


@dataclass(frozen=True)
class _Held:
    run_id: str
    proof: retention_continuation.ContinuationProof


@dataclass(frozen=True)
class Checked:
    """One issued check: its id, the step it proved and how long it lasts."""

    id: str
    step: int
    expires_in_seconds: int


def expired():
    """The check id is unknown, expired or for another run."""
    return LabError("retention_check_expired", "The continued-training check has expired or is not for this run.",
                    "Check continued training again, then preview.", status=409)


def _capacity():
    return LabError("retention_check_capacity", "Too many continued-training checks are waiting.",
                    "Wait a minute for earlier checks to expire and try again.", status=409)


def _host(data_dir):
    host = catalogue_owner.current(data_dir)
    if host is None:
        raise retention_eligibility.refused("retention_not_enrolled")
    host.verify()
    return host


def _live(host, now):
    state = _checks.setdefault(host, {})
    for key, held in tuple(state.items()):
        if held.proof.expires <= now:
            del state[key]
    return state


def _device(data_dir, config) -> str | None:
    """The device this run trains on, resolved as training resolves it; None when it cannot be told."""
    from modellab.training.worker import resolve_device

    vocab = None
    tokeniser = config.get("tokeniser_id")
    try:
        if isinstance(tokeniser, str):
            with catalogue_runtime.source_folder(data_dir, "tokenisers", tokeniser) as folder:
                if folder is not None:
                    vocab = catalogue_runtime.read_record(folder, "info.json", 256 * 1024).get("vocab_size")
        parameters = GPTKind().parameter_count(config, vocab if type(vocab) is int else None)
        return resolve_device(config, parameters)
    except (LabError, OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def keeper(inventory) -> SaveIdentity | None:
    """The run's latest full checkpoint when it is measured, registered and readable."""
    fulls = [save for save in inventory.saves if save.source.format == "checkpoint"]
    latest = max(fulls, key=lambda save: save.source.step, default=None)
    if (latest is None or latest.source.version is None or latest.ownership != "registered"
            or latest.availability != "readable" or latest.byte_source != "measured"):
        return None
    return latest.source


def check(worker, run_id: str, *, confirm_private: bool = False) -> Checked:
    """Refuse an ineligible run with its reason, else prove its latest full checkpoint and hold the proof."""
    data_dir = worker.data_dir
    host = _host(data_dir)
    with _lock:
        if len(_live(host, monotonic())) >= MAX_CHECKS:
            raise _capacity()
    # Raises run_in_progress or run_queued while the run's files are in use.
    worker.storage_operation(run_id, lambda: None)
    run = worker.store.get(run_id, measure=False)
    with host.folder("runs", run_id) as local:
        retention_policy.check_run(local)
    reason = (retention_eligibility.full_refusal(run.status, _device(data_dir, run.config))
              or retention_eligibility.trained_device_refusal(worker.store, run))
    if reason is not None:
        raise retention_eligibility.refused(reason)
    observed = retention_preview.observe(data_dir, run_id)
    source = keeper(observed.inventory)
    if source is None:
        raise retention_eligibility.refused("retention_no_full_checkpoint")
    proof = retention_continuation.verify(data_dir, source, confirm_private=confirm_private)
    if proof.next_update is None:
        # A final save has no next update to prove, so it never authorises an older removal (D3).
        raise retention_eligibility.refused("retention_run_finished")
    with _lock:
        now = monotonic()
        state = _live(host, now)
        if len(state) >= MAX_CHECKS:
            raise _capacity()
        key = secrets.token_urlsafe(_TOKEN_BYTES)
        state[key] = _Held(run_id, proof)
        return Checked(key, source.step, max(0, int(proof.expires - now)))


def held(data_dir, run_id: str, key: str) -> retention_continuation.ContinuationProof:
    """The unexpired proof issued under `key` for this run on this Host."""
    host = _host(data_dir)
    with _lock:
        found = _live(host, monotonic()).get(key) if isinstance(key, str) else None
    if found is None or found.run_id != run_id or monotonic() >= found.proof.expires:
        raise expired()
    return found.proof
