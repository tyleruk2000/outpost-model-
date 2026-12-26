"""Apply one confirmed retention preview: record its policy, then remove its files one at a time.

Everything happens inside the worker's storage operation for the run (training,
Continue and queue starts are excluded) and inside the confirmation claim (which
holds exclusive managed admission and the transfer lock). Each confirmed file is
observed again, must still be a removal in a fresh plan with the same exact
version, and is then retired through the durable single-file protocol. The first
refusal stops the apply: files already removed stay removed, the rest are not removed,
and the reason is returned. Nothing here runs after a save or at start-up.

Once the storage critical section has ended (`announce`), whatever was removed is
made unavailable everywhere it could still be remembered: browser receipts and
leases for exactly those files are revoked, every model kept in memory from the run
is forgotten (with the debugger, projection, token-frequency and neuron readers'
hooks), and a `run.checkpoint_removed` event tells open pages.
"""
import logging
from dataclasses import dataclass

from modellab.catalogue import owner as catalogue_owner
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.training.retention import browser as retention_browser, confirmation as retention_confirmation, policy as retention_policy, preview as retention_preview, retire as retention_retire
from modellab.training.retention.plan import Policy, SaveIdentity, plan_retention

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Removed:
    """One confirmed file that is gone, with the bytes its exact version held."""

    source: SaveIdentity
    bytes: int


@dataclass(frozen=True)
class Outcome:
    """What one apply did: the policy recorded, the files removed and the confirmed files it did not remove."""

    policy: Policy
    removed: tuple[Removed, ...]
    not_removed: tuple[SaveIdentity, ...]
    stopped: LabError | None


def changed():
    """A confirmed file is no longer exactly what the person confirmed."""
    return LabError("retention_changed", "The approved saved-file retirement can no longer be verified.",
                    "Check the original storage and request a new preview.", status=409)


def _intent_pending(host) -> bool:
    with host.folder() as catalogue, retention_retire._control(catalogue) as control:
        return retention_retire._read_intent(control) is not None


def _approval(observed, confirmed, source, digest):
    """Rebuild the exact decision for one confirmed file from a fresh observation."""
    if not observed.supported or observed.policy_sha256 != digest or observed.recorded_policy != confirmed.policy:
        raise changed()
    inventory = observed.inventory
    keeper = confirmed.keeper
    if keeper is not None:
        inventory = inventory.model_copy(update={"usable_full": keeper})
    try:
        inventory = type(inventory).model_validate(inventory.model_dump())
    except ValueError as error:
        raise changed() from error
    plan = plan_retention(inventory, confirmed.policy)
    if not any(row.remove and row.save.source == source for row in plan.entries) or inventory.published is None:
        raise changed()
    try:
        return retention_retire.Approval(
            source=source, published=inventory.published, policy_sha256=digest,
            operation_generation=observed.operation_generation, browser_generation=observed.browser_generation,
            usable_full=keeper if source.format == "checkpoint" else None,
        )
    except ValueError as error:
        raise changed() from error


def _remove_one(host, data_dir, run_id, confirmed, source, digest) -> int:
    observed = retention_preview.observe(data_dir, run_id)
    approval = _approval(observed, confirmed, source, digest)
    with host.folder() as catalogue:
        return retention_retire._retire(host, catalogue, approval, proof=confirmed.proof)


def announce(worker, run_id: str, gone: list[tuple[str, int]]) -> None:
    """After a committed removal, outside every storage lock: revoke, forget, then tell the browser.

    `gone` lists each removed file as (format, step). Asking for one afterwards
    finds no file and is refused; nothing here chooses another save instead.
    """
    if not gone:
        return
    try:
        retention_browser.invalidate(worker.data_dir, run_id, sources=frozenset(gone))
        registry.forget_adapters(run_id)
        worker.bus.publish({"type": "run.checkpoint_removed", "run_id": run_id,
                            "removed": [{"format": format, "step": step} for format, step in gone]})
    except Exception:
        # The files are already gone; a reader that missed this still finds no file.
        logger.exception("Announcing a saved-file removal for run %s failed", run_id)


def apply(worker, run_id: str, token: str) -> Outcome:
    """Consume `token` once and apply exactly its confirmed policy and removals."""
    data_dir = worker.data_dir
    removed: list[Removed] = []

    def execute():
        with retention_confirmation.claim(data_dir, run_id, token) as confirmed:
            host = catalogue_owner.current(data_dir)
            if host is None:
                raise changed()
            if _intent_pending(host):
                raise retention_retire._move_busy()
            with host.folder("runs", run_id) as local:
                digest = retention_policy.write(local, confirmed.policy, confirmed.observed.policy_sha256)
            stopped = None
            for source in confirmed.removals:
                try:
                    removed.append(Removed(source, _remove_one(host, data_dir, run_id, confirmed, source, digest)))
                except LabError as error:
                    stopped = error
                    break
            return Outcome(confirmed.policy, tuple(removed), confirmed.removals[len(removed):], stopped)

    try:
        return worker.storage_operation(run_id, execute)
    finally:
        announce(worker, run_id, [(item.source.format, item.source.step) for item in removed])
