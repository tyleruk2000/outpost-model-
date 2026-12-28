"""Verify and retire one approved saved file through a durable physical intent.

Callers: `retention_apply` (a confirmed preview, under the worker's run mutation
guard), the start-up settlement of an interrupted snapshot removal
(`settle_at_startup`, decision D4) and the person's "Finish the interrupted
removal" action (`recover`). None of them scans for new candidates.
"""
import hashlib
import logging
import os
import re
import secrets
import stat
import uuid
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from time import monotonic
from typing import Annotated, Literal
from weakref import WeakKeyDictionary

from pydantic import BaseModel, ConfigDict, Field, model_validator

from modellab import storage
from modellab.catalogue import owner as catalogue_owner, runtime as catalogue_runtime
from modellab.downloads.safefs import Folder, UnsafeFile
from modellab.errors import LabError
from modellab.settings import read_settings
from modellab.training import placed_weights
from modellab.training.retention import browser as retention_browser, continuation as retention_continuation, publication as retention_publication, sources as retention_sources
from modellab.training.retention.plan import LimitingPolicy, SaveIdentity, read_policy
from modellab.training.lesson import is_training_lesson
from modellab.training.retention.continuation import ContinuationProof, _issued
from modellab.training.retention.preview import MAX_ENTRIES, _step
from modellab.training.retention.staging import _NAME as _STAGE_NAME
from modellab.training.retention.staging import Stage, no_room, storage_full, _checked_file, _identity, _owned_directory, _sync, _version

logger = logging.getLogger(__name__)
_CONTROL = ".checkpoint-retirement"
_INTENT = "intent.json"
_POLICY = "checkpoint-retention.json"
_MAX_JOURNAL = 2 * 1024**2
_RunNode = tuple[int, int]
_Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_Epoch = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
_epochs = WeakKeyDictionary()
_Generation = Annotated[int, Field(ge=0)]
_FormatVersion = tuple[int, int, int, int, int]


class _Exact(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class Approval(_Exact):
    """An exact retirement decision under the recorded policy and protections."""

    source: SaveIdentity
    published: SaveIdentity
    policy_sha256: _Digest
    operation_generation: _Generation
    browser_generation: _Generation
    usable_full: SaveIdentity | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def qualified(self):
        """Require exact saved versions and a newer full for any older full."""
        source, published, keeper = self.source, self.published, self.usable_full
        if (source.step <= 0 or source.version is None or published.version is None
                or source.run_id != published.run_id or source == published):
            raise ValueError("A retirement needs a distinct exact save and publication.")
        if source.format == "checkpoint":
            if (keeper is None or keeper.format != "checkpoint" or keeper.version is None
                    or keeper.run_id != source.run_id or not source.step < keeper.step <= published.step):
                raise ValueError("Full checkpoint retirement needs an exact newer full save.")
        elif keeper is not None:
            raise ValueError("A snapshot retirement has no continuation dependency.")
        return self


class _Intent(_Exact):
    version: Literal[1]
    host_epoch: _Epoch
    approval: Approval
    catalogue: _RunNode
    local: _RunNode
    owner: _RunNode
    payload: _RunNode
    config: _FormatVersion
    stage: _RunNode
    stage_name: Annotated[str, Field(pattern=r"^\.retire-[a-f0-9]{32}$")]


def _refused():
    return LabError("retention_changed", "The approved saved-file retirement can no longer be verified.",
                    "Check the original storage and request a new preview.", status=409)


def _interrupted():
    return LabError("retention_write_failed", "The saved-file retirement could not finish on this storage.",
                    "Keep the original storage connected so the recorded operation can be checked.", status=409)


def _move_busy():
    return LabError("retention_retirement_pending", "A previous saved-file retirement is still unresolved.",
                    "Reconnect its original storage and settle that operation before removing other saved files.", status=409)


def _host(data_dir):
    host = catalogue_owner.current(data_dir)
    if host is None:
        raise _refused()
    host.verify()
    return host


def _epoch(host):
    # Called under transfer_lock. A process restart creates a new managed Host.
    if host not in _epochs:
        _epochs[host] = secrets.token_hex(16)
    return _epochs[host]


def _checked_control(catalogue, control):
    entry = catalogue.lstat(_CONTROL)
    opened = control.stat()
    parent = catalogue.stat()
    if (entry is None or not os.path.samestat(entry, opened) or entry.st_dev != parent.st_dev
            or not _owned_directory(catalogue) or not _owned_directory(control)
            or any(stat.S_IMODE(node.st_mode) != 0o700 for node in (entry, opened))):
        raise _refused()


@contextmanager
def _control(catalogue, create=False):
    if catalogue.lstat(_CONTROL) is None:
        if not create:
            yield None
            return
        if not _owned_directory(catalogue):
            raise _refused()
        catalogue.mkdir(_CONTROL)
        _sync(catalogue)
    with catalogue.folder(_CONTROL) as control:
        _checked_control(catalogue, control)
        yield control


def _read_intent(control):
    if control is None or control.lstat(_INTENT) is None:
        return None
    try:
        raw = catalogue_runtime.read_bytes(control, _INTENT, 8192)
        parsed = _Intent.model_validate_json(raw)
        if parsed.model_dump_json().encode() != raw:
            raise _refused()
        return parsed, raw
    except (OSError, ValueError, RecursionError) as error:
        raise _refused() from error


def _write_intent(catalogue, control, intent):
    raw = intent.model_dump_json().encode()
    temporary = ".intent-" + uuid.uuid4().hex
    with control.open(temporary, "xb", permissions=0o600) as record:
        record.write(raw)
        record.flush()
        os.fsync(record.fileno())
        _checked_control(catalogue, control)
        initial = _checked_file(control, temporary, record)
        control.rename_exclusive(temporary, control, _INTENT)
        exact = _checked_file(control, _INTENT, record)
        if exact[:4] != initial[:4]:
            raise _refused()
        _sync(control)
        _checked_control(catalogue, control)
        _checked_file(control, _INTENT, record, exact)
    return raw


def _name(source):
    return f"step_{source.step}.pt"


@dataclass(frozen=True)
class _Target:
    catalogue: Folder
    local: Folder
    owner: Folder
    payload: Folder
    config: tuple[int, ...]
    placed: dict | None

    def anchors(self):
        return tuple(_identity(folder.stat()) for folder in (self.catalogue, self.local, self.owner, self.payload))

    def intent(self, approval, stage, host):
        catalogue, local, owner, payload = self.anchors()
        return _Intent(version=1, host_epoch=_epoch(host), approval=approval, catalogue=catalogue, local=local,
                       owner=owner, payload=payload,
                       config=self.config, stage=stage.identity, stage_name=stage.name)


@contextmanager
def _target(host, catalogue, source):
    with ExitStack() as managed:
        local = managed.enter_context(host.folder("runs", source.run_id))
        if not _owned_directory(local):
            raise _refused()
        try:
            stored, config = retention_publication.read_unchanged(local, "config.json", 4 * 1024**2)
        except (ValueError, RecursionError) as error:
            raise _refused() from error
        # A damaged record (not JSON, missing fields, not an object) is a refusal, never a crash.
        settings = stored.get("config") if isinstance(stored, dict) else None
        if (not isinstance(settings, dict) or stored.get("id") != source.run_id or stored.get("kind") != "gpt"
                or is_training_lesson(settings) or "tiny_laboratory" in settings or local.path in storage._live):
            raise _refused()
        archived = storage._state(local, limit=_MAX_JOURNAL)
        if archived and (archived["action"] or archived["archived"]):
            raise _refused()
        placed = placed_weights.load(local.path, opened=local, limit=_MAX_JOURNAL)
        destination = settings.get("checkpoint_location_id", "local")
        owner = local
        if destination == "local":
            if placed is not None:
                raise _refused()
        else:
            if (placed is None or placed["location_id"] != destination or placed["pending"]
                    or placed.get("staging")):
                raise _refused()
            registry = read_settings(host.root, opened=catalogue)
            owner = managed.enter_context(placed_weights.root(local.path, placed, registry=registry))
        payload = managed.enter_context(owner.folder(source.format + "s"))
        if not _owned_directory(payload):
            raise _refused()
        yield _Target(catalogue, local, owner, payload, config, placed)


@contextmanager
def _checked_publication_folder(owner, format):
    with owner.folder(format + "s") as folder:
        if not _owned_directory(folder):
            raise _refused()
        yield folder


def _require_current_publication(target, published):
    checked = 0

    def count_entry():
        nonlocal checked
        checked += 1
        if checked > MAX_ENTRIES:
            raise _refused()

    if target.placed is None and retention_publication.publication_pending(target.local, count_entry):
        raise _refused()
    owner = target.owner
    for format in ("checkpoint", "snapshot"):
        kind = format + "s"
        if owner.lstat(kind) is None:
            continue
        with _checked_publication_folder(owner, format) as folder, folder.scan() as scan:
            for entry in scan:
                count_entry()
                step = _step(entry.name)
                if step is not None and (step, format == "checkpoint") > (published.step, published.format == "checkpoint"):
                    raise _refused()


def _own_generations(host, approval, proof):
    """Only a current issued proof of this exact keeper on this Host may account for own reads.

    Once that proof passes every check, the allowance is the Host's whole ledger
    for this keeper: every step that the lab's own read-only verification reads
    of this keeper produced, so a second renewal can cover an earlier one. No
    foreign reader's step is ever in that ledger.
    """
    keeper = approval.usable_full
    own = getattr(proof, "own_generations", None)
    if (keeper is None or type(proof) is not ContinuationProof or proof not in _issued
            or proof.source != keeper or monotonic() >= proof.expires
            or own is None or own.host is not host):
        return frozenset()
    ledger = retention_continuation.own_ledger(host, keeper)
    return ledger if ledger is not None else frozenset()


def _check_protections(host, approval, *, fresh_owner=False, proof=None):
    run_id = approval.source.run_id
    operation_generation, operations = retention_sources.protected(host.root, run_id)
    browser_generation, browser = retention_browser.protected(host.root, run_id)
    # A fresh service restarts its in-memory counters at zero. Every operation
    # generation change since then, or since the approval on the original
    # Host, must be one that the supplied proof's own exact read produced.
    # Any other change is a foreign reader and withdraws the authority.
    base = 0 if fresh_owner else approval.operation_generation
    own = _own_generations(host, approval, proof)
    if (operation_generation < base or operation_generation - base > len(own)
            or any(value not in own for value in range(base + 1, operation_generation + 1))):
        raise _refused()
    if fresh_owner:
        # An exact sealed intent does not grant permission over new activity.
        if browser_generation or operations or browser:
            raise _refused()
    elif (browser_generation != approval.browser_generation
          or approval.source in operations or approval.source in browser):
        raise _refused()


def _check_owned_publication(target, publication):
    with (_checked_publication_folder(target.owner, publication.format) as folder,
          folder.open(_name(publication), "rb") as file):
        _checked_file(folder, _name(publication), file, publication.version)
    if target.placed is None:
        if retention_publication.registered_local(target.local.path, publication.format, publication.step) != publication:
            raise _refused()
    elif target.placed["files"][publication.format + "s"].get(_name(publication)) != list(publication.version):
        raise _refused()


def _check_approval(host, target, approval, *, fresh_owner=False, proof=None):
    # Deliberately also on the first apply, not only in recovery: a proof
    # verified after the approval was recorded moved the generation by its own
    # read of the keeper, and those steps (and only those, from this Host's
    # ledger for this keeper) are accepted. Any other reader still refuses.
    _check_protections(host, approval, fresh_owner=fresh_owner, proof=proof)
    publication = approval.published
    _check_owned_publication(target, publication)
    if approval.usable_full is not None and approval.usable_full != publication:
        _check_owned_publication(target, approval.usable_full)
    _require_current_publication(target, publication)
    raw = catalogue_runtime.read_bytes(target.local, _POLICY, 4096)
    if (hashlib.sha256(raw).hexdigest() != approval.policy_sha256
            or not isinstance(read_policy(raw), LimitingPolicy)):
        raise _refused()


@contextmanager
def _local_receipts(target, source):
    with (retention_publication._folders(target.local.path, source.format) as (layout, config),
          retention_publication._receipts(layout, create=False) as (receipts, owner)):
        if (not os.path.samestat(layout[2].stat(), target.local.stat()) or config != target.config
                or not os.path.samestat(layout[3].stat(), target.payload.stat()) or not _owned_directory(receipts)):
            raise _refused()
        yield receipts, retention_publication._receipt(source, target.payload, owner)


def _check_source_owner(target, source):
    if target.placed is not None:
        if target.placed["files"][source.format + "s"].get(_name(source)) != list(source.version):
            raise _refused()
        return
    leaf = f"{source.format}-{source.step}"
    with _local_receipts(target, source) as (receipts, expected):
        if (receipts.lstat(leaf + ".pending") is not None
                or not retention_publication._same(retention_publication._read(receipts, leaf + ".json"), expected)
                or retention_publication._read(receipts, leaf + ".settled") != retention_publication._digest(expected)):
            raise _refused()


def _settle_ownership(target, source):
    if target.placed is not None:
        kind = source.format + "s"
        name = _name(source)
        version = target.placed["files"][kind].get(name)
        if version is not None:
            if version != list(source.version):
                raise _refused()
            del target.placed["files"][kind][name]
            placed_weights._write(target.local.path, target.placed, expected_local=target.local)
        return
    leaf = f"{source.format}-{source.step}"
    with _local_receipts(target, source) as (receipts, expected), ExitStack() as held:
        if receipts.lstat(leaf + ".pending") is not None:
            raise _refused()
        entries = []
        for suffix, value in ((".settled", retention_publication._digest(expected)), (".json", expected)):
            name = leaf + suffix
            if receipts.lstat(name) is None:
                continue
            stream = held.enter_context(receipts.open(name, "rb"))
            version = _checked_file(receipts, name, stream)
            if not retention_publication._same(retention_publication._read(receipts, name), value):
                raise _refused()
            entries.append((name, stream, version))
        for name, stream, version in entries:
            _checked_file(receipts, name, stream, version)
            receipts.unlink(name)
        _sync(receipts)


def _check_target(intent, current):
    if (current.anchors() != (intent.catalogue, intent.local, intent.owner, intent.payload)
            or current.config != intent.config):
        raise _refused()


def _check_intent_and_target(host, catalogue, control, intent, raw, current, *, fresh_owner=False, proof=None):
    _checked_control(catalogue, control)
    if catalogue_runtime.read_bytes(control, _INTENT, 8192) != raw:
        raise _refused()
    _check_target(intent, current)
    _check_approval(host, current, intent.approval, fresh_owner=fresh_owner, proof=proof)


def _check_full_proof(approval, proof):
    keeper = approval.usable_full
    if keeper is None:
        return
    if type(proof) is not ContinuationProof or proof.source != keeper or proof.next_update != keeper.step + 1:
        raise _refused()
    proof.check()


def _complete(host, catalogue, control, intent, raw, target, stage, *, proof=None, recovering=False):
    source = intent.approval.source
    source_name = _name(source)
    digest = hashlib.sha256(raw).hexdigest()
    fresh_owner = recovering and intent.host_epoch != _epoch(host)
    _check_intent_and_target(host, catalogue, control, intent, raw, target, fresh_owner=fresh_owner, proof=proof)
    phase = stage.observe_receipt(digest)
    staged = stage.staged_version()
    original = target.payload.lstat(source_name)
    if recovering and staged is not None and phase is None:
        # A rename naturally changes ctime, so a later owner cannot infer the
        # authorised post-rename version without the durable stage receipt.
        # Recovery puts such a file back instead (`_restore`).
        raise _refused()

    def rebind_source(*, present):
        with _target(host, catalogue, source) as current:
            _check_target(intent, current)
            version = _version(current.payload.lstat(source_name))
            if version != (source.version if present else None):
                raise _refused()

    def current_authority(*, present):
        _check_full_proof(intent.approval, proof)
        with _target(host, catalogue, source) as current:
            _check_intent_and_target(host, catalogue, control, intent, raw, current, fresh_owner=fresh_owner,
                                     proof=proof)
            _check_source_owner(current, source)
        rebind_source(present=present)

    def current_protections():
        # Authority checks can perform filesystem I/O after the earlier proof.
        # Resample exact continuation inputs before either destructive boundary.
        _check_full_proof(intent.approval, proof)
        _check_protections(host, intent.approval, fresh_owner=fresh_owner, proof=proof)
        if intent.approval.usable_full is not None and monotonic() >= proof.expires:
            raise _refused()

    if original is not None:
        if phase is not None or staged is not None or _version(original) != source.version:
            raise _refused()
        with target.payload.open(source_name, "rb") as file:
            staged = stage.move(source_name, file, source.version,
                                check_authority=lambda: current_authority(present=True),
                                check_protections=current_protections)
    if staged is not None:
        if staged[:4] != source.version[:4]:
            raise _refused()
        _check_source_owner(target, source)
        if phase is None:
            phase = stage.record(staged, digest)
        if phase.version != staged:
            raise _refused()

        stage.remove(staged, phase, check_authority=lambda: current_authority(present=False),
                     check_protections=current_protections)
    if phase is None or phase.version[:4] != source.version[:4]:
        raise _refused()
    with _target(host, catalogue, source) as current:
        _check_intent_and_target(host, catalogue, control, intent, raw, current, fresh_owner=fresh_owner,
                                 proof=proof)
        if stage.staged_version() is not None:
            raise _refused()
    with _target(host, catalogue, source) as current:
        _check_target(intent, current)
        if current.payload.lstat(source_name) is not None:
            raise _refused()
        _settle_ownership(current, source)
    _clear_intent(catalogue, control, raw)
    # The record is cleared, so the file is gone: a refusal while the stage and its
    # receipt are tidied away cannot make it kept again, and must not be reported so.
    try:
        stage.finish(phase)
    except (LabError, OSError):
        logger.warning("A saved file was removed, but its private staging folder could not be tidied away",
                       exc_info=True)
    return source.version[2]


def _clear_intent(catalogue, control, raw):
    with control.open(_INTENT, "rb") as opened:
        version = _checked_file(control, _INTENT, opened)
        if catalogue_runtime.read_bytes(control, _INTENT, 8192) != raw:
            raise _refused()
        _checked_control(catalogue, control)
        _checked_file(control, _INTENT, opened, version)
        control.unlink(_INTENT)
        _sync(control)


def _restorable(stage, raw):
    """The file was moved into the stage but no receipt was written: it can only be put back."""
    return stage.observe_receipt(hashlib.sha256(raw).hexdigest()) is None and stage.staged_version() is not None


def _restore(catalogue, control, intent, raw, target, stage):
    """Put the exact staged file back under its own name and clear the record. Removes nothing.

    A crash between the move and the receipt leaves the bytes in the stage. Without
    the receipt the move cannot be proved for removal (a rename changes ctime), so
    the only way on is back. `Stage.restore` refuses, keeping everything as it is,
    unless the staged file is still the recorded one (device, inode, length and
    modification time) and nothing is at its original name.
    """
    _checked_control(catalogue, control)
    if catalogue_runtime.read_bytes(control, _INTENT, 8192) != raw:
        raise _refused()
    _check_target(intent, target)
    source = intent.approval.source
    name = _name(source)
    kind = source.format + "s"
    if target.placed is not None and target.placed["files"][kind].get(name) != list(source.version):
        raise _refused()
    restored = stage.restore(name, source.version)
    if target.placed is not None:
        # As a named location's own publication does after its rename: keep the
        # file's new change time in the record, or the lab could no longer open it.
        target.placed["files"][kind][name] = list(restored)
        placed_weights._write(target.local.path, target.placed, expected_local=target.local)
    # A local run's ownership receipt still names the old change time, so the
    # restored file counts as unregistered and retention keeps it from now on.
    # The file is back. A crash before the record is cleared leaves the file in
    # place with a record that no longer matches its change time: that record is
    # then kept for inspection and nothing is removed (see the plan, step 6).
    _clear_intent(catalogue, control, raw)
    stage.discard_empty()


def _storage_refused():
    return LabError("retention_storage_refused",
                    "The storage refused the saved-file removal before anything was moved.",
                    "Check that the run's storage is connected, has free space and has not changed, then preview again.",
                    status=409)


def _retire(host, catalogue, approval: Approval, *, proof=None):
    """`_retire_held`, with any refusal by the storage itself turned into a stated reason.

    The storage can refuse at any step: a folder replaced by a link (which is never
    followed), a location gone, a full disk. Before the intent is recorded nothing has
    moved; once it is recorded, the interrupted removal is settled from its record.
    """
    try:
        return _retire_held(host, catalogue, approval, proof=proof)
    except OSError as error:
        try:
            with _control(catalogue) as control:
                recorded = _read_intent(control) is not None
        except (LabError, OSError):
            recorded = True
        if recorded:
            raise _interrupted() from error
        # A link or other unexpected entry where a lab folder or file should be.
        if isinstance(error, UnsafeFile):
            raise _refused() from error
        # The staging folder maps its own full disk (on the run's storage); what is left
        # here writes in the lab's data folder (the control folder and the record).
        raise (storage_full("The lab's data folder") if no_room(error) else _storage_refused()) from error


def _retire_held(host, catalogue, approval: Approval, *, proof=None):
    # The caller's real worker, owner and storage guards remain held through settlement.
    _check_full_proof(approval, proof)
    with _control(catalogue) as control:
        if _read_intent(control) is not None:
            raise _move_busy()
    with _target(host, catalogue, approval.source) as target:
        _check_approval(host, target, approval, proof=proof)
        _check_source_owner(target, approval.source)
        with target.payload.open(_name(approval.source), "rb") as original:
            _checked_file(target.payload, _name(approval.source), original, approval.source.version)
        with Stage.create(target.payload, parent=target.owner) as stage, _control(catalogue, create=True) as control:
            intent = target.intent(approval, stage, host)
            try:
                raw = _write_intent(catalogue, control, intent)
            except (LabError, OSError):
                # No canonical payload has moved. A visible intent is left
                # for exact recovery even if its publication did not finish.
                if control.lstat(_INTENT) is None:
                    with suppress(LabError, OSError):
                        stage.discard_empty()
                raise
            try:
                return _complete(host, catalogue, control, intent, raw, target, stage, proof=proof)
            except OSError as error:
                raise _interrupted() from error



def retire_snapshot(data_dir, approval: Approval):
    """Retire one already approved snapshot under the caller's worker mutation guard.

    Kept for the tests that drive one retirement directly (lab-hhq.17). The product
    reaches the same `_retire` through `retention_apply.apply`, which already holds
    `exclusive()`; calling this from there would take it twice, so it stays internal.
    """
    if approval.source.format != "snapshot":
        raise _refused()
    host = _host(data_dir)
    with host.exclusive(), storage.transfer_lock, host.folder() as catalogue:
        return _retire(host, catalogue, approval)

def recover(data_dir, *, proof=None) -> str:
    """Settle one exact existing intent under exclusive managed authority.

    Returns None when nothing is pending, "settled" when the recorded removal
    finished, and "restored" when its file was put back and nothing was removed.
    """
    host = _host(data_dir)
    with host.exclusive():
        return _recover_held(host, proof=proof)


def settle_at_startup(host) -> str:
    """Settle an interrupted snapshot removal while the starting lab holds exclusive admission (D4).

    Returns "none" when nothing is pending, "settled" when a snapshot's recorded
    removal finished, "restored" when a file moved aside before its receipt was
    written was put back (either format: nothing is removed), "waiting" for an
    interrupted full-checkpoint removal (it needs a fresh continued-training
    check, so its file stays until the person asks), and "kept" when the recorded
    removal can no longer be verified (its bytes and record stay for inspection).
    It never scans for new candidates and never removes any other file. No
    ordinary exception stops the lab from starting.
    """
    try:
        with storage.transfer_lock, host.folder() as catalogue, _control(catalogue) as control:
            found = _read_intent(control)
        if found is None:
            return "none"
        return _recover_held(host, complete=found[0].approval.source.format == "snapshot")
    except LabError as error:
        logger.warning("An interrupted saved-file removal was kept for inspection: %s", error.code, exc_info=True)
        return "kept"
    except Exception:
        logger.exception("An interrupted saved-file removal was kept for inspection after an unexpected error")
        return "kept"


_RUN_ID = re.compile(r"[0-9a-f]{12}")
_MAX_RUN_FOLDERS = 100_000


def _remove_if_empty(local, name) -> bool:
    """rmdir one exact, private, empty stage held open by descriptor; True if it went.

    The stage is the lab's: a directory (never a link), owned by this user, mode 0700,
    no extended ACL, on the run folder's device. It is opened without following a link,
    checked to be the same directory, scanned empty, then removed with rmdir, which
    cannot remove a folder that is no longer empty.
    """
    node = local.lstat(name)
    if (node is None or not stat.S_ISDIR(node.st_mode) or node.st_uid != os.geteuid()
            or stat.S_IMODE(node.st_mode) != 0o700 or node.st_dev != local.stat().st_dev):
        return False
    with local.folder(name) as folder:
        if not os.path.samestat(folder.stat(), node) or not _owned_directory(folder):
            return False
        with folder.scan() as entries:
            if next(entries, None) is not None:
                return False
        try:
            removed = local.rmdir_opened(name, folder)
        except OSError:
            return False
    _sync(local)
    return removed


def remove_abandoned_stages(host) -> int:
    """At start-up, remove empty staging folders that no removal record names (owner's decision).

    A removal makes its private `.retire-<32 hex>` folder in the run's folder before it
    records its intent, so a kill in between leaves the folder behind, empty. Only such a
    folder goes: exactly that name, directly in `runs/<run id>/` of this enrolled data
    folder, empty, private to the lab's user, and not the one an intent names. A record that
    cannot be read keeps every folder. Named storage locations are not scanned. Returns how
    many were removed; no ordinary exception stops the lab from starting.
    """
    removed = 0
    try:
        with storage.transfer_lock, host.folder() as catalogue:
            with _control(catalogue) as control:
                found = _read_intent(control)
            referenced = found[0].stage_name if found is not None else None
            if catalogue.lstat("runs") is None:
                return 0
            with catalogue.folder("runs") as runs:
                if not _owned_directory(runs):
                    return 0
                with runs.scan() as entries:
                    names = []
                    for entry in entries:
                        if len(names) >= _MAX_RUN_FOLDERS:
                            return 0
                        if _RUN_ID.fullmatch(entry.name):
                            names.append(entry.name)
                for run_id in sorted(names):
                    node = runs.lstat(run_id)
                    if node is None or not stat.S_ISDIR(node.st_mode):
                        continue
                    with runs.folder(run_id) as local:
                        if not _owned_directory(local):
                            continue
                        with local.scan() as entries:
                            stages = sorted(entry.name for entry in entries if _STAGE_NAME.fullmatch(entry.name))
                        for name in stages:
                            if name != referenced and _remove_if_empty(local, name):
                                removed += 1
                                logger.info("Removed an empty saved-file staging folder in run %s", run_id)
    except LabError as error:
        logger.warning("Empty saved-file staging folders were kept: %s", error.code, exc_info=True)
    except Exception:
        logger.exception("Empty saved-file staging folders were kept after an unexpected error")
    return removed


def pending_format(data_dir, run_id) -> str | None:
    """The format of this run's interrupted removal ("snapshot" or "checkpoint"), or None."""
    with catalogue_runtime.source_folder(data_dir) as catalogue:
        if catalogue is None:
            return None
        with storage.transfer_lock, _control(catalogue) as control:
            found = _read_intent(control)
            if found is None or found[0].approval.source.run_id != run_id:
                return None
            return found[0].approval.source.format


def pending_source(data_dir, run_id) -> tuple[str, int] | None:
    """The (format, step) of this run's interrupted removal, or None."""
    with catalogue_runtime.source_folder(data_dir) as catalogue:
        if catalogue is None:
            return None
        with storage.transfer_lock, _control(catalogue) as control:
            found = _read_intent(control)
            if found is None or found[0].approval.source.run_id != run_id:
                return None
            source = found[0].approval.source
            return source.format, source.step


def _recover_held(host, *, proof=None, complete=True):
    """Restore a staged file with no receipt, else (when `complete`) finish the recorded removal."""
    with storage.transfer_lock, host.folder() as catalogue, _control(catalogue) as control:
        found = _read_intent(control)
        if found is None:
            return None
        intent, raw = found
        # Any refusal by the storage (a location gone, a link, a full disk) keeps the record.
        try:
            with _target(host, catalogue, intent.approval.source) as target:
                _sync(control)
                with Stage.reopen(target.payload, intent.stage_name, intent.stage, parent=target.owner) as stage:
                    if _restorable(stage, raw):
                        _restore(catalogue, control, intent, raw, target, stage)
                        return "restored"
                    if not complete:
                        return "waiting"
                    _check_full_proof(intent.approval, proof)
                    _complete(host, catalogue, control, intent, raw, target, stage, proof=proof, recovering=True)
        except OSError as error:
            raise _interrupted() from error
        return "settled"


def pending_refusal():
    """Deleting a run (or its snapshots) while a recorded removal names it would strand that record."""
    return LabError("retention_retirement_pending",
                    "This run has an interrupted saved-file removal, so it cannot be deleted yet.",
                    "Finish the interrupted removal of this run's saved files, or let it be put back, then delete the run.",
                    status=409)


def pending(data_dir, run_id):
    """Report a bound incomplete intent without writing to the catalogue or payload."""
    with catalogue_runtime.source_folder(data_dir) as catalogue:
        if catalogue is None:
            return False
        with storage.transfer_lock, _control(catalogue) as control:
            found = _read_intent(control)
            return found is not None and found[0].approval.source.run_id == run_id
