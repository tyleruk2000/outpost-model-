"""Read physical saved-file facts without recovery, model loading or write authority."""
import hashlib
import os
import re
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from modellab import storage
from modellab.catalogue import owner as catalogue_owner, runtime as catalogue_runtime
from modellab.datasets.input_evidence import is_v1_evidence
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.inspect.checkpoint import _architecture
from modellab.kinds.gpt_kind import GPTKind
from modellab.settings import SETTINGS_FILE, read_settings
from modellab.training import placed_weights
from modellab.training.retention import browser as retention_browser, publication as retention_publication, sources as retention_sources
from modellab.training.retention.plan import Inventory, Policy, Save, SaveIdentity, plan_retention, read_policy
from modellab.training.lesson import is_training_lesson
from modellab.training.loop import step_file_version
from modellab.training.runs import RunStatus, _inspect_metadata, _status_lock

MAX_SAVES = 2048
MAX_ENTRIES = 8192
_MAX_JOURNAL = 2 * 1024**2
_POLICY = "checkpoint-retention.json"
_RUN = re.compile(r"[a-f0-9]{12}")
_STEP = re.compile(r"step_(0|[1-9][0-9]{0,17})\.pt")
_FORMATS = ("checkpoint", "snapshot")
_CATALOGUE_RECORDS = ("config.json", "status.json", _POLICY, "archive.json", "placed-weights.json")


class Facts(BaseModel):
    """A checked request or response value for passive inventory."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class Request(Facts):
    """An explicit check of the recorded policy or a proposed byte limit."""

    policy: Policy | None = None
    # The id from "Check continued training", to let a verified latest full checkpoint
    # make older full checkpoints removable. Without it every full checkpoint is kept.
    check: str | None = None


class Entry(Facts):
    """One saved file and its measured or recorded disposition."""

    format: Literal["checkpoint", "snapshot"]
    step: int
    bytes: int | None
    byte_source: Literal["measured", "recorded", "unknown"]
    ownership: Literal["registered", "unregistered", "unknown_owner"]
    availability: Literal["readable", "offline", "unresolved", "unverifiable", "unsupported"]
    eligible: bool
    protected: tuple[str, ...]
    would_remove: bool


class Totals(Facts):
    """Physical measurements tallied separately from records and unknowns."""

    measured_bytes: int
    recorded_bytes: int
    recorded_files: int
    unknown_files: int
    exact_bytes: int | None


class Estimate(Facts):
    """Approximate file lengths for saves of the recorded model shape."""

    initial_bytes: int
    checkpoint_bytes: int
    snapshot_bytes: int
    basis: Literal["recorded_configuration_and_matching_tokeniser"]


class SavedStep(Facts):
    """One saved file of a run, named by its format and step."""

    format: Literal["checkpoint", "snapshot"]
    step: int


class Preview(Facts):
    """The verified observations and keep or remove projection for one run."""

    run_id: str
    placement: Literal["settled", "offline", "archived", "moving", "unresolved"]
    supports_policy: bool
    policy_status: Literal["keep_all_default", "recorded", "suspended"]
    recorded_policy: Policy | None
    preview_policy: Policy
    plan_state: Literal["keep_all", "within_limit", "protected_excess", "measurement_unavailable"]
    continuation: Literal["unverified", "verified"] = "unverified"
    # An interrupted removal of one of this run's files that is still recorded.
    interrupted_removal: Literal["snapshot", "checkpoint"] | None = None
    # Saves whose ownership record was left unfinished when the lab stopped mid-save.
    unfinished_records: tuple[SavedStep, ...] = ()
    # Whether the owner enrolled this data folder by hand, so check, propose, apply and settle can work.
    enrolled: bool = False
    entries: tuple[Entry, ...]
    totals: dict[str, Totals]
    protected_excess_bytes: int | None
    estimate: Estimate | None


def _too_many():
    return LabError("retention_inventory_too_large", "The saved-file inventory exceeds the preview limit.",
                    f"A preview must cover every file within {MAX_SAVES:,} saved files and {MAX_ENTRIES:,} directory entries.",
                    status=413)


def _changed():
    return LabError("retention_inventory_unavailable", "The saved-file inventory cannot be verified.",
                    "Check the original storage and choose Preview again.", status=409)


def _node_version(node):
    return step_file_version(node) if node is not None else None


@contextmanager
def _catalogue(data_dir):
    with catalogue_runtime.source_folder(data_dir) as opened:
        if opened is not None:
            yield opened
        else:
            with Folder.anchored(Path(data_dir).resolve()) as legacy:
                yield legacy


def _step(name):
    if match := _STEP.fullmatch(name):
        return int(match[1])
    if name.startswith("step_") and name.endswith(".pt"):
        raise _changed()
    return None


def _recorded(run_id, format, name, length, availability):
    size = None if length is None or length < 0 else length
    return Save(
        source=SaveIdentity(run_id=run_id, format=format, step=_step(name), version=None),
        bytes=size, byte_source="unknown" if size is None else "recorded", ownership="unknown_owner",
        availability=availability,
    )


def _recorded_saves(run_id, records, availability):
    if sum(map(len, records.values())) > MAX_ENTRIES:
        raise _too_many()
    rows = []
    for format in _FORMATS:
        for name, size in records[format].items():
            if _step(name) is not None:
                rows.append(_recorded(run_id, format, name, size, availability))
                if len(rows) > MAX_SAVES:
                    raise _too_many()
    return tuple(rows)


def _measure(folder, name):
    entry = folder.lstat(name)
    if entry is None:
        raise _changed()
    sample = _node_version(entry)
    if not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1:
        return sample, None
    try:
        with folder.open(name, "rb") as stream:
            node = os.fstat(stream.fileno())
            if _node_version(node) != sample or _node_version(folder.lstat(name)) != sample:
                raise _changed()
            return sample, sample
    except PermissionError:
        return sample, None


class _Scan:
    def __init__(self):
        self.entries = 0

    def count(self):
        self.entries += 1
        if self.entries > MAX_ENTRIES:
            raise _too_many()


def _physical_saves(local, owner, scan_limit, held, checks, *, named=None, archive=None):
    """Count exact payloads and keep the observed directory bindings for a final check."""
    rows = []
    mismatched = False
    for format in _FORMATS:
        kind = format + "s"
        records = named[kind] if named is not None else archive[format] if archive is not None else {}
        initial = owner.lstat(kind)
        if initial is None:
            if named is not None or records:
                mismatched = True
                rows.extend(_recorded(local.path.name, format, name, value[2] if named is not None else value,
                                      "unresolved") for name, value in records.items())
                if len(rows) > MAX_SAVES:
                    raise _too_many()
            checks.append((owner, kind, None))
            continue
        folder = held.enter_context(owner.folder(kind))
        if not os.path.samestat(initial, folder.stat()):
            raise _changed()
        names = {}
        observed = []
        with folder.scan() as scan:
            for entry in scan:
                scan_limit.count()
                step = _step(entry.name)
                if step is None:
                    continue
                if len(rows) + len(names) >= MAX_SAVES:
                    raise _too_many()
                sampled, version = _measure(folder, entry.name)
                names[entry.name] = sampled
                observed.append(SaveIdentity(run_id=local.path.name, format=format, step=step, version=version))
        measured = [source for source in observed if source.version is not None]
        local_receipts = retention_publication.observe_local_batch(local, folder, format, measured) if (
            measured and named is None and archive is None
        ) else set()
        for source in observed:
            name = f"step_{source.step}.pt"
            if source.version is None:
                expected = records.get(name)
                length = expected[2] if expected is not None and named is not None else expected
                rows.append(_recorded(local.path.name, format, name, length, "unverifiable"))
                mismatched |= expected is not None
                continue
            if named is not None:
                expected = records.get(name)
                if expected is not None and tuple(expected) != source.version:
                    rows.append(_recorded(local.path.name, format, name, expected[2], "unresolved"))
                    mismatched = True
                    continue
                registered = expected is not None
            else:
                registered = source in local_receipts
                if archive is not None and name in records and records[name] >= 0:
                    mismatched |= records[name] != source.version[2]
            rows.append(Save(source=source, bytes=source.version[2], byte_source="measured",
                             ownership="registered" if registered else "unregistered",
                             availability="unsupported" if archive is not None else "readable"))
        for name, recorded in records.items():
            if name not in names and _step(name) is not None:
                rows.append(_recorded(local.path.name, format, name,
                                      recorded[2] if named is not None else recorded, "unresolved"))
                mismatched = True
        if len(rows) > MAX_SAVES:
            raise _too_many()
        checks.append((owner, kind, _node_version(initial)))
        checks.extend((folder, name, version) for name, version in names.items())
    return tuple(rows), mismatched


def newest_save(saves) -> SaveIdentity | None:
    """The run's latest save, a full checkpoint before a snapshot at the same step, which is never removed.

    Retirement requires that no save is newer than its exact publication, so the
    plan protects this one. None when it has no measured version: then the
    inventory is not exact and every save is protected anyway.
    """
    newest = max(saves, key=lambda save: (save.source.step, save.source.format == "checkpoint"), default=None)
    return newest.source if newest is not None and newest.source.version is not None else None


def _bound_destination(owner, reopen):
    try:
        with reopen() as current:
            if not os.path.samestat(owner.stat(), current.stat()):
                raise _changed()
    except (LabError, OSError) as error:
        raise _changed() from error


def _named(local, placement, registry, scan_limit, held, checks):
    records = placement["files"]
    if sum(map(len, records.values())) > MAX_SAVES:
        raise _too_many()
    recorded = {format: {name: version[2] for name, version in records[format + "s"].items()} for format in _FORMATS}
    if placement["pending"] or placement.get("staging"):
        return "moving", _recorded_saves(local.path.name, recorded, "unresolved"), None
    reopen = partial(placed_weights.root, local.path, placement, registry=registry)
    try:
        owner = held.enter_context(reopen())
    except LabError as error:
        if error.code == "location_offline":
            return "offline", _recorded_saves(local.path.name, recorded, "offline"), None
        if error.code in {"location_not_found", "location_record_damaged", "placed_weights_changed"}:
            return "unresolved", _recorded_saves(local.path.name, recorded, "unresolved"), None
        raise
    saves, mismatch = _physical_saves(local, owner, scan_limit, held, checks, named=records)
    return ("unresolved" if mismatch else "settled"), saves, partial(_bound_destination, owner, reopen)


@contextmanager
def _archive_owner(local, record, registry):
    with (storage._archive_root(local.path.parent.parent, record["archive_id"], registry=registry) as root,
          root.folder("runs") as runs, runs.folder(local.path.name) as owner):
        storage._owned(owner, record["owner"])
        yield owner


def _archived(local, record, registry, scan_limit, held, checks):
    records = {format: {} for format in _FORMATS}
    if len(record["files"]) > MAX_ENTRIES:
        raise _too_many()
    for path, length in record["files"].items():
        parts = path.split("/")
        if len(parts) == 2 and _step(parts[1]) is not None:
            records[parts[0][:-1]][parts[1]] = length
    recorded = _recorded_saves(local.path.name, records, "unresolved")
    if record["action"]:
        return "moving", recorded, None
    if not record["archived"]:
        return None
    reopen = partial(_archive_owner, local, record, registry)
    try:
        owner = held.enter_context(reopen())
    except LabError as error:
        if error.code == "archive_not_connected":
            return "archived", _recorded_saves(local.path.name, records, "offline"), None
        raise
    saves, mismatch = _physical_saves(local, owner, scan_limit, held, checks, archive=records)
    return ("unresolved" if mismatch else "archived"), saves, partial(_bound_destination, owner, reopen)


def _policy(local):
    """The policy's status, its value (None when suspended) and the SHA-256 of its bytes (None when absent)."""
    try:
        raw = catalogue_runtime.read_bytes(local, _POLICY, 4096)
    except FileNotFoundError:
        return "keep_all_default", read_policy(None), None
    except (OSError, ValueError):
        return "suspended", None, None
    digest = hashlib.sha256(raw).hexdigest()
    try:
        return "recorded", read_policy(raw), digest
    except ValueError:
        return "suspended", None, digest


def _estimate(catalogue, config):
    """Use matching tokeniser bytes, its recorded vocabulary and the bounded native shape."""
    evidence = config.get("input_evidence")
    tokeniser = config.get("tokeniser_id")
    if (not is_v1_evidence(evidence) or not isinstance(tokeniser, str) or not _RUN.fullmatch(tokeniser)
            or tokeniser != evidence["tokeniser_id"] or config.get("dataset_id") != evidence["dataset_id"]):
        return None
    try:
        with catalogue.folder("tokenisers") as collection, collection.folder(tokeniser) as folder:
            record = catalogue_runtime.read_record(folder, "info.json", 256 * 1024)
            if (not isinstance(record, dict) or record.get("id") != tokeniser or record.get("status") != "ready"):
                return None
            raw = catalogue_runtime.read_bytes(folder, "tokeniser.json", 4 * 1024**2)
            if hashlib.sha256(raw).hexdigest() != evidence.get("tokeniser_sha256"):
                return None
            vocab = record["vocab_size"]
            _architecture(config, vocab)
            sizes = GPTKind().step_bytes(config, vocab, tokeniser_bytes=len(raw))
            return Estimate(initial_bytes=sizes.initial, checkpoint_bytes=sizes.checkpoint, snapshot_bytes=sizes.snapshot,
                            basis="recorded_configuration_and_matching_tokeniser")
    except (LabError, OSError, KeyError, TypeError, ValueError, RuntimeError, RecursionError):
        return None


def _as_preview(inventory, stored, policy_status, supports, proposed, estimate):
    if not supports:
        excluded = tuple(save.model_copy(update={"availability": "unsupported"})
                         if save.availability == "readable" else save for save in inventory.saves)
        inventory = inventory.model_copy(update={"saves": excluded})
    plan = plan_retention(inventory, (proposed or stored) if supports and stored is not None else read_policy(None))
    entries = tuple(Entry(
        format=row.save.source.format, step=row.save.source.step, bytes=row.save.bytes,
        byte_source=row.save.byte_source, ownership=row.save.ownership, availability=row.save.availability,
        eligible=row.eligible,
        protected=row.reasons, would_remove=row.remove,
    ) for row in plan.entries)
    totals = {}
    for name in ("held", "eligible", "protected", "retained", "removable"):
        value = getattr(plan, name)
        exact = None if inventory.placement == "moving" and name in {"held", "retained"} else value.exact_bytes
        totals[name] = Totals(**asdict(value), exact_bytes=exact)
    return Preview(run_id=inventory.run_id, placement=inventory.placement, policy_status=policy_status,
                   supports_policy=supports, recorded_policy=stored, preview_policy=plan.policy,
                   plan_state=plan.state, entries=entries, totals=totals,
                   protected_excess_bytes=plan.protected_excess_bytes, estimate=estimate,
                   continuation="unverified" if inventory.usable_full is None else "verified")


@dataclass(frozen=True)
class ObservedInventory:
    """Keep the physical observations internal to a preview or confirmation."""

    inventory: Inventory
    recorded_policy: Policy | None
    policy_status: str
    supported: bool
    estimate: Estimate | None
    catalogue: tuple[int, int]
    local: tuple[int, int]
    record_versions: tuple
    payload_folders: tuple
    operation_generation: int
    browser_generation: int
    policy_sha256: str | None = None

    def view(self, proposed: Policy | None) -> Preview:
        """Explain a proposal without exposing physical file versions."""
        return _as_preview(self.inventory, self.recorded_policy, self.policy_status, self.supported, proposed, self.estimate)

    def with_keeper(self, keeper: SaveIdentity | None) -> "ObservedInventory":
        """The same observations with a verified latest full checkpoint, which must be the one observed."""
        if keeper is None:
            return self
        if keeper not in {save.source for save in self.inventory.saves}:
            raise _changed()
        try:
            inventory = Inventory.model_validate({**self.inventory.model_dump(), "usable_full": keeper.model_dump()})
        except ValueError as error:
            raise _changed() from error
        return replace(self, inventory=inventory)


def preview(data_dir, run_id: str, request: Request, keeper: SaveIdentity | None = None) -> Preview:
    """Measure one selected run and project retention without authorising changes.

    `keeper` is the latest full checkpoint that a held continued-training check
    proved, resolved by the caller from `request.check`; this function runs no model.
    """
    return observe(data_dir, run_id).with_keeper(keeper).view(request.policy)


def observe(data_dir, run_id: str) -> ObservedInventory:
    """Check the entire selected inventory while holding its actual directory descriptors."""
    not_found = LabError("run_not_found", "There is no run with this id.", "Choose a run from Storage.", status=404)
    if not _RUN.fullmatch(run_id):
        raise not_found
    with catalogue_runtime.external_read(data_dir, host_owned=True), storage.transfer_lock, _catalogue(data_dir) as catalogue:
        def reopen():
            return catalogue_runtime.source_folder(data_dir, "runs", run_id) if managed else Folder.anchored(run_path)

        managed = catalogue_owner.current(data_dir) is not None or catalogue_runtime.reading(data_dir)
        run_path = catalogue.path / "runs" / run_id
        with ExitStack() as held:
            try:
                runs = held.enter_context(catalogue.folder("runs"))
                local = held.enter_context(runs.folder(run_id))
            except FileNotFoundError as error:
                raise not_found from error
            except OSError as error:
                raise _changed() from error
            try:
                return _observe_run(data_dir, catalogue, local, reopen, managed, held)
            except (OSError, KeyError, TypeError, ValueError, RecursionError) as error:
                raise _changed() from error


def _observe_run(data_dir, catalogue, local, reopen, managed, held):
    run_id = local.path.name
    stamps = {name: _node_version(local.lstat(name)) for name in _CATALOGUE_RECORDS}
    settings_stamp = _node_version(catalogue.lstat(SETTINGS_FILE))
    local_stamp = _node_version(local.stat())
    with _status_lock:
        stored, status = _inspect_metadata(local, reopen)
    config = stored["config"]
    if (stored["id"] != run_id or not isinstance(stored["kind"], str) or not isinstance(config, dict)
            or status["status"] not in get_args(RunStatus) or type(status["step"]) is not int):
        raise _changed()
    ordinary = stored["kind"] == "gpt" and not is_training_lesson(config) and "tiny_laboratory" not in config
    destination = config.get("checkpoint_location_id", "local")
    policy_status, policy, policy_sha256 = _policy(local)
    registry = read_settings(data_dir, opened=catalogue)
    try:
        archive = storage._state(local, limit=_MAX_JOURNAL)
    except LabError as error:
        raise _changed() from error
    placed = placed_weights.load(local.path, opened=local, limit=_MAX_JOURNAL)
    if placed is not None and (placed["location_id"] != destination or
                               archive and (archive["archived"] or archive["action"])):
        raise _changed()
    estimate = _estimate(catalogue, config) if ordinary else None
    scan_limit = _Scan()
    checks = []
    verify_destination = None
    archived = _archived(local, archive, registry, scan_limit, held, checks) if archive else None
    if archived is not None:
        placement, saves, verify_destination = archived
    elif placed is not None:
        placement, saves, verify_destination = _named(local, placed, registry, scan_limit, held, checks)
    elif destination == "local":
        saves, _ = _physical_saves(local, local, scan_limit, held, checks)
        pending = retention_publication.publication_pending(local, scan_limit.count)
        placement = "moving" if pending or local.path in storage._live else "settled"
    else:
        raise _changed()
    finished = stored.get("total_steps")
    if (status.get("status") != "finished" or type(finished) is not int or not 0 < finished < 10**18
            or type(status.get("step")) is not int or status["step"] != finished):
        finished = None
    operation_generation, operations = retention_sources.protected(data_dir, run_id)
    browser_generation, browser = retention_browser.protected(data_dir, run_id)
    with reopen() as current:
        if (_node_version(current.stat()) != local_stamp
                or _node_version(catalogue.lstat(SETTINGS_FILE)) != settings_stamp
                or any(_node_version(current.lstat(name)) != stamp for name, stamp in stamps.items())
                or any(_node_version(folder.lstat(name)) != version for folder, name, version in checks)):
            raise _changed()
        if verify_destination is not None:
            verify_destination()
    inventory = Inventory(run_id=run_id, saves=saves, placement=placement, finished_step=finished,
                          published=newest_save(saves), operations=tuple(operations), browser_selections=tuple(browser))
    records = tuple((name, stamp) for name, stamp in stamps.items() if name != "status.json")
    folders = tuple((name, _node_version(folder.stat())[:2], version) for folder, name, version in checks
                    if name in ("checkpoints", "snapshots"))
    supports = managed and ordinary and placement == "settled"
    return ObservedInventory(inventory, policy, policy_status, supports, estimate, _node_version(catalogue.stat())[:2],
                             local_stamp[:2], (*records, (SETTINGS_FILE, settings_stamp)), folders,
                             operation_generation, browser_generation, policy_sha256)
