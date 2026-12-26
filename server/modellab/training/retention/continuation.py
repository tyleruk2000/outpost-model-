"""Prove that a full native CPU save can support exact continued training."""
import hashlib
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from time import monotonic
from typing import Annotated, Literal
from weakref import WeakKeyDictionary, WeakSet

from pydantic import BaseModel, ConfigDict, Field

from modellab import child_exchange, storage
from modellab.canonical import digest_ascii
from modellab.catalogue import owner as catalogue_owner, runtime as catalogue_runtime
from modellab.errors import LabError
from modellab.inspect import checkpoint
from modellab.inspect.model_debugger_protocol import LENGTHS, exchange_failure
from modellab.inspect.model_targets import BatchRequest, _next_plan, _next_starts, open_verified_input
from modellab.training.retention.plan import SaveIdentity
from modellab.training.retention import eligibility as retention_eligibility, sources as retention_sources
from modellab.training.lesson import is_training_lesson
from modellab.tokenisers.store import TokeniserInfo
from modellab.training.loop import get_batch, step_file_version, verify_step_inputs

MAX_ARCHIVE_BYTES = 96 * 1024**2
MAX_PACKET_BYTES = 128 * 1024
MAX_RESPONSE_BYTES = 4096
MAX_PARAMETERS = 2 * 1024**2
MAX_POSITIONS = 2048
MAX_INTERMEDIATE_VALUES = 4 * 1024**2
# The proof's own work: reading and checking the save here, then one update in the child.
# The child's start (Python and PyTorch importing) is not counted in it: that took 3 to 6
# seconds on the owner's Mac under a load average of 30 to 56 on 25 December 2026, and
# longer on a slow or cold machine, where it would have refused a proof with nothing wrong
# (lab-l23). It has a limit of its own, STARTUP_SECONDS, so a child that never starts is
# still stopped.
TIMEOUT_SECONDS = 20
STARTUP_SECONDS = 120
# What the child writes once it has started, before it reads its input.
READY = b"R"
PROOF_SECONDS = 60
_WORKER = "modellab.training.retention.continuation_worker"
# Failures that, before the child has written `READY`, mean it never started.
_BEFORE_READY = frozenset({child_exchange.TIMEOUT, child_exchange.EXIT, child_exchange.IO})
_Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
_Id = Annotated[int, Field(ge=0, lt=8192)]
_Row = Annotated[tuple[_Id, ...], Field(min_length=1, max_length=1024)]
_Rows = Annotated[tuple[_Row, ...], Field(min_length=1, max_length=64)]
_guard = threading.Lock()
_running = WeakSet()
_issued = WeakSet()
# Per Host, per exact keeper: every operation generation that this Host's own
# issued verification reads of that keeper produced. Generations count across the
# whole catalogue, so values are never shared between keepers or runs. Entries go
# with their Host. A keeper whose record would pass the bound is saturated (None)
# and gives no allowance again on that Host; keepers past their bound get none.
_own_ledgers = WeakKeyDictionary()
_MAX_OWN_LEDGER = 64
_MAX_LEDGER_KEEPERS = 16


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Batch(_Record):
    """The next actual native batch prepared from the checked immutable IDs."""

    inputs: _Rows
    targets: _Rows


class ProofPacket(_Record):
    """The fixed CPU worker's bounded input for this exact saved checkpoint."""

    source: SaveIdentity
    revision: _Digest
    archive_sha256: _Digest
    config_sha256: _Digest
    next_batch: Batch | None


class Result(_Record):
    """Only the proof classification crosses back from the CPU worker."""

    archive_sha256: _Digest
    revision: _Digest
    status: Literal["next_update", "final_state"]
    next_update: int | None


@dataclass(frozen=True, eq=False)
class ContinuationProof:
    """The structural/native update evidence and a check on its current version."""

    source: SaveIdentity
    revision: str
    next_update: int | None
    expires: float
    _recheck: Callable[[], None]
    # Exactly the operation generations this proof's own exact read produced.
    # Recovery may accept those, and only those, after its approval was recorded.
    own_generations: retention_sources.OwnGenerations | None = None

    def check(self):
        """Require the original full file and its exact training inputs to remain current."""
        if self not in _issued or monotonic() >= self.expires:
            raise unavailable()
        try:
            self._recheck()
        except (LabError, OSError, RuntimeError, KeyError, TypeError, ValueError, RecursionError) as error:
            raise unavailable() from error


def unavailable():
    """Give one bounded public refusal without disclosing saved data."""
    return LabError("retention_continuation_unverified", "The latest full checkpoint could not prove continued training.",
                    "Keep the older full checkpoints until the training state can be verified.", status=409)


def not_started():
    """The proof's child never started, so nothing was checked and every full checkpoint is kept (lab-6id)."""
    return LabError(
        "retention_continuation_not_started",
        "The process that checks continued training did not start: it could not be launched, ended before it was "
        f"ready, or was not ready within {STARTUP_SECONDS} seconds. Nothing was checked, so every full checkpoint is kept.",
        "Close other programs, then check continued training again. If it still does not start, restart the lab.",
        status=503)


def config_digest(config):
    """Hash the stored native configuration without implicit numeric conversions."""
    return digest_ascii(config)


def require_shape(architecture, batch_size, parameters, *, scheduled=True):
    """Limit model size and the actual next update's largest array dimensions."""
    if type(batch_size) is not int or not 1 <= batch_size <= 64 or parameters > MAX_PARAMETERS:
        raise unavailable()
    if not scheduled:
        return
    positions = batch_size * architecture.block_size
    if (positions > MAX_POSITIONS or positions * max(architecture.vocab_size,
            architecture.n_layer * architecture.n_embd,
            architecture.n_layer * architecture.n_head * architecture.block_size) > MAX_INTERMEDIATE_VALUES):
        raise unavailable()


def _require_native_cpu(store, run, parameters):
    """Require the CPU both as this machine resolves the run today and in every device the run recorded (D5)."""
    from modellab.training.worker import resolve_device

    if (resolve_device(run.config, parameters) != "cpu"
            or retention_eligibility.trained_device_refusal(store, run) is not None):
        raise unavailable()


def _tokeniser_state(data_dir, inputs):
    parts = ("tokenisers", inputs.tokeniser.id)
    names = ("info.json", "tokeniser.json")

    def versions_in(folder):
        nodes = tuple(folder.lstat(name) for name in names)
        if any(node is None for node in nodes):
            raise unavailable()
        return tuple(step_file_version(node) for node in nodes)

    with catalogue_runtime.source_folder(data_dir, *parts) as folder:
        if folder is None:
            raise unavailable()
        original = folder.stat()
        versions = versions_in(folder)
        info = TokeniserInfo(**catalogue_runtime.read_record(folder, "info.json", 256 * 1024))
        raw = catalogue_runtime.read_bytes(folder, "tokeniser.json", 4 * 1024**2)
        tokeniser = inputs.tokeniser.tokeniser
        if (info.id != inputs.tokeniser.id or info.status != "ready" or info.type != tokeniser.type
                or type(info.vocab_size) is not int or info.vocab_size != tokeniser.vocab_size
                or hashlib.sha256(raw).hexdigest() != inputs.tokeniser.sha256):
            raise unavailable()
        with catalogue_runtime.source_folder(data_dir, *parts) as current:
            if (current is None or not os.path.samestat(original, current.stat())
                    or versions_in(current) != versions):
                raise unavailable()
    return (original.st_dev, original.st_ino), versions


def _make_batch(inputs, reader, scheduled):
    if len(reader) <= inputs.batch.block_size:
        raise unavailable()
    if not scheduled:
        return None
    next_batch, generator = _next_plan(inputs, BatchRequest(mode="next_batch", split="train"))
    if generator is None:
        raise unavailable()
    starts, _ = _next_starts(inputs.batch, len(reader), next_batch, generator)
    x, y = get_batch(reader, inputs.batch.batch_size, inputs.batch.block_size, generator, starts)
    return Batch(inputs=tuple(map(tuple, x.tolist())), targets=tuple(map(tuple, y.tolist())))


def _exchange(packet: bytes, archive: bytes, check_stop: Callable[[], None], timeout: float, *,
              worker: str = _WORKER, max_output: int = MAX_RESPONSE_BYTES, startup: float | None = None,
              on_ready: Callable[[], None] | None = None) -> bytes:
    """Run the proof worker with the debugger's framing and error codes, as before the copies were shared.
    `timeout` counts from when the worker has started (`READY`); its start has `startup` seconds.

    A child that never started has the proof's own code (`not_started`): it could not be
    launched (START), or it was launched and then, before writing `READY`, passed its
    start-up limit, ended, wrote something else or could not be read. Failures before the
    launch and after `READY` keep the debugger's codes, and a stop raised by `check_stop`
    reaches the caller unchanged.
    """
    launched = ready = False

    def on_start(_pid: int) -> None:
        nonlocal launched
        launched = True

    def started() -> None:
        nonlocal ready
        ready = True
        if on_ready is not None:
            on_ready()

    def errors(kind: str) -> LabError:
        if kind == child_exchange.START or (launched and not ready and kind in _BEFORE_READY):
            return not_started()
        return exchange_failure(kind)

    return child_exchange.exchange(
        child_exchange.module_program(worker), (LENGTHS.pack(len(packet), len(archive)), packet, archive),
        check_stop=check_stop, timeout=timeout, max_input=LENGTHS.size + MAX_PACKET_BYTES + MAX_ARCHIVE_BYTES,
        max_output=max_output, errors=errors, env=child_exchange.lab_environment(),
        ready=READY, startup=STARTUP_SECONDS if startup is None else startup, on_ready=started, on_start=on_start,
    )


def _observe(data_dir, source, host, confirm_private, check_stop):
    deadline = monotonic() + TIMEOUT_SECONDS

    def check_time():
        check_stop()
        if monotonic() >= deadline:
            raise unavailable()

    request = checkpoint.StateRequest(step=source.step, format="checkpoint", confirm_private=confirm_private)
    with checkpoint._selected_sources(data_dir, (checkpoint.Source(source.run_id, request),)) as (store, (selected,)):
        stored = selected.run.config
        if (selected.version != source.version or not selected.run.checkpoints or selected.run.checkpoints[-1] != source.step
                or is_training_lesson(stored) or "tiny_laboratory" in stored
                or selected.run.archived):
            raise unavailable()
        check_time()
        with checkpoint._checked_archive(store, selected) as (checked, manifest, schema, tokeniser):
            check_time()
            verify_step_inputs(checked.metadata, selected.run, source.step, stored["input_evidence"])
            config = checked.metadata["config"]
            if config_digest(config) != config_digest({**stored, "vocab_size": manifest.architecture.vocab_size}):
                raise unavailable()
            scheduled = source.step < manifest.settings.steps
            if source.step > manifest.settings.steps:
                raise unavailable()
            parameters = manifest.architecture.parameter_count
            require_shape(manifest.architecture, manifest.settings.batch_size, parameters, scheduled=scheduled)
            _require_native_cpu(store, selected.run, parameters)
            inputs = checkpoint._training_inputs(selected, checked, manifest, tokeniser, True)
            archive = checked.data
        del checked, schema, tokeniser
        tokeniser_state = _tokeniser_state(data_dir, inputs)
        options = {"confirm_private": confirm_private, "check_stop": check_time, "exact_dataset": True}
        with (open_verified_input(data_dir, inputs, "train", **options) as (train, check_train),
              open_verified_input(data_dir, inputs, "val", **options) as (val, check_val)):
            if len(val) <= inputs.batch.block_size:
                raise unavailable()
            batch = _make_batch(inputs, train, scheduled)
        packet = ProofPacket(source=source, revision=manifest.revision, archive_sha256=hashlib.sha256(archive).hexdigest(),
                             config_sha256=config_digest(config), next_batch=batch)
        raw = packet.model_dump_json().encode()
        if len(raw) > MAX_PACKET_BYTES or len(archive) > MAX_ARCHIVE_BYTES:
            raise unavailable()
        check_time()
        # The child's start is not the proof's work: until it is ready only a stop is checked,
        # and the deadline then moves on by the time it took (lab-l23).
        asked, child_ready = monotonic(), False

        def child_started():
            nonlocal deadline, child_ready
            deadline += monotonic() - asked
            child_ready = True

        def check_child():
            if child_ready:
                check_time()
            else:
                check_stop()

        response = Result.model_validate_json(_exchange(
            raw, archive, check_child, deadline - asked, worker=_WORKER, max_output=MAX_RESPONSE_BYTES,
            on_ready=child_started,
        ))
        if (response.archive_sha256 != packet.archive_sha256 or response.revision != manifest.revision
                or response.status != ("next_update" if scheduled else "final_state")
                or response.next_update != (source.step + 1 if scheduled else None)):
            raise unavailable()
        claim = checkpoint._claim_check(store, selected)

        def recheck():
            if catalogue_owner.current(data_dir) is not host:
                raise unavailable()
            check_time()
            check_train()
            check_val()
            if _tokeniser_state(data_dir, inputs) != tokeniser_state:
                raise unavailable()
            with storage.transfer_lock:
                current = checkpoint._run(store, source.run_id, request)
                if not current.checkpoints or current.checkpoints[-1] != source.step:
                    raise unavailable()
                claim()
                _require_native_cpu(store, current, parameters)
            check_time()

        recheck()
        deadline = monotonic() + PROOF_SECONDS
        return ContinuationProof(source, manifest.revision, response.next_update, deadline, recheck)


def _remember(host, source: SaveIdentity, values):
    """Add one issued proof's own generation values to its Host's ledger for that keeper."""
    with _guard:
        ledger = _own_ledgers.setdefault(host, {})
        if source not in ledger:
            if len(ledger) >= _MAX_LEDGER_KEEPERS:
                return
            ledger[source] = frozenset()
        known = ledger[source]
        if known is None:
            return
        merged = known | frozenset(values)
        ledger[source] = merged if len(merged) <= _MAX_OWN_LEDGER else None


def own_ledger(host, source: SaveIdentity):
    """Return the generations this Host's own reads of this keeper produced, or None once saturated."""
    with _guard:
        ledger = _own_ledgers.get(host)
        if ledger is None or source not in ledger:
            return frozenset() if ledger is None or len(ledger) < _MAX_LEDGER_KEEPERS else None
        return ledger[source]


def verify(data_dir, source: SaveIdentity, *, confirm_private: bool = False, check_stop=lambda: None) -> ContinuationProof:
    """Verify one exact latest full save in a fresh CPU process with no writes."""
    host = catalogue_owner.current(data_dir)
    if host is None or source.format != "checkpoint" or source.version is None:
        raise unavailable()
    with _guard:
        if host in _running:
            raise unavailable()
        _running.add(host)
    try:
        with retention_sources.recording(data_dir) as own:
            proof = _observe(data_dir, source, host, confirm_private, check_stop)
        # Sampled after the selected source is released, so the record is complete.
        proof = replace(proof, own_generations=own())
        if proof.own_generations.host is host:
            _remember(host, source, proof.own_generations.values)
        _issued.add(proof)
        return proof
    except LabError as error:
        # A child that never started says so: it discloses nothing saved, and nothing was checked.
        if error.code == "retention_continuation_not_started":
            raise
        raise unavailable() from error
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as error:
        raise unavailable() from error
    finally:
        with _guard:
            _running.discard(host)
