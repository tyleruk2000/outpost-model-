"""Commit and reopen exact full MiniLM saves without deserialising weights in the core."""

import hashlib
import os
import shutil
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from modellab import storage
from modellab.catalogue import runtime as catalogue_runtime
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.embeddings.corpus import MAX_JUDGEMENTS, MAX_PASSAGES, MAX_QUERIES, canonical
from modellab.embeddings.evaluation import MEASURED_SPLITS
from modellab.errors import LabError
from modellab.minilm_session_protocol import FrameError, decode_object
from modellab.training.minilm_input import (
    CHECKPOINT_LIMIT, FormatVersion, MiniLMIdentity, RunId, Sha256, SplitEvidence, recorded_evidence,
)
from modellab.training.runs import RunInfo, RunStore

_INDEX = "minilm-checkpoints.json"
_INDEX_LIMIT = 192 * 1024
_EVALUATION_LIMIT = 2 * 1024**2
_CHUNK = 1024**2
_publishing = set()
_FileSize = Annotated[int, Field(ge=1, le=CHECKPOINT_LIMIT)]


class _Exact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class FileReceipt(_Exact):
    """The bounded shape of each checked file's length and SHA-256."""

    size: _FileSize
    sha256: Sha256


class CheckpointReceipt(FileReceipt):
    """Exact full saved state, plus the evaluation measured and bound inside it."""

    identity: MiniLMIdentity
    evaluation_sha256: Sha256


class _Index(_Exact):
    version: FormatVersion
    run_id: RunId
    committed: list[CheckpointReceipt] = Field(max_length=121)
    pending: CheckpointReceipt | None


_QueryCount = Annotated[int, Field(ge=0, le=MAX_QUERIES)]
_PassageCount = Annotated[int, Field(ge=0, le=MAX_PASSAGES)]
_PairCount = Annotated[int, Field(ge=0, le=MAX_QUERIES * MAX_PASSAGES)]
_GradeCount = Annotated[int, Field(ge=0, le=MAX_JUDGEMENTS)]
_EncodingCount = Annotated[int, Field(ge=0, le=50_000 * MAX_PASSAGES)]


class _SuccessAtThree(_Exact):
    numerator: _QueryCount
    denominator: _QueryCount
    rate: Annotated[float, Field(ge=0, le=1)] | None


class _EvaluationQuery(_Exact):
    query_id: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,95}$")]
    query_version: Annotated[int, Field(ge=1, le=2**31 - 1)]
    inventory_sha256: Sha256
    inventory_count: _PassageCount
    judged_count: _PassageCount
    first_known_answer_rank: Annotated[int, Field(ge=1, le=MAX_PASSAGES)] | None


class _EvaluationEncoding(_Exact):
    unique_passages: _PassageCount
    queries: _QueryCount
    passage_stretches: _EncodingCount
    passage_omitted_utf16_units: _EncodingCount
    passage_unknown_pieces: _EncodingCount
    query_stretches: _EncodingCount
    query_omitted_utf16_units: _EncodingCount
    query_unknown_pieces: _EncodingCount
    invalid_passages: _PassageCount
    invalid_queries: _QueryCount


class _EvaluationSplit(_Exact):
    inventory_sha256: Sha256
    examined_queries: _QueryCount
    known_answer_queries: _QueryCount
    judged_pairs: _GradeCount
    candidate_pairs: _PairCount
    success_at_3: _SuccessAtThree
    encoding: _EvaluationEncoding
    queries: list[_EvaluationQuery] = Field(max_length=MAX_QUERIES)


class _CompactEvaluation(_Exact):
    version: FormatVersion
    step: Annotated[int, Field(ge=0, le=120)]
    recipe: dict
    splits: dict[Literal["train", "validation"], _EvaluationSplit]


@dataclass(frozen=True)
class ExactCheckpoint:
    """The committed receipt and local or placed version copied to an optional worker."""

    receipt: CheckpointReceipt
    version: tuple[int, ...]


def _problem() -> LabError:
    return LabError("minilm_checkpoint", "The exact saved MiniLM file or receipt could not be verified.",
                    "Reconnect its storage or restore the complete recorded checkpoint.", status=409)


def _changed() -> LabError:
    return LabError("minilm_checkpoint_changed", "The selected MiniLM checkpoint changed during this operation.",
                    "Choose the exact saved checkpoint again.", status=409)


def _version(stat) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read_index(folder: Folder) -> _Index:
    name = folder.path.name
    try:
        raw = _read_member(folder, _INDEX, _INDEX_LIMIT)
    except FileNotFoundError:
        return _Index(version=1, run_id=name, committed=[], pending=None)
    try:
        index = _Index.model_validate(decode_object(raw))
    except (FrameError, ValidationError):
        raise _problem() from None
    steps = [row.identity.step for row in index.committed]
    if (index.run_id != name or any(item.identity.run_id != name for item in index.committed)
            or steps != sorted(set(steps)) or (steps and steps[0] != 0)
            or (index.pending is not None and (
                index.pending.identity.run_id != name or index.pending.identity.step <= (steps[-1] if steps else -1)
            ))):
        raise _problem()
    return index


def _write_index(folder: Folder, index: _Index) -> None:
    raw = canonical(index.model_dump())
    if len(raw) > _INDEX_LIMIT:
        raise _problem()
    folder.write(_INDEX, raw, durable=True, strict=True)


def _read_member(folder: Folder, name: str, limit: int) -> bytes:
    receipt = CompletedFile.capture(folder, name)
    if not 0 < receipt.size <= limit:
        raise _problem()
    with folder.open(name, "rb") as file:
        receipt.check(os.fstat(file.fileno()))
        raw = file.read(limit + 1)
        receipt.check(os.fstat(file.fileno()))
        receipt.check(folder.lstat(name))
    if len(raw) != receipt.size:
        raise _problem()
    return raw


@contextmanager
def _folder(directory: Path):
    data_dir = directory.parent.parent
    with catalogue_runtime.reader_folder(data_dir, "runs", directory.name) as held:
        if held is not None:
            yield held
        else:
            with Folder.anchored(data_dir.resolve() / "runs" / directory.name) as folder:
                yield folder


def committed_steps(directory: Path, published_steps: list[int], *, opened: Folder | None = None) -> list[int]:
    """Use the same opened run as the managed physical inventory, when supplied."""
    with storage.transfer_lock, (nullcontext(opened) if opened is not None else _folder(directory)) as folder:
        visible = set(published_steps)
        return [item.identity.step for item in _read_index(folder).committed if item.identity.step in visible]


def latest_committed_step(directory: Path) -> int | None:
    """Read the latest committed marker even if its file has since gone missing."""
    with storage.transfer_lock, _folder(directory) as folder:
        saves = _read_index(folder).committed
    return saves[-1].identity.step if saves else None


def pending_checkpoint(directory: Path) -> CheckpointReceipt | None:
    """Indicate an interrupted publication without changing or opening its data."""
    with storage.transfer_lock, _folder(directory) as folder:
        return _read_index(folder).pending


def checkpoint_receipt(store: RunStore, run_id: str, expected: MiniLMIdentity) -> CheckpointReceipt:
    """Read the recorded revision for precisely one selected full checkpoint."""
    if expected.run_id != run_id:
        raise _problem()
    with storage.transfer_lock, _folder(store.root / run_id) as folder:
        for receipt in _read_index(folder).committed:
            if receipt.identity.step == expected.step:
                if receipt.identity != expected:
                    raise _problem()
                return receipt
    raise _problem()


def _stream(source, receipt, check_stop, consume=lambda _: None):
    digest = hashlib.sha256()
    left = receipt.size
    while left:
        check_stop()
        chunk = source.read(min(left, _CHUNK))
        if not chunk:
            raise _problem()
        left -= len(chunk)
        digest.update(chunk)
        consume(chunk)
    check_stop()
    if source.read(1) or digest.hexdigest() != receipt.sha256:
        raise _problem()


@contextmanager
def _create_file(path):
    with Folder.anchored(path.parent) as folder, folder.open(path.name, "xb", permissions=0o600) as target:
        identity = _version(os.fstat(target.fileno()))[:2]
        try:
            yield target
            target.flush()
            os.fsync(target.fileno())
            node = folder.lstat(path.name)
            if node is None or _version(node) != _version(os.fstat(target.fileno())):
                raise _problem()
        except BaseException:
            node = folder.lstat(path.name)
            if node is not None and _version(node)[:2] == identity:
                folder.unlink(path.name)
            raise


@contextmanager
def _pin_checkpoint(store, run, step):
    with store.open_step(run, step, full_checkpoint=True, require_settled=True) as entry:
        if entry.file is not None:
            yield entry.file
        else:
            with _folder(store.root / run.id) as run_folder, run_folder.folder("checkpoints") as folder:
                name = f"step_{step}.pt"
                with folder.open(name, "rb") as local:
                    before = _version(os.fstat(local.fileno()))
                    yield local
                    current = folder.lstat(name)
                    if current is None or _version(current) != before:
                        raise _changed()


def _ensure_run(store, run):
    current = store.get(run.id, measure=False, recover_placed=False)
    if (current.kind != "minilm" or current.config != run.config or current.created_at != run.created_at
            or current.archived != run.archived or current.total_steps != run.total_steps):
        raise _changed()
    return current


def ensure_checkpoint_space(stage_disk: Path, write_disk: Path, size: int = CHECKPOINT_LIMIT) -> None:
    """Reserve space for staging and final bytes while all preceding saves stay present."""
    try:
        same_volume = stage_disk.stat().st_dev == write_disk.stat().st_dev
        fit = shutil.disk_usage(stage_disk).free >= size * (2 if same_volume else 1)
        if fit and not same_volume:
            fit = shutil.disk_usage(write_disk).free >= size
    except OSError:
        raise _problem() from None
    if not fit:
        raise LabError("disk_full", "There is insufficient space for the complete MiniLM checkpoint.",
                       "Free space on the lab data and selected checkpoint locations.", status=507)


def read_artifact(root: Path, name: str, result: dict, limit: int) -> dict:
    """Read an optional process's fixed JSON file, bounded and matched to its receipt."""
    try:
        receipt = FileReceipt.model_validate(result)
        if receipt.size > limit:
            raise _problem()
        with Folder.anchored(root) as folder:
            raw = _read_member(folder, name, receipt.size)
        if len(raw) != receipt.size or hashlib.sha256(raw).hexdigest() != receipt.sha256:
            raise _problem()
        return decode_object(raw)
    except (OSError, ValidationError, FrameError):
        raise _problem() from None


@contextmanager
def _publication(directory):
    with storage.transfer_lock:
        if directory in _publishing:
            raise _problem()
        _publishing.add(directory)
    try:
        yield
    finally:
        with storage.transfer_lock:
            _publishing.discard(directory)


def recover_pending_checkpoint(store: RunStore, run: RunInfo,
                               check_stop: Callable[[], None] = lambda: None) -> None:
    """Clear only a pending intention and its positively identified uncommitted bytes."""
    directory = store.root / run.id
    with _publication(directory):
        with storage.transfer_lock, _folder(directory) as folder:
            check_stop()
            _ensure_run(store, run)
            index = _read_index(folder)
            receipt = index.pending
            if receipt is None:
                return
        store.require_local(run.id)
        step = receipt.identity.step
        version = None
        if store.raw_minilm_checkpoint_present(run.id, step):
            with _pin_checkpoint(store, run, step) as saved:
                version = _version(os.fstat(saved.fileno()))
                _stream(saved, receipt, check_stop)
                if version != _version(os.fstat(saved.fileno())):
                    raise _changed()
        with storage.transfer_lock, _folder(directory) as folder:
            check_stop()
            _ensure_run(store, run)
            if _read_index(folder) != index:
                raise _changed()
            if version is not None:
                store.discard_uncommitted_minilm_checkpoint(run, step, version)
            elif store.raw_minilm_checkpoint_present(run.id, step):
                raise _changed()
            _write_index(folder, index.model_copy(update={"pending": None}))


def publish_checkpoint(store: RunStore, run: RunInfo, root: Path, expected: MiniLMIdentity, result: dict,
                       check_stop: Callable[[], None] = lambda: None) -> tuple[CheckpointReceipt, dict]:
    """Publish a verified full checkpoint and commit its receipt before showing the new step."""
    with _publication(store.root / run.id):
        return _publish_checkpoint(store, run, root, expected, result, check_stop)


def validate_compact_evaluation(raw: dict, run: RunInfo, expected: MiniLMIdentity) -> None:
    """Check measured ranks, counts and scoring recipe against the admitted step and split evidence."""
    try:
        evaluation = _CompactEvaluation.model_validate(raw)
    except ValidationError:
        raise _problem() from None
    _, admitted = recorded_evidence(run.config)
    recipe = {
        "version": 1, "metric": "cosine", "width": 384, "top_k": 3, "tie_break": "passage_id",
        "inventory": "split_intersection", "tokeniser_sha256": expected.tokeniser_sha256,
        "reader_policy": "fp32-eager-rust-wordpiece-stretches-v1", "max_stretch_tokens": 256,
        "max_utf16_units": 50_000,
    }
    splits = {name: source for name, source in admitted.split_evidence.items() if name in MEASURED_SPLITS and source.families}
    if (admitted.identity_for(run.id, expected.step) != expected or evaluation.step != expected.step
            or canonical(evaluation.recipe) != canonical(recipe) or "train" not in splits
            or evaluation.splits.keys() != splits.keys()):
        raise _problem()
    seen = set()
    for name, source in splits.items():
        measured = evaluation.splits[name]
        if not _matches_evaluation_split(measured, source):
            raise _problem()
        ids = [row.query_id for row in measured.queries]
        if ids != sorted(set(ids)) or not seen.isdisjoint(ids):
            raise _problem()
        seen.update(ids)


def _matches_evaluation_split(measured: _EvaluationSplit, source: SplitEvidence) -> bool:
    queries = source.queries
    passages = source.passages if queries else 0
    encoding = measured.encoding
    if (measured.inventory_sha256 != source.inventory_sha256
            or measured.examined_queries != queries or len(measured.queries) != queries
            or encoding.queries != queries or encoding.unique_passages != passages
            or measured.candidate_pairs != queries * passages
            or not passages <= encoding.passage_stretches <= 50_000 * passages
            or not queries <= encoding.query_stretches <= 50_000 * queries
            or encoding.query_omitted_utf16_units or encoding.passage_omitted_utf16_units
            or encoding.query_unknown_pieces > 50_000 * queries or encoding.passage_unknown_pieces > 50_000 * passages
            or encoding.invalid_queries > queries or encoding.invalid_passages > passages):
        return False
    judged = hits = ranked = 0
    for row in measured.queries:
        if (row.inventory_sha256 != source.inventory_sha256 or row.inventory_count != passages
                or row.judged_count > passages):
            return False
        judged += row.judged_count
        rank = row.first_known_answer_rank
        if rank is not None:
            if rank > passages or row.judged_count == 0:
                return False
            ranked += 1
            hits += rank <= 3
    known = measured.known_answer_queries
    expected_rate = _SuccessAtThree(numerator=hits, denominator=known, rate=hits / known if known else None)
    return (measured.judged_pairs == judged <= source.judgements and ranked <= known <= min(judged, queries)
            and measured.success_at_3 == expected_rate)


def _publish_checkpoint(store, run, root, expected, result, check_stop):
    stage = "write-checkpoint.safetensors"
    step = expected.step
    try:
        if type(result) is not dict or result.keys() != {"checkpoint"}:
            raise _problem()
        receipt = CheckpointReceipt.model_validate(result["checkpoint"])
        if receipt.identity != expected or run.id != expected.run_id:
            raise _problem()
        with Folder.anchored(root) as folder:
            source = CompletedFile.capture(folder, stage)
            evaluation_raw = _read_member(folder, "evaluation.json", _EVALUATION_LIMIT)
        if (source.size != receipt.size or source.sha256(_CHUNK, lambda _: check_stop()) != receipt.sha256
                or hashlib.sha256(evaluation_raw).hexdigest() != receipt.evaluation_sha256):
            raise _problem()
        evaluation = decode_object(evaluation_raw)
        validate_compact_evaluation(evaluation, run, expected)

        with storage.transfer_lock, _folder(store.root / run.id) as folder:
            check_stop()
            _ensure_run(store, run)
            index = _read_index(folder)
            if (index.pending is not None or step <= (index.committed[-1].identity.step if index.committed else -1)
                    or (not index.committed and step != 0) or store.raw_minilm_checkpoint_present(run.id, step)):
                raise _problem()
            pending = index.model_copy(update={"pending": receipt})
            _write_index(folder, pending)

        def write(target):
            with source.open() as handle:
                os.fchmod(target.fileno(), 0o600)
                _stream(handle, receipt, check_stop, target.write)

        store.save_step(run.id, "checkpoints", step, write, exclusive=True)
        # Verify the published path as well as the input to its writer. This also
        # catches a same-size file swapped in between publication and the receipt.
        with _pin_checkpoint(store, run, step) as published:
            version = _version(os.fstat(published.fileno()))
            _stream(published, receipt, check_stop)
            if _version(os.fstat(published.fileno())) != version:
                raise _changed()
        with storage.transfer_lock, _folder(store.root / run.id) as folder:
            check_stop()
            _ensure_run(store, run)
            if _read_index(folder) != pending:
                raise _changed()
            with _pin_checkpoint(store, run, step) as published:
                if _version(os.fstat(published.fileno())) != version:
                    raise _changed()
            _write_index(folder, index.model_copy(update={"committed": [*index.committed, receipt]}))
        return receipt, evaluation
    except InterruptedError:
        raise
    except (OSError, ValidationError, FrameError):
        raise _problem() from None


def stage_checkpoint(store: RunStore, run: RunInfo, step: int, destination: Path, expected: MiniLMIdentity,
                     check_stop: Callable[[], None] = lambda: None) -> ExactCheckpoint:
    """Copy from the pinned stored step to the child's checked private filename."""
    if step != expected.step:
        raise _problem()
    try:
        receipt = checkpoint_receipt(store, run.id, expected)
        if shutil.disk_usage(destination.parent).free < receipt.size:
            raise LabError("disk_full", "There is insufficient local space to open this MiniLM checkpoint.",
                           "Free space in the lab data folder and try again.", status=507)
        with _pin_checkpoint(store, run, step) as source:
            before = _version(os.fstat(source.fileno()))
            if before[2] != receipt.size:
                raise _changed()
            with _create_file(destination) as target:
                _stream(source, receipt, check_stop, target.write)
                if _version(os.fstat(source.fileno())) != before:
                    raise _changed()
        stamp = ExactCheckpoint(receipt, before)
        recheck_checkpoint(store, run, stamp)
        return stamp
    except InterruptedError:
        raise
    except OSError:
        raise _problem() from None


def recheck_checkpoint(store: RunStore, run: RunInfo, stamp: ExactCheckpoint) -> None:
    """Refuse an exact-step result if the run or stored step changed in flight."""
    expected = stamp.receipt.identity
    with storage.transfer_lock:
        current = _ensure_run(store, run)
        if checkpoint_receipt(store, run.id, expected) != stamp.receipt:
            raise _changed()
        try:
            with _pin_checkpoint(store, current, expected.step) as source:
                if _version(os.fstat(source.fileno())) != stamp.version:
                    raise _changed()
        except FileNotFoundError:
            raise _changed() from None
