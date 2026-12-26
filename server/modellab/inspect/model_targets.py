"""Actual prepared text, token windows and saved-state GPT batch inputs."""

import hashlib
import json
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field

from modellab.datasets import encoded, input_evidence, linked, records, store as datasets
from modellab.datasets.shards import EpochOrder, TokenSource
from modellab.errors import LabError
from modellab.inspect.checkpoint_inputs import Sampling, SavedInputSource, Split, TrainingInputs
from modellab.inspect.model_debugger_frames import VerifiedBatch
from modellab.inspect.model_debugger_protocol import failure as capture_failure
from modellab.inspect.model_target_text import (
    MAX_CHARS,
    Origin,
    PreparedText,
    RetainedText,
    admit_dataset,
    budget,
    read_prepared,
    retained_original,
    unavailable,
)
from modellab.locations import reserve_locations
from modellab.tokenisers.base import TokeniserType
from modellab.tokenisers.bpe import BPETokeniser
from modellab.training.loop import batch_starts, get_batch

MAX_COLUMNS = 24
MAX_ROWS = 4
MAX_CATALOGUE_BYTES = 4 * 1024**2
MAX_IDS = 8 * 1024**2
MAX_SHARD_BYTES = 32 * 1024**2
MAX_RANDOM_STARTS = 65_536
MAX_EPOCH_SEQUENCES = 1_048_576
Mode = Literal["excerpt", "stream_window", "next_batch"]
BatchReason = Literal["weights_only", "no_scheduled_update", "invalid_batch_state", "invalid_sampling"]
Shape = tuple[int, int]


class _Selection(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class ExcerptRequest(_Selection):
    mode: Literal["excerpt"]
    split: Split
    start: int = Field(default=0, ge=0, le=16 * 1024**2)
    count: int = Field(default=96, ge=1, le=MAX_CHARS)
    width: int = Field(default=12, ge=1, le=MAX_COLUMNS)


class WindowRequest(_Selection):
    mode: Literal["stream_window"]
    split: Split
    start: int = Field(default=0, ge=0, le=MAX_IDS)
    width: int = Field(default=12, ge=1, le=MAX_COLUMNS)


class BatchRequest(_Selection):
    mode: Literal["next_batch"]
    split: Literal["train"]
    row: int = Field(default=0, ge=0, lt=MAX_RANDOM_STARTS)
    column: int = Field(default=0, ge=0, lt=1024)


Selection = ExcerptRequest | WindowRequest | BatchRequest


@dataclass(frozen=True)
class DatasetIdentity:
    id: str
    current_fingerprint: str | None
    recorded_fingerprint: str
    current_text_sha256: str
    recorded_text_sha256: str
    split_text_match: bool
    stream_ids_sha256: str | None


@dataclass(frozen=True)
class VocabularyIdentity:
    id: str
    type: TokeniserType
    sha256: str


@dataclass(frozen=True)
class Piece:
    id: int
    text: str
    kind: Literal["piece", "unknown", "partial_utf8"]
    bytes_hex: str | None


@dataclass(frozen=True)
class Row:
    batch_row: int | None
    stream_start: int | None
    column: int
    ids: tuple[int, ...]
    inputs: tuple[int, ...]
    targets: tuple[int, ...]
    pieces: tuple[Piece, ...]
    decoded_text: str


@dataclass(frozen=True)
class Mask:
    enabled: bool
    input_positions: int
    positions: tuple[int, ...]
    visible_counts: tuple[int, ...]
    cells: tuple[tuple[bool, ...], ...]


@dataclass(frozen=True)
class Excerpt:
    kind: Literal["prepared"]
    start: int
    end: int
    split_chars: int
    text: str
    origins: tuple[Origin, ...]
    original: RetainedText | None
    encoded_tokens: int


@dataclass(frozen=True)
class NextBatch:
    status: Literal["not_requested", "unavailable", "reproduced"]
    update: int | None = None
    sampling: Sampling | None = None
    epoch: int | None = None
    reason: BatchReason | None = None


@dataclass(frozen=True)
class TargetObservation:
    source: SavedInputSource
    mode: Mode
    split: Split
    tokeniser: VocabularyIdentity
    dataset: DatasetIdentity | None
    saved_shape: Shape
    shown_shape: Shape
    stream_tokens: int | None
    rows: tuple[Row, ...]
    mask: Mask
    excerpt: Excerpt | None
    next_batch: NextBatch


def _range_error():
    return LabError("target_window_out_of_range", "The requested position is outside the saved data.",
                    "Choose a starting position inside the available range.", status=422)


def _require_private():
    return LabError("private_training_data", "This inspection uses private dataset text.",
                    "Confirm that you want to view this run's private training data.", status=403)


def _check_privacy(info, inputs, split, confirmed, current_confirmed, *, measured_sha256=None):
    if type(info.private) is not bool or type(info.format_version) is not int:
        raise unavailable()
    if info.private:
        expected = inputs.split(split).text_sha256
        splits = info.splits if isinstance(info.splits, dict) else {}
        declared = splits.get(records.FILE_SPLITS[split])
        same = (inputs.dataset_private and info.format_version >= 2
                and info.fingerprint == inputs.dataset_fingerprint
                and isinstance(declared, dict) and declared.get("text_sha256") == expected
                and (measured_sha256 is None or measured_sha256 == expected))
        if same and not confirmed:
            raise _require_private()
        if not same and not current_confirmed:
            raise LabError("private_target_dataset", "The current dataset has private text.",
                           "Confirm reading the current private dataset for this inspection.", status=403)


def _admit(info, inputs, split, confirmed, current_confirmed):
    _check_privacy(info, inputs, split, confirmed, current_confirmed)
    try:
        admit_dataset(info, split)
    except (TypeError, ValueError, KeyError, AttributeError) as error:
        raise unavailable() from error


def _recheck_dataset(data_dir, info, inputs, split, prepared, confirmed, current_confirmed):
    latest = datasets.read_dataset(data_dir, inputs.dataset_id, max_metadata_bytes=MAX_CATALOGUE_BYTES)
    _check_privacy(latest, inputs, split, confirmed, current_confirmed, measured_sha256=prepared.sha256)
    if info != latest:
        raise LabError("target_dataset_changed", "The dataset changed during the read.",
                       "Start the inspection again to use the current saved data.", status=409)


def _dataset_identity(inputs: TrainingInputs, info, prepared: PreparedText, split: Split, *, verified: bool):
    expected = inputs.split(split)
    return DatasetIdentity(info.id, info.fingerprint, inputs.dataset_fingerprint, prepared.sha256,
                           expected.text_sha256, prepared.sha256 == expected.text_sha256,
                           expected.ids_sha256 if verified else None)


def _visible_mask(enabled: bool, positions: int, column: int, width: int) -> Mask:
    shown = tuple(range(column, column + width))
    return Mask(enabled, positions, shown, tuple(query + 1 if enabled else positions for query in shown),
                tuple(tuple(not enabled or key <= query for key in shown) for query in shown))


def _piece(tokeniser, token: int) -> Piece:
    text = tokeniser.token_text(token)
    if isinstance(tokeniser, BPETokeniser):
        raw = tokeniser._token_bytes(token)
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            return Piece(token, text, "partial_utf8", raw.hex(" "))
        return Piece(token, text, "piece", raw.hex(" "))
    return Piece(token, text, "unknown" if token == tokeniser.unknown_id else "piece", None)


def _rows(source: TokenSource, starts: torch.Tensor, width: int, inputs: TrainingInputs, *,
          shown_starts: bool, row: int | None = None, column: int = 0) -> tuple[Row, ...]:
    if width == 0 or len(starts) == 0:
        return ()
    # The native loader accepts explicit starts. The shown slice of a real
    # batch row has the same shifted targets, including the last displayed one.
    x, y = get_batch(source, len(starts), width, torch.Generator(), starts + column)
    tokeniser = inputs.tokeniser.tokeniser
    result = []
    for index, (start, x_row, y_row) in enumerate(zip(starts.tolist(), x.tolist(), y.tolist(), strict=True)):
        ids = (*x_row, y_row[-1])
        result.append(Row(None if row is None else row + index, start if shown_starts else None, column,
                          ids, tuple(x_row), tuple(y_row), tuple(_piece(tokeniser, token) for token in ids),
                          tokeniser.decode(list(ids))))
    return tuple(result)


def _result(inputs: TrainingInputs, selection: Selection, *, dataset=None, stream_tokens=None, rows=(),
            width=0, column=0, excerpt=None, next_batch=NextBatch("not_requested")) -> TargetObservation:
    tokeniser, batch = inputs.tokeniser, inputs.batch
    context = batch.block_size if isinstance(selection, BatchRequest) else width
    return TargetObservation(inputs.source, selection.mode, selection.split,
                             VocabularyIdentity(tokeniser.id, tokeniser.tokeniser.type, tokeniser.sha256),
                             dataset, (batch.batch_size, batch.block_size), (len(rows), width), stream_tokens, rows,
                             _visible_mask(batch.use_causal_mask, context, column, width), excerpt, next_batch)


def _excerpt(data_dir, inputs, selection, info, prepared):
    if selection.start > prepared.chars:
        raise _range_error()
    if len(prepared.text.encode("utf-8")) > 4 * MAX_CHARS:
        raise budget("The selected excerpt exceeds the 1,024-byte encoding limit.")
    tokeniser = inputs.tokeniser.tokeniser
    ids = tokeniser.encode(prepared.text)
    width = min(selection.width, inputs.batch.block_size, max(0, len(ids) - 1))
    source = TokenSource.from_ids(ids, tokeniser.vocab_size)
    rows = _rows(source, torch.tensor([0], dtype=torch.int64), width, inputs, shown_starts=False)
    excerpt = Excerpt("prepared", selection.start, selection.start + len(prepared.text), prepared.chars, prepared.text,
                      prepared.origins, retained_original(data_dir, info, prepared), len(ids))
    return _result(inputs, selection, dataset=_dataset_identity(inputs, info, prepared, selection.split, verified=False),
                   rows=rows, width=width, excerpt=excerpt)


def _batch_generator(inputs: TrainingInputs):
    raw = inputs.batch_rng
    if not raw:
        return None
    try:
        # PyTorch validates the native format. Both the incoming buffer and the
        # resulting generator belong to this request only.
        return torch.Generator(device="cpu").set_state(torch.frombuffer(bytearray(raw), dtype=torch.uint8))
    except (ValueError, RuntimeError):
        return None


def _next_plan(inputs, selection):
    batch = inputs.batch
    if inputs.source.format == "snapshot":
        return NextBatch("unavailable", reason="weights_only"), None
    if inputs.source.step >= batch.steps:
        return NextBatch("unavailable", reason="no_scheduled_update"), None
    if selection.row >= batch.batch_size or selection.column >= batch.block_size:
        raise _range_error()
    if batch.batch_size > MAX_RANDOM_STARTS:
        raise budget("The saved batch has more than 65,536 rows to sample.")
    if batch.sampling == "epochs" and (inputs.train.tokens - batch.block_size) // batch.block_size > MAX_EPOCH_SEQUENCES:
        raise budget("The saved pass has more than 1,048,576 windows to shuffle.")
    generator = _batch_generator(inputs)
    if generator is None:
        return NextBatch("unavailable", reason="invalid_batch_state"), None
    return NextBatch("reproduced", inputs.source.step + 1, batch.sampling), generator


@contextmanager
def _verified_source(data_dir, inputs, split, info, prepared, *, check_stop=lambda: None, pin_versions=None):
    expected = inputs.split(split)
    if (prepared.sha256 != expected.text_sha256
            or (info.format_version >= 2 and info.fingerprint != inputs.dataset_fingerprint)):
        raise input_evidence.mismatch("The current dataset differs from the run's recorded inputs.")
    pin = {} if pin_versions is None else {"pin_versions": pin_versions}
    reader = encoded.open_saved_split(data_dir, info, inputs.tokeniser, split, location_id=inputs.location_id,
                                      expected={"tokens": expected.tokens}, checked_text=prepared, check_stop=check_stop,
                                      **pin)
    try:
        digest = input_evidence.token_id_sha256(reader.verified_chunks(encoded.SPLIT_NAMES[split], input_evidence.CHUNK_IDS,
                                                                       check_stop),
                                                split_name=encoded.SPLIT_NAMES[split],
                                                vocab_size=inputs.tokeniser.tokeniser.vocab_size)
        if len(reader) != expected.tokens or digest != expected.ids_sha256:
            raise input_evidence.mismatch("The opened IDs differ from the run's recorded split.")
        yield reader
    finally:
        reader.close()


def _next_starts(batch, stream_tokens, next_batch, generator):
    if batch.sampling == "epochs":
        order = EpochOrder(stream_tokens, batch.block_size, batch.batch_size, batch.seed)
        update = next_batch.update
        return order.starts(update), NextBatch("reproduced", update, batch.sampling, order.epoch(update))
    return batch_starts(stream_tokens, batch.batch_size, batch.block_size, generator), next_batch


def _stream_result(inputs, selection, reader, dataset, next_batch, generator):
    batch = inputs.batch
    if isinstance(selection, WindowRequest):
        if selection.start > max(len(reader) - 1, 0):
            raise _range_error()
        width = max(0, min(selection.width, batch.block_size, len(reader) - selection.start - 1))
        rows = _rows(reader, torch.tensor([selection.start], dtype=torch.int64), width, inputs, shown_starts=True)
        return _result(inputs, selection, dataset=dataset, stream_tokens=len(reader), width=width, rows=rows)

    if len(reader) <= batch.block_size:
        return _result(inputs, selection, dataset=dataset, stream_tokens=len(reader),
                       next_batch=NextBatch("unavailable", reason="invalid_sampling"))
    try:
        starts, next_batch = _next_starts(batch, len(reader), next_batch, generator)
    except (RuntimeError, ValueError, OverflowError):
        return _result(inputs, selection, dataset=dataset, stream_tokens=len(reader),
                       next_batch=NextBatch("unavailable", reason="invalid_sampling"))

    width = min(MAX_COLUMNS, batch.block_size - selection.column)
    selected = starts[selection.row:selection.row + MAX_ROWS]
    rows = _rows(reader, selected, width, inputs, shown_starts=True, row=selection.row, column=selection.column)
    return _result(inputs, selection, dataset=dataset, stream_tokens=len(reader), width=width, column=selection.column,
                   rows=rows, next_batch=next_batch)


def _check_stream_budget(inputs: TrainingInputs, split: Split) -> None:
    count = inputs.split(split).tokens
    bytes_per_id = 2 if inputs.tokeniser.tokeniser.vocab_size <= 2**16 else 4
    if count > MAX_IDS or count * bytes_per_id > MAX_SHARD_BYTES:
        raise budget("The recorded token split exceeds the 8,388,608-ID or 32 MiB limit.")


def inspect_targets(data_dir: Path, inputs: TrainingInputs, selection: Selection, *,
                    confirm_private: bool, confirm_current_private: bool = False) -> TargetObservation:
    """Read a checked split without changing retained data or training state."""
    if inputs.dataset_private and not confirm_private:
        raise _require_private()
    next_batch, generator = NextBatch("not_requested"), None
    if isinstance(selection, BatchRequest):
        next_batch, generator = _next_plan(inputs, selection)
        if generator is None:
            return _result(inputs, selection, next_batch=next_batch)
    split = selection.split
    if not isinstance(selection, ExcerptRequest):
        _check_stream_budget(inputs, split)
    def admit(info):
        _admit(info, inputs, split, confirm_private, confirm_current_private)

    with datasets.using_dataset(data_dir, inputs.dataset_id, admit=admit,
                                max_metadata_bytes=MAX_CATALOGUE_BYTES, verify_linked=False) as info:
        is_excerpt = isinstance(selection, ExcerptRequest)
        start, count = (selection.start, selection.count) if is_excerpt else (0, 0)
        prepared = read_prepared(data_dir, info, split, start=start, count=count)
        _recheck_dataset(data_dir, info, inputs, split, prepared, confirm_private, confirm_current_private)
        linked.check_originals(data_dir, info)
        if is_excerpt:
            result = _excerpt(data_dir, inputs, selection, info, prepared)
        else:
            with reserve_locations(data_dir, inputs.location_id):
                with _verified_source(data_dir, inputs, split, info, prepared) as reader:
                    dataset = _dataset_identity(inputs, info, prepared, split, verified=True)
                    result = _stream_result(inputs, selection, reader, dataset, next_batch, generator)
        _recheck_dataset(data_dir, info, inputs, split, prepared, confirm_private, confirm_current_private)
        return result


def _capture_dataset_claim(data_dir, info, confirm_private, *, exact_dataset=False):
    def digest(item):
        return hashlib.sha256(json.dumps(asdict(item), sort_keys=True).encode()).digest()

    expected, dataset_id, private = digest(info), info.id, info.private

    def check() -> None:
        current = datasets.read_dataset(data_dir, dataset_id, max_metadata_bytes=MAX_CATALOGUE_BYTES)
        if exact_dataset and current.private is not private:
            raise input_evidence.mismatch("The current dataset privacy differs from the recorded inputs.")
        if current.private is not False and (not private or not confirm_private):
            raise _require_private()
        if digest(current) != expected:
            raise LabError("target_dataset_changed", "The dataset changed during the capture.",
                           "Choose a save whose original training data are still available.", status=409)
        linked.check_originals(data_dir, current)

    return check


@contextmanager
def open_verified_input(data_dir: Path, inputs: TrainingInputs, split: Split, *,
                        confirm_private: bool, check_stop: Callable[[], None], exact_dataset: bool = False):
    """Open the recorded immutable IDs and a recheck of the evidence read around them."""
    if inputs.dataset_private and not confirm_private:
        raise _require_private()
    _check_stream_budget(inputs, split)

    def admit(info):
        if exact_dataset:
            if info.private is not inputs.dataset_private:
                raise input_evidence.mismatch("The current dataset privacy differs from the recorded inputs.")
            if type(info.format_version) is not int or info.format_version < 2 or not info.fingerprint:
                raise LabError("saved_input_fingerprint_unavailable", "The dataset catalogue has no comparable fingerprint.",
                               "Choose a save whose original prepared dataset can still be verified.", status=409)
            if info.fingerprint != inputs.dataset_fingerprint:
                raise input_evidence.mismatch("The current dataset fingerprint differs from the recorded inputs.")
        _admit(info, inputs, split, confirm_private, False)

    check_stop()
    with datasets.using_dataset(data_dir, inputs.dataset_id, admit=admit,
                                max_metadata_bytes=MAX_CATALOGUE_BYTES, verify_linked=False) as info:
        checks = [_capture_dataset_claim(data_dir, info, confirm_private, exact_dataset=exact_dataset)]

        def check_claim() -> None:
            for check in checks:
                check_stop()
                check()

        prepared = read_prepared(data_dir, info, split, check_stop=check_stop, pin_versions=checks)
        _recheck_dataset(data_dir, info, inputs, split, prepared, confirm_private, False)
        check_stop()
        linked.check_originals(data_dir, info)
        with reserve_locations(data_dir, inputs.location_id):
            with _verified_source(data_dir, inputs, split, info, prepared, check_stop=check_stop, pin_versions=checks) as reader:
                check_stop()
                yield reader, check_claim
        _recheck_dataset(data_dir, info, inputs, split, prepared, confirm_private, False)
        check_stop()


def verified_capture_batch(data_dir: Path, inputs: TrainingInputs, *, confirm_private: bool,
                           check_stop: Callable[[], None]) -> tuple[VerifiedBatch, Callable[[], None]]:
    """Admit one complete native batch from the same verified immutable token bytes."""
    if inputs.dataset_private and not confirm_private:
        raise _require_private()
    split = "train"
    batch = inputs.batch
    next_batch, generator = _next_plan(inputs, BatchRequest(mode="next_batch", split=split))
    if generator is None:
        raise capture_failure("debugger_batch_state_unavailable")
    with open_verified_input(data_dir, inputs, split, confirm_private=confirm_private, check_stop=check_stop) as (reader, check_claim):
        if len(reader) <= batch.block_size:
            raise capture_failure("debugger_batch_mismatch")
        try:
            starts, next_batch = _next_starts(batch, len(reader), next_batch, generator)
            x, y = get_batch(reader, batch.batch_size, batch.block_size, generator, starts)
        except (RuntimeError, ValueError, OverflowError) as error:
            raise capture_failure("debugger_batch_mismatch") from error
        result = VerifiedBatch(
            sampling=batch.sampling, epoch=next_batch.epoch, stream_tokens=len(reader),
            ids_sha256=inputs.train.ids_sha256, starts=tuple(starts.tolist()),
            inputs=tuple(map(tuple, x.tolist())), targets=tuple(map(tuple, y.tolist())),
        )
    return result, check_claim


def verified_chosen_batch(data_dir: Path, inputs: TrainingInputs, chosen, *, confirm_private: bool,
                          check_stop: Callable[[], None]) -> tuple[VerifiedBatch, Callable[[], None]]:
    """Derive a deliberate one-row experiment from the same recorded training split."""
    if inputs.source.format != "checkpoint" or inputs.source.step >= inputs.batch.steps:
        raise capture_failure("debugger_no_scheduled_update")
    if chosen.width > inputs.batch.block_size:
        raise capture_failure("debugger_batch_mismatch")
    with open_verified_input(data_dir, inputs, "train", confirm_private=confirm_private, check_stop=check_stop) as (reader, check_claim):
        if chosen.start + chosen.width >= len(reader):
            raise capture_failure("debugger_batch_mismatch")
        starts = torch.tensor([chosen.start], dtype=torch.int64)
        x, y = get_batch(reader, 1, chosen.width, torch.Generator(device="cpu"), starts)
        result = VerifiedBatch(sampling=inputs.batch.sampling, epoch=None,
                               stream_tokens=len(reader), ids_sha256=inputs.train.ids_sha256, starts=(chosen.start,),
                               inputs=tuple(map(tuple, x.tolist())), targets=tuple(map(tuple, y.tolist())))
    return result, check_claim
