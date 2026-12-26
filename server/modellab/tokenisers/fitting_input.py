"""Record and recheck the actual prepared text supplied to a saved tokeniser."""

import hashlib
import io
import json
import os
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Literal
from unicodedata import unidata_version

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from modellab.canonical import canonical_ascii, digest_ascii
from modellab.datasets import builds, export_read, extract, linked, records
from modellab.datasets import store as datasets
from modellab.errors import LabError
from modellab.tokenisers import word
from modellab.tokenisers.base import TokeniserType

MAX_DATASET_METADATA = 4 * 1024**2
MAX_RECORD_BYTES = 4 * 1024
MAX_LOGICAL_BYTES = 200_000_004
MAX_PHYSICAL_BYTES = 256 * 1024**2
MAX_FILES = 128
CHUNK_CHARS = 32_768

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
SavedId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{12}$")]
NonNegative = Annotated[int, Field(ge=0)]
VersionOne = Annotated[int, Field(ge=1, le=1)]
SOURCE_IDENTITY_FIELDS = (
    "type", "label", "path", "location_id", "relative_path", "url", "public_id",
    "hub_id", "revision", "config", "split", "receipt_id", "imported_from",
)


class Exact(BaseModel):
    """Saved identity fields use the declared types without coercion."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Prefix(Exact):
    """The logical UTF-8 identity and code-point interval supplied to a fitter."""

    start: Annotated[int, Field(ge=0, le=0)]
    end: NonNegative
    utf8_bytes: NonNegative
    sha256: Digest


class WordBoundary(Exact):
    """One extra code point can decide whether the last word completes inside the cap."""

    scan_end: NonNegative
    scan_sha256: Digest
    last_complete_piece_end: NonNegative


class Origins(Exact):
    """Identity of the ordered prepared document extents, when available."""

    status: Literal["identified", "unavailable"]
    source_count: NonNegative | None = None
    document_count: NonNegative | None = None
    sha256: Digest | None = None


class Configuration(Exact):
    """The existing native fit policy and its effective settings."""

    max_code_points: Annotated[int, Field(ge=1, le=50_000_000)] | None
    vocab_size: Annotated[int, Field(ge=2, le=8192)] | None
    unicode_version: str | None
    max_piece_bytes: NonNegative | None


class Catalogue(Exact):
    """The catalogue's recorded description, separate from measured text identity."""

    format_version: NonNegative
    fingerprint: Digest | None
    train_sha256: Digest | None


class FittingInput(Exact):
    """Version 1 binds identity, scope, settings, and saved native rules without storing text."""

    version: VersionOne
    dataset_id: SavedId
    private: bool
    split: Literal["train"]
    tokeniser_sha256: Digest
    algorithm: TokeniserType
    algorithm_version: VersionOne
    config: Configuration
    prefix: Prefix
    coverage: Literal["full_split", "capped_prefix"]
    word_boundary: WordBoundary | None
    origins: Origins
    catalogue: Catalogue


# Fitting records were first hashed with every character past ASCII escaped and with
# NaN and infinity written out, not refused (a dataset imported from an export keeps the
# export's source fields as read); their stored digests keep that form.
def _canonical(value) -> bytes:
    return canonical_ascii(value, allow_nan=True)


def _digest(value) -> str:
    return digest_ascii(value, allow_nan=True)


def _unavailable() -> LabError:
    return LabError("fit_source_unavailable", "The fitting source could not be read safely.",
                    "Restore the saved training text and try the check again.", 409)


def _limit() -> LabError:
    return LabError("fit_read_limit", "The fitting source exceeds the verification limits.",
                    "The saved fitting record still describes the original fit.", 413)


@dataclass
class ReadBudget:
    """Accumulate physical costs before opening further data into an isolated scan."""

    files: int = 0
    physical_bytes: int = 0

    def account(self, size: int) -> None:
        """Count one descriptor and refuse its declared physical bytes past the budget."""
        self.files += 1
        self.physical_bytes += size
        if self.files > MAX_FILES or self.physical_bytes > MAX_PHYSICAL_BYTES:
            raise _limit()


@dataclass
class SourceVersions:
    """Small identities for the prepared descriptors or pinned originals the fit actually touched."""

    directories: dict[str, list[int]] = field(default_factory=dict)
    files: list[tuple[str, str, list[int]]] = field(default_factory=list)
    originals: list[tuple[int, int]] = field(default_factory=list)

    def recheck(self, data_dir, dataset) -> None:
        """Confirm that the current filenames still identify the descriptors used in the scan."""
        if self.directories:
            directory = datasets.datasets_dir(data_dir) / dataset.id
            with datasets.open_dataset_folder(directory) as folder:
                self._verify_folder(folder, "dataset")
                if "data" in self.directories:
                    with folder.folder(records.DATA_FOLDER) as data:
                        self._verify_folder(data, "data")
        for index, number in self.originals:
            source = dataset.sources[index]
            with linked.original(data_dir, source, source["documents"][number]):
                pass

    def _verify_folder(self, folder, kind) -> None:
        if _directory_identity(folder) != self.directories[kind]:
            raise _unavailable()
        for layer, leaf, identity in self.files:
            if layer == kind:
                _check_version(folder.lstat(leaf), identity)


def _directory_identity(folder):
    node = folder.stat()
    return [node.st_dev, node.st_ino]


def _check_version(node, expected) -> None:
    if node is None or linked.version(node) != expected:
        raise _unavailable()


@contextmanager
def _guard_file(folder, layer, leaf, stream, budget, versions):
    before = linked.version(os.fstat(stream.fileno()))
    if budget is not None:
        budget.account(before[2])
    versions.files.append((layer, leaf, before))
    try:
        yield
    finally:
        _check_version(os.fstat(stream.fileno()), before)
        _check_version(folder.lstat(leaf), before)


def _linked_pieces(data_dir, dataset, budget, versions):
    index = 0
    for source_index, source in enumerate(dataset.sources):
        for number, document in enumerate(source["documents"]):
            if index:
                yield records.SEPARATOR, ("separator",), 0
            cut = document["chars"] - int(document["chars"] * datasets.VALIDATION_FRACTION)
            origin = ("document", source_index, index, document["path"])
            with linked.original(data_dir, source, document) as stream:
                if budget is not None:
                    budget.account(os.fstat(stream.fileno()).st_size)
                versions.originals.append((source_index, number))
                try:
                    position = 0
                    for block in extract.decode_stream(stream, block_bytes=CHUNK_CHARS, size=document["version"][2]):
                        remaining = cut - position
                        if remaining <= 0:
                            break
                        part = block[:remaining]
                        yield part, origin, position
                        position += len(part)
                    if position != cut:
                        raise _unavailable()
                finally:
                    _check_version(os.fstat(stream.fileno()), document["version"])
                    # Check the current name too, including when a prefix closes this generator.
                    with linked.original(data_dir, source, document):
                        pass
            index += 1


def _pieces(data_dir, dataset, budget, versions):
    # The native fitter's direct linked path uses the originals for uncleaned text.
    if linked.direct_source(data_dir, dataset, "train", dataset.train_chars) is not None:
        yield from _linked_pieces(data_dir, dataset, budget, versions)
        return
    source = datasets.split_source(data_dir, dataset, "train", stored=True)
    directory = Path(source["directory"])
    with datasets.open_dataset_folder(directory) as folder:
        versions.directories["dataset"] = _directory_identity(folder)
        if source["files"] is None:
            with folder.open("train.txt", "rb") as raw, _guard_file(folder, "dataset", "train.txt", raw, budget, versions):
                # Detach the wrapper before the descriptor check in _guard_file.
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                try:
                    while piece := text.read(CHUNK_CHARS):
                        yield piece, None, 0
                finally:
                    text.detach()
            return
        if not source["files"]:
            return
        previous = None
        with folder.folder(records.DATA_FOLDER) as files:
            versions.directories["data"] = _directory_identity(files)
            def guard(index, stream):
                leaf = Path(source["files"][index]["path"]).name
                return _guard_file(files, "data", leaf, stream, budget, versions)

            with closing(export_read.record_groups(
                files, source["files"], "train", {"file": 0, "group": 0},
                batch_rows=1, guard=guard, with_source=True,
            )) as groups:
                for rows, _ in groups:
                    for row in rows:
                        index = row["doc_index"]
                        if previous is not None and index != previous:
                            yield records.SEPARATOR, ("separator",), 0
                        previous = index
                        synthetic = dataset.converted is not None and row["doc"] == "train.txt" and index == row["source"] == 0
                        origin = None if synthetic else ("document", row["source"], index, row["doc"])
                        yield row["text"], origin, row["position"]


class OriginDigest:
    """Hash coalesced document spans and join separators independently of row splitting."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.sha = hashlib.sha256(b"modellab-fit-origins-v1\0")
        self.extent = None
        self.documents = 0
        self.known = dataset.format_version >= 2
        self.last_document = None
        self.document_identity = None
        self.source_identities = {}

    def flush(self) -> None:
        """Commit the current coalesced extent to the digest and release it."""
        if self.extent is not None:
            packed = _canonical(self.extent)
            self.sha.update(len(packed).to_bytes(4, "big"))
            self.sha.update(packed)
            self.extent = None

    def add(self, origin, start: int, position: int, size: int) -> None:
        """Extend the current document extent or start the next span."""
        if origin is None:
            self.known = False
            return
        if not self.known:
            return
        if origin[0] == "document":
            _, source, document, label = origin
            if not 0 <= source < len(self.dataset.sources) or document < 0:
                self.known = False
                return
            if origin != self.last_document:
                if source not in self.source_identities:
                    summary = self.dataset.sources[source]
                    self.source_identities[source] = _digest({k: summary[k] for k in SOURCE_IDENTITY_FIELDS if k in summary})
                self.document_identity = ("document", source, document, self.source_identities[source], _digest(label))
                self.last_document = origin
                self.documents += 1
            origin = self.document_identity
        if self.extent and self.extent[0] == origin and self.extent[2] == start and self.extent[4] == position:
            self.extent[2] += size
            self.extent[4] += size
            return
        self.flush()
        self.extent = [origin, start, start + size, position, position + size]

    def finish(self) -> Origins:
        """Return the fitted document extent identity or its explicit unavailable state."""
        self.flush()
        if not self.known:
            return Origins(status="unavailable")
        return Origins(status="identified", source_count=len(self.source_identities), document_count=self.documents,
                       sha256=self.sha.hexdigest())


@dataclass
class Capture:
    """Fit-time material and its identities. Only the small receipt leaves a completed fit."""

    prefix: Prefix
    coverage: Literal["full_split", "capped_prefix"]
    origins: Origins
    text: str
    characters: set[str]
    scan_end: int
    scan_sha256: str
    versions: SourceVersions


def capture(data_dir, dataset, algorithm, cap, *, fit=False, bounded=False, should_stop=lambda: False) -> Capture:
    """Scan the fitter's exact prefix, holding input text only where the native fitter needs it."""
    prefix_hash = hashlib.sha256()
    scanned_hash = hashlib.sha256()
    origins = OriginDigest(dataset)
    prefix_end = scan_end = utf8_bytes = logical_bytes = 0
    text, characters = [], set()
    scan_limit = None if cap is None else cap + 1
    budget = ReadBudget() if bounded else None
    versions = SourceVersions()
    if should_stop():
        raise InterruptedError
    with closing(_pieces(data_dir, dataset, budget, versions)) as stream:
        for piece, origin, position in stream:
            if should_stop():
                raise InterruptedError
            scanned = piece if scan_limit is None else piece[:scan_limit - scan_end]
            part = scanned if cap is None else scanned[:cap - prefix_end]
            raw = part.encode("utf-8")
            scan_raw = raw if part == scanned else scanned.encode("utf-8")
            logical_bytes += len(scan_raw)
            if bounded and logical_bytes > MAX_LOGICAL_BYTES:
                raise _limit()
            prefix_hash.update(raw)
            utf8_bytes += len(raw)
            if part:
                origins.add(origin, position, prefix_end, len(part))
            prefix_end += len(part)
            scan_end += len(scanned)
            if algorithm == "word":
                text.append(scanned)
                scanned_hash.update(scan_raw)
            elif fit and algorithm == "bpe":
                text.append(part)
            elif fit:
                characters.update(part)
            if scan_limit is not None and scan_end >= scan_limit:
                break
    if should_stop():
        raise InterruptedError
    versions.recheck(data_dir, dataset)
    return Capture(Prefix(start=0, end=prefix_end, utf8_bytes=utf8_bytes, sha256=prefix_hash.hexdigest()),
                   "full_split" if scan_end == prefix_end else "capped_prefix", origins.finish(),
                   "".join(text), characters, scan_end, scanned_hash.hexdigest(), versions)


def receipt(dataset, algorithm, cap, size, captured: Capture, *, word_end=None) -> dict:
    """Build the bounded manifest before the writer adds the native rule-file digest."""
    reported = (dataset.splits or {}).get("train", {})
    return {
        "version": 1, "algorithm_version": 1, "split": "train", "dataset_id": dataset.id,
        "private": dataset.private, "algorithm": algorithm,
        "config": Configuration(max_code_points=cap, vocab_size=size,
                                unicode_version=None if algorithm == "char" else unidata_version,
                                max_piece_bytes=word.MAX_PIECE_BYTES if algorithm == "word" else None).model_dump(),
        "prefix": captured.prefix.model_dump(),
        "coverage": captured.coverage,
        "word_boundary": (WordBoundary(scan_end=captured.scan_end, scan_sha256=captured.scan_sha256,
                                        last_complete_piece_end=word_end).model_dump() if word_end is not None else None),
        "origins": captured.origins.model_dump(),
        "catalogue": Catalogue(format_version=dataset.format_version, fingerprint=dataset.fingerprint,
                               train_sha256=reported.get("text_sha256")).model_dump(),
    }


def _verify_in_child(manifest, out, progress, *, data_dir, dataset, algorithm, cap):
    """Return only identities from the limited read child."""
    try:
        result = capture(Path(data_dir), datasets.DatasetInfo(**dataset), algorithm, cap, bounded=True)
        boundary = None
        if algorithm == "word":
            end = max((end for end, _ in word.fitting_pieces(result.text, cap)), default=0)
            boundary = WordBoundary(scan_end=result.scan_end, scan_sha256=result.scan_sha256,
                                    last_complete_piece_end=end).model_dump()
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        raise _unavailable() from error
    (out / "result.json").write_text(json.dumps({
        "prefix": result.prefix.model_dump(), "origins": result.origins.model_dump(), "word_boundary": boundary,
        "versions": asdict(result.versions),
    }), encoding="utf-8")


def _scope(record: FittingInput) -> dict:
    result = {"split": record.split, "coverage": record.coverage, "code_points": record.prefix.end,
              "utf8_bytes": record.prefix.utf8_bytes, "code_point_cap": record.config.max_code_points}
    if record.word_boundary is not None:
        result["last_complete_piece_end"] = record.word_boundary.last_complete_piece_end
        result["used_lookahead"] = record.word_boundary.scan_end > record.prefix.end
    return result


def _unverified(reason: str, record: FittingInput | None = None) -> dict:
    return {"status": "unavailable", "reason": reason, "scope": _scope(record) if record else None}


def _supported(record: FittingInput) -> bool:
    config, cap = record.config, record.config.max_code_points
    origins = record.origins
    fields = (origins.source_count, origins.document_count, origins.sha256)
    if origins.status == "identified" and None in fields or origins.status == "unavailable" and any(v is not None for v in fields):
        return False
    if not record.prefix.end <= record.prefix.utf8_bytes <= 4 * record.prefix.end:
        return False
    if cap is not None and (record.prefix.end > cap or record.coverage == "capped_prefix" and record.prefix.end != cap):
        return False
    if record.algorithm == "char":
        return (cap is None and config.vocab_size is None and config.unicode_version is None
                and config.max_piece_bytes is None and record.word_boundary is None and record.coverage == "full_split")
    if cap is None or config.vocab_size is None or config.unicode_version != unidata_version:
        return False
    if record.algorithm == "bpe":
        return config.vocab_size >= 257 and config.max_piece_bytes is None and record.word_boundary is None
    boundary = record.word_boundary
    return (cap <= 1_000_000 and config.max_piece_bytes == word.MAX_PIECE_BYTES and boundary is not None
            and boundary.last_complete_piece_end <= record.prefix.end
            and boundary.scan_end == record.prefix.end + (record.coverage == "capped_prefix"))


def _confirm(private: bool, confirmed: bool) -> None:
    if private and not confirmed:
        raise LabError("private_fitting_input", "This fitting check uses private training text.",
                       "Confirm checking it locally.", 403)


def verify(data_dir: Path, tokeniser_id: str, revision: str, confirm_private: bool) -> dict:
    """Check a ready fitting record and matching prepared text without returning text or digests."""
    from modellab.ngram.limits import MAX_TOKENISER_BYTES
    from modellab.tokenisers.checked import _catalogue_files

    try:
        info, _, saved = _catalogue_files(data_dir, tokeniser_id, MAX_TOKENISER_BYTES)
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return _unverified("tokeniser_unavailable")
    if saved.tokeniser_sha256 != revision:
        return _unverified("rules_changed")
    raw = info.get("fitting_input")
    if raw is None:
        return {"status": "legacy"}
    try:
        if len(_canonical(raw)) > MAX_RECORD_BYTES:
            return _unverified("record_unreadable")
        record = FittingInput.model_validate(raw)
    except (ValueError, TypeError, RecursionError):
        return _unverified("record_unreadable")
    if (record.tokeniser_sha256 != saved.tokeniser_sha256 or record.dataset_id != info.get("dataset_id")
            or record.algorithm != info.get("type")):
        return _unverified("rules_changed")
    if not _supported(record):
        return _unverified("policy_unavailable")
    _confirm(record.private, confirm_private)
    try:
        with datasets.using_dataset(data_dir, record.dataset_id, max_metadata_bytes=MAX_DATASET_METADATA,
                                    verify_linked=False) as dataset:
            _confirm(dataset.private, confirm_private)
            metadata = datasets.read_bounded_metadata(data_dir, dataset.id, MAX_DATASET_METADATA)
            if datasets.DatasetInfo(**json.loads(metadata)) != dataset:
                return _unverified("dataset_changed_during_check", record)
            checked = builds.read_split_in_child(_verify_in_child, {
                "data_dir": str(data_dir), "dataset": asdict(dataset), "algorithm": record.algorithm,
                "cap": record.config.max_code_points,
            }, busy_code="fit_reader_busy")
            SourceVersions(**checked["versions"]).recheck(data_dir, dataset)
            if datasets.read_bounded_metadata(data_dir, dataset.id, MAX_DATASET_METADATA) != metadata:
                return _unverified("dataset_changed_during_check", record)
        if _catalogue_files(data_dir, tokeniser_id, MAX_TOKENISER_BYTES)[2] != saved:
            return _unverified("rules_changed")
    except LabError as error:
        if error.code == "private_fitting_input":
            raise
        reasons = {"fit_read_limit": "read_limit", "dataset_metadata_too_large": "read_limit",
                   "dataset_not_found": "dataset_missing", "location_offline": "dataset_offline",
                   "source_offline": "dataset_offline", "fit_reader_busy": "reader_busy",
                   "dataset_failed": "reader_failed"}
        return _unverified(reasons.get(error.code, "source_unavailable"), record)
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return _unverified("source_unavailable", record)

    current_prefix = checked["prefix"]
    boundary = record.word_boundary.model_dump() if record.word_boundary is not None else None
    if record.prefix.model_dump() != current_prefix or boundary != checked["word_boundary"]:
        return {"status": "changed", "scope": _scope(record)}
    origins = checked["origins"]
    if record.origins.status != "identified" or origins["status"] != "identified":
        origin_result = {"status": "unavailable"}
    elif record.origins.model_dump() != origins:
        origin_result = {"status": "changed"}
    else:
        origin_result = {"status": "verified", "source_count": record.origins.source_count,
                         "document_count": record.origins.document_count}
    return {"status": "verified", "scope": _scope(record), "origins": origin_result}
