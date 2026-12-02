"""Descriptor-safe storage for versioned immutable knowledge evidence."""

import heapq
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field

from modellab.downloads.safefs import Folder
from modellab.embeddings.store import read_bounded, strict_json
from modellab.errors import LabError

from . import limits
from .types import ChunkRecipe, Collection, DatasetId, Digest, Evidence, EvidenceId, Frozen, Snapshot, canonical_bytes

COLLECTION = "knowledge_bases"
COLLECTIONS = ("snapshots", "searches", "comparisons")
_LIMITS = dict(zip(COLLECTIONS, (limits.MAX_SNAPSHOT_BYTES, limits.MAX_SEARCH_BYTES, limits.MAX_COMPARISON_BYTES)))
_ID = re.compile(r"[0-9a-f]{32}")
_TEMP = re.compile(r"\.(?:stage|deleting)-[0-9a-f]{32}")
_SUMMARY_BYTES = 16 * 1024
_PAYLOAD = "evidence.json"
_SUMMARY = "summary.json"


class _Summary(Frozen):
    id: EvidenceId
    private: bool
    digest: Digest
    bytes: Annotated[int, Field(gt=0)]


class _SnapshotSummary(_Summary):
    dataset_id: DatasetId
    recipe: ChunkRecipe
    record_count: Annotated[int, Field(ge=1, le=limits.MAX_RECORDS)]
    chunk_count: Annotated[int, Field(ge=1, le=limits.MAX_CHUNKS)]


class _SearchSummary(_Summary):
    snapshot_id: EvidenceId
    retrieval_kind: Literal["bm25", "scratch_encoder", "base_minilm"]
    candidate_count: Annotated[int, Field(ge=0, le=limits.MAX_CHUNKS)]
    selected_count: Annotated[int, Field(ge=0, le=limits.MAX_TOP_K)]


class _ComparisonSummary(_Summary):
    snapshot_id: EvidenceId
    search_id: EvidenceId
    state: Literal["complete", "cancelled", "failed"]
    created_at: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}T[0-9:.]+(?:Z|\+00:00)$", max_length=40)]
    model_kind: Literal["native", "ollama", None]
    mode: Literal["with_without", "model_only", None]


_SUMMARIES = dict(zip(COLLECTIONS, (_SnapshotSummary, _SearchSummary, _ComparisonSummary)))


def unavailable():
    return LabError("knowledge_storage_unavailable", "The lab could not safely finish reading or writing its saved evidence.",
                    "Check the knowledge_bases folder and available disk space, then try again.", 409)


def missing():
    return LabError("knowledge_evidence_missing", "That saved knowledge-base record could not be found.",
                    "Choose a saved record from the catalogue.", 404)


def _too_large(collection):
    size = _LIMITS[collection] // 1024**2
    stem = collection.removesuffix("s")
    return LabError(f"knowledge_{stem}_limit", f"The evidence exceeds its {size} MiB storage limit.",
                    "Choose a smaller dataset, fewer passages or a shorter output allowance.", 413)


def _checked_id(identifier):
    if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
        raise missing()
    return identifier


def _write(folder, name, data):
    with folder.open(name, "xb", permissions=0o600) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _read(folder, name, limit):
    try:
        return read_bounded(folder, name, limit)
    except LabError:
        raise unavailable() from None


def _summary(evidence, size):
    return {**evidence.summary_fields(), "id": evidence.id, "private": evidence.private,
            "digest": evidence.digest, "bytes": size}


class KnowledgeStore:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir).resolve()
        self._models: dict[str, type[Evidence]] = {"snapshots": Snapshot}

    def register(self, collection: Collection, model: type[Evidence]) -> None:
        if collection not in COLLECTIONS or model.collection != collection or not issubclass(model, Evidence):
            raise ValueError("Invalid knowledge evidence type")
        if self._models.setdefault(collection, model) is not model:
            raise ValueError("Evidence type already registered")

    @contextmanager
    def _folder(self, collection: Collection, *, create=False) -> Iterator[Folder]:
        if collection not in COLLECTIONS:
            raise missing()
        try:
            with Folder.registered(self.data_dir) as root:
                if create:
                    try:
                        root.mkdir(COLLECTION)
                    except FileExistsError:
                        pass
                    else:
                        root.fsync(strict=True)
                with root.folder(COLLECTION) as owned:
                    if create:
                        try:
                            owned.mkdir(collection)
                        except FileExistsError:
                            pass
                        else:
                            owned.fsync(strict=True)
                    with owned.folder(collection) as entries:
                        yield entries
        except FileNotFoundError:
            raise
        except OSError:
            raise unavailable() from None

    def _decode(self, collection, identifier, raw):
        model = self._models.get(collection)
        if model is None:
            raise missing()
        try:
            strict_json(raw)
            evidence = model.model_validate_json(raw)
            if evidence.id != identifier or not evidence.verify_identity() or canonical_bytes(evidence) != raw:
                raise unavailable()
        except (ValueError, TypeError, RecursionError):
            raise unavailable() from None
        except LabError as error:
            if error.code == "invalid_embedding_jsonl":
                raise unavailable() from None
            raise
        return evidence

    def load(self, collection: Collection, identifier: str) -> Evidence:
        identifier = _checked_id(identifier)
        try:
            with self._folder(collection) as folder, folder.folder(identifier) as item:
                return self._decode(collection, identifier, _read(item, _PAYLOAD, _LIMITS[collection]))
        except FileNotFoundError:
            raise missing() from None

    @contextmanager
    def stage(self, collection: Collection, evidence: Evidence):
        """Write bounded evidence privately and yield its one-shot publication callback."""
        identifier = _checked_id(evidence.id)
        if type(evidence) is not self._models.get(collection) or not evidence.verify_identity():
            raise unavailable()
        try:
            raw = canonical_bytes(evidence)
            summary = canonical_bytes(_SUMMARIES[collection].model_validate(_summary(evidence, len(raw))))
        except (ValueError, TypeError, RecursionError):
            raise unavailable() from None
        if len(raw) > _LIMITS[collection] or len(summary) > _SUMMARY_BYTES:
            raise _too_large(collection)
        with self._folder(collection, create=True) as folder:
            temporary = f".stage-{uuid4().hex}"
            folder.mkdir(temporary)
            try:
                with folder.folder(temporary) as staged:
                    _write(staged, _PAYLOAD, raw)
                    _write(staged, _SUMMARY, summary)
                    staged.fsync(strict=True)
                    identity = staged.stat()

                def commit():
                    placed = folder.lstat(temporary)
                    if placed is None or not os.path.samestat(identity, placed):
                        raise unavailable()
                    try:
                        folder.rename_exclusive(temporary, folder, identifier)
                    except FileExistsError:
                        # A re-prepare of the exact same immutable snapshot is idempotent.
                        with folder.folder(identifier) as existing:
                            if (_read(existing, _PAYLOAD, _LIMITS[collection]) != raw
                                    or _read(existing, _SUMMARY, _SUMMARY_BYTES) != summary):
                                raise unavailable()
                    else:
                        try:
                            folder.fsync(strict=True)
                        except OSError:
                            placed = folder.lstat(identifier)
                            if placed is not None and os.path.samestat(identity, placed):
                                folder.remove_folder(identifier)
                            raise
                    return evidence

                yield commit
            finally:
                folder.remove_folder(temporary)

    def save(self, collection: Collection, evidence: Evidence) -> Evidence:
        with self.stage(collection, evidence) as commit:
            return commit()

    def _read_summary(self, folder, collection, identifier):
        try:
            with folder.folder(identifier) as item:
                raw = _read(item, _SUMMARY, _SUMMARY_BYTES)
                summary = _SUMMARIES[collection].model_validate(strict_json(raw))
                if (summary.id != identifier or summary.bytes > _LIMITS[collection]
                        or item.size(_PAYLOAD) != summary.bytes):
                    raise unavailable()
                return summary.model_dump(mode="json")
        except (FileNotFoundError, ValueError):
            raise unavailable() from None
        except LabError as error:
            if error.code == "invalid_embedding_jsonl":
                raise unavailable() from None
            raise

    @staticmethod
    def _ids(entries):
        return (entry.name for entry in entries if _ID.fullmatch(entry.name))

    def catalogue(self, collection: Collection, after: str | None, limit: int) -> dict:
        if after is not None:
            _checked_id(after)
        items, following = [], None
        try:
            with self._folder(collection) as folder, folder.scan() as entries:
                ids = heapq.nsmallest(limit + 1, (value for value in self._ids(entries) if after is None or value > after))
                following = ids[limit - 1] if len(ids) > limit else None
                for identifier in ids[:limit]:
                    try:
                        items.append(self._read_summary(folder, collection, identifier))
                    except (OSError, LabError):
                        items.append({"id": identifier, "unavailable": True})
        except FileNotFoundError:
            pass
        return {"items": items, "next": following}

    def export(self, collection: Collection, identifier: str, *, confirm_private: bool) -> bytes:
        entry = self.load(collection, identifier)
        if entry.private and not confirm_private:
            from .source import private_confirmation
            raise private_confirmation()
        return canonical_bytes(entry)

    def _references(self, collection: Collection, targets: dict[str, set[str]]) -> set[str]:
        try:
            with self._folder(collection) as folder, folder.scan() as entries:
                result = set()
                for entry_id in self._ids(entries):
                    summary = self._read_summary(folder, collection, entry_id)
                    with folder.folder(entry_id) as item:
                        raw = _read(item, _PAYLOAD, _LIMITS[collection])
                        evidence = self._decode(collection, entry_id, raw)
                    checked = _summary(evidence, len(raw))
                    if checked != summary:
                        raise unavailable()
                    if any(checked[field] in ids for field, ids in targets.items()):
                        result.add(entry_id)
                return result
        except FileNotFoundError:
            return set()

    def deletion_plan(self, collection: Collection, identifier: str) -> list[tuple[Collection, str]]:
        try:
            with self._folder("comparisons") as folder, folder.scan() as entries:
                if any(re.fullmatch(r"\.pending-[0-9a-f]{32}", entry.name) for entry in entries):
                    raise LabError("knowledge_recovery_pending", "A comparison still has an unfinished recovery record.",
                                   "Wait for active work, or restart the lab to recover it before deleting evidence.", 409)
        except FileNotFoundError:
            pass
        self.load(collection, identifier)
        if collection == "comparisons":
            return []
        if collection == "searches":
            return [("comparisons", item) for item in sorted(self._references("comparisons", {"search_id": {identifier}}))]
        searches = self._references("searches", {"snapshot_id": {identifier}})
        comparisons = self._references("comparisons", {"snapshot_id": {identifier}, "search_id": searches})
        return [("comparisons", item) for item in sorted(comparisons)] + [("searches", item) for item in sorted(searches)]

    def delete(self, collection: Collection, identifier: str, cascade: tuple[str, ...]) -> None:
        plan = self.deletion_plan(collection, identifier)
        if tuple(item for _, item in plan) != cascade:
            raise LabError("knowledge_cascade_confirmation", "Saved evidence still refers to this record or the deletion plan changed.",
                           "Preview deletion again and confirm the listed dependent records.", 409)
        for kind, item in [*plan, (collection, identifier)]:
            with self._folder(kind) as folder:
                staged = f".deleting-{uuid4().hex}"
                folder.rename_exclusive(item, folder, staged)
                folder.fsync(strict=True)
                folder.remove_folder(staged)
                folder.fsync(strict=True)

    def recover(self) -> None:
        """Clean interrupted private publication and deletion stages."""
        for collection in COLLECTIONS:
            try:
                with self._folder(collection) as folder, folder.scan() as entries:
                    for entry in entries:
                        if _TEMP.fullmatch(entry.name):
                            folder.remove_folder(entry.name)
            except (FileNotFoundError, LabError):
                continue  # Leave the rest of the lab available if this collection is damaged.

    def disk_bytes(self) -> int | None:
        total = 0
        for collection in COLLECTIONS:
            try:
                with self._folder(collection) as folder, folder.scan() as entries:
                    for entry in entries:
                        if _ID.fullmatch(entry.name) or _TEMP.fullmatch(entry.name) or re.fullmatch(r"\.pending-[0-9a-f]{32}", entry.name):
                            with folder.folder(entry.name) as item:
                                total += (item.size(_PAYLOAD) or 0) + (item.size(_SUMMARY) or 0)
            except FileNotFoundError:
                continue
            except LabError:
                return None
        return total
