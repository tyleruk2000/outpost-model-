"""Strict versioned source and work evidence."""

import hashlib
from typing import Annotated, ClassVar, Literal, Self
from uuid import uuid4

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_serializer, model_validator

from modellab import canonical

from . import limits
from .lexical import LexicalCorpus

EvidenceId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
DatasetId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Split = Literal["train", "val"]
Collection = Literal["snapshots", "searches", "comparisons"]
WorkKind = Literal["prepare", "search", "compare"]
WorkState = Literal["running", "stopping", "complete", "cancelled", "failed"]
Count = Annotated[int, Field(ge=0)]


def label_bytes(value: str) -> str:
    if "\x00" in value or len(value.encode("utf-8")) > limits.MAX_LABEL_BYTES:
        raise ValueError("Invalid saved label")
    return value


Label = Annotated[str, Field(max_length=limits.MAX_LABEL_BYTES), AfterValidator(label_bytes)]


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


def canonical_bytes(value: Frozen | dict | list) -> bytes:
    """A saved record (or plain JSON value) in the lab's canonical form."""
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return canonical.canonical_bytes(value)


def content_digest(value: Frozen | dict | list) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Evidence(Frozen):
    collection: ClassVar[Collection]
    schema_version: Literal[1] = 1
    id: EvidenceId
    digest: Digest
    private: bool

    @classmethod
    def make_id(cls, digest: str) -> str:
        return uuid4().hex

    @classmethod
    def seal(cls, **data) -> Self:
        """Validate, default and canonicalise the payload before assigning its digest."""
        data = dict(data)
        identifier = data.pop("id", None)
        item = cls(id=identifier or "0" * 32, digest="0" * 64, **data)
        digest = item.payload_digest()
        return item.model_copy(update={"digest": digest, "id": identifier or cls.make_id(digest)})

    def payload_digest(self) -> str:
        return content_digest(self.model_dump(mode="json", exclude={"digest", "id"}))

    def verify_identity(self) -> bool:
        return self.digest == self.payload_digest()

    def summary_fields(self) -> dict:
        """Display-safe fields for the catalogue, without copied text."""
        return {}


class ChunkRecipe(Frozen):
    size: Annotated[int, Field(ge=limits.MIN_CHUNK_SIZE, le=limits.MAX_CHUNK_SIZE)] = 600
    overlap: Count = 80

    @model_validator(mode="after")
    def half_window(self) -> Self:
        if self.overlap > self.size // 2:
            raise ValueError("Overlap must be at most half the chunk size")
        return self


class PreviewRequest(Frozen):
    dataset_id: DatasetId
    recipe: ChunkRecipe = ChunkRecipe()
    confirm_private: bool = False


class PrepareRequest(PreviewRequest):
    expected_digest: Digest


class SourceLabel(Frozen):
    kind: Label
    label: Label
    archive_name: Label | None = None
    archive_path: Label | None = None
    portable_import: bool = False

    @model_validator(mode="after")
    def complete_archive_label(self) -> Self:
        if (self.archive_name is None) != (self.archive_path is None):
            raise ValueError("The archive name and member must be recorded together")
        return self


class SplitIdentity(Frozen):
    split: Split
    text_sha256: Digest
    characters: Count
    utf8_bytes: Count
    separator_characters: Count


class DatasetIdentity(Frozen):
    id: DatasetId
    name: Label
    format_version: Literal[1, 2]
    fingerprint: Digest
    metadata_sha256: Digest
    sources: Annotated[tuple[SourceLabel, ...], Field(max_length=limits.MAX_RECORDS)]
    splits: tuple[SplitIdentity, SplitIdentity]


class RowRange(Frozen):
    """The rows of a Hub split in a grouped record: numbered from 1 among the rows the dataset
    kept (not empty, not emptied by cleaning), the held-back rows after the training rows. A one-row split's empty
    held-back part has no rows (`count` 0)."""
    first: Annotated[int, Field(ge=1)]
    count: Count


class RowGroups(Frozen):
    """How a knowledge source read a row-rule Hub split: consecutive rows of one part of
    the split, `rows_per_record` to a record (the last of each part can hold fewer)."""
    rule: Literal["consecutive_rows"] = "consecutive_rows"
    rows_per_record: Annotated[int, Field(ge=1)]


class Record(Frozen):
    id: EvidenceId
    split: Split
    origin: Literal["prepared_document", "flattened_split", "hub_rows"]
    document_index: Count | None
    document: Label
    source_index: Count | None
    document_start: Count
    text: Annotated[str, Field(max_length=limits.MAX_SOURCE_BYTES)]
    characters: Count
    utf8_bytes: Count
    digest: Digest
    rows: RowRange | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_rows(self, handler):
        # Left out when absent, so a record saved before rows were recorded serialises,
        # and so is identified, exactly as before.
        data = handler(self)
        if data.get("rows", 0) is None:
            del data["rows"]
        return data

    @model_validator(mode="after")
    def rows_only_for_hub_rows(self) -> Self:
        if (self.rows is not None) != (self.origin == "hub_rows"):
            raise ValueError("Only a record of grouped Hub rows records its rows")
        return self


class Chunk(Frozen):
    id: EvidenceId
    record_id: EvidenceId
    split: Split
    start: Count
    end: Count
    text: Annotated[str, Field(min_length=1, max_length=limits.MAX_CHUNK_SIZE)]
    characters: Count
    utf8_bytes: Count
    boundary: Literal["record_end", "paragraph", "whitespace", "hard_limit"]
    digest: Digest


class SnapshotTotals(Frozen):
    records: Count
    chunks: Count
    characters: Count
    utf8_bytes: Count
    separator_characters: Count
    empty_records: Count


class Snapshot(Evidence):
    collection = "snapshots"
    dataset: DatasetIdentity
    recipe: ChunkRecipe
    records: Annotated[tuple[Record, ...], Field(min_length=1, max_length=limits.MAX_RECORDS)]
    chunks: Annotated[tuple[Chunk, ...], Field(min_length=1, max_length=limits.MAX_CHUNKS)]
    lexical: LexicalCorpus
    totals: SnapshotTotals
    row_groups: RowGroups | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_row_groups(self, handler):
        # As `Record.rows`: a snapshot without grouped rows keeps its identity.
        data = handler(self)
        if data.get("row_groups", 0) is None:
            del data["row_groups"]
        return data

    @model_validator(mode="after")
    def row_groups_with_grouped_records(self) -> Self:
        if (self.row_groups is not None) != any(record.origin == "hub_rows" for record in self.records):
            raise ValueError("Grouped Hub rows and their rule are recorded together")
        return self

    @classmethod
    def make_id(cls, digest: str) -> str:
        return digest[:32]

    def verify_identity(self) -> bool:
        return self.id == self.make_id(self.digest) and super().verify_identity()

    def summary_fields(self) -> dict:
        return {
            "dataset_id": self.dataset.id, "recipe": self.recipe.model_dump(),
            "record_count": self.totals.records, "chunk_count": self.totals.chunks,
        }


class WorkError(Frozen):
    code: str
    message: str
    hint: str | None = None


class JobStatus(Frozen):
    id: EvidenceId
    kind: WorkKind
    state: WorkState
    stage: str
    done: Count | None = None
    total: Count | None = None
    result_id: EvidenceId | None = None
    error: WorkError | None = None
    started_at: str
    finished_at: str | None = None


class Confirmation(Frozen):
    confirm_private: bool = False


