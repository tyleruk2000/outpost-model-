"""Exact saved-source requests and response types for a frozen token count."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Annotated, Literal

from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from modellab.inspect.checkpoint_inputs import SavedInputSource, Split
from modellab.ngram.limits import MAX_VOCAB
from modellab.tokenisers.base import Tokeniser, TokeniserType

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
RunID = Annotated[str, Field(pattern=r"^[a-f0-9]{12}$")]
Token = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{32}$")]
Count = Annotated[int, Field(ge=0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class FrequencySource(_Frozen):
    """One exact authorised GPT save."""

    run_id: RunID
    step: int = Field(ge=0, le=10**18 - 1)
    expected_revision: Digest
    confirm_private: bool
    format: Literal["checkpoint", "snapshot"] | None = None


class FrequencyStart(_Frozen):
    """Select one entire stored split of the saved run."""

    source: FrequencySource
    split: Split
    scope: Literal["exact"]


class FrequencyTicket(FrequencyStart):
    """The original request and its short-lived opaque capability."""

    token: Token


class FrequencyProblem(_Frozen):
    """An actionable error with local source details removed."""

    code: str
    message: str
    hint: str | None = None


class FrequencyStatus(_Frozen):
    """The saved job's lifecycle and progress, without token data."""

    token: Token
    state: Literal["running", "ready", "failed", "cancelled"]
    phase: Literal["verifying", "counting"] | None = None
    done: Count | None = None
    total: Count | None = None
    error: FrequencyProblem | None = None


@dataclass(frozen=True)
class FrequencyIdentity:
    """Source identity and exact input digests used by the numeric cache."""

    source: SavedInputSource
    dataset_id: str
    dataset_fingerprint: str
    location_id: str
    split: Split
    text_sha256: str
    ids_sha256: str
    tokens: int
    tokeniser_id: str
    tokeniser_sha256: str

    def matches(self, request: FrequencyStart) -> bool:
        """Require the provider's identity to match the requested save and split."""
        return (self.source.run_id == request.source.run_id and self.source.step == request.source.step
                and self.source.revision == request.source.expected_revision and self.split == request.split
                and (request.source.format is None or self.source.format == request.source.format))


@dataclass(frozen=True)
class VerifiedFrequencyInput:
    """The protected provider callback's immutable IDs and frozen label reader."""

    identity: FrequencyIdentity
    tokeniser: Tokeniser
    chunks: Callable[[], Iterable[NDArray]]


class FrozenFrequencyVocabulary(_Frozen):
    """Frozen labels in ID order, using exact base64 bytes for BPE."""

    id: RunID
    type: TokeniserType
    sha256: Digest
    unknown_id: Count | None
    pieces: tuple[str, ...] = Field(min_length=1, max_length=MAX_VOCAB)


class FrequencyInputEvidence(_Frozen):
    """Identity evidence for the verified logical text and ordered token stream."""

    dataset_id: RunID
    dataset_fingerprint: Digest
    text_sha256: Digest
    ids_sha256: Digest


class FrequencyResult(_Frozen):
    """A complete claim with one exact count and label for every frozen ID."""

    source: SavedInputSource
    split: Split
    scope: Literal["exact"] = "exact"
    observed_ids: Count
    input: FrequencyInputEvidence
    vocabulary: FrozenFrequencyVocabulary
    counts: tuple[Count, ...] = Field(min_length=1, max_length=MAX_VOCAB)
