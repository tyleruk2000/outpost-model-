"""Freeze the supervised input and expected identity for an optional MiniLM run."""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from modellab.downloads.safefs import CompletedFile, Folder
from modellab.embeddings.corpus import MAX_JSONL_BYTES, PairBundle, canonical, sha
from modellab.embeddings.minilm_inputs import MAX_SELECTION_BYTES, project_minilm_input
from modellab.embeddings.optional import MiniLMSession
from modellab.embeddings.store import decode_jsonl, load_pair_bundle
from modellab.errors import LabError
from modellab.knowledge.minilm_protocol import REVISION

BASE_ID = f"all-minilm-l6-v2-{REVISION}"
BASE_WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
BASE_TOKENISER_SHA256 = "78a3daa92dcec076e80baaa628a6553bcbd0b431a214eb02d72c8b5672e69e09"
CHECKPOINT_LIMIT = 320 * 1024**2
PREPARATION_RUN = "000000000000"
INPUT_EVIDENCE = "minilm_input_evidence"
TRAINING_FIELDS = {"steps", "checkpoint_interval", "batch_queries", "temperature", "learning_rate", "dropout", "seed"}
_PRESCAN_SLOTS = BoundedSemaphore(2)

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
BundleId = Annotated[str, Field(pattern=r"^pair_[0-9a-f]{64}$")]
CorpusId = Annotated[str, Field(pattern=r"^cor_[0-9a-f]{64}$")]
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]
Count = Annotated[int, Field(ge=0, le=25000)]
Step = Annotated[int, Field(ge=0, le=120)]
FormatVersion = Annotated[int, Field(ge=1, le=1)]
Reason = Literal["omitted_utf16", "overlength", "empty_content", "unusable_positive", "no_usable_negative"]


class _Exact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, frozen=True)


class MiniLMSettings(_Exact):
    """Settings supported by the separate CPU FP32 adaptation runtime."""

    pair_bundle_id: BundleId
    base_id: Literal[BASE_ID] = BASE_ID
    device: Literal["cpu"] = "cpu"
    checkpoint_location_id: str = Field(default="local", pattern=r"^(?:local|[0-9a-f]{32})$")
    steps: int = Field(default=12, ge=1, le=120)
    checkpoint_interval: int = Field(default=6, ge=1, le=120)
    batch_queries: int = Field(default=2, ge=1, le=4)
    temperature: float = Field(default=0.2, ge=0.05, le=1)
    learning_rate: float = Field(default=0.00002, ge=0.000001, le=0.001)
    dropout: float = Field(default=0.1, ge=0, le=0.2)
    seed: int = Field(default=7, ge=0, le=2**62)
    confirm_private: bool = False

    def training_config(self) -> dict:
        """Pass just A2's supported mathematical settings to the optional interpreter."""
        return self.model_dump(include=TRAINING_FIELDS)

    def training_config_sha256(self) -> str:
        """Bind exact step and optimiser settings to the same constant schedule as A3."""
        schedule = {"version": 1, "type": "constant", "steps": self.steps,
                    "checkpoint_interval": self.checkpoint_interval, "learning_rate": self.learning_rate}
        return sha(canonical({"config": self.training_config(), "schedule": schedule}))

    def recorded(self) -> dict:
        """Do not store a past interaction's confirmation as ongoing consent."""
        return self.model_dump(exclude={"confirm_private"})


class MiniLMIdentity(_Exact):
    """The independently expected identifiers for precisely one full checkpoint."""

    run_id: RunId
    step: Step
    bundle_id: BundleId
    bundle_sha256: Sha256
    selection_sha256: Sha256
    prepared_sha256: Sha256
    base_id: Literal[BASE_ID]
    base_weights_sha256: Literal[BASE_WEIGHTS_SHA256]
    tokeniser_sha256: Literal[BASE_TOKENISER_SHA256]
    config_sha256: Sha256


class SplitEvidence(_Exact):
    """Count the immutable families, passages, queries and grades in this split."""

    families: Count
    passages: Count
    queries: Count
    judgements: Count
    inventory_sha256: Sha256
    evidence_sha256: Sha256


class PreparedCounts(_Exact):
    """Count the rows retained or dropped by the pinned MiniLM tokeniser."""

    eligible_training_queries: Count
    retained_training_queries: Count
    training_passages: Count
    retained_training_passages: Count
    excluded_queries: Count
    excluded_passages: Count
    excluded_negative_edges: Count


class PreparedExclusions(_Exact):
    """Counts of known reasons for excluding training inputs at each boundary."""

    queries: dict[Reason, Count]
    passages: dict[Reason, Count]
    negative_edges: dict[Reason, Count]


class PreparationReply(_Exact):
    """A strict response from the preparation and full-weight start commands."""

    identity: MiniLMIdentity
    private: bool
    counts: PreparedCounts
    split_evidence: dict[Literal["train", "validation", "final"], SplitEvidence]
    exclusions: PreparedExclusions


class AdmissionEvidence(PreparationReply):
    """The verified preparation plus the stable source identity, with text kept separately."""

    version: FormatVersion
    corpus_id: CorpusId
    corpus_label: Annotated[str, Field(min_length=1, max_length=256)]
    source_kind: Annotated[str, Field(min_length=1, max_length=64)]
    source_revision: Annotated[str, Field(min_length=1, max_length=256)] | None
    judgements_sha256: Sha256

    def identity_for(self, run_id: str, step: int) -> MiniLMIdentity:
        """Use the admitted identities at a requested exact step of the created run."""
        return MiniLMIdentity.model_validate({**self.identity.model_dump(), "run_id": run_id, "step": step})


@dataclass(frozen=True)
class Projection:
    """Parent-generated canonical bytes and facts which can be checked without the optional model."""

    bundle_jsonl: bytes
    selection_json: bytes
    bundle_id: str
    bundle_sha256: str
    selection_sha256: str
    corpus_id: str
    corpus_label: str
    private: bool
    source_kind: str
    source_revision: str | None
    judgements_sha256: str
    split_evidence: dict
    training_queries: int
    training_passages: int


@dataclass(frozen=True)
class MiniLMInputs:
    """The exact bounded projection and independently checked preparation for a fresh admission."""

    settings: MiniLMSettings
    projection: Projection
    evidence: AdmissionEvidence


def _input_error() -> LabError:
    return LabError("minilm_inputs", "The selected MiniLM corpus or preparation evidence does not match.",
                    "Choose the exact saved pair bundle and prepare it again.", status=409)


def minilm_settings(config: dict) -> MiniLMSettings:
    """Reject arbitrary model, runtime, device, paths and unrecognised training settings."""
    try:
        return MiniLMSettings.model_validate(config)
    except ValidationError:
        raise LabError("bad_config", "Use the pinned MiniLM model, a saved pair bundle and supported CPU settings.",
                       "Review the local MiniLM settings on Train.", status=422) from None


def recorded_evidence(config: dict) -> tuple[MiniLMSettings, AdmissionEvidence]:
    """Require the exact recorded configuration and preparation evidence before opening a full step."""
    request = {k: v for k, v in config.items() if k not in {INPUT_EVIDENCE, "checkpoint_location_name"}}
    settings = minilm_settings(request)
    try:
        evidence = AdmissionEvidence.model_validate(config.get(INPUT_EVIDENCE))
    except ValidationError:
        raise _input_error() from None
    if (request != settings.recorded() or evidence.identity.run_id != PREPARATION_RUN or evidence.identity.step != 0
            or evidence.identity.config_sha256 != settings.training_config_sha256()
            or evidence.identity.bundle_id != settings.pair_bundle_id
            or (settings.checkpoint_location_id != "local") != ("checkpoint_location_name" in config)
            or (settings.checkpoint_location_id != "local"
                and (not isinstance(config["checkpoint_location_name"], str) or not config["checkpoint_location_name"]))):
        raise _input_error()
    _check_counts(evidence.counts, evidence.exclusions)
    return settings, evidence


def project_pair_bundle(bundle: PairBundle) -> Projection:
    """Freeze the same checked training, validation and exclusion input that A1 uses."""
    raw, selection = project_minilm_input(bundle)
    body = json.loads(selection)
    return Projection(
        raw, selection, bundle.bundle_id, sha(raw), sha(selection), bundle.corpus_id,
        "Private pair bundle" if bundle.header.private else bundle.header.label, bundle.header.private,
        body["source_kind"], body["source_revision"], body["judgements_sha256"], body["splits"],
        len(body["training"]["queries"]), len(body["training"]["passages"]),
    )


def verify_projection(settings: MiniLMSettings, bundle_jsonl: bytes, selection_json: bytes) -> Projection:
    """Reopen the embedded original data and rederive exact bytes without the current catalogue."""
    bundle = decode_jsonl(bundle_jsonl)
    projection = project_pair_bundle(bundle)
    if (projection.bundle_id != settings.pair_bundle_id or projection.bundle_jsonl != bundle_jsonl
            or projection.selection_json != selection_json):
        raise _input_error()
    return projection


def read_embedded_projection(root: Path, settings: MiniLMSettings, evidence: AdmissionEvidence) -> Projection:
    """Verify the bounded embedded pair bundle without reopening its original source."""
    try:
        with Folder.anchored(root) as workspace, workspace.folder("embedded-projection") as directory:
            members = []
            for name, limit in (("bundle.jsonl", MAX_JSONL_BYTES), ("selection.json", MAX_SELECTION_BYTES)):
                item = CompletedFile.capture(directory, name)
                if not 0 < item.size <= limit:
                    raise _input_error()
                with directory.open(name, "rb") as source:
                    item.check(os.fstat(source.fileno()))
                    raw = source.read(limit + 1)
                    item.check(os.fstat(source.fileno()))
                    item.check(directory.lstat(name))
                if len(raw) != item.size:
                    raise _input_error()
                members.append(raw)
        projection = verify_projection(settings, *members)
        verify_admitted_projection(evidence, projection)
        return projection
    except (OSError, ValueError):
        raise _input_error() from None


def _check_counts(counts: PreparedCounts, exclusions: PreparedExclusions) -> None:
    if (not 0 < counts.retained_training_queries <= counts.eligible_training_queries
            or not 0 < counts.retained_training_passages <= counts.training_passages
            or counts.eligible_training_queries != counts.retained_training_queries + counts.excluded_queries
            or counts.training_passages != counts.retained_training_passages + counts.excluded_passages
            or counts.excluded_queries != sum(exclusions.queries.values())
            or counts.excluded_passages != sum(exclusions.passages.values())
            or counts.excluded_negative_edges != sum(exclusions.negative_edges.values())):
        raise _input_error()


def _match(reply: PreparationReply, expected: MiniLMIdentity, projection: Projection) -> None:
    if (reply.identity != expected or projection.private != reply.private
            or {name: row.model_dump() for name, row in reply.split_evidence.items()} != projection.split_evidence
            or reply.counts.eligible_training_queries != projection.training_queries
            or reply.counts.training_passages != projection.training_passages):
        raise _input_error()
    _check_counts(reply.counts, reply.exclusions)


def verify_session_inputs(result: dict, evidence: AdmissionEvidence, projection: Projection, run_id: str, step: int) -> None:
    """Check child start or restore evidence against the exact admitted run."""
    try:
        reply = PreparationReply.model_validate(result)
    except ValidationError:
        raise _input_error() from None
    _match(reply, evidence.identity_for(run_id, step), projection)
    verify_admitted_projection(evidence, projection)
    if reply.counts != evidence.counts or reply.exclusions != evidence.exclusions:
        raise _input_error()


def verify_admitted_projection(evidence: AdmissionEvidence, projection: Projection) -> None:
    """Compare checked projection bytes, identifiers and privacy with the admission receipt."""
    binding = evidence.identity
    if (binding.bundle_id != projection.bundle_id or binding.bundle_sha256 != projection.bundle_sha256
            or binding.selection_sha256 != projection.selection_sha256 or evidence.corpus_id != projection.corpus_id
            or evidence.private != projection.private or evidence.source_kind != projection.source_kind
            or evidence.source_revision != projection.source_revision or evidence.judgements_sha256 != projection.judgements_sha256
            or {name: split.model_dump() for name, split in evidence.split_evidence.items()} != projection.split_evidence):
        raise _input_error()


def stage_projection(root: Path, projection: Projection) -> None:
    """Give an owned process the exact bytes under the two fixed A1 projection names."""
    directory = root / "projection"
    directory.mkdir(mode=0o700)
    for member, raw in (("bundle.jsonl", projection.bundle_jsonl), ("selection.json", projection.selection_json)):
        fd = os.open(directory / member, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as output:
            output.write(raw)


def require_private_confirmation(private: bool, confirmed: bool) -> None:
    """Ask before passing a private corpus or checkpoint to the optional process."""
    if private and confirmed is not True:
        raise LabError("minilm_private", "The selected MiniLM inputs are private.",
                       "Confirm local use of this corpus or saved checkpoint.", status=403)


def prepare_minilm_inputs(data_dir: Path, settings: MiniLMSettings,
                          check_stop: Callable[[], None] = lambda: None) -> MiniLMInputs:
    """Verify the immutable corpus and pinned tokenisation before admitting optimiser work."""
    check_stop()
    bundle = load_pair_bundle(data_dir, settings.pair_bundle_id)
    require_private_confirmation(bundle.header.private, settings.confirm_private)
    projection = project_pair_bundle(bundle)
    if not _PRESCAN_SLOTS.acquire(blocking=False):
        raise LabError("minilm_busy", "The lab is checking other MiniLM inputs.", "Try again once a check finishes.", status=503)
    try:
        with MiniLMSession(data_dir, PREPARATION_RUN) as session:
            stage_projection(session.root, projection)
            result = session.exchange("prepare", 0, {"config": settings.training_config(),
                                                       "confirm_private": settings.confirm_private}, check_stop=check_stop)
            session.exchange("close", 0, check_stop=check_stop)
    finally:
        _PRESCAN_SLOTS.release()
    try:
        evidence = AdmissionEvidence.model_validate({
            **result, "version": 1, "corpus_id": projection.corpus_id, "corpus_label": projection.corpus_label,
            "source_kind": projection.source_kind, "source_revision": projection.source_revision,
            "judgements_sha256": projection.judgements_sha256,
        })
        wanted = MiniLMIdentity(run_id=PREPARATION_RUN, step=0, bundle_id=projection.bundle_id,
                                bundle_sha256=projection.bundle_sha256, selection_sha256=projection.selection_sha256,
                                prepared_sha256=evidence.identity.prepared_sha256, base_id=BASE_ID,
                                base_weights_sha256=BASE_WEIGHTS_SHA256, tokeniser_sha256=BASE_TOKENISER_SHA256,
                                config_sha256=settings.training_config_sha256())
    except ValidationError:
        raise _input_error() from None
    _match(evidence, wanted, projection)
    return MiniLMInputs(settings, projection, evidence)
