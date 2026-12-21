"""Prepare an exact native GPT descendant and give it its own starting evidence."""

import errno
import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Annotated

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from modellab import storage
from modellab.datasets import store as datasets
from modellab.datasets.encoded import EncodeStopped
from modellab.datasets.input_evidence import CHUNK_IDS, mismatch
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.fine_tuning import NATIVE_MARKER, NATIVE_TOKENISER_FILE, NATIVE_WEIGHT_FILE
from modellab.inspect import checkpoint
from modellab.inspect.checkpoint_frames import SavedFormat, Step
from modellab.model.gpt import GPT, GPTConfig
from modellab.ngram.limits import MAX_TOKENISER_BYTES
from modellab.ngram.store import checked_tokeniser
from modellab.tokenisers.checked import CatalogueReceipt, catalogue_versions, read_bounded_ready
from modellab.training.loop import model_config, step_file_version
from modellab.training.environment import record_environment
from modellab.training.runs import RunStore

if TYPE_CHECKING:
    from collections.abc import Callable

    from modellab.training.runs import RunInfo
    from modellab.training.worker import TrainInputs, TrainingWorker


OBJECTIVE = "continued_prose_next_token"
MIN_STEPS, MAX_STEPS = 1, 1000
MIN_RATE, MAX_RATE = 1e-5, 1e-2
MAX_SEED = 2**31 - 1
MAX_BATCH = 8
SAVE_INTERVAL = 25
MAX_METADATA_BYTES = 4 * 1024**2
PREVIEW_PAIRS = 16
EvidenceID = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
CatalogueID = Annotated[str, Field(pattern=r"^[a-f0-9]{12}$")]


class PreviewRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)
    run_id: CatalogueID
    step: Step
    format: SavedFormat
    expected_revision: EvidenceID
    dataset_id: CatalogueID
    confirm_private: bool


class StartRequest(PreviewRequest):
    preparation_id: EvidenceID
    steps: int = Field(ge=MIN_STEPS, le=MAX_STEPS)
    learning_rate: float = Field(ge=MIN_RATE, le=MAX_RATE)
    seed: int = Field(ge=0, le=MAX_SEED)


def _receipt(value: dict) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(canonical).hexdigest()


def _privacy_error():
    return LabError("private_training_data", "The new dataset is private.",
                    "Confirm using the private dataset for this fine-tuning action.", status=403)


def _changed():
    return LabError("native_preparation_changed", "The fine-tuning preparation has changed.",
                    "Preview the selected saved step and dataset again.", status=409)


def _cancelled():
    return LabError("native_preparation_cancelled", "The fine-tuning preparation was cancelled.",
                    "Preview the selected saved step and dataset again.", status=409)


def _tokeniser_unavailable():
    return LabError("native_tokeniser_unavailable", "The exact tokeniser is missing, changed or no longer ready.",
                    "Restore the matching ready catalogue tokeniser, or select another saved step.", status=409)


def _seed_changed():
    return LabError("native_seed_changed", "The child's admitted starting evidence is missing or changed.",
                    "Restore the child's original starting evidence or create a new fine-tuning run.", status=409)


def _publication_failure(error: OSError):
    full = error.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1))
    return LabError("disk_low" if full else "native_publication_failed",
                    "The lab could not save the child's complete starting evidence.",
                    "Check available space and permissions and start again.", status=507 if full else 503)


def _ready_tokeniser(data_dir, tokeniser_id, sha256):
    try:
        ready, receipt = read_bounded_ready(data_dir, tokeniser_id, max_bytes=MAX_TOKENISER_BYTES,
                                             decode=checked_tokeniser)
        if ready.sha256 != sha256:
            raise ValueError("The catalogue does not match the saved checkpoint.")
        return ready, receipt
    except (OSError, KeyError, ValueError, TypeError, RecursionError) as error:
        raise _tokeniser_unavailable() from error


def _require_current_tokeniser(data_dir: Path, tokeniser_id: str, receipt: CatalogueReceipt) -> None:
    try:
        if catalogue_versions(data_dir, tokeniser_id) != (receipt.info_version, receipt.tokeniser_version):
            raise ValueError("The tokeniser changed during preparation.")
    except (OSError, ValueError) as error:
        raise _tokeniser_unavailable() from error


def _check_cancelled(cancelled):
    if cancelled():
        raise _cancelled()


@dataclass(frozen=True)
class _StartingEvidence:
    digest: str
    versions: tuple[tuple[int, ...], tuple[int, ...]]

    def check(self, folder: Folder) -> None:
        try:
            for name, version in zip((NATIVE_WEIGHT_FILE, NATIVE_TOKENISER_FILE), self.versions, strict=True):
                with folder.open(name, "rb") as stream:
                    if step_file_version(os.fstat(stream.fileno())) != version:
                        raise _seed_changed()
        except OSError as error:
            raise _seed_changed() from error


def _observe_source(data_dir, body, stage, cancelled):
    request = checkpoint.StateRequest(step=body.step, format=body.format,
                                      expected_revision=body.expected_revision, confirm_private=body.confirm_private)

    def copy(view):
        _check_cancelled(cancelled)
        view.require_finite_weights()
        manifest = view.manifest
        source = asdict(manifest)
        source["settings"] = manifest.settings.model_dump()
        source["capabilities"] = list(manifest.capabilities)
        starting = None
        if stage is not None:
            try:
                with Folder.registered(stage) as folder, folder.open(NATIVE_WEIGHT_FILE, "xb") as stream:
                    digest, raw = view.starting_evidence(stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                    weight_version = step_file_version(os.fstat(stream.fileno()))
                    folder.write(NATIVE_TOKENISER_FILE, raw, durable=True, strict=True)
                    with folder.open(NATIVE_TOKENISER_FILE, "rb") as frozen:
                        tokeniser_version = step_file_version(os.fstat(frozen.fileno()))
                    starting = _StartingEvidence(digest, (weight_version, tokeniser_version))
            except OSError as error:
                raise _publication_failure(error) from error
        return source, view.source_check(), starting

    result, = checkpoint.observe(data_dir, (checkpoint.Source(body.run_id, request),), copy)
    return result


def _dataset_details(dataset) -> dict:
    return {"id": dataset.id, "name": dataset.name, "private": dataset.private}


def _catalogue_dataset(data_dir, dataset_id):
    # Reading catalogue metadata may establish privacy without opening a linked original.
    return datasets.get_dataset(data_dir, dataset_id, max_metadata_bytes=MAX_METADATA_BYTES, verify_linked=False)


def _config(source, dataset_id):
    architecture = source["architecture"]
    config = {field.name: architecture[field.name] for field in fields(GPTConfig) if field.name != "vocab_size"}
    settings = source["settings"]
    return {
        **config, "dataset_id": dataset_id, "tokeniser_id": source["tokeniser"]["id"],
        "device": "cpu", "save_initial": True, "batch_size": min(settings["batch_size"], MAX_BATCH),
        "warmup_steps": 0, "weight_decay": settings["weight_decay"], "grad_clip": settings["grad_clip"],
        "sampling": "random", "eval_interval": SAVE_INTERVAL, "checkpoint_interval": SAVE_INTERVAL,
        "snapshot_interval": 0, "sample_prompt": "\n",
    }


def _split_preview(ids, tokeniser, context, name, expected, cancelled):
    first = []
    unknown = 0
    digest = hashlib.sha256()

    def check():
        _check_cancelled(cancelled)

    for chunk in ids.verified_chunks(name, CHUNK_IDS, check):
        if len(first) < PREVIEW_PAIRS + 1:
            first.extend(chunk[:PREVIEW_PAIRS + 1 - len(first)].tolist())
        if tokeniser.unknown_id is not None:
            unknown += int(np.count_nonzero(chunk == tokeniser.unknown_id))
        digest.update(chunk.astype("<u4", copy=False).tobytes())
    if digest.hexdigest() != expected["ids_sha256"]:
        raise mismatch("Encoded token IDs changed while making the fine-tuning preview.")

    def piece(token):
        return {"id": token, "text": tokeniser.token_text(token), "unknown": token == tokeniser.unknown_id}

    pairs = [{"position": index, "input": piece(input_id), "target": piece(target_id)}
             for index, (input_id, target_id) in enumerate(zip(first, first[1:])) if index < context]
    known_first = bool(first) and first[0] != tokeniser.unknown_id
    return {"tokens": len(ids), "unknown_tokens": unknown, "known_target_tokens": len(ids) - unknown - int(known_first),
            "first_pairs": pairs}


def _unavailable(config, split_preview, same_data):
    if not config["use_causal_mask"]:
        yield LabError("native_non_causal_source", "The saved GPT does not use a causal attention mask.",
                       "Choose a GPT that predicts each next token using only earlier inputs.", status=409)
    if same_data:
        yield LabError("native_same_data", "The selected dataset has the parent's recorded split text.",
                       "Choose a different dataset for fine-tuning.", status=409)
    for name, record in split_preview.items():
        if record["tokens"] <= config["block_size"] or record["known_target_tokens"] < config["block_size"]:
            split = "training" if name == "train" else "validation"
            yield LabError(
                "native_too_few_usable_tokens",
                f"The {split} split needs at least {config['block_size'] + 1} tokens and "
                f"{config['block_size']} known next-token targets with this dictionary.",
                "Choose a longer dataset with more tokens this tokeniser knows.", status=409,
            )


@dataclass
class _Preparation:
    view: dict
    config: dict
    inputs: "TrainInputs"
    problems: tuple[LabError, ...]
    source_check: "Callable[[], None]"
    catalogue: CatalogueReceipt
    starting: _StartingEvidence | None


def _prepare(data_dir, body, dataset, readers, stage, cancelled):
    from modellab.training.worker import prepare_inputs

    source, source_check, starting = _observe_source(data_dir, body, stage, cancelled)
    config = _config(source, body.dataset_id)
    identity = source["tokeniser"]
    ready, receipt = _ready_tokeniser(data_dir, identity["id"], identity["sha256"])
    if ready.tokeniser.vocab_size != source["architecture"]["vocab_size"] or ready.tokeniser.type != identity["type"]:
        raise _tokeniser_unavailable()
    dataset_view = _dataset_details(dataset)
    if _dataset_details(_catalogue_dataset(data_dir, body.dataset_id)) != dataset_view:
        raise _changed()
    inputs = prepare_inputs(data_dir, config, cancelled, ready=ready)
    readers.callback(inputs.close)
    evidence = inputs.measure(data_dir, config, cancelled, max_tokeniser_bytes=MAX_TOKENISER_BYTES)
    _require_current_tokeniser(data_dir, identity["id"], receipt)
    if _dataset_details(_catalogue_dataset(data_dir, body.dataset_id)) != dataset_view:
        raise _changed()
    context = config["block_size"]
    splits = {split: _split_preview(ids, ready.tokeniser, context, split, evidence["splits"][split], cancelled)
              for split, ids in (("train", inputs.train_ids), ("val", inputs.val_ids))}
    parent_inputs = source_check.input_evidence
    same_data = parent_inputs["dataset_id"] == body.dataset_id or all(
        parent_inputs["splits"][name]["text_sha256"] == evidence["splits"][name]["text_sha256"] for name in splits
    )
    problems = tuple(_unavailable(config, splits, same_data))
    privacy = {"parent_private": source_check.private, "dataset_private": dataset.private,
               "private": source_check.private or dataset.private}
    recipe = {
        "objective": OBJECTIVE, "optimiser": "fresh_adamw", "start_step": 0, "device": "cpu",
        "steps": {"min": MIN_STEPS, "max": MAX_STEPS}, "learning_rate": {"min": MIN_RATE, "max": MAX_RATE},
        "seed": {"min": 0, "max": MAX_SEED}, "batch_size": config["batch_size"], "sampling": config["sampling"],
        "unknown_tokens": "kept_in_input_and_targets", "min_known_targets_per_split": context,
        "checkpoint_interval": SAVE_INTERVAL,
    }
    bound = {
        "version": 1, "source": source, "dataset": dataset_view, "input_evidence": evidence,
        "privacy": privacy, "recipe": recipe, "parent_training_overlap": "unknown",
    }
    view = {
        **bound, "available": not problems, "split_preview": splits,
        "unavailable": [{"code": error.code, "message": error.message, "hint": error.hint} for error in problems],
        "preparation_id": None if problems else _receipt({
            **bound, "confirmed_private": body.confirm_private,
            "catalogue": [receipt.info_version, receipt.tokeniser_version],
        }),
    }
    return _Preparation(view, config, inputs, problems, source_check, receipt, starting)


def _dataset_admission(body):
    def check(info):
        if info.private and not body.confirm_private:
            raise _privacy_error()
    return check


def preview(data_dir: Path, body: PreviewRequest, cancelled) -> dict:
    try:
        with ExitStack() as readers:
            dataset = readers.enter_context(datasets.using_dataset(
                data_dir, body.dataset_id, admit=_dataset_admission(body),
                max_metadata_bytes=MAX_METADATA_BYTES, verify_linked=False,
            ))
            prepared = _prepare(data_dir, body, dataset, readers, None, cancelled)
            with storage.transfer_lock:
                prepared.source_check()
            return prepared.view
    except EncodeStopped as error:
        raise _cancelled() from error


@dataclass(frozen=True)
class NativeAdmission:
    """Worker-only authority over a checked staging directory and new input evidence."""

    stage: Path
    run_id: str
    preparation: _Preparation
    starting: _StartingEvidence
    cancelled: "Callable[[], bool]"

    def validate_record(self, evidence: dict, provenance: dict) -> None:
        view = self.preparation.view
        if (evidence != view["input_evidence"] or provenance["dataset_private"] is not view["privacy"]["dataset_private"]
                or provenance["dataset_name"] != view["dataset"]["name"]):
            raise _changed()
        # All existing readers use this flag to guard models trained on private data.
        # The lineage retains the true privacy of each input separately.
        provenance["dataset_private"] = view["privacy"]["private"]

    def publish(self, store: RunStore, config: dict) -> "RunInfo":
        """Called with the worker guard held. This rename makes the child queue-visible."""
        staged_store = RunStore(self.stage.parent.parent)
        try:
            _check_cancelled(self.cancelled)
            provisional = staged_store.create("gpt", config, run_id=self.run_id)
            with (Folder.registered(staged_store.root) as pending,
                  pending.folder(self.run_id) as child,
                  Folder.at(store.root.parent) as data, data.folder("runs") as runs):
                for name in ("config.json", "status.json"):
                    with child.open(name, "rb") as stream:
                        os.fsync(stream.fileno())
                child.fsync(strict=True)
                with storage.transfer_lock:
                    self.preparation.source_check()
                    _require_current_tokeniser(store.root.parent, config["tokeniser_id"], self.preparation.catalogue)
                    if _dataset_details(_catalogue_dataset(store.root.parent, config["dataset_id"])) != self.preparation.view["dataset"]:
                        raise _changed()
                    self.starting.check(child)
                    _check_cancelled(self.cancelled)
                    pending.rename_exclusive(self.run_id, runs, self.run_id)
                    try:
                        runs.fsync(strict=True)
                    except OSError:
                        # The scheduler guard still excludes a claim on the new name.
                        runs.rename_exclusive(self.run_id, pending, self.run_id)
                        raise
                return provisional
        except OSError as error:
            raise _publication_failure(error) from error


def start(worker: "TrainingWorker", body: StartRequest, cancelled) -> "RunInfo":
    from modellab.training.worker import NewRun, check_can_train

    worker.check_queue_room()
    data_dir = worker.data_dir
    run_id = worker.store.new_id()
    try:
        with ExitStack() as held, ExitStack() as readers:
            dataset = held.enter_context(datasets.using_dataset(
                data_dir, body.dataset_id, admit=_dataset_admission(body),
                max_metadata_bytes=MAX_METADATA_BYTES, verify_linked=False,
            ))
            with Folder.at(data_dir) as data, data.folder("runs", create=True) as runs:
                staging = held.enter_context(TemporaryDirectory(prefix=".native-fine-tuning-", dir=runs.path))
            staged_store = RunStore(Path(staging))
            stage = staged_store.root / run_id
            stage.mkdir(parents=True)
            prepared = _prepare(data_dir, body, dataset, readers, stage, cancelled)
            if prepared.problems:
                raise prepared.problems[0]
            view = prepared.view
            if view["preparation_id"] != body.preparation_id or prepared.starting is None:
                raise _changed()
            config = {
                **prepared.config, "steps": body.steps, "learning_rate": body.learning_rate, "seed": body.seed,
                NATIVE_MARKER: {
                    "version": 1, "starting_weights_sha256": prepared.starting.digest,
                    "starting_weights_bytes": view["source"]["architecture"]["parameter_bytes"],
                    **{key: view[key] for key in ("source", "dataset", "privacy", "recipe", "preparation_id",
                                                  "parent_training_overlap")},
                },
            }
            check_can_train(data_dir, "gpt", config, prepared.inputs)
            _check_cancelled(cancelled)
            # create_runs owns the readers from here on (including on queue refusal).
            readers.pop_all()
            [run] = worker.create_runs([NewRun("gpt", config, prepared.inputs, run_id=run_id,
                                              native=NativeAdmission(stage, run_id, prepared, prepared.starting, cancelled))])
            # The run is made; its environment record "when queued" (a failure is only logged).
            record_environment(data_dir, run.id, lock=worker._changed)
            return run
    except EncodeStopped as error:
        raise _cancelled() from error
    except OSError as error:
        raise _publication_failure(error) from error


def open_recorded_inputs(data_dir, config, should_stop=None):
    """Reopen the new dataset using its original matching dictionary and privacy."""
    from modellab.training.worker import prepare_inputs

    recorded = config[NATIVE_MARKER]
    dataset = _catalogue_dataset(data_dir, config["dataset_id"])
    if _dataset_details(dataset) != recorded.get("dataset"):
        raise _changed()
    identity = recorded["source"]["tokeniser"]
    if identity["id"] != config["tokeniser_id"]:
        raise _seed_changed()
    ready, _ = _ready_tokeniser(data_dir, identity["id"], identity["sha256"])
    return prepare_inputs(data_dir, config, should_stop, ready=ready)


def _read_checked(folder, name, size, sha256):
    with folder.open(name, "rb") as stream:
        before = step_file_version(os.fstat(stream.fileno()))
        if before[2] != size:
            raise _seed_changed()
        data = stream.read(size + 1)
        current = folder.lstat(name)
        if (len(data) != size or current is None or step_file_version(current) != before
                or step_file_version(os.fstat(stream.fileno())) != before or hashlib.sha256(data).hexdigest() != sha256):
            raise _seed_changed()
    return data


def initialise_model(ctx, model: GPT):
    """Install only the exact owned FP32 arrays before the fresh optimiser exists."""
    record = ctx.run.config[NATIVE_MARKER]
    seed_size = 4 * model.parameter_count()
    try:
        source = record["source"]
        architecture = source["architecture"]
        tokeniser = source["tokeniser"]
        shape = model_config(ctx.run.config, ctx.tokeniser.vocab_size)
        if (type(record["version"]) is not int or record["version"] != 1
                or not 0 < seed_size <= checkpoint.MAX_MODEL_BYTES or record["starting_weights_bytes"] != seed_size
                or any(architecture[field.name] != getattr(shape, field.name) for field in fields(GPTConfig))
                or tokeniser["id"] != ctx.run.config["tokeniser_id"]
                or not isinstance(ctx.tokeniser_bytes, bytes) or len(ctx.tokeniser_bytes) > MAX_TOKENISER_BYTES):
            raise _seed_changed()
        with (Folder.at(ctx.data_dir) as data, data.folder("runs") as runs, runs.folder(ctx.run.id) as child):
            tokeniser_bytes = _read_checked(child, NATIVE_TOKENISER_FILE, len(ctx.tokeniser_bytes), tokeniser["sha256"])
            if tokeniser_bytes != ctx.tokeniser_bytes:
                raise _seed_changed()
            weights = _read_checked(child, NATIVE_WEIGHT_FILE, seed_size, record["starting_weights_sha256"])
            with runs.folder(ctx.run.id) as current:
                if not os.path.samestat(current.stat(), child.stat()):
                    raise _seed_changed()
    except (KeyError, OSError, TypeError, AttributeError) as error:
        raise _seed_changed() from error

    offset = 0
    with torch.no_grad():
        # The writer uses the same canonical unique names. Tied parameters are
        # written and installed only once, preserving the GPT's actual alias.
        for _, param in sorted(model.named_parameters()):
            count = param.numel()
            values = np.frombuffer(weights, dtype="<f4", count=count, offset=offset).astype(np.float32, copy=True)
            param.copy_(torch.from_numpy(values).reshape(param.shape))
            offset += 4 * count
