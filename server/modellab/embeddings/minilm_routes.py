"""The explicit local setup, inspection, evaluation and export actions for MiniLM."""

import hashlib
import os
import re
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Path as ApiPath, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab import storage
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.embeddings.corpus import canonical
from modellab.embeddings.optional import MiniLMEncoderSession, setup_status, verify_local_setup
from modellab.errors import LabError
from modellab.minilm_session_protocol import MAX_EVALUATION_OUTPUT, MAX_INSPECT_INPUT, MAX_INSPECT_OUTPUT, decode_object
from modellab.training.minilm_input import (
    BASE_WEIGHTS_SHA256, MiniLMSettings, Sha256, prepare_minilm_inputs, read_embedded_projection, recorded_evidence,
    require_private_confirmation,
)
from modellab.training.minilm_saved import (
    checkpoint_receipt, read_artifact, recheck_checkpoint, stage_checkpoint, validate_compact_evaluation,
)
from modellab.training.runs import require_full_checkpoint

router = APIRouter(prefix="/api/embeddings/minilm")
_BASE_REQUEST = "000000000000"
_LIMIT_LINEAGE = 64 * 1024
_INLINE_PASSAGES = 12
SavedStep = Annotated[int, ApiPath(ge=0, le=120)]
_ASSET_NAMES = {"config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
                "sentence_bert_config.json", "config_sentence_transformers.json", "modules.json",
                "1_Pooling/config.json", "README.md", "model.safetensors"}


class CheckedInput(BaseModel):
    """Strict boundary for explicit actions and their expected checkpoint revisions."""

    model_config = ConfigDict(extra="forbid", strict=True)


class TracePosition(CheckedInput):
    """Select one actually measured position from the pinned FP32 encoder."""

    stretch: Annotated[int, Field(ge=0, le=196)] = 0
    layer: Annotated[int, Field(ge=0, le=5)] = 0
    head: Annotated[int, Field(ge=0, le=11)] = 0
    position: Annotated[int, Field(ge=0, le=255)] = 1  # the first word piece after [CLS], as the page starts
    coordinate: Annotated[int, Field(ge=0, le=383)] = 0

    def command(self) -> list[int]:
        """Forward the selection in the exact order of the optional reader."""
        return [self.stretch, self.layer, self.head, self.position, self.coordinate]


class BaseInspection(CheckedInput):
    """Text and exact position selected by the learner."""

    text: str = Field(max_length=50_000)
    trace: TracePosition | None = None


class SavedSelection(CheckedInput):
    """Bind each explicit open to the revision the person selected."""

    expected_revision: Sha256
    confirm_private: bool = False


class SavedInspection(SavedSelection, BaseInspection):
    """Text and position to inspect on the exact selected saved encoder."""


class EvaluationSelection(SavedSelection):
    """Optionally return one question's ranked candidates and compare step zero."""

    compare_base: bool = False
    query_id: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,95}$")] | None = None


def _bad_artifact():
    return LabError("minilm_protocol", "MiniLM did not return the expected saved evidence.",
                    "Reopen the exact saved step and try again.", status=503)


def _kind_error():
    return LabError("ability_unavailable", "Only the MiniLM encoder supplies this observation.",
                    "Choose a MiniLM run in Embeddings.", status=409)


def _known_run(request, run_id):
    store = request.app.state.worker.store
    run = store.get_for_inspection(run_id)
    if run.kind != "minilm":
        raise _kind_error()
    settings, evidence = recorded_evidence(run.config)
    return store, run, settings, evidence


def _selection(request, run_id, step, body):
    store, run, settings, evidence = _known_run(request, run_id)
    require_full_checkpoint(run, step)
    require_private_confirmation(evidence.private, body.confirm_private)
    expected = evidence.identity_for(run.id, step)
    receipt = checkpoint_receipt(store, run.id, expected)
    if receipt.sha256 != body.expected_revision:
        raise LabError("minilm_checkpoint_changed", "The selected MiniLM saved revision changed.",
                       "Choose the saved step and check its current revision.", status=409)
    return store, run, settings, evidence, receipt


def _checkpoint_args(receipt, confirm_private):
    return {"identity": receipt.identity.model_dump(), "sha256": receipt.sha256, "confirm_private": confirm_private}


def _stage_text(root, text):
    try:
        raw = canonical({"text": text})
    except (ValueError, UnicodeError):
        raise LabError("minilm_selection", "Supply valid Unicode text for MiniLM inspection.", status=422) from None
    if len(raw) > MAX_INSPECT_INPUT:
        raise LabError("minilm_selection", "Use a smaller text for MiniLM inspection.", status=413)
    with Folder.anchored(root) as folder, folder.open("inspect-input.json", "xb", permissions=0o600) as output:
        output.write(raw)


def _json_result(root, name, result, limit):
    if result.keys() != {"artifact"}:
        raise _bad_artifact()
    observation = read_artifact(root, name, result["artifact"], limit)
    if type(observation.get("version")) is not int or observation["version"] != 1:
        raise _bad_artifact()
    return observation


def _check_trace(report, expected):
    observed = report.get("observation")
    if type(observed) is not dict or "trace" not in observed:
        raise _bad_artifact()
    trace = observed["trace"]
    if expected is None:
        if trace is not None:
            raise _bad_artifact()
    else:
        chosen = trace.get("selection") if type(trace) is dict else None
        if (type(chosen) is not dict or any(type(index) is not int for index in chosen.values())
                or chosen != expected.model_dump()):
            raise _bad_artifact()


@router.get("/setup")
def setup(request: Request) -> dict:
    """Describe the local prerequisites without starting MiniLM or contacting a network."""
    return setup_status(request.app.state.data_dir)


@router.post("/verify")
def verify_setup(request: Request) -> dict:
    """Explicitly check the separate interpreter and exact pinned base files."""
    return verify_local_setup(request.app.state.data_dir)


@router.post("/prepare")
def prepare(request: Request, body: MiniLMSettings) -> dict:
    """Check the actual selected corpus for the supported MiniLM training shape."""
    checked = prepare_minilm_inputs(request.app.state.data_dir, body)
    return checked.evidence.model_dump(exclude={"identity"})


@router.get("/runs/{run_id}")
def saved_steps(request: Request, run_id: str) -> dict:
    """List committed MiniLM step identities without opening their numerical payloads."""
    store, run, settings, evidence = _known_run(request, run_id)
    steps = []
    for step in run.checkpoints:
        item = checkpoint_receipt(store, run.id, evidence.identity_for(run.id, step))
        steps.append({"step": step, "revision": item.sha256, "size": item.size,
                      "evaluation_sha256": item.evaluation_sha256})
    return {"run_id": run.id, "base_id": settings.base_id, "archived": run.archived, "private": evidence.private,
            "steps": steps, "input": evidence.model_dump(exclude={"identity"})}


@router.post("/inspect-base")
def inspect_base(request: Request, body: BaseInspection) -> dict:
    """Read real encoder states from the explicitly verified untouched base."""
    with MiniLMEncoderSession(request.app.state.data_dir, _BASE_REQUEST) as session:
        _stage_text(session.root, body.text)
        result = session.exchange("inspect_base", 0, {"trace": body.trace.command() if body.trace else None})
        observation = _json_result(session.root, "inspection.json", result, MAX_INSPECT_OUTPUT)
        session.exchange("close", 0)
    if observation.get("step") != 0 or observation.get("base_weights_sha256") != BASE_WEIGHTS_SHA256:
        raise _bad_artifact()
    _check_trace(observation, body.trace)
    return {**observation, "revision": BASE_WEIGHTS_SHA256}


@router.post("/runs/{run_id}/steps/{step}/inspect")
def inspect_saved(request: Request, run_id: str, step: SavedStep, body: SavedInspection) -> dict:
    """Match the chosen exact checkpoint to the measured FP32 states."""
    store, run, settings, evidence, receipt = _selection(request, run_id, step, body)
    with MiniLMEncoderSession(request.app.state.data_dir, run.id) as session:
        stamp = stage_checkpoint(store, run, step, session.root / "read-checkpoint.safetensors", receipt.identity, session.check_live)
        if stamp.receipt != receipt:
            raise _bad_artifact()
        _stage_text(session.root, body.text)
        result = session.exchange("inspect_checkpoint", step,
                                  {**_checkpoint_args(receipt, body.confirm_private),
                                   "trace": body.trace.command() if body.trace else None})
        observation = _json_result(session.root, "inspection.json", result, MAX_INSPECT_OUTPUT)
        read_embedded_projection(session.root, settings, evidence)
        session.exchange("close", step)
        recheck_checkpoint(store, run, stamp)
    lineage = observation.get("lineage")
    if (observation.get("step") != step or type(lineage) is not dict
            or lineage.get("identity") != receipt.identity.model_dump() or lineage.get("checkpoint_sha256") != receipt.sha256):
        raise _bad_artifact()
    _check_trace(observation, body.trace)
    return {**observation, "revision": receipt.sha256}


@router.post("/runs/{run_id}/steps/{step}/evaluate")
def evaluate_saved(request: Request, run_id: str, step: SavedStep, body: EvaluationSelection) -> dict:
    """Measure rank and grade coverage on the archived train and validation inventories."""
    store, run, settings, evidence, receipt = _selection(request, run_id, step, body)
    with MiniLMEncoderSession(request.app.state.data_dir, run.id) as session:
        stamp = stage_checkpoint(store, run, step, session.root / "read-checkpoint.safetensors", receipt.identity, session.check_live)
        if stamp.receipt != receipt:
            raise _bad_artifact()
        comparison = None
        if body.compare_base:
            comparison = stage_checkpoint(store, run, 0, session.root / "compare-checkpoint.safetensors",
                                          evidence.identity_for(run.id, 0), session.check_live)
        reference = None if comparison is None else _checkpoint_args(comparison.receipt, body.confirm_private)
        result = session.exchange("evaluate_checkpoint", step,
                                  {**_checkpoint_args(receipt, body.confirm_private), "reference": reference})
        measured = _json_result(session.root, "full-evaluation.json", result, MAX_EVALUATION_OUTPUT)
        projection = read_embedded_projection(session.root, settings, evidence)
        session.exchange("close", step)
        recheck_checkpoint(store, run, stamp)
        if comparison is not None:
            recheck_checkpoint(store, run, comparison)
    frozen = decode_object(projection.selection_json)["evaluation"]
    questions = {item["id"]: item for item in frozen["queries"]}
    current = _checked_ranks(measured, receipt, run, questions)
    query_id = body.query_id if body.query_id is not None else next(iter(questions), None)
    if query_id is not None and query_id not in questions:
        raise LabError("minilm_query_not_found", "This question is not in the saved evaluation inventory.",
                       "Choose a measured question in this run.", status=404)
    ranking = measured["rankings"].get(query_id)
    payload = {"compact": measured["compact"], "query_id": query_id, "ranking": ranking,
               "evidence": _rank_text(projection.bundle_id, frozen, questions.get(query_id), ranking)}
    if comparison is not None:
        reference = measured.get("reference")
        previous = _checked_ranks(reference, comparison.receipt, run, questions)
        paired = _paired_ranks(questions, current, previous, measured["compact"]["splits"])
        if canonical(measured.get("paired")) != canonical(paired):
            raise _bad_artifact()
        payload["reference"] = {"compact": reference["compact"], "query_id": query_id,
                                "ranking": reference["rankings"].get(query_id)}
        payload["paired"] = paired
        payload["reference_revision"] = comparison.receipt.sha256
    return {**payload, "revision": receipt.sha256, "step": step}


def _known_answer(question):
    return question["answer_status"] != "declared_no_answer" and any(grade >= 2 for grade in question["grades"].values())


def _checked_ranks(measured, receipt, run, questions):
    if (type(measured) is not dict or canonical(measured.get("identity")) != canonical(receipt.identity.model_dump())
            or measured.get("recorded_evaluation_sha256") != receipt.evaluation_sha256
            or type(rankings := measured.get("rankings")) is not dict or rankings.keys() != questions.keys()):
        raise _bad_artifact()
    compact = measured.get("compact")
    try:
        validate_compact_evaluation(compact, run, receipt.identity)
    except LabError:
        raise _bad_artifact() from None
    known = {split: 0 for split in compact["splits"]}
    facts = {row["query_id"]: (split, row) for split, part in compact["splits"].items() for row in part["queries"]}
    if facts.keys() != questions.keys():
        raise _bad_artifact()
    first = {}
    for query_id, question in questions.items():
        split, row = facts[query_id]
        first[query_id] = first_rank = _check_ranking(question, rankings[query_id])
        if (split != question["split"] or row["query_version"] != question["version"]
                or row["inventory_count"] != len(question["inventory_ids"])
                or row["judged_count"] != len(question["grades"]) or row["first_known_answer_rank"] != first_rank):
            raise _bad_artifact()
        known[split] += _known_answer(question)
    if any(part["known_answer_queries"] != known[split] for split, part in compact["splits"].items()):
        raise _bad_artifact()
    return first


def _check_ranking(question, ranking):
    inventory = set(question["inventory_ids"])
    if (type(ranking) is not dict or ranking.keys() != {"split", "query_version", "answer_status", "rows"}
            or type(ranking["query_version"]) is not int or ranking["query_version"] != question["version"]
            or ranking["split"] != question["split"] or ranking["answer_status"] != question["answer_status"]
            or type(rows := ranking["rows"]) is not list or len(rows) != len(inventory)):
        raise _bad_artifact()
    order = None
    first = None
    has_answer = question["answer_status"] != "declared_no_answer"
    for index, row in enumerate(rows, 1):
        if type(row) is not dict or row.keys() != {"id", "grade", "rank", "score", "reason"}:
            raise _bad_artifact()
        passage, grade, rank, score, reason = (row[key] for key in ("id", "grade", "rank", "score", "reason"))
        if (type(passage) is not str or passage not in inventory or (grade is not None and type(grade) is not int)
                or grade != question["grades"].get(passage)):
            raise _bad_artifact()
        inventory.remove(passage)
        if score is None:
            if rank is not None or reason not in ("invalid_query", "invalid_passage"):
                raise _bad_artifact()
        elif (type(score) not in (float, int) or not -1.00001 <= score <= 1.00001
              or type(rank) is not int or rank != index or reason is not None):
            raise _bad_artifact()
        key = (score is None, 0 if score is None else -score, passage)
        if order is not None and key <= order:
            raise _bad_artifact()
        order = key
        if first is None and has_answer and rank is not None and grade in (2, 3):
            first = rank
    return first


def _rank_text(bundle_id, frozen, question, ranking):
    if question is None:
        return None
    ids = {row["id"] for row in ranking["rows"][:_INLINE_PASSAGES]}
    passages = {row["id"]: row["text"] for row in frozen["passages"] if row["id"] in ids}
    return {"bundle_id": bundle_id, "question": question["text"], "passages": passages}


def _paired_ranks(questions, current, previous, splits):
    totals = {split: {"wins": 0, "ties": 0, "losses": 0} for split in splits}
    for query_id, question in questions.items():
        if not _known_answer(question):
            continue
        missing = len(question["inventory_ids"]) + 1
        old, new = previous[query_id] or missing, current[query_id] or missing
        totals[question["split"]]["wins" if new < old else "losses" if new > old else "ties"] += 1
    return totals


def _hash_file(directory, name, size):
    file = CompletedFile.capture(directory, name)
    if file.size != size:
        raise _bad_artifact()
    digest = file.sha256(1024**2, lambda _: None)
    file.check(directory.lstat(name))
    return digest


def _verify_export(folder, result, receipt):
    if result.keys() != {"id", "lineage_sha256"}:
        raise _bad_artifact()
    export_id = result["id"]
    lineage = CompletedFile.capture(folder, "lineage.json")
    if not 0 < lineage.size <= _LIMIT_LINEAGE:
        raise _bad_artifact()
    with lineage.open() as stream:
        raw = stream.read(_LIMIT_LINEAGE + 1)
    lineage.check(folder.lstat("lineage.json"))
    if hashlib.sha256(raw).hexdigest() != result["lineage_sha256"]:
        raise _bad_artifact()
    record = decode_object(raw)
    identity = receipt.identity
    if (record.get("id") != export_id or record.get("checkpoint_sha256") != receipt.sha256
            or record.get("step") != identity.step or record.get("run_id") != identity.run_id
            or record.get("bundle_id") != identity.bundle_id or record.get("version") != 1
            or type(files := record.get("files")) is not dict or files.keys() != _ASSET_NAMES):
        raise _bad_artifact()
    for member, spec in files.items():
        if (type(spec) is not dict or spec.keys() != {"size", "sha256"} or type(spec["size"]) is not int
                or not 0 < spec["size"] <= 96 * 1024**2):
            raise _bad_artifact()
        if "/" in member:
            with folder.folder("1_Pooling") as pooling:
                digest = _hash_file(pooling, "config.json", spec["size"])
        else:
            digest = _hash_file(folder, member, spec["size"])
        if digest != spec["sha256"]:
            raise _bad_artifact()


@router.post("/runs/{run_id}/steps/{step}/export")
def export_saved(request: Request, run_id: str, step: SavedStep, body: SavedSelection) -> dict:
    """Save a checked FP32 inference export in the lab's private managed data directory."""
    return _export_for_step(request, run_id, step, body)


def _export_for_step(request, run_id, step, body, *, reuse=False):
    store, run, settings, evidence, receipt = _selection(request, run_id, step, body)
    if step == 0:
        raise LabError("minilm_no_update", "Choose a MiniLM checkpoint saved after an update.", status=409)
    data_dir = Path(request.app.state.data_dir)
    with MiniLMEncoderSession(data_dir, run.id) as session:
        stamp = stage_checkpoint(store, run, step, session.root / "read-checkpoint.safetensors", receipt.identity, session.check_live)
        if stamp.receipt != receipt:
            raise _bad_artifact()
        result = session.exchange("export", step, _checkpoint_args(receipt, body.confirm_private))
        read_embedded_projection(session.root, settings, evidence)
        session.exchange("close", step)
        export_id = result.get("id")
        if type(export_id) is not str or not re.fullmatch(r"all-minilm-l6-v2-tuned-[0-9a-f]{64}", export_id):
            raise _bad_artifact()
        try:
            with Folder.anchored(session.root) as job, job.folder("tuned") as tuned, tuned.folder(export_id) as staged:
                _verify_export(staged, result, receipt)
                with storage.transfer_lock, Folder.at(data_dir) as data:
                    session.check_live()
                    recheck_checkpoint(store, run, stamp)
                    try:
                        data.mkdir("minilm-exports")
                    except FileExistsError:
                        pass
                    with data.folder("minilm-exports") as destination:
                        try:
                            tuned.rename_exclusive(export_id, destination, export_id)
                        except FileExistsError:
                            if not reuse:
                                raise
                            with destination.folder(export_id) as existing:
                                _verify_export(existing, result, receipt)
                        else:
                            with destination.folder(export_id) as published:
                                if not os.path.samestat(staged.stat(), published.stat()):
                                    raise _bad_artifact()
                            destination.fsync(strict=True)
        except FileExistsError:
            raise LabError("minilm_export_exists", "This exact MiniLM inference export is already saved.", status=409) from None
        except (OSError, ValueError):
            raise _bad_artifact() from None
    return {"id": export_id, "lineage_sha256": result["lineage_sha256"], "folder": "minilm-exports/" + export_id,
            "run_id": run.id, "step": step, "revision": receipt.sha256}
