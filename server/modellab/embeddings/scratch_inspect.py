"""Exact scratch encoder evidence shared by HTTP and the offline example."""

from dataclasses import asdict
from typing import Annotated, Literal

import torch
from pydantic import AfterValidator, Field

from modellab.text_limits import ENCODER_TEXT
from modellab.embeddings.corpus import Frozen, PassageId, QueryId, _utf8_text, inventory_digest
from modellab.embeddings.evaluation import score_queries
from modellab.errors import LabError
from modellab.model.encoder import CONTEXT, HEADS, WIDTH, compare_vectors, encode_rows, measure_padding
from modellab.training.embedding import MAX_UPDATES, replay_embedding_update
from modellab.training.embedding_input import resolve_embedding_inputs
from modellab.training.embedding_saved import (
    capture_versions, read_embedding_step, recheck_versions, require_embedding_kind, require_privacy,
)
from modellab.training.runs import RunStore

Step = Annotated[int, Field(ge=0, le=MAX_UPDATES)]
Temperature = Annotated[float, Field(ge=0.05, le=1, allow_inf_nan=False)]


class TextInput(Frozen):
    kind: Literal["text"]
    text: Annotated[str, AfterValidator(lambda value: _utf8_text(value, ENCODER_TEXT.bytes))]


class QueryInput(Frozen):
    kind: Literal["query"]
    id: QueryId


class PassageInput(Frozen):
    kind: Literal["passage"]
    id: PassageId


SourceInput = Annotated[TextInput | QueryInput | PassageInput, Field(discriminator="kind")]


class InspectRequest(Frozen):
    step: Step
    input: SourceInput
    against: SourceInput | None = None
    head: Annotated[int, Field(ge=0, lt=HEADS)] | None = None
    position: Annotated[int, Field(ge=0, lt=CONTEXT)] | None = None
    coordinate: Annotated[int, Field(ge=0, lt=WIDTH)] = 0
    pad_to: Annotated[int, Field(ge=1, le=CONTEXT)] | None = None
    confirm_private: bool = False


class ReplayRequest(Frozen):
    step: Step
    alternate_temperature: Temperature | None = None
    confirm_private: bool = False


class EvaluationRequest(Frozen):
    earlier_step: Step
    later_step: Step
    query_id: QueryId
    top_k: Annotated[int, Field(ge=1, le=10)] = 3
    confirm_private: bool = False


def _run(store, run_id, confirm_private):
    run = store.get(run_id, measure=False, recover_placed=False)
    require_embedding_kind(run)
    require_privacy(run, confirm_private)
    return run


def _input_source_url(bundle_id, kind, identity):
    collection = "queries" if kind == "query" else "passages"
    return f"/api/embeddings/bundles/{bundle_id}/{collection}/{identity}"


def _query(bundle, identity):
    query = next((item for item in bundle.queries if item.id == identity), None)
    if query is None:
        raise LabError("embedding_query_missing", "The question is not in this saved bundle.", status=404)
    return query


def _require_final_settled(run, final: bool) -> None:
    if final and run.status not in {"finished", "stopped"}:
        raise LabError("embedding_final_requires_settled", "The run must finish or stop before opening final evidence.",
                       "Choose the exact saved steps after the run has settled.", status=409)


def _source(bundle, selection):
    info = {"kind": selection.kind, "id": None, "split": None, "query_version": None, "source_url": None}
    if isinstance(selection, TextInput):
        return {**info, "text": selection.text}
    if isinstance(selection, QueryInput):
        item = _query(bundle, selection.id)
        info["query_version"] = item.version
    else:
        item = next((item for item in bundle.passages if item.id == selection.id), None)
        if item is None:
            raise LabError("embedding_passage_missing", "The passage is not in this saved bundle.", status=404)
    return {**info, "id": item.id, "text": item.text, "split": item.split,
            "source_url": _input_source_url(bundle.bundle_id, selection.kind, item.id)}


def _trace_view(info, encoding, tokeniser, output, coordinate):
    trace = output.trace
    ids = trace.ids[0].tolist()
    return {
        **info,
        "pieces": [{"id": token, "text": tokeniser.token_text(token),
                    "kind": "pad" if token == tokeniser.pad_id else "unknown" if token == tokeniser.unknown_id else "content"}
                   for token in ids],
        "mask": trace.mask[0].tolist(), "original_count": encoding.original_count,
        "kept_count": len(encoding.ids), "omitted_count": encoding.omitted_count,
        "unknown_count": len(encoding.unknown_positions), "vector_status": output.reason(0) or "valid",
        "coordinate": {"index": coordinate, "sum": float(trace.summed[0, coordinate]),
                       "count": int(trace.count[0]), "mean": float(trace.mean[0, coordinate]),
                       "norm": float(trace.norm[0]), "value": float(trace.vectors[0, coordinate])},
        "trace": trace.to_json(),
    }


def _vector(output):
    return output.vectors[0] if output.valid[0] else None


@torch.no_grad()
def inspect_saved(store: RunStore, run_id: str, request: InspectRequest) -> dict:
    """Run one selected forward and the optional padding and cosine comparisons."""
    run = _run(store, run_id, request.confirm_private)
    steps = (request.step,)
    versions = capture_versions(store, run, steps)
    selections = (request.input, request.against)
    needs_bundle = any(selection is not None and not isinstance(selection, TextInput) for selection in selections)
    try:
        live = resolve_embedding_inputs(store.root.parent, run.config["pair_bundle_id"])
    except LabError:
        if needs_bundle:
            raise
        # A manual vector can use only the saved character table and weights.
        live = None
    # Explicitly identified final questions are held back, including when used as
    # the optional second input. Ordinary text has no saved-split provenance.
    final = any(isinstance(selection, QueryInput) and _query(live.bundle, selection.id).split == "final"
                for selection in selections)
    _require_final_settled(run, final)
    verified = read_embedding_step(store, run, request.step, inputs=live, expected_version=versions[0])
    bundle = verified.inputs.bundle
    tokeniser = verified.inputs.data.tokeniser
    model = verified.state.model.eval()
    info = _source(bundle, request.input)
    encoding = tokeniser.encode(info["text"])
    padding = None
    if request.pad_to is not None:
        measured = measure_padding(model, tokeniser, info["text"], pad_to=request.pad_to,
                                   head=request.head, position=request.position)
        output = measured.padded
        padding = {"width": request.pad_to, "max_abs_difference": measured.max_abs_difference,
                   "tolerance": measured.tolerance, "within_tolerance": measured.within_tolerance,
                   "unpadded_count": int(measured.unpadded.count[0]), "padded_count": int(output.count[0])}
    else:
        output = encode_rows(model, [encoding], trace=True, head=request.head, position=request.position)
    result = _trace_view(info, encoding, tokeniser, output, request.coordinate)

    against = similarity = None
    if request.against is not None:
        other_info = _source(bundle, request.against)
        other_encoding = tokeniser.encode(other_info["text"])
        other = encode_rows(model, [other_encoding], trace=True)
        against = _trace_view(other_info, other_encoding, tokeniser, other, request.coordinate)
        compared = compare_vectors(_vector(output), _vector(other), coordinate=request.coordinate)
        similarity = {"coordinate": request.coordinate, **asdict(compared)}
    recheck_versions(store, run, steps, versions, require_same_status=final)
    return {"run_id": run.id, "step": request.step, "revision": verified.revision, "bundle_id": bundle.bundle_id,
            "tokeniser_sha256": tokeniser.sha256, "input": result, "against": against, "padding": padding,
            "similarity": similarity, "observation": verified.observation if live is not None else None}


def _update_result(update):
    return {**update.metrics(), "trace": update.trace.to_json()} if update is not None else None


def replay_saved(store: RunStore, run_id: str, request: ReplayRequest) -> dict:
    """Replay a single training update from independent copies of one full saved step."""
    run = _run(store, run_id, request.confirm_private)
    steps = (request.step,)
    versions = capture_versions(store, run, steps)
    if request.step == run.total_steps:
        raise LabError("embedding_no_next_update", "This is the last scheduled update.",
                       "Select an earlier full saved step to replay its next update.", status=409)
    inputs = resolve_embedding_inputs(store.root.parent, run.config["pair_bundle_id"])
    verified = read_embedding_step(store, run, request.step, inputs=inputs, expected_version=versions[0])
    standard, alternate = replay_embedding_update(verified.state, inputs.data,
                                                  alternate_temperature=request.alternate_temperature)
    recheck_versions(store, run, steps, versions)
    return {"run_id": run.id, "step": request.step, "revision": verified.revision, "bundle_id": inputs.bundle.bundle_id,
            "standard": _update_result(standard), "alternate": _update_result(alternate)}


def _evaluate_arm(store, run, step, version, inputs, query, top_k):
    verified = read_embedding_step(store, run, step, inputs=inputs, expected_version=version)
    rankings = score_queries(verified.state.model, inputs.data.tokeniser, inputs.bundle, (query,))
    result, = rankings.queries
    passages = {item.id: item for item in inputs.bundle.passages}
    sources = {source.id: source for source in inputs.bundle.sources}
    rows = []
    for score in result.scores[:top_k]:
        passage = passages[score.passage_id]
        scored = rankings.passages[passage.id]
        rows.append({
            "passage_id": passage.id, "cosine": score.cosine, "rank": score.rank, "grade": result.grades.get(passage.id),
            "seen_in_update": passage.id in verified.state.seen_passage_ids,
            "invalid_reason": scored.reason or score.reason, "omitted_count": scored.encoding.omitted_count,
            "unknown_count": len(scored.encoding.unknown_positions), "source_id": passage.source_id,
            "source_path": sources[passage.source_id].path, "heading_path": passage.heading_path,
            "source_url": _input_source_url(inputs.bundle.bundle_id, "passage", passage.id),
        })
    arm = {"step": step, "revision": verified.revision, "observation": verified.observation,
           "first_known_answer_rank": result.first_known_answer_rank, "encoding": rankings.encoding_counts(),
           "invalid_query_reason": result.scored_query.reason, "unranked_count": sum(s.rank is None for s in result.scores),
           "rows": rows}
    identity = {"inventory_sha256": inventory_digest(result.inventory), "inventory_count": len(result.inventory),
                "judged_count": len(result.grades), "known_answer_count": result.known_answer_count}
    return arm, identity


def evaluate_saved(store: RunStore, run_id: str, request: EvaluationRequest) -> dict:
    """Compare two exact weights on the same full fixed candidate inventory."""
    run = _run(store, run_id, request.confirm_private)
    if request.earlier_step >= request.later_step:
        raise LabError("invalid_request", "Choose an earlier and a later full saved step.", status=422)
    steps = (request.earlier_step, request.later_step)
    versions = capture_versions(store, run, steps)
    inputs = resolve_embedding_inputs(store.root.parent, run.config["pair_bundle_id"])
    query = _query(inputs.bundle, request.query_id)
    _require_final_settled(run, query.split == "final")
    # Each arm disposes of its restored weights before the other arm is read.
    earlier, identity = _evaluate_arm(store, run, steps[0], versions[0], inputs, query, request.top_k)
    later, _ = _evaluate_arm(store, run, steps[1], versions[1], inputs, query, request.top_k)
    recheck_versions(store, run, steps, versions, require_same_status=query.split == "final")
    query_detail = {"id": query.id, "version": query.version, "text": query.text, "split": query.split,
                    "coverage": query.coverage, "answer_status": query.answer_status,
                    "source_url": _input_source_url(inputs.bundle.bundle_id, "query", query.id)}
    return {"run_id": run.id, "bundle_id": inputs.bundle.bundle_id, "query": query_detail,
            **identity, "held_back": query.split == "final", "earlier": earlier, "later": later}
