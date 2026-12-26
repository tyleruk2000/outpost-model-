"""Connect saved retrieval evidence to exact inputs and immutable answer attempts."""
from datetime import UTC, datetime
import time
from uuid import uuid4
from .recovery import pending_attempt

from modellab.errors import LabError

from .generation_types import CompareRequest, Comparison, PromptRequest
from .native import native_generate, native_preview
from .prompts import INSTRUCTIONS, assemble_text, digest, marker_check
from .service import WorkStopped
from .source import private_confirmation
from .types import WorkError


def checked_selection(service, body):
    """The saved search, its snapshot and the chosen passages, checked to match each other,
    to have their privacy confirmed and to be ranked results chosen once each."""
    search = service.store.load("searches", body.search_id)
    snapshot = service.store.load("snapshots", search.snapshot_id)
    if snapshot.digest != search.snapshot_digest:
        raise LabError("knowledge_source_changed", "The saved search and document snapshot do not match.",
                       "Prepare and search the documents again.", 409)
    if (snapshot.private or search.private) and not body.confirm_private:
        raise private_confirmation()
    eligible = {item.chunk_id for item in search.candidates if item.rank is not None}
    ids = body.selected_chunk_ids
    if len(set(ids)) != len(ids) or not set(ids).issubset(eligible):
        raise LabError("knowledge_selection_invalid", "Choose each passage once from this saved search's ranked results.",
                       "Reopen the search and select its matching passages.", 422)
    chunks = {chunk.id: chunk for chunk in snapshot.chunks}
    return search, snapshot, [{"id": identifier, "text": chunks[identifier].text} for identifier in ids]


def _ollama_preview(provider, body, question, chunks, check_stop):
    from .ollama import chat_payload
    if body.mode == "with_without" and not chunks:
        raise LabError("knowledge_no_evidence", "Select a passage before comparing RAG answers.",
                       "Search again, or deliberately choose a model-only answer.", 409)
    model = body.model
    identity = provider.describe(model.model, model.digest, check_stop=check_stop)
    settings = body.generation.model_dump()
    settings["max_new_tokens"] = settings["max_new_tokens"] or 256
    arms = []
    for name, selected in [("without_passages", [])] + ([("with_passages", chunks)] if body.mode == "with_without" else []):
        text, segments = assemble_text(question, selected)
        messages = [{"role": "system", "content": INSTRUCTIONS.rstrip()},
                    {"role": "user", "content": text[len(INSTRUCTIONS):]}]
        payload = chat_payload(model.model, messages, settings, identity)
        arms.append({"name": name, "text": text, "segments": segments, "messages": messages,
                     "payload": payload, "included_chunk_ids": [c["id"] for c in selected], "omitted_chunks": [],
                     "context": {"fit": "unverified", "capacity": settings["num_ctx"],
                                 "input_tokens": None, "output_budget": settings["max_new_tokens"],
                                 "tokenisation": "provider_internal_unknown", "strict_through_output": False}})
    return {"model": model.model_dump(), "identity": identity, "question": question, "mode": body.mode,
            "generation": settings, "arms": arms, "weights_change": False}


def prompt_preview(service, provider, body: PromptRequest, *, check_stop=lambda: None):
    check_stop()
    search, snapshot, chunks = checked_selection(service, body)
    if not search.question.strip():
        raise LabError("knowledge_question", "Enter a question before asking the model.",
                       "Run a search with your question first.", 422)
    if body.model.kind == "native":
        inner = native_preview(service.data_dir, body.model, search.question, chunks, body.generation,
                               body.window_policy, body.confirm_private, body.mode,
                               policy_fallback=body.allow_policy_fallback, check_stop=check_stop)
    else:
        inner = _ollama_preview(provider, body, search.question, chunks, check_stop)
    preview = {**inner, "snapshot_id": snapshot.id, "snapshot_digest": snapshot.digest,
               "search_id": search.id, "search_digest": search.digest,
               "selected_chunk_ids": list(body.selected_chunk_ids), "provider_preview_digest": inner.get("digest"),
               "source_map": chunks, "private": True,
               "privacy_reason": "Saved questions and generated replies may contain private information."}
    preview.pop("digest", None)
    preview["digest"] = digest(preview)
    check_stop()
    return preview


def _terminal(body, preview, arms, state, error=None, identifier=None, measurements=None):
    return Comparison.seal(id=identifier or uuid4().hex,snapshot_id=preview["snapshot_id"], search_id=body.search_id, private=True,
                           state=state, created_at=datetime.now(UTC).isoformat(), preview=preview,
                           arms=tuple(arms), error=error, measurements=measurements or {})


def cancelled_comparison(result):
    fields = result.model_dump(exclude={"digest", "schema_version"})
    fields["state"] = "cancelled"
    # Completed arms remain accurate; the overall attempt lost the publication race.
    fields["arms"] = tuple(fields["arms"])
    return Comparison.seal(**fields)


def expired_comparison(result):
    fields = result.model_dump(exclude={"digest", "schema_version"})
    fields.update(state="failed", arms=tuple(fields["arms"]), error=WorkError(
        code="knowledge_work_deadline", message="The comparison exceeded its 180-second limit before publication.",
        hint="Completed output is retained. Use a shorter output allowance for another comparison."))
    return Comparison.seal(**fields)


def compare_work(service, provider, body: CompareRequest, control):
    """Partial output survives interruption, but is never labelled a complete reply."""
    preview_started = time.perf_counter()
    preview = prompt_preview(service, provider, body, check_stop=control.check_stop)
    measurements = {"input_preview_wall_ms": (time.perf_counter() - preview_started) * 1000}
    if preview["digest"] != body.expected_prompt_digest:
        raise LabError("knowledge_prompt_changed", "The model input or selected model changed after preview.",
                       "Preview the exact input again before generating.", 409)
    interrupted = _terminal(body, preview, [], "failed", WorkError(
        code="knowledge_interrupted", message="The process stopped before this comparison was published.",
        hint="The original input is saved. Any unfinished output was not recovered; generation was not repeated."),
                            measurements=measurements)
    control.enter_context(pending_attempt(service.store, interrupted))
    control.recovery_record(interrupted.id)
    arms = []
    partial = {}
    def native_piece(name, event):
        arm = partial.setdefault(name, {"name": name, "state": "running", "events": [], "output_ids": [],
                                       "output": "", "identity_verified_after": False})
        arm["events"].append(event)
        arm["output_ids"].append(event["token"]["id"])
        arm["output"] = event["output_so_far"]

    def native_arm(arm):
        arms.append({**arm, "identity_verified_after": False})
        partial.pop(arm["name"], None)
        control.progress("generating_answers", len(arms), len(preview["arms"]))

    try:
        control.progress("generating_answers", 0, len(preview["arms"]))
        if body.model.kind == "native":
            result = native_generate(service.data_dir, body.model, preview["question"], preview["source_map"],
                                     body.generation, body.window_policy, body.confirm_private, body.mode,
                                     preview["provider_preview_digest"], policy_fallback=body.allow_policy_fallback,
                                     check_stop=control.check_stop,
                                     on_piece=native_piece, on_arm=native_arm)
            arms = [{**arm, "identity_verified_after": True} for arm in result["arms"]]
            partial.clear()
        else:
            for source_arm in preview["arms"]:
                control.check_stop()
                name = source_arm["name"]
                arm = {"name": name, "state": "running", "output": "", "thinking": "",
                       "identity_verified_after": False}
                partial[name] = arm
                def piece(value):
                    arm["output"] += value["content"]
                    arm["thinking"] += value["thinking"]
                wall = time.perf_counter()
                result = provider.generate(body.model.model, body.model.digest, source_arm["messages"],
                                           preview["generation"], check_stop=control.check_stop,
                                           on_piece=piece, deadline=control.deadline,
                                           expected_payload=source_arm["payload"], expected_identity=preview["identity"])
                result["metrics"] = {**result["metrics"], "lab_wall_ms": (time.perf_counter() - wall) * 1000}
                # The actual payload and identity must still be the ones previewed.
                if result["payload"] != source_arm["payload"] or result["identity"] != preview["identity"]:
                    raise LabError("knowledge_provider_changed", "The provider's submitted input or model metadata changed.",
                                   "The partial answer is retained; preview again before comparing.", 409)
                arms.append({**result, "name": name, "state": "complete", "identity_verified_after": True,
                             "markers": marker_check(result["output"], source_arm["included_chunk_ids"])})
                partial.pop(name)
                control.progress("generating_answers", len(arms), len(preview["arms"]))
        control.check_stop()
        return _terminal(body, preview, arms, "complete", identifier=interrupted.id, measurements=measurements)
    except Exception as error:
        state = "cancelled" if isinstance(error, WorkStopped) or control.stopped else "failed"
        for arm in partial.values():
            arms.append({**arm, "state": state})
        detail = (None if isinstance(error, WorkStopped) else
                  WorkError(code=error.code, message=error.message, hint=error.hint) if isinstance(error, LabError) else
                  WorkError(code="knowledge_generation_failed", message="Generation could not finish.",
                            hint="The partial output is retained. Check the model and try again."))
        return _terminal(body, preview, arms, state, detail, interrupted.id, measurements)
