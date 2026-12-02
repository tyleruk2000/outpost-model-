"""Exact public practice requests and bounded local answer observations."""
from time import monotonic, perf_counter

from modellab.errors import LabError

from .limits import EXPERIMENT_SECONDS
from .ollama import chat_payload
from .practice_lesson import INPUT_SHA, build_snapshot, fixture_inputs, grades_for, inventory_for
from .prompts import assemble_text, digest, marker_check


def _arm(name, instructions, selected, case, chunks, model, settings, identity, missing=None):
    if missing is not None:
        return {"name": name, "state": "unavailable", "reason": missing}
    text, sections = assemble_text(case["question"], [chunks[key] for key in selected], instructions=instructions)
    messages = [{"role": "system", "content": instructions.rstrip()}, *case["history"],
                {"role": "user", "content": text[len(instructions):]}]
    markers = [{"marker": index, **chunks[key]} for index, key in enumerate(selected, 1)]
    return {
        "name": name, "state": "ready", "chunk_ids": selected, "source_map": markers,
        "segments": sections, "text": text, "messages": messages,
        "payload": chat_payload(model["model"], messages, settings, identity),
    }


def answer_preview(search, provider, *, check_stop=lambda: None):
    """Resolve the fixed input, then show every exact request before generation."""
    fixture = fixture_inputs()
    if search["input_sha256"] != INPUT_SHA:
        raise LabError("practice_search_changed", "These saved results used different practice inputs.", status=409)
    if search["rewrite"]["status"] == "needs_subject":
        raise LabError("practice_needs_subject", "This follow-up has two possible subjects.",
                       "Read its earlier message and choose a case with a named subject.", 409)
    case = next(row for row in fixture["cases"] if row["id"] == search["case"]["id"])
    if case != search["case"]:
        raise LabError("practice_search_changed", "The fixed question or earlier message changed.", status=409)
    snapshot = build_snapshot(fixture)
    if search["snapshot_digest"] != snapshot.digest or search["inventory"] != inventory_for(snapshot, fixture):
        raise LabError("practice_search_changed", "The fixed source notes or passage offsets changed.", status=409)
    selected_search = search["resolved"] or search["original"]
    fused_rows = selected_search["fusion"]["rows"] if selected_search and selected_search["fusion"] else []
    reranked = selected_search["rerank"]["rows"] if selected_search and selected_search["rerank"] else []
    fused = [row["id"] for row in fused_rows if row["rank"] is not None][:fixture["context_passages"]]
    context = search["context_ids"]
    if context != [row["id"] for row in reranked][:fixture["context_passages"]]:
        raise LabError("practice_search_changed", "The fixed selected passages changed.", status=409)
    check_stop()
    model, settings = fixture["model"], fixture["generation"]
    identity = provider.describe(model["model"], model["digest"], check_stop=check_stop)
    if identity["digest"] != model["digest"] or identity["version"] != "0.40.16":
        raise LabError("practice_model_changed", "This fixed comparison uses the reviewed Qwen model and Ollama runtime.",
                       "Open the recorded example or check the exact local tools.", 409)
    public_chunks = {row["id"]: row for row in search["inventory"]}
    known = grades_for(search)["rubric"]["supporting_ids"][:1]
    baseline, strict = fixture["prompt"], fixture["strict_prompt"]
    no_ranked = "No selected retrieved passages are available." if not context else None
    arms = [
        _arm("question_only", baseline, [], case, public_chunks, model, settings, identity),
        _arm("fused_context", baseline, fused, case, public_chunks, model, settings, identity,
             "No fused passages are available." if not fused else None),
        _arm("retrieved", baseline, context, case, public_chunks, model, settings, identity, no_ranked),
        _arm("known_support", baseline, known, case, public_chunks, model, settings, identity,
             "The fixed rubric declares no supporting passage for this question." if not known else None),
        _arm("strict_context", strict, context, case, public_chunks, model, settings, identity, no_ranked),
        _arm("without_evidence", strict, [], case, public_chunks, model, settings, identity),
    ]
    preview = {"version": 1, "case_id": case["id"], "model": model, "identity": identity,
               "settings": settings, "search_digest": digest(search), "arms": arms,
               "unavailable": {"provider_token_positions": None, "local_model_rss_bytes": None}}
    check_stop()
    return {**preview, "digest": digest(preview)}


def answer_trial(search, provider, expected_digest, *, check_stop=lambda: None):
    """Generate only the reviewed fixed requests and retain failed or partial output."""
    preview = answer_preview(search, provider, check_stop=check_stop)
    if preview["digest"] != expected_digest:
        raise LabError("practice_prompt_changed", "The exact answer input or model changed after preview.",
                       "Open the reviewed requests again before comparing answers.", 409)
    identity, model, settings = preview["identity"], preview["model"], preview["settings"]
    supportive = set(grades_for(search)["rubric"]["supporting_ids"])
    deadline = monotonic() + EXPERIMENT_SECONDS
    observations = []
    stopped = False
    for arm in preview["arms"]:
        name = arm["name"]
        if arm["state"] != "ready":
            observations.append(arm)
            continue
        if stopped:
            observations.append({"name": name, "state": "unavailable", "reason": "An earlier local request stopped."})
            continue
        collected = {"output": "", "thinking": ""}

        def on_piece(piece):
            collected["output"] += piece["content"]
            collected["thinking"] += piece["thinking"]

        began = perf_counter()
        try:
            check_stop()
            result = provider.generate(model["model"], model["digest"], arm["messages"], settings,
                                       expected_payload=arm["payload"], expected_identity=identity,
                                       check_stop=check_stop, on_piece=on_piece, deadline=deadline)
            # Provider guards also verify destination, exact payload and installed digest.
            check_stop()
            markers = marker_check(result["output"], arm["chunk_ids"])
            observations.append({
                "name": name, "state": "complete", "output": result["output"], "thinking": result["thinking"],
                "done_reason": result["done_reason"], "context": result["context"], "metrics": result["metrics"],
                "wall_ms": (perf_counter() - began) * 1000, "markers": markers,
                "cited_supporting_ids": [hit["chunk_id"] for hit in markers["valid"] if hit["chunk_id"] in supportive],
                "contains_supporting_input": bool(supportive.intersection(arm["chunk_ids"])),
                "quality_review": "unreviewed",
            })
        except LabError as error:
            stopped = True
            observations.append({"name": name, "state": "failed", **collected, "error": error.code,
                                 "wall_ms": (perf_counter() - began) * 1000})
    return {"state": "failed" if stopped else "complete", "preview": preview, "arms": observations}
