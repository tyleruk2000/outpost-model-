"""Two recorded continuations from one exact, temporary CPU GPT state."""
import json
import time
from dataclasses import asdict

import torch

from modellab.errors import LabError
from modellab.generation_limits import KNOWLEDGE_NATIVE_NEW_TOKENS
from modellab.inspect import checkpoint
from modellab.inspect.model_prompt_forward import check_model_limits, forward_macs, materialise_eval
from modellab.model.sampling import generate
from modellab.tokenisers.compare import encode_arm
from modellab.knowledge.generation_types import GenerationSettings, NativeModel
from modellab.knowledge.prompts import assemble_text, digest, marker_check

MAX_INPUT_BYTES = 64 * 1024
MAX_NATIVE_TOKENS = KNOWLEDGE_NATIVE_NEW_TOKENS
MAX_WORK_MACS = 600_000_000


def _problem(code, message, hint="Choose a shorter question, smaller chunks or another saved model."):
    return LabError(code, message, hint, status=409)


def _arm(name, question, chunks, ready, capacity, output, policy):
    frozen = ready.tokeniser
    accepted, omitted = [], []
    if policy == "require_fit":
        empty, _ = assemble_text(question, [])
        needed = len(frozen.encode(empty)) + output
        if needed > capacity:
            raise _problem("knowledge_context_small",
                           f"The question and reply budget do not fit this model's context. The instructions, question and "
                           f"labels with a {output}-token reply need {needed} tokens, but this model reads {capacity}.",
                           "Choose Keep newest tokens when full, a shorter question or a model with a longer context.")
    for chunk in chunks:
        trial, _ = assemble_text(question, [*accepted, chunk])
        if policy == "require_fit" and len(frozen.encode(trial)) + output > capacity:
            omitted.append({"chunk_id": chunk["id"], "reason": "context_budget"})
        else:
            accepted.append(chunk)
    text, segments = assemble_text(question, accepted)
    if len(text.encode("utf-8")) > MAX_INPUT_BYTES:
        raise _problem("knowledge_prompt_limit", "The assembled input exceeds 64 KiB.")
    ids = frozen.encode(text)
    unknown = getattr(frozen, "unknown_id", None)
    aligned = encode_arm(ready, text)
    pieces = aligned["pieces"]
    window_start = max(0, len(ids) - capacity)
    passage_windows = []
    for segment in segments:
        if segment["kind"] != "passage":
            continue
        start = len(text[:segment["start"]].encode("utf-8"))
        end = len(text[:segment["end"]].encode("utf-8"))
        positions = [i for i, p in enumerate(pieces) if p["byte_start"] < end and p["byte_end"] > start]
        first, last = positions[0], positions[-1] + 1
        visibility = "full" if first >= window_start else "omitted" if last <= window_start else "partial"
        passage_windows.append({"chunk_id": segment["chunk_id"], "token_start": first, "token_end": last,
                                "first_window": visibility})
    full = [p["chunk_id"] for p in passage_windows if p["first_window"] == "full"]
    # Only a passage that was sent can lie outside the window. With Keep input through output a
    # passage left out for the reply budget is refused by the caller as one that cannot fit.
    if accepted and not full:
        detail = ""
        if passage_windows:
            # Tokens after the last passage (question and answer labels), and the smallest passage with its label.
            tail = len(ids) - passage_windows[-1]["token_end"]
            shortest = min(p["token_end"] - p["token_start"] for p in passage_windows)
            detail = (f" It reads the newest {capacity} tokens: the question and answer labels after the passages "
                      f"take {tail}, and the shortest chosen passage needs {shortest}.")
        raise _problem("knowledge_evidence_outside_window",
                       "No complete passage fits in the model's first input window." + detail,
                       "Use shorter passages, one passage or a shorter question, or choose model-only generation.")
    return {"name": name, "text": text, "messages": [], "segments": segments,
            "ids": ids, "decoded_input": frozen.decode(ids),
            "first_window_decoded_input": frozen.decode(ids[window_start:]),
            "pieces": pieces, "passage_windows": passage_windows, "first_window_chunk_ids": full,
            "included_chunk_ids": [chunk["id"] for chunk in accepted], "omitted_chunks": omitted,
            "context": {"capacity": capacity, "input_tokens": len(ids), "output_budget": output,
                        "effective_first_tokens": min(len(ids), capacity),
                        "omitted_input_tokens": max(0, len(ids) - capacity),
                        "unknown_tokens": sum(token == unknown for token in ids),
                        "window_policy": policy, "tokenisation": "exact_saved_tokeniser",
                        "strict_through_output": policy == "require_fit"}}


def _prepare(manifest, frozen, model, question, chunks, settings, policy, mode, policy_fallback=False):
    check_model_limits(manifest)
    capacity = manifest.architecture.block_size
    if not 1 <= capacity <= 4096:
        raise _problem("knowledge_context_limit", "This lab can inspect native contexts up to 4,096 tokens.")
    output = settings.max_new_tokens or max(1, min(256, capacity // 4))
    if output > MAX_NATIVE_TOKENS:
        raise _problem("knowledge_output_limit", f"Native generation supports at most {MAX_NATIVE_TOKENS} new tokens per arm.")
    if settings.top_k is not None and settings.top_k > manifest.architecture.vocab_size:
        raise _problem("knowledge_top_k", "Top-k is larger than this model's vocabulary.")
    if mode == "with_without" and not chunks:
        raise _problem("knowledge_no_evidence", "Select a passage before comparing RAG answers.",
                       "Search again, or deliberately choose a model-only answer.")

    def build(output):
        arms = [_arm("without_passages", question, [], frozen, capacity, output, policy)]
        if mode == "with_without":
            arm = _arm("with_passages", question, chunks, frozen, capacity, output, policy)
            if not arm["included_chunk_ids"]:
                raise _problem("knowledge_no_evidence_fits", "No complete selected passage can fit with this question and reply budget.")
            arms.append(arm)
        estimated = sum(forward_macs(manifest.architecture, min(len(arm["ids"]) + i, capacity))
                        for arm in arms for i in range(output))
        return arms, estimated

    changed_from = None
    try:
        arms, estimated = build(output)
    except LabError as error:
        # Keep input through output left at its default is a convenience, not a request:
        # a small-context lab GPT (a 64-token course run, say) cannot hold the question,
        # labels and reply. Keep the newest tokens instead, and say so in the preview.
        # A policy the person chose is still refused.
        if not (policy_fallback and policy == "require_fit"
                and error.code in {"knowledge_context_small", "knowledge_no_evidence_fits"}):
            raise
        changed_from, policy = policy, "take_suffix"
        try:
            arms, estimated = build(output)
        except LabError as second:
            # The person never chose Keep newest tokens when full, so say it was tried.
            raise LabError(second.code, f"Keep input through output could not fit, so the lab tried Keep newest tokens "
                           f"when full. {second.message}", second.hint, status=second.status) from second
    lowered_from = None
    if settings.max_new_tokens is None and estimated > MAX_WORK_MACS and output > 1:
        # The default (a quarter of the context) is a convenience, not a request: a Tiny
        # run with a 128-token context and two arms can pass the limit at 32 tokens. Take
        # a default that fits instead, and say so in the preview. The search halves the
        # range; with Keep input through output a smaller reply can let a passage back
        # in, so the estimate is not monotonic and the result is not always the largest
        # budget that fits (the page does not claim it is).
        low, high = 1, output - 1
        while low < high:
            middle = (low + high + 1) // 2
            if build(middle)[1] <= MAX_WORK_MACS:
                low = middle
            else:
                high = middle - 1
        candidate = build(low)
        if candidate[1] <= MAX_WORK_MACS:
            lowered_from, output = output, low
            arms, estimated = candidate
    resolved = settings.model_dump(exclude={"num_ctx"})
    resolved["max_new_tokens"] = output
    if estimated > MAX_WORK_MACS:
        raise _problem("knowledge_work_limit", "This comparison exceeds 600 million estimated multiply-adds.",
                       "Use fewer output tokens, shorter input or a smaller model.")
    identity = {**asdict(manifest), "settings": manifest.settings.model_dump()}
    preview = {"model": model.model_dump(), "identity": identity, "question": question,
               "mode": mode, "generation": resolved, "arms": arms,
               "estimated_multiply_adds": estimated, "output_lowered_from": lowered_from,
               "window_policy": policy, "window_policy_changed_from": changed_from, "weights_change": False}
    preview["digest"] = digest(preview)
    return preview



def native_markers(output, prompt):
    markers = marker_check(output, prompt["included_chunk_ids"])
    visibility = {p["chunk_id"]: p["first_window"] for p in prompt["passage_windows"]}
    mapped = [{**item, "first_window": visibility[item["chunk_id"]]} for item in markers["valid"]]
    markers["valid"] = [item for item in mapped if item["first_window"] != "omitted"]
    markers["omitted"] = [item for item in mapped if item["first_window"] == "omitted"]
    markers["meaning"] = ("Markers map to submitted passages, not proof of support. First-window visibility is shown; "
                          "rolling generation can drop further tokens. Omitted passages were never available to this model.")
    return markers

def _read(data_dir, model, question, chunks, settings, policy, confirm_private, mode,
          *, policy_fallback=False, expected_digest=None, check_stop=lambda: None, on_piece=lambda *_: None, on_arm=lambda *_: None):
    if policy not in {"require_fit", "take_suffix"} or mode not in {"model_only", "with_without"}:
        raise _problem("knowledge_options", "Choose a supported context policy and comparison mode.")
    if not question.strip() or len(question) > 2048 or len(question.encode("utf-8")) > 8192:
        raise _problem("knowledge_question", "Use a nonempty question up to 2,048 characters and 8 KiB.")
    if len(chunks) > 10:
        raise _problem("knowledge_passages", "Choose at most ten passages for the answer.")
    source = checkpoint.Source(model.run_id, checkpoint.StateRequest(
        step=model.step, expected_revision=model.expected_revision, confirm_private=confirm_private))

    def prepare(manifest, frozen):
        preview = _prepare(manifest, frozen, model, question, chunks, settings, policy, mode, policy_fallback)
        if expected_digest is not None and expected_digest != preview["digest"]:
            raise _problem("knowledge_prompt_changed", "The input or model changed after the preview.",
                           "Preview this exact selection again before generating.")
        return preview, frozen.tokeniser

    def evaluate(native, plan, stop):
        preview, tokeniser = plan
        if expected_digest is None:
            return preview
        arms = []
        with torch.inference_mode():
            for prompt in preview["arms"]:
                stop()
                wall, cpu = time.perf_counter(), time.process_time()
                ids, events = [], []
                for event in generate(native, tokeniser, prompt["ids"],
                                      max_new_tokens=preview["generation"]["max_new_tokens"],
                                      temperature=settings.temperature, top_k=settings.top_k,
                                      seed=settings.seed, use_cache=True, record_draw=True,
                                      observe_decision=lambda *_: None):
                    stop()
                    ids.append(event["token"]["id"])
                    row = {**event, "output_so_far": tokeniser.decode(ids),
                           "omitted_prompt_tokens": min(len(prompt["ids"]),
                               max(0, len(prompt["ids"]) + event["index"] - native.config.block_size))}
                    # The sampler exposes real candidates; reject invalid values rather
                    # than serialising misleading non-finite probability evidence.
                    json.dumps(row, allow_nan=False)
                    events.append(row)
                    on_piece(prompt["name"], row)
                stop()
                output = tokeniser.decode(ids)
                arms.append({"name": prompt["name"], "state": "complete", "output": output,
                             "output_ids": ids, "events": events, "done_reason": "length",
                             "markers": native_markers(output, prompt),
                             "metrics": {"wall_ms": (time.perf_counter() - wall) * 1000,
                                         "process_cpu_ms": (time.process_time() - cpu) * 1000,
                                         "cpu_scope": "lab process delta; other threads can contribute",
                                         "device": "cpu", "output_tokens": len(ids)}})
                on_arm(arms[-1])
        return {"preview": preview, "arms": arms}

    with checkpoint.evaluation_admission() as admitted:
        raw = admitted(data_dir, (source,), max_archive_bytes=32 * 1024**2,
                       prepare=prepare, materialise=materialise_eval, evaluate=evaluate,
                       finish=lambda arms: json.dumps(arms[0], ensure_ascii=False, allow_nan=False).encode(),
                       check_stop=check_stop)
    return json.loads(raw)


def native_preview(data_dir, model: NativeModel, question, chunks, settings: GenerationSettings,
                   policy, confirm_private, mode, *, policy_fallback=False, check_stop=lambda: None):
    """Read exact saved input preparation; no token generation or weight update."""
    return _read(data_dir, model, question, chunks, settings, policy, confirm_private, mode,
                 policy_fallback=policy_fallback, check_stop=check_stop)


def native_generate(data_dir, model: NativeModel, question, chunks, settings: GenerationSettings,
                    policy, confirm_private, mode, expected_digest, *, policy_fallback=False,
                    check_stop=lambda: None, on_piece=lambda *_: None, on_arm=lambda *_: None):
    """Generate both original arms against one pinned state and recheck before returning."""
    return _read(data_dir, model, question, chunks, settings, policy, confirm_private, mode,
                 policy_fallback=policy_fallback, expected_digest=expected_digest, check_stop=check_stop, on_piece=on_piece, on_arm=on_arm)
