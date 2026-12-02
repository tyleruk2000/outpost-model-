"""Offline Knowledge MiniLM worker, launched by the separate pinned interpreter."""

import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
import sys
from time import perf_counter_ns

# Isolated mode excludes the script directory and PYTHONPATH. These are the
# two known source locations shipped with the lab, neither chosen by a request.
here = Path(__file__).resolve()
sys.path[:0] = [str(here.parent), str(here.parents[3] / "examples" / "embeddings" / "minilm")]

from minilm_protocol import (  # noqa: E402
    DIMENSIONS, EVIDENCE_VERSION, MAX_BATCH, MAX_IDS, MAX_INPUT_BYTES, MAX_PASSAGES, MAX_RESULT_BYTES, MAX_STRETCHES,
    PACKAGE_VERSIONS,
)


class BudgetError(ValueError):
    pass


def _elapsed(start):
    return (perf_counter_ns() - start) / 1_000_000


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def preflight(encodings) -> None:
    """Bound retained rows, actual token stretches and conservative JSON bytes."""
    if len(encodings) > MAX_PASSAGES + 1:
        raise BudgetError
    stretches = sum(len(row.stretches) for row in encodings)
    if stretches > MAX_STRETCHES or any(
        len(stretch.ids) > MAX_IDS for row in encodings for stretch in row.stretches
    ):
        raise BudgetError
    # Every finite FP32 coordinate encoded by Python fits in 26 bytes with
    # its delimiter. Each saved stretch has a mean, and each text a final vector.
    # Batch rows could all pad to 256 positions, with up to six bytes per ID
    # and two per mask entry. Reserve scalar metadata, rank and map fields too.
    budget = 128 * 1024 + (stretches + len(encodings)) * (26 * DIMENSIONS + 256)
    budget += stretches * MAX_IDS * 8 + len(encodings) * 256
    budget += sum(len(_json(row.pieces)) + len(_json(row.ids)) for row in encodings)
    if budget > MAX_RESULT_BYTES:
        raise BudgetError


def _encode_batch(model, encodings):
    import torch
    from reader import Pool, combine_stretch_pools, forward_pool, make_batch

    # Identical stretch IDs in this job have the same input and result.
    distinct = {stretch.ids: stretch for row in encodings for stretch in row.stretches}
    work = list(distinct.values())
    by_ids = {}
    with torch.no_grad():
        for start in range(0, len(work), MAX_BATCH):
            stretches = tuple(work[start:start + MAX_BATCH])
            batch = make_batch(stretches)
            pools, output = forward_pool(model, batch)
            del output
            for index, stretch in enumerate(stretches):
                by_ids[stretch.ids] = (
                    batch.input_ids[index].tolist(), batch.attention_mask[index].tolist(),
                    Pool(pools.mean[index], pools.norm[index], pools.vector[index]),
                )

        result = []
        for row in encodings:
            parts = [by_ids[stretch.ids] for stretch in row.stretches]
            pools = tuple(pool for _, _, pool in parts)
            final, _, _ = combine_stretch_pools(row, pools)
            # Keep the actual computed values even when the tokeniser found no
            # usable content. A marker-only vector is displayed but never ranked.
            norm = float(final.norm)
            result.append({
                "pieces": row.pieces, "token_ids": row.ids, "content_count": row.content_count,
                "retained_utf16_units": row.retained_utf16_units, "omitted_utf16_units": row.omitted_utf16_units,
                "pooled_norm": norm, "coordinates": final.vector.tolist(),
                "invalid_reason": "empty" if not row.content_count else "near_zero_norm" if norm <= 1e-12 else None,
                "stretches": [{
                    "content_start": stretch.content_start, "content_end": stretch.content_end,
                    "input_ids": ids, "attention_mask": mask, "mean": pool.mean.tolist(), "pooled_norm": float(pool.norm),
                } for stretch, (ids, mask, pool) in zip(row.stretches, parts, strict=True)],
            })
    return result


def _run(asset_path, request):
    import torch
    from assets import BASE, read_base_tokeniser, read_verified
    from reader import POLICY, base_from_verified, checked_tokeniser, tokenise_text

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if len(request["passages"]) > MAX_PASSAGES:
        raise BudgetError
    started = perf_counter_ns()
    tokenizer_files = read_base_tokeniser(asset_path)
    assets_ms = _elapsed(started)
    started = perf_counter_ns()
    tokenizer = checked_tokeniser(tokenizer_files)
    question = tokenise_text(tokenizer, request["question"])
    passages = tuple(tokenise_text(tokenizer, row["text"]) for row in request["passages"])
    preflight((question, *passages))
    inputs_ms = _elapsed(started)

    started = perf_counter_ns()
    receipt, data = read_verified(asset_path, BASE)
    assets_ms += _elapsed(started)
    started = perf_counter_ns()
    model = base_from_verified(receipt, data, data.pop("model.safetensors")).model
    model_ms = _elapsed(started)
    started = perf_counter_ns()
    query, = _encode_batch(model, (question,))
    query_ms = _elapsed(started)
    started = perf_counter_ns()
    vectors = _encode_batch(model, passages)
    passage_ms = _elapsed(started)
    assets = asdict(receipt)
    return {
        "identity": {"kind": "base_minilm", "evidence_version": EVIDENCE_VERSION, "repository": assets["repository"],
                     "revision": assets["revision"], "licence": assets["licence"], "asset_sha256": assets["sha256"],
                     "tokeniser_sha256": assets["sha256"]["tokenizer.json"], "policy": POLICY, "dimensions": DIMENSIONS},
        "query": query,
        "passages": [{"chunk_id": row["id"], "encoding": vector}
                     for row, vector in zip(request["passages"], vectors, strict=True)],
        "timings": {"asset_verification_ms": assets_ms, "encoder_input_ms": inputs_ms,
                    "model_load_ms": model_ms, "encoding_question_ms": query_ms, "encoding_passages_ms": passage_ms},
    }


def main():
    from assets import AssetError

    try:
        if sys.version_info[:2] != (3, 13) or any(
            version(name).split("+", 1)[0] != pin for name, pin in PACKAGE_VERSIONS.items()
        ):
            raise ImportError
        raw = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise BudgetError
        response = _json(_run(Path(sys.argv[1]), json.loads(raw)))
        if len(response) > MAX_RESULT_BYTES:
            raise BudgetError
    except (ModuleNotFoundError, ImportError):
        response = _json({"error": "runtime"})
    except AssetError:
        response = _json({"error": "assets"})
    except BudgetError:
        response = _json({"error": "budget"})
    sys.stdout.buffer.write(response)


if __name__ == "__main__":
    main()
