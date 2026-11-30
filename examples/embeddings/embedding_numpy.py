"""Repeat the scratch encoder's measured pooling and objective with only NumPy.

Use --trace with an actual export containing version 1, pooling
(EncoderTrace.to_json()) and update (UpdateTrace.to_json()). Use --hand-example
to follow a separately labelled two-coordinate example.
"""

import argparse
import json
from pathlib import Path

import numpy as np

TOLERANCE = 5e-6  # Absolute difference against the recorded FP32 calculation.
NORM_EPSILON = 1e-12
TRACE_BYTE_LIMIT = 8 * 1024 * 1024


def masked_pooling(hidden, content_mask):
    """Sum the selected hidden rows, divide by content count and normalise each mean."""
    hidden = np.asarray(hidden, dtype=np.float64)  # (B, T, C)
    mask = np.asarray(content_mask)  # (B, T)
    if hidden.ndim != 3 or mask.dtype != np.bool_ or mask.shape != hidden.shape[:2] or not np.isfinite(hidden).all():
        raise ValueError("Pooling needs finite hidden rows and a matching boolean content mask.")
    summed = np.where(mask[:, :, None], hidden, 0.0).sum(axis=1)  # (B, C)
    count = mask.sum(axis=1)  # (B,)
    mean = summed / np.maximum(count, 1)[:, None]  # (B, C)
    norm = np.sqrt((mean * mean).sum(axis=1))  # (B,)
    valid = (count > 0) & (norm > NORM_EPSILON)  # (B,)
    unit = np.zeros_like(mean)  # (B, C)
    unit[valid] = mean[valid] / norm[valid, None]
    return {"summed": summed, "count": count, "mean": mean, "norm": norm, "valid": valid, "vectors": unit}


def _logsumexp(logits, mask):
    kept = np.where(mask, logits, -np.inf)
    row_max = kept.max(axis=1)
    return row_max + np.log(np.exp(kept - row_max[:, None]).sum(axis=1))


def contrastive_terms(queries, passages, positive_mask, allowed_mask, temperature):
    """Measure whole-vector dots and the two stable log sums for each masked score row."""
    queries = np.asarray(queries, dtype=np.float64)  # (B, C)
    passages = np.asarray(passages, dtype=np.float64)  # (P, C)
    positive = np.asarray(positive_mask)  # (B, P)
    allowed = np.asarray(allowed_mask)  # (B, P)
    if (queries.ndim != 2 or passages.ndim != 2 or queries.shape[1] != passages.shape[1]
            or type(temperature) not in (float, int) or not 0.05 <= temperature <= 1):
        raise ValueError("Cosine needs matching vector widths and a supported temperature.")
    cosine = queries @ passages.T  # (B, P)
    if (not all(cosine.shape) or not np.isfinite(cosine).all()
            or positive.shape != cosine.shape or allowed.shape != cosine.shape
            or positive.dtype != np.bool_ or allowed.dtype != np.bool_
            or (positive & ~allowed).any() or not positive.any(axis=1).all()
            or not (allowed & ~positive).any(axis=1).all()):
        raise ValueError("Every score row needs a positive and an allowed negative.")
    logits = cosine / temperature  # (B, P)
    allowed_sum = _logsumexp(logits, allowed)  # (B,)
    positive_sum = _logsumexp(logits, positive)  # (B,)
    probabilities = np.exp(np.where(allowed, logits - allowed_sum[:, None], -np.inf))  # (B, P)
    per_query = allowed_sum - positive_sum  # (B,)
    return cosine, {
        "allowed_logsumexp": allowed_sum,
        "positive_logsumexp": positive_sum,
        "probabilities": probabilities,
        "positive_mass": np.where(positive, probabilities, 0.0).sum(axis=1),
        "per_query": per_query,
        "mean": per_query.mean(),
    }


def _check(name, measured, recorded, *, tolerance=TOLERANCE):
    measured = np.asarray(measured, dtype=np.float64)
    recorded = np.asarray(recorded, dtype=np.float64)
    if (measured.shape != recorded.shape or not measured.size
            or not np.isfinite(recorded).all() or not np.isfinite(measured).all()):
        raise ValueError(f"The recorded {name} has the wrong shape or a non-finite number.")
    difference = np.abs(measured - recorded)
    maximum = float(difference.max())
    if (difference > tolerance).any():
        raise ValueError(f"The recorded {name} differs from NumPy by up to {maximum:.8g}.")
    return maximum


def verify_trace(document, *, coordinate=0):
    """Check both recorded calculations and return actual differences and observed values."""
    if document["version"] != 1 or document["update"]["version"] != 1:
        raise ValueError("Choose a version 1 scratch arithmetic trace.")
    pooling_trace = document["pooling"]
    update = document["update"]
    pooling = masked_pooling(pooling_trace["hidden"], pooling_trace["mask"])
    width = pooling["mean"].shape[1]
    if type(coordinate) is not int or not 0 <= coordinate < width:
        raise ValueError(f"Choose a coordinate from 0 to {width - 1}.")
    cosine, terms = contrastive_terms(update["query_vectors"], update["passage_vectors"],
                                    update["batch"]["positive_mask"], update["batch"]["allowed_mask"],
                                    update["temperature"])
    # A raw sum accumulates up to T additions. Use the stated tolerance
    # per content row for it, and the ordinary absolute tolerance for the mean.
    sum_tolerance = TOLERANCE * np.maximum(1, pooling["count"])
    sum_error = _check("hidden sum", pooling["summed"], pooling_trace["summed"],
                       tolerance=sum_tolerance[:, None])
    pooling_errors = {key: _check(key, value, pooling_trace[key])
                      for key, value in pooling.items() if key != "summed"}
    score_errors = {key: _check(key.replace("_", " "), value, update["objective"][key])
                    for key, value in terms.items()}
    score_errors["cosine"] = _check("cosine", cosine, update["cosine"])
    return {
        "source": "measured_trace", "coordinate": coordinate, "tolerance": TOLERANCE,
        "pooling": {"counts": pooling["count"].tolist(), "means": pooling["mean"][:, coordinate].tolist(),
                    "norms": pooling["norm"].tolist(), "valid": pooling["valid"].tolist(),
                    "sum_tolerances": sum_tolerance.tolist()},
        "objective": {"first_cosine": float(cosine[0, 0]), "mean_loss": float(terms["mean"]),
                      "allowed_logsumexp": terms["allowed_logsumexp"].tolist(),
                      "positive_logsumexp": terms["positive_logsumexp"].tolist()},
        "max_abs_difference": {"hidden_sum": sum_error, "pooling": max(pooling_errors.values()),
                               "objective": max(score_errors.values())},
    }


def hand_example():
    """Return a separately labelled tiny example made from two-coordinate vectors."""
    pooled = masked_pooling([[[3, 0], [0, 4], [99, 99]]], [[True, True, False]])
    cosine, terms = contrastive_terms(pooled["vectors"], [[1, 0], [0, 1], [-1, 0], [0, -1]],
                                     [[True, True, False, False]], [[True, True, True, False]], 0.5)
    return {"source": "hand_example", "mean": pooled["mean"][0].tolist(), "norm": float(pooled["norm"][0]),
            "cosine_scores": cosine[0].tolist(), "loss": float(terms["mean"])}


def main():
    """Run the explicitly selected measured or hand-sized calculation and print JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--trace", type=Path, help="Measured scratch trace exported by the lab")
    source.add_argument("--hand-example", action="store_true", help="Show a hand-sized arithmetic example")
    parser.add_argument("--coordinate", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.hand_example:
            result = hand_example()
        else:
            with args.trace.open("rb") as stream:
                raw = stream.read(TRACE_BYTE_LIMIT + 1)
            if len(raw) > TRACE_BYTE_LIMIT:
                raise ValueError("The scratch trace exceeds 8 MiB.")
            result = verify_trace(json.loads(raw), coordinate=args.coordinate)
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
