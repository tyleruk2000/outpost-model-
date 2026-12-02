"""Compare the tuned PyTorch model to its actual FP32 worker using identical input IDs."""

import argparse
from base64 import b64decode
import math
from pathlib import Path
import sys

import numpy as np
import torch

_SOURCE = Path(__file__).resolve()
sys.path[:0] = [str(_SOURCE.parent), str(_SOURCE.parents[3] / "server")]

from archive import ArchiveError, check_directory_path, parse_json, private_directory, require, snapshot
from export import WIDTH, _offline, _tools
from inputs import _canonical, _sha
from saved import _write_member, load_tuned

_CONTROLS = _SOURCE.parent / "tests" / "fixtures" / "export-controls.json"
_CONTROLS_SHA = "21127d994f91374e19041e4f56c8bbb29af1adb6f4cfb8ffc66c821676676518"


def _unit(vector):
    norm = math.sqrt(sum(float(value) ** 2 for value in vector))
    require(math.isfinite(norm) and norm > 0, "finite PyTorch pooled vector")
    return (vector.astype(np.float64) / norm).astype(np.float32)


def _pool(hidden):
    # Match the worker's Float32Array write after each addition and division.
    mean = np.zeros(WIDTH, dtype=np.float32)
    for row in hidden:
        np.add(mean, row, out=mean)
    return _unit((mean.astype(np.float64) / len(hidden)).astype(np.float32))


def _combined(vectors, weights):
    if len(vectors) == 1:
        return vectors[0]
    total = np.zeros(WIDTH, dtype=np.float32)
    for vector, weight in zip(vectors, weights, strict=True):
        total = (total.astype(np.float64) + weight * vector.astype(np.float64)).astype(np.float32)
    return _unit(total)


def _cosine(left, right):
    left, right = list(map(float, left)), list(map(float, right))
    denom = math.sqrt(sum(value * value for value in left) * sum(value * value for value in right))
    require(len(left) == len(right) == WIDTH and math.isfinite(denom) and denom > 0, "matched finite comparison vectors")
    value = sum(a * b for a, b in zip(left, right, strict=True)) / denom
    return max(-1.0, min(1.0, value))


def _hidden(encoder, part):
    ids, mask, weight = part["ids"], part["mask"], part["weight"]
    require(isinstance(ids, list) and 2 <= len(ids) <= 256 and ids[0] == 101 and ids[-1] == 102
            and all(type(item) is int and 0 <= item < 30_522 for item in ids) and all(type(value) is int for value in mask)
            and mask == [1] * len(ids) and type(weight) is int and weight == len(ids) - 2
            and part["shape"] == [1, len(ids), WIDTH], "worker stretch identity")
    tensor = torch.tensor([ids], dtype=torch.long)
    values = encoder.model(input_ids=tensor, attention_mask=torch.ones_like(tensor), token_type_ids=torch.zeros_like(tensor),
                           return_dict=False)[0][0].numpy()
    require(values.dtype == np.float32 and values.shape == (len(ids), WIDTH) and bool(np.isfinite(values).all()),
            "finite PyTorch last hidden state")
    return values


def _rows(encoder, arm, original, tolerances):
    rows, vectors = [], {}
    for actual, worker in zip(arm, original, strict=True):
        require(actual["id"] == worker["id"] and actual["input_sha256"] == worker["input_sha256"]
                and actual["id"] not in vectors and 1 <= len(actual["stretches"]) <= 197, "same worker cases and order")
        max_token = None
        pooled, weights = [], []
        for part in actual["stretches"]:
            hidden = _hidden(encoder, part)
            if "hidden_f32" in part:
                raw = b64decode(part["hidden_f32"], validate=True)
                require(len(raw) == hidden.size * 4, "matched saved worker hidden rows")
                fixed = np.frombuffer(raw, dtype="<f4").reshape(hidden.shape)
                require(bool(np.isfinite(fixed).all()), "finite saved worker hidden rows")
                difference = float(np.max(np.abs(hidden.astype(np.float64) - fixed)))
                max_token = max(max_token or 0, difference)
            pooled.append(_pool(hidden))
            weights.append(part["weight"])
        combined = _combined(pooled, weights)
        other = np.asarray(worker["values"], dtype=np.float64)
        require(other.shape == (WIDTH,) and bool(np.isfinite(other).all()), "saved worker final vector")
        max_abs = float(np.max(np.abs(combined.astype(np.float64) - other)))
        distance = 1 - _cosine(combined, other)
        passed = ((max_token is None or max_token <= tolerances["fp32_token_state_max_error"])
                  and max_abs <= tolerances["fp32_coordinate_max_error"] and distance <= tolerances["fp32_cosine_distance_max"])
        rows.append({"id": actual["id"], "token_state_max_abs": max_token, "final_max_abs": max_abs,
                     "cosine_distance": distance, "passed": passed})
        vectors[actual["id"]] = combined
    return rows, vectors


def compare_pytorch(tuned: Path, evidence: Path, *, expected_lineage_sha256: str) -> dict:
    """Record full-vector drift and ranks for the trained weights and their float graph."""
    _offline()
    _tools()
    torch.set_num_threads(1)
    fixture_raw = _CONTROLS.read_bytes()
    require(_sha(fixture_raw) == _CONTROLS_SHA, "frozen export controls")
    fixture = parse_json(fixture_raw)
    demo = fixture["rank_demo"]
    encoder = load_tuned(tuned, expected_sha256=expected_lineage_sha256)
    encoder.model.eval()
    with private_directory(evidence) as folder:
        summary_raw = snapshot(folder, "worker-comparison.json", 2 * 1024**2)
        summary = parse_json(summary_raw)
        require(summary["controls_sha256"] == _CONTROLS_SHA and summary["parent"]["id"] == encoder.lineage["id"]
                and summary["parent"]["lineage_sha256"] == expected_lineage_sha256, "selected PyTorch and worker artefacts")
        records = {}
        for label in ("unchanged", "diagnostic"):
            receipt = summary["receipts"]["fp32"][label]
            name = "fp32-worker.json" if label == "unchanged" else "fp32-diagnostic.json"
            require(receipt["path"] == name, "fixed worker evidence member")
            raw = snapshot(folder, name, 16 * 1024**2)
            require(receipt["sha256"] == _sha(raw) and receipt["bytes"] == len(raw), "exact measured worker evidence")
            records[label] = parse_json(raw)
        diag, worker = records["diagnostic"], records["unchanged"]
        require(diag["source"] == "separate-lab-diagnostic" and worker["source"] == "unchanged-outpost-worker"
                and diag["model_files"] == worker["model_files"], "same checked float graph for both reads")
        with torch.inference_mode():
            rows, vectors = _rows(encoder, diag["measured"], worker["vectors"], fixture["tolerances"])
        control_ids = [row["id"] for row in fixture["cases"]]
        require([row["id"] for row in rows] == control_ids + [demo["question_id"], *demo["candidate_ids"]]
                and all(row["token_state_max_abs"] is not None for row in rows[:len(control_ids)]), "complete same-ID FP32 controls")
        ranks = [{"id": pid, "score": _cosine(vectors[demo["question_id"]], vectors[pid]), "grade": demo["grades"].get(pid)}
                 for pid in demo["candidate_ids"]]
        ranks.sort(key=lambda row: (-row["score"], row["id"]))
        for index, row in enumerate(ranks, 1):
            row["rank"] = index
            row["margin_to_next"] = row["score"] - ranks[index]["score"] if index < len(ranks) else None
        unicode_controls = {row["id"]: row["text"] for row in fixture["cases"] if row["id"] in {"greek-final-sigma", "supplementary-cjk"}}
        measured_ids = {row["id"]: row["ids"] for row in diag["measured"] if row["id"] in unicode_controls}
        differences = [{"id": case, "rust_ids": list(encoder.tokenise(text).ids), "worker_js_ids": measured_ids[case]}
                       for case, text in unicode_controls.items()]
        result = {"version": 1, "source": "tuned-pytorch-same-worker-ids", "candidate_id": summary["candidate_id"],
                  "parent_lineage_sha256": expected_lineage_sha256, "worker_comparison_sha256": _sha(summary_raw),
                  "rows": rows, "passed": all(row["passed"] for row in rows), "ranking": ranks, "unicode_tokenisation": differences}
        check_directory_path(folder, evidence)
        _write_member(folder, "pytorch-fp32-comparison.json", _canonical(result))
    return result


def main(argv=None):
    """Run the same-ID PyTorch cross-check and leave its immutable local report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tuned", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--expected-lineage-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        report = compare_pytorch(args.tuned, args.evidence, expected_lineage_sha256=args.expected_lineage_sha256)
    except (ArchiveError, OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, str(error) + "\n")
    print("Same-ID float comparison passed" if report["passed"] else "Same-ID float comparison missed a frozen tolerance")
    if not report["passed"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
