"""Measure frozen encoder passages and pinned Outpost hybrid-policy development fixtures."""
import argparse
from hashlib import file_digest, sha256
from math import ceil
import json
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
from time import perf_counter

import torch

# Keep the standalone command and its server process on the same source revision.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
from modellab.config import apply_torch_threads
from modellab.embeddings.corpus import canonical
from modellab.embeddings.evaluation import compare_development, measure_development
from modellab.model.encoder import PassageScore, WIDTH, encode_rows, rank_cosines
from modellab.training.embedding_input import resolve_embedding_inputs
from modellab.training.embedding_saved import capture_versions, read_embedding_step, recheck_versions, require_embedding_kind
from modellab.training.runs import RunStore


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).resolve().with_name("fixtures")
RUNTIME = ROOT / "runtime" / "embeddings"
SOURCE_SHA = "491722a2d32d66a705c12edffd07ccf956046ae69a230dece2777080605610ae"
PROTOCOL_SHA = "2932b5c58db014b66c8f24a15ba28f5be91c834d21bafdd217e12a09cab00efd"
# The staged Outpost app's stage-receipt.json, as stage_development.py writes it and
# hybrid-eval.mjs checks it (tests/test_stage_development.py keeps the three equal).
OUTPOST_STAGE_SHA = "29c31c1e5d81d415b427cd1ef20bcf1708dc473feaab4dc9f3e0b614ac9d0eb9"
# The exit status for a refused stage; the lab's rerun reads it with the one-line reason
# printed on stdout (modellab/embeddings/development_routes.py).
STAGE_REFUSED = 3
_SANDBOX = "/usr/bin/sandbox-exec"
_CHILD_ENV = {"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
              "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
              "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
_MAX_VECTOR_JSON = 4 * 1024 * 1024


def _checked_json(path, expected=None, *, maximum=8 * 1024 * 1024):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= maximum:
        raise ValueError("A frozen evaluation input is unavailable.")
    raw = path.read_bytes()
    if expected and sha256(raw).hexdigest() != expected:
        raise ValueError("A frozen evaluation input changed.")
    return json.loads(raw)


def _write(path, payload):
    raw = canonical(payload) + b"\n"
    with path.open("xb") as evidence:
        os.fchmod(evidence.fileno(), 0o600)
        evidence.write(raw)
    return sha256(raw).hexdigest()


def _checked_corpora(inputs, sources):
    parsed = {
        name: _checked_json(inputs / f"{name}-encoder-validation.json", spec["frozen_evaluation_sha256"])
        for name, spec in sources["encoder"].items()
    }
    for name, corpus in parsed.items():
        spec = sources["encoder"][name]
        if (corpus["bundle_id"] != spec["bundle_id"] or len(corpus["queries"]) != spec["questions"]
                or len(corpus["passages"]) != spec["passages"]
                or any(query["split"] != "validation" for query in corpus["queries"])):
            raise ValueError("A frozen validation inventory changed.")
    return parsed


def _vector_inputs(corpora):
    return [
        {"id": f"{name}-{kind}-{index}", "text": row["text"]}
        for name, corpus in corpora.items() for kind in ("queries", "passages")
        for index, row in enumerate(corpus[kind])
    ]


def _checked_vectors(observation, items, width, digest):
    if observation["inputs_sha256"] != digest or len(observation["vectors"]) != len(items):
        raise ValueError("The encoder did not measure the frozen input inventory.")
    rows = {}
    for item, row in zip(items, observation["vectors"], strict=True):
        if row["id"] != item["id"] or row["input_sha256"] != sha256(item["text"].encode("utf-16-le")).hexdigest():
            raise ValueError("The encoder vector belongs to another input.")
        values = row["values"]
        vector = torch.tensor(values, dtype=torch.float32) if values is not None else None
        if vector is not None and (vector.shape != (width,) or not torch.isfinite(vector).all()
                                    or abs(float(vector.norm()) - 1) > 1e-5
                                    or sha256(vector.numpy().tobytes()).hexdigest() != row["vector_sha256"]):
            raise ValueError("The encoder row is not the reported normalised vector.")
        rows[item["id"]] = vector
    return rows


def _scratch(data, run_id, bundle, items, digest, recipe):
    store = RunStore(data)
    run = store.get(run_id, measure=False, recover_placed=False)
    require_embedding_kind(run)
    steps = tuple(recipe["steps"])
    if (run.status != "finished" or run.config["pair_bundle_id"] != bundle
            or any(run.config[key] != recipe[key] for key in ("seed", "batch_queries", "learning_rate", "temperature", "dropout", "device"))):
        raise ValueError("The scratch run does not match the frozen authored recipe.")
    inputs = resolve_embedding_inputs(data, bundle)
    if inputs.bundle.header.private:
        raise ValueError("This development comparison is limited to public teaching evidence.")
    versions = capture_versions(store, run, steps)
    for step, version in zip(steps, versions, strict=True):
        with store.open_step(run, step, full_checkpoint=True, require_settled=True) as entry, entry.for_kind() as path:
            with path.open("rb") as file:
                checkpoint = file_digest(file, "sha256").hexdigest()
            checkpoint_bytes = path.stat().st_size
        begin = perf_counter()
        state = read_embedding_step(store, run, step, inputs=inputs, expected_version=version)
        model, tokeniser = state.state.model.eval(), inputs.data.tokeniser
        loaded = perf_counter()
        vectors = []
        with torch.inference_mode():
            for row in items:
                start = perf_counter()
                encoding = tokeniser.encode(row["text"])
                output = encode_rows(model, [encoding])
                valid = bool(output.valid[0])
                vector = output.vectors[0]
                vectors.append({
                    "id": row["id"], "input_sha256": sha256(row["text"].encode("utf-16-le")).hexdigest(),
                    "vector_sha256": sha256(vector.numpy().tobytes()).hexdigest() if valid else None,
                    "values": vector.tolist() if valid else None, "invalid_reason": output.reason(0),
                    "wall_ms": (perf_counter() - start) * 1000,
                    "omitted_pieces": encoding.omitted_count, "unknown_pieces": len(encoding.unknown_positions),
                })
        recheck_versions(store, run, steps, versions)
        yield {
            "arm": "scratch-initial" if step == 0 else f"scratch-step-{step}", "run_id": run.id, "step": step,
            "revision": state.revision, "checkpoint_sha256": checkpoint, "artifact_bytes": checkpoint_bytes,
            "tokeniser_sha256": tokeniser.sha256, "torch": torch.__version__, "threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(), "inputs_sha256": digest,
            "load_ms": (loaded - begin) * 1000, "vectors": vectors,
            "process_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        }


def _cosines(query, candidates):
    if query is None or query.numel() == WIDTH:
        return rank_cosines(query, candidates)
    scored = sorted(((-float(torch.dot(query, value)), identity) for identity, value in candidates.items()
                     if value is not None))
    ranked = [PassageScore(identity, -score, position, None) for position, (score, identity) in enumerate(scored, 1)]
    return ranked + [PassageScore(identity, None, None, "invalid_passage")
                     for identity, value in sorted(candidates.items()) if value is None]


def _score_corpus(name, corpus, vectors):
    passages = {row["id"]: vectors[f"{name}-passages-{i}"] for i, row in enumerate(corpus["passages"])}
    rankings = {row["id"]: _cosines(vectors[f"{name}-queries-{i}"],
                                   {pid: passages[pid] for pid in row["inventory_ids"]})
                for i, row in enumerate(corpus["queries"])}
    return measure_development(corpus["queries"], rankings)


def _network_denied():
    """Whether this process already runs in a sandbox that denies all network access, as
    the lab's rerun route starts it (runtime/embeddings/offline.sb). A child inherits its
    parent's sandbox, and macOS refuses to apply a second one (sandbox_apply: Operation
    not permitted), so the tools are then started directly and stay offline."""
    import ctypes

    try:
        check = ctypes.CDLL(None).sandbox_check
    except (OSError, AttributeError):
        return False
    check.restype = ctypes.c_int
    check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    return all(check(os.getpid(), operation, 0) == 1
               for operation in (b"network-outbound", b"network-inbound", b"network-bind"))


def _outside(argv, output, *, timeout=300):
    # Run by hand, each tool gets the offline sandbox here. If this process is in some
    # other sandbox that allows network, sandbox-exec refuses to nest and the run fails.
    prefix = [] if _network_denied() else [_SANDBOX, "-f", str(RUNTIME / "offline.sb")]
    file = output.with_name(output.name + ".running")
    with file.open("xb") as response:
        os.fchmod(response.fileno(), 0o600)
        subprocess.run([*prefix, *map(str, argv)], check=True, stdout=response, timeout=timeout, env=_CHILD_ENV)
    return file


def _raw_arm(args, arm, vector_file):
    target = args.output / ("vectors-" + arm + ".json")
    if arm.endswith("pytorch"):
        return _outside([args.optional_python, "-I", "-B", Path(__file__).with_name("minilm") / "development_vectors.py", arm,
                         args.base if arm == "base-pytorch" else args.tuned, vector_file], target)
    return _outside([args.node, RUNTIME / "development-vectors.mjs", arm, args.config, vector_file], target)


def _encoder(args, protocol, sources, config):
    apply_torch_threads(1)
    corpora = _checked_corpora(Path(config["inputs"]), sources)
    items = _vector_inputs(corpora)
    inputs_path = args.output / "encoder-inputs.json"
    digest = _write(inputs_path, items)
    arms = {}
    arm_paths = [name for pair in protocol["encoder"]["pairs"] for name in pair]
    scratch = dict((arm["arm"], arm) for arm in _scratch(args.scratch_data, args.scratch_run,
                   corpora["authored"]["bundle_id"], items, digest, protocol["encoder"]["scratch"]))
    for arm in dict.fromkeys(arm_paths):
        width = WIDTH if arm in scratch else 384
        raw = scratch.get(arm)
        if raw is None:
            working = _raw_arm(args, arm, inputs_path)
            raw = _checked_json(working, maximum=_MAX_VECTOR_JSON)
        if raw["arm"] != arm:
            raise ValueError("Unexpected encoder comparison arm.")
        vectors = _checked_vectors(raw, items, width, digest)
        receipt = _write(args.output / ("vectors-" + arm + ".json"), raw)
        if width == 384:
            working.unlink()
        provenance = {key: value for key, value in raw.items() if key != "vectors"}
        provenance.update(vector_receipt_sha256=receipt, width=width, measured_inputs=len(items))
        arms[arm] = {"provenance": provenance, "corpora": {
            name: _score_corpus(name, corpus, vectors) for name, corpus in corpora.items()
        }}
    pairs = [{"before": before, "after": after, "corpora": {
        name: compare_development(arms[before]["corpora"][name], arms[after]["corpora"][name])
        for name in corpora
    }} for before, after in protocol["encoder"]["pairs"]]
    return {"inputs_sha256": digest, "corpora": corpora, "arms": arms, "pairs": pairs}


def _percentile(values, fraction):
    return sorted(values)[ceil(fraction * len(values)) - 1]


def _policy_trace(trace):
    return [trace["original"]["query"], trace["scored"]["query"],
            [(r["kind"], r["entityId"], r["sources"], r["score"]) for r in trace["scored"]["body"]["results"]]]


def _read_hybrid(raw, sources, protocol):
    build = {arm: _checked_json(raw / f"build-{arm}.json") for arm in ("shipping", "tuned")}
    identity = build["shipping"]["index"]
    if build["tuned"]["index"] != identity or identity["entities"] != sources["hybrid"]["entity_count"]:
        raise ValueError("The hybrid indexes cover different frozen inventories.")
    memo = {}
    for arm in build:
        trials = [_checked_json(raw / f"measure-{arm}-{i}.json", maximum=32 * 1024 * 1024)
                  for i in range(1, protocol["resources"]["cold_trials_per_arm"] + 1)]
        floor = protocol["hybrid"]["unanchored_floor"][arm]
        first = trials[0]
        if (any(trial["index"] != identity or trial["policy"] != first["policy"]
                or trial["provider"]["graph_sha256"] != build[arm]["provider"]["graph_sha256"]
                for trial in trials) or first["policy"]["unanchored_floor"] != floor):
            raise ValueError("The hybrid experiment used different recorded policies or indexes.")
        fingerprints = [[_policy_trace(trace) for trace in trial["traces"]] for trial in trials]
        if any(value != fingerprints[0] for value in fingerprints[1:]):
            raise ValueError("The hybrid route's warm ranks or spelling changed across repeats.")
        if len(fingerprints[0]) != sources["hybrid"]["eligible_query_records"]:
            raise ValueError("The hybrid report missed ordinary queries.")
        values = [trace["elapsed_ms"] for trial in trials for trace in trial["traces"]]
        original = [trace["original"]["elapsed_ms"] for trial in trials for trace in trial["traces"]]
        memo[arm] = {"build": build[arm], "metrics": first["metrics"], "traces": first["traces"],
                     "cold_original_ms": [trial["cold_original_ms"] for trial in trials],
                     "warm_observations": len(values), "p50_ms": statistics.median(values),
                     "p95_ms": _percentile(values, 0.95), "cli_original_p95_ms": _percentile(original, 0.95),
                     "search_process_peak_rss_kib": [trial["process_max_rss_kib"] for trial in trials]}
    return {"index": identity, "arms": memo}


def _measure_hybrid(args, config, protocol):
    evidence = args.output / "hybrid-raw"
    evidence.mkdir(mode=0o700)
    selected = evidence / "config.json"
    _write(selected, {**config, "output": str(evidence)})
    trials = {"shipping": 0, "tuned": 0}
    for action, arms in (("build", tuple(trials)), ("measure", protocol["resources"]["warm_order"])):
        for arm in arms:
            if action == "measure":
                trials[arm] += 1
            name = f"{action}-{arm}" + (f"-{trials[arm]}" if action == "measure" else "")
            target = evidence / (name + ".json")
            staged = _outside([args.node, RUNTIME / "hybrid-eval.mjs", action, selected, arm], target)
            staged.rename(target)
    return evidence


def _check_stage(args, config):
    """Refuse a missing or different Outpost stage before anything is measured: hybrid-eval.mjs
    checks the same receipt, but only after the encoder half has run."""
    if args.hybrid_evidence:
        return
    receipt = Path(config["outpost"]) / "stage-receipt.json"
    try:
        raw = receipt.read_bytes() if receipt.is_file() and receipt.stat().st_size <= 8 * 1024 * 1024 else None
    except OSError:
        raw = None
    if raw is not None and sha256(raw).hexdigest() == OUTPOST_STAGE_SHA:
        return
    said, why = (("outpost-stage-missing", "has no readable stage-receipt.json") if raw is None else
                 ("outpost-stage-changed", "has a stage-receipt.json that is not the receipt this version pins"))
    print(said, flush=True)
    print(f"The staged Outpost app at {receipt.parent} {why}. Stage the app again with "
          "examples/embeddings/stage_development.py outpost-app.", file=sys.stderr)
    raise SystemExit(STAGE_REFUSED)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--optional-python", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--scratch-data", type=Path, required=True)
    parser.add_argument("--scratch-run", required=True)
    parser.add_argument("--hybrid-evidence", type=Path, help="An independently measured full protocol directory.")
    return parser


def main():
    """Write a complete development report after checking both experiments' evidence."""
    args = _parser().parse_args()
    args.output.mkdir(mode=0o700)
    config = _checked_json(args.config)
    _check_stage(args, config)
    protocol = _checked_json(FIXTURES / "development-protocol.json", PROTOCOL_SHA)
    sources = _checked_json(FIXTURES / "development-sources.json", SOURCE_SHA)
    result = {"version": 1, "sources_sha256": SOURCE_SHA, "protocol_sha256": PROTOCOL_SHA,
              "host": {"machine": platform.machine(), "system": platform.system(), "release": platform.release()},
              "encoder": _encoder(args, protocol, sources, config),
              "hybrid": _read_hybrid(args.hybrid_evidence or _measure_hybrid(args, config, protocol), sources, protocol)}
    print(_write(args.output / "development-report.json", result))


if __name__ == "__main__":
    main()
