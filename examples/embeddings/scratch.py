"""Train and inspect a scratch encoder in an explicit, separate offline Model lab folder."""

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from modellab.config import apply_torch_threads, torch_threads
from modellab.embeddings.scratch_inspect import (
    EvaluationRequest, InspectRequest, ReplayRequest, evaluate_saved, inspect_saved, replay_saved,
)
from modellab.embeddings.store import load_pair_bundle
from modellab.errors import LabError
from modellab.lab import open_lab
from modellab.training.embedding_saved import require_embedding_kind, require_privacy
from modellab.training.runs import RunStore


def _selection(parser, *, against=False):
    group = parser.add_mutually_exclusive_group()
    prefix = "against-" if against else ""
    for name in ("text", "query", "passage"):
        group.add_argument(f"--{prefix}{name}")


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Separate offline working directory. Do not use the running app's data folder.")
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train", help="Train on one saved bundle")
    train.add_argument("--bundle", required=True)
    train.add_argument("--steps", "--updates", dest="steps", type=int)
    train.add_argument("--checkpoint-interval", type=int)
    train.add_argument("--batch-queries", type=int)
    train.add_argument("--temperature", type=float)
    train.add_argument("--dropout", type=float)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--seed", type=int)
    train.add_argument("--checkpoint-location-id")

    resume = actions.add_parser("resume", help="Continue from the latest exact full saved step")
    resume.add_argument("--run", required=True)
    inspect = actions.add_parser("inspect", help="Print an actual saved encoder trace")
    replay = actions.add_parser("next-update", help="Replay an update without changing the run")
    evaluate = actions.add_parser("evaluate", help="Score one frozen question at two exact saved steps")
    for action in (inspect, replay, evaluate):
        action.add_argument("--run", required=True)
        action.add_argument("--confirm-private", action="store_true", help="Acknowledge private evidence on stdout")
    for action in (inspect, replay):
        action.add_argument("--step", type=int, required=True)
    _selection(inspect)
    _selection(inspect, against=True)
    for setting in ("head", "position", "coordinate", "pad-to"):
        inspect.add_argument(f"--{setting}", type=int)
    inspect.add_argument("--trace-output", type=Path,
                         help="Write a new NumPy exercise input using this pooling trace and its next update")
    inspect.add_argument("--allow-private-output", action="store_true",
                         help="Also acknowledge writing private evidence to the requested trace file")
    replay.add_argument("--alternate-temperature", type=float)
    evaluate.add_argument("--earlier", type=int, required=True)
    evaluate.add_argument("--later", type=int, required=True)
    evaluate.add_argument("--query", required=True)
    evaluate.add_argument("--top-k", type=int, default=3)
    return parser


def _selected(args, prefix=""):
    for kind in ("text", "query", "passage"):
        value = getattr(args, prefix + kind)
        if value is not None:
            return {"kind": kind, "text" if kind == "text" else "id": value}
    return None


def _write_trace(path, result):
    raw = json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path.expanduser(), "x", encoding="utf-8", opener=_private_file) as target:
        target.write(raw)


def _private_file(path, flags):
    return os.open(path, flags, 0o600)


def _inspection(args, store, run):
    selection = _selected(args)
    if selection is None:
        bundle = load_pair_bundle(store.root.parent, run.config["pair_bundle_id"])
        first = next(q for q in bundle.queries if q.use == "train_example")
        selection = {"kind": "query", "id": first.id}
    options = {key: value for key in ("head", "position", "coordinate", "pad_to")
               if (value := getattr(args, key)) is not None}
    result = inspect_saved(store, run.id, InspectRequest(
        step=args.step, input=selection, against=_selected(args, "against_"),
        confirm_private=args.confirm_private, **options))
    if args.trace_output:
        if run.config["embedding_input_evidence"]["private"] and not args.allow_private_output:
            raise LabError("embedding_private_output_confirmation", "The requested file would contain private evidence.",
                           "Pass --allow-private-output only for your chosen private file.", status=409)
        replay = replay_saved(store, run.id, ReplayRequest(step=args.step, confirm_private=args.confirm_private))
        if replay["revision"] != result["revision"]:
            raise LabError("checkpoint_changed", "The saved step changed between the two reads.", status=409)
        _write_trace(args.trace_output, {"version": 1, "pooling": result["input"]["trace"],
                                        "update": replay["standard"]["trace"]})
    return result


def _run(args):
    data_dir = args.data_dir.expanduser()
    lab = open_lab(data_dir)
    store = RunStore(data_dir)
    if args.action == "train":
        options = {key: value for key in ("steps", "checkpoint_interval", "batch_queries", "temperature",
                   "dropout", "learning_rate", "seed", "checkpoint_location_id")
                   if (value := getattr(args, key)) is not None}
        run_id = lab.train_embedding(args.bundle, options)
    elif args.action == "resume":
        run_id = lab.resume_embedding(args.run)
    else:
        apply_torch_threads(torch_threads())
        run = store.get(args.run, measure=False, recover_placed=False)
        require_embedding_kind(run)
        require_privacy(run, args.confirm_private)
        if args.action == "inspect":
            return _inspection(args, store, run)
        if args.action == "next-update":
            return replay_saved(store, run.id, ReplayRequest(
                step=args.step, alternate_temperature=args.alternate_temperature, confirm_private=args.confirm_private))
        return evaluate_saved(store, run.id, EvaluationRequest(
            earlier_step=args.earlier, later_step=args.later, query_id=args.query, top_k=args.top_k,
            confirm_private=args.confirm_private))

    run = store.get(run_id)
    return {"run_id": run.id, "status": run.status, "step": run.step,
            "checkpoints": run.checkpoints, "disk_bytes": run.disk_bytes, "device": "cpu",
            "elapsed_s": (run.hardware_summary or {}).get("duration_s")}


def main():
    """Run one explicit operation and print structured results or errors."""
    args = _parser().parse_args()
    try:
        result = _run(args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (LabError, ValidationError, OSError) as error:
        if isinstance(error, LabError):
            info = {"code": error.code, "message": error.message, "hint": error.hint}
        elif isinstance(error, ValidationError):
            info = {"code": "invalid_request", "message": "Check the encoder command's options and IDs.", "hint": None}
        else:
            info = {"code": "embedding_output_error", "message": "The requested offline file could not be written.",
                    "hint": "Choose a new file in a writable folder."}
        print(json.dumps({"error": info, "run_id": getattr(error, "run_id", getattr(args, "run", None))}),
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
