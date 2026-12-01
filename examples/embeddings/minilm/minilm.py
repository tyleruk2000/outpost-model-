"""Import, verify and inspect a pinned MiniLM on the local CPU."""

import argparse
import codecs
import json
import sys
from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path
from typing import BinaryIO

from assets import import_base


def _json_value(value):
    if is_dataclass(value):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    from torch import Tensor

    if isinstance(value, Tensor):
        return value.tolist()
    raise TypeError(f"Cannot report a {type(value).__name__} value.")


def _positive_threads(value: str) -> int:
    threads = int(value)
    if threads < 1:
        raise argparse.ArgumentTypeError("Choose at least one CPU thread.")
    return threads


def _read_stdin(stream: BinaryIO, limit: int) -> tuple[str, int]:
    """Read strict UTF-8 in chunks and keep only the model's UTF-16 prefix."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    prefix = bytearray()
    total_bytes = 0
    try:
        while chunk := stream.read(65_536):
            utf16 = decoder.decode(chunk).encode("utf-16-le")
            total_bytes += len(utf16)
            prefix.extend(utf16[:2 * limit - len(prefix)])
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        raise ValueError("Inspect expects valid UTF-8 input on stdin.") from None
    omitted = (total_bytes - len(prefix)) // 2
    return prefix.decode("utf-16-le", errors="replace"), omitted


def _adapt_commands(commands):
    train = commands.add_parser("adapt", help="Start full-encoder training from verified local inputs.")
    train.add_argument("base", type=Path)
    train.add_argument("input", type=Path)
    train.add_argument("--run-id", required=True)
    for name, kind, default in (
        ("steps", int, 12),
        ("checkpoint-interval", int, 6),
        ("batch-queries", int, 2),
        ("temperature", float, 0.2),
        ("learning-rate", float, 0.00002),
        ("dropout", float, 0.1),
        ("seed", int, 7),
    ):
        train.add_argument("--" + name, type=kind, default=default)
    resume = commands.add_parser("resume", help="Continue from a complete saved update.")
    resume.add_argument("checkpoint", type=Path)
    for child in (train, resume):
        child.add_argument("output", type=Path)
        child.add_argument("--until-step", type=int)
        child.add_argument("--trace-last", type=Path)
    export = commands.add_parser("export", help="Publish inference files from trained weights.")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("store", type=Path)
    export.add_argument("--confirm-private", action="store_true")
    measure = commands.add_parser("evaluate", help="Score the projected train and validation inventories.")
    measure.add_argument("kind", choices=("base", "checkpoint", "tuned"))
    measure.add_argument("model", type=Path)
    measure.add_argument("input", type=Path)
    measure.add_argument("output", type=Path)
    measure.add_argument("--compare-base", type=Path, help="Also score this pinned base on the identical input.")
    saved = commands.add_parser("inspect-checkpoint", help="Inspect a verified saved training step.")
    tuned = commands.add_parser("inspect-tuned", help="Inspect a verified tuned inference folder.")
    for child in (saved, tuned):
        child.add_argument("model", type=Path)
        child.add_argument(
            "--trace", type=int, nargs=5, metavar=("STRETCH", "LAYER", "HEAD", "POSITION", "COORDINATE")
        )
    for child in (resume, export, saved, tuned, measure):
        child.add_argument(
            "--expect-sha256", help="Expected full checkpoint, tuned lineage file, or base weights SHA-256."
        )
    for child in (train, resume, export, measure, saved, tuned):
        child.add_argument("--threads", type=int, choices=range(1, 9), default=1)


def _fresh(path):
    import os

    from archive import member_name, private_directory

    with private_directory(path.parent) as fd:
        try:
            os.stat(member_name(path.name), dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            return
        raise ValueError("Choose a fresh MiniLM output path.")


def _train(args):
    from adapt import AdaptConfig, create_adaptation, run_adaptation_update
    from archive import private_directory, publish_file, require
    from inputs import _sha, read_minilm_input
    from saved import load_adaptation, save_adaptation

    starting = args.command == "adapt"
    with private_directory(args.output):
        pass
    if starting:
        config = AdaptConfig(**{f.name: getattr(args, f.name) for f in fields(AdaptConfig)})
        state = create_adaptation(args.base, read_minilm_input(args.input), config, run_id=args.run_id)
    else:
        state = load_adaptation(args.checkpoint, expected_sha256=args.expect_sha256)
    end = state.config.steps if args.until_step is None else args.until_step
    require((0 if starting else state.completed + 1) <= end <= state.config.steps, "planned stop boundary")
    scheduled = {n for n in range(state.completed + 1, end + 1) if n % state.config.checkpoint_interval == 0} | {end}
    if starting:
        scheduled.add(0)
    outputs = {n: args.output / f"step_{n}.safetensors" for n in scheduled}
    for path in outputs.values():
        _fresh(path)
    if args.trace_last:
        require(
            end > state.completed and args.trace_last.absolute() not in {p.absolute() for p in outputs.values()},
            "trace output or boundary",
        )
        _fresh(args.trace_last)
    checkpoints = 0
    while True:
        if state.completed in scheduled:
            receipt = save_adaptation(outputs[state.completed], state)
            print(
                json.dumps({"event": "checkpoint", "path": str(outputs[state.completed]), **asdict(receipt)}),
                flush=True,
            )
            checkpoints += 1
        if state.completed == end:
            break
        result = run_adaptation_update(state, trace=args.trace_last is not None and state.completed + 1 == end)
    summary = {"event": "stopped", "run_id": state.run_id, "step": end, "checkpoints_written": checkpoints}
    if not starting:
        summary["input_verification"] = _verification(args)
    if args.trace_last:
        publish_file(args.trace_last, result.trace_json)
        summary["trace"] = {
            "path": str(args.trace_last),
            "sha256": _sha(result.trace_json),
            "size": len(result.trace_json),
        }
    return summary


def _verification(args):
    return (
        "matched supplied SHA-256" if args.expect_sha256 is not None else "locally supplied, checked for consistency"
    )


def _saved_command(args):
    from archive import check_digest, publish_file, require
    from evaluate import compare_evaluations, evaluate_adaptation
    from inputs import _canonical, _sha, read_minilm_input
    from reader import MAX_UTF16_UNITS, TraceSelection, load_base
    from saved import export_tuned, load_tuned, open_checkpoint_encoder

    if args.command in ("adapt", "resume"):
        return _train(args)
    if args.command == "export":
        path = export_tuned(
            args.checkpoint, args.store, confirm_private=args.confirm_private, expected_sha256=args.expect_sha256
        )
        return {
            "path": str(path),
            "id": path.name,
            "checkpoint_verification": _verification(args),
            "lineage_sha256": _sha(_canonical(load_tuned(path, expected_id=path.name).lineage)),
        }
    kind = args.kind if args.command == "evaluate" else args.command.removeprefix("inspect-")
    if kind == "checkpoint":
        encoder = open_checkpoint_encoder(args.model, expected_sha256=args.expect_sha256)
        step = encoder.lineage["identity"]["step"]
    elif kind == "tuned":
        encoder = load_tuned(args.model, expected_sha256=args.expect_sha256)
        step = encoder.lineage["step"]
    else:
        encoder = load_base(args.model)
        check_digest(encoder.receipt.sha256["model.safetensors"], args.expect_sha256)
        step = 0
    source = {
        "kind": kind,
        "step": step,
        "verification": _verification(args) if kind != "base" else "verified upstream pins",
        "lineage": encoder.lineage,
        "base_weights_sha256": encoder.receipt.sha256["model.safetensors"],
    }
    if args.command == "evaluate":
        _fresh(args.output)
        inputs = read_minilm_input(args.input)
        result = evaluate_adaptation(encoder, inputs, step=step)
        report = {"version": 1, "source": source, "selection_sha256": inputs.selection_sha256, **asdict(result)}
        if args.compare_base:
            baseline = evaluate_adaptation(load_base(args.compare_base), inputs, step=0)
            report.update(base=asdict(baseline), paired=compare_evaluations(baseline, result))
        raw = _canonical(report)
        require(len(raw) <= 32 * 1024**2, "evaluation report size")
        publish_file(args.output, raw)
        return {
            "step": step,
            "path": str(args.output),
            "sha256": _sha(raw),
            "size": len(raw),
            "selection_sha256": inputs.selection_sha256,
        }
    prefix, omitted = _read_stdin(sys.stdin.buffer, MAX_UTF16_UNITS)
    selection = TraceSelection(*args.trace) if args.trace is not None else None
    emb = encoder.embed(prefix, trace=selection)
    return {
        **source,
        "architecture": encoder.architecture,
        "policy": emb.policy,
        "content_pieces": emb.encoding.content_count,
        "retained_utf16_units": emb.encoding.retained_utf16_units,
        "omitted_utf16_units": omitted,
        "stretches": len(emb.encoding.stretches),
        "vector_sha256": _sha(emb.final.vector.numpy().tobytes()),
        "norm_before_normalisation": emb.final.norm.item(),
        "trace": emb.trace,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("import", help="Verify and copy all approved files from a local folder.")
    stage.add_argument("source", type=Path)
    stage.add_argument("store", type=Path, help="An existing lab-owned folder.")
    for command, description in [
        ("verify", "Verify the files and load the pinned encoder and tokeniser."),
        ("inspect", "Read UTF-8 input from stdin and report the actual tokens and pooling."),
    ]:
        child = commands.add_parser(command, help=description)
        child.add_argument("model", type=Path)
        child.add_argument("--threads", type=_positive_threads, default=1)
        if command == "inspect":
            child.add_argument("--trace", type=int, nargs=5, metavar=("STRETCH", "LAYER", "HEAD", "POSITION", "COORDINATE"),
                               help="Choose one stretch, layer, head, position and coordinate. All are zero-based.")
    _adapt_commands(commands)
    args = parser.parse_args()
    try:
        if args.command == "import":
            result = {"model": str(import_base(args.source, args.store))}
        elif args.command not in ("inspect", "verify"):
            from reader import torch
            torch.set_num_threads(args.threads)
            result = _saved_command(args)
        else:
            from reader import MAX_UTF16_UNITS, TraceSelection, load_base, torch

            torch.set_num_threads(args.threads)
            model = load_base(args.model)
            result = {"assets": model.receipt, "architecture": model.architecture, "cpu_threads": torch.get_num_threads()}
            if args.command == "inspect":
                prefix, omitted = _read_stdin(sys.stdin.buffer, MAX_UTF16_UNITS)
                selection = TraceSelection(*args.trace) if args.trace is not None else None
                embedding = model.embed(prefix, trace=selection)
                encoding = replace(embedding.encoding, omitted_utf16_units=omitted)
                result["embedding"] = replace(embedding, encoding=encoding)
        print(json.dumps(result, default=_json_value, ensure_ascii=True, allow_nan=False))
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
