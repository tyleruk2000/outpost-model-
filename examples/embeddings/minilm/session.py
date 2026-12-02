"""The lab's local MiniLM session, using the same offline implementation as its CLI."""

from collections import Counter
from dataclasses import asdict, fields
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import sys

# Invoked with -I. These two directories are fixed relative to this checked-in
# entry point and are independent of the data directory or the person's inputs.
_here = Path(__file__).resolve()
sys.path[:0] = [str(_here.parent), str(_here.parents[3] / "server")]

from modellab.knowledge.minilm_protocol import PACKAGE_VERSIONS
from modellab.minilm_session_protocol import (
    MAX_EVALUATION_OUTPUT, MAX_FRAME, MAX_INSPECT_INPUT, MAX_INSPECT_OUTPUT,
    FrameError, check_request, decode_frame, encode_frame, make_reply,
)


class _Refusal(Exception):
    """A fixed public reason with no copied paths, text or dependency errors."""


def _must(condition, code="protocol"):
    if not condition:
        raise _Refusal(code)


def _arguments(args, *keys):
    _must(args.keys() == set(keys))


def _flag(value):
    _must(type(value) is bool)
    return value


def _digest(value):
    from inputs import SHA

    _must(type(value) is str and SHA.fullmatch(value))
    return value


def _runtime():
    _must(sys.version_info[:2] == (3, 13), "runtime")
    _must(all(os.environ.get(flag) == "1" for flag in (
        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
    )), "runtime")
    try:
        versions = {name: version(name) for name in PACKAGE_VERSIONS}
    except PackageNotFoundError:
        raise _Refusal("runtime") from None
    _must(all(versions[name].split("+", 1)[0] == exact for name, exact in PACKAGE_VERSIONS.items()), "runtime")
    return {"python": platform.python_version(), **versions}


def _torch():
    import torch

    torch.set_num_threads(1)


def _input(root, confirmed):
    from inputs import InputError, read_minilm_input

    try:
        inputs = read_minilm_input(root / "projection")
    except (InputError, OSError):
        raise _Refusal("inputs") from None
    _must(not inputs.private or confirmed, "private")
    return inputs


def _config(value):
    from adapt import AdaptConfig, AdaptationError

    _must(type(value) is dict)
    _arguments(value, *(field.name for field in fields(AdaptConfig)))
    try:
        return AdaptConfig(**value)
    except AdaptationError:
        raise _Refusal("inputs") from None


def _base(path):
    from assets import AssetError, verify_base

    try:
        return verify_base(path)
    except (AssetError, OSError):
        raise _Refusal("assets") from None


class _Tokeniser:
    """The checked pretrained tokeniser used for preparation without encoder weights."""

    def __init__(self, base, receipt):
        from assets import read_base_tokeniser
        from reader import checked_tokeniser

        self.receipt = receipt
        self.rules = checked_tokeniser(read_base_tokeniser(base))

    def tokenise(self, text):
        from reader import tokenise_text

        return tokenise_text(self.rules, text)


def _prepared(run_id, step, inputs, prepared, config):
    from saved import _identity

    return {
        "identity": asdict(_identity(run_id, step, inputs, prepared, config)),
        "private": inputs.private,
        "counts": prepared.counts,
        "split_evidence": {name: asdict(split) for name, split in inputs.splits.items()},
        "exclusions": {
            "queries": dict(Counter(row.reason for row in prepared.excluded_queries)),
            "passages": dict(Counter(row.reason for row in prepared.excluded_passages)),
            "negative_edges": dict(Counter(row.reason for row in prepared.excluded_negative_edges)),
        },
    }


def _read_checkpoint_arguments(command, args):
    from saved import CheckpointIdentity

    _arguments(args, "identity", "sha256", "confirm_private")
    received = args["identity"]
    _must(type(received) is dict)
    _arguments(received, *(field.name for field in fields(CheckpointIdentity)))
    _must(received["run_id"] == command["run_id"] and type(received["step"]) is int
          and received["step"] == command["expected_step"], "checkpoint")
    return CheckpointIdentity(**received), _digest(args["sha256"]), _flag(args["confirm_private"])


def _write_projection(root, inputs):
    from archive import publish_file

    folder = root / "embedded-projection"
    folder.mkdir(mode=0o700)
    publish_file(folder / "bundle.jsonl", inputs.bundle_jsonl)
    publish_file(folder / "selection.json", inputs.selection_json)


class _Session:
    def __init__(self, root, base, runtime):
        self.root, self.base, self.runtime = root, base, runtime
        self.run_id = None
        self.request_ids = set()
        self.state = None

    def handle(self, command):
        if self.run_id is None:
            self.run_id = command["run_id"]
        request_id = command["request_id"]
        _must(command["run_id"] == self.run_id and request_id not in self.request_ids and len(self.request_ids) < 512)
        self.request_ids.add(request_id)
        op, step, args = command["op"], command["expected_step"], command["arguments"]
        if self.state is not None:
            _must(step == self.state.completed and op in {"update", "save", "close"})
            if op == "update":
                return self.update(args)
            if op == "save":
                return self.save(args)
        elif op in {"prepare", "start"}:
            _must(step == 0)
            return self.prepare(args) if op == "prepare" else self.start(args)
        elif op == "restore":
            return self.restore(command)
        elif op == "ready":
            _must(step == 0)
            _arguments(args, "require_assets")
            require_assets = _flag(args["require_assets"])
            try:
                import reader  # Load the pinned runtime without loading model weights.
            except (ImportError, OSError, RuntimeError):
                raise _Refusal("runtime") from None
            return {"runtime": self.runtime, "base": asdict(_base(self.base)) if require_assets else None}
        elif op in {"inspect_base", "inspect_checkpoint", "evaluate_checkpoint", "export"}:
            return self.read(command)
        _must(op == "close")
        _arguments(args)
        return {}

    def prepare(self, args):
        from assets import AssetError
        from inputs import InputError, prepare_training_input

        _arguments(args, "config", "confirm_private")
        config = _config(args["config"])
        inputs = _input(self.root, _flag(args["confirm_private"]))
        _torch()
        receipt = _base(self.base)
        try:
            rules = _Tokeniser(self.base, receipt)
        except (AssetError, OSError):
            raise _Refusal("assets") from None
        try:
            prepared = prepare_training_input(inputs, rules)
        except InputError:
            raise _Refusal("inputs") from None
        _must(bool(prepared.queries), "empty")
        return _prepared(self.run_id, 0, inputs, prepared, config)

    def start(self, args):
        from adapt import create_adaptation
        from assets import AssetError

        _arguments(args, "config", "confirm_private", "expected_prepared_sha256")
        config = _config(args["config"])
        inputs = _input(self.root, _flag(args["confirm_private"]))
        prepared = _digest(args["expected_prepared_sha256"])
        _torch()
        try:
            state = create_adaptation(self.base, inputs, config, run_id=self.run_id)
        except (AssetError, OSError):
            raise _Refusal("assets") from None
        _must(state.prepared.prepared_sha256 == prepared, "inputs")
        self.state = state
        return _prepared(self.run_id, 0, state.inputs, state.prepared, state.config)

    def restore(self, command):
        from saved import load_adaptation

        identity, digest, confirmed = _read_checkpoint_arguments(command, command["arguments"])
        _torch()
        try:
            state = load_adaptation(self.root / "read-checkpoint.safetensors", expected=identity, expected_sha256=digest)
        except (ValueError, OSError, RuntimeError):
            raise _Refusal("checkpoint") from None
        _must(not state.inputs.private or confirmed, "private")
        _write_projection(self.root, state.inputs)
        self.state = state
        return _prepared(self.run_id, state.completed, state.inputs, state.prepared, state.config)

    def update(self, args):
        from adapt import run_adaptation_update

        _arguments(args, "trace")
        update = run_adaptation_update(self.state, trace=_flag(args["trace"]))
        trace = _output(self.root / "update-trace.json", update.trace_json) if update.trace_json is not None else None
        return {"metrics": update.metrics(), "trace": trace}

    def save(self, args):
        from inputs import _canonical
        from saved import save_adaptation_observed

        _arguments(args)
        saved, evaluation = save_adaptation_observed(self.root / "write-checkpoint.safetensors", self.state)
        _output(self.root / "evaluation.json", _canonical(evaluation))
        return {"checkpoint": asdict(saved)}

    def read(self, command):
        op, step, args = command["op"], command["expected_step"], command["arguments"]
        _torch()
        if op == "inspect_base":
            _arguments(args, "trace")
            _must(step == 0)
            from assets import AssetError
            from reader import load_base

            try:
                encoder = load_base(self.base)
            except (AssetError, OSError):
                raise _Refusal("assets") from None
            return _inspect(self.root, encoder, args["trace"], step)

        extras = {"inspect_checkpoint": "trace", "evaluate_checkpoint": "reference"}
        fields = ("identity", "sha256", "confirm_private")
        _arguments(args, *fields, *([extras[op]] if op in extras else []))
        checked = {name: args[name] for name in fields}
        encoder, inputs, assets, record = _open_encoder(self.root / "read-checkpoint.safetensors", command, checked)
        _write_projection(self.root, inputs)
        if op == "inspect_checkpoint":
            return _inspect(self.root, encoder, args["trace"], step)
        if op == "export":
            from saved import _export_opened
            from inputs import _sha

            _must(step > 0, "checkpoint")
            store = self.root / "tuned"
            store.mkdir(mode=0o700)
            path = _export_opened(store, encoder, inputs, assets, record, confirm_private=args["confirm_private"])
            return {"id": path.name, "lineage_sha256": _sha((path / "lineage.json").read_bytes())}

        from evaluate import compare_evaluations, evaluate_adaptation
        from inputs import _canonical, _sha

        measured = evaluate_adaptation(encoder, inputs, step=step)
        report = {"version": 1, "identity": record["identity"], **asdict(measured),
                  "recorded_evaluation_sha256": _sha(_canonical(record["evaluation"]))}
        del encoder
        if args["reference"] is not None:
            _must(type(args["reference"]) is dict)
            reference, base_inputs, _, baseline = _open_encoder(
                self.root / "compare-checkpoint.safetensors", {**command, "expected_step": 0}, args["reference"],
            )
            _must(inputs.bundle_jsonl == base_inputs.bundle_jsonl and inputs.selection_json == base_inputs.selection_json,
                  "checkpoint")
            comparison = evaluate_adaptation(reference, base_inputs, step=0)
            report["reference"] = {"identity": baseline["identity"], **asdict(comparison),
                                   "recorded_evaluation_sha256": _sha(_canonical(baseline["evaluation"]))}
            report["paired"] = compare_evaluations(comparison, measured)
        raw = _canonical(report)
        _must(len(raw) <= MAX_EVALUATION_OUTPUT, "worker")
        return {"artifact": _output(self.root / "full-evaluation.json", raw)}


def _open_encoder(path, command, args):
    from saved import _open

    identity, digest, confirmed = _read_checkpoint_arguments(command, args)
    try:
        encoder, inputs, assets, record = _open(path, expected=identity, expected_sha256=digest)
    except (ValueError, OSError, RuntimeError):
        raise _Refusal("checkpoint") from None
    _must(not inputs.private or confirmed, "private")
    return encoder, inputs, assets, record


def _inspect(root, encoder, location, step):
    from archive import check_directory_path, parse_json, private_directory, snapshot
    from minilm import _json_value
    from reader import TraceSelection

    _must(location is None or type(location) is list and len(location) == 5
          and all(type(value) is int and value >= 0 for value in location), "selection")
    try:
        with private_directory(root) as folder:
            raw = snapshot(folder, "inspect-input.json", MAX_INSPECT_INPUT)
            check_directory_path(folder, root)
        input_ = parse_json(raw)
        _must(type(input_) is dict and input_.keys() == {"text"} and type(input_["text"]) is str, "selection")
        selection = None if location is None else TraceSelection(*location)
        observation = encoder.embed(input_["text"], trace=selection)
    except (ValueError, OSError, OverflowError):
        raise _Refusal("selection") from None
    report = {"version": 1, "step": step, "architecture": encoder.architecture, "lineage": encoder.lineage,
              "base_weights_sha256": encoder.receipt.sha256["model.safetensors"], "observation": observation}
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, sort_keys=True, default=_json_value,
                         separators=(",", ":")).encode("utf-8")
    _must(len(encoded) <= MAX_INSPECT_OUTPUT, "worker")
    return {"artifact": _output(root / "inspection.json", encoded)}


def _output(path, raw):
    from archive import publish_file
    from inputs import _sha

    publish_file(path, raw)
    return {"size": len(raw), "sha256": _sha(raw)}


def main():
    """Serve strict commands from stdin and publish only bounded responses to stdout."""
    if len(sys.argv) != 2:
        return 2
    base = Path(sys.argv[1])
    if not base.is_absolute():
        return 2
    try:
        runtime = _runtime()
    except _Refusal:
        runtime = None
    session = _Session(Path.cwd(), base, runtime)
    while raw := sys.stdin.buffer.readline(MAX_FRAME + 2):
        try:
            command = decode_frame(raw)
            check_request(command)
        except FrameError:
            return 2
        status = 0
        try:
            _must(runtime is not None, "runtime")
            reply = make_reply(command, result=session.handle(command))
            frame = encode_frame(reply)
        except _Refusal as error:
            status = 2
            frame = encode_frame(make_reply(command, error=error.args[0]))
        except Exception:
            status = 2
            frame = encode_frame(make_reply(command, error="worker"))
        sys.stdout.buffer.write(frame)
        sys.stdout.buffer.flush()
        if status or command["op"] == "close":
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
