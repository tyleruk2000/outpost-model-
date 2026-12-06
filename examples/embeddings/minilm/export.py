"""Export the exact tuned encoder to local, worker-compatible ONNX files."""

import argparse
import errno
from importlib.metadata import version
import os
from pathlib import Path
import platform
import secrets
import shutil
import socket
import sys
import warnings

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

# The trusted optional entry point also runs with Python's isolated flag.
_SOURCE = Path(__file__).resolve()
sys.path[:0] = [str(_SOURCE.parent), str(_SOURCE.parents[3] / "server")]

from archive import ArchiveError, check_directory_path, matches, parse_json, private_directory, require, snapshot
from inputs import _canonical, _sha
from saved import _publish, _write_member, load_tuned

MAX_GRAPH_BYTES = 128 * 1024**2
OPSET = 17
TOKEN_AXIS = "tokens"
WIDTH = 384
HOST_TOOLS = {
    "torch": "2.15.0", "transformers": "4.57.6", "tokenizers": "0.22.2", "safetensors": "0.8.0",
    "onnx": "1.23.2", "onnxruntime": "1.31.1", "numpy": "2.5.5", "ml-dtypes": "0.7.0",
    "flatbuffers": "25.12.19", "protobuf": "7.36.2", "packaging": "26.4", "typing-extensions": "4.16.0",
    "mpmath": "1.3.0", "sympy": "1.14.0",
}
_ALLOWED_INPUTS = ("input_ids", "attention_mask", "token_type_ids")
_OUTPUT = "last_hidden_state"
_PRECISIONS = {"fp32": "model.fp32.onnx", "q8": "model.q8.onnx"}
_TOKENISER = ("tokenizer.json", "tokenizer_config.json")


def _offline():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as endpoint:
        endpoint.settimeout(1)
        try:
            result = endpoint.connect_ex(("127.0.0.1", 9))
        except OSError as error:
            result = error.errno
    require(result in (errno.EPERM, errno.EACCES), "explicitly disabled local network sockets")


def _tools():
    python = platform.python_version()
    actual = {name: version(name).split("+", 1)[0] for name in HOST_TOOLS}
    require(python == "3.13.5" and actual == HOST_TOOLS, "pinned local export toolchain")
    require(sys.platform == "darwin" and platform.machine() == "arm64", "verified CPU export platform")
    return {"python": python, "platform": "darwin-arm64", **actual}


def _shape(value, dtype, wanted):
    require(value.type.HasField("tensor_type"), "tensor data type")
    tensor = value.type.tensor_type
    require(tensor.elem_type == dtype and len(tensor.shape.dim) == len(wanted), "graph value type and rank")
    for dimension, expected in zip(tensor.shape.dim, wanted, strict=True):
        field = "dim_value" if type(expected) is int else "dim_param"
        require(dimension.WhichOneof("value") == field and getattr(dimension, field) == expected, "graph dimension")


def _tensors_and_ops(graph):
    require(not graph.sparse_initializer, "plain embedded graph initializers")
    for tensor in graph.initializer:
        require(not tensor.external_data and tensor.data_location != TensorProto.EXTERNAL, "graph weights kept in the ONNX file")
        yield tensor
    for node in graph.node:
        require(node.domain in ("", "ai.onnx"), "standard ONNX operators")
        yield node
        for attribute in node.attribute:
            if attribute.type == AttributeProto.GRAPH:
                yield from _tensors_and_ops(attribute.g)
            elif attribute.type == AttributeProto.GRAPHS:
                for nested in attribute.graphs:
                    yield from _tensors_and_ops(nested)
            elif attribute.type in (AttributeProto.TENSOR, AttributeProto.TENSORS):
                tensors = [attribute.t] if attribute.type == AttributeProto.TENSOR else attribute.tensors
                for tensor in tensors:
                    require(not tensor.external_data and tensor.data_location != TensorProto.EXTERNAL, "embedded tensor attributes")
            elif attribute.type in (AttributeProto.SPARSE_TENSOR, AttributeProto.SPARSE_TENSORS):
                raise ArchiveError("Sparse graph tensor attributes are unsupported.")


def graph_contract(path: Path, *, quantised: bool) -> dict:
    """Check the actual bytes, worker tensor contract and used dynamic-q8 weights."""
    path = Path(path)
    with private_directory(path.parent) as directory:
        raw = snapshot(directory, path.name, MAX_GRAPH_BYTES)
        check_directory_path(directory, path.parent)
    try:
        model = onnx.load_model_from_string(raw)
        require(not model.functions and not model.training_info, "single inference graph")
        graph = model.graph
        names = [value.name for value in graph.input]
        require(names in (list(_ALLOWED_INPUTS[:2]), list(_ALLOWED_INPUTS)), "worker graph input names")
        require([value.name for value in graph.output] == [_OUTPUT], "worker graph output name")
        for value in graph.input:
            _shape(value, TensorProto.INT64, [1, TOKEN_AXIS])
        _shape(graph.output[0], TensorProto.FLOAT, [1, TOKEN_AXIS, WIDTH])
        standard = [item.version for item in model.opset_import if item.domain in ("", "ai.onnx")]
        require(standard == [OPSET], "worker graph opset")
        represented = list(_tensors_and_ops(graph))
        weights = {tensor.name for tensor in represented if isinstance(tensor, onnx.TensorProto) and tensor.data_type == TensorProto.INT8}
        nodes = [node for node in represented if isinstance(node, onnx.NodeProto)]
        activation = {node.output[0] for node in nodes if node.op_type == "DynamicQuantizeLinear" and len(node.output) == 3}
        q8_matmul = sum(node.op_type == "MatMulInteger" and len(node.input) >= 2
                        and node.input[0] in activation and node.input[1] in weights for node in nodes)
        integer = {"DynamicQuantizeLinear", "MatMulInteger", "QLinearMatMul"}
        require(q8_matmul > 0 if quantised else not any(node.op_type in integer for node in nodes), "actual dynamic q8 operators and weights")
        onnx.checker.check_model(model, full_check=True)
    except (onnx.checker.ValidationError, ValueError, RuntimeError) as error:
        raise ArchiveError("Invalid ONNX inference graph.") from error
    return {"size": len(raw), "sha256": _sha(raw), "opset": OPSET, "input_names": names, "input_dtype": "int64",
            "input_shape": [1, TOKEN_AXIS], "output_name": _OUTPUT, "output_dtype": "float32",
            "output_shape": [1, TOKEN_AXIS, WIDTH], "q8_matmul_count": q8_matmul, "q8_weights": len(weights)}


class _TokenStates(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, return_dict=False)[0]


def _pin_output_shape(path):
    # The legacy exporter can leave constant output dimensions symbolic after reshapes.
    model = onnx.load_model(path, load_external_data=False)
    [output] = model.graph.output
    dimensions = output.type.tensor_type.shape.dim
    require(len(dimensions) == 3 and dimensions[1].dim_param == TOKEN_AXIS, "dynamic token output axis")
    for axis, value in ((0, 1), (2, WIDTH)):
        require(dimensions[axis].WhichOneof("value") != "dim_value" or dimensions[axis].dim_value == value,
                "known constant output dimension")
        dimensions[axis].dim_value = value
    onnx.save_model(model, path, save_as_external_data=False)


def _write_graphs(encoder, stage, *, per_channel):
    float_path = stage / _PRECISIONS["fp32"]
    q8_path = stage / _PRECISIONS["q8"]
    ids = torch.tensor([[101, 10216, 102]], dtype=torch.int64)
    mask = torch.ones_like(ids)
    types = torch.zeros_like(ids)
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"torch\.onnx(\..*)?")
        torch.onnx.export(_TokenStates(encoder.model.eval()), (ids, mask, types), str(float_path),
                          input_names=list(_ALLOWED_INPUTS), output_names=[_OUTPUT], opset_version=OPSET,
                          dynamic_axes={name: {1: TOKEN_AXIS} for name in (*_ALLOWED_INPUTS, _OUTPUT)},
                          dynamo=False, external_data=False)
    _pin_output_shape(float_path)
    floating = graph_contract(float_path, quantised=False)
    quantize_dynamic(float_path, q8_path, weight_type=QuantType.QInt8, per_channel=per_channel,
                     op_types_to_quantize=["MatMul"], use_external_data_format=False)
    quantised = graph_contract(q8_path, quantised=True)
    return {precision: {"path": _PRECISIONS[precision], **record}
            for precision, record in (("fp32", floating), ("q8", quantised))}


def _native_session(path):
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = settings.inter_op_num_threads = 1
    settings.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=settings, providers=["CPUExecutionProvider"])


def _run_native(session, ids, mask):
    values = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
    inputs = {item.name: values[item.name] for item in session.get_inputs()}
    [result] = session.run([_OUTPUT], inputs)
    require(result.shape == (*ids.shape, WIDTH) and result.dtype == np.float32 and bool(np.isfinite(result).all()),
            "finite native token state shape")
    return result


def _local_shape_checks(stage):
    checks = {}
    for label, name in _PRECISIONS.items():
        session = _native_session(stage / name)
        for length in (2, 256):
            ids = np.asarray([[101, *([10216] * (length - 2)), 102]], dtype=np.int64)
            _run_native(session, ids, np.ones_like(ids))
        del session
        checks[label] = {"lengths": [2, 256], "width": WIDTH, "provider": "CPUExecutionProvider"}
    # The float graph should preserve visible token rows when padding is masked.
    with_pad = np.asarray([[101, 10216, 102, 0, 0]], dtype=np.int64)
    masked = np.asarray([[1, 1, 1, 0, 0]], dtype=np.int64)
    session = _native_session(stage / _PRECISIONS["fp32"])
    unpadded = _run_native(session, with_pad[:, :3], masked[:, :3])
    padded = _run_native(session, with_pad, masked)[:, :3, :]
    quantised = onnx.load_model(stage / _PRECISIONS["q8"], load_external_data=False)
    initializers = list(quantised.graph.initializer)
    word_table = next(tensor for tensor in initializers if tensor.name == "encoder.embeddings.word_embeddings.weight")
    require(word_table.data_type == TensorProto.FLOAT and list(word_table.dims) == [30522, WIDTH], "FP32 word embedding initializer")
    checks["q8"]["initializers"] = {"word_table_bytes": len(word_table.raw_data),
        "float_bytes": sum(len(tensor.raw_data) for tensor in initializers if tensor.data_type == TensorProto.FLOAT),
        "int8_bytes": sum(len(tensor.raw_data) for tensor in initializers if tensor.data_type == TensorProto.INT8)}
    checks["fp32"]["masked_padding_max_abs"] = float(np.max(np.abs(unpadded - padded)))
    require(checks["fp32"]["masked_padding_max_abs"] <= 3e-4, "float ONNX masked-padding control")
    return checks


def _source_bytes(tuned, expected_sha):
    with private_directory(tuned) as folder:
        lineage = snapshot(folder, "lineage.json", 64 * 1024)
        require(_sha(lineage) == expected_sha, "selected tuned lineage digest")
        record = parse_json(lineage)
        data = {name: snapshot(folder, name, 1024**2) for name in (*_TOKENISER, "README.md")}
        require(all({"size": len(raw), "sha256": _sha(raw)} == record["files"][name] for name, raw in data.items()),
                "exact tuned tokenizer and licence bytes")
        check_directory_path(folder, tuned)
    return record, data


def export_onnx(tuned: Path, store: Path, *, expected_lineage_sha256: str, per_channel: bool = True) -> Path:
    """Write both checked ONNX graphs atomically, bound to one selected tuned parent."""
    tuned, store = Path(tuned), Path(store)
    _offline()
    tools = _tools()
    torch.set_num_threads(1)
    ort.disable_telemetry_events()
    encoder = load_tuned(tuned, expected_sha256=expected_lineage_sha256)
    parent, members = _source_bytes(tuned, expected_lineage_sha256)
    with private_directory(store) as directory:
        stage_name = ".onnx-" + secrets.token_hex(16)
        os.mkdir(stage_name, 0o700, dir_fd=directory)
        stage = store / stage_name
        original_stage = os.stat(stage_name, dir_fd=directory, follow_symlinks=False)
        published = False
        try:
            graphs = _write_graphs(encoder, stage, per_channel=per_channel)
            checks = _local_shape_checks(stage)
            members["native-checks.json"] = _canonical(checks)
            meta = {"format": "modellab-minilm-onnx", "version": 1, "parent": {
                "id": parent["id"], "lineage_sha256": expected_lineage_sha256, "checkpoint_sha256": parent["checkpoint_sha256"],
                "base_id": parent["base_id"], "base_weights_sha256": parent["base_weights_sha256"], "run_id": parent["run_id"],
                "step": parent["step"], "bundle_id": parent["bundle_id"], "weights_sha256": parent["files"]["model.safetensors"]["sha256"],
            }, "runtime": tools, "graphs": graphs, "files": {name: {"size": len(raw), "sha256": _sha(raw)} for name, raw in members.items()},
                "policy": {"width": WIDTH, "positions": 256, "utf16_limit": 50_000, "pooling": "mean including markers; length one",
                           "long_text": "consecutive stretches weighted by content length; length one", "batch_size": 1},
                "quantisation": {"format": "dynamic-q8", "weight_type": "QInt8", "per_channel": per_channel, "operations": ["MatMul"]}}
            candidate = "minilm-onnx-" + _sha(_canonical(meta))
            with private_directory(stage) as created:
                for name, raw in members.items():
                    _write_member(created, name, raw)
                _write_member(created, "candidate.json", _canonical({**meta, "id": candidate}))
                for name in _PRECISIONS.values():
                    file = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=created)
                    try:
                        os.fsync(file)
                    finally:
                        os.close(file)
                os.fsync(created)
                require(matches(directory, stage_name, created), "checked private export stage")
                check_directory_path(directory, store)
                _publish(directory, stage_name, candidate)
                published = True
                require(matches(directory, candidate, created), "published ONNX identity")
                os.fsync(directory)
            return store / candidate
        finally:
            if not published:
                try:
                    check_directory_path(directory, store)
                    current = os.stat(stage_name, dir_fd=directory, follow_symlinks=False)
                except (OSError, ArchiveError):
                    pass
                else:
                    if os.path.samestat(current, original_stage):
                        shutil.rmtree(stage)


def main(argv=None):
    """Export from the local terminal using explicitly selected existing files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tuned", type=Path)
    parser.add_argument("store", type=Path)
    parser.add_argument("--expected-lineage-sha256", required=True)
    # One scale per output channel by default, as on the lab's page: docs/embedding-training.md
    # records that the tested one-scale-per-matrix recipe missed the frozen cosine floor.
    parser.add_argument("--per-channel", action=argparse.BooleanOptionalAction, default=True,
                        help="One scale per output channel in each quantised matrix (the default); "
                             "--no-per-channel uses one scale for the whole matrix.")
    args = parser.parse_args(argv)
    try:
        result = export_onnx(args.tuned, args.store, expected_lineage_sha256=args.expected_lineage_sha256, per_channel=args.per_channel)
    except (ArchiveError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, str(error) + "\n")
    print(result)


if __name__ == "__main__":
    main()
