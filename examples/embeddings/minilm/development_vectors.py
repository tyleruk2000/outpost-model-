"""Encode only the supplied frozen development texts with checked CPU FP32 MiniLM."""
import errno
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import resource
import socket
import sys
from time import perf_counter

import torch

_SOURCE = Path(__file__).resolve()
sys.path[:0] = [str(_SOURCE.parent), str(_SOURCE.parents[3] / "server")]

from modellab.knowledge.minilm_protocol import PACKAGE_VERSIONS
from reader import load_base
from saved import load_tuned


_LINEAGE_SHA256 = "6706de1b136aade3fc9288b89b8e6f241f0e00482e71d4c579b0dd745b2f927f"
_TUNED_ID = "all-minilm-l6-v2-tuned-daa6af663c050cef385666c6017e2a8b447b5a037b0a903242be5cca7a338c44"


def main():
    """Return actual checked vectors, encoding evidence and process-local timings."""
    arm, model_path, input_path = sys.argv[1:]
    if sys.version_info[:2] != (3, 13) or any(version(name).split("+")[0] != expected
                                             for name, expected in PACKAGE_VERSIONS.items()):
        raise ValueError("The pinned optional Python runtime is unavailable.")
    try:
        with socket.create_connection(("127.0.0.1", 9), timeout=1):
            raise ValueError("The offline guard did not refuse a network socket.")
    except OSError as error:
        if error.errno not in (errno.EPERM, errno.EACCES):
            raise ValueError("The offline guard could not be verified.") from error
    if arm not in {"base-pytorch", "tuned-pytorch"}:
        raise ValueError("Unknown CPU FP32 comparison arm.")
    raw = Path(input_path).read_bytes()
    inputs = json.loads(raw)
    if not isinstance(inputs, list) or len(inputs) != 61 or len({row["id"] for row in inputs}) != len(inputs):
        raise ValueError("Unexpected development vector inventory.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = perf_counter()
    if arm == "base-pytorch":
        encoder = load_base(Path(model_path))
        assets = encoder.receipt.sha256
        artifact_bytes = encoder.receipt.total_bytes
    else:
        encoder = load_tuned(Path(model_path), expected_id=_TUNED_ID, expected_sha256=_LINEAGE_SHA256)
        if encoder.lineage["files"]["model.safetensors"]["sha256"] != "45935e076a75c246ce8d5603a2ae7fddb3d809130272b0c4a30c1557152865ed":
            raise ValueError("The tuned weights changed.")
        assets = {name: spec["sha256"] for name, spec in encoder.lineage["files"].items()}
        artifact_bytes = sum(spec["size"] for spec in encoder.lineage["files"].values())
    loaded = perf_counter()
    vectors = []
    for item in inputs:
        row_start = perf_counter()
        measured = encoder.embed(item["text"])
        vector = measured.final.vector
        data = vector.numpy().tobytes()
        vectors.append({
            "id": item["id"], "input_sha256": sha256(item["text"].encode("utf-16-le")).hexdigest(),
            "vector_sha256": sha256(data).hexdigest(), "values": vector.tolist(),
            "wall_ms": (perf_counter() - row_start) * 1000,
            "retained_utf16_units": measured.encoding.retained_utf16_units,
            "omitted_utf16_units": measured.encoding.omitted_utf16_units,
            "stretches": len(measured.encoding.stretches),
        })
    print(json.dumps({
        "arm": arm, "inputs_sha256": sha256(raw).hexdigest(), "torch": torch.__version__,
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "load_ms": (loaded - start) * 1000, "assets": assets,
        "artifact_bytes": artifact_bytes,
        "process_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "vectors": vectors,
    }, allow_nan=False))


if __name__ == "__main__":
    main()
