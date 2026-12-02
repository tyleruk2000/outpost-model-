"""Run trusted isolated MiniLM code with bounded local input, output and lifetime."""

from collections.abc import Callable, Sequence
from contextlib import suppress
import json
from math import fsum, hypot, isclose
import os
from pathlib import Path
import selectors
import signal
import subprocess
from tempfile import TemporaryFile
from time import monotonic

from pydantic import ValidationError

from modellab.errors import LabError

from .lexical import TextChunk
from .minilm_protocol import (
    DEADLINE_SECONDS, LICENCE, MAX_BATCH, MAX_IDS, MAX_INPUT_BYTES, MAX_PASSAGES, MAX_RESULT_BYTES, MAX_STRETCHES,
    REPOSITORY, REVISION, TOTAL_ASSET_BYTES,
)
from .minilm_types import MiniLMEvidence, MiniLMEncoding, MiniLMResult
from .types import canonical_bytes

_WORKER = Path(__file__).with_name("minilm_worker.py").resolve()
_EXAMPLE = _WORKER.parents[3] / "examples" / "embeddings" / "minilm"
_ASSET_NAME = f"all-minilm-l6-v2-{REVISION}"
_SETUP_HINT = "Open MiniLM setup for the pinned local files and the separate Python environment."
_ERRORS = {
    "runtime": ("The separate MiniLM environment is unavailable.", _SETUP_HINT, 503),
    "assets": ("The pinned local MiniLM files are missing or failed verification.", _SETUP_HINT, 409),
    "budget": ("MiniLM exceeds the input or saved evidence budget for this search.",
               "Use shorter passages, a smaller snapshot, or a shorter question. Limits are 512 passages, "
               "2,048 stretches and 32 MiB of saved evidence.", 413),
    "timeout": ("The MiniLM search worker reached its deadline.", "Choose a smaller snapshot or try again.", 503),
    "worker": ("The local MiniLM worker did not return valid evidence.", _SETUP_HINT, 503),
}


def _error(kind: str):
    message, hint, status = _ERRORS[kind]
    return LabError("knowledge_minilm_" + kind, message, hint, status)


def _paths(data_dir: Path) -> tuple[Path, Path]:
    return (Path(os.environ.get("MODELLAB_MINILM_PYTHON", str(_EXAMPLE / ".venv" / "bin" / "python"))).expanduser(),
            Path(os.environ.get("MODELLAB_MINILM_ASSETS", str(data_dir / "minilm-assets" / _ASSET_NAME))).expanduser())


def _runtime_present(path: Path) -> bool:
    return path.is_absolute() and path.is_file() and os.access(path, os.X_OK)


def setup_status(data_dir: Path) -> dict:
    """Describe local setup without reading assets, importing libraries or opening a connection."""
    runtime, assets = _paths(data_dir)
    return {
        "runtime_present": _runtime_present(runtime), "asset_directory_present": assets.is_absolute() and assets.is_dir(),
        "repository": REPOSITORY, "revision": REVISION, "licence": LICENCE, "total_bytes": TOTAL_ASSET_BYTES,
        "source_url": f"https://huggingface.co/{REPOSITORY}/tree/{REVISION}",
        "default_destination": f"<lab data folder>/minilm-assets/{_ASSET_NAME}",
        "runtime_directory": "examples/embeddings/minilm",
        "limits": {"passages": MAX_PASSAGES, "stretches": MAX_STRETCHES, "ids_per_stretch": MAX_IDS,
                   "batch_rows": MAX_BATCH, "seconds": DEADLINE_SECONDS, "evidence_bytes": MAX_RESULT_BYTES},
    }


def _reap(child: subprocess.Popen) -> None:
    if child.poll() is None:
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
    child.wait()


def _exchange(program: list[str], request: bytes, check_stop: Callable[[], None],
              *, timeout: float = DEADLINE_SECONDS) -> bytes:
    check_stop()
    deadline = monotonic() + timeout
    env = {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    # File input lets us drain just one non-blocking pipe while still letting
    # the worker start and stop independently. The temporary file is anonymous.
    with TemporaryFile() as stdin:
        stdin.write(request)
        stdin.seek(0)
        try:
            child = subprocess.Popen(program, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     env=env, close_fds=True, start_new_session=True)
        except OSError:
            raise _error("runtime") from None
        try:
            assert child.stdout is not None
            with child.stdout as stdout, selectors.DefaultSelector() as selector:
                os.set_blocking(stdout.fileno(), False)
                selector.register(stdout, selectors.EVENT_READ)
                received = bytearray()
                while selector.get_map() or child.poll() is None:
                    check_stop()
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise _error("timeout")
                    interval = min(0.05, remaining)
                    if not selector.get_map():
                        with suppress(subprocess.TimeoutExpired):
                            child.wait(timeout=interval)
                        continue
                    for key, _ in selector.select(interval):
                        try:
                            part = os.read(key.fd, min(65536, MAX_RESULT_BYTES + 1 - len(received)))
                        except BlockingIOError:
                            continue
                        if not part:
                            selector.unregister(stdout)
                        received.extend(part)
                        if len(received) > MAX_RESULT_BYTES:
                            raise _error("budget")
                if child.returncode:
                    raise _error("worker")
        finally:
            _reap(child)
    check_stop()
    return bytes(received)


def _valid_encoding(encoding: MiniLMEncoding) -> bool:
    ids = encoding.token_ids
    if (len(encoding.pieces) != len(ids) or encoding.content_count != len(ids) - 2
            or ids[0] != 101 or ids[-1] != 102):
        return False
    if (encoding.invalid_reason == "empty") != (encoding.content_count == 0):
        return False
    last = 0
    for stretch in encoding.stretches:
        start, end = stretch.content_start, stretch.content_end
        expected = (101, *ids[start + 1:end + 1], 102)
        actual = stretch.input_ids
        leftover = len(actual) - len(expected)
        if (start != last or not start <= end <= encoding.content_count or leftover < 0
                or actual != expected + (0,) * leftover
                or stretch.attention_mask != (1,) * len(expected) + (0,) * leftover):
            return False
        last = end
    unit_norm = hypot(*encoding.coordinates)
    return (last == encoding.content_count and (encoding.invalid_reason is not None or
            (encoding.pooled_norm > 1e-12 and isclose(unit_norm, 1.0, abs_tol=1e-5))))


def encode(data_dir: Path, question: str, chunks: Sequence[TextChunk], check_stop: Callable[[], None]) -> MiniLMResult:
    """Start one offline worker, then validate and pair its outputs with the requested chunks."""
    runtime, assets = _paths(data_dir)
    if not _runtime_present(runtime):
        raise _error("runtime")
    if not assets.is_absolute() or not assets.is_dir():
        raise _error("assets")
    if len(chunks) > MAX_PASSAGES:
        raise _error("budget")
    request = canonical_bytes({"question": question, "passages": [{"id": chunk.id, "text": chunk.text} for chunk in chunks]})
    if len(request) > MAX_INPUT_BYTES:
        raise _error("budget")
    raw = _exchange([str(runtime), "-I", "-B", str(_WORKER), str(assets)], request, check_stop)
    if len(raw) < 256:
        try:
            error = json.loads(raw).get("error")
            if error in {"runtime", "assets", "budget"}:
                raise _error(error)
        except (AttributeError, ValueError, TypeError):
            pass
        raise _error("worker")
    try:
        result = MiniLMResult.model_validate_json(raw)
    except ValidationError:
        raise _error("worker") from None
    encodings = (result.query, *(row.encoding for row in result.passages))
    if (tuple(row.chunk_id for row in result.passages) != tuple(chunk.id for chunk in chunks)
            or result.identity.asset_sha256.get("tokenizer.json") != result.identity.tokeniser_sha256
            or sum(len(encoding.stretches) for encoding in encodings) > MAX_STRETCHES):
        raise _error("worker")
    for encoding in encodings:
        check_stop()
        if not _valid_encoding(encoding):
            raise _error("worker")
    return result


def cosine(query: MiniLMEncoding, chunk: MiniLMEncoding) -> tuple[float | None, MiniLMEvidence]:
    """Retain the dot product and both actual norms of the final vectors."""
    q_norm, c_norm = hypot(*query.coordinates), hypot(*chunk.coordinates)
    dot = None if query.invalid_reason or chunk.invalid_reason else fsum(
        first * second for first, second in zip(query.coordinates, chunk.coordinates, strict=True))
    score = None if dot is None else dot / (q_norm * c_norm)
    return score, MiniLMEvidence(encoding=chunk, query_norm=q_norm, chunk_norm=c_norm, dot_product=dot)
