"""Import, verify and inspect a pinned MiniLM on the local CPU."""

import argparse
import codecs
import json
import sys
from dataclasses import fields, is_dataclass, replace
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
    args = parser.parse_args()
    try:
        if args.command == "import":
            result = {"model": str(import_base(args.source, args.store))}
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
