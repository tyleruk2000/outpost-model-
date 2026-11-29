"""Readers for the dataset-building child, for tests (module-level, so a spawned child
can import them by name)."""

import time


def sleeping_read(manifest, out, progress):
    """A reader that never finishes in time."""
    time.sleep(60)


def failing_read(manifest, out, progress):
    """A reader that fails."""
    raise RuntimeError("the test's reader fails")


def sleeping_decode(manifest, out, progress):
    """A Parquet decoder that says it has started, then never finishes in time."""
    progress(0, 1, manifest[0]["label"])
    time.sleep(60)


def measure_streamed_build(folder: str, size: int, queue) -> None:
    """In a child process of its own: make `size` bytes of plain text, build it read a
    piece at a time and encode its training split, then build it again read whole, and
    put on `queue` how far the peak memory rose for each (bytes) and both fingerprints.

    The pieces, row groups and streaming threshold are scaled down from the lab's (8 MiB
    pieces, files over 64 MiB) in proportion, so a 12 MB text stands for a large one.
    """
    import random
    import resource
    import sys
    from pathlib import Path

    import pyarrow.parquet  # noqa: F401 - loaded before the baseline, as every build loads it

    from modellab.datasets import build_process, encoded, records, store
    from modellab.tokenisers import encode_process
    from modellab.tokenisers.char import CharTokeniser

    build_process.PIECE_BYTES, build_process.CLEAN_CHARS, records.ROW_GROUP_CHARS = 256 * 1024, 128_000, 64_000
    build_process.STREAM_ABOVE_BYTES = 1024**2
    unit = 1 if sys.platform == "darwin" else 1024  # ru_maxrss is bytes on macOS, kilobytes on Linux

    def status(field: str) -> int | None:
        try:
            with open("/proc/self/status", encoding="ascii") as file:
                for line in file:
                    if line.startswith(field + ":"):
                        return int(line.split()[1]) * 1024
        except OSError:
            return None
        return None

    def stage_start() -> int:
        """Start measuring a stage: Linux's peak (VmHWM) is reset to now, since
        `ru_maxrss` outlives `exec` and so would start from the parent's peak (pytest's,
        with PyTorch loaded); returns the memory in use now."""
        try:
            with open("/proc/self/clear_refs", "w", encoding="ascii") as file:
                file.write("5")
            return status("VmRSS")
        except OSError:
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit

    def peak() -> int:
        return status("VmHWM") or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit

    folder = Path(folder)
    rng = random.Random(0)
    words = [f"w{i}" for i in range(5000)]
    block = "".join(" ".join(rng.choice(words) for _ in range(rng.randint(20, 120))) + ".\n\n" for _ in range(1500))
    text_path = folder / "big.txt"
    with open(text_path, "w", encoding="utf-8") as file:
        for _ in range(size // len(block) + 1):  # paragraphs of words, a block of them repeated
            file.write(block)
    tiny = folder / "tiny.txt"
    tiny.write_text("A few words.\n\nAnd more.\n" * 50, encoding="utf-8")

    def build(path: Path, out: Path) -> dict:
        out.mkdir()
        return build_process.read_files([{"source": 0, "path": path.name, "file": str(path), "kind": "text", "encoding": "utf-8"}], out)

    build(tiny, folder / "warm")  # every module and pool in use, before the baseline
    base = stage_start()
    streamed = build(text_path, folder / "streamed")
    built = peak() - base
    # Encode its training split with a character tokeniser, as training would, a piece at a time.
    source = {"kind": "records", "files": [str(folder / "streamed" / entry["path"]) for entry in streamed["data_files"] if entry["split"] == "train"]}
    seen: set[str] = set()
    for piece in store.iter_source(source, 128_000):  # pieces of 4 million characters, scaled down too
        seen.update(piece)
    tokeniser = CharTokeniser(sorted(seen))
    writer = encode_process.ShardWriter(folder / "shards", "train", "uint16", 1_000_000, {})
    (folder / "shards").mkdir()
    for end, piece in encoded._slices(store.iter_source(source, 128_000), 128_000, 0):
        writer.add(end, tokeniser.encode(piece))
    writer.close()
    streamed_and_encoded = peak() - base
    build_process.STREAM_ABOVE_BYTES = 10**12  # read whole, as before
    base = stage_start()
    whole = build(text_path, folder / "whole")
    queue.put({
        "built": built, "encoded": streamed_and_encoded, "whole": peak() - base,
        "fingerprints": [streamed["fingerprint"], whole["fingerprint"]],
    })  # fmt: skip


def read_require_child(manifest, out, progress, **options):
    """Read a local document only when running in a real spawned build process."""
    import multiprocessing

    from modellab.datasets.build_process import read_files

    assert multiprocessing.parent_process() is not None
    return read_files(manifest, out, progress, **options)
