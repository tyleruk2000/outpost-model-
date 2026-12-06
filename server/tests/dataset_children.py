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


def measure_large_build(folder: str, size: int, queue, *, read_whole: bool) -> None:
    """Build a deterministic large text in a fresh child and report its peak memory in bytes.

    What is measured is the most memory the build held at once: the peak of Python's
    allocations (`tracemalloc`) plus the peak of pyarrow's pool, from just before the
    build. Not the process's resident memory: the allocator keeps freed pages resident,
    and how many depends on how the process was scheduled. A streamed build whose own
    allocations peaked at 3.3 MB was measured at 23 to 29 MB resident on an idle Mac
    and 29 to 37 MB with a dozen copies running, past the 32 MB ceiling it then had, while reading
    the whole text peaked at 70 MB of allocations. NumPy arrays, `array` buffers and
    Arrow buffers are counted (NumPy reports its data to `tracemalloc`); memory a native
    library takes from the system allocator itself, or a file mapped into memory, is not.
    Nothing on this path does either for the text: the tokeniser here is Python.

    The streamed case includes encoding its training split in the same memory window.
    The whole-read control gets its own warmed process so earlier peaks cannot mask it.
    Scale the piece size, row groups and streaming threshold down for the 16 MB fixture.
    """
    import random
    import tracemalloc
    from pathlib import Path

    import pyarrow
    import pyarrow.parquet  # noqa: F401 - loaded before the baseline, as every build loads it

    from modellab.datasets import build_process, encoded, records, store
    from modellab.tokenisers import encode_process
    from modellab.tokenisers.char import CharTokeniser

    build_process.PIECE_BYTES, build_process.CLEAN_CHARS, records.ROW_GROUP_CHARS = 256 * 1024, 128_000, 64_000
    build_process.STREAM_ABOVE_BYTES = 10**12 if read_whole else 1024**2
    pool = pyarrow.default_memory_pool()

    def peak() -> int:
        """The most held at once since `tracemalloc.start()`. Pyarrow's peak cannot be
        reset; its pool's peak since the process began (the warm-up's included) is
        counted whole, so the sum can only overstate."""
        return tracemalloc.get_traced_memory()[1] + pool.max_memory()

    folder = Path(folder)
    folder.mkdir()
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
    tracemalloc.start()
    dataset_dir = folder / "dataset"
    result = build(text_path, dataset_dir)
    measured = {"built": peak(), "fingerprint": result["fingerprint"]}
    if read_whole:
        queue.put(measured)
        return
    # Encode its training split with a character tokeniser, as training would, a piece at a time.
    source = {"kind": "records", "files": [str(dataset_dir / entry["path"]) for entry in result["data_files"] if entry["split"] == "train"]}
    seen: set[str] = set()
    for piece in store.iter_source(source, 128_000):  # pieces of 4 million characters, scaled down too
        seen.update(piece)
    tokeniser = CharTokeniser(sorted(seen))
    writer = encode_process.ShardWriter(folder / "shards", "train", "uint16", 1_000_000, {})
    (folder / "shards").mkdir()
    for end, piece in encoded._slices(store.iter_source(source, 128_000), 128_000, 0):
        writer.add(end, tokeniser.encode(piece))
    writer.close()
    measured["encoded"] = peak()
    queue.put(measured)


def read_require_child(manifest, out, progress, **options):
    """Read a local document only when running in a real spawned build process."""
    import multiprocessing

    from modellab.datasets.build_process import read_files

    assert multiprocessing.parent_process() is not None
    return read_files(manifest, out, progress, **options)
