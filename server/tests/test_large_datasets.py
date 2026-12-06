"""Large datasets: every stage of a build reads a large file a piece at a time, gives
exactly what reading it whole gives, keeps within a memory ceiling, and stops at the
per-dataset cap.

The memory ceiling is measured, not asserted from the code: a child process builds a
16 MB text with the lab's piece sizes scaled down in proportion, and the most it
allocates at once is held to half the text's size, less than holding its bytes alone,
and well under what a whole read is measured to take in a separately warmed child.
"""

import multiprocessing
import random

import pytest

from modellab.datasets import build_process, records, sources
from modellab.errors import LabError


@pytest.fixture(autouse=True)
def _no_internet(monkeypatch):
    """No test here may reach the internet: the fetcher's name lookups fail (the local
    fixtures are addressed as 127.0.0.1, which needs none)."""
    import socket

    from modellab.datasets import fetch

    def refuse(host: str, port: int) -> list[str]:
        raise socket.gaierror(f"the tests do not look up {host}")

    monkeypatch.setattr(fetch, "_lookup", refuse)


def pieces_of(text: str, rng: random.Random) -> list[str]:
    cuts = sorted(rng.sample(range(len(text) + 1), min(len(text) + 1, rng.randint(0, 6))))
    out, last = [], 0
    for cut in [*cuts, len(text)]:
        out.append(text[last:cut])
        last = cut
    return out


def test_passages_found_piece_by_piece_are_those_of_the_whole_text(monkeypatch):
    monkeypatch.setattr(records, "PASSAGE_CHARS", 7)  # long passages are cut too, often
    rng = random.Random(0)
    alphabet = ["a", "b", " ", "\n", "\r", "\r\n", "\n\n", "é"]
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        start = rng.randint(0, 5)
        assert list(records.stream_passages(iter(pieces_of(text, rng)), start)) == list(records.passages(text, start)), text


def test_statistics_counted_piece_by_piece_are_those_of_the_whole_text(monkeypatch):
    monkeypatch.setattr(sources, "_STATS_SLICE", 9)
    rng = random.Random(1)
    alphabet = ["a", "B", "don't", " ", "\n", "\t", "é", "ß", "’", "_", "1", "x y"]
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        whole, streamed = sources.TextStats(), sources.TextStats()
        whole.add(text)
        streamed.add_stream(iter(pieces_of(text, rng)))
        assert streamed.result() == whole.result(), text


def test_ids_encoded_piece_by_piece_are_those_of_the_whole_text():
    from modellab.datasets import encoded
    from modellab.tokenisers import encode_process
    from modellab.tokenisers.bpe import BPETokeniser

    tokeniser = BPETokeniser.train("the cat sat on the mat. the dog  sat\n\n on a log\t", 300)
    rng = random.Random(2)
    alphabet = ["a", "t", "he", " ", "  ", "\n", "\t", "é", "x y", " the"]
    for _ in range(2000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        pieces = pieces_of(text, rng)
        start = rng.choice([0, *(end for end, _ in encode_process.bpe_pieces(tokeniser, text, 0))])
        assert list(encode_process.bpe_stream(tokeniser, iter(pieces), start)) == list(encode_process.bpe_pieces(tokeniser, text, start))
        step, skip = rng.randint(1, 7), rng.randint(0, len(text))
        sliced = [(min(at + step, len(text)), text[at : at + step]) for at in range(skip, len(text), step)]
        assert list(encoded._slices(iter(pieces), step, skip)) == sliced


def test_a_large_build_stays_under_a_memory_ceiling_far_below_reading_it_whole(tmp_path):
    import dataset_children

    size = 16_000_000
    context = multiprocessing.get_context("spawn")

    def measure(name, *, read_whole):
        queue = context.Queue()
        child = context.Process(
            target=dataset_children.measure_large_build,
            args=(str(tmp_path / name), size, queue),
            kwargs={"read_whole": read_whole},
        )
        child.start()
        try:
            result = queue.get(timeout=60)
        finally:
            child.join(10)
            queue.close()
        assert child.exitcode == 0
        return result

    streamed = measure("streamed", read_whole=False)
    whole = measure("whole", read_whole=True)
    # Half the text: the build's own allocations peak near 3.5 MB, so holding the text
    # whole as bytes, a NumPy array or an Arrow buffer (each about 20 MB) is caught too.
    ceiling = size // 2
    assert streamed["fingerprint"] == whole["fingerprint"]
    assert streamed["built"] < ceiling and streamed["encoded"] < ceiling, streamed
    assert whole["built"] > ceiling, whole  # the measurement would catch a build that held it whole


def test_the_sources_are_held_to_the_per_dataset_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "1000")
    for name in ("a.txt", "b.txt"):
        (tmp_path / name).write_text("words " * 100, encoding="utf-8")  # 600 bytes each
    manifest = [{"source": 0, "path": name, "file": str(tmp_path / name), "kind": "text", "encoding": "utf-8"} for name in ("a.txt", "b.txt")]
    with pytest.raises(LabError) as caught:
        build_process.read_files(manifest, tmp_path / "out")
    assert caught.value.code == "dataset_too_large" and "1,000 bytes" in caught.value.message and "b.txt" in caught.value.message


def test_a_page_or_pdf_too_large_to_read_in_pieces_is_skipped_with_the_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(build_process, "MAX_BYTES", 100)
    (tmp_path / "page.html").write_text("<p>" + "word " * 100 + "</p>", encoding="utf-8")
    (tmp_path / "note.txt").write_text("Some text.", encoding="utf-8")
    manifest = [{"source": 0, "path": name, "file": str(tmp_path / name), "kind": kind, "encoding": "utf-8"}
                for name, kind in (("page.html", "html"), ("note.txt", "text"))]  # fmt: skip
    result = build_process.read_files(manifest, tmp_path / "out")
    assert [entry["path"] for entry in result["files"]] == ["note.txt"]
    assert "only plain text is read a piece at a time" in result["skipped"][0]["reason"]


def test_the_cap_is_read_from_the_environment(monkeypatch):
    monkeypatch.delenv("MODELLAB_MAX_DATASET_BYTES", raising=False)
    assert sources.max_dataset_bytes() == 20_000_000_000
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "5")
    assert sources.max_dataset_bytes() == 5
    monkeypatch.setenv("MODELLAB_MAX_DATASET_BYTES", "lots")
    with pytest.raises(LabError) as caught:
        sources.max_dataset_bytes()
    assert caught.value.code == "bad_max_dataset_bytes"


def test_the_duplicate_steps_stop_with_the_reason_before_they_run_out_of_memory(monkeypatch):
    from modellab.datasets import cleaning

    monkeypatch.setattr(cleaning, "REMEMBERED_BYTES", 110 * 50)  # fifty passages' worth, scaled down
    cleaner = cleaning.Cleaner([cleaning.CleaningStep(name="exact_duplicates")])
    with pytest.raises(LabError) as caught:
        cleaner.clean_passages([f"passage {i}\n\n" for i in range(100)])
    assert caught.value.code == "cleaning_too_large" and "51 passages" in caught.value.message
    assert "2 GB" in caught.value.message and "without that step" in caught.value.hint


def test_a_character_tokeniser_of_a_large_split_is_trained_in_the_background(lab, monkeypatch):
    import time

    from modellab.tokenisers import store as tokenisers

    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    small = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    assert small["status"] == "ready"
    monkeypatch.setattr(tokenisers, "CHAR_IN_REQUEST_CHARS", 10)  # the sample counts as large
    large = lab.client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "char"}).json()
    assert large["status"] == "training"
    deadline = time.monotonic() + 10
    while (found := lab.client.get(f"/api/tokenisers/{large['id']}").json())["status"] == "training":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    assert found["status"] == "ready" and found["vocab_size"] == small["vocab_size"]


def test_the_memory_each_kept_passage_costs_is_not_underestimated():
    """The guard above is only as good as its per-passage figures, so they are measured
    here, on whichever machine runs the tests, and must not be below what is used.
    On 6 Dec 2026 (Apple arm64, Python 3.15.2) 20,000 random 40-word passages measured
    7,309 bytes each for the near-duplicate step and 200,000 measured 91 for the exact step."""
    import random
    import tracemalloc

    from modellab.datasets import cleaning

    rng = random.Random(0)
    words = [f"w{i}" for i in range(50_000)]
    passages = [" ".join(rng.choice(words) for _ in range(40)) for _ in range(3_000)]
    near = cleaning._NearDuplicates(0.8)
    near.is_duplicate("a warm-up passage, so one-off allocations are not counted per passage")
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        for passage in passages:
            near.is_duplicate(passage)
        used = (tracemalloc.get_traced_memory()[0] - before) / (len(near.kept) - 1)
    finally:
        tracemalloc.stop()
    assert len(near.kept) - 1 == len(passages)
    assert used <= cleaning._REMEMBERED_EACH["near_duplicates"], used
