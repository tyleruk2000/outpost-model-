"""The optional Spark bridge's API, checked exchange, and process ownership."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from modellab.datasets import builds
from modellab.errors import LabError


def _post(lab, **body):
    return lab.client.post("/api/datasets", json={"name": "Disposable dataset", **body})


def _wait_for(check, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.025)
    pytest.fail("Timed out waiting for the dataset operation")


def _finished(lab, dataset_id, seconds=10):
    def check():
        result = lab.client.get(f"/api/datasets/{dataset_id}").json()
        return result if result["status"] != "building" else None
    return _wait_for(check, seconds)


def test_processors_is_static_and_python_keeps_its_defaults(lab, monkeypatch):
    monkeypatch.delenv("MODELLAB_SPARK_JAVA_HOME", raising=False)
    datasets = lab.data_dir / "datasets"
    before = set(datasets.glob("*"))
    result = lab.client.get("/api/datasets/processors")
    assert result.status_code == 200
    assert result.json() == {
        "default": "python",
        "python": {"available": True},
        "spark": {
            "available": False,
            "reason": "not_configured",
            "source_types": ["sample", "text", "upload"],
            "limits": {"documents": 1000, "document_utf8_bytes": 4194304, "total_utf8_bytes": 16777216},
        },
    }
    assert set(datasets.glob("*")) == before
    bad = _post(lab, processor="something else")
    assert bad.status_code == 422
    assert bad.json()["error"]["code"] == "invalid_request"
    unavailable = _post(lab, processor="spark")
    assert unavailable.status_code == 503
    assert unavailable.json()["error"]["code"] == "spark_unavailable"
    assert set(datasets.glob("*")) == before
    for selection in ({}, {"processor": "python"}):
        ready = _post(lab, **selection).json()
        assert (ready["status"], ready["processor"], ready["processor_receipt"]) == ("ready", "python", None)
    path = datasets / ready["id"] / "info.json"
    legacy = json.loads(path.read_bytes())
    del legacy["processor"]
    del legacy["processor_receipt"]
    path.write_text(json.dumps(legacy))
    details = lab.client.get(f"/api/datasets/{ready['id']}").json()
    assert (details["processor"], details["processor_receipt"]) == ("python", None)
    legacy.update(status="failed", error={"code": "fixture"})
    path.write_text(json.dumps(legacy))
    (path.parent / "request.json").write_text(json.dumps({"sources": [{"type": "sample"}]}))
    (path.parent / "data").rename(path.parent / "old-data")
    if (path.parent / "sources").exists():
        (path.parent / "sources").rename(path.parent / "old-sources")
    retried = lab.client.post(f"/api/datasets/{ready['id']}/retry").json()
    assert (retried["status"], retried["processor"], retried["processor_receipt"]) == ("building", "python", None)
    assert _finished(lab, ready["id"])["status"] == "ready"


@pytest.mark.parametrize("source", [
    {"type": "folder", "path": "ignored"},
    {"type": "url", "url": "https://example.invalid"},
    {"type": "public", "id": "ignored"},
    {"type": "hub", "id": "owner/data", "config": "default", "split": "train", "column": "text"},
    {"type": "site", "start_url": "https://example.invalid"},
    {"type": "outpost_mcp", "receipt_id": "111111111111"},
    {"type": "outpost", "path": "ignored"},
    {"type": "export", "path": "ignored"},
    {"type": "zim", "path": "ignored", "article_count": 1},
    None,
])
def test_spark_rejects_ineligible_sources_before_ordinary_checks(lab, monkeypatch, source):
    def should_not_run(*args, **kwargs):
        pytest.fail("Spark eligibility must happen before checking sources")
    monkeypatch.setattr(builds, "check_sources", should_not_run)
    selection = {"sources": [{"type": "sample"}, source]} if source else {"source_dir": "ignored"}
    result = _post(lab, processor="spark", **selection)
    assert result.status_code == 400, result.json()
    assert result.json()["error"]["code"] == "spark_unsupported_source"
    assert not list((lab.data_dir / "datasets").glob("*"))


def _exchange(root, texts=("", "Short", "More text 🧪 e\u0301 and last.")):
    from modellab.datasets import spark

    source = root / "documents.jsonl"
    with spark.InputWriter(source) as writer:
        for text in texts:
            writer.add(text)
        metadata = writer.metadata()
    return metadata


def test_prepared_input_is_utf8_compact_and_bounded(tmp_path):
    from modellab.datasets import spark

    texts = ("", "short", "The character 🧪 and a combining e\u0301.")
    result = _exchange(tmp_path, texts)
    raw = (tmp_path / "documents.jsonl").read_bytes()
    assert raw.splitlines() == [
        json.dumps({"ordinal": i, "text": text}, ensure_ascii=False, separators=(",", ":")).encode()
        for i, text in enumerate(texts)
    ]
    assert raw.endswith(b"\n")
    assert result == {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "serialized_bytes": len(raw),
        "documents": [{"utf8_sha256": hashlib.sha256(text.encode()).hexdigest(), "chars": len(text)} for text in texts],
    }
    for i, text in enumerate(("\0", "\ud800")):
        with spark.InputWriter(tmp_path / f"bad-{i}") as writer, pytest.raises(LabError) as rejected:
            writer.add(text)
        assert rejected.value.code == "spark_invalid_input"
    with spark.InputWriter(tmp_path / "count") as writer:
        for _ in range(1000):
            writer.add("")
        with pytest.raises(LabError) as rejected:
            writer.add("")
        assert rejected.value.code == "spark_input_limit"
    block = "a" * 4194304
    with spark.InputWriter(tmp_path / "bytes") as writer:
        with pytest.raises(LabError) as rejected:
            writer.add(block + "a")
        assert rejected.value.code == "spark_input_limit"
        for _ in range(4):
            writer.add(block)
        with pytest.raises(LabError) as rejected:
            writer.add("a")
        assert rejected.value.code == "spark_input_limit"


def test_prepared_input_checks_serialized_escaping(tmp_path, monkeypatch):
    from modellab.datasets import spark

    monkeypatch.setattr(spark, "MAX_LINE_BYTES", 64)
    monkeypatch.setattr(spark, "MAX_FILE_BYTES", 80)
    with spark.InputWriter(tmp_path / "documents.jsonl") as writer:
        with pytest.raises(LabError) as rejected:
            writer.add("\x01" * 10)
        assert rejected.value.code == "spark_input_limit"
        writer.add("\x01" * 5)
        with pytest.raises(LabError) as rejected:
            writer.add("\x01" * 5)
        assert rejected.value.code == "spark_input_limit"


def _json_line(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def _result(tmp_path, *, texts=("", "Short", "More text 🧪 e\u0301 and last.")):
    from modellab.datasets import spark

    job = tmp_path / "spark"
    job.mkdir()
    expected = _exchange(job, texts)
    result = job / "result"
    result.mkdir()
    pairs = []
    for text in texts:
        cut = len(text) - len(text) // 10
        pairs.append((text[:cut], text[cut:]))
    raw = b"".join(_json_line({"ordinal": i, "train": train, "validation": validation})
                   for i, (train, validation) in enumerate(pairs))
    receipt = dict(schema_version=1, engine="spark", engine_version=spark.ENGINE_VERSION, documents=len(texts),
                   train_chars=sum(len(train) for train, _ in pairs),
                   validation_chars=sum(len(validation) for _, validation in pairs),
                   source_sha256=expected["source_sha256"], output_sha256=hashlib.sha256(raw).hexdigest(), elapsed_seconds=0.5)
    (result / "splits.jsonl").write_bytes(raw)
    (result / "receipt.json").write_bytes(_json_line(receipt))
    return result, expected, pairs, receipt


def test_valid_output_preserves_empty_halves_and_documents(tmp_path):
    from modellab.datasets import build_process, records, spark

    result, expected, pairs, receipt = _result(tmp_path)
    assert spark.read_result(result, expected, engine_version=spark.ENGINE_VERSION) == (pairs, receipt)
    files = [{"source": i, "path": f"Original {i}.txt"} for i in range(len(pairs))]
    build_process.write_spark_files([], tmp_path, None, files=files, cleaning_steps=[], spark_input=expected,
                                    engine_version=spark.ENGINE_VERSION)
    written = json.loads((tmp_path / "result.json").read_bytes())
    assert written["processor_receipt"] == receipt
    for index, split in enumerate(("train", "val")):
        paths = records.split_files(tmp_path, written["data_files"], split)
        assert records.read_split_text(paths) == "\n\n".join(pair[index] for pair in pairs)
        rows = list(records.iter_rows(paths))
        assert any(row["doc"] == "Original 2.txt" for row in rows)


@pytest.mark.parametrize("case", ["missing", "fifo", "symlink", "hardlink", "extra", "directory_link"])
def test_unsafe_output_is_rejected_without_reaching_writer(tmp_path, monkeypatch, case):
    from modellab.datasets import build_process, records, spark

    result, expected, _, _ = _result(tmp_path)
    path = result / "splits.jsonl"
    if case == "extra":
        (result / "extra").mkdir()
    elif case == "directory_link":
        moved = result.with_name("private-result")
        result.rename(moved)
        result.symlink_to(moved, target_is_directory=True)
    else:
        original = path.with_name("private-splits")
        path.rename(original)
        if case == "fifo":
            os.mkfifo(path)
        elif case == "symlink":
            path.symlink_to(original)
        elif case == "hardlink":
            os.link(original, path)
        if case != "hardlink":
            original.rename(tmp_path / "private-splits")
        else:
            original.rename(tmp_path / "hard-linked-splits")

    def should_not_run(*args, **kwargs):
        pytest.fail("No record writer may be constructed before full validation")

    monkeypatch.setattr(records, "SplitWriter", should_not_run)
    with pytest.raises(LabError) as rejected:
        build_process.write_spark_files([], tmp_path, None, files=[], cleaning_steps=[], spark_input=expected,
                                       engine_version=spark.ENGINE_VERSION)
    assert rejected.value.code == "spark_invalid_result"
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("field,value", [
    ("schema_version", True), ("engine", "python"), ("engine_version", "0.0.0"), ("documents", True),
    ("train_chars", -1), ("validation_chars", 1.5), ("source_sha256", "a" * 64), ("output_sha256", "a" * 64),
    ("elapsed_seconds", 120.1), ("elapsed_seconds", float("nan")), ("elapsed_seconds", True),
    ("unexpected", 0), ("raw", b'\xef\xbb\xbf{}'), ("raw", b"\xff"), ("raw", b'{"documents":1,"documents":2}'),
    ("raw", b" " * 4097),
])
def test_receipt_requires_exact_types_counts_and_digests(tmp_path, field, value):
    from modellab.datasets import spark

    result, expected, _, receipt = _result(tmp_path)
    receipt[field] = value
    (result / "receipt.json").write_bytes(value if field == "raw" else _json_line(receipt))
    with pytest.raises(LabError) as rejected:
        spark.read_result(result, expected, engine_version=spark.ENGINE_VERSION)
    assert rejected.value.code == "spark_invalid_result"


@pytest.mark.parametrize("case", [
    b'{"ordinal":true,"train":"","validation":""}\n',
    b'{"ordinal":0.0,"train":"","validation":""}\n',
    b'{"ordinal":1,"train":"","validation":""}\n',
    b'{"ordinal":0,"ordinal":0,"train":"","validation":""}\n',
    b'{"ordinal":0,"train":"","validation":"","other":0}\n',
    b'{"ordinal":0,"train":"\\u0000","validation":""}\n',
    b'{"ordinal":0,"train":"\\ud800","validation":""}\n',
    b'{"ordinal":0,"train":"\xff","validation":""}\n',
    b'\xef\xbb\xbf{"ordinal":0,"train":"","validation":""}\n',
    b'{"ordinal":0,"train":"","validation":""}',
    b'{"ordinal":0, "train":"","validation":""}\n',
    b'\n',
    b'{"ordinal":0,"train":"!" ,"validation":""}\n',
])
def test_splits_reject_malformed_rows_even_with_matching_whole_file_hash(tmp_path, case):
    from modellab.datasets import spark

    result, expected, _, receipt = _result(tmp_path)
    splits = result / "splits.jsonl"
    raw = case + splits.read_bytes().split(b"\n", 1)[1]
    splits.write_bytes(raw)
    receipt["output_sha256"] = hashlib.sha256(raw).hexdigest()
    (result / "receipt.json").write_bytes(_json_line(receipt))
    with pytest.raises(LabError) as rejected:
        spark.read_result(result, expected, engine_version=spark.ENGINE_VERSION)
    assert rejected.value.code == "spark_invalid_result"


@pytest.mark.parametrize("case", ["same_length", "wrong_cut", "line_size", "file_size", "replacement", "short"])
def test_checked_result_cannot_change_the_cleaned_split_or_file_identity(tmp_path, monkeypatch, case):
    from modellab.datasets import spark

    result, expected, _, receipt = _result(tmp_path, texts=("A longer text.",))
    path = result / "splits.jsonl"
    good = path.read_bytes()
    if case == "same_length":
        raw = good.replace(b"A longer", b"B longer")
        path.write_bytes(raw)
        receipt["output_sha256"] = hashlib.sha256(raw).hexdigest()
    elif case == "wrong_cut":
        raw = good.replace(b'text","validation":"."', b'tex","validation":"t."')
        path.write_bytes(raw)
        receipt.update(output_sha256=hashlib.sha256(raw).hexdigest(), train_chars=12, validation_chars=2)
    elif case == "line_size":
        monkeypatch.setattr(spark, "MAX_LINE_BYTES", len(good) - 1)
    elif case == "file_size":
        monkeypatch.setattr(spark, "MAX_FILE_BYTES", len(good) - 1)
    elif case == "short":
        path.write_bytes(good[:-1])
    else:
        load = spark._json

        def swap_during_read(data):
            if b'"ordinal"' in data:
                moved = tmp_path / "replaced.jsonl"
                path.rename(moved)
                path.write_bytes(good)
            return load(data)

        monkeypatch.setattr(spark, "_json", swap_during_read)
    (result / "receipt.json").write_bytes(_json_line(receipt))
    with pytest.raises(LabError) as rejected:
        spark.read_result(result, expected, engine_version=spark.ENGINE_VERSION)
    assert rejected.value.code == "spark_invalid_result"


def test_preparation_uses_one_cleaner_and_retained_ordinals(tmp_path, monkeypatch):
    from modellab.datasets import build_process, records

    manifest = []
    texts = [b"First kept passage.", b"First kept passage.", b"\xff", b"Another kept passage."]
    for i, text in enumerate(texts):
        path = tmp_path / f"Source {i}.txt"
        path.write_bytes(text)
        manifest.append({"file": str(path), "path": path.name, "kind": "text", "source": i})
    (tmp_path / "spark").mkdir()

    def should_not_run(*args, **kwargs):
        pytest.fail("Extraction may not construct a record writer")

    monkeypatch.setattr(records, "SplitWriter", should_not_run)
    build_process.prepare_spark_files(manifest, tmp_path, None, cleaning=[{"name": "exact_duplicates"}])
    parsed = json.loads((tmp_path / "result.json").read_bytes())
    assert set(parsed) == {"files", "skipped", "preview", "stats", "cleaning", "cleaning_steps", "spark_input"}
    assert [doc["source"] for doc in parsed["files"]] == [0, 3]
    assert [doc["source"] for doc in parsed["skipped"]] == [1, 2]
    with (tmp_path / "spark" / "documents.jsonl").open("rb") as stream:
        assert [json.loads(line) for line in stream] == [
            {"ordinal": 0, "text": texts[0].decode()}, {"ordinal": 1, "text": texts[3].decode()},
        ]


@pytest.mark.parametrize("mode, code", [("stream", "spark_input_limit"), ("surrogate", "spark_invalid_input")])
def test_preparation_refuses_streaming_and_unrepresentable_extraction(tmp_path, monkeypatch, mode, code):
    from modellab.datasets import build_process

    file = tmp_path / "Fixture.txt"
    file.write_text("A fixture source.")
    (tmp_path / "spark").mkdir()
    if mode == "stream":
        monkeypatch.setattr(build_process, "STREAM_ABOVE_BYTES", 1)
    else:
        monkeypatch.setattr(build_process, "extract", lambda *args, **kwargs: "\ud800")
    with pytest.raises(LabError) as rejected:
        build_process.prepare_spark_files([{"file": str(file), "path": file.name, "kind": "text", "source": 0}],
                                          tmp_path, None)
    assert rejected.value.code == code and not (tmp_path / "data").exists()


def test_disk_monitor_checks_spark_total_and_output_sizes_without_following_links(tmp_path, monkeypatch):
    from modellab.datasets import spark

    job = tmp_path / "spark"
    job.mkdir()
    payload = tmp_path / "outside"
    payload.write_bytes(b"x" * 200)
    (job / "link").symlink_to(payload)
    monkeypatch.setattr(spark, "MAX_SPARK_BYTES", 20)
    monkeypatch.setattr(spark, "MAX_FILE_BYTES", 10)
    spark._monitor_disk(job)
    (job / "scratch").write_bytes(b"x" * 21)
    with pytest.raises(LabError) as rejected:
        spark._monitor_disk(job)
    assert rejected.value.code == "spark_failed"
    (job / "scratch").unlink()
    result = job / "result"
    result.mkdir()
    (result / "splits.jsonl").write_bytes(b"x" * 11)
    with pytest.raises(LabError) as rejected:
        spark._monitor_disk(job)
    assert rejected.value.code == "spark_invalid_result"
    assert payload.read_bytes() == b"x" * 200


_FAKE_WORKER = r"""
import hashlib, json, os, signal, stat, subprocess, sys, time
from pathlib import Path
source, result = Path(sys.argv[2]), Path(sys.argv[4])
job = source.parent
mode = Path(__file__).with_suffix(".mode").read_text()
assert os.getcwd() == str(job)
assert stat.S_IMODE(job.stat().st_mode) == stat.S_IMODE(job.parent.stat().st_mode) == 0o700
assert set(os.environ) <= {"MODELLAB_SPARK_JAVA_HOME", "PATH", "HOME", "TMPDIR", "LC_CTYPE", "__CF_USER_TEXT_ENCODING"}
for fd in range(3, 64):
    try:
        os.fstat(fd)
    except OSError:
        pass
    else:
        raise AssertionError("A private supervisor descriptor reached the worker")
if mode in {"linger", "hang", "leader_exit"}:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    child_started = job / "child-started"
    child = subprocess.Popen([sys.executable, "-I", "-c",
        "import os,signal,sys,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(300)", str(child_started)])
    while not child_started.is_file() or not child_started.stat().st_size:
        time.sleep(0.01)
    assert int(child_started.read_text()) == child.pid
    report = job / "worker.tmp"
    report.write_text(json.dumps({"leader": os.getpid(), "child": child.pid, "group": os.getpgrp()}))
    report.rename(job / "worker.json")
if mode == "hang":
    time.sleep(300)
if mode == "fail":
    print("PRIVATE SPARK WORKER DIAGNOSTIC", file=sys.stderr)
    sys.exit(1)
if mode == "leader_exit":
    sys.exit(1)
def line(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
raw = source.read_bytes()
pairs = []
for i, row in enumerate(raw.splitlines()):
    converted = json.loads(row)
    assert set(converted) == {"ordinal", "text"} and converted["ordinal"] == i
    text = converted["text"]
    cut = len(text) - len(text) // 10
    pairs.append((text[:cut], text[cut:]))
output = b"".join(line({"ordinal": i, "train": train, "validation": val}) for i, (train, val) in enumerate(pairs))
if mode == "corrupt":
    output = output.replace(b"PRIVATE FIXTURE TEXT", b"INCORRECT FIXTURE TX")
result.mkdir()
(result / "splits.jsonl").write_bytes(output)
(result / "receipt.json").write_bytes(line({
    "schema_version": 1, "engine": "spark", "engine_version": "4.1.4", "documents": len(pairs),
    "train_chars": sum(len(train) for train, _ in pairs), "validation_chars": sum(len(val) for _, val in pairs),
    "source_sha256": hashlib.sha256(raw).hexdigest(), "output_sha256": hashlib.sha256(output).hexdigest(),
    "elapsed_seconds": 0.25,
}))
"""


@pytest.fixture
def fake_runtime(tmp_path, monkeypatch):
    from modellab.datasets import spark

    launcher = tmp_path / "fixture-worker.py"
    launcher.write_text(textwrap.dedent(_FAKE_WORKER))
    mode = launcher.with_suffix(".mode")
    mode.write_text("success")
    runtime = spark.Runtime(Path(sys.executable), launcher, tmp_path)
    monkeypatch.setattr(spark, "configured_runtime", lambda: (runtime, None))
    return runtime, mode


# How the guardian script starts itself. `short_grace` runs this same statement, so a
# change to the guardian's arguments or its `__main__` block fails here rather than in a copy.
_GUARDIAN_ENTRY = "sys.exit(main(*(int(arg) for arg in sys.argv[1:5]), float(sys.argv[5]), Path(sys.argv[6]), sys.argv[7:]))"

_SHORT_GRACE_GUARDIAN = r"""
import importlib.util
spec = importlib.util.spec_from_file_location("spark_guardian", {guardian!r})
guardian = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guardian)
guardian.GRACE_SECONDS = {grace!r}
exec({entry!r}, vars(guardian))
"""


@pytest.fixture
def short_grace(tmp_path, monkeypatch):
    """Run the unchanged guardian file with a shorter wait between SIGTERM and SIGKILL.

    The fixture worker in "hang" mode ignores SIGTERM, so the guardian always waits its
    full grace (5.5 s) before SIGKILL. Tests that only check the group is gone afterwards
    use this; tests that check the group is still alive during the grace keep the real one.
    """
    from modellab.datasets import spark_guardian

    guardian = Path(spark_guardian.__file__).resolve()
    # The script's whole `__main__` block is this one statement, so the wrapper runs all
    # that the script runs when started directly.
    assert guardian.read_text().endswith(f'\nif __name__ == "__main__":\n    {_GUARDIAN_ENTRY}\n')
    assert spark_guardian.GRACE_SECONDS > 0.5
    script = tmp_path / "short-grace-guardian.py"
    script.write_text(_SHORT_GRACE_GUARDIAN.format(guardian=str(guardian), grace=0.5, entry=_GUARDIAN_ENTRY))
    monkeypatch.setattr(spark_guardian, "__file__", str(script))


def _worker(lab, dataset_id):
    datasets = lab.data_dir / "datasets"
    def find():
        for path in datasets.glob(f".staging-{dataset_id}-spark-*/spark/worker.json"):
            try:
                return path, json.loads(path.read_bytes())
            except FileNotFoundError:
                pass
    return _wait_for(find)


def _absent(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_spark_failure_and_retry_keep_selection_and_never_fall_back(lab, fake_runtime, monkeypatch, caplog):
    from modellab.datasets import spark

    _, mode = fake_runtime
    mode.write_text("fail")
    made = _post(lab, processor="spark", private=True).json()
    assert (made["status"], made["processor"], made["processor_receipt"]) == ("building", "spark", None)
    dataset_id = made["id"]
    directory = lab.data_dir / "datasets" / dataset_id
    failed = _finished(lab, dataset_id)
    assert (failed["error"]["code"], failed["processor"], failed["processor_receipt"]) == ("spark_failed", "spark", None)
    assert not (directory / "data").exists()
    assert "PRIVATE SPARK WORKER DIAGNOSTIC" not in (caplog.text + str(failed))
    request = directory / "request.json"
    saved = json.loads(request.read_bytes())
    assert saved["processor"] == "spark"
    for stale in (None, "python", "unknown", True):
        request.write_bytes(_json_line({**saved, "processor": stale} if stale is not None else
                                       {key: value for key, value in saved.items() if key != "processor"}))
        rejected = lab.client.post(f"/api/datasets/{dataset_id}/retry")
        assert (rejected.status_code, rejected.json()["error"]["code"]) == (409, "dataset_not_retryable")
    request.write_bytes(_json_line(saved))
    before = (directory / "info.json").read_bytes(), request.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(spark, "configured_runtime", lambda: (None, "runtime_incomplete"))
        rejected = lab.client.post(f"/api/datasets/{dataset_id}/retry")
        assert (rejected.status_code, rejected.json()["error"]["code"]) == (503, "spark_unavailable")
        assert ((directory / "info.json").read_bytes(), request.read_bytes()) == before
    mode.write_text("success")
    restarted = lab.client.post(f"/api/datasets/{dataset_id}/retry").json()
    assert (restarted["status"], restarted["processor"], restarted["processor_receipt"]) == ("building", "spark", None)
    finished = _finished(lab, dataset_id)
    assert finished.get("status") == "ready", finished
    assert finished["private"] is True
    assert finished["processor_receipt"]["engine"] == "spark"
    assert not request.exists()
    # The manifest says "ready" before the build thread has removed its placement journal:
    # it removes the request, syncs the folder, then removes the journal. Wait for that
    # last step, then the folder must hold exactly the published files.
    _wait_for(lambda: not (directory / builds.PLACEMENT_FILE).exists())
    assert set(path.name for path in directory.iterdir()) == {"info.json", "sources", "data"}
    assert lab.client.get("/api/datasets").json()[0]["processor_receipt"] == finished["processor_receipt"]


def test_empty_after_cleaning_never_launches_and_corrupt_result_never_publishes(lab, fake_runtime, monkeypatch, caplog):
    from modellab.datasets import spark

    _, mode = fake_runtime
    with monkeypatch.context() as patch:
        def should_not_run(*args, **kwargs):
            pytest.fail("No runtime launch if extraction retains no documents")
        patch.setattr(spark, "run", should_not_run)
        made = _post(lab, processor="spark", sources=[{"type": "text", "title": "Small", "text": "hi"}],
                     cleaning=[{"name": "min_length", "min_chars": 20}]).json()
        assert _finished(lab, made["id"])["error"]["code"] == "source_empty"
    mode.write_text("corrupt")
    made = _post(lab, processor="spark", sources=[
        {"type": "text", "title": "Private fixture", "text": "PRIVATE FIXTURE TEXT and more characters."},
    ], private=True).json()
    failed = _finished(lab, made["id"])
    assert failed["error"]["code"] == "spark_invalid_result"
    assert failed["processor_receipt"] is None
    assert "PRIVATE FIXTURE TEXT" not in str(failed) + caplog.text
    assert not (lab.data_dir / "datasets" / made["id"] / "data").exists()


def test_queued_spark_cancel_starts_no_worker_and_keeps_python_available(lab, fake_runtime):
    datasets = lab.data_dir / "datasets"
    with builds._spark_slot:
        made = _post(lab, processor="spark").json()
        dataset_id = made["id"]
        task = _wait_for(lambda: next((task for task in lab.client.get("/api/tasks").json()["tasks"]
                                      if task["id"] == f"dataset_build:{dataset_id}" and task["stage"] == "spark"), None))
        assert (task["done"], task["total"], task["label"]) == (0, None, "Waiting for local Spark")
        assert _post(lab).json()["status"] == "ready"
        cancelled = lab.client.post(f"/api/datasets/{dataset_id}/cancel").json()
        assert (cancelled["status"], cancelled["processor_receipt"]) == ("failed", None)
        _wait_for(lambda: not builds._spark_builds)
    assert not list(datasets.glob(f".staging-{dataset_id}-spark-*"))
    assert not (datasets / ".spark.lock").exists()


def test_cancelled_group_is_gone_before_retry_and_shutdown_includes_detached_attempt(lab, fake_runtime, monkeypatch):
    _, mode = fake_runtime
    mode.write_text("hang")
    events = []
    lab.app.state.bus.listen(events.append)
    made = _post(lab, processor="spark").json()
    dataset_id = made["id"]
    worker_path, worker = _worker(lab, dataset_id)
    attempt = worker_path.parent.parent
    assert worker["leader"] == worker["group"] == os.getpgid(worker["child"])
    live = builds._builds[dataset_id]
    join = live.thread.join
    joined = []

    def record_join(timeout):
        joined.append(timeout)
        join(timeout)
    monkeypatch.setattr(live.thread, "join", record_join)

    start = time.monotonic()
    cancelled = lab.client.post(f"/api/datasets/{dataset_id}/cancel").json()
    assert time.monotonic() - start < 2
    assert (cancelled["error"]["code"], cancelled["processor"]) == ("dataset_cancelled", "spark")
    assert dataset_id not in builds._builds
    assert attempt.is_dir() and not _absent(worker["child"])
    builds.stop_building(lab.data_dir, timeout=0.1)
    assert joined and joined[0] <= 0.1
    mode.write_text("success")
    before = len(events)
    assert lab.client.post(f"/api/datasets/{dataset_id}/retry").json()["status"] == "building"
    _wait_for(lambda: any(event.get("label") == "Waiting for local Spark" for event in events[before:]))
    assert list(attempt.parent.glob(f".staging-{dataset_id}-spark-*")) == [attempt]
    ready = _finished(lab, dataset_id, 15)
    assert ready["status"] == "ready", ready
    assert _absent(worker["leader"]) and _absent(worker["child"]) and not attempt.exists()

    def final_events():
        return [event["type"] for event in events[before:] if event.get("dataset_id") == dataset_id]
    # The manifest says "ready" a moment before the build thread publishes `dataset.ready`.
    _wait_for(lambda: {"dataset.ready", "dataset.failed"} & set(final_events()))
    assert final_events().count("dataset.ready") == 1 and "dataset.failed" not in final_events()


@pytest.mark.parametrize("failure", ["timeout", "disk_low", "leader_exit"])
def test_runtime_failure_waits_for_group_to_be_gone(lab, fake_runtime, short_grace, monkeypatch, failure):
    from modellab.datasets import spark

    _, mode = fake_runtime
    mode.write_text("leader_exit" if failure == "leader_exit" else "hang")
    datasets = lab.data_dir / "datasets"
    if failure == "timeout":
        monkeypatch.setattr(spark, "SECONDS", 1.5)
    elif failure == "disk_low":
        service = builds.downloads.available(lab.data_dir)
        probe = service.free_bytes

        def free_bytes(path):
            return 0 if any(datasets.glob(".staging-*-spark-*/spark/worker.json")) else probe(path)

        monkeypatch.setattr(service, "free_bytes", free_bytes)
        monkeypatch.setattr(builds, "DISK_CHECK_SECONDS", 0.05)
    made = _post(lab, processor="spark").json()
    worker_file, worker = _worker(lab, made["id"])
    failed = _finished(lab, made["id"], 15)
    assert (failed["error"]["code"], failed["processor_receipt"]) == ({
        "timeout": "spark_timeout", "disk_low": "disk_low", "leader_exit": "spark_failed",
    }[failure], None)
    assert _absent(worker["leader"]) and _absent(worker["child"])
    assert not worker_file.parent.parent.exists()


def test_server_death_closes_control_and_restart_cannot_clean_until_reaped(lab, fake_runtime, tmp_path):
    from modellab.datasets import spark

    runtime, mode = fake_runtime
    mode.write_text("hang")
    datasets = lab.data_dir / "datasets"
    datasets.mkdir(exist_ok=True)
    attempt = datasets / ".staging-111111111111-spark-22222222"
    job = attempt / "spark"
    owner_script = tmp_path / "owner.py"
    owner_script.write_text(textwrap.dedent("""
        import sys
        from pathlib import Path
        sys.path.insert(0, sys.argv[1])
        from modellab.datasets import spark

        path, shell, launcher, java = map(Path, sys.argv[2:])
        with spark.lease(path.parent, lambda: False) as lease, spark.create_attempt(lease, path.name) as attempt:
            (attempt.job_path / "documents.jsonl").write_text('{"ordinal":0,"text":"a fixture"}\\n')
            spark.run(attempt, spark.Runtime(shell, launcher, java), lambda: False, lambda: None)
    """))
    owner = subprocess.Popen([sys.executable, "-I", str(owner_script), str(Path(builds.__file__).resolve().parents[2]),
                              str(attempt), str(runtime.python), str(runtime.launcher), str(runtime.java_home)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _, worker = _worker(lab, "111111111111")
        owner.kill()
        assert owner.wait(timeout=5) == -signal.SIGKILL
        with spark.lease(datasets, lambda: False, wait=False) as descriptor:
            assert descriptor is None
        builds.fail_interrupted_builds(lab.data_dir)
        assert attempt.is_dir() and not _absent(worker["child"])
        _wait_for(lambda: _absent(worker["leader"]) and _absent(worker["child"]), 15)
        def lease_released():
            with spark.lease(datasets, lambda: False, wait=False) as descriptor:
                return descriptor is not None
        _wait_for(lease_released)
        builds.fail_interrupted_builds(lab.data_dir)
        assert not job.exists() and not attempt.exists()
        assert (datasets / ".spark.lock").stat().st_mode & 0o777 == 0o600
        assert (datasets / ".spark.lock").stat().st_size == 0
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait()


def test_unproven_guardian_exit_retains_attempt_and_fences_retry(lab, fake_runtime, monkeypatch, tmp_path):
    from modellab.datasets import spark, spark_guardian

    script = tmp_path / "crashed.py"
    script.write_text("raise SystemExit(1)\n")
    monkeypatch.setattr(spark_guardian, "__file__", str(script))
    made = _post(lab, processor="spark").json()
    dataset_id = made["id"]
    failed = _finished(lab, dataset_id)
    assert failed["error"]["code"] == "spark_failed"
    datasets = lab.data_dir / "datasets"
    attempt, = datasets.glob(f".staging-{dataset_id}-spark-*")
    assert (datasets / spark_guardian.ACTIVE_MARKER).is_file()
    builds.fail_interrupted_builds(lab.data_dir)
    assert attempt.exists()
    assert lab.client.post(f"/api/datasets/{dataset_id}/retry").json()["status"] == "building"
    retried = _finished(lab, dataset_id)
    assert retried["error"] == failed["error"]
    assert list(datasets.glob(f".staging-{dataset_id}-spark-*")) == [attempt]


def test_static_probe_checks_fixed_optional_files_without_spawn_or_public_paths(lab, monkeypatch, tmp_path):
    from modellab.datasets import spark

    optional = tmp_path / "optional"
    java = tmp_path / "jdk"
    venv = optional / ".venv"
    packages = venv / "lib/python3.13/site-packages"
    launcher = optional / "process.py"
    metadata = packages / "pyspark-4.1.4.dist-info/METADATA"
    files = {
        launcher: "# fixture",
        venv / "pyvenv.cfg": "home = /private/tmp",
        venv / "bin/python": "# fixture",
        metadata: "Name: pyspark\nVersion: 4.1.4\n",
        packages / "pyspark/__init__.py": "# fixture",
        packages / "py4j/__init__.py": "# fixture",
        java / "bin/java": "# fixture",
        java / "release": 'JAVA_VERSION="21.0.4"\n',
    }
    for name in ("core", "sql", "launcher"):
        files[packages / f"pyspark/jars/spark-{name}_2.13-4.1.4.jar"] = "fixture"
    for path, contents in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
    for exe in (venv / "bin/python", java / "bin/java"):
        exe.chmod(0o700)
    aliased = tmp_path / "jdk-alias"
    aliased.symlink_to(java, target_is_directory=True)
    monkeypatch.setattr(spark, "_PROJECT", optional)

    def should_not_run(*args, **kwargs):
        pytest.fail("Availability must not execute a command")
    monkeypatch.setattr(spark.subprocess, "Popen", should_not_run)
    monkeypatch.setenv(spark.JAVA_HOME_VARIABLE, str(aliased))
    runtime, reason = spark.configured_runtime()
    assert reason is None and runtime.java_home == java and runtime.python == venv / "bin/python"
    response = lab.client.get("/api/datasets/processors")
    assert response.json()["spark"]["available"] is True
    assert str(tmp_path) not in response.text
    for value in ("relative", str(tmp_path / "missing")):
        monkeypatch.setenv(spark.JAVA_HOME_VARIABLE, value)
        assert spark.configured_runtime() == (None, "runtime_incomplete")
    monkeypatch.setenv(spark.JAVA_HOME_VARIABLE, str(java))
    metadata.write_text("Name: pyspark\nVersion: 9.9.9\n")
    assert spark.configured_runtime() == (None, "runtime_incomplete")
    assert "pyspark" not in sys.modules
    assert not (lab.data_dir / "datasets" / ".spark.lock").exists()


@pytest.fixture
def real_runtime():
    from modellab.datasets import spark

    if os.environ.get("MODELLAB_TEST_REAL_SPARK") != "1":
        pytest.skip("Set MODELLAB_TEST_REAL_SPARK=1 and provision the local Spark runtime")
    runtime, reason = spark.configured_runtime()
    assert runtime is not None, reason
    return runtime


def _upload(lab, name, content, **fields):
    sent = lab.client.post("/api/uploads", files={"file": (name, content, "application/octet-stream")})
    assert sent.status_code == 200, sent.text
    return {"type": "upload", "id": sent.json()["id"], **fields}


@pytest.mark.parametrize("case", ["sample", "pasted and uploaded documents"])
def test_real_spark_api_records_match_python_and_fit_a_tokeniser(lab, child_reads, real_runtime, case):
    from modellab.datasets import records, store

    if case == "sample":
        body = {"private": False}
    else:
        base = "the quick brown fox jumps over the lazy dog by the river bank in the morning light"
        upload = _upload(lab, "Shared.txt", "\ufeffA first passage 🧪 e\u0301.\r\nA second line.\r\n".encode())
        csv = _upload(lab, "table.csv", b"heading,body\r\nExample,Table text that will be extracted.\r\n", text_column="body")
        unreadable = _upload(lab, "Unreadable.txt", b"\xff\x00")
        body = {
            "private": True,
            "sources": [
                {"type": "text", "title": "Shared.txt", "text": f"{base} today"},
                {"type": "text", "title": "Shared.txt", "text": f"{base} today"},
                {"type": "text", "title": "Shared.txt", "text": f"{base} tonight"},
                upload, csv, unreadable,
                {"type": "text", "title": "Short", "text": "a"},
            ],
            "cleaning": [{"name": "exact_duplicates"}, {"name": "near_duplicates", "threshold": 0.7}],
        }
    python = _post(lab, processor="python", **body).json()
    if python["status"] == "building":
        python = _finished(lab, python["id"], 30)
    assert python["status"] == "ready", python
    asked = _post(lab, processor="spark", **body)
    assert asked.status_code == 200, asked.text
    made = asked.json()
    assert (made["status"], made["processor"], made["processor_receipt"]) == ("building", "spark", None)
    finished = _finished(lab, made["id"], 40)
    assert finished["status"] == "ready", finished
    for key in ("files", "skipped", "sources", "stats", "preview", "cleaning", "data_files", "splits", "fingerprint",
                "train_chars", "val_chars", "private"):
        assert finished[key] == python[key], key
    assert finished["private"] == body["private"]
    if case != "sample":
        assert len(finished["skipped"]) == 3
        assert [step["dropped"] for step in finished["cleaning"]["steps"]] == [1, 1]
        assert any(doc["path"] == "table.csv" and doc["format"] == "csv" for doc in finished["files"])
        assert any(doc["path"] == "Short" and doc["chars"] == 1 for doc in finished["files"])
    for split in ("train", "val"):
        assert store.load_split(lab.data_dir, made["id"], split) == store.load_split(lab.data_dir, python["id"], split)
        python_rows, spark_rows = [list(records.iter_rows(records.split_files(
            lab.data_dir / "datasets" / item["id"], item["data_files"], split))) for item in (python, finished)]
        assert spark_rows == python_rows
    if case != "sample":
        assert "\ufeffA first passage 🧪 e\u0301.\r\n" in store.load_split(lab.data_dir, made["id"], "train")
    receipt = finished["processor_receipt"]
    n = len(finished["files"])
    assert (receipt["engine"], receipt["engine_version"], receipt["documents"]) == ("spark", real_runtime.version, n)
    assert 0 < receipt["elapsed_seconds"] <= 120
    assert receipt["train_chars"] + 2 * (n - 1) == finished["train_chars"]
    assert receipt["validation_chars"] + 2 * (n - 1) == finished["val_chars"]
    char = lab.client.post("/api/tokenisers", json={"dataset_id": made["id"], "type": "char"})
    assert char.status_code == 200, char.text
    assert (char.json()["status"], char.json()["dataset_id"]) == ("ready", made["id"])


def test_real_spark_combined_maximum_budget_is_accepted(lab, child_reads, real_runtime, monkeypatch):
    import psutil

    from modellab.datasets import spark, spark_guardian
    from modellab.downloads.safefs import Folder

    high_water = peak_rss = 0
    original = spark._monitor_disk

    def observe(job):
        nonlocal high_water, peak_rss
        original(job)
        with Folder.registered(job) as folder:
            high_water = max(high_water, spark._spark_size(folder, spark.MAX_SPARK_BYTES))
        for process in psutil.Process().children():
            try:
                args = process.cmdline()
                if args[1:3] == ["-I", spark_guardian.__file__] and str(job) in args:
                    members = [process, *process.children(recursive=True)]
                    rss = 0
                    for member in members:
                        try:
                            rss += member.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                    peak_rss = max(peak_rss, rss)
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                continue

    monkeypatch.setattr(spark, "_monitor_disk", observe)
    size = spark.MAX_DOCUMENT_BYTES
    small = [{"type": "text", "title": "Small", "text": "\x01"}] * 996
    large = [_upload(lab, f"Fixture {i}.txt", b"\x01" * (size if i < 3 else size - len(small))) for i in range(4)]
    started = time.monotonic()
    made = _post(lab, processor="spark", sources=large + small).json()
    assert made["status"] == "building", made
    finished = _finished(lab, made["id"], 80)
    assert finished["status"] == "ready", finished
    receipt = finished["processor_receipt"]
    assert receipt["documents"] == 1000
    assert len(finished["files"]) == 1000
    assert receipt["train_chars"] + receipt["validation_chars"] == 16 * spark.MIB
    assert high_water >= 190 * spark.MIB
    assert high_water <= spark.MAX_SPARK_BYTES
    print(f"Max budget API accepted: {receipt['documents']} documents, {high_water} bytes peak staging, "
          f"{peak_rss} bytes peak summed Spark-tree RSS, {receipt['elapsed_seconds']:.3f}s receipt, "
          f"{time.monotonic() - started:.3f}s API wall")


def test_real_spark_api_cancel_reaps_the_running_jvm(lab, child_reads, real_runtime):
    import psutil

    made = _post(lab, processor="spark").json()
    dataset_id = made["id"]

    def find_java():
        for process in psutil.Process().children(recursive=True):
            try:
                arguments = process.cmdline()
                if arguments[1:3] != ["-I", str(real_runtime.launcher)] or not any(dataset_id in arg for arg in arguments):
                    continue
                for child in process.children(recursive=True):
                    if Path(child.exe()).name == "java":
                        return process.pid, child.pid
            except (psutil.NoSuchProcess, psutil.AccessDenied, FileNotFoundError):
                continue

    worker, jvm = _wait_for(find_java, 20)
    assert os.getpgid(jvm) == worker
    cancelled = lab.client.post(f"/api/datasets/{dataset_id}/cancel").json()
    assert (cancelled["error"]["code"], cancelled["processor_receipt"]) == ("dataset_cancelled", None)
    _wait_for(lambda: _absent(worker) and _absent(jvm), 15)
    datasets = lab.data_dir / "datasets"
    _wait_for(lambda: not list(datasets.glob(f".staging-{dataset_id}-spark-*")))
    assert not (datasets / dataset_id / "data").exists()
    print("Cancelled an HTTP Spark build with a live JVM; both process IDs disappeared before staging cleanup.")


def test_spark_attempt_collision_preserves_the_directory_it_did_not_create(lab, fake_runtime, monkeypatch):
    from modellab.datasets import spark
    from modellab.downloads.safefs import Folder

    rename = Folder.rename_exclusive

    def collide(self, source, destination, target):
        if spark.is_staging(target):
            path = destination.path / target
            path.mkdir()
            (path / "foreign.txt").write_text("preserve this directory")
        return rename(self, source, destination, target)

    monkeypatch.setattr(Folder, "rename_exclusive", collide)
    made = _post(lab, processor="spark").json()
    failed = _finished(lab, made["id"])
    assert failed["status"] == "failed" and failed["processor_receipt"] is None
    attempt, = (lab.data_dir / "datasets").glob(f".staging-{made['id']}-spark-*")
    assert (attempt / "foreign.txt").read_text() == "preserve this directory"


def test_spark_publication_refuses_changed_attempt_and_preserves_both_locations(lab, fake_runtime, monkeypatch):
    import shutil

    finished = builds._finished
    replacement = {}
    datasets = lab.data_dir / "datasets"

    def swap(info, *args):
        ready = finished(info, *args)
        current, = datasets.glob(f".staging-{info.id}-spark-*")
        moved = current.with_name("displaced-attempt")
        current.rename(moved)
        shutil.copytree(moved, current)
        (current / "sources" / "foreign.txt").write_text("replacement content")
        replacement.update(current=current, moved=moved)
        return ready

    monkeypatch.setattr(builds, "_finished", swap)
    made = _post(lab, processor="spark").json()
    result = _finished(lab, made["id"])
    assert result["status"] == "failed" and result["processor_receipt"] is None
    assert (replacement["current"] / "sources" / "foreign.txt").read_text() == "replacement content"
    assert (replacement["moved"] / "data").is_dir()
    assert not (datasets / made["id"] / "data").exists()
    builds.fail_interrupted_builds(lab.data_dir)
    assert (replacement["current"] / "sources" / "foreign.txt").is_file()


def test_spark_sweep_preserves_unowned_directories_and_non_directory_entries(lab, tmp_path):
    datasets = lab.data_dir / "datasets"
    datasets.mkdir(exist_ok=True)
    foreign = datasets / ".staging-111111111111-spark-aaaaaaaa"
    foreign.mkdir()
    (foreign / "foreign.txt").write_text("unclaimed")
    regular = datasets / ".staging-222222222222-spark-bbbbbbbb"
    regular.write_text("foreign regular file")
    destination = tmp_path / "foreign-link-destination"
    destination.write_text("foreign destination")
    linked = datasets / ".staging-333333333333-spark-cccccccc"
    linked.symlink_to(destination)
    builds.fail_interrupted_builds(lab.data_dir)
    assert (foreign / "foreign.txt").read_text() == "unclaimed"
    assert regular.read_text() == "foreign regular file"
    assert linked.is_symlink() and linked.read_text() == "foreign destination"


def test_spark_guardian_preserves_replacement_attempt_and_its_marker(lab, fake_runtime, short_grace):
    _, mode = fake_runtime
    mode.write_text("hang")
    made = _post(lab, processor="spark").json()
    worker_file, worker = _worker(lab, made["id"])
    attempt = worker_file.parent.parent
    moved = attempt.with_name("displaced-worker")
    attempt.rename(moved)
    (attempt / "spark").mkdir(parents=True)
    marker = attempt / ".spark-active"
    marker.write_text("replacement marker")
    assert lab.client.post(f"/api/datasets/{made['id']}/cancel").json()["status"] == "failed"
    _wait_for(lambda: not builds._spark_builds, 15)
    assert _absent(worker["leader"]) and _absent(worker["child"])
    assert marker.read_text() == "replacement marker"
    assert (moved / "spark" / "worker.json").is_file()


def test_spark_guardian_can_monitor_high_inherited_control_descriptor(lab, fake_runtime, monkeypatch):
    import fcntl
    import resource

    from modellab.datasets import spark

    minimum = 2048
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft <= minimum:
        pytest.skip("The host's open-file limit is too low to allocate this high control descriptor")
    original_pipe = os.pipe
    high_reads = []

    def high_pipe():
        reader, writer = original_pipe()
        if sys._getframe(1).f_code is not spark.run.__code__:
            return reader, writer
        try:
            high = fcntl.fcntl(reader, fcntl.F_DUPFD_CLOEXEC, minimum)
        finally:
            os.close(reader)
        high_reads.append(high)
        return high, writer

    monkeypatch.setattr(os, "pipe", high_pipe)
    made = _post(lab, processor="spark").json()
    ready = _finished(lab, made["id"])
    assert high_reads and high_reads[0] >= minimum
    assert ready["status"] == "ready", ready
    assert ready["processor_receipt"]["engine"] == "spark"


def test_spark_cleanup_preserves_an_entry_that_races_its_checked_rename(lab, monkeypatch):
    from modellab.datasets import spark
    from modellab.downloads.safefs import Folder

    datasets = lab.data_dir / "datasets"
    datasets.mkdir(exist_ok=True)
    name = ".staging-111111111111-spark-eeeeeeee"
    attempt_path = datasets / name
    moved = datasets / "displaced-during-retirement"
    rename = Folder.rename_exclusive

    def racing_rename(self, source, destination, target):
        if source == name and target.startswith(".spark-retired-"):
            attempt_path.rename(moved)
            attempt_path.mkdir()
            (attempt_path / "foreign.txt").write_text("replacement caught in retirement")
        return rename(self, source, destination, target)

    with spark.lease(datasets, lambda: False) as lock, spark.create_attempt(lock, name) as attempt:
        (attempt.job_path / "original.txt").write_text("owned original")
        monkeypatch.setattr(Folder, "rename_exclusive", racing_rename)
        assert spark.sweep(lock)
    assert (attempt_path / "foreign.txt").read_text() == "replacement caught in retirement"
    assert (moved / "spark" / "original.txt").read_text() == "owned original"


def test_spark_guardian_keeps_a_replacement_fence_in_the_pinned_root(lab, fake_runtime, short_grace):
    from modellab.datasets import spark_guardian

    _, mode = fake_runtime
    mode.write_text("hang")
    made = _post(lab, processor="spark").json()
    worker_file, worker = _worker(lab, made["id"])
    datasets = worker_file.parent.parent.parent
    marker = datasets / spark_guardian.ACTIVE_MARKER
    original = datasets / "displaced-original-fence"
    marker.rename(original)
    marker.write_text("replacement fence")
    cancelled = lab.client.post(f"/api/datasets/{made['id']}/cancel").json()
    assert cancelled["error"]["code"] == "dataset_cancelled"
    _wait_for(lambda: not builds._spark_builds, 15)
    assert _absent(worker["leader"]) and _absent(worker["child"])
    assert marker.read_text() == "replacement fence"
    assert original.read_bytes() == b""
    assert worker_file.exists()


@pytest.mark.parametrize("foreign_claim", [False, True], ids=["unclaimed", "claimed"])
def test_first_public_identity_cannot_transfer_ownership(lab, fake_runtime, monkeypatch, foreign_claim):
    from modellab.datasets import spark
    from modellab.downloads.safefs import Folder

    datasets = lab.data_dir / "datasets"
    mkdir, rename = os.mkdir, Folder.rename_exclusive
    swapped = {}

    def replace(name):
        original = datasets / name
        displaced = datasets / "displaced-at-first-public-name"
        original.rename(displaced)
        mkdir(original, 0o700)
        (original / "foreign.txt").write_text("foreign directory contents")
        if foreign_claim:
            (original / spark._OWNERSHIP).write_text("foreign claim")
        swapped.update(original=original, displaced=displaced)

    def replace_after_public_mkdir(path, *args, **kwargs):
        result = mkdir(path, *args, **kwargs)
        if spark.is_staging(Path(path).name):
            replace(Path(path).name)
        return result

    def replace_after_publication(self, source, destination, target):
        result = rename(self, source, destination, target)
        if spark.is_staging(target) and destination.path == datasets:
            assert (destination.path / target / spark._OWNERSHIP).is_file()
            replace(target)
        return result

    monkeypatch.setattr(os, "mkdir", replace_after_public_mkdir)
    monkeypatch.setattr(Folder, "rename_exclusive", replace_after_publication)
    made = _post(lab, processor="spark").json()
    failed = _finished(lab, made["id"])
    assert (failed["status"], failed["processor_receipt"]) == ("failed", None)
    assert (swapped["original"] / "foreign.txt").read_text() == "foreign directory contents"
    if foreign_claim:
        assert (swapped["original"] / spark._OWNERSHIP).read_text() == "foreign claim"
    else:
        assert not (swapped["original"] / spark._OWNERSHIP).exists()
    assert swapped["displaced"].is_dir()


def test_failed_owner_claim_keeps_ambiguous_private_contents(lab, fake_runtime, monkeypatch):
    from modellab.datasets import spark
    from modellab.downloads.safefs import Folder

    open_file = Folder.open
    created = []

    def fail_claim(self, name, mode, **kwargs):
        if (name, mode) == (spark._OWNERSHIP, "xb"):
            path = self.path / "keep.txt"
            path.write_text("belongs to an unclaimed directory")
            created.append(path)
            raise FileExistsError
        return open_file(self, name, mode, **kwargs)

    monkeypatch.setattr(Folder, "open", fail_claim)
    made = _post(lab, processor="spark").json()
    assert _finished(lab, made["id"])["status"] == "failed"
    path, = created
    assert path.read_text() == "belongs to an unclaimed directory"
    assert not list((lab.data_dir / "datasets").glob(f".staging-{made['id']}-spark-*"))


def test_writer_handoff_preserves_replacement_path_and_its_file(lab, fake_runtime, monkeypatch):
    from modellab.datasets import spark

    datasets = lab.data_dir / "datasets"
    unlink = os.unlink
    replacement = {}

    def swap_at_unlink(path, *args, **kwargs):
        if Path(path).name == "result.json" and not replacement:
            candidates = list(datasets.glob(".staging-*-spark-*/spark/result"))
            if candidates:
                attempt = candidates[0].parent.parent
                displaced = datasets / "displaced-at-writer-handoff"
                attempt.rename(displaced)
                (attempt / "spark").mkdir(parents=True)
                handoff = attempt / "result.json"
                handoff.write_text("foreign handoff must survive")
                replacement.update(handoff=handoff, displaced=displaced)
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(spark.os, "unlink", swap_at_unlink)
    made = _post(lab, processor="spark").json()
    failed = _finished(lab, made["id"])
    assert (failed["status"], failed["processor_receipt"]) == ("failed", None)
    assert replacement["handoff"].read_text() == "foreign handoff must survive"
    assert (replacement["displaced"] / "spark" / "result").is_dir()
