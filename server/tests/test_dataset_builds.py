"""Making datasets in the background: which builds leave the request, the child process
that reads them, and cancelling, deleting and retrying a dataset."""

import json
import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from modellab.app import create_app
from modellab.datasets import build_process, builds, store
from modellab.datasets.store import create_dataset, read_dataset
from modellab.errors import LabError
from modellab.training.runs import RunStore
from test_datasets import make_source, snapshot, upload, wait_built
from test_sources import Recorder, make_pdf
from shared_deletion import delete_item


def leftovers(lab) -> list[str]:
    """Everything in the datasets folder that is not a dataset's own folder."""
    return sorted(path.name for path in (lab.data_dir / "datasets").iterdir() if path.name.startswith("."))


# ---------------------------------------------------------------- what is built in the request


def test_a_pdf_is_never_read_in_the_request(lab, tmp_path):
    folder = make_source(tmp_path, {"a.md": "small " * 10, "doc.pdf": make_pdf("PDF words")})
    r = lab.client.post("/api/datasets", json={"name": "d", "sources": [{"type": "folder", "path": str(folder)}]})
    assert r.json()["status"] == "building"
    assert [f["path"] for f in wait_built(lab, r.json()["id"]).files] == ["a.md", "doc.pdf"]
    uploaded = upload(lab, "paper.pdf", make_pdf("Uploaded PDF"))
    r = lab.client.post("/api/datasets", json={"name": "d", "sources": [{"type": "upload", "id": uploaded["id"]}]})
    assert r.json()["status"] == "building"
    assert wait_built(lab, r.json()["id"]).status == "ready"


def test_a_build_over_5_mb_goes_to_the_background_and_finishes(lab, tmp_path):
    folder = make_source(tmp_path, {"big.txt": "word " * 1_000_001})  # 5,000,005 bytes
    made = create_dataset(lab.data_dir, "big", str(folder))
    assert made.status == "building"
    info = wait_built(lab, made.id)
    assert info.status == "ready" and info.stats["words"] == 1_000_001
    (tmp_path / "s").mkdir()
    small = create_dataset(lab.data_dir, "small", str(make_source(tmp_path / "s", {"a.txt": "word " * 999_999})))
    assert small.status == "ready"


# ---------------------------------------------------------------- the child process


def test_a_build_reads_in_a_child_process(lab, tmp_path, child_reads):
    folder = make_source(tmp_path, {"a.html": "<p>Page text</p>", "doc.pdf": make_pdf("PDF words")})
    bus = Recorder()
    made = create_dataset(lab.data_dir, "d", str(folder), bus=bus)
    info = wait_built(lab, made.id)
    assert info.status == "ready", info.error
    # Each file's last tenth went to validation (of nine characters, none), as in the request.
    assert store.load_split(lab.data_dir, made.id, "train") == "Page text\n\nPDF words"
    assert store.load_split(lab.data_dir, made.id, "val") == "\n\n"
    assert [(f["path"], f["chars"]) for f in info.files] == [("a.html", 9), ("doc.pdf", 9)]
    reads = [event for event in bus.events if event.get("stage") == "read"]
    assert [(event["done"], event["total"], event["label"]) for event in reads] == [(1, 2, "a.html"), (2, 2, "doc.pdf")]
    assert bus.wait_finished() == {"type": "dataset.ready", "dataset_id": made.id}
    assert leftovers(lab) == []


def test_a_child_that_takes_too_long_is_ended_and_leaves_nothing_half_made(lab, tmp_path, child_reads, monkeypatch):
    import dataset_children

    monkeypatch.setattr(builds, "READ", dataset_children.sleeping_read)
    monkeypatch.setattr(builds, "BUILD_SECONDS", 0.5)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("x")})))
    info = wait_built(lab, made.id)
    assert info.status == "failed" and info.error["code"] == "dataset_failed"
    assert info.error["message"] == "Reading the sources took longer than 0.5 seconds, so it was stopped."
    assert sorted(path.name for path in (lab.data_dir / "datasets" / made.id).iterdir()) == ["info.json", "request.json"]
    assert leftovers(lab) == []
    assert not [child for child in multiprocessing.active_children() if child.name == "modellab-dataset"]


def test_a_child_that_fails_fails_the_dataset_with_its_reason(lab, tmp_path, child_reads, monkeypatch):
    import dataset_children

    monkeypatch.setattr(builds, "READ", dataset_children.failing_read)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("x")})))
    info = wait_built(lab, made.id)
    assert info.error["message"] == "Reading the sources failed: RuntimeError: the test's reader fails."


def test_the_child_limits_its_memory_and_cpu_where_the_system_allows(monkeypatch):
    resource = pytest.importorskip("resource")
    calls = []
    monkeypatch.setattr(resource, "setrlimit", lambda which, limits: calls.append((which, limits)))
    monkeypatch.setattr(resource, "getrlimit", lambda which: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    build_process._limit_resources()
    assert calls == [
        (resource.RLIMIT_AS, (build_process.MEMORY_LIMIT_BYTES, resource.RLIM_INFINITY)),
        (resource.RLIMIT_CPU, (build_process.CPU_LIMIT_SECONDS, resource.RLIM_INFINITY)),
    ]
    assert build_process.CPU_LIMIT_SECONDS > builds.BUILD_SECONDS

    def refuse_address_space(which, limits):
        if which == resource.RLIMIT_AS:
            raise ValueError("not allowed here")  # as macOS answers
        calls.append((which, limits))

    calls.clear()
    monkeypatch.setattr(resource, "setrlimit", refuse_address_space)
    build_process._limit_resources()  # goes without that one, keeps the other
    assert [which for which, _ in calls] == [resource.RLIMIT_CPU]


@pytest.mark.serial
def test_a_large_build_leaves_other_threads_their_speed(lab, tmp_path, child_reads):
    """The child has its own interpreter: a loop of small PyTorch operations (as a
    training step is) here runs about as fast as with nothing else going on. Read on a
    thread of the server, the same build made this loop about 360 times slower (7.6 ms
    to 2.8 s when it was measured)."""
    page = "<html><body>" + "<p>Some words in a paragraph, and <b>more</b> words.</p>\n" * 220_000 + "</body></html>"
    folder = make_source(tmp_path, {"a.txt": "first " * 10, "b.html": page})  # 12.5 MB: ~2.5 s of reading
    a, b = torch.randn(2, 32, 32, generator=torch.Generator().manual_seed(0))

    def small_ops() -> float:
        # One run of the loop, not the best of several short ones: a short run can fall
        # between two of the reading thread's turns and look unslowed.
        started = time.monotonic()
        for _ in range(3000):
            a @ b + a
        return time.monotonic() - started

    alone = small_ops()
    bus = Recorder()
    made = create_dataset(lab.data_dir, "big", str(folder), bus=bus)
    deadline = time.monotonic() + 30
    # Timed once the child has read the first file, so it is reading, not starting up.
    while not any(event.get("stage") == "read" for event in bus.events):
        assert time.monotonic() < deadline, "the child did not start reading"
        time.sleep(0.01)
    during = small_ops()
    assert read_dataset(lab.data_dir, made.id).status == "building", "the build finished before it could be timed"
    assert wait_built(lab, made.id).status == "ready"
    assert during < 5 * alone + 0.05, (alone, during)


# ---------------------------------------------------------------- cancelling


def slow_read(manifest, out, progress):
    time.sleep(0.5)
    return build_process.read_files(manifest, out, progress)


def test_cancelling_marks_the_dataset_at_once_and_its_work_is_thrown_away(lab, tmp_path, monkeypatch):
    monkeypatch.setattr(builds, "READ", slow_read)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("x")})))
    r = lab.client.post(f"/api/datasets/{made.id}/cancel")
    assert r.status_code == 200 and r.json()["status"] == "failed" and r.json()["error"]["code"] == "dataset_cancelled"
    time.sleep(0.8)  # the build's thread finishes its read meanwhile, and must not make it ready
    info = read_dataset(lab.data_dir, made.id)
    assert info.status == "failed" and info.error["code"] == "dataset_cancelled"
    assert not (lab.data_dir / "datasets" / made.id / "train.txt").exists() and leftovers(lab) == []
    r = lab.client.post(f"/api/datasets/{made.id}/cancel")
    assert r.status_code == 409 and r.json()["error"]["code"] == "dataset_not_building"


def test_cancelling_ends_the_child_promptly(lab, tmp_path, child_reads, monkeypatch):
    import dataset_children

    monkeypatch.setattr(builds, "READ", dataset_children.sleeping_read)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("x")})))
    deadline = time.monotonic() + 30
    while not [child for child in multiprocessing.active_children() if child.name == "modellab-dataset"]:
        assert time.monotonic() < deadline
        time.sleep(0.02)
    started = time.monotonic()
    builds.cancel_dataset(lab.data_dir, made.id)
    while [child for child in multiprocessing.active_children() if child.name == "modellab-dataset"]:
        assert time.monotonic() - started < 3, "the child was not ended"
        time.sleep(0.02)
    assert time.monotonic() - started < 1.0


def test_stopping_the_lab_marks_a_build_interrupted_at_once(lab, tmp_path, monkeypatch):
    monkeypatch.setattr(builds, "READ", slow_read)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("x")})))
    store.stop_building(lab.data_dir, timeout=0)
    assert read_dataset(lab.data_dir, made.id).error["code"] == "dataset_interrupted"


def test_a_cancelled_build_that_fails_later_does_not_overwrite_its_retry(lab, tmp_path, monkeypatch):
    """Build A is cancelled after it has left the register (the moment between its end
    and its failure being written), then retried as build B; A failing afterwards must
    leave B's result alone."""
    release = threading.Event()
    calls = []

    def held_then_failing_read(manifest, out, progress):
        calls.append(1)
        if len(calls) == 1:  # build A: held, then fails
            release.wait(10)
            raise LabError("dataset_failed", "A failed late.", None)
        return build_process.read_files(manifest, out, progress)

    monkeypatch.setattr(builds, "READ", held_then_failing_read)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("B's words")})))
    while not calls:
        time.sleep(0.01)
    with builds._builds_lock:
        build_a = builds._builds.pop(made.id)  # as if A had just left the register
    builds.cancel_dataset(lab.data_dir, made.id)
    assert not build_a.stop.is_set()  # the cancel found no build to stop
    builds.retry_dataset(lab.data_dir, made.id)
    assert wait_built(lab, made.id).status == "ready"
    release.set()
    build_a.thread.join(10)
    info = read_dataset(lab.data_dir, made.id)
    assert info.status == "ready" and [f["path"] for f in info.files] == ["doc.pdf"]


def test_a_build_that_cannot_make_its_working_folder_fails_the_dataset(lab, tmp_path, monkeypatch):
    real_mkdir = builds.Path.mkdir

    def no_staging(self, *args, **kwargs):
        if self.name.startswith(".staging-"):
            raise PermissionError(13, "Permission denied", str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(builds.Path, "mkdir", no_staging)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("x")})))
    info = wait_built(lab, made.id)
    assert info.status == "failed" and info.error["code"] == "dataset_failed"


# ---------------------------------------------------------------- deleting


def test_a_dataset_nothing_uses_is_deleted_with_its_cache_and_its_folder_is_left_alone(lab, tmp_path):
    folder = make_source(tmp_path, {"a.md": "hello " * 100})
    before = snapshot(folder)
    made = create_dataset(lab.data_dir, "d", str(folder))
    cache = lab.data_dir / "datasets" / made.id / "encoded"
    cache.mkdir()
    (cache / "000000000000.train.pt").write_bytes(b"ids")
    r = delete_item(lab.client, "dataset", made.id)
    assert r.status_code == 200 and [item["id"] for item in r.json()["deleted"]] == [made.id]
    assert list((lab.data_dir / "datasets").iterdir()) == []
    assert snapshot(folder) == before
    assert lab.client.get(f"/api/datasets/{made.id}").status_code == 404


def test_a_dataset_in_use_is_not_deleted(lab, tmp_path):
    made = create_dataset(lab.data_dir, "d", None)
    tokeniser = lab.client.post("/api/tokenisers", json={"dataset_id": made.id, "type": "char"}).json()
    r = delete_item(lab.client, "dataset", made.id)
    assert r.status_code == 409 and r.json()["error"]["code"] == "deletion_in_use"
    assert f"tokeniser {tokeniser['id']}" in r.json()["error"]["message"]
    other = create_dataset(lab.data_dir, "e", None)
    run = RunStore(lab.data_dir).create("gpt", {"dataset_id": other.id, "tokeniser_id": tokeniser["id"]})
    r = delete_item(lab.client, "dataset", other.id)
    assert r.status_code == 409 and f"run {run.id}" in r.json()["error"]["message"]
    assert read_dataset(lab.data_dir, made.id).status == "ready"


def test_a_step_that_cannot_be_measured_does_not_hide_a_dataset_reference(lab, monkeypatch):
    from modellab import storage

    made = create_dataset(lab.data_dir, "training text", None)
    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"dataset_id": made.id, "tokeniser_id": "abcdef123456"})
    path = store.checkpoint_path(run.id, 1)
    path.symlink_to(lab.data_dir / "unavailable")

    def unavailable(*args):
        raise LabError("checkpoint_access_denied", "The step cannot be measured.", status=403)

    monkeypatch.setattr(storage, "local_step_mode", unavailable)
    removed = delete_item(lab.client, "dataset", made.id)
    assert removed.status_code == 409 and removed.json()["error"]["code"] == "deletion_in_use"
    assert run.id in removed.json()["error"]["message"]


@pytest.mark.parametrize("collection", ["datasets", "tokenisers"])
def test_an_unreadable_saved_run_config_refuses_reference_deletion(lab, collection):
    dataset = create_dataset(lab.data_dir, "training text", None)
    target = dataset.id
    if collection == "tokenisers":
        target = lab.client.post("/api/tokenisers", json={"dataset_id": dataset.id, "type": "char"}).json()["id"]
    store = RunStore(lab.data_dir)
    run = store.create("gpt", {"dataset_id": dataset.id})
    config = store.root / run.id / "config.json"
    config.write_text('{"config": []}', encoding="utf-8")
    route = f"/api/{collection}/{target}"
    reply = delete_item(lab.client, collection[:-1], target)
    assert reply.status_code == 409 and reply.json()["error"]["code"] == "run_references_unknown"
    assert run.id in reply.json()["error"]["message"]
    assert lab.client.get(route).status_code == 200
    # A valid id directory without config.json has not published a run.
    config.unlink()
    assert delete_item(lab.client, collection[:-1], target).status_code == 200


@pytest.mark.parametrize(("collection", "field"), [("datasets", "dataset_id"), ("tokenisers", "tokeniser_id")])
def test_malformed_reference_in_an_otherwise_valid_run_prevents_deletion(lab, collection, field, monkeypatch):
    from modellab.kinds import registry
    from test_kinds import DummyKind

    kind = DummyKind()
    monkeypatch.setitem(registry._kinds, kind.id, kind)
    dataset = create_dataset(lab.data_dir, "training text", None)
    target = dataset.id
    if collection == "tokenisers":
        target = lab.client.post("/api/tokenisers", json={"dataset_id": dataset.id, "type": "char"}).json()["id"]
    store = RunStore(lab.data_dir)
    run = store.create(kind.id, {})
    config = store.root / run.id / "config.json"
    original = json.loads(config.read_text())
    config.write_text(json.dumps({**original, "config": {field: [target]}}))
    route = f"/api/{collection}/{target}"
    refused = delete_item(lab.client, collection[:-1], target)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "run_references_unknown"
    assert lab.client.get(route).status_code == 200
    config.write_text(json.dumps(original))
    assert delete_item(lab.client, collection[:-1], target).status_code == 200


@pytest.mark.parametrize("kind", ["char", "bpe"])
def test_deletion_during_tokeniser_publication(lab, monkeypatch, kind):
    from modellab.tokenisers import fitting_input

    dataset = create_dataset(lab.data_dir, "training text", None)
    entered, release = threading.Event(), threading.Event()
    capture = fitting_input.capture

    def held_read(*args, **kwargs):
        result = capture(*args, **kwargs)
        entered.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(fitting_input, "capture", held_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        making = pool.submit(lab.client.post, "/api/tokenisers", json={"dataset_id": dataset.id, "type": kind, "vocab_size": 257})
        try:
            assert entered.wait(10)
            removed = pool.submit(delete_item, lab.client, "dataset", dataset.id).result(5)
            # The tokeniser being fitted holds the dataset: the preview says it is busy.
            assert removed.status_code == 409 and removed.json()["error"]["code"] == "deletion_busy", removed.text
            assert "wait" in removed.json()["error"]["hint"].lower()
        finally:
            release.set()
        made = making.result(10)
    assert made.status_code == 200 and made.json()["dataset_id"] == dataset.id
    assert "tokeniser " + made.json()["id"] in delete_item(lab.client, "dataset", dataset.id).json()["error"]["message"]


def test_tokeniser_read_failure_releases_dataset_without_publishing(lab, monkeypatch):
    from modellab.tokenisers import fitting_input

    dataset = create_dataset(lab.data_dir, "training text", None)

    def fail(*args):
        raise LabError("source_changed", "The input changed.", status=409)

    monkeypatch.setattr(fitting_input, "_pieces", fail)
    refused = lab.client.post("/api/tokenisers", json={"dataset_id": dataset.id, "type": "char"})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "source_changed"
    assert lab.client.get("/api/tokenisers").json() == []
    assert delete_item(lab.client, "dataset", dataset.id).status_code == 200


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("delete_first", [False, True])
def test_deletion_during_run_publication(lab, monkeypatch, paired, delete_first):
    from modellab.training import worker
    from test_runs_api import sample_config, wait_for_status

    config = sample_config(lab, steps=3, warmup_steps=1, eval_interval=3)
    dataset = create_dataset(lab.data_dir, "another training dataset", None)
    config["dataset_id"] = dataset.id
    if paired:
        route, body = "/api/experiments", {"catalogue_id": "no_mlp", "dataset_id": dataset.id,
                                         "tokeniser_id": config["tokeniser_id"], "overrides": {"steps": 3, "eval_interval": 3, "warmup_steps": 1}}
    else:
        route, body = "/api/runs", {"kind": "gpt", "config": config}
    entered, release = threading.Event(), threading.Event()
    owner, name = (lab.app.state.worker, "create_runs") if delete_first else (worker, "_recorded")
    original = getattr(owner, name)

    def held(*args):
        if not delete_first:
            result = original(*args)
        entered.set()
        assert release.wait(10)
        return original(*args) if delete_first else result

    monkeypatch.setattr(owner, name, held)
    with ThreadPoolExecutor(max_workers=2) as pool:
        creating = pool.submit(lab.client.post, route, json=body)
        try:
            assert entered.wait(10)
            removed = pool.submit(delete_item, lab.client, "dataset", dataset.id).result(5)
            if delete_first:
                assert removed.status_code == 200, removed.text
            else:
                # The run being published holds the dataset: the preview says it is busy.
                assert removed.status_code == 409 and removed.json()["error"]["code"] == "deletion_busy", removed.text
        finally:
            release.set()
        result = creating.result(10)
    if delete_first:
        assert result.status_code == 404 and result.json()["error"]["code"] == "dataset_not_found"
        assert lab.client.get("/api/runs").json() == []
        assert not list((lab.data_dir / "experiments").glob("*.json"))
    else:
        assert result.status_code == 200, result.text
        runs = result.json()["runs"] if paired else [result.json()]
        assert len(runs) == (2 if paired else 1)
        # The queued variant can still hold a dataset lease while it loads its inputs.
        for run in runs:
            assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
        removed = delete_item(lab.client, "dataset", dataset.id)
        assert removed.status_code == 409 and removed.json()["error"]["code"] == "deletion_in_use"
        for run in runs:
            assert f"run {run['id']}" in removed.json()["error"]["message"]


def test_a_building_dataset_must_be_cancelled_before_it_is_deleted(lab, tmp_path, monkeypatch):
    monkeypatch.setattr(builds, "READ", slow_read)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("x")})))
    r = delete_item(lab.client, "dataset", made.id)
    assert r.status_code == 409 and r.json()["error"]["code"] == "deletion_busy"
    assert r.json()["error"]["message"].startswith("This dataset is still being made")
    lab.client.post(f"/api/datasets/{made.id}/cancel")
    assert delete_item(lab.client, "dataset", made.id).status_code == 200
    time.sleep(0.8)  # the cancelled build's thread ends without bringing it back
    assert list((lab.data_dir / "datasets").iterdir()) == []


def test_deleting_follows_no_link_out_of_the_data_folder(lab, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("the person's file")
    made = create_dataset(lab.data_dir, "d", None)
    (lab.data_dir / "datasets" / made.id / "sources").mkdir()
    (lab.data_dir / "datasets" / made.id / "sources" / "link").symlink_to(outside, target_is_directory=True)
    assert delete_item(lab.client, "dataset", made.id).status_code == 200
    assert (outside / "keep.txt").read_text() == "the person's file"
    # A dataset folder that is itself a link is refused by the preview: the link and what it points to stay.
    real = tmp_path / "real-dataset"
    other = create_dataset(lab.data_dir, "e", None)
    (lab.data_dir / "datasets" / other.id).rename(real)
    (lab.data_dir / "datasets" / other.id).symlink_to(real, target_is_directory=True)
    refused = delete_item(lab.client, "dataset", other.id)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_not_ours", refused.text
    assert (real / "info.json").is_file() and (lab.data_dir / "datasets" / other.id).is_symlink()


def test_only_dataset_ids_reach_the_filesystem(lab):
    for bad in ["nope", "..", "0123456789ab"]:
        assert delete_item(lab.client, "dataset", bad).status_code in (404, 405)


def test_half_deleted_and_half_made_folders_are_cleared_at_start_up(lab):
    datasets = lab.data_dir / "datasets"
    datasets.mkdir()
    for name in [".deleting-0123456789ab-1234abcd", ".staging-0123456789ab"]:
        (datasets / name).mkdir()
        (datasets / name / "train.txt").write_text("x")
    (datasets / "notes").mkdir()  # not the lab's: left alone
    create_app(lab.data_dir, allowed_hosts=["testserver"])
    assert [path.name for path in datasets.iterdir()] == ["notes"]


# ---------------------------------------------------------------- retrying


def test_a_failed_dataset_can_be_retried_from_what_was_asked(lab, tmp_path, monkeypatch):
    import dataset_children

    uploaded = upload(lab, "paper.pdf", make_pdf("Retried words"))
    monkeypatch.setattr(builds, "READ", dataset_children.failing_read)
    r = lab.client.post(
        "/api/datasets",
        json={"name": "d", "sources": [{"type": "upload", "id": uploaded["id"]}, {"type": "text", "title": "t", "text": "pasted"}]},
    )
    failed = wait_built(lab, r.json()["id"])
    assert failed.status == "failed"
    monkeypatch.setattr(builds, "READ", build_process.read_files)
    r = lab.client.post(f"/api/datasets/{failed.id}/retry")
    assert r.status_code == 200 and r.json()["status"] == "building" and r.json()["id"] == failed.id
    info = wait_built(lab, failed.id)
    assert info.status == "ready" and [f["path"] for f in info.files] == ["paper.pdf", "t"]
    # "ready" is written a moment before request.json is removed (both under the build's lock).
    request = lab.data_dir / "datasets" / failed.id / "request.json"
    deadline = time.monotonic() + 5
    while request.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not request.exists()
    r = lab.client.post(f"/api/datasets/{failed.id}/retry")
    assert r.status_code == 409 and r.json()["error"]["code"] == "dataset_not_failed"


def test_an_interrupted_dataset_can_be_retried(lab, tmp_path, monkeypatch):
    monkeypatch.setattr(builds, "READ", slow_read)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("Again")})))
    store.stop_building(lab.data_dir, timeout=2)
    monkeypatch.setattr(builds, "READ", build_process.read_files)
    builds.retry_dataset(lab.data_dir, made.id)
    assert wait_built(lab, made.id).status == "ready"


def test_a_retry_whose_upload_has_been_cleared_says_so(lab, monkeypatch):
    import dataset_children

    uploaded = upload(lab, "paper.pdf", make_pdf("x"))
    monkeypatch.setattr(builds, "READ", dataset_children.failing_read)
    r = lab.client.post("/api/datasets", json={"name": "d", "sources": [{"type": "upload", "id": uploaded["id"]}]})
    wait_built(lab, r.json()["id"])
    store._remove_folder(lab.data_dir / "uploads" / uploaded["id"], "the upload")
    r = lab.client.post(f"/api/datasets/{r.json()['id']}/retry")
    assert r.status_code == 400 and r.json()["error"]["code"] == "upload_not_found"
    assert "cleared" in r.json()["error"]["hint"]


def test_a_failed_dataset_without_its_request_cannot_be_retried(lab, tmp_path, monkeypatch):
    import dataset_children

    monkeypatch.setattr(builds, "READ", dataset_children.failing_read)
    made = create_dataset(lab.data_dir, "d", str(make_source(tmp_path, {"doc.pdf": make_pdf("x")})))
    wait_built(lab, made.id)
    (lab.data_dir / "datasets" / made.id / "request.json").unlink()
    with pytest.raises(LabError) as caught:
        builds.retry_dataset(lab.data_dir, made.id)
    assert caught.value.code == "dataset_not_retryable"
    assert delete_item(lab.client, "dataset", made.id).status_code == 200


# ---------------------------------------------------------------- the size of a request


def test_a_request_to_make_a_dataset_is_limited_as_it_is_read(lab, monkeypatch):
    from modellab.datasets import routes

    monkeypatch.setattr(routes, "BODY_LIMIT", 1000)
    body = json.dumps({"name": "d", "sources": [{"type": "text", "title": "t", "text": "x" * 2000}]})
    r = lab.client.post("/api/datasets", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["error"]["code"] == "request_too_large"

    def chunks():  # no length given: counted as it arrives
        yield body.encode()

    r = lab.client.post("/api/datasets", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    r = lab.client.post("/api/datasets", content=b"{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"


def test_a_request_to_make_a_dataset_must_be_json(lab):
    body = json.dumps({"name": "d"})
    for content_type in ["text/plain", "application/x-www-form-urlencoded", ""]:
        r = lab.client.post("/api/datasets", content=body, headers={"Content-Type": content_type})
        assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_media_type"
    for content_type in ["application/json; charset=utf-8", "application/vnd.lab+json"]:
        r = lab.client.post("/api/datasets", content=body, headers={"Content-Type": content_type})
        assert r.status_code == 200, r.text
    assert lab.client.post("/api/datasets").status_code == 422  # no body at all: as before


@pytest.mark.parametrize("field", ["dataset_id", "tokeniser_id"])
@pytest.mark.parametrize("damage", ["missing", "changed", "missing_provenance"])
def test_required_and_recorded_run_references_must_agree(lab, field, damage):
    store = RunStore(lab.data_dir)
    refs = {"dataset_id": "123456abcdef", "tokeniser_id": "987654abcdef"}
    config = {**refs, "trained_on": refs.copy()}
    if damage == "missing":
        del config[field]
    elif damage == "changed":
        config[field] = "aaaaaaaaaaaa"
    else:
        del config["trained_on"][field]
    store.create("gpt", config)
    with pytest.raises(LabError) as refused:
        store.runs_using(field, refs[field])
    assert (refused.value.status, refused.value.code) == (409, "run_references_unknown")
