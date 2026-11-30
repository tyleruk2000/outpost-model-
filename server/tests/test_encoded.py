"""Encoded splits: a dataset split as token ids, made once per tokeniser and kept as shards.

Training, One step and the neuron index read the same kept ids; a byte-pair encode runs
in a child process, so the server's other threads keep their speed meanwhile. Most
tests use the character tokeniser (encoded here, no child), so the file stays quick.
"""

import threading
import time

import pyarrow
import pyarrow.parquet
import pytest
import torch
from test_runs_api import record_events, sample_config, start, wait_for, wait_for_status

from modellab.datasets import encoded, shards
from modellab.datasets.store import create_dataset, load_split
from modellab.inspect import neurons
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.store import (
    _new_info,
    _save_trained,
    create_tokeniser,
    load_tokeniser,
)


def char_split(lab):
    dataset = create_dataset(lab.data_dir, "Sample", None)
    tokeniser = create_tokeniser(lab.data_dir, lab.app.state.bus, dataset.id, "char", None)
    return dataset.id, tokeniser.id


def test_encoder_thread_launch_failure_releases_its_job_and_allows_retry(lab, monkeypatch):
    from modellab.errors import LabError

    _, tokeniser_id = char_split(lab)
    dataset = create_dataset(lab.data_dir, "training text", None)
    start_thread = threading.Thread.start

    def fail_encoder(thread):
        if thread.name == "encode":
            raise RuntimeError("thread unavailable")
        return start_thread(thread)

    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", fail_encoder)
        with pytest.raises(LabError) as refused:
            encoded.token_source(lab.data_dir, dataset.id, tokeniser_id, "train")
    assert refused.value.code == "encoding_failed"
    assert not encoded.is_encoding(lab.data_dir, dataset.id)
    source = encoded.token_source(lab.data_dir, dataset.id, tokeniser_id, "train")
    assert source.tensor().tolist() == load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset.id, "train"))
    source.close()
    assert lab.client.delete(f"/api/datasets/{dataset.id}").status_code == 200


def test_a_split_is_encoded_once_and_kept(lab):
    dataset_id, tokeniser_id = char_split(lab)
    events = record_events(lab.app.state.bus)
    before = encoded.encodes

    ids = encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "train")
    again = encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "train")

    expected = load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset_id, "train"))
    assert ids.dtype == torch.long and ids.tolist() == expected
    assert torch.equal(ids, again) and encoded.encodes == before + 1
    folder = encoded.shard_folder(lab.data_dir, dataset_id, tokeniser_id)
    assert (folder / "manifest.json").is_file() and (folder / "train-00000.bin").is_file()
    progress = [e for e in events if e["type"] == "encoding.progress"]
    assert progress and progress[-1] == {
        "type": "encoding.progress", "dataset_id": dataset_id, "tokeniser_id": tokeniser_id,
        "split": "train", "done": len(expected), "total": len(expected),
    }


def test_two_callers_at_once_share_one_encode(lab, monkeypatch):
    dataset_id, tokeniser_id = char_split(lab)
    real = encoded._encode_here

    def slow(job, tokeniser, text):
        time.sleep(0.3)  # long enough for the second caller to arrive meanwhile
        return real(job, tokeniser, text)

    monkeypatch.setattr(encoded, "_encode_here", slow)
    before = encoded.encodes
    results: list[torch.Tensor] = []
    callers = [
        threading.Thread(target=lambda: results.append(encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "train")))
        for _ in range(2)
    ]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()
    assert encoded.encodes == before + 1
    assert len(results) == 2 and torch.equal(results[0], results[1])


def test_a_changed_text_is_encoded_again(lab):
    dataset_id, tokeniser_id = char_split(lab)
    first = encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "val")
    [source] = (lab.data_dir / "datasets" / dataset_id / "data").glob("validation-*.parquet")
    table = pyarrow.parquet.read_table(source)
    texts = table.column("text").to_pylist()
    texts[-1] += " more"  # edited by hand: the file's size and time change
    pyarrow.parquet.write_table(table.set_column(0, "text", pyarrow.array(texts)), source)
    before = encoded.encodes
    second = encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "val")
    assert encoded.encodes == before + 1 and len(second) == len(first) + 5


def test_a_waiter_that_stops_ends_an_encode_nobody_else_wants(lab, monkeypatch):
    dataset_id, tokeniser_id = char_split(lab)
    cancelled = threading.Event()

    def endless(job, tokeniser, text):
        while not job.cancel.is_set():
            time.sleep(0.01)
        cancelled.set()
        raise encoded.EncodeStopped

    monkeypatch.setattr(encoded, "_encode_here", endless)
    asked = time.monotonic()
    with pytest.raises(encoded.EncodeStopped):
        encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "train", should_stop=lambda: time.monotonic() - asked > 0.2)
    assert cancelled.wait(2) and wait_for(lambda: not encoded._jobs)
    manifest = shards.read_manifest(encoded.shard_folder(lab.data_dir, dataset_id, tokeniser_id))
    assert manifest is None or "train" not in manifest["splits"]


def test_a_run_start_one_step_and_a_neuron_index_share_the_kept_ids(lab, monkeypatch):
    monkeypatch.setattr(neurons, "MAX_WINDOWS", 40)
    before = encoded.encodes
    run = start(lab, sample_config(lab, steps=2, warmup_steps=1, eval_interval=2, checkpoint_interval=2))
    assert wait_for_status(lab.client, run["id"], "finished", "failed")["status"] == "finished"
    assert encoded.encodes == before + 2  # the two splits, once each
    response = lab.client.post(f"/api/runs/{run['id']}/one-step", json={"step": 2})
    assert response.status_code == 200, response.json()
    assert lab.client.post(f"/api/runs/{run['id']}/neurons/build", json={}).status_code == 200
    assert wait_for(lambda: lab.client.get(f"/api/runs/{run['id']}/neurons/status").json()["state"] == "ready")
    assert encoded.encodes == before + 2


def test_temporary_files_are_cleared_at_start(tmp_path):
    folder = tmp_path / "datasets" / "0123456789ab" / "encoded"
    folder.mkdir(parents=True)
    left = folder / ".x.train.pt.tmp"
    left.write_bytes(b"half")
    assert encoded.clear_temporary_files(tmp_path) == [left]


@pytest.mark.serial
def test_a_byte_pair_encode_in_a_child_leaves_other_threads_their_speed(lab, tmp_path):
    """The child process has its own interpreter: a loop of small PyTorch operations (as
    a training step is) on a thread here runs about as fast as with nothing else going on.
    Encoding on a thread of the server instead made the same loop about 165 times slower."""
    text = load_split(lab.data_dir, create_dataset(lab.data_dir, "Sample", None).id, "train")
    folder = tmp_path / "big"
    folder.mkdir()
    (folder / "big.txt").write_text(text * 40, encoding="utf-8")  # about 700 kB: ~1 s of encoding
    dataset = create_dataset(lab.data_dir, "Big", str(folder))
    tokeniser = BPETokeniser.train(text[:3000], 300)
    info = _save_trained(lab.data_dir, lab.app.state.bus, _new_info("bpe", dataset.id, 300), tokeniser)

    a, b = torch.randn(2, 32, 32, generator=torch.Generator().manual_seed(0))

    def small_ops() -> float:
        started = time.monotonic()
        for _ in range(300):
            a @ b + a
        return time.monotonic() - started

    alone = min(small_ops() for _ in range(3))
    result: list[torch.Tensor] = []
    encoding = threading.Thread(
        target=lambda: result.append(encoded.encoded_split(lab.data_dir, dataset.id, info.id, "train"))
    )
    encoding.start()
    # Timed once the child has begun reporting, so it is encoding, not starting up.
    def child_started() -> bool:
        with encoded._jobs_lock:
            return any(job.child_started for job in encoded._jobs.values())

    wait_for(lambda: child_started() or result, timeout=30)
    assert not result, "the encode finished before it could be timed"
    during = min(small_ops() for _ in range(3))
    encoding.join(60)
    assert result and result[0].tolist() == tokeniser.encode(load_split(lab.data_dir, dataset.id, "train"))
    assert during < 5 * alone + 0.05, (alone, during)


def test_an_encode_keeps_going_for_its_other_waiter_when_one_stops(lab, monkeypatch):
    dataset_id, tokeniser_id = char_split(lab)
    real = encoded._encode_here
    go_on = threading.Event()

    def held(job, tokeniser, text):
        go_on.wait(5)
        return real(job, tokeniser, text)

    monkeypatch.setattr(encoded, "_encode_here", held)
    before = encoded.encodes
    got: list[torch.Tensor] = []
    staying = threading.Thread(target=lambda: got.append(encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "train")))
    staying.start()
    wait_for(lambda: encoded._jobs)
    asked = time.monotonic()
    with pytest.raises(encoded.EncodeStopped):
        encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, "train", should_stop=lambda: time.monotonic() - asked > 0.2)
    with encoded._jobs_lock:
        assert not any(job.cancel.is_set() for job in encoded._jobs.values())
    go_on.set()
    staying.join(5)
    expected = load_tokeniser(lab.data_dir, tokeniser_id).encode(load_split(lab.data_dir, dataset_id, "train"))
    assert got and got[0].tolist() == expected and encoded.encodes == before + 1


def test_an_empty_split_under_byte_pairs_is_empty_not_an_error(lab, tmp_path):
    folder = tmp_path / "tiny"
    folder.mkdir()
    (folder / "tiny.txt").write_text("abcdefghi", encoding="utf-8")  # 9 characters: an empty val.txt
    dataset = create_dataset(lab.data_dir, "Tiny", str(folder))
    tokeniser = BPETokeniser.train("abcdefghi abcdefghi", 260)
    info = _save_trained(lab.data_dir, lab.app.state.bus, _new_info("bpe", dataset.id, 260), tokeniser)

    val = encoded.encoded_split(lab.data_dir, dataset.id, info.id, "val")
    assert val.dtype == torch.long and val.shape == (0,)
    assert encoded.encoded_split(lab.data_dir, dataset.id, info.id, "val").shape == (0,)  # read back from the cache

    config = sample_config(lab, dataset_id=dataset.id, tokeniser_id=info.id)
    response = lab.client.post("/api/runs", json={"kind": "gpt", "config": config})
    assert response.status_code == 400, response.json()
    assert response.json()["error"]["code"] == "dataset_too_small"


def test_app_shutdown_releases_only_its_own_encoder_publisher(tmp_path):
    from fastapi.testclient import TestClient
    from conftest import TEST_HOSTS
    from modellab.app import create_app

    first = create_app(tmp_path, allowed_hosts=TEST_HOSTS)
    with TestClient(first):
        newer = create_app(tmp_path, allowed_hosts=TEST_HOSTS)
    assert encoded._publishers.get(tmp_path) is newer.state.bus
    with TestClient(newer):
        pass
    assert tmp_path not in encoded._publishers


@pytest.mark.parametrize(("split", "abandon"), [("train", "shutdown"), ("val", "requeue"), ("train", "stop")])
def test_abandoned_queued_claim_releases_only_its_encoder_waiter(lab, monkeypatch, split, abandon):
    from modellab.training.runs import RunStore

    from modellab.training import worker as training

    config = sample_config(lab, steps=2)
    dataset_id, tokeniser_id = config["dataset_id"], config["tokeniser_id"]
    store = RunStore(lab.data_dir)
    claims_left = threading.Event()
    prepare = training.prepare_inputs

    def observed(*args, **kwargs):
        try:
            return prepare(*args, **kwargs)
        finally:
            claims_left.set()

    monkeypatch.setattr(training, "prepare_inputs", observed)
    run = store.create("gpt", config)
    real_encode = encoded._encode_here
    entered, release = threading.Event(), threading.Event()

    def held(job, tokeniser, text):
        if job.key[3] == split:
            entered.set()
            assert release.wait(5)
        return real_encode(job, tokeniser, text)

    monkeypatch.setattr(encoded, "_encode_here", held)
    worker = lab.app.state.worker
    # Keep a second claimant interested in the same encoder through abandonment.
    result = []
    staying = threading.Thread(target=lambda: result.append(encoded.encoded_split(lab.data_dir, dataset_id, tokeniser_id, split)))
    staying.start()
    try:
        assert entered.wait(2)
        worker.start_queued()
        key = (lab.data_dir, dataset_id, tokeniser_id, split, "local")
        wait_for(lambda: encoded._jobs[key].waiters == 2)
        if abandon == "shutdown":
            worker.shutdown()
        elif abandon == "stop":
            worker.stop(run.id)
        else:
            # The old timestamp must not accept a new claim for the same run.
            with worker._changed:
                worker.stop(run.id)
                worker._queue(store.get(run.id, measure=False))
            # A separate claim may now wait again on the same encode. Track the
            # original waiter's departure through the call returning.
        if abandon == "requeue":
            assert claims_left.wait(2)
        else:
            wait_for(lambda: encoded._jobs[key].waiters == 1, timeout=2)
        assert not encoded._jobs[key].cancel.is_set()
        if abandon == "requeue":
            worker.stop(run.id)
    finally:
        release.set()
        staying.join(5)
    assert result and len(result[0]) > 0
