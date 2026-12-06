import json
import os
import threading
import time
from pathlib import Path

import pytest

import bpe_children
from modellab.app import create_app
from modellab.datasets.store import SAMPLE_PATH, create_dataset
from modellab.errors import LabError
from modellab.tokenisers import bpe, store
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.store import create_tokeniser, get_tokeniser, load_tokeniser
from shared_deletion import delete_item

SAMPLE_TEXT = SAMPLE_PATH.read_bytes().decode("utf-8")


@pytest.mark.parametrize("failure", ["char_thread", "bpe_child", "bpe_child_after_start", "bpe_watcher"])
def test_tokeniser_start_failure_is_persisted_and_releases_owned_workers(lab, monkeypatch, failure):
    from multiprocessing.context import SpawnProcess

    dataset = create_dataset(lab.data_dir, "training text", None)
    monkeypatch.setattr(store, "CHAR_IN_REQUEST_CHARS", 0)
    started = []
    queues = []
    context = store.bpe_process.multiprocessing.get_context("spawn")
    make_queue = context.Queue
    start_process, start_thread = SpawnProcess.start, threading.Thread.start

    def track_queue(*args, **kwargs):
        queue = make_queue(*args, **kwargs)
        queues.append(queue)
        return queue

    def child(process):
        if process.name == "modellab-bpe":
            if failure == "bpe_child":
                raise OSError("no process")
            start_process(process)
            started.append(process)
            if failure == "bpe_child_after_start":
                raise OSError("child started but could not be handed off")
            return
        return start_process(process)

    def thread(worker):
        if worker.name.startswith("tokeniser-"):
            raise RuntimeError("no watcher or training thread")
        return start_thread(worker)

    kind = "char" if failure == "char_thread" else "bpe"
    with monkeypatch.context() as patch:
        patch.setattr(SpawnProcess, "start", child)
        patch.setattr(context, "Queue", track_queue)
        patch.setattr(threading.Thread, "start", thread)
        response = lab.client.post("/api/tokenisers", json={"dataset_id": dataset.id, "type": kind, "vocab_size": 257})
    assert response.status_code == 200, response.text
    failed = response.json()
    assert failed["status"] == "failed" and failed["error"]["code"] == "tokeniser_start_failed"
    assert lab.client.get(f"/api/tokenisers/{failed['id']}").json()["error"] == failed["error"]
    assert failed["id"] not in store._children and failed["id"] not in store._char_training
    assert len(started) == (1 if failure in {"bpe_child_after_start", "bpe_watcher"} else 0)
    assert all(process.exitcode is not None for process in started)
    assert len(queues) == (0 if kind == "char" else 1)
    for queue in queues:
        with pytest.raises(ValueError, match="closed"):
            queue.get_nowait()
    assert delete_item(lab.client, "tokeniser", failed['id']).status_code == 200
    assert delete_item(lab.client, "dataset", dataset.id).status_code == 200


class RecordingBus:
    """Stands in for the event bus and keeps what was published (from any thread)."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def publish(self, event: dict) -> None:
        self.events.append(event)

    def close(self) -> None:
        """Nothing listens to this bus, so there is no stream to end."""


@pytest.fixture(scope="module")
def sample_tokeniser() -> BPETokeniser:
    """The sample trained to the default size, shared because training takes a second or two."""
    return BPETokeniser.train(SAMPLE_TEXT, 1024)


def wait_until_finished(data_dir: Path, bus: RecordingBus, tokeniser_id: str, timeout: float = 20.0):
    """Poll until the tokeniser has left "training" and its last event has been published.

    The store writes the new status before it publishes the event, so both are waited for.
    """
    finished = [{"type": kind, "tokeniser_id": tokeniser_id} for kind in ["tokeniser.ready", "tokeniser.failed"]]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = get_tokeniser(data_dir, tokeniser_id)
        if info.status != "training" and any(event in finished for event in bus.events):
            return info
        time.sleep(0.02)
    raise AssertionError(f"Tokeniser {tokeniser_id} had not finished after {timeout} s.")


def test_first_merge_is_the_most_frequent_pair():
    tok = BPETokeniser.train("aaab aaab aaab zz", 258)
    assert tok.merges[0]["new"]["text"] == "aa"


def test_merge_records_name_the_pair_the_new_token_and_the_count():
    # Chunks: "aaab" once, " aaab" twice, " zz" once. "aa" occurs twice in each aaab chunk.
    tok = BPETokeniser.train("aaab aaab aaab zz", 258)
    assert tok.merges[0] == {
        "index": 0,
        "left": {"id": ord("a"), "text": "a"},
        "right": {"id": ord("a"), "text": "a"},
        "new": {"id": 256, "text": "aa"},
        "count": 6,
    }
    assert tok.vocab_size == 258 and tok.unknown_id is None


def test_ties_go_to_the_smaller_pair_of_ids():
    # "ab" and "cd" both occur twice and nothing else does; (97, 98) is smaller than (99, 100).
    tok = BPETokeniser.train("abab cdcd", 257)
    assert tok.merges[0]["new"]["text"] == "ab"


def test_merges_never_cross_chunk_boundaries():
    # The pair ("a", " ") would be the most frequent if chunks were ignored.
    tok = BPETokeniser.train("a a a a a a", 1024)
    assert all(" " not in merge["new"]["text"][1:] for merge in tok.merges)


def test_round_trip_any_text(sample_tokeniser):
    tok = sample_tokeniser
    for text in ["héllo ☃\n\tworld", SAMPLE_TEXT, "", "  two  spaces\r\n"]:
        assert tok.decode(tok.encode(text)) == text


def test_encoding_uses_the_merges(sample_tokeniser):
    tok = sample_tokeniser
    ids = tok.encode(SAMPLE_TEXT)
    # Fewer tokens than bytes, and the learned tokens are used.
    assert len(ids) < len(SAMPLE_TEXT.encode("utf-8")) * 0.6
    assert max(ids) >= 256


def test_encoding_applies_merges_in_learned_order():
    # Merges learned: "aa" first, then "aa"+"aa". Encoding "aaaa" must give one token.
    tok = BPETokeniser.train("aaaa aaaa aaaa", 1024)
    assert tok.encode("aaaa") == [tok.merges[1]["new"]["id"]]
    assert tok.merges[1]["new"]["text"] == "aaaa"


def test_token_text_and_decode_replace_broken_bytes():
    tok = BPETokeniser.train("abc", 1024)
    snowman = "☃".encode("utf-8")  # three bytes
    assert tok.token_text(snowman[0]) == "�"
    assert tok.decode(list(snowman)) == "☃"
    assert tok.decode([snowman[0]]) == "�"
    with pytest.raises(ValueError):
        tok.token_text(256)


def test_training_is_deterministic():
    first = BPETokeniser.train(SAMPLE_TEXT, 600)
    second = BPETokeniser.train(SAMPLE_TEXT, 600)
    assert first.to_json() == second.to_json()


def test_from_json_of_to_json_encodes_identically():
    tok = BPETokeniser.train(SAMPLE_TEXT, 600)
    restored = BPETokeniser.from_json(json.loads(json.dumps(tok.to_json())))
    assert restored.merges == tok.merges
    assert restored.encode(SAMPLE_TEXT) == tok.encode(SAMPLE_TEXT)


def test_stops_when_nothing_repeats():
    assert BPETokeniser.train("abc", 1024).vocab_size == 256


def test_on_merge_sees_every_merge_in_order():
    seen = []
    tok = BPETokeniser.train(SAMPLE_TEXT, 300, on_merge=seen.append)
    assert seen == tok.merges and [merge["index"] for merge in seen] == list(range(44))


@pytest.mark.parametrize("vocab_size", [256, 8193, 0, -5])
def test_vocab_size_out_of_range_is_refused(vocab_size):
    with pytest.raises(LabError) as caught:
        BPETokeniser.train("abc", vocab_size)
    assert caught.value.code == "bad_vocab_size" and caught.value.hint


def test_training_the_sample_to_1024_is_quick():
    start = time.monotonic()
    BPETokeniser.train(SAMPLE_TEXT, 1024)
    assert time.monotonic() - start < 10


def test_progress_events_and_merges_route(lab):
    bus = RecordingBus()
    lab.app.state.bus = bus
    dataset_id = create_dataset(lab.data_dir, "sample", None).id

    r = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "bpe"})
    assert r.status_code == 200
    created = r.json()
    assert created["type"] == "bpe" and created["vocab_size"] == 1024 and created["error"] is None

    info = wait_until_finished(lab.data_dir, bus, created["id"])
    assert info.status == "ready" and info.error is None

    merges = lab.client.get(f"/api/tokenisers/{created['id']}/merges").json()
    assert len(merges) == info.vocab_size - 256 > 0
    assert merges[0]["index"] == 0 and set(merges[0]) == {"index", "left", "right", "new", "count"}

    progress = [event for event in bus.events if event["type"] == "tokeniser.progress"]
    assert progress, "expected progress events"
    assert all(event["tokeniser_id"] == created["id"] and event["total"] == 768 for event in progress)
    assert [event["done"] for event in progress] == list(range(16, len(merges) + 1, 16))
    assert bus.events[-1] == {"type": "tokeniser.ready", "tokeniser_id": created["id"]}

    vocab = lab.client.get(f"/api/tokenisers/{created['id']}/vocab").json()
    assert len(vocab) == info.vocab_size and vocab[256] == merges[0]["new"]


def test_bpe_vocab_size_is_checked_before_training_starts(lab):
    dataset_id = create_dataset(lab.data_dir, "sample", None).id
    r = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "bpe", "vocab_size": 100})
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_vocab_size"
    assert lab.client.get("/api/tokenisers").json() == []


def test_merges_of_a_character_tokeniser_are_empty(lab):
    dataset_id = create_dataset(lab.data_dir, "sample", None).id
    created = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "char"}).json()
    assert lab.client.get(f"/api/tokenisers/{created['id']}/merges").json() == []


def test_a_failed_training_is_marked_failed_with_the_reason(lab, monkeypatch):
    monkeypatch.setattr(store, "BPE_TRAIN", bpe_children.broken_train)
    bus = RecordingBus()
    dataset_id = create_dataset(lab.data_dir, "sample", None).id
    created = create_tokeniser(lab.data_dir, bus, dataset_id, "bpe", 300)

    info = wait_until_finished(lab.data_dir, bus, created.id)
    assert info.status == "failed"
    assert info.error["code"] == "training_failed"
    assert "out of bytes" in info.error["message"] and info.error["hint"]
    assert bus.events == [{"type": "tokeniser.failed", "tokeniser_id": created.id}]
    with pytest.raises(LabError) as caught:
        load_tokeniser(lab.data_dir, created.id)
    assert caught.value.code == "tokeniser_not_ready"


def test_a_training_process_that_dies_marks_the_tokeniser_failed(lab, monkeypatch):
    monkeypatch.setattr(store, "BPE_TRAIN", bpe_children.dying_train)
    bus = RecordingBus()
    dataset_id = create_dataset(lab.data_dir, "sample", None).id
    created = create_tokeniser(lab.data_dir, bus, dataset_id, "bpe", 300)

    info = wait_until_finished(lab.data_dir, bus, created.id)
    assert info.status == "failed" and info.error["code"] == "training_failed"
    assert "exit code 3" in info.error["message"]


def test_a_model_run_makes_progress_while_a_tokeniser_trains(lab, monkeypatch, tmp_path):
    from test_runs_api import sample_config, start, wait_for_status

    busy = tmp_path / "busy"
    busy.mkdir()
    monkeypatch.setenv("MODELLAB_TEST_BUSY_DIR", str(busy))
    monkeypatch.setattr(store, "BPE_TRAIN", bpe_children.busy_train)
    config = sample_config(lab, steps=40, warmup_steps=5, eval_interval=40)
    created = lab.client.post("/api/tokenisers", json={"dataset_id": config["dataset_id"], "type": "bpe", "vocab_size": 300}).json()
    deadline = time.monotonic() + 30
    while not (busy / "pid").exists():
        assert time.monotonic() < deadline, "the training process did not start"
        time.sleep(0.02)
    # The counting runs in another process, with an interpreter of its own...
    assert int((busy / "pid").read_text()) != os.getpid()

    # ...so a whole run trains while the tokeniser is still "training".
    run = start(lab, config)
    finished = wait_for_status(lab.client, run["id"], "finished", "failed")
    assert finished["status"] == "finished" and finished["step"] == 40
    assert lab.client.get(f"/api/tokenisers/{created['id']}").json()["status"] == "training"

    (busy / "release").write_text("")
    deadline = time.monotonic() + 30
    while (status := lab.client.get(f"/api/tokenisers/{created['id']}").json()["status"]) == "training":
        assert time.monotonic() < deadline, "the tokeniser did not finish after being released"
        time.sleep(0.05)
    assert status == "ready"


def test_stopping_the_lab_ends_a_training_process(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from conftest import TEST_HOSTS

    busy = tmp_path / "busy"
    busy.mkdir()
    monkeypatch.setenv("MODELLAB_TEST_BUSY_DIR", str(busy))
    monkeypatch.setattr(store, "BPE_TRAIN", bpe_children.busy_train)
    data_dir = tmp_path / "data"
    with TestClient(create_app(data_dir, allowed_hosts=TEST_HOSTS)) as client:
        dataset = client.post("/api/datasets", json={"name": "Sample"}).json()
        created = client.post("/api/tokenisers", json={"dataset_id": dataset["id"], "type": "bpe", "vocab_size": 300}).json()
        deadline = time.monotonic() + 30
        while not (busy / "pid").exists():
            assert time.monotonic() < deadline, "the training process did not start"
            time.sleep(0.02)
        pid = int((busy / "pid").read_text())
    # Leaving the block stopped the app, which ended the child (it would count for a minute).
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    deadline = time.monotonic() + 5
    while get_tokeniser(data_dir, created["id"]).status == "training":
        assert time.monotonic() < deadline, "the tokeniser was left training"
        time.sleep(0.02)
    assert get_tokeniser(data_dir, created["id"]).error["code"] == "training_interrupted"


def test_training_interrupted_by_a_restart_is_marked_failed(tmp_path):
    data_dir = tmp_path / "data"
    directory = data_dir / "tokenisers" / "0123456789ab"
    directory.mkdir(parents=True)
    stale = {
        "id": "0123456789ab",
        "type": "bpe",
        "dataset_id": "aaaaaaaaaaaa",
        "vocab_size": 1024,
        "status": "training",
        "created_at": "2026-11-28T10:00:00+00:00",
    }
    (directory / "info.json").write_text(json.dumps(stale), encoding="utf-8")

    create_app(data_dir)

    info = get_tokeniser(data_dir, "0123456789ab")
    assert info.status == "failed"
    assert info.error["code"] == "training_interrupted"
    assert "interrupted" in info.error["message"] and "again" in info.error["hint"]
