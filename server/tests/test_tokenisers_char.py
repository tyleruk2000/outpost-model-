import json
from pathlib import Path

import pytest

from modellab.datasets.store import SAMPLE_PATH, create_dataset
from modellab.errors import LabError
from modellab.tokenisers.char import CharTokeniser
from modellab.tokenisers.store import create_tokeniser, list_tokenisers, load_tokeniser


class RecordingBus:
    """Stands in for the event bus and keeps what was published."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def publish(self, event: dict) -> None:
        self.events.append(event)


def dataset_of(lab, tmp_path: Path, text: str) -> str:
    """A dataset made from one file holding `text`; returns its id."""
    source = tmp_path / "src"
    source.mkdir()
    (source / "one.txt").write_text(text, encoding="utf-8", newline="")
    return create_dataset(lab.data_dir, "t", str(source)).id


def test_round_trip_on_the_sample_is_exact():
    text = SAMPLE_PATH.read_bytes().decode("utf-8")
    tokeniser = CharTokeniser.train(text)
    assert tokeniser.decode(tokeniser.encode(text)) == text


def test_ids_are_unknown_then_sorted_characters():
    tokeniser = CharTokeniser.train("ba b")
    assert tokeniser.type == "char"
    assert tokeniser.unknown_id == 0
    assert tokeniser.vocab_size == 4
    assert [tokeniser.token_text(i) for i in range(4)] == ["�", " ", "a", "b"]


def test_unseen_character_is_the_unknown_token():
    tokeniser = CharTokeniser.train("ab")
    assert tokeniser.encode("a☃b") == [1, 0, 2]
    assert tokeniser.decode([1, 0, 2]) == "a�b"


def test_id_outside_the_vocabulary_is_refused():
    tokeniser = CharTokeniser.train("ab")
    for bad in [-1, 3]:
        with pytest.raises(ValueError):
            tokeniser.token_text(bad)


def test_from_json_of_to_json_encodes_identically():
    text = SAMPLE_PATH.read_bytes().decode("utf-8")
    tokeniser = CharTokeniser.train(text)
    # Through a JSON string, as it is stored on disk.
    restored = CharTokeniser.from_json(json.loads(json.dumps(tokeniser.to_json())))
    probe = text[:2000] + "☃ new ✓ text"
    assert restored.encode(probe) == tokeniser.encode(probe)
    assert restored.vocab_size == tokeniser.vocab_size


def test_create_trains_on_the_training_split_only(lab, tmp_path):
    # The last tenth ("zzzzz") is the validation split and must not reach the vocabulary.
    dataset_id = dataset_of(lab, tmp_path, "ab" * 20 + "aaaaa" + "zzzzz")
    bus = RecordingBus()
    info = create_tokeniser(lab.data_dir, bus, dataset_id, "char", None)
    assert info.status == "ready" and info.type == "char" and info.dataset_id == dataset_id
    assert info.vocab_size == 3
    tokeniser = load_tokeniser(lab.data_dir, info.id)
    assert tokeniser.encode("z") == [0]
    assert bus.events == [{"type": "tokeniser.ready", "tokeniser_id": info.id}]
    assert (lab.data_dir / "tokenisers" / info.id).is_dir()


def test_bpe_is_not_available_yet(lab, tmp_path):
    dataset_id = dataset_of(lab, tmp_path, "ab" * 50)
    with pytest.raises(LabError) as caught:
        create_tokeniser(lab.data_dir, RecordingBus(), dataset_id, "bpe", 1024)
    assert caught.value.code == "bad_tokeniser_type" and caught.value.hint
    assert list_tokenisers(lab.data_dir) == []


def test_unknown_dataset_is_refused(lab):
    with pytest.raises(LabError) as caught:
        create_tokeniser(lab.data_dir, RecordingBus(), "nope", "char", None)
    assert caught.value.code == "dataset_not_found"


def test_routes_create_list_get_vocab_and_encode(lab, tmp_path):
    dataset_id = dataset_of(lab, tmp_path, "ab" * 50)
    r = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "char", "vocab_size": None})
    assert r.status_code == 200
    created = r.json()
    assert set(created) == {"id", "type", "dataset_id", "vocab_size", "status", "created_at"}
    assert created["status"] == "ready" and created["vocab_size"] == 3

    assert [t["id"] for t in lab.client.get("/api/tokenisers").json()] == [created["id"]]
    assert lab.client.get(f"/api/tokenisers/{created['id']}").json() == created

    vocab = lab.client.get(f"/api/tokenisers/{created['id']}/vocab").json()
    assert vocab == [{"id": 0, "text": "�"}, {"id": 1, "text": "a"}, {"id": 2, "text": "b"}]

    r = lab.client.post(f"/api/tokenisers/{created['id']}/encode", json={"text": "a☃b"})
    assert r.status_code == 200
    assert r.json() == {
        "tokens": [{"id": 1, "text": "a"}, {"id": 0, "text": "�"}, {"id": 2, "text": "b"}],
        "unknown": [1],
    }


def test_route_bpe_is_a_lab_error(lab, tmp_path):
    dataset_id = dataset_of(lab, tmp_path, "ab" * 50)
    r = lab.client.post("/api/tokenisers", json={"dataset_id": dataset_id, "type": "bpe", "vocab_size": 1024})
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_tokeniser_type"


def test_route_for_a_missing_tokeniser_is_404(lab):
    for path in ["/api/tokenisers/nope", "/api/tokenisers/nope/vocab"]:
        r = lab.client.get(path)
        assert r.status_code == 404, path
        assert r.json()["error"]["code"] == "tokeniser_not_found"
    r = lab.client.post("/api/tokenisers/nope/encode", json={"text": "a"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "tokeniser_not_found"


def test_ids_that_are_not_ours_never_reach_the_filesystem(lab):
    for tokeniser_id in ["nope", "../etc", "../datasets/0123456789ab"]:
        with pytest.raises(LabError) as caught:
            load_tokeniser(lab.data_dir, tokeniser_id)
        assert caught.value.code == "tokeniser_not_found" and caught.value.status == 404


def test_invalid_request_has_the_lab_error_shape(lab):
    r = lab.client.post("/api/datasets", json={"name": "", "source_dir": None})
    assert r.status_code == 422
    error = r.json()["error"]
    assert error["code"] == "invalid_request" and "name" in error["message"] and error["hint"]

    r = lab.client.post("/api/datasets")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request" and "body" in r.json()["error"]["message"]

    r = lab.client.post("/api/tokenisers", json={"dataset_id": "x", "type": "words"})
    assert r.status_code == 422 and "type" in r.json()["error"]["message"]
