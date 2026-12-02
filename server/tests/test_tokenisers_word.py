import json

from modellab.datasets.encoded import encoded_split
from modellab.datasets.sources import TextSource
from modellab.datasets.store import create_dataset
from modellab.tokenisers.encode_process import word_stream
from modellab.tokenisers.store import load_tokeniser
from modellab.tokenisers.word import WordTokeniser


def test_known_words_and_separators_round_trip():
    text = "Élan,\tgo\N{COMBINING ACUTE ACCENT} 42!\n"
    tok = WordTokeniser.train(text)
    ids = tok.encode(text)
    assert [tok.token_text(id_) for id_ in ids] == ["Élan", ",", "\t", "go\N{COMBINING ACUTE ACCENT}", " ", "42", "!", "\n"]
    assert tok.decode(ids) == text
    assert tok.encode("élan go") == [0, tok.encode(" ")[0], 0]
    assert tok.decode(tok.encode("élan go")) == "� �"
    restored = WordTokeniser.from_json(json.loads(json.dumps(tok.to_json())))
    assert restored.encode(text) == ids


def test_fitted_capacity_prefers_frequency_then_code_point_order():
    tok = WordTokeniser.train("red red a b", 4)
    assert [tok.token_text(id_) for id_ in range(tok.vocab_size)] == ["�", " ", "red", "a"]
    assert tok.encode("red b") == [2, 1, 0]


def test_partial_and_overlong_words_are_not_fitted():
    tok = WordTokeniser.train("known boundary", max_chars=10)
    assert tok.decode(tok.encode("known bound boundary")) == "known � �"
    long_word = "é" * 129
    tok = WordTokeniser.train(f"a {long_word} !")
    assert tok.decode(tok.encode(f"a {long_word} !")) == "a � !"


def test_chunk_boundaries_and_shard_resume_keep_whole_words():
    tok = WordTokeniser.train("de\N{COMBINING ACUTE ACCENT}part stop.")
    chunks = ["de", "\N{COMBINING ACUTE ACCENT}part st", "op", "."]
    # Resume at the space after the first word. The resumed suffix must start
    # with that space and still combine the rest of "stop" across input chunks.
    batches = list(word_stream(tok, iter(chunks), 7, batch_size=2))
    assert [end for end, _ in batches] == [12, 13]
    assert tok.decode([i for _, ids in batches for i in ids]) == " stop."


def test_catalogue_fit_only_uses_train_and_does_not_drop_unknown_source_spans(lab):
    dataset = create_dataset(lab.data_dir, "words", sources=[TextSource(type="text", title="words", text="red cat. " * 9 + "validonly")])
    client = lab.client
    created = client.post("/api/tokenisers", json={"dataset_id": dataset.id, "type": "word", "vocab_size": 8})
    assert created.status_code == 200, created.text
    entry = created.json()
    assert (entry["type"], entry["status"], entry["vocab_size"]) == ("word", "ready", 5)
    base = f"/api/tokenisers/{entry['id']}"
    encoded = client.post(f"{base}/encode", json={"text": "unseen red validonly"}).json()
    assert [piece["text"] for piece in encoded["tokens"]] == ["�", " ", "red", " ", "�"]
    assert encoded["unknown"] == [0, 4]
    assert encoded["spans"] == [{"start": 0, "end": 6}, {"start": 6, "end": 7}, {"start": 7, "end": 10},
                                {"start": 10, "end": 11}, {"start": 11, "end": 20}]
    assert client.get(f"{base}/merges").json() == []
    tok = load_tokeniser(lab.data_dir, entry["id"])
    assert tok.decode(encoded_split(lab.data_dir, dataset.id, entry["id"], "train").tolist()) == "red cat. " * 9
    assert encoded_split(lab.data_dir, dataset.id, entry["id"], "val").tolist() == [0]

    compare = client.post("/api/tokenisers/compare", json={
        "text": "grisÉ red", "a": {"id": entry["id"]}, "b": {"id": entry["id"]},
    })
    assert compare.status_code == 200, compare.text
    arm = compare.json()["a"]
    assert arm["type"] == "word"
    assert [(p["kind"], p["byte_start"], p["byte_end"]) for p in arm["pieces"]] == [
        ("unknown", 0, 6), ("piece", 6, 7), ("piece", 7, 10),
    ]


def test_word_vocabulary_limit_is_checked_before_saving(lab):
    dataset = create_dataset(lab.data_dir, "words", sources=[TextSource(type="text", title="words", text="red cat. " * 12)])
    response = lab.client.post("/api/tokenisers", json={"dataset_id": dataset.id, "type": "word", "vocab_size": 1})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "bad_vocab_size"
    assert lab.client.get("/api/tokenisers").json() == []
