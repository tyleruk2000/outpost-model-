import json

import pytest

from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.char import CharTokeniser


ROUTE = "/api/tokenisers/lesson"
CORPUS = "hello\nhello\nhello\nhelp help"


def test_lesson_shows_real_counts_rules_and_same_text_comparison(lab):
    before = sorted(lab.data_dir.rglob("*"))
    response = lab.client.post(ROUTE, json={"corpus": CORPUS, "text": "hello heloo"})
    assert response.status_code == 200, response.text
    lesson = response.json()
    assert lesson["rounds"][0]["pairs"][:2] == [
        {"left": 101, "right": 108, "count": 5}, {"left": 104, "right": 101, "count": 5},
    ]
    assert lesson["rounds"][0]["chunks"][0] == {"ids": [104, 101, 108, 108, 111], "occurrences": 3}
    assert lesson["rounds"][1]["chunks"][0] == {"ids": [104, 256, 108, 111], "occurrences": 3}
    assert lesson["rounds"][1]["pairs"][0] == {"left": 104, "right": 256, "count": 5}
    assert [rule["new"]["text"] for rule in lesson["merges"]] == ["el", "hel", "lo", "hello", "help"]
    assert lesson["outcome"] == "no_repeated_pair"
    assert len(lesson["rounds"]) == len(lesson["merges"]) + 1
    assert lesson["rounds"][-1]["pairs"][0]["count"] == 1
    assert lesson["vocabulary"]["char"][0] == {"id": 0, "text": "�"}
    assert {token["id"] for token in lesson["vocabulary"]["bpe"]} == {10, 32, 101, 104, 108, 111, 112, 256, 257, 258, 259, 260}

    bpe, char = lesson["encoding"]["bpe"], lesson["encoding"]["char"]
    assert [token["id"] for token in bpe["tokens"]] == [259, 32, 257, 111, 111]
    assert [token["id"] for token in char["tokens"]] == [4, 3, 5, 5, 6, 2, 4, 3, 5, 6, 6]
    assert bpe["rules"] == [[0, 1, 2, 3], [], [0, 1], [], []]
    assert char["unknown"] == []
    assert bpe["decoded"] == char["decoded"] == "hello heloo"
    assert sorted(lab.data_dir.rglob("*")) == before


def test_lesson_counts_overlapping_pairs_and_shows_actual_joins(lab):
    response = lab.client.post(ROUTE, json={"corpus": "aaa"})
    assert response.status_code == 200, response.text
    lesson = response.json()
    assert lesson["rounds"][0]["pairs"] == [{"left": 97, "right": 97, "count": 2}]
    assert lesson["rounds"][0]["replacements"] == 1
    assert lesson["rounds"][1]["chunks"] == [{"ids": [256, 97], "occurrences": 1}]
    assert lesson["rounds"][1]["replacements"] == 0
    assert lesson["encoding"] is None


def test_lesson_lists_repeated_applications_within_one_encoded_piece(lab):
    response = lab.client.post(ROUTE, json={"corpus": "aaaa aaaa", "text": "aaaa"})
    assert response.status_code == 200, response.text
    lesson = response.json()
    assert lesson["encoding"]["bpe"]["rules"] == [[0, 0, 1]]


@pytest.mark.parametrize(("corpus", "text"), [
    ("ééé\u0085foo foo", "é🙂"),
    ("x\t y\nz", "!?"),
    ("abcdefghijklmnopqrstuv abcdefghijklmnopqrstuv", "abc abc"),
    (" \t\n", ""),
])
def test_lesson_matches_normal_tokenisers(lab, corpus, text):
    response = lab.client.post(ROUTE, json={"corpus": corpus, "text": text})
    assert response.status_code == 200, response.text
    lesson = response.json()
    bpe, char = BPETokeniser.train(corpus, 262), CharTokeniser.train(corpus)
    assert lesson["merges"] == bpe.merges
    for kind, tok in (("bpe", bpe), ("char", char)):
        result = lesson["encoding"][kind]
        ids = tok.encode(text)
        assert result["tokens"] == [{"id": id, "text": tok.token_text(id)} for id in ids]
        assert result["decoded"] == tok.decode(ids)
    assert lesson["outcome"] == ("merge_limit" if bpe.vocab_size == 262 else "no_repeated_pair")


def test_lesson_decodes_bytes_whole_and_marks_unknown_characters(lab):
    response = lab.client.post(ROUTE, json={"corpus": "hello", "text": "é"})
    assert response.status_code == 200, response.text
    lesson = response.json()
    assert lesson["merges"] == []
    assert lesson["encoding"]["bpe"] == {
        "tokens": [{"id": 195, "text": "�"}, {"id": 169, "text": "�"}], "decoded": "é", "rules": [[], []],
    }
    assert lesson["encoding"]["char"] == {"tokens": [{"id": 0, "text": "�"}], "decoded": "�", "unknown": [0]}


@pytest.mark.parametrize("body", [
    {"corpus": ""}, {"corpus": "a" * 121}, {"corpus": "x", "text": "🙂" * 121}, {"corpus": "\ud800"},
])
def test_lesson_rejects_invalid_or_oversize_text(lab, body):
    response = lab.client.post(ROUTE, content=json.dumps(body), headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_lesson_bounds_body_before_parsing_even_without_length_header(lab):
    response = lab.client.post(ROUTE, content=iter([b" " * 4000, b" " * 1000]), headers={"content-type": "application/json"})
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
