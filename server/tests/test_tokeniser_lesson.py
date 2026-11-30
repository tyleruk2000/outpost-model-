import json
from collections import Counter

import pytest

from modellab.tokenisers.bpe import BYTE_COUNT, BPETokeniser
from modellab.tokenisers.char import CharTokeniser


ROUTE = "/api/tokenisers/lesson"
CORPUS = "hello\nhello\nhello\nhelp help"
UNICODE_CORPUS = "  e\u0301🙂\n  e\u0301🙂\n� �"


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


def test_lesson_maps_each_source_occurrence_to_its_first_observed_group(lab):
    response = lab.client.post(ROUTE, json={"corpus": UNICODE_CORPUS})
    assert response.status_code == 200, response.text
    lesson = response.json()
    assert lesson["source_occurrences"] == [
        {"group_index": 0, "char_start": 0, "char_end": 1, "byte_start": 0, "byte_end": 1},
        {"group_index": 1, "char_start": 1, "char_end": 5, "byte_start": 1, "byte_end": 9},
        {"group_index": 2, "char_start": 5, "char_end": 6, "byte_start": 9, "byte_end": 10},
        {"group_index": 0, "char_start": 6, "char_end": 7, "byte_start": 10, "byte_end": 11},
        {"group_index": 1, "char_start": 7, "char_end": 11, "byte_start": 11, "byte_end": 19},
        {"group_index": 2, "char_start": 11, "char_end": 12, "byte_start": 19, "byte_end": 20},
        {"group_index": 3, "char_start": 12, "char_end": 13, "byte_start": 20, "byte_end": 23},
        {"group_index": 4, "char_start": 13, "char_end": 15, "byte_start": 23, "byte_end": 27},
    ]
    assert lesson["rounds"][0]["chunks"] == [
        {"ids": [32], "occurrences": 2},
        {"ids": [32, 101, 204, 129, 240, 159, 153, 130], "occurrences": 2},
        {"ids": [10], "occurrences": 2},
        {"ids": [239, 191, 189], "occurrences": 1},
        {"ids": [32, 239, 191, 189], "occurrences": 1},
    ]


@pytest.mark.parametrize(("corpus", "outcome"), [
    pytest.param("aaa", "no_repeated_pair", id="overlapping-pairs"),
    pytest.param(UNICODE_CORPUS, "merge_limit", id="utf8-and-six-merges"),
    pytest.param(" \t\n", "no_repeated_pair", id="only-whitespace"),
])
def test_lesson_source_chunks_match_normal_encoding_at_every_frame(lab, corpus, outcome):
    response = lab.client.post(ROUTE, json={"corpus": corpus})
    assert response.status_code == 200, response.text
    lesson = response.json()
    assert lesson["outcome"] == outcome
    frames = [round_["chunks"] for round_ in lesson["rounds"]]
    final_chunks = lesson["final_chunks"]
    if outcome == "merge_limit":
        assert len(lesson["merges"]) == 6
        frames.append(final_chunks)
    assert frames[-1] == final_chunks
    assert len(frames) == len(lesson["merges"]) + 1

    occurrences = lesson["source_occurrences"]
    group_counts = Counter(occurrence["group_index"] for occurrence in occurrences)
    corpus_bytes = corpus.encode("utf-8")
    assert "".join(corpus[item["char_start"]:item["char_end"]] for item in occurrences) == corpus
    assert b"".join(corpus_bytes[item["byte_start"]:item["byte_end"]] for item in occurrences) == corpus_bytes

    totals = []
    for merge_count, chunks in enumerate(frames):
        fitted = BPETokeniser.train(corpus, BYTE_COUNT + merge_count) if merge_count else BPETokeniser([])
        assert fitted.merges == lesson["merges"][:merge_count]
        assert [chunk["occurrences"] for chunk in chunks] == [group_counts[index] for index in range(len(chunks))]
        ids_in_source_order = []
        for item in occurrences:
            source = corpus[item["char_start"]:item["char_end"]]
            source_bytes = corpus_bytes[item["byte_start"]:item["byte_end"]]
            ids = chunks[item["group_index"]]["ids"]
            assert ids == fitted.encode(source)
            assert b"".join(fitted._token_bytes(id) for id in ids) == source_bytes == source.encode("utf-8")
            ids_in_source_order.extend(ids)
        assert ids_in_source_order == fitted.encode(corpus)
        totals.append(len(ids_in_source_order))

    replacements = [before - after for before, after in zip(totals, totals[1:])]
    if outcome == "no_repeated_pair":
        replacements.append(0)
    assert [round_["replacements"] for round_ in lesson["rounds"]] == replacements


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
