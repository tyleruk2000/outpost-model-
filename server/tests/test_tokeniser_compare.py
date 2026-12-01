"""Saved catalogue comparison uses the same submitted bytes and a single verified pair."""
import hashlib
import json
import os
from dataclasses import asdict

import pytest

from modellab.datasets.store import DatasetInfo
from modellab.errors import LabError
from modellab.ngram.service import read_lesson_tokeniser
from modellab.tokenisers.bpe import BPETokeniser
from modellab.tokenisers.char import CharTokeniser
from modellab.tokenisers.store import TokeniserInfo, tokeniser_from_bytes

ROUTE = "/api/tokenisers/compare"
A = "000000000001"
B = "000000000002"
DATASET = "000000000003"
TEXT = " \tabab\r\né\u0301🙂 �"


@pytest.fixture
def saved_pair(lab):
    corpus = ("abab abab abab\n" * 20) + "é �\t"
    dataset = lab.data_dir / "datasets" / DATASET
    dataset.mkdir(parents=True)
    info = DatasetInfo(DATASET, "Private source", None, [], [], len(corpus), 0, "2026-12-01", corpus,
                       private=True)
    (dataset / "info.json").write_text(json.dumps(asdict(info)), encoding="utf-8")
    for id_, tok in ((A, CharTokeniser.train(corpus)), (B, BPETokeniser.train(corpus, 265))):
        folder = lab.data_dir / "tokenisers" / id_
        folder.mkdir(parents=True)
        entry = TokeniserInfo(id_, tok.type, DATASET, tok.vocab_size, "ready", "2026-12-01T10:00:00Z")
        (folder / "info.json").write_text(json.dumps(asdict(entry)), encoding="utf-8")
        (folder / "tokeniser.json").write_text(json.dumps(tok.to_json()), encoding="utf-8")
    return lab


def raw_path(lab, id_):
    return lab.data_dir / "tokenisers" / id_ / "tokeniser.json"


def compare(lab, text=TEXT, a=None, b=None):
    return lab.client.post(ROUTE, json={"text": text, "a": a or {"id": A}, "b": b or {"id": B}})


def test_compares_saved_rules_on_one_text_and_keeps_exact_piece_bytes(saved_pair):
    lab = saved_pair
    before = {entry.relative_to(lab.data_dir): entry.read_bytes()
              for entry in lab.data_dir.rglob("*") if entry.is_file()}
    result = compare(lab)
    assert result.status_code == 200, result.text
    assert result.headers["cache-control"] == "no-store"
    payload = result.json()
    submitted = TEXT.encode("utf-8")
    assert payload["input"] == {
        "code_points": 13, "utf8_bytes": 20, "sha256": hashlib.sha256(submitted).hexdigest(),
    }
    assert {entry.relative_to(lab.data_dir): entry.read_bytes()
            for entry in lab.data_dir.rglob("*") if entry.is_file()} == before

    for key, id_ in (("a", A), ("b", B)):
        arm = payload[key]
        frozen_file = raw_path(lab, id_).read_bytes()
        native = tokeniser_from_bytes(frozen_file)
        ids = native.encode(TEXT)
        assert (arm["id"], arm["revision"], arm["type"], arm["vocab_size"], arm["unknown_id"]) == (
            id_, hashlib.sha256(frozen_file).hexdigest(), native.type, native.vocab_size, native.unknown_id)
        assert [piece["id"] for piece in arm["pieces"]] == ids
        assert arm["decoded"] == native.decode(ids)
        assert arm["unknown_positions"] == [index for index, id in enumerate(ids) if id == native.unknown_id]
        cursor = 0
        for index, piece in enumerate(arm["pieces"]):
            assert piece["byte_start"] == cursor < piece["byte_end"] <= len(submitted)
            source = submitted[cursor: piece["byte_end"]]
            if isinstance(native, BPETokeniser):
                assert source == native._token_bytes(ids[index])
            else:
                assert source == TEXT[index].encode("utf-8")
            assert piece["text"] == native.token_text(ids[index])
            cursor = piece["byte_end"]
        assert cursor == len(submitted)

    char, bpe = payload["a"], payload["b"]
    assert [(item["byte_start"], item["byte_end"]) for item in char["pieces"] if item["kind"] == "unknown"] == [
        (6, 7), (10, 12), (12, 16),
    ]
    assert char["pieces"][-1]["text"] == "�" and char["pieces"][-1]["kind"] == "piece"
    assert bpe["decoded"] == TEXT
    fragments = [piece["bytes_hex"] for piece in bpe["pieces"] if piece["kind"] == "partial_utf8"]
    assert {"f0", "9f", "99", "82"} <= set(fragments)


def test_empty_input_and_two_catalogue_entries_of_the_same_kind(saved_pair):
    lab = saved_pair
    folder = raw_path(lab, A).parent
    other = "000000000004"
    dest = folder.parent / other
    dest.mkdir()
    info = json.loads((folder / "info.json").read_bytes())
    (dest / "info.json").write_text(json.dumps({**info, "id": other}), encoding="utf-8")
    (dest / "tokeniser.json").write_bytes((folder / "tokeniser.json").read_bytes())
    response = compare(lab, "", b={"id": other})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["input"] == {"code_points": 0, "utf8_bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
    assert [result[arm]["id"] for arm in ("a", "b")] == [A, other]
    assert all(result[arm]["pieces"] == result[arm]["unknown_positions"] == [] and result[arm]["decoded"] == ""
               for arm in ("a", "b"))


def test_cropping_changes_a_saved_merge_across_the_byte_boundary(saved_pair):
    path = raw_path(saved_pair, B)
    tokeniser = BPETokeniser.train("aé\naé", 257)
    path.write_text(json.dumps(tokeniser.to_json()), encoding="utf-8")
    metadata = path.with_name("info.json")
    info = json.loads(metadata.read_bytes())
    metadata.write_text(json.dumps({**info, "vocab_size": tokeniser.vocab_size}), encoding="utf-8")

    response = compare(saved_pair, "aê")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["b"]["decoded"] == "aê"
    assert [piece["id"] for piece in result["b"]["pieces"]] == [256, 170]
    assert result["b"]["pieces"][0] == {
        "id": 256, "text": "a�", "byte_start": 0, "byte_end": 2, "kind": "partial_utf8", "bytes_hex": "61 c3",
    }
    cropped = compare(saved_pair, "ê", a={"id": A, "expected_revision": result["a"]["revision"]},
                      b={"id": B, "expected_revision": result["b"]["revision"]})
    assert cropped.status_code == 200, cropped.text
    b = cropped.json()["b"]
    assert b["decoded"] == "ê"
    assert [(piece["id"], piece["byte_start"], piece["byte_end"]) for piece in b["pieces"]] == [
        (195, 0, 1), (170, 1, 2),
    ]


@pytest.mark.parametrize("text", ["a" * 121, "🙂" * 121])
def test_rejects_oversize_before_reading_either_entry(lab, text):
    result = compare(lab, text)
    assert result.status_code == 413, result.text
    assert result.json()["error"]["code"] == "tokeniser_compare_text_too_large"
    assert result.headers["cache-control"] == "no-store"


def test_accepts_the_exact_utf8_limit_and_keeps_the_response_bounded(saved_pair):
    text = "🙂" * 120
    result = compare(saved_pair, text)
    assert result.status_code == 200, result.text
    assert len(result.content) < 256 * 1024
    data = result.json()
    assert (data["input"]["code_points"], data["input"]["utf8_bytes"]) == (120, 480)
    assert len(data["a"]["pieces"]) == 120
    assert len(data["b"]["pieces"]) == 480
    assert data["b"]["pieces"][-1]["byte_end"] == 480
    assert data["b"]["decoded"] == text


def test_rejects_overlong_raw_body_and_invalid_unicode(lab):
    payload = json.dumps({"text": "", "a": {"id": A}, "b": {"id": B}})
    too_long = lab.client.post(ROUTE, content=payload + (" " * 4096), headers={"content-type": "application/json"})
    assert too_long.status_code == 413 and too_long.headers["cache-control"] == "no-store"
    invalid = lab.client.post(ROUTE, content=payload.replace('""', '"\\ud800"'),
                              headers={"content-type": "application/json"})
    assert invalid.status_code == 422 and invalid.headers["cache-control"] == "no-store"
    assert "ud800" not in invalid.text


@pytest.mark.parametrize("key", ["text", "a.id", "b.expected_revision"])
def test_rejects_repeated_json_keys_at_any_depth(saved_pair, key):
    good = json.dumps({"text": TEXT, "a": {"id": A}, "b": {"id": B}})
    if key == "text":
        raw = '{"text": "first value should not be repeated", ' + good[1:]
    elif key == "a.id":
        raw = good.replace(f'"id": "{A}"', f'"id": "{A}", "id": "{A}"')
    else:
        raw = good.replace(f'"id": "{B}"', f'"id": "{B}", "expected_revision": null, "expected_revision": null')
    result = saved_pair.client.post(ROUTE, content=raw, headers={"content-type": "application/json"})
    assert result.status_code == 422, result.text
    assert result.json()["error"]["code"] == "invalid_tokeniser_comparison"
    assert result.headers["cache-control"] == "no-store"
    assert "first value should not be repeated" not in result.text


@pytest.mark.parametrize("arm", ["a", "b"])
def test_a_wrong_pinned_revision_returns_no_arm(saved_pair, arm):
    args = {arm: {"id": A if arm == "a" else B, "expected_revision": "f" * 64}}
    reply = compare(saved_pair, **args)
    assert reply.status_code == 409
    assert reply.json()["error"]["code"] == "tokeniser_compare_changed"
    assert set(reply.json()) == {"error"}
    assert reply.headers["cache-control"] == "no-store"


def test_pins_follow_fitted_bytes_between_separate_observations(saved_pair):
    first = compare(saved_pair)
    assert first.status_code == 200, first.text
    observed = first.json()
    a = {"id": A, "expected_revision": observed["a"]["revision"]}
    b = {"id": B, "expected_revision": observed["b"]["revision"]}

    path = raw_path(saved_pair, B)
    copy = path.with_suffix(".replacement")
    copy.write_bytes(path.read_bytes())
    copy.replace(path)
    same = compare(saved_pair, a=a, b=b)
    assert same.status_code == 200 and same.json() == observed

    path.write_bytes(path.read_bytes() + b"\n")
    changed = compare(saved_pair, a=a, b=b)
    assert changed.status_code == 409
    assert changed.json()["error"]["code"] == "tokeniser_compare_changed"


@pytest.mark.parametrize("id_", [A, B])
@pytest.mark.parametrize("change", ["replace", "mutate", "remove", "unready"])
def test_rechecks_each_ready_file_and_status_at_publication(saved_pair, monkeypatch, id_, change):
    lab = saved_pair
    native = BPETokeniser.encode

    def encode_and_change(tok, text):
        answer = native(tok, text)
        path = raw_path(lab, id_)
        if change == "replace":
            # Even identical bytes are a different descriptor during this observation.
            staged = path.with_suffix(".replacement")
            staged.write_bytes(path.read_bytes())
            staged.replace(path)
        elif change == "mutate":
            raw = path.read_bytes()
            # Same-length JSON whitespace and restored mtime, but a different ctime and digest.
            start = raw.index(b" ")
            version = path.stat()
            path.write_bytes(raw[:start] + b"\t" + raw[start + 1:])
            os.utime(path, ns=(version.st_atime_ns, version.st_mtime_ns))
        elif change == "remove":
            path.unlink()
        else:
            metadata = path.with_name("info.json")
            info = json.loads(metadata.read_bytes())
            metadata.write_text(json.dumps({**info, "status": "training"}), encoding="utf-8")
        return answer

    monkeypatch.setattr(BPETokeniser, "encode", encode_and_change)
    reply = compare(lab)
    assert reply.status_code == 409, reply.text
    assert reply.json()["error"]["code"] == "tokeniser_compare_changed"
    assert set(reply.json()) == {"error"}


def test_detects_a_replacement_of_a_while_rechecking_b(saved_pair, monkeypatch):
    from modellab.tokenisers import compare as comparison

    original = comparison.catalogue_receipt

    def recheck(data_dir, id_, *, max_bytes):
        receipt = original(data_dir, id_, max_bytes=max_bytes)
        if id_ == B:
            path = raw_path(saved_pair, A)
            copy = path.with_suffix(".replacement")
            copy.write_bytes(path.read_bytes())
            copy.replace(path)
        return receipt

    monkeypatch.setattr(comparison, "catalogue_receipt", recheck)
    reply = compare(saved_pair)
    assert reply.status_code == 409, reply.text
    assert reply.json()["error"]["code"] == "tokeniser_compare_changed"
    assert set(reply.json()) == {"error"}


def test_checked_reader_preserves_ngram_catalogue_and_dataset_rules(saved_pair):
    lab = saved_pair
    raw = raw_path(lab, B).read_bytes()
    ready = read_lesson_tokeniser(lab.data_dir, B, dataset_id=DATASET)
    assert ready.raw == raw and ready.sha256 == hashlib.sha256(raw).hexdigest()
    assert ready.tokeniser.encode(TEXT) == tokeniser_from_bytes(raw).encode(TEXT)
    with pytest.raises(LabError) as mismatch:
        read_lesson_tokeniser(lab.data_dir, B, dataset_id=A)
    assert mismatch.value.code == "ngram_tokeniser_dataset"

    # The compare read is bounded, and the existing single encode route keeps its normal contract.
    raw_path(lab, B).write_bytes(raw + b" " * (1024**2))
    bounded = compare(lab)
    assert bounded.status_code == 409, bounded.text
    assert bounded.json()["error"]["code"] == "tokeniser_compare_unavailable"
    with pytest.raises(LabError) as ngram:
        read_lesson_tokeniser(lab.data_dir, B)
    assert ngram.value.code == "ngram_tokeniser"
    normal = lab.client.post(f"/api/tokenisers/{B}/encode", json={"text": TEXT})
    assert normal.status_code == 200 and "revision" not in normal.json()
