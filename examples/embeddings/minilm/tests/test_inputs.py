"""Check the isolated projection reader and actual single-stretch tokenisation."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest


PASSAGES = [f"pas_{i:064x}" for i in range(5)]
BUNDLE = b'{"fixture":"opaque source bytes"}\n'
TOKENISER_FILES = ("special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _selection():
    texts = ["[PAD] word", "word " * 255, "[MASK]", "\u200b", "word " * 254]
    query_specs = [
        ("drop-negative", "No negative?", [4], [3]),
        ("drop-positive", "Two positives?", [0, 1], [2, 3]),
        ("good", "An answer?", [0, 4], [2, 3]),
        ("query-empty", "\u200b", [0], [3]),
        ("query-long", "word " * 255, [0], [2]),
    ]
    passages = [{"id": pid, "text": text} for pid, text in zip(PASSAGES, texts, strict=True)]
    training = []
    evaluation = []
    for qid, text, positives, negatives in query_specs:
        base = {"id": qid, "version": 1, "text": text}
        pos = [PASSAGES[i] for i in positives]
        neg = [PASSAGES[i] for i in negatives]
        training.append(base | {"positive_ids": pos, "negative_ids": neg})
        evaluation.append(base | {"split": "train", "inventory_ids": list(PASSAGES),
                                  "grades": dict.fromkeys(pos, 2) | dict.fromkeys(neg, 0),
                                  "answer_status": "known_answer"})

    def split_evidence(*, queries=0, inventory=(), judgements=0):
        return {
            "families": 1, "passages": len(inventory), "queries": queries, "judgements": judgements,
            "inventory_sha256": _sha(_canonical({"type": "inventory", "version": 1,
                                                 "passage_ids": list(inventory)})),
            "evidence_sha256": "a" * 64,
        }

    return {
        "format": "modellab-minilm-input", "version": 1, "bundle_id": "pair_" + "b" * 64,
        "corpus_id": "cor_" + "c" * 64, "bundle_sha256": _sha(BUNDLE), "private": True,
        "source_kind": "local", "source_revision": None, "judgements_sha256": "d" * 64,
        "splits": {"train": split_evidence(queries=5, inventory=PASSAGES, judgements=14),
                   "validation": split_evidence(), "final": split_evidence()},
        "training": {"queries": training, "passages": passages},
        "evaluation": {"queries": evaluation, "passages": [dict(passage) for passage in passages]},
    }


def _write(path, selection):
    path.mkdir()
    raw = _canonical(selection)
    (path / "bundle.jsonl").write_bytes(BUNDLE)
    (path / "selection.json").write_bytes(raw)
    return raw


@pytest.fixture(scope="module")
def encoder():
    from assets import AssetReceipt
    from reader import MiniLM
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import BertConfig, BertModel

    vocab = {f"[unused{i}]": i for i in range(105)}
    special = {"[PAD]": 0, "[UNK]": 100, "[CLS]": 101, "[SEP]": 102, "[MASK]": 103, "word": 104}
    for name, index in special.items():
        del vocab[f"[unused{index}]"]
        vocab[name] = index
    tokeniser = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokeniser.normalizer = normalizers.BertNormalizer()
    tokeniser.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokeniser.add_special_tokens(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
    tokeniser.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 101), ("[SEP]", 102)],
    )
    config = BertConfig(vocab_size=105, hidden_size=4, num_attention_heads=1,
                        num_hidden_layers=1, intermediate_size=8)
    receipt = AssetReceipt("generated-test-only", "test", "test", 0, {
        name: _sha(name.encode()) for name in (*TOKENISER_FILES, "config.json")
    })
    return MiniLM(BertModel(config).eval(), tokeniser, receipt)


def test_projection_round_trip_and_tamper(tmp_path):
    from inputs import InputError, read_minilm_input

    target = tmp_path.resolve() / "projection"
    raw = _write(target, _selection())
    first = read_minilm_input(target)
    assert first.selection_json == raw and first.bundle_jsonl == BUNDLE
    assert first.selection_sha256 == _sha(raw) and first.bundle_sha256 == _sha(BUNDLE)
    assert first.training_queries[2].id == "good"
    assert first.evaluation_queries[0].inventory_ids == tuple(PASSAGES)
    assert PASSAGES[0] not in first.evaluation_queries[0].grades
    assert read_minilm_input(target) == first
    (target / "bundle.jsonl").write_bytes(BUNDLE + b" ")
    with pytest.raises(InputError, match="digest"):
        read_minilm_input(target)
    (target / "bundle.jsonl").write_bytes(BUNDLE)
    (target / "selection.json").write_bytes(raw + b"\n")
    with pytest.raises(InputError, match="canonical"):
        read_minilm_input(target)


@pytest.mark.parametrize(("location", "field", "value"), [
    ((), "version", True),
    ((), "private", 1),
    ((), "extra", None),
    ((), "source_revision", "x" * 241),
    ((), "bundle_id", "pair_" + "g" * 64),
    (("splits", "train"), "queries", True),
    (("training", "queries", 0), "id", "bad/question"),
    (("training", "queries", 0), "id", "good"),
    (("training", "queries", 0), "version", 0),
    (("training", "queries", 0), "text", "\x00"),
    (("training", "queries", 0), "text", "é" * 1025),
    (("training", "queries", 0), "text", "A different text"),
    (("training", "queries", 0), "positive_ids", []),
    (("training", "queries", 0), "negative_ids", []),
    (("training", "queries", 0), "positive_ids", [PASSAGES[4], PASSAGES[4]]),
    (("training", "queries", 0), "positive_ids", [PASSAGES[4], PASSAGES[0]]),
    (("training", "queries", 0), "positive_ids", ["pas_" + "f" * 64]),
    (("training", "queries", 0), "negative_ids", [PASSAGES[4]]),
    (("training", "queries", 0), "negative_ids", [PASSAGES[0]]),
    (("training", "passages", 0), "text", "Changed shared passage"),
    (("evaluation", "queries", 0), "split", "final"),
    (("evaluation", "queries", 0), "inventory_ids", PASSAGES[:-1]),
    (("evaluation", "queries", 0), "grades", {PASSAGES[4]: True}),
    (("evaluation", "queries", 0), "grades", {PASSAGES[4]: 4}),
    (("evaluation", "queries", 0), "grades", {"pas_" + "f" * 64: 3}),
])
def test_projection_refuses_malformed_fields(tmp_path, location, field, value):
    from inputs import InputError, read_minilm_input

    selection = _selection()
    current = selection
    for key in location:
        current = current[key]
    current[field] = value
    target = tmp_path.resolve() / "projection"
    _write(target, selection)
    with pytest.raises(InputError):
        read_minilm_input(target)


def test_empty_evaluation_inventory_still_requires_the_split_digest(tmp_path):
    from inputs import InputError, read_minilm_input

    selection = _selection()
    selection["training"] = {"queries": [], "passages": []}
    query = selection["evaluation"]["queries"][0]
    query.update(inventory_ids=[], grades={}, answer_status="undetermined")
    selection["evaluation"] = {"queries": [query], "passages": []}
    evidence = selection["splits"]["train"]
    evidence.update(queries=1, passages=0)
    target = tmp_path.resolve() / "projection"
    _write(target, selection)
    with pytest.raises(InputError, match="split inventory digest"):
        read_minilm_input(target)
    evidence["inventory_sha256"] = _sha(_canonical({"type": "inventory", "version": 1, "passage_ids": []}))
    valid = target.with_name("valid")
    _write(valid, selection)
    assert read_minilm_input(valid).evaluation_queries[0].inventory_ids == ()


def test_projection_refuses_linked_and_nonregular_members(tmp_path):
    from inputs import InputError, read_minilm_input

    target = tmp_path.resolve() / "projection"
    raw = _write(target, _selection())
    source = tmp_path.resolve() / "source"
    source.write_bytes(raw)
    selection = target / "selection.json"
    selection.unlink()
    for install in (lambda: selection.symlink_to(source), lambda: os.link(source, selection),
                    lambda: os.mkfifo(selection)):
        install()
        with pytest.raises(InputError):
            read_minilm_input(target)
        selection.unlink()
    selection.write_bytes(raw)
    link = target.with_name("link")
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(InputError):
        read_minilm_input(link)
    with pytest.raises(InputError):
        read_minilm_input(target / ".." / target.name)


@pytest.mark.parametrize(("member", "limit"), [("bundle.jsonl", 8 * 1024**2), ("selection.json", 16 * 1024**2)])
def test_projection_refuses_oversized_members(tmp_path, member, limit):
    from inputs import InputError, read_minilm_input

    target = tmp_path.resolve() / "projection"
    _write(target, _selection())
    with (target / member).open("r+b") as stream:
        stream.truncate(limit + 1)
    with pytest.raises(InputError, match="size"):
        read_minilm_input(target)


def test_projection_parser_runs_in_standard_library_only(tmp_path):
    target = tmp_path.resolve() / "projection"
    raw = _write(target, _selection())
    standalone = subprocess.run(
        [sys.executable, "-S", "-c",
         "import sys; from inputs import read_minilm_input; print(read_minilm_input(sys.argv[1]).selection_sha256)",
         str(target)],
        cwd=Path(__file__).resolve().parents[1], env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"},
        capture_output=True, text=True, timeout=15,
    )
    assert standalone.returncode == 0, standalone.stderr
    assert standalone.stdout.strip() == _sha(raw)


def test_training_requires_every_permitted_positive_and_one_usable_negative(tmp_path, encoder, monkeypatch):
    from inputs import prepare_training_input, read_minilm_input
    from reader import Stretch, make_batch

    target = tmp_path.resolve() / "projection"
    _write(target, _selection())
    source = read_minilm_input(target)
    seen = []
    tokenise = encoder.tokenise

    def record_text(text):
        seen.append(text)
        return tokenise(text)

    monkeypatch.setattr(encoder, "tokenise", record_text)
    trained = prepare_training_input(source, encoder)
    assert seen == [p.text for p in source.training_passages] + [q.text for q in source.training_queries]
    manifest = json.loads(trained.manifest_json)
    assert trained.prepared_sha256 == _sha(trained.manifest_json)
    assert trained.manifest_json == _canonical(manifest)
    assert set(manifest) == {
        "format", "version", "selection_sha256", "tokeniser_sha256", "max_content_tokens", "pad_id",
        "opening_id", "closing_id", "queries", "passages", "excluded_queries", "excluded_passages",
        "excluded_negative_edges",
    }
    assert manifest["selection_sha256"] == source.selection_sha256
    assert manifest["tokeniser_sha256"] == _sha(_canonical({name: _sha(name.encode()) for name in TOKENISER_FILES}))
    assert manifest["queries"] == [
        {"id": "good", "version": 1, "input_ids": [101, 100, 100, 100, 102],
         "positive_ids": [PASSAGES[0], PASSAGES[4]], "negative_ids": [PASSAGES[2]]},
    ]
    assert manifest["excluded_queries"] == [
        {"id": "drop-negative", "reason": "no_usable_negative"},
        {"id": "drop-positive", "reason": "unusable_positive"},
        {"id": "query-empty", "reason": "empty_content"},
        {"id": "query-long", "reason": "overlength"},
    ]
    assert manifest["excluded_passages"] == [
        {"id": PASSAGES[1], "reason": "overlength"}, {"id": PASSAGES[3], "reason": "empty_content"},
    ]
    assert manifest["excluded_negative_edges"] == [
        {"query_id": qid, "passage_id": PASSAGES[3], "reason": "empty_content"}
        for qid in ("drop-negative", "drop-positive", "good", "query-empty")
    ]
    assert trained.counts == {
        "eligible_training_queries": 5, "retained_training_queries": 1,
        "training_passages": 5, "retained_training_passages": 3, "excluded_queries": 4,
        "excluded_passages": 2, "excluded_negative_edges": 4,
    }
    passages = {p["id"]: tuple(p["input_ids"]) for p in manifest["passages"]}
    assert passages[PASSAGES[4]] == (101, *([104] * 254), 102)
    assert passages[PASSAGES[0]] == (101, 0, 104, 102)
    assert passages[PASSAGES[2]] == (101, 103, 102)
    batch = make_batch((Stretch(passages[PASSAGES[0]], 0, 2), Stretch(passages[PASSAGES[2]], 0, 1)))
    assert batch.input_ids.tolist() == [[101, 0, 104, 102], [101, 103, 102, 0]]
    assert batch.attention_mask.tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]
    assert batch.token_type_ids.tolist() == [[0, 0, 0, 0], [0, 0, 0, 0]]
    assert prepare_training_input(read_minilm_input(target), encoder) == trained


def test_omitted_utf16_has_priority_and_all_ineligible_returns_evidence(tmp_path, encoder):
    from inputs import prepare_training_input, read_minilm_input

    target = tmp_path.resolve() / "projection"
    _write(target, _selection())
    source = read_minilm_input(target)
    synthetic = replace(source, training_queries=tuple(
        replace(q, text="word " * 10_001) if q.id == "good" else q for q in source.training_queries
    ))
    trained = prepare_training_input(synthetic, encoder)
    manifest = json.loads(trained.manifest_json)
    assert manifest["queries"] == []
    assert {"id": "good", "reason": "omitted_utf16"} in manifest["excluded_queries"]
    assert trained.counts["eligible_training_queries"] == 5
    assert trained.counts["retained_training_queries"] == 0


def test_empty_training_projection_can_be_read_and_prepared(tmp_path, encoder):
    from inputs import prepare_training_input, read_minilm_input

    selection = _selection()
    selection["training"] = {"queries": [], "passages": []}
    target = tmp_path.resolve() / "projection"
    _write(target, selection)
    trained = prepare_training_input(read_minilm_input(target), encoder)
    assert trained.queries == () and trained.passages == ()
    assert trained.counts["eligible_training_queries"] == 0
    assert trained.counts["excluded_queries"] == 0
