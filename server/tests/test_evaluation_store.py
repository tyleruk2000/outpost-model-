"""The evaluation lesson's request key and reply store (`evaluation/request.py`, `store.py`).

Phase 2 of docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md: the key follows
the gateway's rules exactly (equal keys for every body the gateway accepts), `format`
changes it, and the store is bounded in count and bytes, written whole, and read back after
a crash mid-write and a restart.
"""

import hashlib
import json
import os

import pytest

from modellab.agents.gateway import request as gateway_request
from modellab.evaluation import request, store
from modellab.evaluation.cases import shipped_set
from modellab.evaluation.store import ReplyStore

DIGEST = "d" * 64


@pytest.fixture
def data(tmp_path):
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


def _shipped():
    return shipped_set("2026-12-28T00:00:00Z")


def _prompt(case_set, prompt_id):
    return next(p for p in case_set["prompts"] if p["id"] == prompt_id)


# ---- the request and its key ----


def test_a_scoring_body_is_the_prompt_its_examples_then_the_question():
    case_set = _shipped()
    case = case_set["cases"][5]
    body = request.score_body("qwen3:0.6b", _prompt(case_set, "leaky"), case, seed=2, temperature=0.7,
                              num_predict=256)
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user", "assistant", "user"]
    assert body["messages"][-1]["content"] == case["question"]
    assert body["stream"] is False and body["think"] is False
    assert body["options"] == {"num_ctx": 2048, "num_predict": 256, "seed": 2, "temperature": 0.7}
    assert "format" not in body
    assert list(body) == ["model", "messages", "stream", "think", "options"]


@pytest.mark.parametrize("prompt_id", ["template", "example-line", "steps", "leaky"])
@pytest.mark.parametrize("seed", [1, 5])
@pytest.mark.parametrize("temperature", [0, 0.3, 0.7, 1.0])
def test_the_key_equals_the_gateways_for_every_body_the_gateway_accepts(prompt_id, seed, temperature):
    case_set = _shipped()
    for case in (case_set["cases"][0], case_set["cases"][-1]):
        body = request.score_body("qwen3:1.7b", _prompt(case_set, prompt_id), case, seed=seed,
                                  temperature=temperature, num_predict=256)
        raw = request.body_bytes(body)
        checked = gateway_request.check(raw)  # the gateway accepts it
        assert checked.body("qwen3:1.7b") == raw  # and would send the same bytes
        assert request.key(body, DIGEST) == gateway_request.key(checked, "qwen3:1.7b", DIGEST)
        assert request.canonical(body, DIGEST) == gateway_request.canonical(checked, "qwen3:1.7b", DIGEST)


def test_the_key_equals_the_gateways_for_hand_made_bodies_too():
    bodies = [
        {"model": "m", "messages": [{"role": "user", "content": "hé ✓"}]},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": False, "options": {}},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "think": True,
         "options": {"seed": 1, "temperature": 1}},
        {"model": "m", "messages": [{"role": "user", "content": "x"}], "options": {"temperature": 1.0}},
    ]
    keys = set()
    for body in bodies:
        checked = gateway_request.check(json.dumps(body).encode())
        assert request.key(body, None) == gateway_request.key(checked, "m", None)
        keys.add(request.key(body, None))
    assert len(keys) == len(bodies)  # {} and no options differ, as 1 and 1.0 do


def test_every_field_that_changes_the_reply_changes_the_key():
    case_set = _shipped()
    case = case_set["cases"][0]
    base = dict(model="qwen3:0.6b", prompt=_prompt(case_set, "steps"), case=case, seed=1, temperature=0.7,
                num_predict=256)
    first = request.key(request.score_body(**base), DIGEST)
    changed = [
        request.key(request.score_body(**{**base, "model": "qwen3:1.7b"}), DIGEST),
        request.key(request.score_body(**{**base, "prompt": _prompt(case_set, "template")}), DIGEST),
        request.key(request.score_body(**{**base, "case": case_set["cases"][1]}), DIGEST),
        request.key(request.score_body(**{**base, "seed": 2}), DIGEST),
        request.key(request.score_body(**{**base, "temperature": 0.3}), DIGEST),
        request.key(request.score_body(**{**base, "num_predict": 128}), DIGEST),
        request.key(request.score_body(**base), "e" * 64),
        request.key(request.score_body(**{**base, "case": {**case, "question": case["question"] + " "}}), DIGEST),
    ]
    assert first not in changed and len(set(changed)) == len(changed)


def test_format_is_in_the_key_and_the_bytes():
    body = request.judge_body("qwen3:1.7b", "Which? Answer A or B only.", seed=1, temperature=0.7,
                              format=request.PAIR_SCHEMA)
    plain = {k: v for k, v in body.items() if k != "format"}
    assert request.key(body, DIGEST) != request.key(plain, DIGEST)
    assert json.loads(request.body_bytes(body))["format"] == request.PAIR_SCHEMA
    assert body["options"] == {"num_ctx": 4096, "num_predict": 8, "seed": 1, "temperature": 0.7}
    assert json.loads(request.canonical(body, DIGEST))["format"] == request.PAIR_SCHEMA


# ---- the store ----


def _entry_reply(text="Answer: 58"):
    return {"model": "qwen3:0.6b", "message": {"role": "assistant", "content": text}, "done": True,
            "done_reason": "stop", "prompt_eval_count": 40, "eval_count": 12, "total_duration": 2_000_000_000,
            "load_duration": 1_000_000, "prompt_eval_duration": 10, "eval_duration": 20}


def _key(n: int) -> str:
    return hashlib.sha256(str(n).encode()).hexdigest()


def test_a_kept_reply_is_read_back_with_ollamas_fields(data):
    replies = ReplyStore(data)
    assert replies.get(_key(1)) is None
    assert replies.put(_key(1), _entry_reply(), wall_ms=812.5, model="qwen3:0.6b", digest=DIGEST) == "kept"
    entry = replies.get(_key(1))
    assert entry["reply"] == "Answer: 58" and entry["key"] == _key(1)
    assert entry["fields"]["done_reason"] == "stop" and entry["fields"]["eval_count"] == 12
    assert entry["wall_ms"] == 812.5 and entry["reply_sha256"] == hashlib.sha256(b"Answer: 58").hexdigest()
    path = data / "evaluation" / "replies" / _key(1)[:2] / f"{_key(1)}.json"
    assert path.is_file()
    assert replies.sizes() == {"replies": 1, "bytes": path.stat().st_size,
                               "max_replies": store.MAX_REPLIES, "max_bytes": store.MAX_BYTES}


def test_the_store_survives_a_restart_and_a_crash_mid_write(data):
    replies = ReplyStore(data)
    replies.put(_key(1), _entry_reply(), wall_ms=1.0, model="m", digest=None)
    folder = data / "evaluation" / "replies" / _key(2)[:2]
    folder.mkdir(parents=True, exist_ok=True)
    # A crash mid-write leaves only the temporary name: the reply is not there yet.
    (folder / f".{_key(2)}.json.tmp").write_bytes(b'{"v": 1, "key": "')
    again = ReplyStore(data)
    assert again.get(_key(1))["reply"] == "Answer: 58"
    assert again.get(_key(2)) is None
    assert again.sizes()["replies"] == 1
    assert not (folder / f".{_key(2)}.json.tmp").exists()  # the stale temporary file is removed


def test_a_damaged_or_changed_reply_is_not_used(data):
    replies = ReplyStore(data)
    replies.put(_key(1), _entry_reply(), wall_ms=1.0, model="m", digest=None)
    replies.put(_key(2), _entry_reply(), wall_ms=1.0, model="m", digest=None)
    path1 = data / "evaluation" / "replies" / _key(1)[:2] / f"{_key(1)}.json"
    path1.write_bytes(b"not json")
    path2 = data / "evaluation" / "replies" / _key(2)[:2] / f"{_key(2)}.json"
    value = json.loads(path2.read_bytes())
    value["reply"] = "Answer: 60"  # edited outside the lab: its SHA-256 no longer matches
    path2.write_bytes(json.dumps(value).encode())
    assert replies.get(_key(1)) is None and replies.get(_key(2)) is None
    # A file named for another key is not that key's reply.
    path3 = data / "evaluation" / "replies" / _key(3)[:2] / f"{_key(3)}.json"
    path3.parent.mkdir(parents=True, exist_ok=True)
    good = data / "evaluation" / "replies" / _key(1)[:2] / f"{_key(1)}.json"
    replies.put(_key(1), _entry_reply(), wall_ms=1.0, model="m", digest=None)
    path3.write_bytes(good.read_bytes())
    assert replies.get(_key(3)) is None


@pytest.mark.parametrize("field, value", [
    ("fields", {"done_reason": "length"}), ("model", "qwen3:1.7b"), ("digest", "e" * 64), ("wall_ms", 1.0),
    ("at", "2026-01-01T00:00:00.000+00:00"), ("v", 1)])
def test_an_edit_to_any_part_of_a_kept_record_is_noticed(data, field, value):
    """The check covers the whole stored record, not only the reply text (phase 3): an edit
    to Ollama's fields, the model, its digest or the times makes the file not a reply."""
    replies = ReplyStore(data)
    replies.put(_key(1), _entry_reply(), wall_ms=812.5, model="qwen3:0.6b", digest=DIGEST)
    path = data / "evaluation" / "replies" / _key(1)[:2] / f"{_key(1)}.json"
    stored = json.loads(path.read_bytes())
    assert set(stored) == {"v", "key", "model", "digest", "reply", "reply_sha256", "fields", "wall_ms", "at",
                           "record_sha256"}
    assert stored[field] != value
    path.write_bytes(json.dumps({**stored, field: value}).encode())
    assert replies.get(_key(1)) is None
    path.write_bytes(json.dumps(stored).encode())  # the record as written is still read
    assert replies.get(_key(1))["reply"] == "Answer: 58"


def test_a_link_in_place_of_a_reply_is_not_followed(data, tmp_path):
    replies = ReplyStore(data)
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    folder = data / "evaluation" / "replies" / _key(1)[:2]
    folder.mkdir(parents=True)
    os.symlink(outside, folder / f"{_key(1)}.json")
    assert replies.get(_key(1)) is None


def test_the_store_refuses_a_reply_over_its_size_and_past_its_limits(data, monkeypatch):
    replies = ReplyStore(data)
    assert replies.put(_key(1), _entry_reply("x" * store.MAX_ENTRY_BYTES), wall_ms=1.0, model="m",
                       digest=None) == "too-large"
    assert replies.get(_key(1)) is None
    monkeypatch.setattr(store, "MAX_REPLIES", 2)
    replies.put(_key(1), _entry_reply(), wall_ms=1.0, model="m", digest=None)
    replies.put(_key(2), _entry_reply(), wall_ms=1.0, model="m", digest=None)
    assert replies.put(_key(3), _entry_reply(), wall_ms=1.0, model="m", digest=None) == "full"
    assert replies.put(_key(2), _entry_reply("Answer: 59"), wall_ms=1.0, model="m", digest=None) == "kept"
    assert replies.room(1) is False and replies.room(0) is True
    monkeypatch.setattr(store, "MAX_REPLIES", 100)
    size = replies.sizes()["bytes"]
    monkeypatch.setattr(store, "MAX_BYTES", size + 10)
    assert replies.put(_key(4), _entry_reply(), wall_ms=1.0, model="m", digest=None) == "full"
    assert replies.sizes()["replies"] == 2


def test_the_store_is_deleted_by_keys_or_whole(data):
    replies = ReplyStore(data)
    for n in range(4):
        replies.put(_key(n), _entry_reply(), wall_ms=1.0, model="m", digest=None)
    assert replies.delete([_key(0), _key(1), _key(9)]) == 2
    assert replies.get(_key(0)) is None and replies.get(_key(2)) is not None
    assert replies.sizes()["replies"] == 2
    replies.clear()
    assert replies.sizes()["replies"] == 0 and replies.get(_key(2)) is None
    assert not (data / "evaluation" / "replies").exists()


def test_a_key_that_is_not_a_sha256_is_refused(data):
    replies = ReplyStore(data)
    with pytest.raises(ValueError):
        replies.put("../x", _entry_reply(), wall_ms=1.0, model="m", digest=None)
    assert replies.get("../x") is None
