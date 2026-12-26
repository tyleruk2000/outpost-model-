"""The gateway's core, in process (lab-4gh.8 phase 1): request checks and the cache key,
the token bucket, the disk cache, the upstream call's outcomes against an in-process fake
Ollama, fallback, the overall limit and the request log. Clocks are fakes the tests move.

The real-socket tests (time limits, a burst on threads) are in ``test_gateway_sockets.py``.
"""

import copy
import hashlib
import json
import os
import shutil
import threading
from pathlib import Path

import httpx
import pytest

from modellab.agents.gateway import cache as cache_module
from modellab.agents.gateway import core, log as log_module, request, upstream
from modellab.agents.gateway.bucket import Buckets
from modellab.agents.gateway.cache import Cache
from modellab.agents.gateway.core import Gateway
from modellab.agents.gateway.log import Log
from modellab.agents.gateway.upstream import Attempt
from modellab.errors import LabError

EXAMPLE = json.loads((Path(core.__file__).parent / "fixtures" / "example.json").read_text(encoding="utf-8"))
FIRST = {"name": "qwen3:1.7b", "digest": "a" * 64}
FALLBACK = {"name": "qwen3:0.6b", "digest": "b" * 64}


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


@pytest.fixture
def data(tmp_path):
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


def raw(body) -> bytes:
    return json.dumps(body).encode()


def example(**changes):
    body = copy.deepcopy(EXAMPLE["body"])
    body.update(changes)
    return body


def refused_field(body_or_bytes):
    data_ = body_or_bytes if isinstance(body_or_bytes, bytes) else raw(body_or_bytes)
    with pytest.raises(LabError) as caught:
        request.check(data_)
    assert caught.value.code == "gateway_request" and caught.value.status == 422
    return caught.value.message


# ---- the example fixture ----


def test_the_example_is_the_designs_body_and_every_burst_question_differs():
    assert EXAMPLE["body"]["messages"][1]["content"].startswith("Greenhouse A has 48 tomato plants")
    assert EXAMPLE["check"] == {"number": 24} and EXAMPLE["route"] == {"first": "qwen3:1.7b", "fallback": "qwen3:0.6b"}
    request.check(raw(EXAMPLE["body"]))
    keys = {request.key(request.check(raw(b["body"])), FIRST["name"], FIRST["digest"]) for b in EXAMPLE["burst"]}
    assert len(keys) == len(EXAMPLE["burst"]) == 12
    assert [b["check"]["number"] for b in EXAMPLE["burst"]][:2] == [24.5, 25]


# ---- request checks ----


@pytest.mark.parametrize("field", ["tools", "format", "images", "keep_alive", "surprise"])
def test_every_field_the_gateway_does_not_accept_is_refused_by_name(field):
    assert field in refused_field(example(**{field: []}))


def test_stream_true_is_refused_and_false_or_absent_is_accepted():
    assert "stream" in refused_field(example(stream=True))
    assert "stream" in refused_field(example(stream="no"))
    request.check(raw(example(stream=False)))
    body = example()
    del body["stream"]
    request.check(raw(body))


def test_unknown_message_and_option_fields_are_refused():
    body = example()
    body["messages"][0]["images"] = []
    assert "messages[0].images" in refused_field(body)
    body = example()
    body["options"]["mirostat"] = 1
    assert "options.mirostat" in refused_field(body)


def test_the_body_size_bound_at_and_past_its_edge():
    # Padded with spaces after the object (valid JSON), since every field has a smaller bound.
    base = raw(example())
    padded = base + b" " * (request.MAX_BODY_BYTES - len(base))
    assert len(padded) == request.MAX_BODY_BYTES
    request.check(padded)
    assert "256 KiB" in refused_field(padded + b" ")


def test_malformed_bodies_are_refused():
    for bad in (b"[]", b"{", b'{"model": "a", "model": "b"}', b"\xff", b'{"model": NaN}'):
        refused_field(bad)


def test_message_count_and_length_at_and_past_their_edges():
    body = example(messages=[{"role": "user", "content": "x"}] * 32)
    request.check(raw(body))
    assert "messages" in refused_field(example(messages=[{"role": "user", "content": "x"}] * 33))
    assert "messages" in refused_field(example(messages=[]))
    request.check(raw(example(messages=[{"role": "user", "content": "é" * 8000}])))
    assert "8,000" in refused_field(example(messages=[{"role": "user", "content": "x" * 8001}]))
    assert "role" in refused_field(example(messages=[{"role": "tool", "content": "x"}]))
    assert "content" in refused_field(example(messages=[{"role": "user"}]))


def test_a_lone_surrogate_in_a_message_is_refused():
    assert "UTF-16" in refused_field(b'{"model":"m","messages":[{"role":"user","content":"\\ud800"}]}')


@pytest.mark.parametrize("name,good,bad", [
    ("num_ctx", [1024, 8192], [512, 2048.0, True, 16384]),
    ("num_predict", [1, 512], [0, 513, 1.5, True]),
    ("seed", [0, 2**31 - 1], [-1, 2**31, True, "1"]),
    ("temperature", [0, 2, 0.7], [-0.1, 2.01, True]),
    ("top_k", [1, 1000], [0, 1001]),
    ("top_p", [0, 1], [1.01, -0.01]),
    ("stop", [[], ["a"] * 4, ["x" * 64]], [["a"] * 5, [""], ["x" * 65], "a", [1]]),
])
def test_option_bounds_at_and_past_their_edges(name, good, bad):
    for value in good:
        request.check(raw(example(options={name: value})))
    for value in bad:
        assert f"options.{name}" in refused_field(example(options={name: value}))


def test_think_must_be_a_boolean():
    assert "think" in refused_field(example(think="yes"))


# ---- what makes two requests the same ----


def key_of(body, model=FIRST["name"], digest=FIRST["digest"]):
    return request.key(request.check(raw(body)), model, digest)


def test_key_order_and_whitespace_of_the_body_do_not_change_the_key():
    body = example()
    reordered = json.dumps(dict(reversed(list(body.items()))), indent=3).encode()
    assert request.key(request.check(reordered), FIRST["name"], FIRST["digest"]) == key_of(body)


def test_stream_and_the_caller_are_not_in_the_key():
    body = example()
    del body["stream"]
    assert key_of(body) == key_of(example(stream=False))


def test_one_space_one_option_the_model_or_the_digest_change_the_key():
    base = key_of(example())
    spaced = example()
    spaced["messages"][1]["content"] += " "
    assert key_of(spaced) != base
    assert key_of(example(options={**EXAMPLE["body"]["options"], "seed": 2})) != base
    assert key_of(example(), digest="c" * 64) != base
    assert key_of(example(), model=FALLBACK["name"]) != base
    assert key_of(example(think=True)) != base


def test_an_option_left_out_differs_from_one_given_and_an_int_from_a_float():
    plain = example()
    del plain["options"]
    assert key_of(plain) != key_of(example(options={}))
    assert key_of(example(options={"temperature": 1})) != key_of(example(options={"temperature": 1.0}))
    without = example()
    del without["think"]
    assert key_of(without) != key_of(example(think=False))


def test_the_canonical_form_is_sorted_compact_utf8_and_holds_no_stream():
    checked = request.check(raw(example(messages=[{"role": "user", "content": "café"}])))
    canonical = request.canonical(checked, "m:1", None)
    assert canonical == ('{"digest":null,"messages":[{"content":"café","role":"user"}],"model":"m:1",'
                         '"options":{"num_ctx":2048,"num_predict":64,"seed":1},"think":false}').encode()
    assert request.key(checked, "m:1", None) == hashlib.sha256(canonical).hexdigest()


def test_difference_names_each_field_that_differs():
    a = request.check(raw(example()))
    spaced = example(options={"num_ctx": 2048, "num_predict": 64})
    spaced["messages"][1]["content"] += " "
    b = request.check(raw(spaced))
    assert request.difference(request.canonical(a, "m:1", "d"), request.canonical(b, "m:1", "e")) == [
        "digest", "messages[1].content", "options.seed"]
    assert request.difference(request.canonical(a, "m:1", "d"), request.canonical(a, "m:1", "d")) == []


def test_the_body_sent_to_ollama_names_the_attempts_model_and_never_streams():
    checked = request.check(raw(example()))
    sent = json.loads(checked.body(FALLBACK["name"]))
    assert sent["model"] == FALLBACK["name"] and sent["stream"] is False
    assert sent["messages"] == EXAMPLE["body"]["messages"] and sent["options"] == EXAMPLE["body"]["options"]


# ---- the token bucket ----


def test_a_bucket_starts_full_refills_and_never_holds_more_than_its_capacity():
    clock = Clock(0.0)
    buckets = Buckets(clock)
    taken = [buckets.take("page", 3, 10) for _ in range(4)]
    assert [t.allowed for t in taken] == [True, True, True, False]
    assert [(t.before, t.after) for t in taken[:3]] == [(3, 2), (2, 1), (1, 0)]
    assert taken[3].retry_after == 10 and taken[3].reason == "empty"
    clock.now = 9.999
    refused = buckets.take("page", 3, 10)
    assert not refused.allowed and refused.retry_after == 1
    clock.now = 10.0
    assert buckets.take("page", 3, 10).allowed
    clock.now = 10_000.0
    assert buckets.take("page", 3, 10).before == 3


def test_retry_after_is_whole_seconds_rounded_up():
    clock = Clock(0.0)
    buckets = Buckets(clock)
    buckets.take("c", 1, 10)
    clock.now = 4.5
    assert buckets.take("c", 1, 10).retry_after == 6
    clock.now = 9.0
    assert buckets.take("c", 1, 10).retry_after == 1


def test_callers_have_their_own_buckets_and_a_seventeenth_is_refused_while_none_is_full():
    clock = Clock(0.0)
    buckets = Buckets(clock)
    for n in range(16):
        assert buckets.take(f"c{n}", 3, 10).allowed
    refused = buckets.take("c16", 3, 10)
    assert not refused.allowed and refused.reason == "callers" and refused.retry_after is None
    assert buckets.take("c0", 3, 10).allowed  # a kept caller still has its own permits
    clock.now = 30.0  # every bucket is full again, so each is the same as a new one
    assert buckets.take("c16", 3, 10).allowed
    assert set(buckets.levels(3, 10)) == {"c16"}


def test_reserved_callers_are_kept_outside_the_bound_and_never_count_towards_it():
    buckets = Buckets(Clock(0.0), reserved=("page", "burst"))
    for n in range(16):
        assert buckets.take(f"c{n}", 3, 10).allowed
    assert buckets.take("page", 3, 10).allowed and buckets.take("burst", 3, 10).allowed
    assert buckets.take("c16", 3, 10).reason == "callers"
    assert len(buckets.levels(3, 10)) == 18


def test_a_lower_capacity_caps_a_fuller_bucket():
    clock = Clock(0.0)
    buckets = Buckets(clock)
    buckets.take("c", 10, 10)
    assert buckets.take("c", 3, 10).before == 3


def test_buckets_are_in_memory_so_a_restart_starts_them_full(data):
    clock = Clock()
    first = Gateway(data, clock=clock, wall=Clock(1.8e9), upstream=Scripted())
    first.save_settings(settings())
    for _ in range(3):
        first.handle(raw(example()), "page", "page")
    assert first.handle(raw(example()), "page", "page").status == 429
    again = Gateway(data, clock=clock, wall=Clock(1.8e9), upstream=Scripted())
    assert again.handle(raw(example()), "page", "page").line["bucket"]["before"] == 3


# ---- the cache on disk ----


META = {"model": "m:1", "digest": "d", "request_sha256": "0" * 64}


def k(n: int) -> str:
    return f"{n:064x}"


def test_a_kept_reply_is_returned_exactly_until_its_time_to_live_ends(data):
    wall = Clock(100.0)
    cache = Cache(data, wall)
    assert cache.put(k(1), META, b'{"message":{"content":"24"}}', 600)
    wall.now = 699.999
    assert cache.get(k(1)) == b'{"message":{"content":"24"}}'
    wall.now = 700.0
    assert cache.get(k(1)) is None
    assert cache.entries() == [] and not (data / "agents/gateway/cache" / f"{k(1)}.json").exists()


def test_an_entry_is_expired_when_the_wall_clock_reads_before_it_was_made(data):
    # A clock set back (or one that was ahead when the entry was made) must not stretch an
    # entry's life past its time to live.
    wall = Clock(1_000_000.0)
    cache = Cache(data, wall)
    assert cache.put(k(1), META, b"reply", 600)
    wall.now -= 30 * 86400
    assert cache.get(k(1)) is None and cache.entries() == []


def test_a_reply_at_the_size_bound_is_kept_and_one_byte_more_is_not(data):
    cache = Cache(data, Clock())
    assert cache.put(k(1), META, b"x" * cache_module.MAX_REPLY_BYTES, 600)
    assert not cache.put(k(2), META, b"x" * (cache_module.MAX_REPLY_BYTES + 1), 600)
    assert [e["key"] for e in cache.entries()] == [k(1)]


def test_the_entry_bound_evicts_the_least_recently_used(data):
    wall = Clock()
    cache = Cache(data, wall)
    for n in range(cache_module.MAX_ENTRIES):
        cache.put(k(n), META, b"r%d" % n, 600)
    assert len(cache.entries()) == 64
    assert cache.get(k(0)) == b"r0"  # now the most recently used
    cache.put(k(64), META, b"r64", 600)
    keys = {e["key"] for e in cache.entries()}
    assert len(keys) == 64 and k(1) not in keys and k(0) in keys and k(64) in keys
    assert not (data / "agents/gateway/cache" / f"{k(1)}.json").exists()


def test_an_expired_entry_goes_before_a_live_one_when_full(data):
    wall = Clock()
    cache = Cache(data, wall)
    for n in range(64):
        cache.put(k(n), META, b"r", 600 if n != 30 else 60)
    wall.now += 61
    cache.put(k(64), META, b"r", 600)
    keys = {e["key"] for e in cache.entries()}
    assert k(30) not in keys and k(0) in keys and len(keys) == 64


def test_a_restart_reads_the_index_and_hits_are_counted(data):
    wall = Clock()
    Cache(data, wall).put(k(1), META, b"reply", 600)
    again = Cache(data, wall)
    assert again.get(k(1)) == b"reply"
    again.flush()  # a hit writes nothing itself (see the next test)
    entry = Cache(data, wall).entries()[0]
    assert entry["hits"] == 1 and entry["last_hit"] == wall.now and entry["size"] == 5


def test_a_hit_writes_nothing_and_its_count_reaches_the_index_with_the_next_change_or_flush(data, monkeypatch):
    wall = Clock()
    cache = Cache(data, wall)
    cache.put(k(1), META, b"one", 600)
    cache.put(k(2), META, b"two", 600)
    index = data / "agents/gateway/cache/index.json"
    before = index.read_bytes()
    writes = []
    real = cache_module.store.folder

    def watched(*args, **kwargs):
        opened = real(*args, **kwargs)
        write = opened.write
        opened.write = lambda name, *a, **kw: (writes.append(name), write(name, *a, **kw))[1]
        return opened
    monkeypatch.setattr(cache_module.store, "folder", watched)
    assert cache.get(k(1)) == b"one" and cache.get(k(1)) == b"one"
    assert writes == [] and index.read_bytes() == before
    assert [e["key"] for e in cache.entries()] == [k(1), k(2)] and cache.entries()[0]["hits"] == 2
    # A lab that stopped without flushing had kept every reply: only the counts are lost.
    assert [(e["key"], e["hits"]) for e in Cache(data, wall).entries()] == [(k(2), 0), (k(1), 0)]
    cache.put(k(3), META, b"three", 600)  # the next change writes the counts and order too
    assert [(e["key"], e["hits"]) for e in Cache(data, wall).entries()] == [(k(3), 0), (k(1), 2), (k(2), 0)]
    cache.get(k(2))
    writes.clear()
    cache.flush()
    assert writes == ["index.json"] and Cache(data, wall).entries()[0]["key"] == k(2)
    writes.clear()
    cache.flush()  # nothing unsaved: nothing written
    assert writes == []


def test_a_damaged_index_reads_as_empty_keeps_nothing_and_is_named_until_emptied(data):
    wall = Clock()
    Cache(data, wall).put(k(1), META, b"reply", 600)
    index = data / "agents/gateway/cache/index.json"
    index.write_text("{not json")
    cache = Cache(data, wall)
    assert cache.damage and cache.get(k(1)) is None and not cache.put(k(2), META, b"x", 600)
    assert index.read_text() == "{not json"  # left for the person to see
    cache.empty()
    assert cache.damage is None and cache.put(k(2), META, b"x", 600) and cache.get(k(2)) == b"x"


@pytest.mark.parametrize("index", [
    '{"v": 2, "entries": []}', '{"v": 1, "entries": [{"key": "x"}]}', "[]", '{"v": 1}',
])
def test_every_wrong_shape_of_index_is_damage(data, index):
    folder = data / "agents/gateway/cache"
    folder.mkdir(parents=True)
    (folder / "index.json").write_text(index)
    assert Cache(data, Clock()).damage


def test_an_index_that_is_a_link_is_damage_and_is_not_followed(data, tmp_path):
    folder = data / "agents/gateway/cache"
    folder.mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text('{"v": 1, "entries": []}')
    os.symlink(outside, folder / "index.json")
    assert Cache(data, Clock()).damage


def test_a_changed_or_missing_reply_file_is_a_miss_and_the_entry_is_dropped(data):
    wall = Clock()
    cache = Cache(data, wall)
    cache.put(k(1), META, b"reply", 600)
    cache.put(k(2), META, b"reply", 600)
    (data / "agents/gateway/cache" / f"{k(1)}.json").write_bytes(b"repla")  # same size, other bytes
    (data / "agents/gateway/cache" / f"{k(2)}.json").unlink()
    assert cache.get(k(1)) is None and cache.get(k(2)) is None
    assert cache.entries() == [] and len(cache.dropped) == 2
    assert Cache(data, wall).entries() == []


def test_a_half_written_reply_and_a_reply_no_index_names_are_removed_at_start(data):
    wall = Clock()
    Cache(data, wall).put(k(1), META, b"reply", 600)
    folder = data / "agents/gateway/cache"
    (folder / f"{k(2)}.json").write_bytes(b"orphan")  # a crash between the reply and the index
    (folder / f".{k(3)}.json.tmp").write_bytes(b"half")
    (folder / "notes.txt").write_text("the person's")
    Cache(data, wall)
    assert sorted(p.name for p in folder.iterdir()) == sorted([f"{k(1)}.json", "index.json", "notes.txt"])


def test_remove_and_empty(data):
    cache = Cache(data, Clock())
    cache.put(k(1), META, b"a", 600)
    cache.put(k(2), META, b"b", 600)
    assert cache.remove(k(1)) and not cache.remove(k(1))
    cache.empty()
    assert cache.entries() == [] and not (data / "agents/gateway/cache").exists()


# ---- the upstream call, against an in-process fake Ollama ----


@pytest.fixture
def local_only(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")


REPLY = {"model": "qwen3:1.7b", "message": {"role": "assistant", "content": "That is 24 litres a day."},
         "done": True, "done_reason": "stop", "prompt_eval_count": 61, "prompt_eval_cached_count": 0, "eval_count": 14,
         "total_duration": 1_790_000_000, "load_duration": 1_200_000, "prompt_eval_duration": 90_000_000,
         "eval_duration": 1_600_000_000}


def mock(status=200, content=None, error=None, seen=None):
    def handler(req):
        if seen is not None:
            seen.append(req)
        if error is not None:
            raise error
        return httpx.Response(status, content=content if content is not None else json.dumps(REPLY).encode())
    return httpx.MockTransport(handler)


def test_upstream_sends_the_exact_bytes_and_keeps_the_exact_reply(local_only):
    seen = []
    body = request.check(raw(example())).body("qwen3:1.7b")
    reply_bytes = json.dumps(REPLY, indent=1).encode()
    attempt = upstream.send(body, 5, mock(content=reply_bytes, seen=seen))
    assert attempt.ended == "ok" and attempt.status == 200 and attempt.reply["eval_count"] == 14
    assert seen[0].content == body and seen[0].url.path == "/api/chat" and attempt.response == reply_bytes


@pytest.mark.parametrize("status,content,ended", [
    (500, b'{"error":"boom"}', "server_error"),
    (503, b"", "server_error"),
    (404, b'{"error":"model \\"x\\" not found"}', "refused"),
    (200, b"not json", "bad_reply"),
    (200, b'{"error":"late"}', "bad_reply"),
])
def test_upstream_names_each_outcome(local_only, status, content, ended):
    assert upstream.send(b"{}", 5, mock(status, content)).ended == ended


def test_a_context_overflow_is_a_refusal_marked_as_such(local_only):
    text = "request (5000 tokens) exceeds the available context size (2048 tokens), try increasing it"
    attempt = upstream.send(b"{}", 5, mock(400, json.dumps({"error": text}).encode()))
    assert attempt.ended == "refused" and attempt.context_overflow


def test_a_refused_connection_is_not_answering_and_a_timeout_is_timed_out(local_only):
    assert upstream.send(b"{}", 5, mock(error=httpx.ConnectError("refused"))).ended == "not_answering"
    assert upstream.send(b"{}", 5, mock(error=httpx.ReadTimeout("slow"))).ended == "timed_out"


def test_a_reply_over_the_budget_is_too_large(local_only):
    attempt = upstream.send(b"{}", 5, mock(content=b" " * (upstream.MAX_REPLY_BYTES + 1)))
    assert attempt.ended == "too_large"


def test_upstream_refuses_before_sending_without_the_local_only_statement(monkeypatch):
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY", raising=False)
    seen = []
    with pytest.raises(LabError) as caught:
        upstream.send(b"{}", 5, mock(seen=seen))
    assert caught.value.code == "ollama_local_only" and seen == []


# ---- the gateway, with a scripted upstream ----


class Scripted:
    """Answers each attempt from a list of outcomes (repeating the last), advancing the clock."""

    def __init__(self, *outcomes, clock=None, seconds=0.5):
        self.outcomes = list(outcomes) or ["ok"]
        self.clock, self.seconds, self.calls = clock, seconds, []

    def __call__(self, body, seconds):
        self.calls.append((json.loads(body), seconds))
        outcome = self.outcomes[min(len(self.calls), len(self.outcomes)) - 1]
        spent = seconds if outcome == "timed_out" else self.seconds
        if self.clock is not None:
            self.clock.now += spent
        model = json.loads(body)["model"]
        if outcome == "ok":
            reply = dict(REPLY, model=model)
            return Attempt("ok", 200, body, json.dumps(reply).encode(), reply, spent * 1000)
        if outcome == "overflow":
            return Attempt("refused", 400, body, b'{"error":"..."}', None, spent * 1000, True)
        status = {"refused": 404, "server_error": 500}.get(outcome)
        return Attempt(outcome, status, body, b"", None, spent * 1000)


def settings(fallback=True, **changes):
    value = copy.deepcopy(core.DEFAULTS)
    value["route"] = {"first": dict(FIRST), "fallback": dict(FALLBACK) if fallback else None}
    for name, part in changes.items():
        value[name].update(part)
    return value


def gateway(data, *outcomes, fallback=True, lab=None, **changes):
    clock = Clock()
    scripted = Scripted(*outcomes, clock=clock)
    made = Gateway(data, lab, clock=clock, wall=Clock(1.8e9), upstream=scripted)
    made.save_settings(settings(fallback, **changes))
    return made, scripted, clock


def test_a_miss_then_a_hit_and_one_space_more_is_a_second_miss(data):
    gw, scripted, _ = gateway(data)
    first = gw.handle(raw(example()), "page", "page", check_rule={"number": 24})
    assert (first.status, first.line["outcome"], first.line["cache"]) == (200, "answered", "miss")
    assert first.line["check"] == {"rule": {"number": 24}, "passed": True}
    second = gw.handle(raw(example()), "page", "page")
    assert (second.status, second.line["outcome"], second.line["cache"]) == (200, "cached", "hit")
    assert second.body == first.body and len(scripted.calls) == 1
    assert second.headers["x-gateway-cache"] == "hit" and second.headers["x-gateway-model"] == FIRST["name"]
    spaced = example()
    spaced["messages"][1]["content"] += " "
    third = gw.handle(raw(spaced), "page", "page")
    assert third.line["cache"] == "miss" and len(scripted.calls) == 2


def test_a_hit_takes_a_permit_too(data):
    gw, scripted, _ = gateway(data)
    outcomes = [gw.handle(raw(example()), "page", "page").line["outcome"] for _ in range(4)]
    assert outcomes == ["answered", "cached", "cached", "limited"] and len(scripted.calls) == 1


def test_an_empty_bucket_refuses_at_once_with_retry_after_and_sends_nothing(data):
    gw, scripted, _ = gateway(data, limit={"capacity": 1, "refill_seconds": 30})
    gw.handle(raw(example()), "page", "page")
    refused = gw.handle(raw(example(think=True)), "page", "page")
    assert refused.status == 429 and refused.line["outcome"] == "limited" and refused.headers["Retry-After"] == "30"
    assert refused.line["retry_after"] == 30 and json.loads(refused.body)["error"]["code"] == "gateway_limited"
    assert len(scripted.calls) == 1 and refused.line["cache"] is None


def test_a_refused_request_takes_no_permit(data):
    gw, scripted, _ = gateway(data, limit={"capacity": 1, "refill_seconds": 60})
    bad = gw.handle(raw(example(tools=[])), "page", "page")
    assert bad.status == 422 and bad.line["outcome"] == "refused_request" and bad.line["bucket"] is None
    assert gw.handle(raw(example()), "page", "page").status == 200


def test_a_model_off_the_route_and_no_route_are_refused(data):
    gw, _, _ = gateway(data)
    off = gw.handle(raw(example(model="llama3:8b")), "page", "page")
    assert off.status == 422 and json.loads(off.body)["error"]["code"] == "gateway_model"
    other = data.parent / "other"
    other.mkdir()
    none = Gateway(other, upstream=Scripted()).handle(raw(example()), "page", "page")
    assert none.status == 409 and json.loads(none.body)["error"]["code"] == "gateway_no_route"


def test_a_bad_caller_name_is_refused(data):
    gw, _, _ = gateway(data)
    for name in ("", "-x", "a b", "x" * 65):
        answer = gw.handle(raw(example()), name, "front_door")
        assert answer.status == 422 and answer.line["caller"] is None
    assert gw.handle(raw(example()), "x" * 64, "front_door").status == 200


def test_cache_off_and_skip_neither_read_nor_write(data):
    gw, scripted, _ = gateway(data, limit={"capacity": 10, "refill_seconds": 1})
    assert gw.handle(raw(example()), "page", "page", cache_mode="skip").line["cache"] == "skip"
    assert gw.cache.entries() == []
    gw.handle(raw(example()), "page", "page")
    assert gw.handle(raw(example()), "page", "page", cache_mode="skip").line["outcome"] == "answered"
    off = settings(cache={"on": False})
    gw.save_settings(off)
    answer = gw.handle(raw(example()), "page", "page")
    assert answer.line["cache"] == "off" and answer.headers["x-gateway-cache"] == "off"
    assert len(scripted.calls) == 4 and len(gw.cache.entries()) == 1  # skip, miss, skip, off


# The design's fallback table, row by row.
@pytest.mark.parametrize("first,falls_back", [
    ("timed_out", True), ("not_answering", True), ("server_error", True),
    ("refused", False), ("overflow", False), ("ok", False), ("too_large", False), ("bad_reply", False),
])
def test_fallback_follows_the_designs_table(data, first, falls_back):
    gw, scripted, _ = gateway(data, first, "ok")
    answer = gw.handle(raw(example()), "page", "page")
    models = [c[0]["model"] for c in scripted.calls]
    assert models == ([FIRST["name"], FALLBACK["name"]] if falls_back else [FIRST["name"]])
    if falls_back:
        assert answer.line["outcome"] == "answered_by_fallback" and answer.headers["x-gateway-model"] == FALLBACK["name"]
        assert [a["ended"] for a in answer.line["attempts"]] == [first, "ok"]


def test_an_injected_failure_falls_back_without_sending_the_first_attempt(data):
    gw, scripted, _ = gateway(data)
    answer = gw.handle(raw(example()), "experiment", "experiment", overrides={"inject_failure": True})
    assert [c[0]["model"] for c in scripted.calls] == [FALLBACK["name"]]
    assert [a["ended"] for a in answer.line["attempts"]] == ["injected", "ok"]
    assert answer.line["attempts"][0]["request_bytes"] == 0


def test_a_fallback_reply_is_stored_under_the_fallbacks_key_never_the_firsts(data):
    gw, scripted, _ = gateway(data, "server_error", "ok")
    checked = request.check(raw(example()))
    gw.handle(raw(example()), "page", "page")
    keys = {e["key"] for e in gw.cache.entries()}
    assert keys == {request.key(checked, FALLBACK["name"], FALLBACK["digest"])}
    again = gw.handle(raw(example()), "page", "page")
    assert again.line["cache"] == "miss"  # the first model's key holds nothing


def test_naming_the_fallback_gives_one_attempt(data):
    gw, scripted, _ = gateway(data, "server_error")
    answer = gw.handle(raw(example(model=FALLBACK["name"])), "page", "page")
    assert [c[0]["model"] for c in scripted.calls] == [FALLBACK["name"]] and answer.line["outcome"] == "failed"


def test_each_attempt_gets_the_smaller_of_its_limit_and_what_is_left(data):
    gw, scripted, clock = gateway(data, "timed_out", "ok", limits={"attempt_seconds": 20, "overall_seconds": 30})
    answer = gw.handle(raw(example()), "page", "page")
    assert [c[1] for c in scripted.calls] == [20, 10]
    assert answer.line["outcome"] == "answered_by_fallback"


def test_the_overall_limit_stops_a_second_attempt_with_less_than_a_second_left(data):
    gw, scripted, clock = gateway(data, "timed_out", "ok", limits={"attempt_seconds": 5, "overall_seconds": 5})
    answer = gw.handle(raw(example()), "page", "page")
    assert len(scripted.calls) == 1 and answer.status == 504 and answer.line["outcome"] == "timed_out"


def test_exactly_one_second_left_still_allows_an_attempt(data):
    gw, scripted, clock = gateway(data, "timed_out", "ok", limits={"attempt_seconds": 5, "overall_seconds": 5})
    scripted.outcomes = ["not_answering", "ok"]
    scripted.seconds = 4.0
    answer = gw.handle(raw(example()), "page", "page")
    assert [c[1] for c in scripted.calls] == [5, 1] and answer.line["outcome"] == "answered_by_fallback"


def test_just_under_one_second_left_makes_no_further_attempt(data):
    gw, scripted, clock = gateway(data, "not_answering", "ok", limits={"attempt_seconds": 5, "overall_seconds": 5})
    scripted.seconds = 4.001
    answer = gw.handle(raw(example()), "page", "page")
    assert len(scripted.calls) == 1 and answer.status == 504 and answer.line["outcome"] == "timed_out"


def test_experiment_overrides_turn_off_the_fallback_and_set_the_limits(data):
    gw, scripted, _ = gateway(data, "timed_out")
    answer = gw.handle(raw(example()), "experiment", "experiment",
                       overrides={"attempt_seconds": 3, "fallback": False})
    assert [c[1] for c in scripted.calls] == [3] and answer.status == 504
    with pytest.raises(ValueError):
        gw.handle(raw(example()), "experiment", "experiment", overrides={"attempt_seconds": 181})


@pytest.mark.parametrize("outcomes,status,code", [
    (["refused"], 502, "gateway_refused"),
    (["overflow"], 422, "gateway_context_overflow"),
    (["not_answering", "not_answering"], 502, "gateway_not_answering"),
    (["timed_out", "timed_out"], 504, "gateway_timed_out"),
    (["server_error", "server_error"], 502, "gateway_server_error"),
])
def test_failures_are_answered_in_the_labs_error_shape(data, outcomes, status, code):
    gw, _, _ = gateway(data, *outcomes)
    answer = gw.handle(raw(example()), "page", "page")
    assert answer.status == status and json.loads(answer.body)["error"]["code"] == code
    assert answer.line["error"] == code and gw.cache.entries() == []


def test_the_local_only_refusal_is_answered_403_with_no_fallback(data, monkeypatch):
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY", raising=False)
    clock = Clock()
    gw = Gateway(data, clock=clock, wall=Clock(1.8e9), upstream=upstream.send)
    gw.save_settings(settings())
    answer = gw.handle(raw(example()), "page", "page")
    assert answer.status == 403 and json.loads(answer.body)["error"]["code"] == "ollama_local_only"
    assert [a["ended"] for a in answer.line["attempts"]] == ["refused_by_lab"]


def test_the_in_flight_bound_answers_503_once_eight_are_with_ollama(data):
    gw, scripted, _ = gateway(data, limit={"capacity": 10, "refill_seconds": 1})
    gw.in_flight = core.MAX_IN_FLIGHT - 1
    assert gw.handle(raw(example()), "a", "page").status == 200
    gw.in_flight = core.MAX_IN_FLIGHT
    full = gw.handle(raw(example(think=True)), "a", "page")
    assert full.status == 503 and full.line["outcome"] == "full"
    gw.in_flight = 0
    assert gw.handle(raw(example(think=True)), "a", "page").status == 200


def test_other_ollama_work_is_marked_while_an_agents_run_is_active(data):
    class Lab:
        def __init__(self, active):
            self.value = active

        def active(self):
            return self.value
    gw, _, _ = gateway(data, lab=Lab({"state": "running"}))
    assert gw.handle(raw(example()), "page", "page").line["other_ollama_work"] is True
    gw.lab.value = None
    assert gw.handle(raw(example(think=True)), "page", "page").line["other_ollama_work"] is False


def test_two_identical_requests_at_once_are_both_misses_and_both_go_to_the_model(data):
    gate = threading.Barrier(2)
    calls = []

    def slow(body, seconds):
        calls.append(body)
        gate.wait(timeout=5)  # both are with "Ollama" at once
        reply = dict(REPLY)
        return Attempt("ok", 200, body, json.dumps(reply).encode(), reply, 1.0)

    gw = Gateway(data, upstream=slow)
    gw.save_settings(settings())
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(gw.handle(raw(example()), "page", "page")))
               for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(calls) == 2 and sorted(a.line["cache"] for a in answers) == ["miss", "miss"]
    assert len(gw.cache.entries()) == 1


# ---- settings ----


def test_settings_start_at_the_designs_values_and_are_validated(data):
    gw = Gateway(data, upstream=Scripted())
    assert gw.settings == core.DEFAULTS and gw.settings["route"] is None
    for bad in (settings(limit={"capacity": 11}), settings(limit={"capacity": 0}), settings(limit={"refill_seconds": 3}),
                settings(cache={"ttl_seconds": 120}), settings(limits={"attempt_seconds": 60, "overall_seconds": 45}),
                settings(limit={"capacity": True}), {**settings(), "extra": 1}):
        with pytest.raises(LabError) as caught:
            gw.save_settings(bad)
        assert caught.value.code == "gateway_settings"
    same = settings()
    same["route"]["fallback"] = dict(FIRST)
    with pytest.raises(LabError):
        gw.save_settings(same)
    gw.save_settings(settings(limit={"capacity": 10}, limits={"attempt_seconds": 60, "overall_seconds": 180}))
    assert Gateway(data, upstream=Scripted()).settings["limit"]["capacity"] == 10


def test_settings_numbers_must_be_whole_numbers_and_v_the_number_1(data):
    gw = Gateway(data, upstream=Scripted())
    for bad in (settings(limit={"capacity": 3.0}), settings(limit={"refill_seconds": 10.0}),
                settings(cache={"ttl_seconds": 600.0}), settings(limits={"attempt_seconds": 20.0}),
                settings(limits={"overall_seconds": 45.0}), {**settings(), "v": True}, {**settings(), "v": 1.0}):
        with pytest.raises(LabError) as caught:
            gw.save_settings(bad)
        assert caught.value.code == "gateway_settings"


def test_damaged_settings_use_the_starting_values_and_say_so(data):
    folder = data / "agents/gateway"
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text('{"v": 1}')
    gw = Gateway(data, upstream=Scripted())
    assert gw.settings_damage and gw.settings == core.DEFAULTS


def test_nothing_contacts_ollama_but_a_request(data, local_only):
    seen = []
    transport = mock(seen=seen)
    gw = Gateway(data, upstream=lambda body, seconds: upstream.send(body, seconds, transport))
    gw.save_settings(settings())
    gw.cache.entries()
    gw.log.page()
    Gateway(data, upstream=lambda body, seconds: upstream.send(body, seconds, transport))
    assert seen == []
    gw.handle(raw(example()), "page", "page")
    assert len(seen) == 1


# ---- the request log ----


def test_a_line_holds_the_designs_fields_and_no_message_or_reply_text(data):
    gw, _, _ = gateway(data)
    answer = gw.handle(raw(example()), "page", "page", check_rule={"number": 24})
    text = (data / "agents/gateway/log.jsonl").read_text()
    line = json.loads(text)
    assert line == answer.line and line["id"] == "g-20270115-0001" and line["at"].endswith("Z")
    assert set(line) >= {"v", "id", "at", "caller", "source", "experiment", "key", "outcome", "status",
                         "model_asked", "model_answered", "bucket", "cache", "gateway_ms", "check_ms", "lookup_ms",
                         "attempts", "check", "other_ollama_work"}
    attempt = line["attempts"][0]
    assert attempt["usage"] == {"prompt_eval_count": 61, "prompt_eval_cached_count": 0, "eval_count": 14}
    assert attempt["timings_ns"]["total_duration"] == 1_790_000_000 and attempt["done_reason"] == "stop"
    for secret in ("Greenhouse", "community garden", "24 litres"):
        assert secret not in text
    request_bytes = (data / f"agents/gateway/bodies/{line['id']}-1-request.json").read_bytes()
    assert hashlib.sha256(request_bytes).hexdigest() == attempt["request_sha256"]
    assert gw.log.body(line["id"], 1, "response") == answer.body


def test_ids_count_on_per_day_across_a_restart(data):
    gw, _, _ = gateway(data)
    gw.handle(raw(example()), "page", "page")
    gw.handle(raw(example(tools=[])), "page", "page")
    again = Gateway(data, wall=Clock(1.8e9), upstream=Scripted())
    assert again.handle(raw(example()), "page", "page").line["id"] == "g-20270115-0003"


def line_for(n: int) -> dict:
    return {"v": 1, "id": f"g-20261226-{n:04d}", "outcome": "answered", "caller": "c" if n % 2 else "d"}


def test_the_log_holds_2000_lines_and_the_next_drops_the_oldest_500(data):
    log = Log(data)
    for n in range(1, log_module.MAX_LINES + 1):
        log.append(line_for(n))
    path = data / "agents/gateway/log.jsonl"
    assert len(path.read_bytes().splitlines()) == 2000
    log.append(line_for(2001))
    kept = [json.loads(x)["id"] for x in path.read_bytes().splitlines()]
    assert len(kept) == 1501 and kept[0] == "g-20261226-0501" and kept[-1] == "g-20261226-2001"
    assert [x["id"] for x in Log(data).lines()] == kept


def test_bodies_are_kept_for_the_newest_200_requests_only(data):
    log = Log(data)
    for n in range(1, log_module.KEEP_BODIES + 2):
        rid = f"g-20261226-{n:04d}"
        log.keep_bodies(rid, 1, b"q", b"r")
        log.append(line_for(n))
    assert log.body("g-20261226-0001", 1, "request") is None
    assert log.body("g-20261226-0002", 1, "request") == b"q"
    assert len(list((data / "agents/gateway/bodies").iterdir())) == 400


def test_a_temporary_body_file_a_crash_left_is_removed_at_start_only(data):
    log = Log(data)
    log.keep_bodies("g-20261226-0001", 1, b"q", b"r")
    stale = data / "agents/gateway/bodies/.g-20261226-0002-1-request.json.tmp"
    stale.write_bytes(b"half")
    log.append(line_for(1))
    assert stale.exists()  # another request may be writing it
    Log(data)
    assert not stale.exists() and log.body("g-20261226-0001", 1, "request") == b"q"


def test_a_half_written_line_is_skipped_counted_and_the_next_starts_afresh(data):
    log = Log(data)
    log.append(line_for(1))
    path = data / "agents/gateway/log.jsonl"
    with path.open("ab") as stream:
        stream.write(b'{"v": 1, "id": "g-2026')
    reread = Log(data)
    assert reread.damaged == 1 and [x["id"] for x in reread.lines()] == ["g-20261226-0001"]
    reread.append(line_for(2))
    assert [x["id"] for x in Log(data).lines()] == ["g-20261226-0001", "g-20261226-0002"]


def test_a_line_past_its_size_bound_is_refused(data):
    with pytest.raises(ValueError):
        Log(data).append({"v": 1, "id": "g-20261226-0001", "pad": "x" * log_module.MAX_LINE_BYTES})


def test_pages_newest_first_with_filters(data):
    log = Log(data)
    for n in range(1, 8):
        log.append(line_for(n))
    assert [x["id"][-1] for x in log.page(limit=3)] == ["7", "6", "5"]
    assert [x["id"][-1] for x in log.page(before="g-20261226-0005", limit=2)] == ["4", "3"]
    assert [x["id"][-1] for x in log.page(caller="d")] == ["6", "4", "2"]
    assert log.one("g-20261226-0003")["id"] == "g-20261226-0003" and log.one("g-20261226-0099") is None


def test_pages_follow_the_ids_when_lines_were_appended_out_of_order(data):
    # Two requests in flight at once take their ids as they arrive and append as they
    # finish, so the file's order need not be the ids' order; paging by ``before`` must
    # still show every line once.
    log = Log(data)
    for n in (2, 1, 4, 3, 5):
        log.append(line_for(n))
    first = log.page(limit=2)
    second = log.page(before=first[-1]["id"], limit=2)
    third = log.page(before=second[-1]["id"], limit=2)
    assert [x["id"][-1] for x in first + second + third] == ["5", "4", "3", "2", "1"]


def test_a_log_or_bodies_folder_that_is_not_plain_is_damage_not_a_crash(data):
    folder = data / "agents/gateway"
    (folder / "log.jsonl").mkdir(parents=True)
    (folder / "bodies").write_text("not a folder")
    log = Log(data)
    assert log.damage and log.lines() == []
    gw = Gateway(data, upstream=Scripted())
    assert gw.log.damage


def test_the_gateway_needs_no_locked_file():
    root = Path(__file__).resolve().parents[2]
    for hashes in root.glob("runtime/*/source-hashes.json"):
        assert "gateway" not in hashes.read_text(), hashes


# ---- phase 2: what the routes rely on ----


def test_a_request_is_answered_while_the_log_is_damaged_and_the_damage_is_named_until_reopened(data):
    folder = data / "agents/gateway"
    (folder / "log.jsonl").mkdir(parents=True)
    gw, scripted, _ = gateway(data)
    assert gw.damage()["log"] == "The gateway's request log is not a plain file."
    answer = gw.handle(raw(example()), "page", "page")
    assert answer.status == 200 and answer.line["outcome"] == "answered" and json.loads(answer.body)["message"]
    assert answer.headers["x-gateway-log"] == "not-kept"
    # A refusal is answered in the lab's shape too.
    refused = gw.handle(raw(example(tools=[])), "page", "page")
    assert refused.status == 422 and json.loads(refused.body)["error"]["code"] == "gateway_request"
    (folder / "log.jsonl").rmdir()
    gw.reopen()
    assert gw.damage()["log"] is None
    again = gw.handle(raw(example(think=True)), "page", "page")
    assert "x-gateway-log" not in again.headers and gw.log.one(again.line["id"]) == again.line


def test_a_log_write_that_fails_later_is_named_and_the_answer_still_goes_back(data, monkeypatch):
    gw, _, _ = gateway(data)

    def full(line):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(gw.log, "append", full)
    answer = gw.handle(raw(example()), "page", "page")
    assert answer.status == 200 and answer.headers["x-gateway-log"] == "not-kept"
    assert gw.damage()["log"].startswith("The gateway could not write its request log")


def test_kept_bytes_or_a_cache_entry_that_cannot_be_written_do_not_stop_the_answer(data, monkeypatch):
    gw, _, _ = gateway(data)

    def fail(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(gw.log, "keep_bodies", fail)
    monkeypatch.setattr(gw.cache, "put", fail)
    answer = gw.handle(raw(example()), "page", "page")
    assert answer.status == 200 and "x-gateway-log" not in answer.headers
    damage = gw.damage()
    assert damage["bodies"] and damage["cache"] and damage["log"] is None
    monkeypatch.setattr(gw.cache, "get", fail)
    assert gw.handle(raw(example()), "page", "page").status == 200


def test_busy_counts_every_request_being_handled_and_paused_answers_503_writing_nothing(data):
    entered, release = threading.Event(), threading.Event()

    def slow(body, seconds):
        entered.set()
        release.wait(5)
        return Attempt("ok", 200, body, json.dumps(REPLY).encode(), dict(REPLY), 1.0)

    gw = Gateway(data, upstream=slow)
    gw.save_settings(settings())
    assert gw.busy() == 0
    worker = threading.Thread(target=gw.handle, args=(raw(example()), "page", "page"))
    worker.start()
    assert entered.wait(5) and gw.busy() == 1
    with gw.paused():
        answer = gw.handle(raw(example(think=True)), "page", "page")
        assert answer.status == 503 and json.loads(answer.body)["error"]["code"] == "gateway_paused"
        assert answer.line == {} and gw.busy() == 1
        with pytest.raises(RuntimeError):
            gw.reopen()  # never while a request is being handled
    release.set()
    worker.join(5)
    assert gw.busy() == 0 and len(gw.log.lines()) == 1
    assert gw.handle(raw(example(think=True)), "page", "page").status == 200


def test_reopen_reads_the_files_again_and_can_start_every_bucket_full(data):
    gw, _, _ = gateway(data)
    gw.handle(raw(example()), "page", "page")
    for name in ("log.jsonl", "bodies", "cache"):
        target = data / "agents/gateway" / name
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    gw.reopen()
    assert gw.log.lines() == [] and gw.cache.entries() == [] and gw.buckets.levels(3, 10)["page"] < 3
    gw.reopen(forget_buckets=True)
    assert gw.buckets.levels(3, 10) == {}


def test_the_page_and_experiment_caller_names_are_kept_from_the_front_door(data):
    gw, scripted, _ = gateway(data)
    for name in core.RESERVED_CALLERS:
        answer = gw.handle(raw(example()), name, "front_door", origin="this computer")
        assert answer.status == 422 and answer.line["outcome"] == "refused_request" and answer.line["bucket"] is None
    assert scripted.calls == []
    assert gw.handle(raw(example()), "my-script", "front_door", origin="network").line["from"] == "network"
    assert gw.handle(raw(example()), "page", "page").line["from"] is None
    with pytest.raises(ValueError):
        gw.handle(raw(example()), "page", "page", origin="the moon")


def test_a_refusal_the_front_door_made_is_answered_and_logged(data):
    gw, scripted, _ = gateway(data)
    error = LabError("gateway_cache_header", "No.", "Use skip.", 422)
    answer = gw.handle(raw(example()), "my-script", "front_door", refused=error)
    assert answer.status == 422 and answer.line["error"] == "gateway_cache_header" and scripted.calls == []
    assert gw.log.one(answer.line["id"])["outcome"] == "refused_request"


def test_the_first_attempts_own_limit_leaves_the_fallback_its_ordinary_limit(data):
    gw, scripted, _ = gateway(data, "timed_out", "ok")
    answer = gw.handle(raw(example()), "experiment", "experiment", overrides={"first_attempt_seconds": 1})
    assert [c[1] for c in scripted.calls] == [1, 20] and answer.line["outcome"] == "answered_by_fallback"
    with pytest.raises(ValueError):
        gw.handle(raw(example()), "experiment", "experiment", overrides={"first_attempt_seconds": 0})


def test_an_experiment_may_take_no_permit(data):
    gw, _, _ = gateway(data, limit={"capacity": 1, "refill_seconds": 60})
    for _ in range(3):
        answer = gw.handle(raw(example()), "experiment", "experiment", overrides={"limit": False})
        assert answer.status == 200 and answer.line["bucket"] is None
    assert gw.buckets.levels(1, 60) == {}
    with pytest.raises(ValueError):
        gw.handle(raw(example()), "experiment", "experiment", overrides={"limit": "no"})


def test_a_finished_agents_batch_is_not_other_ollama_work(data):
    class Lab:
        def active(self):
            return {"state": "complete"}
    gw, _, _ = gateway(data, lab=Lab())
    assert gw.handle(raw(example()), "page", "page").line["other_ollama_work"] is False


def test_forget_starts_a_callers_bucket_full_again():
    buckets = Buckets(Clock())
    buckets.take("burst", 3, 10)
    buckets.take("burst", 3, 10)
    buckets.forget("burst")
    assert buckets.take("burst", 3, 10).before == 3
    buckets.forget("nobody")


def test_kept_bytes_are_bounded_in_bytes_too_and_the_oldest_request_goes_first(data, monkeypatch):
    monkeypatch.setattr(log_module, "MAX_BODIES_BYTES", 100)
    log = Log(data)
    log.keep_bodies("g-20261226-0001", 1, b"q" * 20, b"r" * 20)  # 40
    log.keep_bodies("g-20261226-0001", 2, b"q" * 10, b"r" * 10)  # 60 for the request
    log.keep_bodies("g-20261226-0002", 1, b"q" * 20, b"r" * 20)  # 100 in all: at the bound, all kept
    assert log.bodies_bytes() == (2, 100) and log.body("g-20261226-0001", 2, "request") == b"q" * 10
    log.keep_bodies("g-20261226-0003", 1, b"", b"x")  # one byte past: request 0001 goes, both attempts
    assert log.bodies_bytes() == (2, 41)
    assert log.body("g-20261226-0001", 1, "request") is None and log.body("g-20261226-0001", 2, "response") is None
    assert log.body("g-20261226-0002", 1, "response") == b"r" * 20
    assert sorted(p.name for p in (data / "agents/gateway/bodies").iterdir()) == [
        "g-20261226-0002-1-request.json", "g-20261226-0002-1-response.json",
        "g-20261226-0003-1-request.json", "g-20261226-0003-1-response.json"]
    # Counted again from the files at start, and the bound applied there too.
    monkeypatch.setattr(log_module, "MAX_BODIES_BYTES", 40)
    assert Log(data).bodies_bytes() == (1, 1)
