"""The gateway's routes (lab-4gh.8 phase 2): the front door, settings, the log, the cache,
the four experiments, the deletion kind, the data reset, Storage and who can reach them.

Ollama is a fake in process (``httpx.MockTransport``) behind the gateway's real upstream
call; a "slow" attempt is the fake raising httpx's read timeout, which the upstream call
reports as timed out (the real sockets' time limits are ``test_gateway_sockets.py``'s).
"""

import copy
import json
import os
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from modellab.agents.gateway import core, experiments, log as log_module, upstream
from modellab.app import create_app
from conftest import running_lab

EXAMPLE = experiments.EXAMPLE
FIRST = {"name": "qwen3:1.7b", "digest": "a" * 64}
FALLBACK = {"name": "qwen3:0.6b", "digest": "b" * 64}


def reply_for(body: dict) -> dict:
    return {"model": body["model"], "created_at": "2026-12-26T09:00:00Z",
            "message": {"role": "assistant", "content": "That is 24 litres a day."}, "done": True,
            "done_reason": "stop", "prompt_eval_count": 61, "prompt_eval_cached_count": 0, "eval_count": 14,
            "total_duration": 1_790_000_000, "load_duration": 1_200_000, "prompt_eval_duration": 90_000_000,
            "eval_duration": 1_600_000_000}


class FakeOllama:
    """Answers /api/chat from ``script(body)`` (a reply dict, raw bytes, or an exception to
    raise) and keeps every request body, so a test can count what reached the model."""

    def __init__(self):
        self.seen: list[dict] = []
        self.script = reply_for
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        with self._lock:
            self.seen.append(body)
        out = self.script(body)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, tuple):
            return httpx.Response(out[0], content=out[1])
        return httpx.Response(200, content=out if isinstance(out, bytes) else json.dumps(out).encode())


@pytest.fixture
def lab(tmp_path):
    """A lab whose client is this computer: the gateway answers nothing else."""
    with running_lab(tmp_path / "data", peer="127.0.0.1") as app:
        yield app


@pytest.fixture
def gw(lab, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")
    fake = FakeOllama()
    transport = httpx.MockTransport(fake)
    lab.app.state.gateway.upstream = lambda body, seconds: upstream.send(body, seconds, transport)
    return lab, fake


def settings(fallback=True, **changes):
    value = copy.deepcopy(core.DEFAULTS)
    value["route"] = {"first": dict(FIRST), "fallback": dict(FALLBACK) if fallback else None}
    for name, part in changes.items():
        value[name].update(part)
    return value


def routed(lab, fallback=True, **changes):
    response = lab.client.put("/api/gateway/settings", json=settings(fallback, **changes))
    assert response.status_code == 200, response.text
    return response.json()


def body(**changes):
    value = copy.deepcopy(EXAMPLE["body"])
    value.update(changes)
    return value


def send(lab, value=None, *, raw=None, caller=None, page=False, cache=None, client=None):
    headers = {"content-type": "application/json"}
    if caller is not None:
        headers["x-gateway-caller"] = caller
    if page:
        headers["x-modellab-page"] = "1"
    if cache is not None:
        headers["x-gateway-cache"] = cache
    content = raw if raw is not None else json.dumps(value if value is not None else body()).encode()
    return (client or lab.client).post("/api/gateway/chat", content=content, headers=headers)


def error(response) -> dict:
    return response.json()["error"]


def wait_for(lab, experiment_id, seconds=20):
    for _ in range(int(seconds / 0.02)):
        record = lab.client.get(f"/api/gateway/experiments/{experiment_id}").json()
        if record["state"] not in ("running", "stopping"):
            return record
        time.sleep(0.02)
    raise AssertionError("the experiment did not finish")


def start(lab, **request):
    response = lab.client.post("/api/gateway/experiments", json=request)
    assert response.status_code == 202, response.text
    return wait_for(lab, response.json()["id"])


# ---- reading the gateway sends nothing ----


def test_the_overview_of_a_fresh_lab_whole(gw):
    lab, fake = gw
    reply = lab.client.get("/api/gateway")
    assert reply.status_code == 200
    assert reply.json() == {
        "settings": core.DEFAULTS,
        "choices": {"capacity": list(range(1, 11)), "refill_seconds": [1, 2, 5, 10, 30, 60],
                    "ttl_seconds": [60, 600, 3600, 86400], "attempt_seconds": [2, 5, 10, 20, 60],
                    "overall_seconds": [5, 10, 30, 45, 90, 180]},
        "damage": {"settings": None, "log": None, "log_unreadable_lines": 0, "bodies": None, "cache": None,
                   "cache_dropped": []},
        "buckets": [], "in_flight": 0, "busy": 0, "experiment": None,
        "log": {"lines": 0, "unreadable_lines": 0}, "cache": {"entries": 0},
        "storage": {"bytes": 0, "kept_bodies": {"requests": 0, "bytes": 0}},
        "limits": {"body_bytes": 262144, "messages": 32, "content_characters": 8000,
                   "context_choices": [1024, 2048, 4096, 8192], "num_predict": 512, "callers": 16, "in_flight": 8,
                   "min_attempt_seconds": 1, "reply_bytes": 2097152, "cache_entries": 64, "cache_reply_bytes": 262144,
                   "log_lines": 2000, "log_drop": 500, "kept_bodies": 200, "kept_bodies_bytes": 67108864,
                   "burst_sizes": [4, 8, 12], "experiments_kept": 50},
        "front_door": {"path": "/api/gateway/chat", "caller_header": "x-gateway-caller",
                       "cache_header": "x-gateway-cache", "reserved_callers": ["page", "experiment", "burst"],
                       "reply_headers": ["x-gateway-request", "x-gateway-cache", "x-gateway-model",
                                         "x-gateway-attempts", "x-gateway-ms", "x-gateway-log", "Retry-After"]},
        "outcomes": ["answered", "answered_by_fallback", "cached", "limited", "timed_out", "failed",
                     "refused_request", "full"],
        "example": {"body": EXAMPLE["body"], "check": EXAMPLE["check"]},
    }
    assert fake.seen == []


def test_no_get_and_no_settings_save_contacts_ollama(gw):
    lab, fake = gw
    routed(lab)
    send(lab)
    fake.seen.clear()
    request_id = lab.client.get("/api/gateway/requests").json()["requests"][0]["id"]
    for path in ("/api/gateway", "/api/gateway/requests", f"/api/gateway/requests/{request_id}",
                 f"/api/gateway/requests/{request_id}/attempts/1/request", "/api/gateway/cache",
                 "/api/gateway/experiments", "/api/deletions/agent-gateway", "/api/deletions/agent-gateway/records"):
        assert lab.client.get(path).status_code == 200, path
    routed(lab, cache={"on": False, "ttl_seconds": 60})
    assert fake.seen == []


# ---- settings ----


def test_settings_are_saved_whole_and_refused_in_the_labs_shape(gw):
    lab, _ = gw
    assert routed(lab) == {"settings": settings()}
    assert lab.client.get("/api/gateway").json()["settings"] == settings()
    bad = lab.client.put("/api/gateway/settings", json=settings(limit={"capacity": 11}))
    assert bad.status_code == 422 and error(bad)["code"] == "gateway_settings"
    assert lab.client.put("/api/gateway/settings", json=[1]).status_code == 422
    assert lab.client.get("/api/gateway").json()["settings"] == settings()


# ---- the front door ----


def test_a_miss_a_hit_and_one_space_more_whole_replies(gw):
    lab, fake = gw
    routed(lab)
    miss = send(lab, caller="my-script")
    assert miss.status_code == 200 and miss.json() == reply_for(dict(body(), model=FIRST["name"]))
    assert {k: v for k, v in miss.headers.items() if k.startswith("x-gateway")} == {
        "x-gateway-request": "g-" + miss.headers["x-gateway-request"][2:], "x-gateway-cache": "miss",
        "x-gateway-model": "qwen3:1.7b", "x-gateway-attempts": "1", "x-gateway-ms": miss.headers["x-gateway-ms"]}
    assert float(miss.headers["x-gateway-ms"]) >= 0 and miss.headers["content-type"] == "application/json"
    assert fake.seen == [{"model": "qwen3:1.7b", "messages": body()["messages"], "stream": False, "think": False,
                          "options": body()["options"]}]
    hit = send(lab, caller="my-script")
    assert hit.status_code == 200 and hit.content == miss.content and hit.headers["x-gateway-cache"] == "hit"
    assert hit.headers["x-gateway-attempts"] == "0" and len(fake.seen) == 1
    spaced = body()
    spaced["messages"][1]["content"] += " "
    assert send(lab, spaced, caller="my-script").headers["x-gateway-cache"] == "miss" and len(fake.seen) == 2
    line = lab.client.get(f"/api/gateway/requests/{miss.headers['x-gateway-request']}").json()["request"]
    assert (line["caller"], line["source"], line["from"], line["outcome"]) == ("my-script", "front_door", "this computer",
                                                                                 "answered")


def test_the_worked_examples_question_is_checked_with_its_rule_and_no_other_request_is(gw):
    """The page's three sends (the example, the same again, one space added) and the same
    question from a program are checked with the example's rule, as the experiments are;
    another question has no rule, so its line's check stays empty."""
    lab, fake = gw
    routed(lab, limit={"capacity": 10})
    spaced = body()
    spaced["messages"][1]["content"] += " "
    edited = body()
    edited["messages"][1]["content"] = "How many litres do 10 plants need?"
    reseeded = body(options={"num_ctx": 2048, "num_predict": 32, "seed": 7})
    sent = [send(lab, page=True), send(lab, page=True), send(lab, spaced, page=True),
            send(lab, reseeded, caller="my-script"), send(lab, edited, caller="my-script")]
    lines = [lab.client.get(f"/api/gateway/requests/{r.headers['x-gateway-request']}").json()["request"] for r in sent]
    passed = {"rule": {"number": 24}, "passed": True}
    assert [line["cache"] for line in lines] == ["miss", "hit", "miss", "miss", "miss"]
    assert [line["check"] for line in lines] == [passed, passed, passed, passed, None]
    fake.script = lambda b: dict(reply_for(b), message={"role": "assistant", "content": "About 20 litres."})
    wrong = send(lab, body(options={"num_ctx": 2048, "num_predict": 64, "seed": 2}), caller="my-script")
    line = lab.client.get(f"/api/gateway/requests/{wrong.headers['x-gateway-request']}").json()["request"]
    assert line["check"] == {"rule": {"number": 24}, "passed": False}
    # Not a body the gateway accepts: refused before any check, and nothing is checked.
    refused = send(lab, raw=b"[1]", caller="my-script")
    assert refused.status_code == 422
    assert lab.client.get(f"/api/gateway/requests/{refused.headers['x-gateway-request']}").json()["request"]["check"] is None


def test_a_deeply_nested_body_is_refused_and_logged_not_a_server_error(gw):
    """Looking for the worked example reads the body before the gateway's own check; JSON
    nested past Python's recursion limit must reach that check (422, a logged line), not
    end the request with a server error."""
    lab, fake = gw
    routed(lab, limit={"capacity": 10})
    sent = send(lab, raw=b"[" * 200_000, caller="my-script")
    assert sent.status_code == 422
    line = lab.client.get(f"/api/gateway/requests/{sent.headers['x-gateway-request']}").json()["request"]
    assert (line["outcome"], line["check"]) == ("refused_request", None)
    assert fake.seen == []


def test_the_fourth_request_from_one_caller_is_limited_with_retry_after(gw):
    lab, fake = gw
    routed(lab)
    unthinking = body()
    del unthinking["think"]
    statuses = [send(lab, b, caller="loop").status_code for b in (body(think=True), body(), unthinking)]
    assert statuses == [200, 200, 200]
    limited = send(lab, caller="loop")
    assert limited.status_code == 429 and limited.headers["Retry-After"] == "10"
    assert limited.json() == {"error": {"code": "gateway_limited",
                                        "message": "This caller has no permit left; the next comes in 10 s.",
                                        "hint": "Wait for the time in Retry-After and send again."}}
    assert limited.headers["x-gateway-cache"] == "off" and limited.headers["x-gateway-attempts"] == "0"
    # Another caller has its own bucket.
    assert send(lab, caller="other").status_code == 200


def test_who_the_caller_is_for_the_page_and_a_program(gw):
    """Every line is from this computer now: another computer is refused before the door
    (test_gateway_local_only.py), so `from` reads "network" only on lines kept from before."""
    lab, _ = gw
    routed(lab)
    page = send(lab, page=True, caller="ignored")
    anonymous = send(lab, body(think=True))
    named = send(lab, body(options={"num_ctx": 4096}), caller="my-script")
    assert named.status_code == 200
    lines = {x["id"]: x for x in lab.client.get("/api/gateway/requests").json()["requests"]}
    assert [(lines[r.headers["x-gateway-request"]]["caller"], lines[r.headers["x-gateway-request"]]["source"],
             lines[r.headers["x-gateway-request"]]["from"]) for r in (page, anonymous, named)] == [
        ("page", "page", "this computer"), ("anonymous", "front_door", "this computer"), ("my-script", "front_door", "this computer")]
    for name in ("page", "experiment", "burst"):
        refused = send(lab, caller=name)
        assert refused.status_code == 422 and error(refused)["code"] == "gateway_caller"
    bad = send(lab, caller="no spaces")
    assert bad.status_code == 422 and error(bad)["code"] == "gateway_caller"


def test_sixteen_drained_program_callers_leave_the_page_and_the_burst_their_buckets(gw):
    # A program that invents a name per request fills every kept bucket; the page's and the
    # experiments' own buckets are outside that bound, so neither is refused for "callers".
    lab, _ = gw
    routed(lab, limit={"capacity": 1, "refill_seconds": 60})
    for n in range(16):
        assert send(lab, caller=f"rotating-{n}", cache="skip").status_code == 200
    assert error(send(lab, caller="rotating-16"))["code"] == "gateway_callers"
    assert send(lab, page=True).status_code == 200
    burst = start(lab, kind="burst", size=4)
    assert (burst["summary"]["admitted"], burst["summary"]["limited"]) == (1, 3)
    assert {r["error"] for r in burst["summary"]["rows"]} == {None, "gateway_limited"}


def test_the_front_door_takes_json_only_so_a_form_on_another_site_cannot_post_to_it(gw):
    # A cross-site form can send text/plain without asking the browser first; a browser too
    # old to mark the request (no Origin, no Sec-Fetch-Site) would let it through the host
    # checks. JSON needs a preflight, which carries the other site's Origin and is refused,
    # as for every other model-calling route (their bodies are read as JSON only).
    lab, fake = gw
    routed(lab)
    form = '{"model":"qwen3:1.7b","messages":[{"role":"user","content":"x' + "=" + '"}]}'
    for content_type in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", None):
        headers = {"x-gateway-caller": "c"} | ({"content-type": content_type} if content_type else {})
        refused = lab.client.post("/api/gateway/chat", content=form.encode(), headers=headers)
        assert refused.status_code == 415 and error(refused)["code"] == "gateway_content_type", content_type
        assert refused.headers["x-gateway-attempts"] == "0"
    assert fake.seen == []
    line = lab.client.get(f"/api/gateway/requests/{refused.headers['x-gateway-request']}").json()["request"]
    assert (line["outcome"], line["bucket"]) == ("refused_request", None)
    ok = lab.client.post("/api/gateway/chat", content=json.dumps(body()).encode(),
                         headers={"x-gateway-caller": "c", "content-type": "Application/JSON; charset=utf-8"})
    assert ok.status_code == 200


@pytest.mark.parametrize("name", ["qwen3\n:1.7b", "qwen3\r\nx-evil: 1", "模型", "qwen3 1.7b", ""])
def test_a_model_name_that_cannot_go_in_a_reply_header_is_refused_in_the_settings(gw, name):
    lab, _ = gw
    value = settings()
    value["route"]["first"]["name"] = name
    refused = lab.client.put("/api/gateway/settings", json=value)
    assert refused.status_code == 422 and error(refused)["code"] == "gateway_settings"


def test_the_cache_and_settings_cannot_change_while_the_records_are_being_deleted(gw):
    lab, _ = gw
    routed(lab)
    send(lab, caller="c")
    key = lab.client.get("/api/gateway/cache").json()["entries"][0]["key"]
    with lab.app.state.gateway.paused():
        for response in (lab.client.delete("/api/gateway/cache"), lab.client.delete(f"/api/gateway/cache/{key}"),
                         lab.client.put("/api/gateway/settings", json=settings(fallback=False))):
            assert response.status_code == 409 and error(response)["code"] == "gateway_paused"
    assert [e["key"] for e in lab.client.get("/api/gateway/cache").json()["entries"]] == [key]
    assert lab.client.get("/api/gateway").json()["settings"] == settings()


def test_the_cache_header_skip_and_any_other_value(gw):
    lab, fake = gw
    routed(lab)
    send(lab, caller="c")
    skipped = send(lab, caller="c", cache="skip")
    assert skipped.status_code == 200 and skipped.headers["x-gateway-cache"] == "skip" and len(fake.seen) == 2
    other = send(lab, caller="c", cache="refresh")
    assert other.status_code == 422 and error(other)["code"] == "gateway_cache_header" and len(fake.seen) == 2
    line = lab.client.get(f"/api/gateway/requests/{other.headers['x-gateway-request']}").json()["request"]
    assert line["outcome"] == "refused_request" and line["bucket"] is None


def test_the_body_bound_at_and_past_its_edge_and_a_much_larger_body(gw):
    lab, fake = gw
    routed(lab)
    base = json.dumps(body()).encode()
    at_edge = base + b" " * (262144 - len(base))
    assert send(lab, raw=at_edge, caller="c").status_code == 200
    past = send(lab, raw=at_edge + b" ", caller="c")
    assert past.status_code == 422 and "256 KiB" in error(past)["message"]
    huge = send(lab, raw=b" " * (8 * 1024 * 1024), caller="c")
    assert huge.status_code == 422 and len(fake.seen) == 1


def test_refusals_in_the_labs_shape_with_the_gateways_headers(gw):
    lab, fake = gw
    no_route = send(lab, caller="c")
    assert no_route.status_code == 409 and error(no_route)["code"] == "gateway_no_route"
    assert no_route.headers["x-gateway-request"].startswith("g-")
    routed(lab)
    tools = send(lab, body(tools=[]), caller="c")
    assert tools.status_code == 422 and "tools" in error(tools)["message"]
    other_model = send(lab, body(model="llama3"), caller="c")
    assert other_model.status_code == 422 and error(other_model)["code"] == "gateway_model"
    assert fake.seen == []


def test_failures_from_ollama_and_the_fallback_through_the_front_door(gw):
    lab, fake = gw
    routed(lab)
    fake.script = lambda b: httpx.ReadTimeout("slow") if b["model"] == FIRST["name"] else reply_for(b)
    answer = send(lab, caller="c")
    assert answer.status_code == 200 and answer.headers["x-gateway-model"] == "qwen3:0.6b"
    assert answer.headers["x-gateway-attempts"] == "2"
    fake.script = lambda b: (500, b'{"error":"boom"}')
    failed = send(lab, body(think=True), caller="c")
    assert failed.status_code == 502 and error(failed)["code"] == "gateway_server_error"


def test_the_local_only_refusal_is_403_through_the_front_door(gw, monkeypatch):
    lab, fake = gw
    routed(lab)
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    refused = send(lab, caller="c")
    assert refused.status_code == 403 and error(refused)["code"] == "ollama_local_only" and fake.seen == []


def test_a_damaged_log_is_named_on_the_overview_and_every_request_is_still_answered(gw):
    lab, _ = gw
    routed(lab)
    lab.app.state.gateway.log.damage = "The gateway's request log is not a plain file."
    (lab.data_dir / "agents/gateway/log.jsonl").mkdir()
    answer = send(lab, caller="c")
    assert answer.status_code == 200 and answer.headers["x-gateway-log"] == "not-kept"
    overview = lab.client.get("/api/gateway").json()
    assert overview["damage"]["log"] == "The gateway's request log is not a plain file."
    assert lab.client.get("/api/gateway/requests").json()["damage"] == overview["damage"]["log"]


# ---- the log ----


def test_log_pages_details_and_exact_bytes(gw):
    lab, _ = gw
    routed(lab, limit={"capacity": 10, "refill_seconds": 1})
    ids = [send(lab, body(options={"num_ctx": 2048, "num_predict": n}), caller="c").headers["x-gateway-request"]
           for n in range(1, 6)]
    send(lab, body(tools=[]), caller="d")
    first = lab.client.get("/api/gateway/requests", params={"limit": 2, "caller": "c"}).json()
    assert [x["id"] for x in first["requests"]] == ids[:-3:-1] and first["next"] == ids[3]
    assert first["unreadable_lines"] == 0 and first["damage"] is None
    rest = lab.client.get("/api/gateway/requests", params={"limit": 3, "caller": "c", "before": first["next"]}).json()
    assert [x["id"] for x in rest["requests"]] == ids[2::-1] and rest["next"] is None
    refused = lab.client.get("/api/gateway/requests", params={"outcome": "refused_request"}).json()["requests"]
    assert [x["caller"] for x in refused] == ["d"]
    for bad in ({"limit": 0}, {"limit": 201}, {"before": "nope"}, {"outcome": "lost"}, {"caller": "a b"}):
        response = lab.client.get("/api/gateway/requests", params=bad)
        assert response.status_code == 422 and error(response)["code"] == "invalid_request", bad
    assert lab.client.get("/api/gateway/requests", params={"limit": 200}).status_code == 200
    one = lab.client.get(f"/api/gateway/requests/{ids[0]}").json()
    assert one["kept"] == {"1": {"request": True, "response": True}} and one["request"]["id"] == ids[0]
    sent = lab.client.get(f"/api/gateway/requests/{ids[0]}/attempts/1/request")
    assert sent.status_code == 200 and json.loads(sent.content)["options"] == {"num_ctx": 2048, "num_predict": 1}
    assert lab.client.get(f"/api/gateway/requests/{ids[0]}/attempts/2/request").status_code == 404
    assert lab.client.get(f"/api/gateway/requests/{ids[0]}/attempts/1/body").status_code == 422
    missing = lab.client.get("/api/gateway/requests/g-20991231-0001")
    assert missing.status_code == 404 and error(missing)["code"] == "gateway_not_found"


# ---- the cache ----


def test_cache_entries_removing_one_and_emptying(gw):
    lab, _ = gw
    routed(lab)
    send(lab, caller="c")
    entries = lab.client.get("/api/gateway/cache").json()
    assert set(entries) == {"entries", "damage", "dropped", "limits"}
    assert entries["limits"] == {"entries": 64, "reply_bytes": 262144} and entries["damage"] is None
    [entry] = entries["entries"]
    assert entry["model"] == "qwen3:1.7b" and entry["routed"] is True and entry["expired"] is False
    assert set(entry) == {"key", "model", "digest", "request_sha256", "reply_sha256", "size", "created", "expires",
                          "hits", "last_hit", "expired", "routed"}
    # A new digest for the first model: the entry stays, no longer routed.
    changed = settings()
    changed["route"]["first"]["digest"] = "c" * 64
    lab.client.put("/api/gateway/settings", json=changed)
    assert lab.client.get("/api/gateway/cache").json()["entries"][0]["routed"] is False
    assert lab.client.delete(f"/api/gateway/cache/{'0' * 64}").status_code == 404
    assert lab.client.delete("/api/gateway/cache/not-a-key").status_code == 404
    assert lab.client.delete(f"/api/gateway/cache/{entry['key']}").json() == {"removed": entry["key"]}
    send(lab, body(think=True), caller="c")
    assert lab.client.delete("/api/gateway/cache").json() == {"entries": []}
    assert lab.client.get("/api/gateway/cache").json()["entries"] == []


# ---- experiments ----


def test_the_cache_experiment_one_miss_then_four_hits_whole_summary(gw):
    lab, fake = gw
    routed(lab)
    send(lab, page=True)  # the example is already kept: the experiment removes it first
    fake.seen.clear()
    record = start(lab, kind="cache")
    assert record["state"] == "complete" and record["removed_first"] is True and record["error"] is None
    assert [s["role"] for s in record["steps"]] == ["miss", "hit", "hit", "hit", "hit"] and len(fake.seen) == 1
    summary = record["summary"]
    assert [r["outcome"] for r in summary["rows"]] == ["answered", "cached", "cached", "cached", "cached"]
    assert all(r["bucket"] is None for r in summary["rows"])  # it takes no permit
    assert all(r["check"] == {"rule": {"number": 24}, "passed": True} for r in summary["rows"])
    assert len(summary["hit_ms"]) == 4 and summary["hit_median_ms"] is None  # fewer than 5 values
    assert summary["estimated_not_spent"] == {
        "label": "estimated: assumes each hit would have cost what the miss did", "hits": 4,
        "prompt_eval_count": 244, "eval_count": 56, "total_duration": 4 * 1_790_000_000}
    assert summary["spent"] == {"prompt_eval_count": 61, "eval_count": 14, "total_duration": 1_790_000_000, "attempts": 1}
    lines = [lab.client.get(f"/api/gateway/requests/{s['request']}").json()["request"] for s in record["steps"]]
    assert {(x["caller"], x["source"], x["experiment"]) for x in lines} == {("experiment", "experiment", record["id"])}


def test_a_burst_of_8_admits_the_buckets_3_and_refuses_5_with_retry_after(gw):
    lab, fake = gw
    routed(lab)
    names = []
    real = fake.script

    def note(b):
        names.append(threading.current_thread().name)
        return real(b)
    fake.script = note
    record = start(lab, kind="burst", size=8)
    summary = record["summary"]
    assert record["state"] == "complete" and summary["size"] == 8
    assert summary["admitted"] == 3 and summary["limited"] == 5 and summary["outcomes"] == {"answered": 3, "limited": 5}
    assert len(fake.seen) == 3 and all(n.startswith("agents-gateway-burst-") for n in names)
    assert all(r["cache"] == "skip" for r in summary["rows"] if r["outcome"] == "answered")
    # Released together, the 5 refused find the bucket empty: the next permit is a whole refill away.
    assert [r["retry_after"] for r in summary["rows"] if r["outcome"] == "limited"] == [10] * 5
    assert sorted(r["k"] for r in summary["rows"]) == list(range(1, 9))
    offsets = [r["offset_ms"] for r in summary["rows"]]
    assert offsets == sorted(offsets) and offsets[0] == 0
    assert summary["parallel"]["span_ms"] is not None and summary["parallel"]["attempt_ms_added"] > 0
    # Each burst starts with a full bucket, whatever the last left.
    assert start(lab, kind="burst", size=4)["summary"]["admitted"] == 3


@pytest.mark.parametrize("size,admitted", [(4, 3), (12, 10)])
def test_burst_sizes_at_the_edges(gw, size, admitted):
    lab, _ = gw
    routed(lab, limit={"capacity": 10 if size == 12 else 3, "refill_seconds": 60})
    summary = start(lab, kind="burst", size=size)["summary"]
    assert summary["size"] == size and summary["admitted"] + summary["limited"] == size
    assert summary["outcomes"].get("limited", 0) == size - admitted


@pytest.mark.parametrize("request_body", [{"kind": "burst", "size": 5}, {"kind": "burst", "size": 16},
                                          {"kind": "cache", "size": 4}, {"kind": "time_limit", "failure": "time"},
                                          {"kind": "fallback", "failure": "slow"}, {"kind": "nap"},
                                          {"kind": "cache", "extra": 1}])
def test_experiment_requests_outside_what_is_offered_are_refused(gw, request_body):
    lab, fake = gw
    routed(lab)
    response = lab.client.post("/api/gateway/experiments", json=request_body)
    assert response.status_code == 422 and error(response)["code"] in ("invalid_request", "gateway_experiment")
    assert fake.seen == []


def test_the_fallback_experiment_with_a_real_time_limit(gw):
    lab, fake = gw
    routed(lab)
    fake.script = lambda b: httpx.ReadTimeout("slow") if b["model"] == FIRST["name"] else reply_for(b)
    record = start(lab, kind="fallback", failure="time")
    summary = record["summary"]
    assert [s["role"] for s in record["steps"]] == ["direct_to_fallback", "fallback"]
    assert [b["model"] for b in fake.seen] == ["qwen3:0.6b", "qwen3:1.7b", "qwen3:0.6b"]
    main = summary["rows"][1]
    assert [a["ended"] for a in main["attempts"]] == ["timed_out", "ok"]
    assert [a["limit_s"] for a in main["attempts"]] == [1, 20]  # only the first attempt is given 1 s
    assert summary["fell_back"] and summary["injected"] is None and not summary["first_answered_in_time"]
    assert summary["fallback_load_duration"] == 1_200_000 and summary["baseline_ms"] is not None


def test_the_fallback_experiment_says_when_the_first_model_answered_in_time(gw):
    lab, _ = gw
    routed(lab)
    summary = start(lab, kind="fallback")["summary"]
    assert summary["failure"] == "time" and summary["first_answered_in_time"] and not summary["fell_back"]


def test_an_injected_failure_is_never_shown_as_a_real_one(gw):
    lab, fake = gw
    routed(lab)
    record = start(lab, kind="fallback", failure="injected")
    summary = record["summary"]
    assert [b["model"] for b in fake.seen] == ["qwen3:0.6b", "qwen3:0.6b"]  # the first model was never asked
    first = summary["rows"][1]["attempts"][0]
    assert first["ended"] == "injected" and first["status"] is None and first["total_duration"] is None
    assert summary["injected"] == "The lab refused this attempt itself, before sending it: no model was asked."
    assert summary["failure"] == "injected" and summary["fell_back"]


def test_the_time_limit_experiment_and_its_probe(gw):
    lab, fake = gw
    routed(lab)
    fake.script = lambda b: httpx.ReadTimeout("slow") if b["options"]["num_predict"] == 512 else reply_for(b)
    record = start(lab, kind="time_limit")
    summary = record["summary"]
    assert [s["role"] for s in record["steps"]] == ["long", "probe"]
    assert [b["options"]["num_predict"] for b in fake.seen] == [512, 1] and all(b["model"] == FIRST["name"] for b in fake.seen)
    # The attempt gets what is left of the 3 s overall limit after the check, rounded to the
    # millisecond: 3.0 on a quiet machine, 2.999 or less once the check took over half a
    # millisecond (seen in a loaded run of the targeted suites, 26 December).
    assert summary["timed_out"] and summary["ended"] == "timed_out" and 2.5 < summary["limit_s"] <= 3
    assert summary["rows"][0]["status"] == 504 and len(summary["rows"][0]["attempts"]) == 1  # no fallback
    assert summary["probe_total_duration"] == 1_790_000_000


def test_experiments_refuse_to_start_without_what_they_need(gw, monkeypatch):
    lab, fake = gw

    def refused(request_body, code, status=409):
        response = lab.client.post("/api/gateway/experiments", json=request_body)
        assert response.status_code == status and error(response)["code"] == code, response.text
    refused({"kind": "cache"}, "gateway_no_route")
    routed(lab, fallback=False, cache={"on": False, "ttl_seconds": 600})
    refused({"kind": "cache"}, "gateway_experiment_cache_off")
    refused({"kind": "fallback"}, "gateway_experiment_no_fallback")
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    refused({"kind": "time_limit"}, "ollama_local_only", 403)
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    lab.app.state.agents._active = {"state": "running"}
    refused({"kind": "time_limit"}, "gateway_experiment_shared")
    assert fake.seen == []
    lab.app.state.agents._active = {"state": "complete"}  # a finished batch shares nothing
    started = lab.client.post("/api/gateway/experiments", json={"kind": "time_limit"})
    assert started.status_code == 202
    wait_for(lab, started.json()["id"])
    assert len(fake.seen) == 2


def test_one_experiment_at_a_time_and_stop_sends_no_further_request(gw):
    lab, fake = gw
    routed(lab)
    entered, release = threading.Event(), threading.Event()

    def slow(b):
        entered.set()
        release.wait(10)
        return reply_for(b)
    fake.script = slow
    started = lab.client.post("/api/gateway/experiments", json={"kind": "cache"})
    assert started.status_code == 202 and started.json()["state"] == "running"
    experiment_id = started.json()["id"]
    assert entered.wait(10)
    busy = lab.client.post("/api/gateway/experiments", json={"kind": "time_limit"})
    assert busy.status_code == 409 and error(busy)["code"] == "gateway_experiment_busy"
    for blocked in (lab.client.put("/api/gateway/settings", json=settings()), lab.client.delete("/api/gateway/cache")):
        assert blocked.status_code == 409 and error(blocked)["code"] == "gateway_experiment_busy"
    assert lab.client.get("/api/gateway").json()["experiment"]["id"] == experiment_id
    assert lab.client.post(f"/api/gateway/experiments/{experiment_id}/stop").json()["state"] == "stopping"
    release.set()
    record = wait_for(lab, experiment_id)
    assert record["state"] == "stopped" and [s["role"] for s in record["steps"]] == ["miss"] and len(fake.seen) == 1
    assert lab.client.post(f"/api/gateway/experiments/{experiment_id}/stop").json()["state"] == "stopped"
    missing = lab.client.post("/api/gateway/experiments/e-20991231-000000000-000000/stop")
    assert missing.status_code == 404


def test_experiment_records_are_listed_kept_to_50_and_one_left_running_is_interrupted(gw, monkeypatch):
    lab, _ = gw
    routed(lab)
    first = start(lab, kind="time_limit")
    listed = lab.client.get("/api/gateway/experiments").json()
    assert listed["running"] is None and [e["id"] for e in listed["experiments"]] == [first["id"]]
    assert "summary" not in listed["experiments"][0]
    folder = lab.data_dir / "agents/gateway/experiments"
    for n in range(experiments.MAX_KEPT):
        record = dict(first, id=f"e-20200101-{n:09d}-000000", state="running" if n == 0 else "complete")
        (folder / f"{record['id']}.json").write_text(json.dumps(record))
    again = experiments.Experiments(lab.app.state.gateway, lab.data_dir)
    assert again.one("e-20200101-000000000-000000")["state"] == "interrupted"
    assert len(again.records()) == experiments.MAX_KEPT + 1
    second = start(lab, kind="time_limit")
    kept = [e["id"] for e in lab.client.get("/api/gateway/experiments").json()["experiments"]]
    assert len(kept) == experiments.MAX_KEPT and kept[0] == second["id"]
    assert "e-20200101-000000000-000000" not in kept and "e-20200101-000000001-000000" not in kept
    assert lab.client.get("/api/gateway/experiments/e-20200101-000000000-000000").status_code == 404
    assert lab.client.get("/api/gateway/experiments/not-an-id").status_code == 404


def test_a_record_past_its_byte_bound_is_kept_without_its_summary_and_marked_failed(gw, monkeypatch):
    lab, _ = gw
    routed(lab)
    small = start(lab, kind="time_limit")
    size = len(json.dumps(small, ensure_ascii=False, separators=(",", ":")).encode())
    monkeypatch.setattr(experiments, "MAX_RECORD_BYTES", size + 64)  # room for another id and times
    assert start(lab, kind="time_limit")["state"] == "complete"
    monkeypatch.setattr(experiments, "MAX_RECORD_BYTES", size - 64)
    record = start(lab, kind="time_limit")
    saved = json.loads((lab.data_dir / f"agents/gateway/experiments/{record['id']}.json").read_text())
    assert saved["state"] == "failed" and saved["summary"] is None
    assert saved["error"]["code"] == "gateway_experiment_large"


# ---- deleting the gateway's records ----


def test_the_deletion_kind_lists_frees_and_reopens_keeping_the_settings(gw):
    lab, _ = gw
    routed(lab)
    send(lab, caller="c")
    start(lab, kind="time_limit")
    [catalogued] = lab.client.get("/api/deletions/agent-gateway").json()
    preview = lab.client.get("/api/deletions/agent-gateway/records").json()
    assert [i["path"] for i in preview["items"]] == ["agents/gateway/log.jsonl", "agents/gateway/bodies",
                                                     "agents/gateway/cache", "agents/gateway/experiments"]
    assert preview["bytes"] == catalogued["bytes"] > 0 and not preview["blocked"]
    stored = lab.client.get("/api/storage").json()["items"]
    agents = next(i for i in stored if i["type"] == "agents")
    assert agents["gateway_bytes"] == lab.client.get("/api/gateway").json()["storage"]["bytes"] > preview["bytes"]
    done = lab.client.post("/api/deletions/agent-gateway/records", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    assert done.json()["bytes"] == preview["bytes"]
    overview = lab.client.get("/api/gateway").json()
    assert overview["log"]["lines"] == 0 and overview["cache"]["entries"] == 0 and overview["settings"] == settings()
    assert lab.client.get("/api/gateway/experiments").json()["experiments"] == []
    assert sorted(p.name for p in (lab.data_dir / "agents/gateway").iterdir()) == ["settings.json"]
    assert lab.client.get("/api/deletions/agent-gateway").json() == []
    assert send(lab, body(think=True), caller="c").status_code == 200


def test_the_deletion_clears_a_damaged_log_and_cache(gw):
    lab, _ = gw
    routed(lab)
    folder = lab.data_dir / "agents/gateway"
    (folder / "log.jsonl").mkdir()
    (folder / "cache").mkdir()
    (folder / "cache" / "index.json").write_text("not json")
    lab.app.state.gateway.reopen()
    damage = lab.client.get("/api/gateway").json()["damage"]
    assert damage["log"] and damage["cache"]
    preview = lab.client.get("/api/deletions/agent-gateway/records").json()
    assert lab.client.post("/api/deletions/agent-gateway/records", json={"token": preview["token"]}).status_code == 200
    damage = lab.client.get("/api/gateway").json()["damage"]
    assert damage["log"] is None and damage["cache"] is None
    assert "x-gateway-log" not in send(lab, caller="c").headers


def test_the_deletion_is_refused_while_a_request_is_being_answered_or_an_experiment_runs(gw):
    lab, fake = gw
    routed(lab)
    send(lab, caller="c")
    entered, release = threading.Event(), threading.Event()

    def slow(b):
        entered.set()
        release.wait(10)
        return reply_for(b)
    fake.script = slow
    worker = threading.Thread(target=lambda: send(lab, body(think=True), caller="c"))
    worker.start()
    assert entered.wait(10)
    preview = lab.client.get("/api/deletions/agent-gateway/records").json()
    assert preview["working"] == "A request is going through the gateway" and preview["blocked"]
    refused = lab.client.post("/api/deletions/agent-gateway/records", json={"token": preview["token"]})
    assert refused.status_code == 409 and error(refused)["code"] == "deletion_busy"
    release.set()
    worker.join(10)
    entered.clear()
    release.clear()
    started = lab.client.post("/api/gateway/experiments", json={"kind": "time_limit"}).json()
    assert entered.wait(10)
    preview = lab.client.get("/api/deletions/agent-gateway/records").json()
    assert preview["working"] == "A gateway experiment is running"
    release.set()
    wait_for(lab, started["id"])
    assert (lab.data_dir / "agents/gateway/log.jsonl").exists()


def test_a_request_while_the_records_are_being_deleted_is_answered_503_and_writes_nothing(gw):
    lab, fake = gw
    routed(lab)
    with lab.app.state.gateway.paused():
        paused = send(lab, caller="c")
        assert paused.status_code == 503 and error(paused)["code"] == "gateway_paused"
        assert "x-gateway-request" not in paused.headers
        refused = lab.client.post("/api/gateway/experiments", json={"kind": "time_limit"})
        assert refused.status_code == 409 and error(refused)["code"] == "gateway_paused"
    assert fake.seen == [] and not (lab.data_dir / "agents/gateway/log.jsonl").exists()


# ---- the data reset ----


def test_the_reset_is_refused_while_any_gateway_request_is_handled_and_then_starts_it_afresh(gw):
    lab, fake = gw
    routed(lab)
    send(lab, caller="c")
    entered, release = threading.Event(), threading.Event()

    def slow(b):
        entered.set()
        release.wait(10)
        return reply_for(b)
    fake.script = slow
    # Not through HTTP (which the reset's own gate already waits for): as an experiment's
    # thread or any other caller of Gateway.handle would be.
    worker = threading.Thread(target=lab.app.state.gateway.handle,
                              args=(json.dumps(body(think=True)).encode(), "c", "front_door"), name="not-agents")
    worker.start()
    assert entered.wait(10)
    plan = lab.client.get("/api/settings/reset-preview").json()
    refused = lab.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": plan["token"]})
    assert refused.status_code == 409 and error(refused)["code"] == "reset_busy"
    release.set()
    worker.join(10)
    fake.script = reply_for
    plan = lab.client.get("/api/settings/reset-preview").json()
    done = lab.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA", "token": plan["token"]})
    assert done.status_code == 200, done.text
    overview = lab.client.get("/api/gateway").json()
    assert overview["settings"] == core.DEFAULTS and overview["log"]["lines"] == 0 and overview["buckets"] == []
    assert overview["cache"]["entries"] == 0


# ---- who can reach the front door ----


@pytest.fixture
def network(tmp_path, monkeypatch):
    root = tmp_path / "allowed"
    root.mkdir()
    monkeypatch.setenv("MODELLAB_NETWORK", "1")
    monkeypatch.setenv("MODELLAB_ROOTS", str(root))
    monkeypatch.setenv("MODELLAB_HOSTS", "lab.test")
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    return tmp_path / "lab"


def _routed_app(data, **kwargs):
    app = create_app(data, **kwargs)
    fake = FakeOllama()
    transport = httpx.MockTransport(fake)
    app.state.gateway.upstream = lambda b, seconds: upstream.send(b, seconds, transport)
    app.state.gateway.save_settings(settings())
    return app, fake


def test_with_a_token_required_another_computer_is_refused_even_with_it_and_this_computer_needs_none(network):
    """The owner's decision (28 December 2026): the gateway answers this computer only. An
    agents run from another computer still needs only the token, as before. Without the token
    the front door gives the lab's usual refusal, as every route does (the gateway's own
    refusal sits inside the access check)."""
    app, fake = _routed_app(network)
    with TestClient(app, base_url="http://lab.test", client=("192.0.2.15", 32001)) as remote:
        door = remote.post("/api/gateway/chat", content=json.dumps(body()), headers={"content-type": "application/json", "x-gateway-caller": "c"})
        assert door.status_code == 401 and error(door)["code"] == "access_required"
        assert remote.post("/api/agents/runs", json={}).status_code == 401
        token = (network / "access-token").read_text().strip()
        signed = remote.post("/api/gateway/chat", content=json.dumps(body()),
                             headers={"content-type": "application/json", "x-gateway-caller": "c", "Authorization": f"Bearer {token}"})
        assert signed.status_code == 403 and error(signed)["code"] == "gateway_this_computer_only"
        assert remote.post("/api/agents/runs", json={}, headers={"Authorization": f"Bearer {token}"}).status_code == 422
    with TestClient(app, base_url="http://lab.test", client=("127.0.0.1", 32001)) as local:
        assert local.post("/api/gateway/chat", content=json.dumps(body(think=True)),
                          headers={"content-type": "application/json", "x-gateway-caller": "c"}).status_code == 200
    assert len(fake.seen) == 1


def test_with_no_token_another_computer_is_refused_while_the_agents_lab_still_answers_it(network, monkeypatch):
    monkeypatch.setenv("MODELLAB_REQUIRE_ACCESS_TOKEN", "0")
    app, fake = _routed_app(network)
    with TestClient(app, base_url="http://lab.test", client=("192.0.2.15", 32001)) as remote:
        door = remote.post("/api/gateway/chat", content=json.dumps(body()), headers={"content-type": "application/json", "x-gateway-caller": "c"})
        assert door.status_code == 403 and error(door)["code"] == "gateway_this_computer_only"
        assert remote.post("/api/agents/runs", json={}).status_code == 422  # reached, then refused for its body
    with TestClient(app, base_url="http://lab.test", client=("127.0.0.1", 32001)) as local:
        door = local.post("/api/gateway/chat", content=json.dumps(body()), headers={"content-type": "application/json", "x-gateway-caller": "c"})
        assert door.status_code == 200
        line = local.get(f"/api/gateway/requests/{door.headers['x-gateway-request']}").json()["request"]
        assert line["from"] == "this computer"
        # A page on another site cannot send to it, by Origin or by the browser's own marking.
        for headers in ({"Origin": "http://evil.test"}, {"Sec-Fetch-Site": "cross-site"}, {"Host": "evil.test"}):
            refused = local.post("/api/gateway/chat", content=json.dumps(body()), headers={"content-type": "application/json", "x-gateway-caller": "c", **headers})
            assert refused.status_code in (400, 403), headers
    assert len(fake.seen) == 1


# ---- shutting down ----


def test_stopping_the_lab_writes_the_caches_hit_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    data = tmp_path / "data"
    app, _ = _routed_app(data, allowed_hosts=("testserver",))
    with TestClient(app, client=("127.0.0.1", 50000)) as client:
        for _ in range(2):
            client.post("/api/gateway/chat", content=json.dumps(body()), headers={"content-type": "application/json", "x-gateway-caller": "c"})
    index = json.loads((data / "agents/gateway/cache/index.json").read_text())
    assert index["entries"][0]["hits"] == 1
