"""Outpost chat through the lab, through the API, with a fake Ollama (no daemon, no Docker)."""

import hashlib
import json
import shutil
import subprocess
import threading
import time

import httpx
import pytest

from modellab.outpost_chat import store
from modellab.outpost_chat.replay import read_stream, replay_body
from outpost_chat_fakes import FIXTURES, ollama_store, request, reply_bytes, seed_capture

MODELS = {"qwen3:0.6b": "The return desk opens at 16:30 on Fridays [1].",
          "qwen3:1.7b": "The sources do not answer this. They cover membership."}


class FakeOllama:
    def __init__(self, installed=tuple(MODELS), running=True):
        self.installed, self.running, self.chats = list(installed), running, []
        self.chat_reply = None  # bytes to answer every chat with, in place of the authored reply

    def __call__(self, request):
        if not self.running:
            raise httpx.ConnectError("refused", request=request)
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m, "model": m, "digest": "d" * 64, "size": 1000,
                                                          "details": {"parameter_size": "0.6B", "quantization_level": "Q4_K_M"}}
                                                         for m in self.installed]})
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.16"})
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": m, "size": 2000, "size_vram": 1500, "context_length": 8192}
                                                        for m in self.installed]})
        if request.url.path == "/api/chat":
            body = json.loads(request.content)
            self.chats.append(body)
            if self.chat_reply is not None:
                return httpx.Response(200, content=self.chat_reply, headers={"Content-Type": "application/x-ndjson"})
            return httpx.Response(200, content=reply_bytes(MODELS[body["model"]], {"prompt_eval_count": 555, "eval_count": 9}),
                                  headers={"Content-Type": "application/x-ndjson"})
        return httpx.Response(404)


@pytest.fixture
def chat(lab, monkeypatch, tmp_path):
    monkeypatch.setenv("MODELLAB_OUTPOST_CHECKOUT", str(FIXTURES / "outpost_chat" / "outpost"))
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    seed_capture(lab.data_dir)
    service = lab.app.state.outpost_chat
    service.transport = httpx.MockTransport(fake := FakeOllama())
    service.recorder.runtime.model_root = ollama_store(tmp_path / "models", tag="qwen3:0.6b")
    return lab, fake


def wait(lab, run_id):
    """The comparison once it has finished: saved as finished, and the service no longer
    running it. The service saves the record first, then marks itself finished; a test
    that sets the service's state itself must not start in between."""
    for _ in range(200):
        record = lab.client.get(f"/api/outpost-chat/runs/{run_id}").json()
        progress = record["progress"]
        if record["state"] != "running" and not (progress and progress["state"] in ("running", "stopping")):
            return record
        time.sleep(0.02)
    raise AssertionError("comparison did not finish")


def test_overview_reads_only_and_starts_empty(chat):
    lab, fake = chat
    body = lab.client.get("/api/outpost-chat").json()
    assert body["sets"] == [] and body["runs"] == [] and body["active"] is None
    assert body["kept_in"].endswith("outpost_chat")
    assert fake.chats == []


def test_the_context_view_labels_each_part_and_compares_with_ollamas_count(chat):
    lab, _ = chat
    detail = lab.client.get("/api/recorder/sessions/fixture-session").json()
    eid = next(e["id"] for e in detail["capture"]["exchanges"] if e["turn_id"] == "desk")
    view = lab.client.get(f"/api/outpost-chat/context/fixture-session/{eid}").json()
    kinds = [p["kind"] for p in view["parts"]]
    assert {"system", "tool_definition", "history", "passage", "question"} <= set(kinds)
    assert view["counting"]["state"] == "counted" and view["check"]["state"] == "tools_derived"
    assert view["reported"]["prompt_eval_count"] == 555
    assert view["tools_derived_tokens"] == 555 - view["lab_outside_tools"]
    assert view["window"] == {"requested_num_ctx": 8192, "requested_num_predict": 512, "trained_context_length": 40960}
    assert view["truncate"] is False and view["shift"] is False


def test_the_context_view_says_when_a_capture_is_missing(chat):
    lab, _ = chat
    assert lab.client.get("/api/outpost-chat/context/fixture-session/nope").status_code == 404
    assert lab.client.get("/api/outpost-chat/context/absent/nope").status_code == 404


def test_freezing_turns_keeps_exact_request_bytes_and_attaches_outposts_rule(chat):
    lab, _ = chat
    made = lab.client.post("/api/outpost-chat/sets", json={"name": "Desk questions", "turns": [
        {"session_id": "fixture-session", "turn_id": t} for t in ("desk", "tools", "cup")]})
    assert made.status_code == 201, made.text
    record = made.json()
    assert [c["question"] for c in record["cases"]] == ["When does the return desk open on Fridays?",
                                                       "How many tools can a member borrow?", "Who won the World Cup in 1966?"]
    assert "request_base64" not in record["cases"][0]
    assert record["cases"][0]["outpost_rule"]["id"] == "desk-friday"
    assert record["cases"][1]["outpost_rule"] is None
    assert record["outpost_questions"]["files"]
    detail = lab.client.get("/api/recorder/sessions/fixture-session").json()
    eid = next(e["id"] for e in detail["capture"]["exchanges"] if e["turn_id"] == "desk")
    raw = lab.client.get(f"/api/recorder/sessions/fixture-session/exchanges/{eid}/request?download=true").content
    import hashlib
    assert record["cases"][0]["request_sha256"] == hashlib.sha256(raw).hexdigest()


def test_a_turn_without_a_finished_chat_request_is_refused(chat):
    lab, _ = chat
    answer = lab.client.post("/api/outpost-chat/sets", json={"name": "x", "turns": [{"session_id": "fixture-session", "turn_id": "absent"}]})
    assert answer.status_code == 422 and answer.json()["error"]["code"] == "outpost_chat_no_cases"


def test_replay_changes_only_the_model_and_saves_every_exchange_as_evidence(chat):
    lab, fake = chat
    set_id = lab.client.post("/api/outpost-chat/sets", json={"name": "Desk", "turns": [
        {"session_id": "fixture-session", "turn_id": t} for t in ("desk", "cup")]}).json()["id"]
    started = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b", "qwen3:1.7b"]})
    assert started.status_code == 202, started.text
    record = wait(lab, started.json()["id"])
    assert record["state"] == "complete" and len(record["results"]) == 4
    saved = {k: v for k, v in request("grounded_request").items()}
    for sent in fake.chats:
        assert {k: v for k, v in sent.items() if k != "model"} == {k: v for k, v in saved.items() if k != "model"} or \
            sent["messages"][-1]["content"].endswith("in square brackets after each statement.")
    first = record["results"][0]
    assert first["reply"]["content"] == MODELS["qwen3:0.6b"]
    assert first["reply"]["usage"] == {"prompt_eval_count": 555, "eval_count": 9}
    assert first["first_byte_ms"] is not None and first["total_ms"] >= first["first_byte_ms"]
    assert first["outpost_grade"]["verdict"] == "correct" and first["outpost_grade"]["grade"] == "right"
    second_model_desk = next(r for r in record["results"] if r["model"] == "qwen3:1.7b" and r["case_id"] == "c1")
    assert second_model_desk["outpost_grade"]["verdict"] == "missed"
    cup = next(r for r in record["results"] if r["model"] == "qwen3:0.6b" and r["case_id"] == "c2")
    assert cup["outpost_grade"]["verdict"] == "made-up"  # It answered with the desk time: Outpost's rule says made up.
    assert record["models"][0]["memory"] == {"size": 2000, "size_vram": 1500, "context_length": 8192}
    sent = lab.client.get(f"/api/outpost-chat/runs/{record['id']}/evidence/1/request").content
    assert json.loads(sent)["model"] == "qwen3:0.6b"
    received = lab.client.get(f"/api/outpost-chat/runs/{record['id']}/evidence/1/response").content
    assert received == reply_bytes(MODELS["qwen3:0.6b"], {"prompt_eval_count": 555, "eval_count": 9})


def test_a_case_without_an_outpost_rule_is_left_for_the_person_to_grade(chat):
    lab, _ = chat
    set_id = lab.client.post("/api/outpost-chat/sets", json={"name": "Tools", "turns": [
        {"session_id": "fixture-session", "turn_id": "tools"}]}).json()["id"]
    run_id = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"]
    record = wait(lab, run_id)
    assert record["results"][0]["outpost_grade"] is None
    graded = lab.client.put(f"/api/outpost-chat/runs/{run_id}/grades",
                            json={"case_id": "c1", "model": "qwen3:0.6b", "grade": "wrong", "note": "Says one tool."})
    assert graded.status_code == 200
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").json()["person_grades"]["c1|qwen3:0.6b"]["grade"] == "wrong"
    cleared = lab.client.put(f"/api/outpost-chat/runs/{run_id}/grades", json={"case_id": "c1", "model": "qwen3:0.6b", "grade": None})
    assert cleared.json() == {}


@pytest.mark.parametrize("warm_up", [False, True])
def test_stopping_the_final_stream_saves_a_stopped_comparison_and_earlier_results(chat, warm_up):
    """Cancellation of the last case must not fall through to a completed comparison."""
    lab, fake = chat
    received, release = threading.Event(), threading.Event()
    first = b'{"message":{"content":"A partial answer"}}\n'
    last = b'{"done":true,"done_reason":"stop"}\n'

    class InterruptedReply(httpx.SyncByteStream):
        def __iter__(self):
            yield first
            received.set()  # The real stream reader has consumed the first text.
            assert release.wait(5), "the test did not release the reply"
            yield last

    chats = 0

    def transport(request):
        nonlocal chats
        if request.url.path == "/api/chat" and json.loads(request.content).get("messages"):
            chats += 1
            if chats == 2:
                return httpx.Response(200, stream=InterruptedReply(),
                                      headers={"Content-Type": "application/x-ndjson"})
        return fake(request)

    lab.app.state.outpost_chat.transport = httpx.MockTransport(transport)
    set_id = make_set(lab, ("desk", "cup"))
    started = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs",
                              json={"models": ["qwen3:0.6b"], "warm_up": warm_up})
    assert started.status_code == 202, started.text
    run_id = started.json()["id"]
    try:
        assert received.wait(5), "the final response did not start"
        stopped = lab.client.post(f"/api/outpost-chat/runs/{run_id}/stop")
        assert stopped.status_code == 200 and stopped.json()["state"] == "stopping"
    finally:
        release.set()
    record = wait(lab, run_id)
    assert record["state"] == "stopped"
    assert record["progress"]["state"] == "stopped"
    assert [result["state"] for result in record["results"]] == ["complete", "stopped"]
    assert record["results"][0]["reply"]["content"] == MODELS["qwen3:0.6b"]
    assert record["results"][1]["reply"]["content"] == "A partial answer"
    assert record["results"][1]["reply"]["done"] is False
    assert record["error"] is None
    evidence = lab.client.get(f"/api/outpost-chat/runs/{run_id}/evidence/2/response")
    assert evidence.content == first + last


def test_a_missing_model_or_a_stopped_ollama_is_said_plainly(chat):
    lab, fake = chat
    set_id = lab.client.post("/api/outpost-chat/sets", json={"name": "Desk", "turns": [
        {"session_id": "fixture-session", "turn_id": "desk"}]}).json()["id"]
    missing = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["absent:model"]})
    assert missing.status_code == 422 and missing.json()["error"]["code"] == "ollama_model_missing"
    assert "ollama pull absent:model" in missing.json()["error"]["hint"]
    fake.running = False
    stopped = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]})
    assert stopped.status_code == 502 and stopped.json()["error"]["code"] == "ollama_connection"
    assert lab.client.get("/api/outpost-chat/models", headers={"x-modellab-page": "1"}).status_code == 502
    assert fake.chats == []


def test_installed_models_leave_out_cloud_aliases(chat):
    lab, fake = chat
    fake.installed.append("gpt-oss:120b-cloud")
    names = [m["name"] for m in lab.client.get("/api/outpost-chat/models", headers={"x-modellab-page": "1"}).json()["models"]]
    assert names == ["qwen3:0.6b", "qwen3:1.7b"]


def test_outposts_questions_are_listed_from_the_checkout(chat):
    lab, _ = chat
    found = lab.client.get("/api/outpost-chat/outpost-questions").json()
    assert [q["id"] for q in found["questions"]][:2] == ["boil-time", "stove-clearance"]


def test_the_stream_reader_keeps_text_thinking_tool_calls_and_counts():
    lines = [json.dumps({"message": {"thinking": "hm"}}), json.dumps({"message": {"content": "A"}}),
             json.dumps({"message": {"tool_calls": [{"function": {"name": "f"}}]}}),
             json.dumps({"done": True, "done_reason": "stop", "prompt_eval_count": 3, "eval_count": 2, "eval_duration": 7})]
    ticks = iter([1.0, 2.0])
    reply = read_stream(lines, lambda: next(ticks))
    assert reply["content"] == "A" and reply["thinking"] == "hm" and reply["tool_calls"] == [{"function": {"name": "f"}}]
    assert reply["first_token_ms"] == 1.0 and reply["first_answer_ms"] == 2.0
    assert reply["usage"] == {"prompt_eval_count": 3, "eval_count": 2} and reply["timings_ns"] == {"eval_duration": 7}
    assert json.loads(replay_body(b'{"model":"a","messages":[],"options":{"num_ctx":1}}', "b")) == \
        {"model": "b", "messages": [], "options": {"num_ctx": 1}}


def test_a_comparison_needs_the_operators_local_only_attestation(chat, monkeypatch):
    lab, fake = chat
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    set_id = lab.client.post("/api/outpost-chat/sets", json={"name": "Desk", "turns": [
        {"session_id": "fixture-session", "turn_id": "desk"}]}).json()["id"]
    refused = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]})
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "ollama_local_only"
    assert fake.chats == []


def make_set(lab, turns=("desk",)):
    return lab.client.post("/api/outpost-chat/sets", json={"name": "Desk", "turns": [
        {"session_id": "fixture-session", "turn_id": t} for t in turns]}).json()["id"]


def test_runs_go_model_by_model_and_the_order_is_saved(chat):
    lab, fake = chat
    set_id = make_set(lab, ("desk", "cup"))
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b", "qwen3:1.7b"]}).json()["id"])
    assert [(r["model"], r["case_id"]) for r in record["results"]] == [
        ("qwen3:0.6b", "c1"), ("qwen3:0.6b", "c2"), ("qwen3:1.7b", "c1"), ("qwen3:1.7b", "c2")]
    assert record["order"] == "model_by_model" and record["warm_up"] is False
    assert all(m["warm_up_result"] is None for m in record["models"])
    assert [c["model"] for c in fake.chats] == ["qwen3:0.6b", "qwen3:0.6b", "qwen3:1.7b", "qwen3:1.7b"]


def test_a_warm_up_is_sent_only_when_asked_and_kept_as_evidence(chat):
    lab, fake = chat
    set_id = make_set(lab)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs",
                                       json={"models": ["qwen3:0.6b"], "warm_up": True}).json()["id"])
    assert record["warm_up"] is True
    warm = fake.chats[0]
    assert warm["messages"] == [] and warm["model"] == "qwen3:0.6b"
    saved = request("grounded_request")
    assert warm["options"] == saved["options"] and "tools" not in warm and warm["stream"] is False
    assert {k: warm[k] for k in ("truncate", "shift")} == {"truncate": saved["truncate"], "shift": saved["shift"]}
    assert len(fake.chats) == 2 and record["results"][0]["index"] == 1
    model = record["models"][0]
    assert model["warm_up_result"]["http_status"] == 200 and model["warm_up_result"]["total_ms"] is not None
    sent = lab.client.get(f"/api/outpost-chat/runs/{record['id']}/warm-up/1/request").content
    assert json.loads(sent)["messages"] == []


def test_a_case_set_is_deleted_only_after_a_preview_of_what_goes_with_it(chat):
    lab, fake = chat
    set_id = make_set(lab)
    run_id = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])["id"]
    preview = lab.client.get(f"/api/outpost-chat/sets/{set_id}/delete-preview").json()
    assert preview["id"] == set_id and preview["cases"] == 1 and preview["bytes"] > 0
    assert [r["id"] for r in preview["runs"]] == [run_id] and preview["runs"][0]["bytes"] > 0
    # Nothing was deleted by the preview.
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200
    stale = lab.client.post(f"/api/outpost-chat/sets/{set_id}/delete", json={"runs": [], "token": preview["token"]})
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "outpost_chat_preview_stale"
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 200
    done = lab.client.post(f"/api/outpost-chat/sets/{set_id}/delete", json={"runs": [run_id], "token": preview["token"]})
    assert done.status_code == 200 and done.json() == {"deleted": True}
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 404
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 404
    assert lab.client.get("/api/outpost-chat").json()["sets"] == []


def test_one_comparison_is_deleted_after_its_preview_and_its_case_set_stays(chat):
    lab, _ = chat
    set_id = make_set(lab)
    run_id = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])["id"]
    preview = lab.client.get(f"/api/outpost-chat/runs/{run_id}/delete-preview").json()
    assert preview["id"] == run_id and preview["replies"] == 1 and preview["bytes"] > 0
    assert lab.client.post(f"/api/outpost-chat/runs/{run_id}/delete", json={}).status_code == 422
    assert lab.client.post(f"/api/outpost-chat/runs/{run_id}/delete", json={"confirm": True}).status_code == 422
    assert lab.client.post(f"/api/outpost-chat/runs/{run_id}/delete", json={"confirm": True, "token": preview["token"]}).json() == {"deleted": True}
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 404
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200


def test_a_running_comparison_cannot_be_deleted(chat):
    lab, _ = chat
    set_id = make_set(lab)
    service = lab.app.state.outpost_chat
    with service._lock:
        service._active = {"id": "f" * 32, "state": "running", "done": 0, "total": 1, "set_id": set_id}
    refused = lab.client.post(f"/api/outpost-chat/sets/{set_id}/delete", json={"runs": [], "token": "0" * 64})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "outpost_chat_busy"
    with service._lock:
        service._active = None


def test_storage_lists_the_copies_of_recorded_requests(chat):
    lab, _ = chat
    make_set(lab)
    items = lab.client.get("/api/storage").json()["items"]
    row = next(i for i in items if i["type"] == "outpost_chat")
    assert row["bytes"] > 0 and "Outpost" in row["name"]


# ---- the bytes a replay sends ----

def test_re_encoding_gives_outposts_own_bytes_for_the_fixture_requests():
    """Outpost sends ``JSON.stringify(body)``. For each fixture request, Node's bytes go
    through the replay's re-encoding with the model unchanged and come back identical."""
    if not shutil.which("node"):
        pytest.skip("Node is not installed")
    for name in ("grounded_request", "tool_round_request", "unanswerable_request"):
        path = FIXTURES / "outpost_chat" / f"{name}.json"
        sent = subprocess.run(["node", "-e", "process.stdout.write(JSON.stringify(JSON.parse("
                               "require('fs').readFileSync(process.argv[1], 'utf8'))))", str(path)],
                              capture_output=True, check=True).stdout
        again = replay_body(sent, json.loads(sent)["model"])
        assert again == sent and hashlib.sha256(again).hexdigest() == hashlib.sha256(sent).hexdigest()


def test_re_encoding_can_differ_where_python_writes_a_number_otherwise():
    # JSON.stringify(5e-7) is "5e-7"; Python writes the same number as 5e-07.
    assert replay_body(b'{"model":"m","min_p":5e-7}', "m") == b'{"model":"m","min_p":5e-07}'


def test_each_reply_says_whether_the_bytes_sent_match_the_recorded_bytes_apart_from_the_model(chat):
    lab, _ = chat
    seed_capture(lab.data_dir, sid="compact-session", compact=True)
    for sid, expected in (("compact-session", True), ("fixture-session", False)):
        set_id = lab.client.post("/api/outpost-chat/sets", json={"name": sid, "turns": [
            {"session_id": sid, "turn_id": "desk"}]}).json()["id"]
        record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs",
                                           json={"models": ["qwen3:1.7b"]}).json()["id"])
        assert record["results"][0]["request_matches_recorded"] is expected


# ---- replies Ollama should not send ----

@pytest.mark.parametrize("line", [b"[]\n", b"42\n", b'{"message": "text"}\n'])
def test_a_reply_line_that_is_json_but_not_an_object_is_a_clean_error(chat, line):
    lab, fake = chat
    fake.chat_reply = line
    set_id = make_set(lab)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])
    assert record["state"] == "complete"
    result = record["results"][0]
    assert result["state"] == "failed" and result["error"]["code"] == "ollama_reply"


def test_a_warm_up_reply_that_is_not_an_object_is_a_clean_error(chat):
    lab, fake = chat
    fake.chat_reply = b"[1]"
    set_id = make_set(lab)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs",
                                       json={"models": ["qwen3:0.6b"], "warm_up": True}).json()["id"])
    assert record["state"] == "complete"
    assert record["models"][0]["warm_up_result"]["error"]["code"] == "ollama_reply"


# ---- deleting while a comparison may start ----

def test_starting_a_comparison_and_deleting_its_case_set_take_one_lock(chat):
    lab, fake = chat
    set_id = make_set(lab)
    service = lab.app.state.outpost_chat
    preview = lab.client.get(f"/api/outpost-chat/sets/{set_id}/delete-preview").json()
    answers = {}
    with service._custody:
        starting = threading.Thread(target=lambda: answers.update(start=lab.client.post(
            f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]})))
        starting.start()
        time.sleep(0.2)
        assert starting.is_alive() and fake.chats == []  # waiting for the lock, nothing sent
        deleting = threading.Thread(target=lambda: answers.update(delete=lab.client.post(
            f"/api/outpost-chat/sets/{set_id}/delete", json={"runs": [], "token": preview["token"]})))
        deleting.start()
        time.sleep(0.2)
        assert deleting.is_alive()
        assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200
    starting.join(5)
    deleting.join(5)
    # Whichever went first, the other was refused: never a comparison of a deleted set.
    if answers["start"].status_code == 202:
        assert answers["delete"].status_code == 409
        assert wait(lab, answers["start"].json()["id"])["state"] == "complete"
    else:
        assert answers["start"].status_code == 404 and answers["delete"].status_code == 200
        assert fake.chats == []


def test_a_comparison_cannot_start_on_a_case_set_deleted_after_its_models_were_checked(chat):
    lab, fake = chat
    set_id = make_set(lab)
    service = lab.app.state.outpost_chat
    installed = service.installed

    def installed_then_deleted():
        found = installed()
        preview = service.set_deletion_preview(set_id)
        service.delete_set(set_id, [], preview["token"])
        return found
    service.installed = installed_then_deleted
    started = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]})
    assert started.status_code == 404 and fake.chats == []
    assert lab.client.get("/api/outpost-chat").json()["runs"] == []


def test_a_preview_taken_while_a_comparison_runs_cannot_be_confirmed(chat):
    lab, _ = chat
    set_id = make_set(lab)
    run_id = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])["id"]
    service = lab.app.state.outpost_chat
    with service._lock:
        service._active = {"id": run_id, "state": "running", "done": 0, "total": 2, "set_id": set_id}
    set_preview = lab.client.get(f"/api/outpost-chat/sets/{set_id}/delete-preview").json()
    run_preview = lab.client.get(f"/api/outpost-chat/runs/{run_id}/delete-preview").json()
    assert set_preview["running"] is True and run_preview["running"] is True
    busy = lab.client.post(f"/api/outpost-chat/sets/{set_id}/delete", json={"runs": [run_id], "token": set_preview["token"]})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "outpost_chat_busy"
    # The comparison grows by one reply and finishes; the earlier previews no longer describe it.
    record = store.load_run(lab.data_dir, run_id)
    record["results"].append({**record["results"][0], "index": 2})
    store.save_run(lab.data_dir, {k: v for k, v in record.items() if k != "person_grades"})
    with service._lock:
        service._active = None
    for url, body in ((f"/api/outpost-chat/sets/{set_id}/delete", {"runs": [run_id], "token": set_preview["token"]}),
                      (f"/api/outpost-chat/runs/{run_id}/delete", {"confirm": True, "token": run_preview["token"]})):
        stale = lab.client.post(url, json=body)
        assert stale.status_code == 409 and stale.json()["error"]["code"] == "outpost_chat_preview_stale"
    assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").status_code == 200
    fresh = lab.client.get(f"/api/outpost-chat/runs/{run_id}/delete-preview").json()
    assert fresh["running"] is False and fresh["replies"] == 2
    assert lab.client.post(f"/api/outpost-chat/runs/{run_id}/delete", json={"confirm": True, "token": fresh["token"]}).status_code == 200

def test_a_file_renamed_away_while_a_comparison_is_measured_is_not_a_missing_comparison(chat, monkeypatch):
    """A running comparison saves each file under a temporary name, then renames it. A
    deletion preview or confirmation that measures the comparison's bytes in between
    lists the temporary name and finds it gone: that is a file no longer there, not a
    missing comparison (seen under load as a 404 where a busy 409 was due)."""
    lab, _ = chat
    set_id = make_set(lab)
    run_id = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])["id"]
    folder = lab.data_dir / store.ROOT / "runs" / run_id
    whole = lab.client.get(f"/api/outpost-chat/runs/{run_id}/delete-preview").json()["bytes"]
    real_scan = store.Folder.scan

    def scan_then_renamed(self):
        entries = list(real_scan(self))
        if self.path == folder:
            (folder / ".record.json.tmp").unlink(missing_ok=True)  # renamed into place meanwhile
        return iter(entries)

    (folder / ".record.json.tmp").write_bytes(b"{}")
    monkeypatch.setattr(store.Folder, "scan", scan_then_renamed)
    preview = lab.client.get(f"/api/outpost-chat/runs/{run_id}/delete-preview")
    assert preview.status_code == 200 and preview.json()["bytes"] == whole
    (folder / ".record.json.tmp").write_bytes(b"{}")
    set_preview = lab.client.get(f"/api/outpost-chat/sets/{set_id}/delete-preview")
    assert set_preview.status_code == 200 and set_preview.json()["runs"][0]["bytes"] == whole


def test_a_lone_surrogate_escape_is_written_back_as_the_same_escape():
    """lab-5rj.7: a recorded body may hold a lone surrogate escape such as "\\ud800" (a
    half of a UTF-16 pair with no partner). It is not a character UTF-8 can hold, so the
    replay writes it back as the same escape, as JavaScript's JSON.stringify writes it,
    rather than failing the whole comparison."""
    saved = b'{"model":"a","messages":[{"role":"user","content":"x\\ud800y\\udfffz \\ud83d\\ude00"}]}'
    sent = replay_body(saved, "b")
    assert sent == '{"model":"b","messages":[{"role":"user","content":"x\\ud800y\\udfffz 😀"}]}'.encode()
    assert json.loads(sent)["messages"][0]["content"] == "x\ud800y\udfffz 😀"
    if shutil.which("node"):
        node = subprocess.run(["node", "-e", "process.stdout.write(JSON.stringify(JSON.parse(process.argv[1])))",
                               saved.decode()], capture_output=True, check=True).stdout
        assert replay_body(saved, "a") == node


def test_a_deletion_preview_expires_after_the_shared_time_limit(chat, monkeypatch):
    from modellab import deletion

    lab, _ = chat
    set_id = make_set(lab)
    preview = lab.client.get(f"/api/outpost-chat/sets/{set_id}/delete-preview").json()
    later = deletion.time.time() + deletion.TOKEN_SECONDS + 5
    monkeypatch.setattr(deletion.time, "time", lambda: later)
    stale = lab.client.post(f"/api/outpost-chat/sets/{set_id}/delete", json={"runs": [], "token": preview["token"]})
    assert stale.status_code == 409 and stale.json()["error"]["code"] == "outpost_chat_preview_stale"
    assert lab.client.get(f"/api/outpost-chat/sets/{set_id}").status_code == 200
