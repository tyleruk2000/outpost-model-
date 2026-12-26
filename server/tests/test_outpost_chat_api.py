"""Outpost chat through the lab, through the API, with a fake Ollama (no daemon, no Docker)."""

import hashlib
import json
import shutil
import subprocess
import threading

import httpx
import pytest

from conftest import wait_until
from modellab.outpost_chat.replay import read_stream, replay_body
from fakes.ollama import FakeOllama, tag
from outpost_chat_fakes import FIXTURES, ollama_store, request, reply_bytes, seed_capture

MODELS = {"qwen3:0.6b": "The return desk opens at 16:30 on Fridays [1].",
          "qwen3:1.7b": "The sources do not answer this. They cover membership."}


DETAILS = {"parameter_size": "0.6B", "quantization_level": "Q4_K_M"}


def authored(body):
    return reply_bytes(MODELS[body["model"]], {"prompt_eval_count": 555, "eval_count": 9})


def outpost_ollama(installed=tuple(MODELS)) -> FakeOllama:
    """The local Ollama with the two models; each chat gets its model's authored reply."""
    return FakeOllama(installed, script=authored, entry=lambda name: tag(name, details=DETAILS),
                      ps=lambda names: [{"name": m, "size": 2000, "size_vram": 1500, "context_length": 8192} for m in names])


@pytest.fixture
def chat(lab, monkeypatch, tmp_path):
    monkeypatch.setenv("MODELLAB_OUTPOST_CHECKOUT", str(FIXTURES / "outpost_chat" / "outpost"))
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    seed_capture(lab.data_dir)
    service = lab.app.state.outpost_chat
    service.transport = httpx.MockTransport(fake := outpost_ollama())
    service.recorder.runtime.model_root = ollama_store(tmp_path / "models", tag="qwen3:0.6b")
    return lab, fake


def wait(lab, run_id):
    """The comparison once it has finished: saved as finished, and the service no longer
    running it. The service saves the record first, then marks itself finished; a test
    that sets the service's state itself must not start in between."""
    def finished():
        record = lab.client.get(f"/api/outpost-chat/runs/{run_id}").json()
        progress = record["progress"]
        if record["state"] != "running" and not (progress and progress["state"] in ("running", "stopping")):
            return record
        return None

    return wait_until(finished, timeout=10, message="comparison did not finish")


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
    fake.models.append("gpt-oss:120b-cloud")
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
    fake.script = lambda body: line
    set_id = make_set(lab)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])
    assert record["state"] == "complete"
    result = record["results"][0]
    assert result["state"] == "failed" and result["error"]["code"] == "ollama_reply"


def test_a_warm_up_reply_that_is_not_an_object_is_a_clean_error(chat):
    lab, fake = chat
    fake.script = lambda body: b"[1]"
    set_id = make_set(lab)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs",
                                       json={"models": ["qwen3:0.6b"], "warm_up": True}).json()["id"])
    assert record["state"] == "complete"
    assert record["models"][0]["warm_up_result"]["error"]["code"] == "ollama_reply"


def test_a_lone_surrogate_escape_in_a_streamed_reply_is_kept_in_the_bytes_and_read_as_a_replacement_character(chat):
    # lab-bl5: "\ud800" (half of a UTF-16 pair) is valid JSON but no character UTF-8 can
    # hold. Saving the record used to raise, and the comparison never finished. The
    # response bytes keep the escape; the lab's reading of the reply reads it as U+FFFD.
    lab, fake = chat
    escaped = '{"message":{"role":"assistant","content":"Opens at 16:30 XX","tool_calls":[{"function":{"name":"XX"}}]},"done":false}\n' \
              '{"message":{"role":"assistant","content":""},"done":true,"done_reason":"stop"}\n'
    fake.script = lambda body: escaped.replace("XX", "\\ud800").encode()
    set_id = make_set(lab)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])
    assert record["state"] == "complete" and record["error"] is None
    [result] = record["results"]
    assert result["state"] == "complete"
    assert result["reply"]["content"] == "Opens at 16:30 �"
    assert result["reply"]["tool_calls"] == [{"function": {"name": "�"}}]
    received = lab.client.get(f"/api/outpost-chat/runs/{record['id']}/evidence/1/response").content
    assert received == escaped.replace("XX", "\\ud800").encode()


def test_a_comparison_whose_record_cannot_be_saved_ends_failed_with_a_stated_error(chat, monkeypatch):
    # lab-bl5: a write that fails while the comparison runs used to fail again when the
    # failure was saved, so the thread ended without marking the comparison finished and the
    # screen waited for ever. Now the last record that was saved is marked failed instead.
    lab, _ = chat
    from modellab.outpost_chat import replay, store
    real = store.save_run
    monkeypatch.setattr(replay.store, "save_run", lambda data_dir, record: (
        (_ for _ in ()).throw(OSError("disk full")) if record["results"] else real(data_dir, record)))
    set_id = make_set(lab)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])
    assert record["state"] == "failed" and record["error"]["code"] == "outpost_chat_unsaved"
    assert record["error"]["message"] == "The lab could not save this comparison, so it stopped. Replies saved before that are kept."
    assert record["results"] == [] and record["progress"]["state"] == "failed"


def test_a_comparison_whose_record_grows_too_large_says_so_and_keeps_what_was_saved(chat, monkeypatch):
    # lab-xyv: a record refused for its size was reported as a write failure, with a hint
    # about free space and permissions. It has its own message, naming the limit.
    lab, _ = chat
    from modellab.outpost_chat import store
    set_id = make_set(lab, ("desk", "cup"))
    first = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])
    both = len(json.dumps({k: v for k, v in first.items() if k not in ("person_grades", "progress")},
                                ensure_ascii=False, separators=(",", ":")).encode())
    # Room for the record with its first reply, not with both: the second save is refused.
    monkeypatch.setattr(store, "MAX_RECORD_BYTES", both - 200)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])
    assert record["state"] == "failed" and record["error"]["code"] == "outpost_chat_too_large"
    limit = both - 200
    assert record["error"]["message"] == (f"This comparison's record grew larger than the lab keeps ({limit:,} bytes), "
                                          "so it stopped. Replies saved before that are kept.")
    assert "fewer cases or fewer models" in record["error"]["hint"]
    assert "permissions" not in record["error"]["hint"]
    assert len(record["results"]) == 1


def test_a_comparison_that_cannot_be_saved_at_all_still_says_it_failed(chat, monkeypatch):
    lab, _ = chat
    from modellab.outpost_chat import replay, store
    real, calls = store.save_run, []

    def save_once(data_dir, record):
        calls.append(record["state"])
        if len(calls) > 1:
            raise OSError("disk gone")
        real(data_dir, record)
    monkeypatch.setattr(replay.store, "save_run", save_once)
    set_id = make_set(lab)
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])
    assert record["state"] == "failed" and record["error"]["code"] == "outpost_chat_unsaved"
    assert record["progress"]["state"] == "failed"


# Deleting case sets and comparisons is tested in test_deletion_outpost_chat.py.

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


def seed_surrogate_capture(data_dir, sid="surrogate-session"):
    """A recorded turn whose request holds a lone surrogate escape ("\\ud800") in its
    question and in an option: valid JSON, but no character UTF-8 can hold (lab-xyv)."""
    from modellab.recorder.capture import CaptureStore
    from outpost_chat_fakes import REVISION
    body = request("grounded_request")
    body["messages"][-1]["content"] = body["messages"][-1]["content"] + " XX"
    body["options"] = {**(body.get("options") or {}), "stop": ["XX"]}
    raw = json.dumps(body, ensure_ascii=False).replace("XX", "\\ud800").encode()
    session = CaptureStore(data_dir / "captures").create(sid, {"model": "qwen3:0.6b", "source_revision": REVISION,
                                                              "model_digest": "fixture-digest"})
    session.begin("odd", "When does the return desk open on Fridays?")
    connection = object()
    session.attach(connection)
    exchange = session.start_exchange(connection, "POST", "/api/chat", raw)
    exchange.headers(200)
    exchange.write(reply_bytes("Opens at 16:30.", {"prompt_eval_count": 555, "eval_count": 5}))
    exchange.finish("complete", None, {"usage": {"prompt_eval_count": 555}, "terminal_observed": True, "stop_reason": "stop"})
    session.detach(connection)
    session.finish("odd", "complete")
    return raw


def exchange_id(lab, sid):
    return lab.client.get(f"/api/recorder/sessions/{sid}").json()["capture"]["exchanges"][0]["id"]


def test_the_context_view_shows_a_lone_surrogate_as_a_replacement_character_and_says_so(chat):
    # lab-xyv: the view used to answer HTTP 500, because a JSON reply cannot hold "\ud800".
    lab, _ = chat
    raw = seed_surrogate_capture(lab.data_dir)
    answer = lab.client.get(f"/api/outpost-chat/context/surrogate-session/{exchange_id(lab, 'surrogate-session')}")
    assert answer.status_code == 200, answer.text
    view = answer.json()
    question = next(p for p in view["parts"] if p["kind"] == "question")
    assert question["text"].endswith(" �")
    assert view["replaced_characters"] == 2  # the question's and the option's
    # The figures for the saved request are still the saved bytes'.
    assert view["request_bytes"] == len(raw) and view["request_sha256"] == hashlib.sha256(raw).hexdigest()
    plain = lab.client.get(f"/api/outpost-chat/context/fixture-session/{exchange_id(lab, 'fixture-session')}").json()
    assert plain["replaced_characters"] == 0


def test_freezing_a_turn_with_a_lone_surrogate_keeps_its_bytes_and_shows_a_replacement_character(chat):
    # lab-xyv: the case set's summary of the request's settings could not be saved or returned.
    lab, _ = chat
    raw = seed_surrogate_capture(lab.data_dir)
    made = lab.client.post("/api/outpost-chat/sets", json={"name": "Odd", "turns": [
        {"session_id": "surrogate-session", "turn_id": "odd"}]})
    assert made.status_code == 201, made.text
    record = made.json()
    assert record["cases"][0]["settings"]["options"]["stop"] == ["�"]
    assert record["cases"][0]["request_sha256"] == hashlib.sha256(raw).hexdigest()
    again = lab.client.get(f"/api/outpost-chat/sets/{record['id']}").json()
    assert again["cases"][0]["settings"]["options"]["stop"] == ["�"]


# ---- a comparison left "running" by a lab that stopped (lab-xyv) ----

INTERRUPTED_MESSAGE = "The lab stopped while this comparison was running. Replies saved before that are kept."


def left_running(lab):
    """A finished comparison whose record is rewritten as "running", as a killed lab leaves it."""
    set_id = make_set(lab, ("desk", "cup"))
    record = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])
    path = lab.data_dir / "outpost_chat" / "runs" / record["id"] / "record.json"
    saved = json.loads(path.read_bytes())
    saved.update(state="running", error=None)
    path.write_text(json.dumps(saved), encoding="utf-8")
    return record["id"], saved


def test_a_comparison_left_running_is_settled_as_interrupted_when_the_lab_starts(chat):
    from conftest import running_lab
    lab, _ = chat
    run_id, saved = left_running(lab)
    with running_lab(lab.data_dir) as again:
        record = again.client.get(f"/api/outpost-chat/runs/{run_id}").json()
        assert record["state"] == "interrupted" and record["progress"] is None
        assert record["error"]["code"] == "outpost_chat_interrupted" and record["error"]["message"] == INTERRUPTED_MESSAGE
        assert record["results"] == saved["results"] and len(record["results"]) == 2  # the saved replies are kept
        overview = again.client.get("/api/outpost-chat").json()
        assert [r["state"] for r in overview["runs"]] == ["interrupted"] and overview["active"] is None
        # Saved so, with nothing else changed.
        on_disk = json.loads((lab.data_dir / "outpost_chat" / "runs" / run_id / "record.json").read_bytes())
        assert on_disk == {**saved, "state": "interrupted", "error": record["error"]}
        # It can be deleted: the shared preview does not call it running.
        preview = again.client.get(f"/api/deletions/outpost-chat-comparison/{run_id}")
        assert preview.status_code == 200, preview.text


def test_a_record_left_running_reads_as_interrupted_even_if_it_was_not_settled(chat):
    # The start-up sweep could not write it (or the record appeared afterwards): reading it
    # still says how it ended, without writing.
    lab, _ = chat
    run_id, saved = left_running(lab)
    lab.app.state.outpost_chat._ended.clear()  # as in a lab that did not run it
    record = lab.client.get(f"/api/outpost-chat/runs/{run_id}").json()
    assert record["state"] == "interrupted" and record["error"]["message"] == INTERRUPTED_MESSAGE
    assert [r["state"] for r in lab.client.get("/api/outpost-chat").json()["runs"]] == ["interrupted"]
    on_disk = json.loads((lab.data_dir / "outpost_chat" / "runs" / run_id / "record.json").read_bytes())
    assert on_disk["state"] == "running"


def test_a_comparison_running_in_this_lab_is_never_settled_as_interrupted(chat):
    lab, fake = chat
    received, release = threading.Event(), threading.Event()

    class SlowReply(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"message":{"content":"Opens"}}\n'
            received.set()
            assert release.wait(5), "the test did not release the reply"
            yield b'{"done":true,"done_reason":"stop"}\n'

    def transport(request):
        if request.url.path == "/api/chat":
            return httpx.Response(200, stream=SlowReply(), headers={"Content-Type": "application/x-ndjson"})
        return fake(request)

    service = lab.app.state.outpost_chat
    service.transport = httpx.MockTransport(transport)
    set_id = make_set(lab)
    run_id = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"]
    try:
        assert received.wait(5)
        assert service.settle_left_running() == []
        assert lab.client.get(f"/api/outpost-chat/runs/{run_id}").json()["state"] == "running"
        assert [r["state"] for r in lab.client.get("/api/outpost-chat").json()["runs"]] == ["running"]
    finally:
        release.set()
    assert wait(lab, run_id)["state"] == "complete"


@pytest.mark.parametrize("reader", ["run", "list"])
@pytest.mark.parametrize("ending", ["complete", "stopped", "failed"])
def test_a_record_read_just_before_the_comparison_ends_never_shows_the_ending_without_its_results(
        chat, monkeypatch, ending, reader):
    # Seen under load on 26 December 2026: the run route read the record while it was still
    # saved as running with no results, the comparison then finished, and the reading was
    # shown as "complete" with no results (the state from memory, the rest from the older
    # file). Here the read is held, deterministically, until the comparison has ended.
    from modellab.outpost_chat import store
    lab, fake = chat
    received, release = threading.Event(), threading.Event()

    class SlowReply(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"message":{"content":"Opens"}}\n'
            received.set()
            assert release.wait(5), "the test did not release the reply"
            yield b'{"done":true,"done_reason":"stop"}\n'

    def transport(request):
        if request.url.path == "/api/chat":
            return httpx.Response(200, stream=SlowReply(), headers={"Content-Type": "application/x-ndjson"})
        return fake(request)

    service = lab.app.state.outpost_chat
    service.transport = httpx.MockTransport(transport)
    if ending == "failed":
        monkeypatch.setattr(service, "_memory", lambda model: (_ for _ in ()).throw(RuntimeError("ps failed")))
    set_id = make_set(lab)
    run_id = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"]
    assert received.wait(5)
    real, held = store.load_run, []

    def read_then_let_it_end(data_dir, rid):
        record = real(data_dir, rid)
        if threading.current_thread().name != "outpost-chat-replay" and not held:
            held.append(record["state"])  # read while saved as running, with no results yet
            if ending == "stopped":
                service.stop()
            release.set()
            wait_until(lambda: rid in service._ended, timeout=5, message="the comparison did not end")
        return record

    monkeypatch.setattr(store, "load_run", read_then_let_it_end)
    if reader == "run":
        record = lab.client.get(f"/api/outpost-chat/runs/{run_id}").json()
        assert record["state"] == ending and len(record["results"]) == 1
    else:
        [record] = lab.client.get("/api/outpost-chat").json()["runs"]
        assert record["state"] == ending
    assert held == ["running"]
    # What Ollama held is saved only with the ending, so it shows only with the ending's record.
    assert record["models"][0]["memory"] == (None if ending != "complete" else
                                             {"size": 2000, "size_vram": 1500, "context_length": 8192})


def test_the_list_says_failed_when_even_the_fallback_save_failed(chat, monkeypatch):
    lab, _ = chat
    from modellab.outpost_chat import replay, store
    real, calls = store.save_run, []

    def save_once(data_dir, record):
        calls.append(record["state"])
        if len(calls) > 1:
            raise OSError("disk gone")
        real(data_dir, record)
    monkeypatch.setattr(replay.store, "save_run", save_once)
    set_id = make_set(lab)
    run_id = lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"]
    wait(lab, run_id)
    [row] = lab.client.get("/api/outpost-chat").json()["runs"]
    assert row["state"] == "failed"



@pytest.mark.parametrize(("written", "shown", "replaced"), [
    ("\\ud83d\\ude00", "\U0001F600", 0),  # a whole pair, written as two escapes, is one real character
    ("\\ud800\\ud800", "��", 2),  # two high halves in a row
    ("\\udc00\\ud800", "��", 2),  # a low half before a high half is not a pair
    ("\\ud83d\\ude00\\ud800", "\U0001F600�", 1),
])
def test_the_context_view_counts_only_halves_with_no_partner(chat, written, shown, replaced):
    # lab-xyv review: a valid pair reads as its one character; only lone halves are counted.
    lab, _ = chat
    from modellab.recorder.capture import CaptureStore
    from outpost_chat_fakes import REVISION
    body = request("grounded_request")
    body["messages"][-1]["content"] += " XX"
    raw = json.dumps(body, ensure_ascii=False).replace("XX", written).encode()
    session = CaptureStore(lab.data_dir / "captures").create("pairs", {"model": "qwen3:0.6b", "source_revision": REVISION})
    session.begin("odd", "When does the return desk open on Fridays?")
    connection = object()
    session.attach(connection)
    exchange = session.start_exchange(connection, "POST", "/api/chat", raw)
    exchange.headers(200)
    exchange.write(reply_bytes("Opens at 16:30.", {"prompt_eval_count": 555, "eval_count": 5}))
    exchange.finish("complete", None, {"usage": {"prompt_eval_count": 555}, "terminal_observed": True, "stop_reason": "stop"})
    session.detach(connection)
    session.finish("odd", "complete")
    view = lab.client.get(f"/api/outpost-chat/context/pairs/{exchange_id(lab, 'pairs')}").json()
    question = next(p for p in view["parts"] if p["kind"] == "question")
    assert question["text"].endswith(" " + shown)
    assert view["replaced_characters"] == replaced


def test_settling_a_comparison_left_running_changes_only_its_state_and_error_bytes(chat):
    # lab-xyv review: the settled record keeps every saved case and reply byte for byte.
    from conftest import running_lab
    from modellab.outpost_chat import store
    lab, _ = chat
    set_id = make_set(lab, ("desk", "cup"))
    run_id = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])["id"]
    path = lab.data_dir / "outpost_chat" / "runs" / run_id / "record.json"
    saved = json.loads(path.read_bytes())
    saved.update(state="running", error=None)
    store.save_run(lab.data_dir, saved)  # as the lab itself writes it
    before = path.read_bytes()
    with running_lab(lab.data_dir):
        after = path.read_bytes()
    from modellab.outpost_chat.replay import INTERRUPTED
    compact = {"ensure_ascii": False, "separators": (",", ":")}
    assert before == json.dumps(saved, **compact).encode()
    assert after == json.dumps({**saved, "state": "interrupted", "error": INTERRUPTED}, **compact).encode()


def test_a_set_name_or_grade_note_holding_a_lone_surrogate_is_refused(chat):
    lab, _ = chat
    made = lab.client.post("/api/outpost-chat/sets", content=b'{"name":"Odd \\ud800","turns":[{"session_id":"fixture-session","turn_id":"desk"}]}',
                           headers={"Content-Type": "application/json"})
    assert made.status_code == 422, made.text
    set_id = make_set(lab)
    run_id = wait(lab, lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"]}).json()["id"])["id"]
    graded = lab.client.put(f"/api/outpost-chat/runs/{run_id}/grades", headers={"Content-Type": "application/json"},
                            content=b'{"case_id":"c1","model":"qwen3:0.6b","grade":"right","note":"Odd \\ud800"}')
    assert graded.status_code == 422, graded.text
    assert lab.client.put(f"/api/outpost-chat/runs/{run_id}/grades",
                          json={"case_id": "c1", "model": "qwen3:0.6b", "grade": "right", "note": "Fine"}).status_code == 200


# lab-3z9: a start whose first save failed (or whose thread could not be made) left the
# comparison marked running in memory with no thread behind it, so every later comparison
# was refused as busy and its case set could not be deleted until the lab restarted.

START_UNSAVED = "The lab could not save this comparison, so it did not start."


def start_run(lab, set_id, **extra):
    return lab.client.post(f"/api/outpost-chat/sets/{set_id}/runs", json={"models": ["qwen3:0.6b"], **extra})


def not_busy_and_deletable(lab, set_id):
    """Nothing reads as running, a later comparison starts and finishes, and the case set
    (with every comparison made from it) can be deleted."""
    from shared_deletion import delete_item
    active = lab.client.get("/api/outpost-chat").json()["active"]
    assert active is None or active["state"] not in ("running", "stopping")
    later = start_run(lab, set_id)
    assert later.status_code == 202, later.text
    assert wait(lab, later.json()["id"])["state"] == "complete"
    deleted = delete_item(lab.client, "outpost-chat-set", set_id)
    assert deleted.status_code == 200, deleted.text
    assert lab.client.get("/api/outpost-chat").json()["runs"] == []


@pytest.mark.parametrize("written", [False, True], ids=["nothing-written", "written-then-failed"])
def test_a_comparison_whose_first_save_fails_does_not_start_and_leaves_the_lab_free(chat, monkeypatch, written):
    lab, fake = chat
    from modellab.outpost_chat import replay, store
    real, calls = store.save_run, []

    def first_fails(data_dir, record):
        calls.append(record["id"])
        if len(calls) == 1:
            if written:
                real(data_dir, record)
            raise OSError("disk full")
        real(data_dir, record)
    monkeypatch.setattr(replay.store, "save_run", first_fails)
    set_id = make_set(lab)
    refused = start_run(lab, set_id)
    assert refused.status_code == 500, refused.text
    error = refused.json()["error"]
    assert error["code"] == "outpost_chat_unsaved" and error["message"] == START_UNSAVED
    assert error["hint"] == "Check the free space and permissions of the lab's data folder, then start the comparison again."
    assert fake.chats == []
    # Nothing half made is kept: no comparison is listed and its folder is gone.
    assert lab.client.get("/api/outpost-chat").json()["runs"] == []
    assert not (lab.data_dir / "outpost_chat" / "runs" / calls[0]).exists()
    not_busy_and_deletable(lab, set_id)


def test_a_comparison_whose_first_save_fails_and_cannot_be_removed_reads_as_failed(chat, monkeypatch):
    # The record was written, then the save failed, and so does every write to it after
    # that: what was written says running, but this lab reads it as failed, never running.
    lab, _ = chat
    from modellab.outpost_chat import replay, store
    real, calls = store.save_run, []

    def written_then_stuck(data_dir, record):
        calls.append(record["id"])
        if len(calls) == 1:
            real(data_dir, record)
            raise OSError("disk full")
        if record["id"] == calls[0]:
            raise OSError("disk full")
        real(data_dir, record)
    monkeypatch.setattr(replay.store, "save_run", written_then_stuck)
    monkeypatch.setattr(replay.store, "discard_run", lambda data_dir, run_id: (_ for _ in ()).throw(OSError("read-only")))
    set_id = make_set(lab)
    refused = start_run(lab, set_id)
    assert refused.status_code == 500 and refused.json()["error"]["message"] == START_UNSAVED
    record = lab.client.get(f"/api/outpost-chat/runs/{calls[0]}").json()
    assert record["state"] == "failed" and record["error"]["code"] == "outpost_chat_unsaved"
    assert record["error"]["message"] == START_UNSAVED and record["progress"] is None
    assert [r["state"] for r in lab.client.get("/api/outpost-chat").json()["runs"]] == ["failed"]
    not_busy_and_deletable(lab, set_id)


def test_a_comparison_whose_thread_cannot_be_made_is_saved_as_failed_and_leaves_the_lab_free(chat, monkeypatch):
    lab, fake = chat
    from types import SimpleNamespace
    from modellab.outpost_chat import replay

    class NoThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")
    # Only the replay module's view of ``threading``: the test client needs real threads.
    monkeypatch.setattr(replay, "threading", SimpleNamespace(Thread=NoThread))
    set_id = make_set(lab)
    refused = start_run(lab, set_id)
    monkeypatch.setattr(replay, "threading", threading)
    assert refused.status_code == 503, refused.text
    error = refused.json()["error"]
    assert error == {"code": "outpost_chat_not_started", "message": "The lab could not start this comparison.",
                     "hint": "Try again. If it happens again, restart the lab."}
    assert fake.chats == []
    runs = lab.client.get("/api/outpost-chat").json()["runs"]
    assert [r["state"] for r in runs] == ["failed"]
    on_disk = json.loads((lab.data_dir / "outpost_chat" / "runs" / runs[0]["id"] / "record.json").read_bytes())
    assert on_disk["state"] == "failed" and on_disk["error"] == error
    shown = lab.client.get(f"/api/outpost-chat/runs/{runs[0]['id']}").json()
    assert shown["state"] == "failed" and shown["error"] == error
    not_busy_and_deletable(lab, set_id)


def test_a_warm_up_whose_evidence_cannot_be_saved_ends_failed_and_leaves_the_lab_free(chat, monkeypatch):
    # The same shape in the warm-up: its evidence is saved inside the comparison's thread,
    # so a failure there ends the comparison as failed rather than leaving it running.
    lab, _ = chat
    from modellab.outpost_chat import replay, store
    real = store.save_evidence

    def no_warm_up(data_dir, run_id, name, data):
        if name.startswith("warmup-"):
            raise OSError("disk full")
        real(data_dir, run_id, name, data)
    monkeypatch.setattr(replay.store, "save_evidence", no_warm_up)
    set_id = make_set(lab)
    record = wait(lab, start_run(lab, set_id, warm_up=True).json()["id"])
    assert record["state"] == "failed" and record["error"] is not None and record["results"] == []
    monkeypatch.setattr(replay.store, "save_evidence", real)
    not_busy_and_deletable(lab, set_id)


def test_discarding_an_unstarted_comparison_removes_only_what_its_first_save_writes(lab, tmp_path):
    # Nothing of the person's is deleted unasked: only the record and its temporary file go,
    # the folder only if that empties it, and a link in the folder's place is not followed.
    from modellab.downloads.safefs import UnsafeFile
    from modellab.outpost_chat import store
    runs = lab.data_dir / "outpost_chat" / "runs"
    kept_id, linked_id = "a" * 32, "b" * 32
    (runs / kept_id).mkdir(parents=True)
    (runs / kept_id / "record.json").write_text("{}")
    (runs / kept_id / ".record.json.tmp").write_text("{")
    (runs / kept_id / "evidence.bin").write_bytes(b"someone's evidence")
    store.discard_run(lab.data_dir, kept_id)
    assert sorted(p.name for p in (runs / kept_id).iterdir()) == ["evidence.bin"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "record.json").write_text("{}")
    (runs / linked_id).symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(UnsafeFile):
        store.discard_run(lab.data_dir, linked_id)
    assert (runs / linked_id).is_symlink() and (elsewhere / "record.json").exists()
    store.discard_run(lab.data_dir, "c" * 32)  # not there: nothing to do
    with pytest.raises(Exception):
        store.discard_run(lab.data_dir, "../" + kept_id)
