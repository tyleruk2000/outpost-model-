"""Thinking runs through the lab's API, against a fake Ollama (no daemon needed)."""

import json
import threading
import time
from pathlib import Path

import httpx
import pytest

from modellab.knowledge.ollama import OllamaProvider
from modellab.thinking.template import QWEN3_TEMPLATE_SHA256
from test_knowledge_ollama import DIGEST, MODEL, OllamaReply, SHOW, frame

TEMPLATE = (Path(__file__).parent / "fixtures" / "ollama" / "qwen3-0.6b.template").read_text(encoding="utf-8")
REAL_SHOW = {**SHOW, "template": TEMPLATE}
THINKING_REPLY = [frame(thinking="17 × 24 is 340"), frame(thinking=" plus 68."), frame(content="408"),
                  frame(done=True, done_reason="stop", eval_count=14, prompt_eval_count=24, total_duration=900_000_000,
                        load_duration=1_000_000, prompt_eval_duration=4_000_000, eval_duration=800_000_000)]


def use(lab, monkeypatch, daemon, *, attested=True):
    if attested:
        monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    else:
        monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY", raising=False)
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)
    lab.app.state.knowledge_ollama = OllamaProvider(transport=httpx.MockTransport(daemon))


def finish(lab, job):
    for _ in range(500):
        job = lab.client.get(f"/api/thinking/jobs/{job['id']}").json()
        if job["state"] not in ("running", "stopping"):
            return job
        time.sleep(0.01)
    pytest.fail("the run did not finish")


def run(lab, think=True, question="multiply"):
    response = lab.client.post("/api/thinking/runs", json={"question_id": question, "model": MODEL, "digest": DIGEST,
                                                          "think": think})
    assert response.status_code == 202, response.text
    return finish(lab, response.json())


def test_opening_the_lesson_contacts_nothing(lab, monkeypatch):
    daemon = OllamaReply()
    use(lab, monkeypatch, daemon)
    body = lab.client.get("/api/thinking").json()
    assert daemon.calls == []
    assert [item["id"] for item in body["questions"]][:2] == ["capital", "multiply"]
    assert body["settings"] == {"max_new_tokens": 2048, "num_ctx": 4096, "seed": 1}
    assert body["runs"] == [] and body["active"] is None


def test_connect_lists_models_with_their_marked_template(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW))
    use(lab, monkeypatch, daemon)
    found = lab.client.post("/api/thinking/connect").json()
    model = found["models"][0]
    assert model["thinking"] is True and model["renders"] is True
    assert model["template_sha256"] == QWEN3_TEMPLATE_SHA256
    assert any("no_think" in line["marks"] for line in model["template_lines"])


def test_connect_when_ollama_is_not_running_says_so(lab, monkeypatch):
    def refused(request):
        raise httpx.ConnectError("connection refused")
    use(lab, monkeypatch, refused)
    response = lab.client.post("/api/thinking/connect")
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "ollama_connection"


def test_a_thinking_run_saves_the_exact_request_pieces_counts_and_check(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=THINKING_REPLY)
    use(lab, monkeypatch, daemon)
    job = run(lab, think=True)
    assert job["state"] == "complete", job
    record = lab.client.get(f"/api/thinking/runs/{job['run_id']}").json()
    assert record["request"] == daemon.payload
    assert record["request"]["think"] is True
    assert record["request"]["options"] == {"num_predict": 2048, "num_ctx": 4096, "seed": 1}
    assert record["reply"]["thinking"] == "17 × 24 is 340 plus 68."
    assert record["reply"]["content"] == "408"
    assert record["reply"]["metrics"]["eval_count"] == 14
    assert [piece[1:] for piece in record["pieces"]] == [["thinking", "17 × 24 is 340"], ["thinking", " plus 68."],
                                                         ["answer", "408"]]
    timing = record["timing"]
    assert timing["thinking_pieces"] == 2 and timing["answer_pieces"] == 1
    assert 0 <= timing["first_thinking_ms"] <= timing["first_answer_ms"] <= timing["wall_ms"]
    assert record["check"]["right"] is True and record["check"]["found"] == "408"
    assert record["rendered_prompt"].endswith("multiplied by 24? Reply with the number only. /think<|im_end|>\n"
                                              "<|im_start|>assistant\n")
    listed = lab.client.get("/api/thinking").json()["runs"]
    assert [(item["id"], item["think"], item["right"], item["eval_count"]) for item in listed] == [
        (record["id"], True, True, 14)]


def test_a_run_without_thinking_sends_think_false_and_renders_the_empty_block(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=[frame(content="418"), frame(done=True, eval_count=2)])
    use(lab, monkeypatch, daemon)
    job = run(lab, think=False)
    record = lab.client.get(f"/api/thinking/runs/{job['run_id']}").json()
    assert daemon.payload["think"] is False
    assert record["rendered_prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert record["check"]["verdict"] == "wrong" and record["check"]["found"] == "418"
    assert record["check"]["rule"] == record["question"]["check"]["rule"]
    assert record["timing"]["first_thinking_ms"] is None


def test_a_reply_cut_off_at_the_output_limit_is_not_given_a_verdict(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=[frame(thinking="17 × 24 is"), frame(content="34"),
                                                     frame(done=True, done_reason="length", eval_count=2048)])
    use(lab, monkeypatch, daemon)
    record = lab.client.get(f"/api/thinking/runs/{run(lab)['run_id']}").json()
    assert record["check"]["verdict"] == "cut_off" and record["check"]["right"] is None
    assert "output limit" in record["check"]["reason"]
    listed = lab.client.get("/api/thinking").json()["runs"][0]
    assert listed["verdict"] == "cut_off" and listed["right"] is None


def test_loading_time_and_the_cached_prompt_count_are_kept_when_ollama_reports_them(lab, monkeypatch):
    reply = [frame(content="408"), frame(done=True, done_reason="stop", eval_count=2, prompt_eval_count=24,
                                         prompt_eval_cached_count=20, load_duration=700_000_000)]
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=reply)
    use(lab, monkeypatch, daemon)
    record = lab.client.get(f"/api/thinking/runs/{run(lab, think=False)['run_id']}").json()
    assert record["reply"]["metrics"]["prompt_eval_cached_count"] == 20
    listed = lab.client.get("/api/thinking").json()["runs"][0]
    assert listed["load_duration"] == 700_000_000 and listed["prompt_eval_cached_count"] == 20


def test_the_cached_prompt_count_is_none_when_ollama_does_not_report_it(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=THINKING_REPLY)
    use(lab, monkeypatch, daemon)
    record = lab.client.get(f"/api/thinking/runs/{run(lab)['run_id']}").json()
    assert record["reply"]["metrics"]["prompt_eval_cached_count"] is None


def test_saved_runs_are_listed_a_page_at_a_time_newest_first(lab, monkeypatch):
    from modellab.thinking import runs as runs_module
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=THINKING_REPLY)
    use(lab, monkeypatch, daemon)
    made = [run(lab)["run_id"] for _ in range(3)]
    first = lab.client.get("/api/thinking", params={"runs": 2}).json()
    assert [item["id"] for item in first["runs"]] == made[::-1][:2] and first["runs_total"] == 3
    assert [item["id"] for item in lab.client.get("/api/thinking").json()["runs"]] == made[::-1]
    assert lab.client.get("/api/thinking", params={"runs": 0}).status_code == 422
    assert lab.client.get("/api/thinking", params={"runs": runs_module.MAX_LISTED + 1}).status_code == 422
    # An unchanged record is not read and verified again on the next listing.
    loads = []
    real_load = runs_module.load
    monkeypatch.setattr(runs_module, "load", lambda *args: loads.append(args) or real_load(*args))
    lab.client.get("/api/thinking")
    assert loads == []


def test_storage_and_the_data_reset_name_saved_thinking_runs(lab, monkeypatch):
    from modellab.reset_data import COLLECTIONS
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=THINKING_REPLY)
    use(lab, monkeypatch, daemon)
    run_id = run(lab)["run_id"]
    size = (lab.data_dir / "knowledge_bases" / "thinking" / f"{run_id}.json").stat().st_size
    # Counted once: under Other saved records (the thinking-run catalogue), not again in
    # the knowledge-base evidence row of Stored items (CURRENT-STATE, 6 Dec 2026).
    items = [item for item in lab.client.get("/api/storage").json()["items"] if item["id"] == "knowledge_bases"]
    assert items == []
    rows = lab.client.get("/api/deletions/thinking-run").json()
    assert [(row["id"], row["bytes"]) for row in rows] == [(run_id, size)]
    assert "thinking runs" in COLLECTIONS["knowledge_bases"]


def test_storage_counts_practice_attempts_and_thinking_runs_once(lab, monkeypatch):
    """Every byte under knowledge_bases is in exactly one Storage row: the evidence row
    holds snapshots, searches and comparisons; practice attempts and thinking runs are
    counted only in their own catalogues under Other saved records."""
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=THINKING_REPLY)
    use(lab, monkeypatch, daemon)
    run(lab)
    practice = lab.data_dir / "knowledge_bases" / "practice"
    practice.mkdir(parents=True, exist_ok=True)
    (practice / ("ab" * 16 + ".json")).write_text("{}", encoding="utf-8")
    evidence = lab.data_dir / "knowledge_bases" / "snapshots" / ("cd" * 16)
    evidence.mkdir(parents=True)
    (evidence / "evidence.json").write_text("{\"x\": 1}", encoding="utf-8")
    storage = lab.client.get("/api/storage").json()["items"]
    knowledge = sum(item["bytes"] for item in storage if item["type"] == "knowledge")
    catalogued = sum(row["bytes"] for kind in ("practice-attempt", "thinking-run", "thinking-steps-run")
                     for row in lab.client.get(f"/api/deletions/{kind}").json())
    on_disk = sum(path.stat().st_size for path in (lab.data_dir / "knowledge_bases").rglob("*") if path.is_file())
    assert knowledge + catalogued == on_disk


def test_without_the_local_only_setting_nothing_is_sent_and_the_reason_is_given(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW))
    use(lab, monkeypatch, daemon, attested=False)
    job = run(lab)
    assert job["state"] == "failed" and job["error"]["code"] == "ollama_local_only"
    assert ("POST", "/api/chat") not in daemon.calls
    assert lab.client.get("/api/thinking").json()["runs"] == []


def test_a_missing_model_is_reported(lab, monkeypatch):
    daemon = OllamaReply(tags=[], show=dict(REAL_SHOW))
    use(lab, monkeypatch, daemon)
    job = run(lab)
    assert job["state"] == "failed" and job["error"]["code"] == "ollama_model_changed"


class Gate(httpx.AsyncByteStream):
    """A reply that sends one thinking piece, then waits until released."""

    def __init__(self):
        self.sent = threading.Event()

    async def __aiter__(self):
        import asyncio
        yield frame(thinking="Let me count")
        self.sent.set()
        while True:
            await asyncio.sleep(0.01)


def test_stop_keeps_the_text_that_arrived(lab, monkeypatch):
    gate = Gate()
    daemon = OllamaReply(show=dict(REAL_SHOW))

    def handler(request):
        if request.url.path == "/api/chat":
            daemon.payload = json.loads(request.content)
            return httpx.Response(200, stream=gate, headers={"content-type": "application/x-ndjson"})
        return daemon(request)

    use(lab, monkeypatch, handler)
    started = lab.client.post("/api/thinking/runs", json={"question_id": "letters", "model": MODEL, "digest": DIGEST,
                                                         "think": True}).json()
    assert gate.sent.wait(5)
    for _ in range(100):
        live = lab.client.get(f"/api/thinking/jobs/{started['id']}").json()
        if live["thinking"]:
            break
        time.sleep(0.01)
    assert live["thinking"] == "Let me count" and live["state"] == "running"
    # A second run is refused while this one is going.
    second = lab.client.post("/api/thinking/runs", json={"question_id": "letters", "model": MODEL, "digest": DIGEST,
                                                        "think": False})
    assert second.status_code == 409 and second.json()["error"]["code"] == "thinking_busy"
    assert lab.client.delete(f"/api/thinking/jobs/{started['id']}").json()["state"] == "stopping"
    job = finish(lab, started)
    assert job["state"] == "stopped" and job["run_id"]
    record = lab.client.get(f"/api/thinking/runs/{job['run_id']}").json()
    assert record["state"] == "stopped" and record["reply"]["thinking"] == "Let me count"
    assert record["reply"]["metrics"] is None and record["check"] is None


def test_a_damaged_record_is_refused(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=THINKING_REPLY)
    use(lab, monkeypatch, daemon)
    job = run(lab)
    path = lab.data_dir / "knowledge_bases" / "thinking" / f"{job['run_id']}.json"
    path.write_bytes(path.read_bytes().replace(b"408", b"409"))
    assert lab.client.get(f"/api/thinking/runs/{job['run_id']}").status_code == 409
    assert lab.client.get("/api/thinking").json()["runs"] == []
    assert lab.client.get("/api/thinking/runs/" + "0" * 32).status_code == 404


def test_unknown_questions_and_bad_digests_are_refused_before_any_call(lab, monkeypatch):
    daemon = OllamaReply()
    use(lab, monkeypatch, daemon)
    for body in ({"question_id": "nope", "model": MODEL, "digest": DIGEST, "think": True},
                 {"question_id": "capital", "model": MODEL, "digest": "x", "think": True}):
        assert lab.client.post("/api/thinking/runs", json=body).status_code == 422
    assert daemon.calls == []


from prerequisites import needs_local_ollama_qwen3  # noqa: E402


@needs_local_ollama_qwen3
def test_the_real_local_qwen3_thinks_only_when_asked(lab, monkeypatch):
    """Talks to the Ollama on this machine. One short lookup question, both ways."""
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)
    lab.app.state.knowledge_ollama = OllamaProvider()
    found = lab.client.post("/api/thinking/connect").json()
    model = next(item for item in found["models"] if item["model"] == "qwen3:0.6b")
    records = {}
    for think in (True, False):
        response = lab.client.post("/api/thinking/runs", json={"question_id": "capital", "model": model["model"],
                                                              "digest": model["digest"], "think": think})
        assert response.status_code == 202, response.text
        job = response.json()
        for _ in range(1200):
            job = lab.client.get(f"/api/thinking/jobs/{job['id']}").json()
            if job["state"] not in ("running", "stopping"):
                break
            time.sleep(0.1)
        assert job["state"] == "complete", job
        records[think] = lab.client.get(f"/api/thinking/runs/{job['run_id']}").json()
    assert records[True]["reply"]["thinking"].strip()
    assert records[False]["reply"]["thinking"] == ""
    # Ollama's eval_count includes the thinking tokens.
    assert records[True]["reply"]["metrics"]["eval_count"] > records[False]["reply"]["metrics"]["eval_count"]


def test_a_saved_thinking_run_is_deleted_only_after_its_preview(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=THINKING_REPLY)
    use(lab, monkeypatch, daemon)
    first, second = run(lab)["run_id"], run(lab, think=False)["run_id"]
    rows = {row["id"]: row for row in lab.client.get("/api/deletions/thinking-run").json()}
    assert set(rows) == {first, second} and rows[first]["name"].endswith("thinking on") and rows[first]["bytes"] > 0
    preview = lab.client.get(f"/api/deletions/thinking-run/{first}").json()
    assert [item["path"] for item in preview["items"]] == [f"knowledge_bases/thinking/{first}.json"]
    assert lab.client.get(f"/api/thinking/runs/{first}").status_code == 200
    assert lab.client.post(f"/api/deletions/thinking-run/{first}", json={"token": preview["token"]}).status_code == 200
    assert lab.client.get(f"/api/thinking/runs/{first}").status_code == 404
    assert lab.client.get(f"/api/thinking/runs/{second}").status_code == 200


def test_no_thinking_run_is_deleted_while_one_is_in_progress(lab, monkeypatch):
    daemon = OllamaReply(show=dict(REAL_SHOW), chat=THINKING_REPLY)
    use(lab, monkeypatch, daemon)
    saved = run(lab)["run_id"]
    preview = lab.client.get(f"/api/deletions/thinking-run/{saved}").json()
    monkeypatch.setattr(lab.app.state.thinking_runs, "active", lambda: {"id": "x", "state": "running"})
    refused = lab.client.post(f"/api/deletions/thinking-run/{saved}", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    assert lab.client.get(f"/api/thinking/runs/{saved}").status_code == 200
