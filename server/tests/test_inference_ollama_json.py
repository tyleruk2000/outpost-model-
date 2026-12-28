"""Section 9's Ollama row (lab-asr.3, phase 7): the record cards asked of a local Qwen3, without and with a schema.

Against the scripted fake daemon (`fakes/ollama.py`). What is checked: opening the screen
contacts nothing; Look sends no generation; each request is the one the module says, the two
ways differing only in `format`; the checks are section 9's own; refusals are named; Stop
ends the row; and the row, a section and a bench refuse each other.
"""

import json
import threading

import httpx
import pytest

from fakes.ollama import FakeOllama, tag
from modellab.hosts import PAGE_HEADER
from modellab.inference import cards, ollama_json

PAGE = {PAGE_HEADER: "1"}
MODEL = "qwen3:0.6b"
SHOW = {"capabilities": ["completion", "thinking"]}


def answer(content: str) -> dict:
    """One whole (not streamed) chat reply as Ollama sends it with `stream: false`."""
    return {"model": MODEL, "message": {"role": "assistant", "content": content}, "done": True,
            "done_reason": "stop", "eval_count": 12, "prompt_eval_count": 40, "eval_duration": 90_000_000,
            "total_duration": 150_000_000}


def by_way(body: dict) -> dict:
    """The schema way writes the card's record; the plain way writes it in a Markdown fence."""
    text = body["messages"][0]["content"]
    name = text.split("Name: ")[1].split(".")[0]
    count = int(text.split("Count: ")[1].split(".")[0])
    record = json.dumps({"name": name, "count": count})
    return answer(record if "format" in body else f"```json\n{record}\n```")


@pytest.fixture
def row(lab, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)

    def use(fake):
        lab.app.state.inference_ollama.transport = httpx.MockTransport(fake)
        return fake
    return use


def _finish(lab, job_id: str) -> dict:
    lab.app.state.inference_ollama.wait(30)
    return lab.client.get(f"/api/inference/ollama/jobs/{job_id}").json()


def _start(lab, **body):
    return lab.client.post("/api/inference/ollama/jobs", json={"model": MODEL, **body}, headers=PAGE)


# The pure parts.

def test_the_schema_names_exactly_the_record_keys_and_kinds():
    assert ollama_json.schema() == {"type": "object", "properties": {"name": {"type": "string"},
                                                                      "count": {"type": "integer"}},
                                    "required": ["name", "count"], "additionalProperties": False}


def test_the_two_requests_differ_only_in_format():
    card = cards.card("Ada", 3)
    plain = ollama_json.request_body(MODEL, card, seed=4, temperature=1.0, num_predict=64, way="plain")
    schema = ollama_json.request_body(MODEL, card, seed=4, temperature=1.0, num_predict=64, way="schema")
    assert plain == {"model": MODEL, "messages": [{"role": "user", "content": ollama_json.INSTRUCTION
                                                   + "\n\nName: Ada. Count: 3.\nJSON: "}],
                     "stream": False, "think": False, "options": {"seed": 4, "temperature": 1.0, "num_predict": 64}}
    assert {key: value for key, value in schema.items() if key != "format"} == plain
    assert schema["format"] == ollama_json.schema()
    with pytest.raises(ValueError):
        ollama_json.request_body(MODEL, card, seed=0, temperature=1.0, num_predict=64, way="json")


@pytest.mark.parametrize(("content", "expected"), [
    ('{"name": "Ada", "count": 3}', {"valid": True, "whole": True, "shaped": True, "right": True}),
    ('  {"name":"Ada","count":3} and more', {"valid": True, "whole": False, "shaped": True, "right": True}),
    ('{"name": "Ada", "count": 4}', {"valid": True, "whole": True, "shaped": True, "right": False}),
    ('{"name": "Ada", "count": 3.0}', {"valid": True, "whole": True, "shaped": False, "right": False}),
    ('{"name": "Ada"}', {"valid": True, "whole": True, "shaped": False, "right": False}),
    ('```json\n{"name": "Ada", "count": 3}\n```', {"valid": False, "whole": False, "shaped": False, "right": False}),
    ("3 apples", {"valid": False, "whole": False, "shaped": False, "right": False}),
    ("", {"valid": False, "whole": False, "shaped": False, "right": False}),
])
def test_the_checks_are_section_9s_own(content, expected):
    assert ollama_json.check(content, {"name": "Ada", "count": 3}) == expected


def test_the_tally_counts_each_way_and_the_counts_nest():
    replies = [{"plain": {"checks": ollama_json.check(text, {"name": "Ada", "count": 3})},
                "schema": {"checks": ollama_json.check('{"name":"Ada","count":3}', {"name": "Ada", "count": 3})}}
               for text in ('{"name":"Ada","count":3}', '{"name":"Bo","count":3}', "no")]
    assert ollama_json.tally(replies) == {
        "plain": {"replies": 3, "valid": 2, "whole": 2, "shaped": 2, "right": 1},
        "schema": {"replies": 3, "valid": 3, "whole": 3, "shaped": 3, "right": 3}}


@pytest.mark.parametrize("body", [
    {"model": "llama3:8b"}, {"model": MODEL, "cards": 0}, {"model": MODEL, "cards": 33},
    {"model": MODEL, "temperature": 2.5}, {"model": MODEL, "num_predict": 0}, {"model": MODEL, "seed": 1},
    {"model": MODEL, "cards": True},
])
def test_a_bad_setting_is_refused_before_anything_is_sent(body):
    with pytest.raises(Exception) as refused:
        ollama_json.check_body(body)
    assert refused.value.status == 422


# Through the routes.

def test_opening_the_screen_asks_ollama_nothing(lab, row):
    fake = row(FakeOllama(show=SHOW, script=by_way))
    setup = lab.client.get("/api/inference/setup").json()
    assert setup["ollama"]["tags"] == list(ollama_json.TAGS)
    assert setup["ollama"]["latest"] is None and setup["ollama"]["busy"] is False
    assert setup["ollama"]["instruction"] == ollama_json.INSTRUCTION
    assert fake.requests == []


def test_only_the_labs_own_page_may_look_or_ask(lab, row):
    fake = row(FakeOllama(show=SHOW, script=by_way))
    assert lab.client.post("/api/inference/ollama/look").status_code == 403
    assert lab.client.post("/api/inference/ollama/jobs", json={"model": MODEL}).status_code == 403
    assert fake.requests == []


def test_look_lists_the_lessons_tags_that_are_installed_and_sends_no_generation(lab, row):
    fake = row(FakeOllama(models=["qwen3:1.7b", "llama3:8b", tag(MODEL, digest="a" * 64)], show=SHOW))
    found = lab.client.post("/api/inference/ollama/look", headers=PAGE).json()
    assert [entry["name"] for entry in found["installed"]] == [MODEL, "qwen3:1.7b"]
    assert found["installed"][0]["digest"] == "a" * 64
    assert found["version"] == "0.40.16" and found["local_only_attested"] is True
    assert "/api/chat" not in fake.requests


def test_a_row_asks_each_card_both_ways_and_counts_with_section_9s_checks(lab, row):
    fake = row(FakeOllama(show=SHOW, script=by_way))
    started = _start(lab, cards=3, temperature=0.5, num_predict=40)
    assert started.status_code == 200, started.text
    done = _finish(lab, started.json()["job_id"])
    assert done["state"] == "completed", done
    result = done["result"]
    made = cards.cards(seed=0, count=3)
    # Plain then schema for each card, in order, with the card's index as the seed.
    assert len(fake.chats) == 6
    for index, sent in enumerate(fake.chats):
        card, way = made[index // 2], ollama_json.WAYS[index % 2]
        assert sent == ollama_json.request_body(MODEL, card, seed=index // 2, temperature=0.5, num_predict=40, way=way)
    assert result["tally"] == {"plain": {"replies": 3, "valid": 0, "whole": 0, "shaped": 0, "right": 0},
                               "schema": {"replies": 3, "valid": 3, "whole": 3, "shaped": 3, "right": 3}}
    assert result["model"] == MODEL and result["digest"] == "d" * 64 and result["ollama_version"] == "0.40.16"
    assert result["settings"] == {"model": MODEL, "cards": 3, "temperature": 0.5, "num_predict": 40}
    assert result["replies"][0]["schema"]["eval_count"] == 12
    assert result["example_request"]["format"] == ollama_json.schema()
    # The digest is read before the first call and after the last.
    assert fake.requests[-1] == "/api/show" and fake.requests.count("/api/tags") == 2
    latest = lab.client.get("/api/inference/setup").json()["ollama"]["latest"]
    assert latest == {"id": started.json()["job_id"], "state": "completed"}


def test_a_model_that_changed_during_the_row_is_refused(lab, row):
    fake = FakeOllama(show=SHOW)

    def swap(body):
        fake.models = [tag(MODEL, digest="e" * 64)]
        return by_way(body)
    fake.script = swap
    row(fake)
    done = _finish(lab, _start(lab, cards=1).json()["job_id"])
    assert done["state"] == "failed" and done["error"]["code"] == "inference_ollama_changed"
    assert "result" not in done


def test_a_missing_tag_and_a_refusal_are_named(lab, row):
    row(FakeOllama(models=["qwen3:1.7b"], show=SHOW, script=by_way))
    done = _finish(lab, _start(lab).json()["job_id"])
    assert done["error"]["code"] == "inference_ollama_missing"
    row(FakeOllama(show=SHOW, script=lambda body: httpx.Response(400, json={"error": "model is too large"})))
    done = _finish(lab, _start(lab).json()["job_id"])
    assert done["error"]["code"] == "inference_ollama_refused" and "model is too large" in done["error"]["message"]


def test_without_the_local_only_setting_no_reply_is_asked(lab, row, monkeypatch):
    fake = row(FakeOllama(show=SHOW, script=by_way))
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    done = _finish(lab, _start(lab).json()["job_id"])
    assert done["state"] == "failed" and fake.chats == []


def test_stop_ends_the_row_after_the_reply_being_written_and_keeps_nothing(lab, row):
    entered, release = threading.Event(), threading.Event()

    def slow(body):
        entered.set()
        release.wait(10)
        return by_way(body)
    row(FakeOllama(show=SHOW, script=slow))
    job_id = _start(lab, cards=4).json()["job_id"]
    assert entered.wait(10)
    lab.client.post(f"/api/inference/ollama/jobs/{job_id}/stop")
    release.set()
    done = _finish(lab, job_id)
    assert done["state"] == "cancelled" and "result" not in done


def test_the_row_and_a_section_refuse_each_other(lab, row, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def slow(body):
        entered.set()
        release.wait(10)
        return by_way(body)
    row(FakeOllama(show=SHOW, script=slow))
    job_id = _start(lab, cards=1).json()["job_id"]
    assert entered.wait(10)
    try:
        assert lab.app.state.inference.excluded() == "Ollama is answering the Inside a reply row"
        assert lab.app.state.edge.excluded() == "Ollama is answering the Inside a reply row"
        assert _start(lab).json()["error"]["code"] == "inference_ollama_busy"
    finally:
        release.set()
        _finish(lab, job_id)
    monkeypatch.setattr(lab.app.state.inference, "busy", lambda: True)
    refused = _start(lab)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "inference_excluded"
    assert "Inside a reply section is being measured" in refused.json()["error"]["message"]


def test_ollama_absent_is_named_for_look_and_for_the_row(lab, row):
    row(FakeOllama(running=False))
    looked = lab.client.post("/api/inference/ollama/look", headers=PAGE)
    assert looked.status_code >= 400 and looked.json()["error"]["message"]
    done = _finish(lab, _start(lab).json()["job_id"])
    assert done["state"] == "failed" and done["error"]["message"] and "result" not in done


def test_a_reply_too_slow_is_named_and_keeps_nothing(lab, row):
    def slow(body):
        raise httpx.ReadTimeout("no answer")
    fake = row(FakeOllama(show=SHOW, script=slow))
    done = _finish(lab, _start(lab, cards=2).json()["job_id"])
    assert done["state"] == "failed" and done["error"]["message"] and "result" not in done
    assert len(fake.chats) <= 1


@pytest.mark.parametrize("reply", [httpx.Response(200, text="not json"),
                                   httpx.Response(200, json={"done": True}),
                                   httpx.Response(200, json={"message": {"content": 3}})])
def test_a_reply_the_lab_cannot_read_is_refused_not_counted(lab, row, reply):
    row(FakeOllama(show=SHOW, script=lambda body: reply))
    done = _finish(lab, _start(lab, cards=2).json()["job_id"])
    assert done["state"] == "failed" and done["error"]["code"] == "inference_ollama_unreadable"
    assert "result" not in done


def test_the_lab_is_busy_and_refuses_a_reset_while_the_row_is_asked(lab, row):
    """The row's thread is named "inference-ollama", which a reset already refuses (`reset_data.WRITER_PREFIXES`)."""
    entered, release = threading.Event(), threading.Event()

    def slow(body):
        entered.set()
        release.wait(10)
        return by_way(body)
    row(FakeOllama(show=SHOW, script=slow))
    job_id = _start(lab, cards=1).json()["job_id"]
    assert entered.wait(10)
    try:
        assert lab.client.get("/api/system").json()["activity"]["busy"] is True
        from modellab.reset_data import _assert_idle
        from modellab.errors import LabError
        with pytest.raises(LabError) as refused:
            _assert_idle(lab.app.state)
        assert refused.value.code == "reset_busy"
    finally:
        release.set()
        _finish(lab, job_id)
    assert lab.app.state.inference_ollama.busy() is False
