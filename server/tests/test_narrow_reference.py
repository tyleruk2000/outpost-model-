"""The narrow lesson's prompted reference arm (lab-6t3, phase 5), against the scripted stand-in for Ollama.

The stand-in (`fakes/ollama.py` answering with `narrow_script.answer`) is not a model, so no
figure here means anything; what is checked is the path: nothing is contacted until a press,
the refusals (no local-only statement, no page header, a model not installed, Ollama not
running, a model the design does not name), the exact body of every call, that only the
development slips are ever sent, Stop between calls, and that every figure of a measurement
is worked out again from its rows by the shared statistics.
"""

import ast
import json
import socket
import time
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

import narrow_script
from fakes.ollama import FakeOllama
from modellab.evaluation import stats
from modellab.narrow import authored, examples, reference, rule
from modellab.narrow.words import sample

FEW = 8
PAGE = {"X-Modellab-Page": "1"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the narrow lesson tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


class Steered:
    def __init__(self):
        self.seconds = 0.0

    def __call__(self, body):
        if self.seconds:
            time.sleep(self.seconds)
        return narrow_script.answer(body)


@pytest.fixture
def world(lab, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    narrow = lab.app.state.narrow
    narrow._cache["cases"] = narrow.cases()[:FEW]
    script = Steered()
    fake = FakeOllama(models=["qwen3:0.6b", "qwen3:1.7b", "llama3:8b"], script=script)
    narrow.reference.transport = httpx.MockTransport(fake)
    return lab, narrow, fake, script


def wait_done(client, seconds=60.0) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        view = client.get("/api/narrow/reference").json()
        if view["running"] is None:
            return view
        time.sleep(0.02)
    raise AssertionError("timed out")


def error(reply) -> dict:
    body = reply.json()["error"]
    assert body["message"] and body["hint"], body
    return body


def test_reading_the_view_contacts_nothing_and_names_the_fixed_prompt(world):
    lab, narrow, fake, _ = world
    view = lab.client.get("/api/narrow/reference").json()
    assert fake.requests == []
    assert view["models"] == ["qwen3:0.6b", "qwen3:1.7b"] and view["cases"] == FEW
    assert view["prompt"] == reference.PROMPT and view["prompt_sha256"] == reference.prompt_sha256()
    assert view["outpost_wait_ms"] == 140 and view["listed"] is None and view["latest"] == {}


def test_connect_needs_the_pages_header_and_offers_only_the_two_named_models(world):
    lab, _, fake, _ = world
    refused = lab.client.post("/api/narrow/reference/connect")
    assert refused.status_code == 403 and error(refused)["code"] == "page_request_required" and fake.requests == []
    view = lab.client.post("/api/narrow/reference/connect", headers=PAGE).json()
    assert view["listed"]["installed"] == ["llama3:8b", "qwen3:0.6b", "qwen3:1.7b"]
    assert [m["name"] for m in view["listed"]["usable"]] == ["qwen3:0.6b", "qwen3:1.7b"]
    assert fake.chats == []  # listing sends no question


def test_every_refusal_before_a_call(world, monkeypatch):
    lab, narrow, fake, _ = world
    post = lambda body, headers=PAGE: lab.client.post("/api/narrow/reference/runs", json=body, headers=headers)  # noqa: E731
    assert post({"model": "qwen3:0.6b"}, headers={}).status_code == 403
    assert error(post({"model": "llama3:8b"}))["code"] == "narrow_reference_refused"
    assert error(post({"model": "qwen3:0.6b", "limit": FEW + 1}))["code"] == "narrow_reference_refused"
    assert error(post({"model": "qwen3:0.6b", "limit": 0}))["code"] == "narrow_reference_refused"
    fake.models.remove("qwen3:1.7b")
    missing = post({"model": "qwen3:1.7b"})
    assert missing.status_code == 404 and error(missing)["code"] == "narrow_reference_missing"
    fake.running = False
    assert error(post({"model": "qwen3:0.6b"}))["code"] == "ollama_connection"
    fake.running = True
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    before = len(fake.requests)
    local = post({"model": "qwen3:0.6b"})
    assert local.status_code == 403 and error(local)["code"] == "ollama_local_only"
    assert len(fake.requests) == before and fake.chats == []


def test_a_measurement_sends_the_fixed_body_for_each_development_slip_only(world):
    lab, narrow, fake, _ = world
    started = lab.client.post("/api/narrow/reference/runs", json={"model": "qwen3:1.7b"}, headers=PAGE)
    assert started.status_code == 202
    view = wait_done(lab.client)
    found = view["latest"]["qwen3:1.7b"]
    assert found["state"] == "complete" and found["done"] == FEW and found["of"] == FEW
    cases = narrow.reference_cases()
    warm = [case.slip for case in cases[:reference.WARM_UP]]
    sent = [body["messages"][-1]["content"] for body in fake.chats]
    assert sent == [*warm, *(case.slip for case in cases)]
    assert all(body == reference.request_body("qwen3:1.7b", typed) for body, typed in zip(fake.chats, sent))
    # Only development slips were sent: none is an authored slip or query, and none is a test word.
    protected = set(authored.protected_slips()) | set(authored.queries())
    assert sum(typed in protected for typed in sent) == 0  # counted, so a failure never prints an authored string
    assert not set(sent) & set(narrow.split().test)
    assert found["settings"]["prompt_sha256"] == reference.prompt_sha256()
    assert found["settings"]["given_word_list"] is False
    assert found["conditions"]["digest"] and found["conditions"]["load_end"] is not None


def test_every_figure_is_worked_out_again_from_the_rows(world):
    lab, _, _, _ = world
    lab.client.post("/api/narrow/reference/runs", json={"model": "qwen3:0.6b"}, headers=PAGE)
    found = wait_done(lab.client)["latest"]["qwen3:0.6b"]
    rows, summary, listed = found["rows"], found["summary"], sample()
    right = {row["id"]: row["offer"] == row["word"] for row in rows}
    rule_right = {row["id"]: rule.correct(row["slip"], listed) == row["word"] for row in rows}
    # The stand-in answers the rule's offer except where its letters add up to an even number, where it answers "zebra".
    zebra = [row for row in rows if row["offer"] == "zebra"]
    assert zebra and summary["not_offerable"] == len(zebra)
    assert summary["rate"] == json.loads(json.dumps(asdict(stats.rate(sum(right.values()), len(rows), unit="cases"))))
    assert summary["against_rule"] == json.loads(json.dumps(asdict(stats.paired_shared(right, rule_right,
                                                                                       unit="cases"))))
    assert sum(summary["said"].values()) == len(rows)
    assert sum(part["n"] for part in summary["by_kind"].values()) == len(rows)
    assert summary["wall_ms"]["n"] == len(rows) and summary["ollama_ms"]["median"] == 90.0
    assert summary["ollama_within_wait"] == len(rows)  # the stand-in reports 90 ms for every call


def test_stop_ends_between_calls_and_keeps_the_calls_answered(world):
    lab, narrow, fake, script = world
    script.seconds = 0.2
    lab.client.post("/api/narrow/reference/runs", json={"model": "qwen3:0.6b"}, headers=PAGE)
    deadline = time.monotonic() + 30
    while not (lab.client.get("/api/narrow/reference").json()["running"] or {}).get("done"):
        assert time.monotonic() < deadline
        time.sleep(0.02)
    busy = lab.client.post("/api/narrow/reference/runs", json={"model": "qwen3:1.7b"}, headers=PAGE)
    assert busy.status_code == 409 and error(busy)["code"] == "narrow_reference_busy"
    lab.client.post("/api/narrow/reference/stop")
    found = wait_done(lab.client)["latest"]["qwen3:0.6b"]
    assert found["state"] == "stopped" and 0 < found["done"] < FEW
    assert found["summary"]["n"] == found["done"]


def test_a_refused_call_fails_the_measurement_in_the_servers_words(world):
    lab, _, fake, _ = world
    fake.script = lambda body: httpx.Response(404, json={"error": "model 'qwen3:0.6b' not found"})
    lab.client.post("/api/narrow/reference/runs", json={"model": "qwen3:0.6b"}, headers=PAGE)
    found = wait_done(lab.client)["latest"]["qwen3:0.6b"]
    assert found["state"] == "failed" and found["error"]["code"] == "narrow_reference_failed"
    assert "not found" in found["error"]["message"]


def test_a_data_reset_forgets_the_latest_measurement(world):
    lab, narrow, _, _ = world
    lab.client.post("/api/narrow/reference/runs", json={"model": "qwen3:0.6b", "limit": 2}, headers=PAGE)
    assert wait_done(lab.client)["latest"]["qwen3:0.6b"]["done"] == 2
    narrow.reset()
    assert lab.client.get("/api/narrow/reference").json()["latest"] == {}


@pytest.mark.parametrize(("content", "found"), [
    ('{"word": "battery"}', ("battery", True)), ('{"word": " Battery "}', ("battery", True)),
    ('{"word": ""}', (None, True)), ('{"word": "car battery"}', (None, False)), ("battery", (None, False)),
    ('{"word": 3}', (None, False)), (None, (None, False)), ('{"word": "naïve"}', (None, False)),
])
def test_reading_the_offer_from_a_reply(content, found):
    assert reference.read_offer(content) == found


def test_the_reference_module_has_no_path_to_the_authored_test():
    tree = ast.parse(Path(reference.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported |= {alias.name for alias in node.names} | {node.module or ""}
        elif isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
    assert not imported & {"authored", "evaluate", "scoring", "modellab.narrow.authored", "modellab.narrow.evaluate"}
    source = Path(reference.__file__).read_text(encoding="utf-8")
    assert "authored_for_scoring" not in source and "authored_test" not in source


def test_a_development_slip_equal_to_a_held_out_word_is_never_sent(world):
    """The development cases leave out, where they are made, the 3 slips that are also words of queries the read
    scores (2 authored slips' strings and 1 word of a nonsense string), so a measurement on every development case
    sends none of them, warm-up included (found by code; compared by id and counted, so never printed)."""
    lab, narrow, fake, _ = world
    narrow._cache.pop("cases")  # the fixture's first few; every development case again
    every = examples.development_cases(narrow.listed(), narrow.split(), withheld=())
    held_out = authored.held_out_words()
    authored_slips = set(authored.protected_slips())
    assert sum(case.slip in held_out for case in every) == 3
    assert sum(case.slip in authored_slips for case in every) == 2
    assert [case.id for case in narrow.cases()] == [case.id for case in every if case.slip not in held_out]
    narrow._cache["cases"] = narrow.cases()[:FEW]
    assert lab.client.get("/api/narrow/reference").json()["cases"] == FEW
    lab.client.post("/api/narrow/reference/runs", json={"model": "qwen3:0.6b"}, headers=PAGE)
    found = wait_done(lab.client)["latest"]["qwen3:0.6b"]
    sent = [body["messages"][-1]["content"] for body in fake.chats]
    assert found["done"] == FEW and sent
    # Counted, so a failure never prints an authored string.
    assert sum(typed in held_out for typed in sent) == 0
    assert sum(row["slip"] in held_out for row in found["rows"]) == 0


def test_the_reference_module_reaches_the_lab_only_through_the_development_cases():
    """`Reference` is handed the lab object; the only parts of it the module uses are the development cases less the
    authored-slip strings, the word list and the load reader, none of which scores or shows an authored item."""
    tree = ast.parse(Path(reference.__file__).read_text(encoding="utf-8"))
    used = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute) and node.value.attr == "lab"}
    used |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
             and isinstance(node.value, ast.Name) and node.value.id == "lab"}
    assert used == {"reference_cases", "listed", "load"}, used


def test_the_reference_cases_are_the_development_cases_which_hold_no_held_out_word(lab):
    narrow = lab.app.state.narrow
    kept = narrow.reference_cases()
    assert [case.id for case in kept] == [case.id for case in narrow.cases()]
    assert sum(case.slip in authored.held_out_words() for case in kept) == 0
    assert len(kept) == 441  # 444 made; the 3 that are also words of queries the read scores are left out
