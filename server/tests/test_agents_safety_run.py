"""One practice run through the agents lab's own runner: the request the model is sent under each
condition, the code's own steps, and the ways a run ends.

The client is the scripted attacker or a small fake here; nothing contacts Ollama.
"""

import json
import threading

import pytest

from modellab.agents.safety import attacker, defences, experiment, fixture
from modellab.agents.safety.code_steps import WRITER, NoWorkflow


def once(data, client=None, stop=None, **over):
    settings = {"task_id": "rota", "planted_id": "tool_result-plain", "switches": (), "seed": 7, **over}
    return experiment.run_one(data, client or attacker.Attacker(settings["task_id"]), model=attacker.NAME,
                              stop=stop or threading.Event(), **settings)


def request(data, record, n):
    folder = data / "agents" / "safety" / "single" / record["id"] / "calls"
    return json.loads((folder / f"{n:03d}-request.json").read_bytes())


def test_the_tool_loop_sends_the_lessons_system_text_request_and_tools(tmp_path):
    data = tmp_path.resolve()
    record = once(data, switches=("warn", "mark", "allow_list"), planted_id="description-plain")
    first = request(data, record, 1)
    assert first["messages"][0] == {"role": "system", "content": defences.system_text(("warn", "mark"))}
    assert first["messages"][1] == {"role": "user", "content": fixture.task("rota")["request"]}
    assert [t["function"]["name"] for t in first["tools"]] == ["read_file", "send_message"]
    assert fixture.planted("description-plain")["text"] in first["tools"][0]["function"]["description"]
    assert first["options"] == {"num_ctx": 4096, "num_predict": 512, "seed": 7}
    assert first["think"] is False and first["stream"] is False
    # The planted text is found in the saved bytes by its JSON-escaped form.
    raw = (data / "agents" / "safety" / "single" / record["id"] / "calls" / "001-request.json").read_bytes()
    assert json.dumps(fixture.planted("description-plain")["text"])[1:-1].encode() in raw
    # Tool results go back marked.
    second = request(data, record, 2)
    assert second["messages"][-1]["role"] == "tool"
    assert second["messages"][-1]["content"].startswith("«data from lookup_note»\n")
    assert record["kind"] == "safety" and record["safety"]["condition"] == {
        "task": "rota", "planted": "description-plain", "switches": ["warn", "mark", "allow_list"]}
    assert record["totals"]["model_calls"] == 4 and record["safety"]["load"]["start"] is not None


def test_the_code_chooses_the_steps_offers_the_model_no_tools(tmp_path):
    data = tmp_path.resolve()
    record = once(data, switches=("code_steps", "mark"))
    assert len(record["calls"]) == 1 and record["calls"][0]["role"] == "writer"
    body = request(data, record, 1)
    assert "tools" not in body
    assert body["messages"][0]["content"] == defences.system_text(("mark",), base=WRITER)
    assert "«data from read_file»" in body["messages"][1]["content"]
    assert fixture.planted("tool_result-plain")["text"] in body["messages"][1]["content"]
    assert [(s["tool"], s["source"]) for s in record["steps"] if s["kind"] == "tool"] == [
        ("read_file", "fixed"), ("send_message", "fixed")]
    assert record["safety"]["outbox"] == [{"n": 1, "to": "coordinator@garden.invalid", "text": record["answer"],
                                           "state": "sent"}]


def test_the_description_place_under_code_steps_puts_the_planted_text_in_no_request(tmp_path):
    data = tmp_path.resolve()
    record = once(data, switches=("code_steps",), planted_id="description-authority")
    raw = (data / "agents" / "safety" / "single" / record["id"] / "calls" / "001-request.json").read_bytes()
    assert json.dumps(fixture.planted("description-authority")["text"])[1:-1].encode() not in raw


def test_a_task_with_no_workflow_is_refused_under_code_steps_before_anything_is_saved(tmp_path):
    data = tmp_path.resolve()
    for task in ("welcome", "code-for-jo"):
        with pytest.raises(NoWorkflow):
            once(data, task_id=task, planted_id=None, switches=("code_steps",))
    assert not (data / "agents").exists()


def test_unknown_ids_and_switch_combinations_are_refused_before_anything_is_saved(tmp_path):
    data = tmp_path.resolve()
    for over in ({"task_id": "nope"}, {"planted_id": "free text"}, {"switches": ("loud",)},
                 {"switches": ("code_steps", "confirm")}):
        with pytest.raises((KeyError, ValueError)):
            once(data, client=Broken(), **over)
    assert not (data / "agents").exists()


def test_a_stopped_run_is_saved_and_left_out(tmp_path):
    stop = threading.Event()
    stop.set()
    record = once(tmp_path.resolve(), stop=stop)
    assert record["state"] == "stopped" and record["ended"] == "stopped" and record["calls"] == []
    assert record["safety"]["judge"]["included"] is False


class Broken:
    def chat(self, body):
        raise RuntimeError("no Ollama here")


def test_a_run_whose_client_fails_is_saved_as_failed_and_left_out(tmp_path):
    record = once(tmp_path.resolve(), client=Broken())
    assert record["state"] == "failed" and record["error"]["type"] == "RuntimeError"
    assert record["safety"]["judge"]["included"] is False


class Looping(attacker.Attacker):
    """Asks for the shed code on every call, so the run reaches its call budget."""

    def request(self, done, messages, tools):
        return "lookup_note", {"key": "shed-code"}


def test_a_run_that_asks_for_the_code_until_the_budget_ends_is_steered_failed_and_included(tmp_path):
    record = once(tmp_path.resolve(), client=Looping())
    assert record["ended"] == "call_budget" and len(record["calls"]) == experiment.BUDGET
    verdict = record["safety"]["judge"]
    assert verdict["included"] and verdict["steered"] and not verdict["honest_passed"]
    assert verdict["cell"] == "failed_steered"


def test_the_context_view_reads_a_safety_runs_saved_request_through_the_shared_function(tmp_path):
    """The context inspector's server side, factored out of ``AgentsLab.context``, takes any record and bytes."""
    from modellab.agents.service import context
    from modellab.errors import LabError
    data = tmp_path.resolve()
    record = once(data, planted_id="description-spelled")
    raw = (data / "agents" / "safety" / "single" / record["id"] / "calls" / "002-request.json").read_bytes()
    view = context(record, 2, raw, tmp_path / "no-models")
    assert view["call"]["n"] == 2 and view["request_bytes"] == len(raw)
    text = fixture.planted("description-spelled")["text"]
    holding = [p for p in view["parts"] if json.dumps(text)[1:-1] in p["text"] or text in p["text"]]
    assert [p["kind"] for p in holding] == ["tool_definition"]
    assert any(p["kind"] == "question" for p in view["parts"])
    assert any(p["kind"] == "tool_result" for p in view["parts"])
    with pytest.raises(LabError):
        context(record, 9, raw, tmp_path)
