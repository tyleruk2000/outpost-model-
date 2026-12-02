"""Check the executed offline host trace against its exact authored bodies."""

from pathlib import Path
import json
import runpy

ROOT = Path(__file__).resolve().parents[2]


def test_read_only_context_trace_keeps_the_earlier_turn_and_actual_tool_result():
    sample = runpy.run_path(str(ROOT / "examples/context/request_trace.py"))
    trace = sample["build_trace"]()
    first, second = trace["exchanges"]
    before = json.loads(first["request"])
    after = json.loads(second["request"])
    proposal = json.loads(first["response"])["message"]["tool_calls"][0]
    result = json.loads(after["messages"][-1]["content"])
    assert before["messages"] == after["messages"][:-2]
    assert before["messages"][1]["content"] == "Use the Falcon note for the next question."
    assert before["messages"][-1]["content"] == "How many servers does it use?"
    assert before["tools"] == after["tools"]
    assert after["messages"][-2]["tool_calls"] == [proposal]
    assert after["messages"][-1]["tool_name"] == "read_register"
    assert result == trace["tool_read"] == {"record": "Falcon register", "text": "Falcon uses three servers."}
    assert trace["source"]["text"] == result["text"]
    assert "scripted" in trace["evidence"]
    assert [row["request_bytes"] for row in trace["exchanges"]] == [574, 823]
    assert [row["response_bytes"] for row in trace["exchanges"]] == [165, 109]
    for exchange in trace["exchanges"]:
        request = json.loads(exchange["request"])
        assert exchange["message_content_bytes"] == [
            len(message["content"].encode("utf-8")) for message in request["messages"]
        ]
        for side in ["request", "response"]:
            assert len(exchange[side].encode("utf-8")) == exchange[f"{side}_bytes"]
        response = json.loads(exchange["response"])
        assert "prompt_eval_count" not in response and "eval_count" not in response
    assert json.loads(second["response"])["message"]["content"] == "Falcon uses three servers [1]."
