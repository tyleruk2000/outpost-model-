"""The evaluation lesson's scripted replies, shared by its server tests and its end-to-end stand-in.

A helper, not a test file. `answer(body)` answers one Ollama chat body the way the
evaluation tests' stand-in for Ollama does: the template prompt's replies copy the angle
brackets ("Answer: <58>"); the other prompts' are right except at even seeds on cases whose
answer is a multiple of 3; a judge call (a lone user turn) is answered YES. Every reply is
written here by hand, so no outcome made with it is a real model's.

`test_evaluation_routes.py`, `test_evaluation_fixture.py` (which makes the web fixture) and
`ollama_fake_process.py` (the end-to-end suite's stand-in, through `e2e/fleet-processes.mjs`)
all answer through this one function, so the browser test of a whole run and the fixture
the other browser tests read are made by the same script.
"""

from modellab.evaluation.cases import shipped_set

SET = shipped_set("2026-12-28T00:00:00Z")
EXPECTED = {c["question"]: c["expected"] for c in SET["cases"]}


def reply(content):
    return {"model": "qwen3:0.6b", "message": {"role": "assistant", "content": content}, "done": True,
            "done_reason": "stop", "prompt_eval_count": 40, "eval_count": 12, "total_duration": 2_000_000_000,
            "load_duration": 1_000_000, "prompt_eval_duration": 10, "eval_duration": 20}


def answer(body):
    """The template prompt's replies copy the angle brackets; the steps prompt is right on odd seeds."""
    if body["messages"][0]["role"] == "user":  # a judge call
        return reply("YES")
    expected = EXPECTED[body["messages"][-1]["content"]]
    if "<number>" in body["messages"][0]["content"]:
        return reply(f"The plants need water.\nAnswer: <{expected}>")
    seed = body["options"]["seed"]
    return reply(f"Step one.\nAnswer: {expected if seed % 2 or expected % 3 else expected + 1}")
