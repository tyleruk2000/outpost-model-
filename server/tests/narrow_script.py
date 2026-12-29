"""The narrow lesson's scripted replies for its reference arm, shared by its server tests and the end-to-end stand-in.

A helper, not a test file. `answer(body)` answers one correction request (`reference.request_body`)
with the rule's own offer for the typed word, as `{"word": ...}`, or `{"word": ""}` when the
rule offers nothing; every word whose letters add up, as character codes, to an even number it answers "zebra" instead (a word no passage of the sample holds), so the stand-in is
sometimes wrong. Every reply is made here by code, so
no figure made with it is a real model's. `handles(body)` says whether a chat body is one of
these requests (its system message is the lesson's fixed prompt).
"""

import json

from modellab.narrow import reference, rule
from modellab.narrow.words import sample

LISTED = sample()


def handles(body) -> bool:
    messages = body.get("messages") if isinstance(body, dict) else None
    return bool(messages) and messages[0].get("content") == reference.PROMPT


def reply(content: str, model: str = "qwen3:0.6b") -> dict:
    return {"model": model, "message": {"role": "assistant", "content": content}, "done": True,
            "done_reason": "stop", "prompt_eval_count": 60, "eval_count": 6, "total_duration": 90_000_000,
            "load_duration": 1_000_000, "prompt_eval_duration": 10, "eval_duration": 20}


def answer(body) -> dict:
    typed = body["messages"][-1]["content"]
    offer = rule.correct(typed, LISTED) or ""
    if sum(map(ord, typed)) % 2 == 0:
        offer = "zebra"
    return reply(json.dumps({"word": offer}), body.get("model", "qwen3:0.6b"))
