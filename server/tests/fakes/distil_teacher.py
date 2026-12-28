"""A scripted distillation teacher for the fake Ollama, built from copies of real replies.

Labelling replies are the real `qwen3:1.7b` replies recorded in phase 1
(`fixtures/distil/teacher_replies.json`), with the label changed where a test needs another:
at the answer position the token of the recorded label and the token of the wanted one swap
places (so the wanted label carries the recorded probability), and the content names the
wanted label. Every other byte is the real reply's. Generation replies are the real replies
recorded in phase 2 (`fixtures/distil/generation_replies.json`) when a test asks for one,
or a reply of the same shape around lines a test gives.
"""

import copy
import json
from pathlib import Path

FIXTURES = Path(__file__).parent.parent / "fixtures" / "distil"
LABELLING = json.loads((FIXTURES / "teacher_replies.json").read_text(encoding="utf-8"))


def _recorded(label: str | None, uncertain: bool) -> dict:
    """A recorded temperature-0 reply: one for `label` when there is one, the least certain when asked."""
    replies = [entry for entry in LABELLING["replies"] if entry["temperature"] == 0]
    if uncertain:
        return min(replies, key=lambda entry: entry["expected"]["top_p"])
    for entry in replies:
        if entry["expected"]["label"] == label and entry["expected"]["top_p"] >= 0.9:
            return entry
    return replies[0]  # "is the cistern tank safe to drink": water, certain


def _first_token(label: str) -> str:
    return "h" if label == "hazard" else label  # the real teacher writes "h" then "azard"


def label_reply(label: str, *, uncertain: bool = False) -> dict:
    """A real labelling reply, its label changed to `label` (and certain, unless `uncertain`)."""
    entry = _recorded(label, uncertain)
    body = json.loads(entry["reply"])
    recorded = entry["expected"]["label"]
    if recorded == label:
        return body
    if "hazard" in (label, recorded):
        # The recorded hazard reply's value is two tokens; build the wanted label's from a one-token reply.
        if label == "hazard":
            body = json.loads(_recorded("hazard", False)["reply"])
            return body
        entry = _recorded("water", False)
        body = json.loads(entry["reply"])
        recorded = "water"
    body = copy.deepcopy(body)
    old, new = _first_token(recorded), _first_token(label)
    answer = body["logprobs"][4]

    def swap(alternative):
        text = bytes(alternative["bytes"]).decode("utf-8")
        if text == old:
            text = new
        elif text == new:
            text = old
        else:
            return alternative
        return {**alternative, "token": text, "bytes": list(text.encode("utf-8"))}

    swapped = swap(answer)
    body["logprobs"][4] = {**swapped, "top_logprobs": [swap(alternative) for alternative in answer["top_logprobs"]]}
    body["message"]["content"] = body["message"]["content"].replace(f'"{recorded}"', f'"{label}"')
    return body


def unreadable_reply() -> dict:
    """A labelling reply cut off before its label ends: no label can be read."""
    body = json.loads(_recorded("water", False)["reply"])
    body["message"]["content"] = '{"label": "wa'
    body["done_reason"] = "length"
    return body


def generation_reply(lines, *, eval_count: int = 80) -> dict:
    """A generation reply of the shape Ollama sends with `stream: false`, around the given lines."""
    return {"model": "qwen3:1.7b", "created_at": "2026-12-28T10:00:00Z",
            "message": {"role": "assistant", "content": "\n".join(lines)}, "done": True, "done_reason": "stop",
            "total_duration": 1_900_000_000, "load_duration": 20_000_000, "prompt_eval_count": 70,
            "prompt_eval_duration": 60_000_000, "eval_count": eval_count, "eval_duration": 1_600_000_000}


def query_of(body: dict) -> str | None:
    """The query a labelling request asks about, or None for a generation request."""
    content = body["messages"][0]["content"]
    return content.split("Query: ", 1)[1] if "format" in body and "Query: " in content else None
