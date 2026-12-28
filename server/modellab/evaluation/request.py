"""What one evaluation call sends to Ollama, and the key its reply is saved under.

A scoring call is the prompt's system text, its worked examples (each a user turn and an
assistant turn) and then the case's question, sent with `think: false` and the options
`num_ctx`, `num_predict`, `seed` and `temperature`. A judge call is one user turn (the
judge prompt filled in), and the pairwise judge also sends Ollama's `format`: a JSON
schema that allows only `{"choice": "A"}` or `{"choice": "B"}`.

**The key** follows the gateway's rules (`agents/gateway/request.py`) exactly: the SHA-256
of the canonical JSON (keys sorted, no spaces, UTF-8, `ensure_ascii=False`) of the model,
its digest, the messages exactly, the options as sent and `think` as sent; a field left
out is not the same as a field given at Ollama's default. This module has its own copy
because the gateway refuses `format`, which the pairwise judge needs: `format`, when sent,
is in the key too. A test asserts that for every body the gateway accepts the two keys
are equal. So the key is (model, prompt, case, seed) and every other setting that can
change the reply.
"""

import hashlib
import json

SCORE_NUM_CTX = 2048
NUM_PREDICT = 256  # a scoring call's default; 128 to 512 allowed
NUM_PREDICT_CHOICES = (128, 256, 384, 512)
JUDGE_NUM_CTX = 4096
JUDGE_NUM_PREDICT = 8
# The pairwise judge's structured output: only "A" or "B" (as `agents/team.py` sends its schema).
PAIR_SCHEMA = {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B"]}},
               "required": ["choice"]}


def _body(model: str, messages: list[dict], options: dict, format: dict | None) -> dict:
    body = {"model": model, "messages": messages, "stream": False, "think": False, "options": options}
    if format is not None:
        body["format"] = format
    return body


def score_body(model: str, prompt: dict, case: dict, *, seed: int, temperature: float,
               num_predict: int = NUM_PREDICT) -> dict:
    """The body of one scoring call: system text, worked examples, then the case's question."""
    messages = [{"role": "system", "content": prompt["system"]}]
    for example in prompt.get("examples") or []:
        messages.append({"role": "user", "content": example["question"]})
        messages.append({"role": "assistant", "content": example["reply"]})
    messages.append({"role": "user", "content": case["question"]})
    options = {"num_ctx": SCORE_NUM_CTX, "num_predict": num_predict, "seed": seed, "temperature": temperature}
    return _body(model, messages, options, None)


def judge_body(model: str, text: str, *, seed: int, temperature: float, format: dict | None = None) -> dict:
    """The body of one judge call: the judge prompt, filled in, as one user turn."""
    options = {"num_ctx": JUDGE_NUM_CTX, "num_predict": JUDGE_NUM_PREDICT, "seed": seed,
               "temperature": temperature}
    return _body(model, [{"role": "user", "content": text}], options, format)


def body_bytes(body: dict) -> bytes:
    """The exact bytes sent to Ollama, serialised as the gateway sends its bodies."""
    return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def canonical(body: dict, digest: str | None) -> bytes:
    """The canonical bytes of everything in `body` that can change the reply, by the gateway's rules.

    `stream` is left out (always false), as the gateway leaves it out."""
    value = {"model": body["model"], "digest": digest,
             "messages": [{"role": m["role"], "content": m["content"]} for m in body["messages"]]}
    for name in ("options", "think", "format"):
        if name in body:
            value[name] = body[name]
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def key(body: dict, digest: str | None) -> str:
    """The reply store's key: the SHA-256 of `canonical`, in hex."""
    return hashlib.sha256(canonical(body, digest)).hexdigest()
