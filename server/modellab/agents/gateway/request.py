"""What the gateway accepts, and what makes two requests "the same".

The front door takes an Ollama chat body. Every field it accepts can change the reply, so
every one is in the cache key; a field it does not accept is refused, never ignored, so
nothing that changes the reply can be left out of the key by accident (``tools``,
``format``, ``images``, ``keep_alive``, ``stream: true`` and any unknown field, at the top
level, in ``options`` or in a message).

The cache key is the SHA-256 of the canonical JSON (keys sorted, no spaces, UTF-8) of the
model the attempt goes to, its digest as recorded at Connect, the messages exactly, the
options exactly as sent and ``think`` as sent. A field left out is not the same as the
field given at Ollama's default: the gateway does not know Ollama's defaults, so
``"options": {}`` and no ``options`` are two keys, as are ``1`` and ``1.0``. Not in the
key: ``stream`` (always false), the caller and the time.
"""

import hashlib
import json
import math
import re
from dataclasses import dataclass

from modellab.errors import LabError

MAX_BODY_BYTES = 256 * 1024
MAX_MESSAGES = 32
MAX_CONTENT_CHARACTERS = 8000
MAX_MODEL_CHARACTERS = 256
ROLES = ("system", "user", "assistant")
# The agents lab's own choices (``service.CONTEXT_CHOICES``, ``runner.NUM_PREDICT``),
# repeated here so the gateway does not import the agents service.
CONTEXT_CHOICES = (1024, 2048, 4096, 8192)
MAX_NUM_PREDICT = 512
MAX_SEED = 2**31 - 1
MAX_STOPS = 4
MAX_STOP_CHARACTERS = 64
TOP_FIELDS = ("model", "messages", "stream", "think", "options")
# The fields refused by name, with the reason the page and the error give.
REFUSED = {
    "tools": "the gateway does not carry tool calls",
    "format": "a structured-output format is not part of this lesson",
    "images": "the gateway does not carry images",
    "keep_alive": "the gateway leaves how long Ollama keeps a model loaded to Ollama",
}
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def refused(field: str, why: str) -> LabError:
    return LabError("gateway_request", f"The gateway does not accept this request: {field} {why}.",
                    "Correct the field named and send it again.", 422)


@dataclass(frozen=True)
class Checked:
    """A request the gateway accepts: the fields as sent, ``options`` and ``think`` only if given."""
    model: str
    messages: tuple  # of (role, content)
    options: dict | None
    think: bool | None

    def body(self, model: str) -> bytes:
        """The exact bytes sent to Ollama for an attempt to ``model``: always ``stream: false``."""
        value = {"model": model, "messages": [{"role": r, "content": c} for r, c in self.messages], "stream": False}
        if self.think is not None:
            value["think"] = self.think
        if self.options is not None:
            value["options"] = self.options
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _unique(items):
    found = {}
    for key, value in items:
        if key in found:
            raise ValueError("duplicate key")
        found[key] = value
    return found


def _nonfinite(_value):
    raise ValueError("non-finite number")


def _integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)) and math.isfinite(value)


def _text(field: str, value, limit: int) -> str:
    if not isinstance(value, str):
        raise refused(field, "must be text")
    if _LONE_SURROGATE.search(value):
        raise refused(field, "holds half of a UTF-16 character pair, which no UTF-8 text can carry")
    if len(value) > limit:
        raise refused(field, f"is longer than {limit:,} characters")
    return value


def _options(value) -> dict:
    if not isinstance(value, dict):
        raise refused("options", "must be an object")
    for name, item in value.items():
        field = f"options.{name}"
        if name == "num_ctx":
            if not _integer(item) or item not in CONTEXT_CHOICES:
                raise refused(field, "must be one of " + ", ".join(str(c) for c in CONTEXT_CHOICES))
        elif name == "num_predict":
            if not _integer(item) or not 1 <= item <= MAX_NUM_PREDICT:
                raise refused(field, f"must be a whole number from 1 to {MAX_NUM_PREDICT}")
        elif name == "seed":
            if not _integer(item) or not 0 <= item <= MAX_SEED:
                raise refused(field, f"must be a whole number from 0 to {MAX_SEED:,}")
        elif name == "temperature":
            if not _number(item) or not 0 <= item <= 2:
                raise refused(field, "must be a number from 0 to 2")
        elif name == "top_k":
            if not _integer(item) or not 1 <= item <= 1000:
                raise refused(field, "must be a whole number from 1 to 1000")
        elif name == "top_p":
            if not _number(item) or not 0 <= item <= 1:
                raise refused(field, "must be a number from 0 to 1")
        elif name == "stop":
            if not isinstance(item, list) or len(item) > MAX_STOPS:
                raise refused(field, f"must be a list of at most {MAX_STOPS} texts")
            for index, stop in enumerate(item):
                if not _text(f"{field}[{index}]", stop, MAX_STOP_CHARACTERS):
                    raise refused(f"{field}[{index}]", "must not be empty")
        else:
            raise refused(field, "is not an option the gateway accepts (num_ctx, num_predict, seed, "
                                 "temperature, top_k, top_p, stop)")
    return value


def check(raw: bytes) -> Checked:
    """The body's fields checked against what the gateway accepts; 422 naming the field otherwise."""
    if len(raw) > MAX_BODY_BYTES:
        raise refused("the body", f"is larger than {MAX_BODY_BYTES // 1024} KiB")
    try:
        body = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_nonfinite)
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise refused("the body", "must be one JSON object, in UTF-8, with no key given twice") from None
    if not isinstance(body, dict):
        raise refused("the body", "must be one JSON object")
    for name in body:
        if name in REFUSED:
            raise refused(name, REFUSED[name])
        if name not in TOP_FIELDS:
            raise refused(name, "is not a field the gateway accepts (model, messages, stream, think, options)")
    if body.get("stream", False) is not False:
        raise refused("stream", "must be false: the gateway does not carry streamed replies")
    if "model" not in body:
        raise refused("model", "is missing")
    model = _text("model", body["model"], MAX_MODEL_CHARACTERS)
    if "messages" not in body:
        raise refused("messages", "is missing")
    messages = body["messages"]
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
        raise refused("messages", f"must be a list of 1 to {MAX_MESSAGES} messages")
    kept = []
    for index, message in enumerate(messages):
        field = f"messages[{index}]"
        if not isinstance(message, dict):
            raise refused(field, "must be an object")
        for name in message:
            if name not in ("role", "content"):
                raise refused(f"{field}.{name}", "is not a message field the gateway accepts (role, content)")
        if message.get("role") not in ROLES:
            raise refused(f"{field}.role", "must be system, user or assistant")
        if "content" not in message:
            raise refused(f"{field}.content", "is missing")
        kept.append((message["role"], _text(f"{field}.content", message["content"], MAX_CONTENT_CHARACTERS)))
    think = body.get("think")
    if "think" in body and not isinstance(think, bool):
        raise refused("think", "must be true or false")
    options = _options(body["options"]) if "options" in body else None
    return Checked(model, tuple(kept), options, think)


# [excerpt: gateway_key]
def _canonical_value(checked: Checked, model: str, digest: str | None) -> dict:
    value = {"model": model, "digest": digest,
             "messages": [{"role": r, "content": c} for r, c in checked.messages]}
    if checked.options is not None:
        value["options"] = checked.options
    if checked.think is not None:
        value["think"] = checked.think
    return value


def canonical(checked: Checked, model: str, digest: str | None) -> bytes:
    """The canonical bytes of everything that can change the reply of an attempt to ``model``."""
    return json.dumps(_canonical_value(checked, model, digest), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def key(checked: Checked, model: str, digest: str | None) -> str:
    """The cache key: the SHA-256 of ``canonical``, in hex."""
    return hashlib.sha256(canonical(checked, model, digest)).hexdigest()
# [/excerpt]


def difference(a: bytes, b: bytes) -> list[str]:
    """The fields in which two canonical bodies differ, such as ``messages[1].content``."""
    found: list[str] = []

    def walk(left, right, path):
        if isinstance(left, dict) and isinstance(right, dict):
            for name in sorted(set(left) | set(right)):
                inner = f"{path}.{name}" if path else name
                if name not in left or name not in right:
                    found.append(inner)
                else:
                    walk(left[name], right[name], inner)
        elif isinstance(left, list) and isinstance(right, list):
            for index in range(max(len(left), len(right))):
                inner = f"{path}[{index}]"
                if index >= len(left) or index >= len(right):
                    found.append(inner)
                else:
                    walk(left[index], right[index], inner)
        elif type(left) is not type(right) or left != right:
            found.append(path)

    walk(json.loads(a), json.loads(b), "")
    return found
