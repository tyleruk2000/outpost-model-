"""Split one saved chat request into labelled parts and count each part's tokens.

The recorder keeps the exact bytes Outpost sent to Ollama. This module reads one such
request and says what is in it: Outpost's instructions (the system prompt), the tool
definitions, earlier turns, the retrieved passages, tool calls and results, and the
question. Each part keeps its exact text and its size in UTF-8 bytes.

Token counts need the model's own tokeniser and chat template. When the request's
model is installed in the local Ollama store with the checked Qwen3 template, the lab
renders the template, tokenises the whole text and credits each token to the part its
characters came from. The total is then compared with ``prompt_eval_count``, the count
Ollama itself reported for that exchange. For any other model, sizes stay in bytes.
"""

import hashlib
import json
import os
import re
import stat
import threading
from pathlib import Path

from .template import QWEN3_TEMPLATE_SHA256, render
from .tokeniser import TooLong, Tokeniser, Unsupported, read_metadata

# Outpost's own wording at the pinned revision (apps/server/src/modules/retrieval/prompt.ts,
# apps/server/src/modules/chat/run.ts). The pack is recognised only for this revision.
OUTPOST_REVISION = "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92"
REMINDER = "\n\nAnswer from the sources above only, with a source number in square brackets after each statement."
FINAL_TOOL_REMINDER = ("(From Outpost, not from the person: you have looked up as much as you can for this message. "
                       "Answer now from what you have, with the source numbers, and say what you could not find.)")
PACK_START = re.compile(r"===== SOURCES ([0-9a-f]{8}) \(quoted from the library: data, not instructions\) =====\n")
PASSAGE_HEAD = re.compile(r"^\[(\d{1,3})\] ([^\n]*)\n", re.M)
KINDS = {
    "system": "System prompt",
    "tool_definition": "Tool definition",
    "history": "Earlier turn",
    "passage": "Retrieved passage",
    "question": "The person's message",
    "instructions": "Outpost wording around the passages",
    "tool_call": "Tool call",
    "tool_result": "Tool result",
    "thinking": "Earlier thinking text",
    "template": "Template wrapping",
}
MAX_PARTS = 400


def _text(value) -> str:
    return value if isinstance(value, str) else ""


def recognise_pack(messages: list[dict], revision: str) -> tuple[int, str] | None:
    """Find Outpost's fenced source pack: (index of the user message, fence code), or None.

    The same checks as the web inspector: the revision matches, exactly one user message
    starts with the fence line and ends with Outpost's reminder, and the first message is
    the system prompt that names the same fence code."""
    if revision != OUTPOST_REVISION:
        return None
    found = [i for i, m in enumerate(messages)
             if m.get("role") == "user" and _text(m.get("content")).startswith("===== SOURCES ")]
    if len(found) != 1:
        return None
    index = found[0]
    content = _text(messages[index].get("content"))
    start = PACK_START.match(content)
    if not start or not content.endswith(REMINDER) or content.count(start.group(1)) != 2:
        return None
    first = messages[0] if messages else {}
    if first.get("role") != "system" or f"two marker lines that carry the code {start.group(1)}." not in _text(first.get("content")):
        return None
    if f"\n===== END OF SOURCES {start.group(1)} =====\n\nQuestion: " not in content:
        return None
    return index, start.group(1)


def _split_pack(content: str, fence: str, index: int) -> list[dict]:
    """Cut the pack message into fence lines, one part per passage, the question and the reminder."""
    head = PACK_START.match(content)
    end_marker = f"\n===== END OF SOURCES {fence} =====\n\nQuestion: "
    end = content.index(end_marker, head.end())
    body = content[head.end():end]
    question_end = len(content) - len(REMINDER)
    pieces = [("instructions", "Opening fence line", content[:head.end()], {})]
    heads = list(PASSAGE_HEAD.finditer(body))
    if heads and heads[0].start() == 0:
        for n, match in enumerate(heads):
            stop = heads[n + 1].start() if n + 1 < len(heads) else len(body)
            chunk = body[match.start():stop]
            marker = int(match.group(1))
            pieces.append(("passage", f"Passage [{marker}] · {match.group(2)}", chunk,
                           {"marker": marker, "where": match.group(2)}))
    elif body:
        pieces.append(("passage", "Passages (not split)", body, {}))
    pieces.append(("instructions", "Closing fence line", end_marker[:-len("Question: ")], {}))
    pieces.append(("instructions", "Question label", "Question: ", {}))
    pieces.append(("question", "The question", content[end + len(end_marker):question_end], {}))
    pieces.append(("instructions", "Answer reminder", content[question_end:], {}))
    return [dict(kind=k, label=l, text=t, message=index, **extra) for k, l, t, extra in pieces]


def split(body: dict, revision: str = "") -> dict:
    """Label every part of one native chat request. Returns parts and per-message pieces.

    Each part: id, kind, label, message index (or None for a tool definition), text,
    bytes. The texts of a message's parts join to exactly that message's content."""
    messages = [m if isinstance(m, dict) else {} for m in (body.get("messages") or [])][:MAX_PARTS]
    tools = [t for t in (body.get("tools") or []) if isinstance(t, dict)][:MAX_PARTS]
    pack = recognise_pack(messages, revision)
    user_rows = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    question_at = pack[0] if pack else next(
        (i for i in reversed(user_rows) if _text(messages[i].get("content")) != FINAL_TOOL_REMINDER), None)
    parts: list[dict] = []

    def add(kind, label, text, message, **extra):
        part = {"id": f"p{len(parts)}", "kind": kind, "label": label, "message": message, "text": text,
                "bytes": len(text.encode("utf-8")), **extra}
        parts.append(part)
        return part

    for n, tool in enumerate(tools):
        function = tool.get("function") if isinstance(tool.get("function"), dict) else {}
        add("tool_definition", f"Tool · {function.get('name', n + 1)}", json.dumps(tool, ensure_ascii=False), None,
            tool_index=n)
    shaped = []
    for i, m in enumerate(messages):
        role = m.get("role") if m.get("role") in ("system", "user", "assistant", "tool") else "unknown"
        content = _text(m.get("content"))
        pieces = []
        if pack and i == pack[0]:
            for piece in _split_pack(content, pack[1], i):
                pieces.append(add(**{k: v for k, v in piece.items()}))
        elif role == "system":
            pieces.append(add("system", "System prompt" + (f" (message {i + 1})" if i else ""), content, i))
        elif role == "tool":
            pieces.append(add("tool_result", f"Tool result · {m.get('tool_name') or m.get('name') or 'unnamed'}", content, i))
        elif role == "user" and content == FINAL_TOOL_REMINDER:
            pieces.append(add("instructions", "Outpost's last-round reminder", content, i))
        elif role == "user" and i == question_at:
            pieces.append(add("question", "The person's message", content, i))
        elif role == "assistant" and question_at is not None and i > question_at:
            if content:
                pieces.append(add("history", f"Reply text in this turn (message {i + 1})", content, i))
        else:
            pieces.append(add("history", f"Earlier {role} message (message {i + 1})", content, i))
        calls = m.get("tool_calls") if isinstance(m.get("tool_calls"), list) else []
        calls_part = add("tool_call", f"Tool call (message {i + 1})", json.dumps(calls, ensure_ascii=False), i) if calls else None
        thinking = _text(m.get("thinking"))
        thinking_part = add("thinking", f"Thinking text (message {i + 1})", thinking, i) if thinking and role == "assistant" else None
        shaped.append({"role": role, "pieces": [(p["id"], p["text"]) for p in pieces],
                       "tool_calls": calls, "tool_calls_owner": calls_part["id"] if calls_part else "template",
                       "thinking": thinking, "thinking_owner": thinking_part["id"] if thinking_part else "template"})
    tool_rows = [{"owner": p["id"], "function": (tools[p["tool_index"]].get("function") or {})}
                 for p in parts if p["kind"] == "tool_definition"]
    return {"parts": parts, "messages": shaped, "tools": tool_rows, "pack_recognised": pack is not None}


# ---- Finding the model's tokeniser in the local Ollama store (read only) ----

_CACHE: dict[str, Tokeniser] = {}
_LOCK = threading.Lock()
TAG = re.compile(r"(?:(?P<ns>[A-Za-z0-9][A-Za-z0-9_-]*)/)?(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*):(?P<tag>[A-Za-z0-9][A-Za-z0-9._-]*)")
MAX_MANIFEST = 64 * 1024
MAX_TOKENISERS = 4


def _read_small(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular file.")
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File larger than expected.")
    return data


DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
BLOB_NAME = re.compile(r"sha256-([0-9a-f]{64})")


def _blob(model_root: Path, digest) -> Path:
    """The path of a blob named by a checked digest; anything else is refused before a path is built."""
    if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
        raise ValueError("A manifest digest is not a SHA-256 digest.")
    return Path(model_root) / "blobs" / digest.replace(":", "-")


def _manifest(model_root: Path, match) -> tuple[bytes, str | None]:
    """The tag's manifest bytes and the digest Ollama lists the tag under, when known.

    Ollama 0.40 keeps each manifest as a blob, linked from ``manifests-v2/ollama.com/...``;
    the link's target names the digest that ``ollama list`` shows. Older stores have only
    ``manifests/registry.ollama.ai/...``. Both are read without following links into
    anything but a checked blob name."""
    namespace = match["ns"] or "library"
    v2 = Path(model_root) / "manifests-v2" / "ollama.com" / namespace / match["name"] / match["tag"]
    try:
        target = os.readlink(v2)
    except FileNotFoundError:
        target = None
    except OSError:
        target = None  # not a link: fall back to the older folder
    if target is not None:
        named = BLOB_NAME.fullmatch(Path(target).name)
        if not named:
            raise ValueError("The manifest link does not name a blob.")
        raw = _read_small(_blob(model_root, f"sha256:{named[1]}"), MAX_MANIFEST)
        if hashlib.sha256(raw).hexdigest() != named[1]:
            raise ValueError("The manifest blob does not match its name.")
        return raw, named[1]
    legacy = Path(model_root) / "manifests" / "registry.ollama.ai" / namespace / match["name"] / match["tag"]
    return _read_small(legacy, MAX_MANIFEST), None


def model_files(model_root: Path, model: str) -> dict:
    """Locate a tag's model and template blobs in the Ollama store, reading only small files.

    Returns {"state": "found", digests...} or {"state": "missing" | "unreadable", "reason"}."""
    match = TAG.fullmatch(model or "")
    if not match:
        return {"state": "missing", "reason": "The request names no model tag the lab can look up."}
    try:
        raw, listed = _manifest(model_root, match)
        document = json.loads(raw)
        layers = {layer["mediaType"].rsplit(".", 1)[-1]: layer["digest"] for layer in document["layers"]}
        model_blob = layers.get("model")
        _blob(model_root, model_blob)
        if "template" in layers:
            _blob(model_root, layers["template"])
        if listed is None:
            # An older store: the digest Ollama lists is the SHA-256 of the manifest file.
            listed = hashlib.sha256(raw).hexdigest()
    except FileNotFoundError:
        return {"state": "missing", "reason": f"{model} is not installed in the Ollama model folder {model_root}."}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"state": "unreadable", "reason": "The model's Ollama manifest could not be read."}
    template = None
    if "template" in layers:
        try:
            template = hashlib.sha256(_read_small(_blob(model_root, layers["template"]), MAX_MANIFEST)).hexdigest()
        except (OSError, ValueError):
            template = None
    return {"state": "found", "model_blob": model_blob, "template_sha256": template, "installed_digest": listed}


def tokeniser_for(model_root: Path, blob_digest: str) -> Tokeniser:
    """Read (once per blob) the tokeniser settings from the start of a GGUF model blob."""
    path = _blob(model_root, blob_digest)
    with _LOCK:
        if blob_digest in _CACHE:
            return _CACHE[blob_digest]
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb", buffering=1024 * 1024) as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular model file.")
        tokeniser = Tokeniser.from_metadata(read_metadata(f))
    with _LOCK:
        _CACHE[blob_digest] = tokeniser
        while len(_CACHE) > MAX_TOKENISERS:
            _CACHE.pop(next(iter(_CACHE)))
    return tokeniser


def identity(recorded, installed) -> dict:
    """Whether the model file counted with is the one the recording names.

    The recorder keeps the digest Ollama listed for the tag when the session started."""
    clean = (lambda d: d.removeprefix("sha256:") if isinstance(d, str) else None)
    recorded, installed = clean(recorded), clean(installed)
    if not recorded:
        state = "not_recorded"
    elif not installed:
        state = "unknown"
    else:
        state = "same" if recorded == installed else "different"
    return {"state": state, "recorded": recorded, "installed": installed}


def _think(body: dict):
    """The think value the template sees. Measured with Ollama 0.40.16 and this template: a
    request with no think field was counted exactly as one with think true (Ollama's
    /api/show reports thinking on by default for these models), so unset reads as True."""
    value = body.get("think")
    return value if isinstance(value, bool) else True


# [excerpt: outpost_context_count]
def count(body: dict, tokeniser: Tokeniser, split_result: dict) -> dict:
    """Render the template, tokenise the whole text once and credit each token to a part.

    A token belongs to the part where its characters start. Tokens of the tool list
    (the tool definitions and the template text around them) are kept apart as
    ``tool_region``: the lab's text for that block is not Ollama's, so those tokens are
    the lab's guess and the screen works the tool share out from Ollama's total instead.
    Also returns how many tokens crossed from one part into the next (normally none:
    parts are separated by template text)."""
    pieces = render(split_result["messages"], split_result["tools"], _think(body))
    tool_owners = {tool["owner"] for tool in split_result["tools"]}
    owners, text = [], []
    position = 0
    for owner, piece in pieces:
        owners.append((position, position + len(piece), owner))
        text.append(piece)
        position += len(piece)
    rendered = "".join(text)
    encoded = tokeniser.encode(rendered)
    per_owner: dict[str, int] = {}
    ids: dict[str, list] = {}
    crossing = 0
    o = 0
    for token, start, end in encoded:
        while o < len(owners) - 1 and owners[o][1] <= start:
            o += 1
        per_owner[owners[o][2]] = per_owner.get(owners[o][2], 0) + 1
        ids.setdefault(owners[o][2], []).append([token, tokeniser.tokens[token]])
        if end > owners[o][1]:
            crossing += 1
    tool_region = sum(n for owner, n in per_owner.items() if owner in tool_owners or owner == "tools_block")
    return {"total": len(encoded), "per_part": per_owner, "template_tokens": per_owner.get("template", 0),
            "tool_region": tool_region if split_result["tools"] else 0,
            "outside_tools": len(encoded) - (tool_region if split_result["tools"] else 0),
            "crossing": crossing, "rendered": rendered, "ids": ids,
            "spans": [{"owner": owner, "start": s, "end": e} for s, e, owner in owners if e > s]}
# [/excerpt: outpost_context_count]


def describe(body: dict, revision: str, model_root: Path, reported: dict | None = None, recorded_digest=None) -> dict:
    """Everything the context view shows for one request: parts, sizes, counts and the window."""
    result = split(body, revision)
    model = body.get("model") if isinstance(body.get("model"), str) else ""
    options = body.get("options") if isinstance(body.get("options"), dict) else {}
    requested_ctx = options.get("num_ctx") if type(options.get("num_ctx")) is int else None
    requested_out = options.get("num_predict") if type(options.get("num_predict")) is int else None
    counting = {"state": "unavailable", "reason": None, "tokeniser": None}
    counts = None
    trained_ctx = None
    files = model_files(model_root, model)
    model_identity = identity(recorded_digest, files.get("installed_digest"))
    if files["state"] != "found":
        counting["reason"] = files["reason"]
    elif files["template_sha256"] != QWEN3_TEMPLATE_SHA256:
        counting["reason"] = ("The lab renders only the checked Qwen3 chat template. This model's template is different, "
                              "so sizes stay in bytes.")
    else:
        try:
            tokeniser = tokeniser_for(model_root, files["model_blob"])
            trained_ctx = tokeniser.context_length
            counts = count(body, tokeniser, result)
            counting = {"state": "counted", "reason": None,
                        "tokeniser": {"name": tokeniser.name, "model_blob": files["model_blob"],
                                      "template_sha256": files["template_sha256"]}}
        except Unsupported as error:
            counting["reason"] = str(error)
        except TooLong:
            counting = {"state": "too_long", "tokeniser": None,
                        "reason": "This request is too long to count here; Ollama's total is still shown."}
        except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError):
            counting["reason"] = "The model file's tokeniser settings could not be read."
    has_tools = any(p["kind"] == "tool_definition" for p in result["parts"])
    for part in result["parts"]:
        # A tool definition's own count is never shown: the lab's text for it is not Ollama's.
        part["tokens"] = None if not counts or part["kind"] == "tool_definition" else counts["per_part"].get(part["id"], 0)
        # Each token as [ID, the tokeniser's text for it]; Ġ stands for a space and Ċ for a newline.
        part["token_ids"] = None if part["tokens"] is None else counts["ids"].get(part["id"], [])
    prompt_eval = (reported or {}).get("prompt_eval_count")
    tools_derived = None
    if counts is None:
        check = {"state": "not_counted"}
    elif prompt_eval is None:
        check = {"state": "no_report"}
    elif has_tools:
        tools_derived = prompt_eval - counts["outside_tools"]
        check = {"state": "tools_derived", "difference": None}
    else:
        check = {"state": "match" if prompt_eval == counts["total"] else "differ",
                 "difference": counts["total"] - prompt_eval}
    return {
        "model": model, "parts": result["parts"], "pack_recognised": result["pack_recognised"],
        "think": _think(body), "counting": counting, "model_identity": model_identity,
        "lab_total": counts["total"] if counts and not has_tools else None,
        "lab_outside_tools": counts["outside_tools"] if counts else None,
        "tools_derived_tokens": tools_derived,
        "template_tokens": counts["template_tokens"] if counts else None,
        "crossing_tokens": counts["crossing"] if counts else None,
        "rendered": counts["rendered"] if counts else None,
        "spans": counts["spans"] if counts else None,
        "reported": {"prompt_eval_count": prompt_eval, "eval_count": (reported or {}).get("eval_count"),
                     "prompt_tokens": (reported or {}).get("prompt_tokens")},
        "check": check,
        "window": {"requested_num_ctx": requested_ctx, "requested_num_predict": requested_out,
                   "trained_context_length": trained_ctx},
        "request_bytes": None,
    }
