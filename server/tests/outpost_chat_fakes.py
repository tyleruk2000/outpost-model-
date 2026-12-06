"""Authored stand-ins for the Outpost chat tests: a tiny GGUF tokeniser and an Ollama model folder."""

import hashlib
import json
import struct
from pathlib import Path

from modellab.outpost_chat.tokeniser import byte_table

FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATE = (FIXTURES / "ollama" / "qwen3-0.6b.template").read_bytes()
SPECIALS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>"]
MERGES = ["Ġ t", "h e", "Ġt he", "i n", "Ċ Ċ", "u s", "us e", "r e"]


def _string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _value(value):
    if isinstance(value, bool):
        return struct.pack("<I", 7) + struct.pack("<?", value)
    if isinstance(value, int):
        return struct.pack("<I", 4) + struct.pack("<I", value)
    if isinstance(value, str):
        return struct.pack("<I", 8) + _string(value)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return struct.pack("<I", 9) + struct.pack("<IQ", 8, len(value)) + b"".join(_string(v) for v in value)
    return struct.pack("<I", 9) + struct.pack("<IQ", 5, len(value)) + b"".join(struct.pack("<i", v) for v in value)


def gguf(settings: dict) -> bytes:
    """A GGUF file holding only settings (no weights), as the reader expects them."""
    body = b"".join(_string(key) + _value(value) for key, value in settings.items())
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(settings)) + body + b"\x00" * 64


def tiny_settings(**over) -> dict:
    """A gpt2/qwen2 tokeniser: the 256 byte characters, a few merges, the chat specials."""
    base = list(byte_table().values())
    merged = [m.replace(" ", "") for m in MERGES]
    tokens = base + merged + SPECIALS
    types = [1] * (len(base) + len(merged)) + [3] * len(SPECIALS)
    settings = {"general.architecture": "qwen3", "general.name": "Tiny fixture", "qwen3.context_length": 40960,
                "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.tokens": tokens,
                "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": MERGES,
                "tokenizer.ggml.add_bos_token": False}
    settings.update(over)
    return settings


def ollama_store(root: Path, tag="fixture:tiny", template: bytes = TEMPLATE, settings=None, v2=False) -> Path:
    """Write an Ollama-style model folder with one tag: manifest, model blob and template blob.

    With ``v2``, the manifest is also kept as a blob linked from ``manifests-v2``, as Ollama 0.40 does."""
    name, _, version = tag.partition(":")
    blobs = root / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    model = gguf(settings or tiny_settings())
    layers = []
    for media, data in (("model", model), ("template", template)):
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        (blobs / digest.replace(":", "-")).write_bytes(data)
        layers.append({"mediaType": f"application/vnd.ollama.image.{media}", "digest": digest, "size": len(data)})
    folder = root / "manifests" / "registry.ollama.ai" / "library" / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = json.dumps({"schemaVersion": 2, "layers": layers}).encode()
    (folder / version).write_bytes(manifest)
    if v2:
        digest = hashlib.sha256(manifest).hexdigest()
        (blobs / f"sha256-{digest}").write_bytes(manifest)
        linked = root / "manifests-v2" / "ollama.com" / "library" / name
        linked.mkdir(parents=True, exist_ok=True)
        (linked / version).symlink_to(f"../../../../blobs/sha256-{digest}")
    return root


def listed_digest(root: Path, tag="fixture:tiny") -> str:
    """The digest Ollama would list for the fixture tag: the SHA-256 of its manifest."""
    name, _, version = tag.partition(":")
    return hashlib.sha256((root / "manifests" / "registry.ollama.ai" / "library" / name / version).read_bytes()).hexdigest()


def request(name: str) -> dict:
    return json.loads((FIXTURES / "outpost_chat" / f"{name}.json").read_text(encoding="utf-8"))


REVISION = "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92"
# Authored turns: question, request fixture, the authored Ollama reply, its reported counts.
TURNS = [
    ("desk", "When does the return desk open on Fridays?", "grounded_request",
     "The return desk opens at 16:30 on Fridays [1].", {"prompt_eval_count": 555, "eval_count": 14}),
    ("tools", "How many tools can a member borrow?", "tool_round_request",
     "A member may borrow three tools at a time [1].", {"prompt_eval_count": 323, "eval_count": 12}),
    ("cup", "Who won the World Cup in 1966?", "unanswerable_request",
     "The sources do not answer this. They cover the return desk.", {"prompt_eval_count": 520, "eval_count": 13}),
]


def reply_bytes(text, usage):
    first = json.dumps({"message": {"role": "assistant", "content": text}, "done": False})
    last = json.dumps({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop", **usage})
    return (first + "\n" + last + "\n").encode()


def seed_capture(data_dir: Path, sid="fixture-session", model="qwen3:0.6b", compact=False):
    """A recorder capture on disk with the three authored turns, written by the recorder's own store.

    ``compact`` writes each request as Outpost does (``JSON.stringify``: no spaces)."""
    from modellab.recorder.capture import CaptureStore
    store = CaptureStore(Path(data_dir) / "captures")
    session = store.create(sid, {"model": model, "source_revision": REVISION, "model_digest": "fixture-digest"})
    for tid, question, name, text, usage in TURNS:
        session.begin(tid, question)
        connection = object()
        session.attach(connection)
        exchange = session.start_exchange(connection, "POST", "/api/chat",
                                          json.dumps({**request(name), "model": model}, ensure_ascii=False,
                                                     separators=(",", ":") if compact else None).encode())
        exchange.headers(200)
        exchange.write(reply_bytes(text, usage))
        exchange.finish("complete", None, {"usage": usage, "terminal_observed": True, "stop_reason": "stop"})
        session.detach(connection)
        session.finish(tid, "complete")
    return sid
