"""The tokeniser's merge step and the GGUF reader: same answers as the simple version,
in near-linear time, with a hard bound and clean refusals for hostile files."""

import io
import json
import random
import struct
import time

import pytest

from modellab.outpost_chat import context as ctx
from modellab.outpost_chat.tokeniser import BYTES, MAX_COUNT_CHARS, TooLong, Tokeniser, read_metadata
from outpost_chat_fakes import gguf, ollama_store, tiny_settings


def reference_merge(ranks, symbols):
    """The first implementation, kept as the reference: rescan every pair after each merge."""
    while len(symbols) > 1:
        pairs = [(ranks.get((a, b)), i) for i, (a, b) in enumerate(zip(symbols, symbols[1:]))]
        ranked = [(rank, i) for rank, i in pairs if rank is not None]
        if not ranked:
            break
        _, i = min(ranked)
        symbols = symbols[:i] + [symbols[i] + symbols[i + 1]] + symbols[i + 2:]
    return symbols


class Reference(Tokeniser):
    def _merge(self, symbols):
        return reference_merge(self.ranks, symbols)


def rich_settings():
    """The tiny fixture plus merges that make long runs collapse: spaces, letters, CJK, accents."""
    settings = tiny_settings()
    merges = list(settings["tokenizer.ggml.merges"])
    tokens = list(settings["tokenizer.ggml.tokens"])
    for unit in ("Ġ", "a", "Ċ"):
        piece = unit
        for _ in range(6):
            merges.append(f"{piece} {piece}")
            piece += piece
            tokens.append(piece)
    for word in ("é", "東", "京"):
        chars = [BYTES[b] for b in word.encode()]
        left = chars[0]
        for right in chars[1:]:
            merges.append(f"{left} {right}")
            left += right
            tokens.append(left)
    types = [1] * (len(tokens) - len(settings["tokenizer.ggml.tokens"]))
    specials = len(tiny_settings()["tokenizer.ggml.tokens"])
    settings.update({"tokenizer.ggml.merges": merges, "tokenizer.ggml.tokens": tokens,
                     "tokenizer.ggml.token_type": settings["tokenizer.ggml.token_type"] + types})
    assert len(settings["tokenizer.ggml.token_type"]) == len(tokens)
    return settings


AWKWARD = [
    "", " ", "  ", " " * 300, "\n\n\n", " \n \n", "\t\t x", "a" * 129, "aaaa aaaa\naaaa",
    "café crème brûlée", "é combining", "東京 東京東京", "日本語のテキスト",
    "👍🏽 👨‍👩‍👧 🇬🇧🇫🇷", "line separator para", "<|im_start|> not special: <|im_star|> <|im_end",
    "<think>\n</think>", "it's they're we'll I'd", "2026-12-06 3.14", "under_score __x__", " nbsp　ideographic",
    "¹²³ superscripts", "\x00\x01 control", "Ġ literal G-dot Ċ", "the use the use", "re-use, reuse; re:use",
]


@pytest.fixture(scope="module")
def pair():
    settings = rich_settings()
    return Tokeniser.from_metadata(settings), Reference.from_metadata(settings)


@pytest.mark.parametrize("text", AWKWARD)
def test_the_fast_merge_encodes_awkward_text_exactly_as_the_reference(pair, text):
    fast, slow = pair
    assert fast.encode(text) == slow.encode(text)


def test_the_fast_merge_matches_the_reference_on_random_merge_tables():
    rng = random.Random(20261206)
    for _ in range(200):
        vocab = list("abcd")
        ranks = {}
        for rank in range(rng.randint(1, 25)):
            left, right = rng.choice(vocab), rng.choice(vocab)
            if (left, right) not in ranks:
                ranks[(left, right)] = rank
                vocab.append(left + right)
        tok = Tokeniser(tokens=vocab, ranks=ranks, special={})
        for _ in range(10):
            symbols = [rng.choice("abcd") for _ in range(rng.randint(0, 40))]
            assert tok._merge(list(symbols)) == reference_merge(ranks, list(symbols))


def test_long_runs_are_counted_in_near_linear_time(pair):
    fast, slow = pair
    for text in (" " * 20_000, "a" * 20_000):
        started = time.perf_counter()
        tokens = fast.encode(text)
        assert time.perf_counter() - started < 1.0
        assert len(tokens) < 20_000 / 32  # the run collapsed through the doubling merges
    assert fast.encode(" " * 2_000) == slow.encode(" " * 2_000)


def test_text_past_the_bound_is_refused_rather_than_counted_slowly(pair):
    fast, _ = pair
    with pytest.raises(TooLong):
        fast.encode("a" * (MAX_COUNT_CHARS + 1))


def test_the_piece_cache_is_bounded():
    tok = Tokeniser.from_metadata(tiny_settings())
    for n in range(tok.CACHE_SIZE + 500):
        tok.encode(f" w{n}")
    assert len(tok._cache) <= tok.CACHE_SIZE


def test_a_prompt_past_the_bound_says_so_and_keeps_ollamas_total(tmp_path, monkeypatch):
    store = ollama_store(tmp_path)
    monkeypatch.setattr("modellab.outpost_chat.tokeniser.MAX_COUNT_CHARS", 50)
    body = {"model": "fixture:tiny", "think": False, "messages": [{"role": "user", "content": "the use " * 20}]}
    described = ctx.describe(body, ctx.OUTPOST_REVISION, store, {"prompt_eval_count": 77})
    assert described["counting"]["state"] == "too_long"
    assert "too long to count here" in described["counting"]["reason"]
    assert described["reported"]["prompt_eval_count"] == 77
    assert all(p["tokens"] is None for p in described["parts"])


# ---- Hostile GGUF files: every one is a clean refusal ----

def header(count):
    return b"GGUF" + struct.pack("<IQQ", 3, 0, count)


def key(name):
    raw = name.encode()
    return struct.pack("<Q", len(raw)) + raw


HOSTILE = {
    "wrong magic": b"GGUG" + gguf(tiny_settings())[4:],
    "truncated": gguf(tiny_settings())[:3000],
    "nested lists": header(1) + key("x") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 5000,
    "huge string": header(1) + key("general.name") + struct.pack("<I", 8) + struct.pack("<Q", 2 ** 60),
    "huge skipped string": header(1) + key("other") + struct.pack("<I", 8) + struct.pack("<Q", 2 ** 60),
    "huge list": header(1) + key("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 2 ** 60),
    "huge skipped list": header(1) + key("other") + struct.pack("<I", 9) + struct.pack("<IQ", 4, 2 ** 60),
    "huge key": header(1) + struct.pack("<Q", 2 ** 62),
    "unknown type": header(1) + key("x") + struct.pack("<I", 99),
    "too many settings": header(2 ** 40),
    "tokens not text": gguf({**tiny_settings(), "tokenizer.ggml.tokens": [1, 2, 3]}),
}


@pytest.mark.parametrize("name", HOSTILE)
def test_hostile_gguf_files_are_refused_cleanly(name):
    with pytest.raises(ValueError):
        Tokeniser.from_metadata(read_metadata(io.BytesIO(HOSTILE[name])))


def test_unwanted_settings_are_skipped_not_kept():
    extra = {**tiny_settings(), "tokenizer.chat_template": "x" * 5000, "other.list": list(range(1000))}
    settings = read_metadata(io.BytesIO(gguf(extra)))
    assert "tokenizer.chat_template" not in settings and "other.list" not in settings
    assert settings["tokenizer.ggml.pre"] == "qwen2"


@pytest.mark.parametrize("name", ["nested lists", "truncated", "huge string"])
def test_a_hostile_model_file_gives_the_context_view_a_reason_not_a_crash(tmp_path, name):
    store = ollama_store(tmp_path)
    blob = next(p for p in (tmp_path / "blobs").iterdir() if p.read_bytes().startswith(b"GGUF"))
    blob.write_bytes(HOSTILE[name])
    ctx._CACHE.clear()
    described = ctx.describe({"model": "fixture:tiny", "messages": [{"role": "user", "content": "hi"}]},
                             ctx.OUTPOST_REVISION, store, {})
    assert described["counting"]["state"] == "unavailable"
    assert described["counting"]["reason"] == "The model file's tokeniser settings could not be read."


def test_manifest_digests_must_be_sha256_before_any_blob_path_is_built(tmp_path):
    store = ollama_store(tmp_path)
    manifest = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "fixture" / "tiny"
    text = manifest.read_text()
    for bad in ("sha256:../../etc/passwd", "sha256:ABC", "md5:" + "0" * 64):
        document = json.loads(text)
        document["layers"][0]["digest"] = bad
        manifest.write_text(json.dumps(document))
        found = ctx.model_files(store, "fixture:tiny")
        assert found["state"] == "unreadable"
