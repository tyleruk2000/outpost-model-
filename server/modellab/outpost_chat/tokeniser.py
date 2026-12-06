"""Count tokens the way the model's own tokeniser does, from the file Ollama runs.

An Ollama model is one GGUF file. Before the weights, the file holds named settings,
including the model's whole tokeniser: every token's text, its type and the list of
merges. This module reads only those settings (never the weights) and encodes text
with them, by hand, so a reader can see each step:

1. Split special tokens such as ``<|im_start|>`` out first. They are single tokens.
2. Cut the remaining text into pieces with the model's pre-tokeniser pattern
   (words, numbers one digit at a time, punctuation runs, spaces).
3. Write each piece as bytes, each byte as one printable character (GPT-2's table).
4. Merge neighbouring symbols, best-ranked merge first, until no listed merge applies.

It handles the "gpt2" tokeniser model with the "qwen2" pre-tokeniser, which is what
Qwen3 uses. Anything else is reported as unsupported rather than guessed.
"""

import re
import struct
from dataclasses import dataclass, field

MAGIC = b"GGUF"
# GGUF value types: numbers by struct code, 8 = string, 9 = array.
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
WANTED = ("general.architecture", "general.name", "tokenizer.ggml.model", "tokenizer.ggml.pre",
          "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
          "tokenizer.ggml.add_bos_token", "tokenizer.ggml.bos_token_id")
MAX_STRING_BYTES = 1024 * 1024
MAX_ITEMS = 1_000_000
# Token types in GGUF: 1 normal, 3 control (such as <|im_end|>), 4 user-defined (such as <think>).
SPECIAL_TYPES = (3, 4)


class Unsupported(ValueError):
    """The file is readable but its tokeniser is not one this module encodes."""


def read_metadata(stream) -> dict:
    """Read the GGUF settings named in WANTED, stopping before the weights.

    Returns a dict of setting name to value, plus ``context_length`` when the file has
    ``<architecture>.context_length``."""
    def number(code):
        size = struct.calcsize("<" + code)
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("The GGUF file ended inside its settings.")
        return struct.unpack("<" + code, raw)[0]

    def text():
        length = number("Q")
        if length > MAX_STRING_BYTES:
            raise ValueError("A GGUF string is longer than the lab reads.")
        raw = stream.read(length)
        if len(raw) != length:
            raise ValueError("The GGUF file ended inside a string.")
        return raw.decode("utf-8", errors="surrogateescape")

    def value(kind):
        if kind == 8:
            return text()
        if kind == 9:
            item_kind, count = number("I"), number("Q")
            if count > MAX_ITEMS:
                raise ValueError("A GGUF list is longer than the lab reads.")
            return [value(item_kind) for _ in range(count)]
        if kind not in SCALARS:
            raise ValueError("Unknown GGUF value type.")
        return number(SCALARS[kind])

    if stream.read(4) != MAGIC:
        raise ValueError("Not a GGUF file.")
    version = number("I")
    if version not in (2, 3):
        raise ValueError("Unsupported GGUF version.")
    number("Q")  # tensor count: the weights are not read
    settings = {}
    for _ in range(number("Q")):
        key = text()
        item = value(number("I"))
        if key in WANTED or key.endswith(".context_length"):
            settings[key] = item
    architecture = settings.get("general.architecture")
    if architecture and f"{architecture}.context_length" in settings:
        settings["context_length"] = settings[f"{architecture}.context_length"]
    return settings


# [excerpt: outpost_byte_table]
def byte_table() -> dict[int, str]:
    """GPT-2's table from each byte (0 to 255) to one printable character.

    Merges are written as text, so every byte needs a visible stand-in: printable
    bytes keep their own character and the rest (space, newline, control bytes) are
    moved to characters from 256 upwards. A space becomes "Ġ" and a newline "Ċ"."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    table, extra = {}, 0
    for byte in range(256):
        if byte in keep:
            table[byte] = chr(byte)
        else:
            table[byte] = chr(256 + extra)
            extra += 1
    return table
# [/excerpt: outpost_byte_table]


# The qwen2 pre-tokeniser pattern, written for Python's re module, which has no \p{L}.
# Letters are [^\W\d_] (word characters that are not digits or "_"), and "neither a letter
# nor a digit" is [\W_]. For ordinary text this is the same split; for rare characters
# (such as superscript digits) it can differ, which is one reason the lab checks its total
# against the count Ollama reports.
LETTER = r"[^\W\d_]"
OTHER = r"[\W_]"
PIECES = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    rf"|(?:(?![\r\n]){OTHER})?{LETTER}+"
    r"|\d"
    rf"| ?(?:(?!\s){OTHER})+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


@dataclass
class Tokeniser:
    """A byte-level BPE tokeniser read from a GGUF file."""
    tokens: list[str]
    ranks: dict[tuple[str, str], int]
    special: dict[str, int]
    name: str = ""
    context_length: int | None = None
    ids: dict[str, int] = field(default_factory=dict)
    _cache: dict[str, list[int]] = field(default_factory=dict)

    @classmethod
    def from_metadata(cls, settings: dict) -> "Tokeniser":
        """Build the tokeniser, or raise Unsupported for a kind this module does not encode."""
        if settings.get("tokenizer.ggml.model") != "gpt2" or settings.get("tokenizer.ggml.pre") != "qwen2":
            raise Unsupported("Only the gpt2 tokeniser with the qwen2 pre-tokeniser is supported.")
        if settings.get("tokenizer.ggml.add_bos_token"):
            raise Unsupported("Tokenisers that add a start token are not supported.")
        tokens = settings["tokenizer.ggml.tokens"]
        types = settings.get("tokenizer.ggml.token_type") or [1] * len(tokens)
        ranks = {}
        for rank, merge in enumerate(settings["tokenizer.ggml.merges"]):
            left, _, right = merge.partition(" ")
            ranks[(left, right)] = rank
        special = {text: i for i, (text, kind) in enumerate(zip(tokens, types)) if kind in SPECIAL_TYPES}
        return cls(tokens=tokens, ranks=ranks, special=special, name=settings.get("general.name", ""),
                   context_length=settings.get("context_length"), ids={t: i for i, t in enumerate(tokens)})

    # [excerpt: outpost_bpe]
    def _merge(self, symbols: list[str]) -> list[str]:
        """Repeatedly join the neighbouring pair with the best (lowest) merge rank."""
        while len(symbols) > 1:
            pairs = [(self.ranks.get((a, b)), i) for i, (a, b) in enumerate(zip(symbols, symbols[1:]))]
            ranked = [(rank, i) for rank, i in pairs if rank is not None]
            if not ranked:
                break
            _, i = min(ranked)
            symbols = symbols[:i] + [symbols[i] + symbols[i + 1]] + symbols[i + 2:]
        return symbols

    def _piece(self, piece: str) -> list[int]:
        """Encode one pre-tokenised piece: bytes, then stand-in characters, then merges."""
        if piece not in self._cache:
            table = BYTES
            symbols = [table[b] for b in piece.encode("utf-8", errors="surrogatepass")]
            self._cache[piece] = [self.ids[s] for s in self._merge(symbols)]
        return self._cache[piece]

    def encode(self, text: str) -> list[tuple[int, int, int]]:
        """Token IDs for text, each with the character span it came from: (id, start, end)."""
        out = []
        pattern = "|".join(re.escape(s) for s in sorted(self.special, key=len, reverse=True))
        start = 0
        for match in (re.finditer(pattern, text) if pattern else ()):
            out.extend(self._plain(text, start, match.start()))
            out.append((self.special[match.group()], match.start(), match.end()))
            start = match.end()
        out.extend(self._plain(text, start, len(text)))
        return out
    # [/excerpt: outpost_bpe]

    def _plain(self, text, start, end):
        out = []
        for match in PIECES.finditer(text, start, end):
            ids = self._piece(match.group())
            # Every token of a piece is credited to the piece's span; a piece is never
            # split across two labelled parts because parts end at template text.
            out.extend((token, match.start(), match.end()) for token in ids)
        return out


BYTES = byte_table()
