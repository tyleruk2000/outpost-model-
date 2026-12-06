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

import heapq
import re
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import ClassVar

MAGIC = b"GGUF"
# GGUF value types: numbers by struct code, 8 = string, 9 = array.
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
WANTED = ("general.architecture", "general.name", "tokenizer.ggml.model", "tokenizer.ggml.pre",
          "tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
          "tokenizer.ggml.add_bos_token", "tokenizer.ggml.bos_token_id")
MAX_STRING_BYTES = 1024 * 1024
MAX_ITEMS = 1_000_000
MAX_SETTINGS = 100_000
# The longest text the lab counts. Measured on the owner's Mac with Qwen3's tokeniser
# (2026-12-06): the slowest input is one unbroken run, such as 300,000 spaces or letters,
# at about 3 microseconds a character (200,000 spaces: 0.6 s; 400,000: 1.2 s); ordinary
# prose is about ten times faster. Past this bound the screen says the text is too long
# to count here and still shows Ollama's own total.
MAX_COUNT_CHARS = 300_000
# Token types in GGUF: 1 normal, 3 control (such as <|im_end|>), 4 user-defined (such as <think>).
SPECIAL_TYPES = (3, 4)


class Unsupported(ValueError):
    """The file is readable but its tokeniser is not one this module encodes."""


class TooLong(ValueError):
    """The text is longer than the lab counts on request (MAX_COUNT_CHARS)."""


def read_metadata(stream) -> dict:
    """Read the GGUF settings named in WANTED, stopping before the weights.

    Returns a dict of setting name to value, plus ``context_length`` when the file has
    ``<architecture>.context_length``. Settings the lab does not want are skipped without
    being kept. Every malformed or oversized file is refused with ValueError: a list may
    not hold lists (the tokeniser never needs that), and strings, lists and the number
    of settings all have upper bounds."""
    def number(code):
        size = struct.calcsize("<" + code)
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError("The GGUF file ended inside its settings.")
        return struct.unpack("<" + code, raw)[0]

    def skip(size):
        if size:
            stream.seek(size - 1, 1)
            if len(stream.read(1)) != 1:
                raise ValueError("The GGUF file ended inside its settings.")

    def text(keep=True):
        length = number("Q")
        if length > MAX_STRING_BYTES:
            raise ValueError("A GGUF string is longer than the lab reads.")
        if not keep:
            skip(length)
            return None
        raw = stream.read(length)
        if len(raw) != length:
            raise ValueError("The GGUF file ended inside a string.")
        return raw.decode("utf-8", errors="surrogateescape")

    def value(kind, keep, nested=False):
        if kind == 8:
            return text(keep)
        if kind == 9:
            if nested:
                raise ValueError("A GGUF list inside a list is not something the lab reads.")
            item_kind, count = number("I"), number("Q")
            if count > MAX_ITEMS:
                raise ValueError("A GGUF list is longer than the lab reads.")
            if item_kind in SCALARS and not keep:
                skip(count * struct.calcsize("<" + SCALARS[item_kind]))
                return None
            items = [value(item_kind, keep, nested=True) for _ in range(count)]
            return items if keep else None
        if kind not in SCALARS:
            raise ValueError("Unknown GGUF value type.")
        return number(SCALARS[kind])

    if stream.read(4) != MAGIC:
        raise ValueError("Not a GGUF file.")
    version = number("I")
    if version not in (2, 3):
        raise ValueError("Unsupported GGUF version.")
    number("Q")  # tensor count: the weights are not read
    count = number("Q")
    if count > MAX_SETTINGS:
        raise ValueError("The GGUF file declares more settings than the lab reads.")
    settings = {}
    for _ in range(count):
        key = text()
        wanted = key in WANTED or key.endswith(".context_length")
        item = value(number("I"), wanted)
        if wanted:
            settings[key] = item
    architecture = settings.get("general.architecture")
    if isinstance(architecture, str) and f"{architecture}.context_length" in settings:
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


def _strings(value, what) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"The GGUF {what} is not a list of text.")
    return value


@dataclass
class Tokeniser:
    """A byte-level BPE tokeniser read from a GGUF file."""
    tokens: list[str]
    ranks: dict[tuple[str, str], int]
    special: dict[str, int]
    name: str = ""
    context_length: int | None = None
    ids: dict[str, int] = field(default_factory=dict)
    _cache: OrderedDict = field(default_factory=OrderedDict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # Pieces are cached so repeated words are merged once; the cache keeps the most
    # recently used pieces only, and never a very long piece.
    CACHE_SIZE: ClassVar[int] = 20_000
    CACHE_PIECE_CHARS: ClassVar[int] = 256

    @classmethod
    def from_metadata(cls, settings: dict) -> "Tokeniser":
        """Build the tokeniser, or raise Unsupported for a kind this module does not encode."""
        if settings.get("tokenizer.ggml.model") != "gpt2" or settings.get("tokenizer.ggml.pre") != "qwen2":
            raise Unsupported("Only the gpt2 tokeniser with the qwen2 pre-tokeniser is supported.")
        if settings.get("tokenizer.ggml.add_bos_token"):
            raise Unsupported("Tokenisers that add a start token are not supported.")
        tokens = _strings(settings.get("tokenizer.ggml.tokens"), "token list")
        merges = _strings(settings.get("tokenizer.ggml.merges"), "merge list")
        types = settings.get("tokenizer.ggml.token_type") or [1] * len(tokens)
        if not isinstance(types, list) or len(types) != len(tokens) or not all(type(t) is int for t in types):
            raise ValueError("The GGUF token types do not match the token list.")
        ranks = {}
        for rank, merge in enumerate(merges):
            left, _, right = merge.partition(" ")
            ranks[(left, right)] = rank
        special = {text: i for i, (text, kind) in enumerate(zip(tokens, types)) if kind in SPECIAL_TYPES}
        name = settings.get("general.name", "")
        context = settings.get("context_length")
        return cls(tokens=tokens, ranks=ranks, special=special, name=name if isinstance(name, str) else "",
                   context_length=context if type(context) is int else None, ids={t: i for i, t in enumerate(tokens)})

    # [excerpt: outpost_bpe]
    def _merge(self, symbols: list[str]) -> list[str]:
        """Repeatedly join the neighbouring pair with the best (lowest) merge rank; on a tie,
        the leftmost pair. A heap holds every candidate pair, so each merge costs a few
        steps instead of a rescan of the whole piece. A heap entry goes stale when either
        of its symbols has since been merged into something else, and is then skipped."""
        if len(symbols) < 2:
            return symbols
        text = list(symbols)
        after = list(range(1, len(text))) + [-1]  # the next live symbol, by start position
        before = [-1] + list(range(len(text) - 1))
        heap = []

        def offer(left, right):
            rank = self.ranks.get((text[left], text[right]))
            if rank is not None:
                heapq.heappush(heap, (rank, left, right, text[left], text[right]))

        for i in range(len(text) - 1):
            offer(i, i + 1)
        while heap:
            _, left, right, left_text, right_text = heapq.heappop(heap)
            if after[left] != right or text[left] != left_text or text[right] != right_text:
                continue  # stale: one side has been merged since this pair was offered
            text[left] += text[right]
            text[right] = None
            after[left] = after[right]
            if after[left] != -1:
                before[after[left]] = left
                offer(left, after[left])
            if before[left] != -1:
                offer(before[left], left)
        return [piece for piece in text if piece is not None]

    def _piece(self, piece: str) -> list[int]:
        """Encode one pre-tokenised piece: bytes, then stand-in characters, then merges."""
        with self._lock:
            if piece in self._cache:
                self._cache.move_to_end(piece)
                return self._cache[piece]
        symbols = [BYTES[b] for b in piece.encode("utf-8", errors="surrogatepass")]
        ids = [self.ids[s] for s in self._merge(symbols)]
        if len(piece) <= self.CACHE_PIECE_CHARS:
            with self._lock:
                self._cache[piece] = ids
                while len(self._cache) > self.CACHE_SIZE:
                    self._cache.popitem(last=False)
        return ids

    def encode(self, text: str) -> list[tuple[int, int, int]]:
        """Token IDs for text, each with the character span it came from: (id, start, end).

        Text longer than MAX_COUNT_CHARS is refused (TooLong) rather than counted slowly."""
        if len(text) > MAX_COUNT_CHARS:
            raise TooLong(f"The text is {len(text)} characters; the lab counts up to {MAX_COUNT_CHARS}.")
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
            # Every token of a piece is credited to the piece's whole span. Pieces are cut
            # by the pattern, not by the labelled parts, so a piece (and its tokens) can
            # run across the end of one part into the next; the counter reports how many.
            out.extend((token, match.start(), match.end()) for token in ids)
        return out


BYTES = byte_table()
