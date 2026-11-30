"""The byte-pair encoding (BPE) tokeniser: tokens are runs of bytes that often appear together.

BPE starts from the 256 possible bytes, so it can represent any text at all (there is
no unknown token). Training then looks for the pair of neighbouring tokens that occurs
most often, gives that pair a new id of its own, and repeats. Each repeat is a "merge",
and the list of merges, in the order they were learned, is the whole tokeniser.

Common words end up as one token, rarer words as a few pieces, and anything unusual
falls back to single bytes. That gives the model shorter sequences than characters do,
which is why GPT-style models use it, at the price of a larger vocabulary to learn.
"""

import re
from collections import Counter
from collections.abc import Callable
from typing import Self, TypedDict

from modellab.errors import LabError
from modellab.tokenisers.base import Token

# Ids 0 to 255 are the bytes themselves; learned tokens get ids from 256 up.
BYTE_COUNT = 256

DEFAULT_VOCAB_SIZE = 1024
MIN_VOCAB_SIZE = BYTE_COUNT + 1  # at least one merge, or it is just a byte tokeniser
MAX_VOCAB_SIZE = 8192

# How text is cut into chunks before training and encoding. A chunk is a run of
# non-space characters with at most one space in front of it (" cat", "cat,"), or a
# single whitespace character on its own ("\n", "\t", or a space that is not before a
# word). Merges are only learned inside a chunk, so a token never spans two words:
# without this, BPE would happily learn "the c" from "the cat" and "the cup", wasting
# vocabulary on accidents of word order. Every character of any text belongs to exactly
# one chunk, so joining the chunks gives the text back.
CHUNK_PATTERN = re.compile(r" ?\S+|\s")


class Merge(TypedDict):
    """One learned merge: `left` and `right` side by side became the token `new`."""

    index: int  # its place in the order merges were learned, from 0
    left: Token
    right: Token
    new: Token
    count: int  # how many times the pair occurred in the training text when it was chosen


def check_vocab_size(vocab_size: int) -> None:
    """Raise `bad_vocab_size` unless `vocab_size` is one a BPE tokeniser can be trained to."""
    if not MIN_VOCAB_SIZE <= vocab_size <= MAX_VOCAB_SIZE:
        raise LabError(
            "bad_vocab_size",
            f"A byte-pair vocabulary must have between {MIN_VOCAB_SIZE} and {MAX_VOCAB_SIZE:,} tokens, "
            f"not {vocab_size:,}.",
            f"Choose a size in that range; {DEFAULT_VOCAB_SIZE:,} suits a small dataset.",
        )


def _merge_record(index: int, left: int, right: int, count: int, vocab: list[bytes]) -> Merge:
    """Describe merge number `index` for a person, with each token's text."""

    def token(id: int) -> Token:
        return {"id": id, "text": vocab[id].decode("utf-8", errors="replace")}

    return {
        "index": index,
        "left": token(left),
        "right": token(right),
        "new": token(BYTE_COUNT + index),
        "count": count,
    }


class BPETokeniser:
    """Encodes text as UTF-8 bytes, then joins bytes into the tokens learned in training."""

    type = "bpe"

    # Every string is made of bytes and every byte has an id, so nothing is unknown.
    unknown_id = None

    def __init__(self, merges: list[tuple[int, int, int]]):
        """Build from the learned merges in order, each as `(left_id, right_id, count)`.

        Merge number i makes the token with id 256 + i.
        """
        # The bytes each id stands for. Ids 0-255 are single bytes; each merge's token
        # is its two halves' bytes joined, so it can be built from earlier entries.
        self._vocab = [bytes([byte]) for byte in range(BYTE_COUNT)]
        # For encoding: which id each learned pair becomes. A smaller id means the pair
        # was learned earlier, which is the order encoding must apply merges in.
        self._pair_ids: dict[tuple[int, int], int] = {}
        self.merges: list[Merge] = []
        for index, (left, right, count) in enumerate(merges):
            self._vocab.append(self._vocab[left] + self._vocab[right])
            self._pair_ids[(left, right)] = BYTE_COUNT + index
            self.merges.append(_merge_record(index, left, right, count, self._vocab))
        self.vocab_size = len(self._vocab)

    # Training and encoding sit next to the helpers they call, so the code a screen
    # shows for each is complete; the two excerpts share `_merge_pair`.
    # [excerpt: bpe_train]
    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        on_merge: Callable[[Merge], None] | None = None,
        *,
        on_round: Callable[[tuple[tuple[tuple[int, ...], int], ...], Counter[tuple[int, int]]], None] | None = None,
    ) -> Self:
        """Learn up to `vocab_size - 256` merges from `text`, most frequent pair first.

        `on_merge` is called with each merge as it is learned, so a caller can report
        progress. The lesson's `on_round` receives the current chunks, their numbers of
        copies and the actual pair counts before choosing a merge. Training stops early
        if no pair of tokens occurs twice, since a merge
        that saves one token in the whole text is not worth a place in the vocabulary.
        """
        check_vocab_size(vocab_size)

        # Many chunks repeat (" the" may occur hundreds of times), so each distinct
        # chunk is kept once with its count. Counting pairs is then proportional to the
        # number of distinct chunks, not to the length of the text.
        chunk_counter = Counter(CHUNK_PATTERN.findall(text))
        # Each chunk starts as its UTF-8 bytes, which are already ids 0-255.
        chunks = [list(chunk.encode("utf-8")) for chunk in chunk_counter]
        chunk_counts = list(chunk_counter.values())

        vocab = [bytes([byte]) for byte in range(BYTE_COUNT)]  # for the merge records
        merges: list[tuple[int, int, int]] = []
        for index in range(vocab_size - BYTE_COUNT):
            pair_counts = cls._count_pairs(chunks, chunk_counts)
            if on_round is not None:
                on_round(tuple((tuple(ids), copies) for ids, copies in zip(chunks, chunk_counts)), pair_counts.copy())
            if not pair_counts:
                break  # every chunk is a single token; there is nothing left to merge

            # The most frequent pair. On a tie, the smaller pair of ids wins (comparing
            # left ids, then right ids), so the same text always gives the same merges.
            best = min(pair_counts, key=lambda pair: (-pair_counts[pair], pair))
            count = pair_counts[best]
            if count < 2:
                break

            # The pair becomes a token of its own, with the next free id.
            new_id = BYTE_COUNT + index
            chunks = [cls._merge_pair(ids, best, new_id) for ids in chunks]
            left, right = best
            vocab.append(vocab[left] + vocab[right])
            merges.append((left, right, count))
            if on_merge is not None:
                on_merge(_merge_record(index, left, right, count, vocab))

        return cls(merges)

    @staticmethod
    def _count_pairs(chunks: list[list[int]], chunk_counts: list[int]) -> Counter[tuple[int, int]]:
        """How often each pair of neighbouring ids occurs in the text.

        Each distinct chunk is stored once with the number of times it occurs, so a pair
        inside a chunk counts that many times. Pairs are taken within each chunk only, never
        from the end of one chunk to the start of the next.
        """
        pair_counts: Counter[tuple[int, int]] = Counter()
        for ids, count in zip(chunks, chunk_counts):
            # zip(ids, ids[1:]) gives each neighbouring pair: [a, b, c] -> (a, b), (b, c).
            for pair in zip(ids, ids[1:]):
                pair_counts[pair] += count
        return pair_counts

    # [excerpt: bpe_encode]
    @staticmethod
    def _merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        """`ids` with every occurrence of `pair`, read left to right, replaced by `new_id`.

        Reading left to right settles overlaps: in [a, a, a] the pair (a, a) is merged once,
        giving [aa, a], because the middle `a` cannot belong to two tokens.
        """
        merged = []
        position = 0
        while position < len(ids):
            if position + 1 < len(ids) and (ids[position], ids[position + 1]) == pair:
                merged.append(new_id)
                position += 2  # both halves of the pair are used up
            else:
                merged.append(ids[position])
                position += 1
        return merged

    # [/excerpt: bpe_train]

    def encode(self, text: str) -> list[int]:
        """Cut `text` into chunks as training did, then encode each chunk's bytes."""
        ids = []
        for chunk in CHUNK_PATTERN.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        """The ids for one chunk: its bytes, with the learned merges applied in learned order.

        Rather than trying all merges one after another, each step finds the earliest
        learned merge among the pairs actually in the chunk and applies it. That gives
        the same result: applying a merge only creates pairs that contain the new
        token, and every merge using that token was learned later, so no earlier merge
        can become possible again.
        """
        ids = list(chunk)
        while len(ids) >= 2:
            # The neighbouring pair that was learned first; unlearned pairs never win.
            pair = min(zip(ids, ids[1:]), key=lambda pair: self._pair_ids.get(pair, float("inf")))
            if pair not in self._pair_ids:
                break  # no learned merge applies to this chunk any more
            ids = self._merge_pair(ids, pair, self._pair_ids[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Join the bytes of `ids` and read them as UTF-8.

        The bytes are joined before decoding because one character can be split across
        tokens ("é" is two bytes that may be two tokens). Bytes that are not valid UTF-8,
        such as half a character, become the replacement character "�".
        """
        return b"".join(self._token_bytes(id) for id in ids).decode("utf-8", errors="replace")

    # [/excerpt: bpe_encode]

    def token_text(self, id: int) -> str:
        """The text of one token; a token holding part of a character shows as "�"."""
        return self._token_bytes(id).decode("utf-8", errors="replace")

    def _token_bytes(self, id: int) -> bytes:
        """The bytes `id` stands for; raises ValueError for an id outside the vocabulary."""
        if not 0 <= id < self.vocab_size:
            raise ValueError(f"Token id {id} is outside this vocabulary of {self.vocab_size}.")
        return self._vocab[id]

    def to_json(self) -> dict:
        """The merges in learned order, each as the ids it joins and its count."""
        return {
            "type": self.type,
            "merges": [
                {"left": merge["left"]["id"], "right": merge["right"]["id"], "count": merge["count"]}
                for merge in self.merges
            ],
        }

    @classmethod
    def from_json(cls, data: dict) -> Self:
        """Rebuild from what `to_json` returned."""
        if data.get("type") != cls.type:
            raise ValueError(f"Expected a {cls.type!r} tokeniser, not {data.get('type')!r}.")
        return cls([(merge["left"], merge["right"], merge["count"]) for merge in data["merges"]])
