"""Cleaning a dataset's text, as named steps, and the funnel of what each step did.

Real training pipelines clean text between reading it and tokenising it: they
normalise it, strip what is not text, and drop what would teach the model nothing or
the wrong thing (repeats, scraps, another language). Here each of those is a small
pure function, named, chosen when a dataset is made, and recorded in its manifest
with how many passages it changed or dropped and a few examples of each.

**None of the steps is on by default.** A dataset made without asking for any is
exactly what the lab has always made from the same sources (a test checks the built-in
sample's text is unchanged), so earlier runs and the calibrated experiments still
reproduce. Each step can change text, so none is safe to switch on unasked.

The steps act on passages (`records.passages`: pieces of a document ending after a blank
line), in the order chosen, over every document in turn:

- `nfc`: Unicode normalisation to NFC, so a letter with an accent is one code point
  whether it was typed as one or as a letter and a combining accent.
- `control_characters`: control characters (Unicode category Cc) removed, except the
  tab and the line breaks.
- `whitespace`: runs of spaces and tabs become one space, spaces at the end of a line
  go, Windows line ends become plain ones, and three or more line breaks become two.
- `exact_duplicates`: a passage whose text (ignoring the white space around it) has been
  seen already, in this document or an earlier one, is dropped.
- `min_length`: a passage shorter than `min_chars` (ignoring the white space around it)
  is dropped.
- `near_duplicates`: a passage most of whose five-word runs ("shingles") are shared with
  a passage kept already is dropped. The share is estimated with MinHash: each passage
  keeps the smallest of its shingles' hashes under `_HASHES` different hash functions,
  and two passages agree in about that share of them; passages are only compared when
  a band of their minimums matches exactly (locality-sensitive hashing).
- `language`: a crude language filter. It drops a passage less than `min_share` of whose
  letters are in the chosen writing system (`script`): it tests the alphabet, not the
  language, so English and French both pass a "latin" filter and Russian does not.

A document every passage of which is dropped is skipped, with the reason.
"""

import hashlib
import re
import unicodedata
import zlib
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from modellab.datasets.records import passages

EXAMPLES = 3  # examples kept of what each step changed or dropped
EXAMPLE_CHARS = 200  # the most of one example kept

StepName = Literal["nfc", "control_characters", "whitespace", "exact_duplicates", "min_length", "near_duplicates", "language"]

LABELS: dict[str, str] = {
    "nfc": "Unicode normalised (NFC)",
    "control_characters": "Control characters removed",
    "whitespace": "White space collapsed",
    "exact_duplicates": "Exact duplicate passages dropped",
    "min_length": "Short passages dropped",
    "near_duplicates": "Near-duplicate passages dropped",
    "language": "Passages in another writing system dropped (crude)",
}


class CleaningStep(BaseModel):
    """One cleaning step a request asks for, with its options (each has a default)."""

    model_config = ConfigDict(extra="forbid")

    name: StepName
    min_chars: int = Field(default=20, ge=1, le=10_000)  # min_length
    threshold: float = Field(default=0.8, ge=0.5, le=1.0)  # near_duplicates: the share of shingles in common
    script: Literal["latin", "cyrillic", "greek"] = "latin"  # language
    min_share: float = Field(default=0.5, ge=0.0, le=1.0)  # language: the least share of letters in `script`

    def options(self) -> dict:
        """Only the options this step uses, as recorded in the manifest."""
        used = {"min_length": ["min_chars"], "near_duplicates": ["threshold"], "language": ["script", "min_share"]}
        return {key: getattr(self, key) for key in used.get(self.name, [])}


# ---------------------------------------------------------------- the steps that change text


def normalise_nfc(text: str) -> str:
    """`text` in Unicode normal form C (composed)."""
    return unicodedata.normalize("NFC", text)


_KEPT_CONTROLS = {"\t", "\n", "\r"}


def remove_control_characters(text: str) -> str:
    """`text` without its control characters (category Cc), the tab and line breaks kept."""
    return "".join(char for char in text if char in _KEPT_CONTROLS or unicodedata.category(char) != "Cc")


_SPACES = re.compile(r"[ \t]+")
_LINE_END_SPACE = re.compile(r" +\n")
_MANY_BREAKS = re.compile(r"\n{3,}")


def collapse_whitespace(text: str) -> str:
    """`text` with runs of spaces and tabs made one space, no spaces before a line
    break, Windows line ends made plain, and at most one blank line in a row."""
    text = text.replace("\r\n", "\n")
    text = _SPACES.sub(" ", text)
    text = _LINE_END_SPACE.sub("\n", text)
    return _MANY_BREAKS.sub("\n\n", text)


# ---------------------------------------------------------------- the steps that drop passages


def is_too_short(passage: str, min_chars: int) -> bool:
    """Whether the passage, without the white space around it, is under `min_chars` long."""
    return len(passage.strip()) < min_chars


_SCRIPT_LETTERS = {
    "latin": re.compile(r"[A-Za-zÀ-ɏḀ-ỿ]"),
    "cyrillic": re.compile(r"[Ѐ-ԯ]"),
    "greek": re.compile(r"[Ͱ-Ͽἀ-῿]"),
}
_LETTER = re.compile(r"[^\W\d_]")


def script_share(passage: str, script: str) -> float | None:
    """The share of the passage's letters that are in `script`; None if it has no letters."""
    letters = len(_LETTER.findall(passage))
    if letters == 0:
        return None
    return len(_SCRIPT_LETTERS[script].findall(passage)) / letters


_WORDS = re.compile(r"\w+")
SHINGLE_WORDS = 5
_HASHES = 64  # MinHash functions per passage
_BANDS = 16  # bands of _HASHES // _BANDS minimums each, for finding candidates
_PRIME = (1 << 31) - 1  # hashes are taken modulo this prime, so a product fits in 64 bits


def shingles(passage: str, size: int = SHINGLE_WORDS) -> set[str]:
    """The passage's runs of `size` words in a row (lower case); a passage of fewer
    words is one shingle of all of them, and one of no words has none."""
    words = _WORDS.findall(passage.casefold())
    if len(words) <= size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


# The MinHash functions h(x) = (a x + b) mod p, from fixed numbers, so every build agrees.
_COEFFICIENTS = [(zlib.crc32(f"a{i}".encode()) % (_PRIME - 1) + 1, zlib.crc32(f"b{i}".encode()) % _PRIME) for i in range(_HASHES)]


def minhash(items: set[str]) -> tuple[int, ...]:
    """The MinHash signature of a set: for each hash function, the smallest hash of any item.

    Each item is hashed once (CRC-32 of its UTF-8, the same in every process), then the
    `_HASHES` functions are applied to all of them at once with NumPy.
    """
    import numpy  # here: only this step needs it

    hashes = numpy.array([zlib.crc32(item.encode("utf-8")) % _PRIME for item in items], dtype=numpy.uint64)  # (S,)
    a = numpy.array([a for a, _ in _COEFFICIENTS], dtype=numpy.uint64)[:, None]  # (H, 1)
    b = numpy.array([b for _, b in _COEFFICIENTS], dtype=numpy.uint64)[:, None]  # (H, 1)
    return tuple(int(value) for value in ((a * hashes[None, :] + b) % _PRIME).min(axis=1))  # (H,)


def similarity(first: tuple[int, ...], second: tuple[int, ...]) -> float:
    """The estimated share of shingles two passages have in common (their Jaccard
    similarity): the share of positions where their signatures agree."""
    return sum(x == y for x, y in zip(first, second, strict=True)) / len(first)


class _NearDuplicates:
    """The signatures of the passages kept so far, with an index of their bands."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.kept: list[tuple[int, ...]] = []
        self.bands: dict[tuple[int, tuple[int, ...]], list[int]] = {}

    def is_duplicate(self, passage: str) -> bool:
        items = shingles(passage)
        if not items:
            return False
        signature = minhash(items)
        rows = _HASHES // _BANDS
        keys = [(band, signature[band * rows : (band + 1) * rows]) for band in range(_BANDS)]
        candidates = {index for key in keys for index in self.bands.get(key, [])}
        if any(similarity(signature, self.kept[index]) >= self.threshold for index in candidates):
            return True
        for key in keys:
            self.bands.setdefault(key, []).append(len(self.kept))
        self.kept.append(signature)
        return False


# ---------------------------------------------------------------- applying the steps


def _example(text: str) -> str:
    return text if len(text) <= EXAMPLE_CHARS else text[:EXAMPLE_CHARS] + "…"


class Cleaner:
    """Applies the chosen steps to documents one at a time, counting what each did.

    Dropping steps remember what they have seen across documents (a passage repeated
    in a later file is still a duplicate). `funnel()` reports, for each step, the
    passages and characters going in and coming out, how many it changed or dropped,
    and up to `EXAMPLES` examples.
    """

    def __init__(self, steps: list[CleaningStep]) -> None:
        self.steps = steps
        self.passages_in = self.passages_out = 0
        self._seen: set[bytes] = set()
        self._near = {index: _NearDuplicates(step.threshold) for index, step in enumerate(steps) if step.name == "near_duplicates"}
        self._counts = [
            {"name": step.name, "label": LABELS[step.name], "options": step.options(),
             "passages_in": 0, "passages_out": 0, "chars_in": 0, "chars_out": 0, "changed": 0, "dropped": 0, "examples": []}
            for step in steps
        ]  # fmt: skip

    def _changer(self, step: CleaningStep) -> Callable[[str], str] | None:
        return {"nfc": normalise_nfc, "control_characters": remove_control_characters, "whitespace": collapse_whitespace}.get(step.name)

    def _drops(self, index: int, step: CleaningStep, passage: str) -> bool:
        if step.name == "exact_duplicates":
            key = hashlib.blake2b(passage.strip().encode("utf-8"), digest_size=16).digest()
            if key in self._seen:
                return True
            self._seen.add(key)
            return False
        if step.name == "min_length":
            return is_too_short(passage, step.min_chars)
        if step.name == "near_duplicates":
            return self._near[index].is_duplicate(passage)
        share = script_share(passage, step.script)  # "language"
        return share is not None and share < step.min_share

    def clean(self, text: str) -> str:
        """One document, cleaned. With no steps it is `text` itself, unchanged."""
        pieces = [piece for _, piece in passages(text)]
        self.passages_in += len(pieces)
        if not self.steps:
            self.passages_out += len(pieces)
            return text
        for index, step in enumerate(self.steps):
            counts = self._counts[index]
            counts["passages_in"] += len(pieces)
            counts["chars_in"] += sum(map(len, pieces))
            change = self._changer(step)
            kept = []
            for piece in pieces:
                if change is not None:
                    after = change(piece)
                    if after != piece:
                        counts["changed"] += 1
                        if len(counts["examples"]) < EXAMPLES:
                            counts["examples"].append({"before": _example(piece), "after": _example(after)})
                    if after:
                        kept.append(after)
                    else:
                        counts["dropped"] += 1
                elif self._drops(index, step, piece):
                    counts["dropped"] += 1
                    if len(counts["examples"]) < EXAMPLES:
                        counts["examples"].append({"removed": _example(piece)})
                else:
                    kept.append(piece)
            pieces = kept
            counts["passages_out"] += len(pieces)
            counts["chars_out"] += sum(map(len, pieces))
        self.passages_out += len(pieces)
        return "".join(pieces)

    def funnel(self) -> dict:
        """What cleaning did: `{"steps": [...], "passages_in", "passages_out"}`."""
        return {"steps": [dict(counts) for counts in self._counts], "passages_in": self.passages_in, "passages_out": self.passages_out}


# ---------------------------------------------------------------- what a run trained on


def _text_hashes(directory, info) -> tuple[str, dict]:
    """A dataset's fingerprint and the SHA-256 of each split's text. A dataset kept as
    text files has no fingerprint in its manifest: its text files are hashed now, and its
    fingerprint is the hash over theirs."""
    from modellab.datasets import records

    if info.format_version >= 2:
        return info.fingerprint, {name: split["text_sha256"] for name, split in info.splits.items()}
    hashes = {name: records.file_sha256(directory / f"{split}.txt") for split, name in records.FILE_SPLITS.items()}
    files = [{"path": f"{split}.txt", "sha256": hashes[name]} for split, name in records.FILE_SPLITS.items()]
    return records.fingerprint(files), hashes


def trained_on(data_dir, config: dict) -> dict:
    """What a run with `config` trains on, exactly, for its config: the dataset (its
    fingerprint, the hash of each split's text, the cleaning steps it was made with),
    the tokeniser (the hash of its `tokeniser.json`) and how windows are sampled."""
    import hashlib
    from datetime import UTC, datetime
    from pathlib import Path

    from modellab.datasets.shards import check_sampling
    from modellab.datasets.store import _dataset_dir, get_dataset

    info = get_dataset(data_dir, config["dataset_id"])
    fingerprint, texts = _text_hashes(_dataset_dir(data_dir, info.id), info)
    tokeniser = Path(data_dir) / "tokenisers" / config["tokeniser_id"] / "tokeniser.json"
    return {
        "dataset_id": info.id,
        "dataset_name": info.name,
        "format_version": info.format_version,
        "dataset_fingerprint": fingerprint,
        "text_sha256": texts,
        "cleaning": [{"name": step["name"], "options": step["options"]} for step in (info.cleaning or {}).get("steps", [])],
        "tokeniser_id": config["tokeniser_id"],
        "tokeniser_sha256": hashlib.sha256(tokeniser.read_bytes()).hexdigest(),
        "sampling": check_sampling(config),
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def check_trained_on(data_dir, config: dict) -> dict:
    """Whether a run's data is still what it trained on: `{"state", "message",
    "recorded", "now"}`, the state one of "same", "same_text" (the dataset is kept in
    another form, converted to records, say, but its text is the same), "changed", "gone"
    and "not_recorded" (a run made before runs recorded it)."""
    from modellab.errors import LabError

    recorded = config.get("trained_on")
    if not isinstance(recorded, dict):
        return {"state": "not_recorded", "recorded": None, "now": None,
                "message": "This run was made before runs recorded exactly what they trained on."}  # fmt: skip
    try:
        now = trained_on(data_dir, {**config, "sampling": recorded.get("sampling", "random")})
    except (LabError, OSError) as error:
        why = error.message if isinstance(error, LabError) else f"a file cannot be read ({error.strerror})"
        return {"state": "gone", "recorded": recorded, "now": None,
                "message": f"The dataset or tokeniser this run trained on is no longer usable: {why.rstrip('.')}."}  # fmt: skip
    same_tokeniser = now["tokeniser_sha256"] == recorded.get("tokeniser_sha256")
    if same_tokeniser and now["dataset_fingerprint"] == recorded.get("dataset_fingerprint"):
        state, message = "same", "The dataset and tokeniser are exactly as they were when this run was made."
    elif same_tokeniser and now["text_sha256"] == recorded.get("text_sha256"):
        state, message = "same_text", "The dataset is kept in another form now (as records, or as text files), but its text is the same."
    else:
        state, message = "changed", "The dataset or tokeniser has changed since this run was made, so its results may not be reproduced from them."
    return {"state": state, "message": message, "recorded": recorded, "now": now}


# ---------------------------------------------------------------- the pipeline, stage by stage

SHOWN_TOKENS = 16  # ids of a shard shown beside their bytes
SHOWN_CHARS = 300  # characters of a record shown


def describe(data_dir, dataset_id: str) -> dict:
    """The dataset's pipeline, stage by stage, with its own counts and sizes and one
    example from each file format: its sources, cleaning (the funnel), records (Parquet
    files and a row of each split) and token shards (for each tokeniser that encoded it,
    the start of its first shard: the bytes beside the ids and their text)."""
    from pathlib import Path

    from modellab.datasets import records, shards
    from modellab.datasets.store import _dataset_dir, get_dataset
    from modellab.errors import LabError
    from modellab.tokenisers.store import load_tokeniser

    info = get_dataset(data_dir, dataset_id)
    directory = _dataset_dir(data_dir, dataset_id)
    stages: list[dict] = [{
        "stage": "sources", "sources": info.sources, "documents": len(info.files), "skipped": len(info.skipped),
    }]  # fmt: skip
    stages.append({"stage": "cleaning", **(info.cleaning or {"steps": [], "passages_in": None, "passages_out": None})})
    if info.format_version >= 2:
        examples = {}
        for split, name in records.FILE_SPLITS.items():
            paths = records.split_files(directory, info.data_files, split)
            if paths:
                [row] = records.first_rows(paths[0], 1) or [None]
                if row is not None:
                    row = {**row, "text": _example_of(row["text"], SHOWN_CHARS)}
                examples[name] = {"file": paths[0].relative_to(directory).as_posix(), "row": row}
        stages.append({
            "stage": "records", "format": "parquet", "files": info.data_files, "splits": info.splits,
            "bytes": sum(entry["bytes"] for entry in info.data_files), "split_rule": info.split_rule,
            "fingerprint": info.fingerprint, "examples": examples,
        })  # fmt: skip
    else:
        files = [directory / f"{split}.txt" for split in records.FILE_SPLITS]
        stages.append({
            "stage": "records", "format": "text", "convertible": True,
            "files": [{"path": path.name, "bytes": path.stat().st_size} for path in files if path.is_file()],
            "example": _example_of(files[0].read_bytes()[: SHOWN_CHARS * 4].decode("utf-8", "ignore"), SHOWN_CHARS),
        })  # fmt: skip
    encodings = []
    for folder in sorted(path for path in (directory / "encoded").glob("*") if path.is_dir()):
        manifest = shards.read_manifest(folder)
        if manifest is None:
            continue
        entry = {"tokeniser_id": folder.name, "dtype": manifest["tokeniser"]["dtype"], "splits": {}}
        for name, split in manifest.get("splits", {}).items():
            entry["splits"][name] = {"tokens": split["tokens"], "shards": len(split["shards"]),
                                     "bytes": sum((folder / shard["file"]).stat().st_size for shard in split["shards"]
                                                  if (folder / shard["file"]).is_file())}  # fmt: skip
        first = next((split["shards"][0] for split in manifest.get("splits", {}).values() if split["shards"]), None)
        if first is not None:
            item = {"uint16": 2, "uint32": 4}[entry["dtype"]]
            raw = (folder / first["file"]).read_bytes()[: SHOWN_TOKENS * item]
            ids = [int.from_bytes(raw[i : i + item], "little") for i in range(0, len(raw), item)]
            try:
                tokeniser = load_tokeniser(data_dir, folder.name)
                texts = [tokeniser.token_text(token) for token in ids]
            except LabError:
                texts = None  # the tokeniser has gone; the ids are still shown
            entry["example"] = {"file": first["file"], "bytes": [raw[i : i + item].hex(" ") for i in range(0, len(raw), item)],
                                "ids": ids, "texts": texts}  # fmt: skip
        encodings.append(entry)
    stages.append({"stage": "shards", "encodings": encodings})
    stages.append({"stage": "loader", "modes": list(shards.SAMPLING_MODES), "map_above_bytes": shards.MAP_ABOVE_BYTES})
    return {"dataset_id": info.id, "format_version": info.format_version, "fingerprint": info.fingerprint,
            "data_folder": str(Path(directory)), "stages": stages}  # fmt: skip


def _example_of(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "…"
