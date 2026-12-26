"""Portable v1 JSON. One sparse row per line keeps reading and writing bounded.

The opening line holds the header, including the frozen tokeniser. Each following
row is [history, total, [target, count, ...]]. Rows and targets are ordered by ID.
The collection and the portable CLI use the same encoder and checked decoder.
"""
import base64
import hashlib
import io
import json
import math
import os
import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from modellab.canonical import canonical_ascii
from modellab.datasets.input_evidence import is_v1_evidence
from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.ngram import limits
from modellab.ngram.core import CountModel, CountRow
from modellab.tokenisers.base import Tokeniser
from modellab.tokenisers.store import tokeniser_from_bytes
from modellab.tokenisers.word import WordTokeniser

MODEL_ID = re.compile(r"[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}")
CATALOGUE_ID = re.compile(r"[0-9a-f]{12}")
LOCATION_ID = re.compile(r"local|[0-9a-f]{32}")
_HEADER_BYTES = 2 * 1024**2
_ROW_BYTES = 160 * 1024
_META = {"id", "dataset_name", "dataset_private", "token_location_id", "fit_seconds"}
_STATS = {"order", "alpha", "vocab_size", "training_tokens", "contexts", "pairs"}
_PREFIX = b'{"header":'
_SUFFIX = b',"rows":[\n'


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _real(value):
    return type(value) in (int, float) and math.isfinite(value)


def _fields(obj, keys):
    return isinstance(obj, dict) and obj.keys() == keys


def _distinct(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "Repeated field in JSON.")
    return obj


def checked_tokeniser(raw: bytes) -> Tokeniser:
    """Bound the vocabulary and expanded byte pieces *before* building a tokeniser."""
    _check(len(raw) <= limits.MAX_TOKENISER_BYTES, "The tokeniser file is too large.")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=_distinct)
    if isinstance(data, dict) and data.get("type") == WordTokeniser.type:
        tokeniser = WordTokeniser.from_json(data)
        sizes = [len(piece.encode("utf-8")) for piece in tokeniser.pieces]
        _check(tokeniser.vocab_size <= limits.MAX_VOCAB and max(sizes, default=0) <= limits.MAX_PIECE_BYTES
               and sum(sizes) <= limits.MAX_EXPANDED_BYTES, "Whole-word tokens exceed this lesson's limits.")
        return tokeniser
    if _fields(data, {"type", "chars"}) and data["type"] == "char":
        chars = data["chars"]
        _check(isinstance(chars, list) and len(chars) < limits.MAX_VOCAB
               and all(isinstance(c, str) and len(c) == 1 and c.encode("utf-8") for c in chars)
               and len(set(chars)) == len(chars), "Invalid character vocabulary.")
    else:
        _check(_fields(data, {"type", "merges"}) and data["type"] == "bpe", "Unknown tokeniser description.")
        merges = data["merges"]
        _check(isinstance(merges, list) and len(merges) <= limits.MAX_VOCAB - 256, "Invalid byte-pair vocabulary size.")
        sizes = [1] * 256
        total = 256
        seen = set()
        for merge in merges:
            _check(_fields(merge, {"left", "right", "count"}), "Invalid byte-pair merge.")
            left, right = merge["left"], merge["right"]
            _check(all(_integer(v, 0, len(sizes)-1) for v in (left, right))
                   and type(merge["count"]) is int and merge["count"] > 0
                   and (left, right) not in seen, "Invalid byte-pair merge IDs or count.")
            seen.add((left, right))
            size = sizes[left] + sizes[right]
            total += size
            _check(size <= limits.MAX_PIECE_BYTES and total <= limits.MAX_EXPANDED_BYTES,
                   "Byte-pair token text exceeds this lesson's expanded byte limit.")
            sizes.append(size)
    return tokeniser_from_bytes(raw)


@dataclass
class SavedBaseline:
    model: CountModel
    tokeniser_bytes: bytes
    metadata: dict
    input_evidence: dict
    tokeniser: Tokeniser
    saved_bytes: int = 0

    def summary(self):
        return {**self.metadata, **_stats(self.model), "saved_bytes": self.saved_bytes,
                "tokeniser_type": self.tokeniser.type, "input_evidence": self.input_evidence,
                "dataset_id": self.input_evidence["dataset_id"], "tokeniser_id": self.input_evidence["tokeniser_id"]}


def _stats(model):
    return {"order": model.order, "alpha": model.alpha, "vocab_size": model.vocab_size,
            "training_tokens": model.training_tokens, "contexts": model.context_count, "pairs": model.pair_count}


def _header(baseline):
    return {"version": 1, **baseline.metadata, **_stats(baseline.model),
            "tokeniser_base64": base64.b64encode(baseline.tokeniser_bytes).decode("ascii"),
            "input_evidence": baseline.input_evidence}


def _open_header(header, expected_id):
    _check(_fields(header, _META | _STATS | {"version", "tokeniser_base64", "input_evidence"}),
           "Incomplete or unsupported saved model header.")
    _check(_integer(header["version"], 1, 1), "Unsupported saved model version.")
    mid = header["id"]
    _check(isinstance(mid, str) and MODEL_ID.fullmatch(mid) and (expected_id is None or mid == expected_id),
           "Unexpected saved model ID.")
    _check(isinstance(header["dataset_name"], str) and 0 < len(header["dataset_name"]) <= 4096
           and type(header["dataset_private"]) is bool, "Invalid saved source information.")
    header["dataset_name"].encode("utf-8")
    _check(isinstance(header["token_location_id"], str) and LOCATION_ID.fullmatch(header["token_location_id"]),
           "Invalid token location.")
    _check(_real(header["fit_seconds"]) and header["fit_seconds"] >= 0, "Invalid fit duration.")
    order, n, vocab, alpha = (header[key] for key in ("order", "training_tokens", "vocab_size", "alpha"))
    _check(_integer(order, 2, 3) and _integer(n, order, limits.MAX_TRAIN_IDS)
           and _integer(vocab, 1, limits.MAX_VOCAB), "Invalid fit dimensions.")
    _check(_real(alpha) and alpha > 0 and math.isfinite(alpha * vocab), "Invalid smoothing mass.")
    header["alpha"] = float(alpha)  # A JSON integer spelling is the same smoothing mass.
    maximum = sum(n - length for length in range(1, order))
    _check(_integer(header["contexts"], 1, maximum) and _integer(header["pairs"], header["contexts"], maximum),
           "Invalid totals of saved contexts or pairs.")
    evidence = header["input_evidence"]
    _check(is_v1_evidence(evidence) and CATALOGUE_ID.fullmatch(evidence["dataset_id"])
           and CATALOGUE_ID.fullmatch(evidence["tokeniser_id"])
           and _fields(evidence, {"version", "dataset_id", "tokeniser_id", "dataset_fingerprint", "tokeniser_sha256", "splits"})
           and all(_fields(split, {"tokens", "text_sha256", "ids_sha256"}) for split in evidence["splits"].values())
           and evidence["splits"]["train"]["tokens"] == n
           and _integer(evidence["splits"]["val"]["tokens"], 0, limits.MAX_VAL_IDS), "Invalid input fingerprints or split counts.")
    _check(isinstance(header["tokeniser_base64"], str), "Invalid tokeniser bytes.")
    raw = base64.b64decode(header["tokeniser_base64"], validate=True)
    _check(hashlib.sha256(raw).hexdigest() == evidence["tokeniser_sha256"], "Saved tokeniser fingerprint differs.")
    tokeniser = checked_tokeniser(raw)
    _check(tokeniser.vocab_size == vocab, "Saved vocabulary differs from the tokeniser.")
    return raw, tokeniser


def _json(value):
    return canonical_ascii(value)


def _write(file, baseline, should_stop):
    header = _header(baseline)
    file.write(_PREFIX + _json(header) + _SUFFIX)
    rows = baseline.model.rows
    for i, history in enumerate(sorted(rows)):
        if i % 2048 == 0:
            should_stop()
        row = rows[history]
        pairs = [value for target in sorted(row.counts) for value in (target, row.counts[target])]
        file.write(_json([history, row.total, pairs]))
        file.write(b',\n' if i + 1 < len(rows) else b'\n')
        _check(file.tell() <= limits.MAX_ARTIFACT_BYTES, "The count file exceeds this lesson's size limit.")
    file.write(b']}\n')


def _read_header(file, size, expected_id):
    _check(0 < size <= limits.MAX_ARTIFACT_BYTES, "The count file is empty or too large.")
    line = file.readline(_HEADER_BYTES + 1)
    _check(len(line) <= _HEADER_BYTES and line.startswith(_PREFIX) and line.endswith(_SUFFIX),
           "Unreadable saved count header. Use a v1 export from the lab.")
    header = json.loads(line[len(_PREFIX):-len(_SUFFIX)], object_pairs_hook=_distinct)
    raw, tokeniser = _open_header(header, expected_id)
    return header, raw, tokeniser


def _summary(header, tokeniser, size):
    return {**{key: header[key] for key in _META | _STATS},
            "input_evidence": header["input_evidence"], "dataset_id": header["input_evidence"]["dataset_id"],
            "tokeniser_id": header["input_evidence"]["tokeniser_id"], "saved_bytes": size, "tokeniser_type": tokeniser.type}


def _decode(file, size, expected_id=None, *, keep=True, check_stop=lambda: None):
    header, raw, tokeniser = _read_header(file, size, expected_id)
    order, n, vocab, alpha = (header[key] for key in ("order", "training_tokens", "vocab_size", "alpha"))
    # Reuse the same integer objects throughout the decoded sparse table.
    ids = tuple(range(vocab))
    totals, previous, pairs, rows = [0] * order, (), 0, {}
    for i in range(header["contexts"]):
        if i % 2048 == 0:
            check_stop()
        line = file.readline(_ROW_BYTES + 1)
        ending = b',\n' if i + 1 < header["contexts"] else b'\n'
        _check(len(line) <= _ROW_BYTES and line.endswith(ending), "Missing or malformed saved count row.")
        record = json.loads(line[:-len(ending)])
        _check(isinstance(record, list) and len(record) == 3, "Invalid count row.")
        history, total, flat = record
        _check(isinstance(history, list) and 1 <= len(history) < order
               and all(_integer(x, 0, vocab-1) for x in history), "Invalid history IDs.")
        history = tuple(ids[x] for x in history)
        _check(history > previous, "Repeated or unordered saved history.")
        previous = history
        _check(_integer(total, 1, n-len(history)) and isinstance(flat, list)
               and 0 < len(flat) <= 2*vocab and len(flat) % 2 == 0, "Invalid saved pair counts.")
        last, sum_counts, counts = -1, 0, {}
        for j in range(0, len(flat), 2):
            target, count = flat[j], flat[j+1]
            _check(_integer(target, last+1, vocab-1) and _integer(count, 1, total),
                   "Invalid, repeated or unordered target count.")
            last = target
            sum_counts += count
            if keep:
                counts[ids[target]] = count
        totals[len(history)] += total
        pairs += len(flat)//2
        _check(sum_counts == total and totals[len(history)] <= n-len(history)
               and pairs <= header["pairs"] and alpha / (total + alpha*vocab) > 0, "Inconsistent count totals or smoothing.")
        if keep:
            rows[history] = CountRow(total, counts)
    _check(file.read(4) == b']}\n' and file.tell() == size, "Unexpected data after the saved counts.")
    _check(pairs == header["pairs"] and all(totals[k] == n-k for k in range(1, order)),
           "Count totals differ from the recorded training length.")
    meta = {key: header[key] for key in _META}
    if keep:
        return SavedBaseline(CountModel(order, alpha, vocab, n, rows, pairs), raw, meta,
                             header["input_evidence"], tokeniser, size)
    return _summary(header, tokeniser, size)


@contextmanager
def _read_errors():
    try:
        yield
    except FileNotFoundError:
        raise LabError("ngram_not_found", "This saved model is unavailable.", "Choose another model or fit it again.", 404) from None
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise LabError("ngram_unreadable", f"The saved model could not be read ({exc}).",
                       "Choose a healthy model, or delete the damaged record and fit again.", 409) from exc


def model_filename(model_id):
    """The file name of a saved n-gram model; `ngram_not_found` for an id that is not one."""
    if not isinstance(model_id, str) or not MODEL_ID.fullmatch(model_id):
        raise LabError("ngram_not_found", "Invalid saved model ID.", "Choose a model from the list.", 404)
    return model_id + ".json"


@contextmanager
def collection(data_dir, create=False):
    with Folder.at(Path(data_dir)) as root, root.folder("ngram", create=create) as folder:
        yield folder


def read_model(data_dir, model_id, *, check_stop=lambda: None):
    name = model_filename(model_id)
    with _read_errors(), collection(data_dir) as folder, folder.open(name, "rb") as file:
        return _decode(file, os.fstat(file.fileno()).st_size, model_id, check_stop=check_stop)


def load_artifact(path: Path) -> SavedBaseline:
    path = Path(path)
    with _read_errors(), Folder.at(path.parent) as folder, folder.open(path.name, "rb") as file:
        return _decode(file, os.fstat(file.fileno()).st_size)


@contextmanager
def staged_artifact(folder, baseline, check_stop=lambda: None):
    """Write and validate before the caller's atomic completion decision."""
    temporary = f".{uuid.uuid4().hex}.part"
    try:
        with folder.open(temporary, "xb", permissions=0o600) as output:
            _write(output, baseline, check_stop)
        with folder.open(temporary, "rb") as file:
            summary = _decode(file, os.fstat(file.fileno()).st_size, baseline.metadata["id"],
                              keep=False, check_stop=check_stop)
        yield temporary, summary
    finally:
        folder.unlink(temporary)


def save_artifact(path: Path, baseline: SavedBaseline) -> None:
    path = Path(path)
    with Folder.at(path.parent) as folder, staged_artifact(folder, baseline) as (temporary, _):
        folder.rename(temporary, path.name)


def export(data_dir, model_id):
    name = model_filename(model_id)
    with _read_errors(), collection(data_dir) as folder, folder.open(name, "rb") as file:
        size = os.fstat(file.fileno()).st_size
        _check(0 < size <= limits.MAX_ARTIFACT_BYTES, "Invalid count file size.")
        raw = file.read(size + 1)
        _check(len(raw) == size, "The count file changed during the read.")
        _decode(io.BytesIO(raw), size, model_id, keep=False)
        return raw


def _metadata(folder, name, model_id, cache):
    """Navigation checks the bounded header and the open file's actual size."""
    with folder.open(name, "rb") as file:
        node = os.fstat(file.fileno())
        key = (node.st_dev, node.st_ino, node.st_ctime_ns, node.st_mtime_ns, node.st_size)
        if model_id not in cache or cache[model_id][0] != key:
            header, _, tokeniser = _read_header(file, node.st_size, model_id)
            cache[model_id] = key, _summary(header, tokeniser, node.st_size)
        return cache[model_id][1]


def metadata(data_dir, model_id, cache):
    name = model_filename(model_id)
    with _read_errors(), collection(data_dir) as folder:
        return _metadata(folder, name, model_id, cache)


def list_models(data_dir, cache):
    """Report saved metadata per file. Explicit model operations check every count."""
    found = []
    with _read_errors():
        try:
            with collection(data_dir) as folder:
                for name in folder.names():
                    model_id = name.removesuffix(".json")
                    if name == model_id or not MODEL_ID.fullmatch(model_id):
                        continue
                    try:
                        with _read_errors():
                            found.append(_metadata(folder, name, model_id, cache))
                    except LabError as exc:
                        found.append({"id": model_id, "error": {"code": exc.code, "message": exc.message, "hint": exc.hint}})
        except FileNotFoundError:
            pass
    return found


def delete(data_dir, model_id):
    name = model_filename(model_id)
    with _read_errors(), collection(data_dir) as folder:
        if folder.lstat(name) is None:
            raise FileNotFoundError(name)
        folder.unlink(name)
