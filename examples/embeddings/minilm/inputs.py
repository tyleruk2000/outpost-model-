"""Read a core-owned MiniLM selection and freeze its single-stretch training rows."""

import hashlib
import json
import os
import re
import stat
import unicodedata
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from assets import AssetError, _directory, _file_identity

if TYPE_CHECKING:
    from reader import MiniLM

MAX_BUNDLE_BYTES = 8 * 1024**2
MAX_SELECTION_BYTES = 16 * 1024**2
MAX_PREPARED_BYTES = 8 * 1024**2
MAX_QUESTIONS, MAX_PASSAGES, MAX_GRADES = 200, 512, 25_000
MAX_CONTENT_TOKENS = 254
PAD_ID, OPENING_ID, CLOSING_ID = 0, 101, 102
TOKENISER_FILES = ("special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")
FILES = {"bundle.jsonl": MAX_BUNDLE_BYTES, "selection.json": MAX_SELECTION_BYTES}
MEASURED_SPLITS = ("train", "validation")
SPLITS = (*MEASURED_SPLITS, "final")
SHA = re.compile(r"[a-f0-9]{64}")
BUNDLE_ID = re.compile("pair_" + SHA.pattern)
CORPUS_ID = re.compile("cor_" + SHA.pattern)
PASSAGE_ID = re.compile("pas_" + SHA.pattern)
QUERY_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,95}")


class InputError(ValueError):
    """The projected input could not be read, verified or prepared."""


@dataclass(frozen=True)
class Passage:
    id: str
    text: str


@dataclass(frozen=True)
class TrainingQuery:
    id: str
    version: int
    text: str
    positive_ids: tuple[str, ...]
    negative_ids: tuple[str, ...]


@dataclass(frozen=True)
class EvaluationQuery:
    id: str
    version: int
    text: str
    split: str
    inventory_ids: tuple[str, ...]
    grades: Mapping[str, int]
    answer_status: str


@dataclass(frozen=True)
class SplitEvidence:
    families: int
    passages: int
    queries: int
    judgements: int
    inventory_sha256: str
    evidence_sha256: str


@dataclass(frozen=True)
class MinilmInput:
    bundle_jsonl: bytes
    selection_json: bytes
    bundle_id: str
    corpus_id: str
    bundle_sha256: str
    selection_sha256: str
    private: bool
    source_kind: str
    source_revision: str | None
    judgements_sha256: str
    splits: Mapping[str, SplitEvidence]
    training_queries: tuple[TrainingQuery, ...]
    training_passages: tuple[Passage, ...]
    evaluation_queries: tuple[EvaluationQuery, ...]
    evaluation_passages: tuple[Passage, ...]


@dataclass(frozen=True)
class PreparedPassage:
    id: str
    input_ids: tuple[int, ...]


@dataclass(frozen=True)
class PreparedQuery:
    id: str
    version: int
    input_ids: tuple[int, ...]
    positive_ids: tuple[str, ...]
    negative_ids: tuple[str, ...]


@dataclass(frozen=True)
class ExcludedInput:
    id: str
    reason: str


@dataclass(frozen=True)
class ExcludedNegativeEdge:
    query_id: str
    passage_id: str
    reason: str


@dataclass(frozen=True)
class PreparedTrainingInput:
    manifest_json: bytes
    prepared_sha256: str
    selection_sha256: str
    tokeniser_sha256: str
    queries: tuple[PreparedQuery, ...]
    passages: tuple[PreparedPassage, ...]
    excluded_queries: tuple[ExcludedInput, ...]
    excluded_passages: tuple[ExcludedInput, ...]
    excluded_negative_edges: tuple[ExcludedNegativeEdge, ...]

    @property
    def counts(self) -> dict[str, int]:
        return {
            "eligible_training_queries": len(self.queries) + len(self.excluded_queries),
            "retained_training_queries": len(self.queries),
            "training_passages": len(self.passages) + len(self.excluded_passages),
            "retained_training_passages": len(self.passages),
            "excluded_queries": len(self.excluded_queries),
            "excluded_passages": len(self.excluded_passages),
            "excluded_negative_edges": len(self.excluded_negative_edges),
        }


def _canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _require(condition: bool, field: str) -> None:
    if not condition:
        raise InputError(f"The MiniLM input has invalid {field}.")


def _keys(value, fields: str, field: str) -> None:
    _require(type(value) is dict and value.keys() == set(fields.split()), field)


def _id(value, grammar, field: str) -> str:
    _require(type(value) is str and grammar.fullmatch(value) is not None, field)
    return value


def _int(value, limit: int, field: str, minimum: int = 0) -> int:
    _require(type(value) is int and minimum <= value <= limit, field)
    return value


def _text(value, limit: int, field: str) -> str:
    _require(type(value) is str and len(value) <= limit and "\0" not in value, field)
    # Canonical UTF-8 was checked before inspecting the records.
    _require(len(value.encode("utf-8")) <= limit, field)
    return value


def _ids(values, field: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    minimum = 0 if allow_empty else 1
    _require(type(values) is list and minimum <= len(values) <= MAX_PASSAGES, field)
    ids = tuple(_id(value, PASSAGE_ID, field) for value in values)
    _require(ids == tuple(sorted(set(ids))), field)
    return ids


def _ordered(records, parse, limit: int, field: str) -> tuple:
    _require(type(records) is list and len(records) <= limit, field)
    parsed = tuple(parse(record) for record in records)
    ids = tuple(item.id for item in parsed)
    _require(ids == tuple(sorted(set(ids))), field)
    return parsed


def _passage(record) -> Passage:
    _keys(record, "id text", "passage fields")
    return Passage(_id(record["id"], PASSAGE_ID, "passage ID"), _text(record["text"], 1536, "passage text"))


def _question(record) -> tuple[str, int, str]:
    text = _text(record["text"], 2048, "question text")
    _require(bool(text.strip()), "question text")
    return (_id(record["id"], QUERY_ID, "question ID"),
            _int(record["version"], 2**31 - 1, "question version", 1), text)


def _training_query(record) -> TrainingQuery:
    _keys(record, "id version text positive_ids negative_ids", "training question fields")
    positive = _ids(record["positive_ids"], "positive IDs")
    negative = _ids(record["negative_ids"], "negative IDs")
    _require(set(positive).isdisjoint(negative), "overlapping positive and negative IDs")
    return TrainingQuery(*_question(record), positive, negative)


def _evaluation_query(record) -> EvaluationQuery:
    _keys(record, "id version text split inventory_ids grades answer_status", "evaluation question fields")
    split, grades, status = record["split"], record["grades"], record["answer_status"]
    _require(split in MEASURED_SPLITS, "evaluation split")
    _require(status in ("known_answer", "declared_no_answer", "undetermined"), "answer status")
    inventory = _ids(record["inventory_ids"], "evaluation inventory IDs", allow_empty=True)
    _require(type(grades) is dict and len(grades) <= len(inventory) and grades.keys() <= set(inventory),
             "evaluation grade references")
    for grade in grades.values():
        _int(grade, 3, "grade")
    return EvaluationQuery(*_question(record), split, inventory, MappingProxyType(grades), status)


def _split_evidence(record) -> dict[str, SplitEvidence]:
    _keys(record, " ".join(SPLITS), "splits")
    evidence = {}
    for split in SPLITS:
        counts = record[split]
        _keys(counts, "families passages queries judgements inventory_sha256 evidence_sha256", "split evidence fields")
        evidence[split] = SplitEvidence(
            _int(counts["families"], 32, "family count"),
            _int(counts["passages"], MAX_PASSAGES, "split passage count"),
            _int(counts["queries"], MAX_QUESTIONS, "split question count"),
            _int(counts["judgements"], MAX_GRADES, "split judgement count"),
            _id(counts["inventory_sha256"], SHA, "inventory digest"),
            _id(counts["evidence_sha256"], SHA, "split digest"),
        )
    _require(sum(e.families for e in evidence.values()) <= 32, "total family count")
    _require(sum(e.passages for e in evidence.values()) <= MAX_PASSAGES, "total passage count")
    _require(sum(e.queries for e in evidence.values()) <= MAX_QUESTIONS, "total question count")
    _require(sum(e.judgements for e in evidence.values()) <= MAX_GRADES, "total judgement count")
    return evidence


def _check_joins(training_queries, training_passages, evaluation_queries, evaluation_passages, splits) -> None:
    evaluation = {query.id: query for query in evaluation_queries}
    eval_texts = {passage.id: passage.text for passage in evaluation_passages}
    eval_ids: set[str] = set()
    for split in MEASURED_SPLITS:
        queries = [query for query in evaluation_queries if query.split == split]
        evidence = splits[split]
        _require(len(queries) == evidence.queries, "split question count")
        if not queries:
            continue
        inventory = queries[0].inventory_ids
        _require(len(inventory) == evidence.passages and eval_ids.isdisjoint(inventory), "split inventory")
        _require(_sha(_canonical({"type": "inventory", "version": 1, "passage_ids": inventory}))
                 == evidence.inventory_sha256, "split inventory digest")
        _require(all(query.inventory_ids == inventory for query in queries), "inconsistent split inventories")
        _require(sum(len(query.grades) for query in queries) <= evidence.judgements, "evaluation grade count")
        eval_ids.update(inventory)
    _require(eval_ids == eval_texts.keys(), "evaluation passage union")

    train_ids: set[str] = set()
    for query in training_queries:
        measured = evaluation.get(query.id)
        _require(measured is not None and measured.split == "train"
                 and measured.version == query.version and measured.text == query.text, "training question reference")
        positive, negative = query.positive_ids, query.negative_ids
        _require(all(measured.grades.get(pid, -1) >= 2 for pid in positive), "training positive grade reference")
        _require(all(measured.grades.get(pid) == 0 for pid in negative), "training negative grade reference")
        train_ids.update(positive)
        train_ids.update(negative)
    _require(train_ids == {passage.id for passage in training_passages}, "training passage union")
    _require(all(eval_texts.get(passage.id) == passage.text for passage in training_passages),
             "inconsistent passage text")


def _decode(bundle_jsonl: bytes, selection_json: bytes) -> MinilmInput:
    try:
        selection = json.loads(selection_json.decode("utf-8"))
        _require(_canonical(selection) == selection_json, "canonical selection bytes")
    except InputError:
        raise
    except (ValueError, RecursionError) as error:
        raise InputError("The MiniLM input must use canonical UTF-8 JSON selection bytes.") from error
    _keys(selection, "format version bundle_id corpus_id bundle_sha256 private source_kind source_revision "
          "judgements_sha256 splits training evaluation", "selection fields")
    _require(selection["format"] == "modellab-minilm-input", "selection format")
    _int(selection["version"], 1, "selection version", 1)
    bundle_id = _id(selection["bundle_id"], BUNDLE_ID, "bundle ID")
    corpus_id = _id(selection["corpus_id"], CORPUS_ID, "corpus ID")
    bundle_sha = _id(selection["bundle_sha256"], SHA, "bundle digest")
    _require(bool(bundle_jsonl) and _sha(bundle_jsonl) == bundle_sha, "bundle byte digest")
    private, kind, revision = selection["private"], selection["source_kind"], selection["source_revision"]
    _require(type(private) is bool, "private flag")
    _require(kind in ("authored", "local", "outpost_docs"), "source kind")
    if revision is not None:
        _text(revision, 240, "source revision")
        _require(bool(revision.strip()) and all(unicodedata.category(c) not in ("Cc", "Cf") for c in revision),
                 "source revision")
    judgements_sha = _id(selection["judgements_sha256"], SHA, "judgements digest")
    splits = _split_evidence(selection["splits"])

    training, evaluation = selection["training"], selection["evaluation"]
    _keys(training, "queries passages", "training fields")
    _keys(evaluation, "queries passages", "evaluation fields")
    training_queries = _ordered(training["queries"], _training_query, MAX_QUESTIONS, "training questions")
    training_passages = _ordered(training["passages"], _passage, MAX_PASSAGES, "training passages")
    eval_queries = _ordered(evaluation["queries"], _evaluation_query, MAX_QUESTIONS, "evaluation questions")
    eval_passages = _ordered(evaluation["passages"], _passage, MAX_PASSAGES, "evaluation passages")
    _check_joins(training_queries, training_passages, eval_queries, eval_passages, splits)
    return MinilmInput(bundle_jsonl, selection_json, bundle_id, corpus_id, bundle_sha, _sha(selection_json),
                       private, kind, revision, judgements_sha, MappingProxyType(splits),
                       training_queries, training_passages, eval_queries, eval_passages)


def _member_info(directory: int, name: str):
    return os.stat(name, dir_fd=directory, follow_symlinks=False)


def _read_member(directory: int, name: str, limit: int) -> tuple[bytes, tuple[int, ...]]:
    before = _member_info(directory, name)
    _require(stat.S_ISREG(before.st_mode) and before.st_nlink == 1, "regular single-link files")
    _require(0 < before.st_size <= limit, f"{name} size")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(name, flags, dir_fd=directory), "rb") as stream:
        identity = _file_identity(before)
        _require(_file_identity(os.fstat(stream.fileno())) == identity, "member identity")
        raw = stream.read(limit + 1)
        _require(len(raw) == before.st_size and _file_identity(os.fstat(stream.fileno())) == identity,
                 "member bytes")
    return raw, identity


def read_minilm_input(path: Path) -> MinilmInput:
    """Open only the fixed members and retain both bytestrings from one checked read.

    Use this with a core-built projection. The shape and hashes establish local
    consistency. Eligibility is conferred by the parent's verified PairBundle.
    """
    try:
        with _directory(Path(path)) as directory:
            before = _file_identity(os.fstat(directory))
            remaining = set(FILES)
            with os.scandir(directory) as entries:
                for entry in entries:
                    _require(entry.name in remaining, "directory members")
                    remaining.remove(entry.name)
            _require(not remaining, "directory members")
            members = {name: _read_member(directory, name, limit) for name, limit in FILES.items()}
            for name, (_, identity) in members.items():
                _require(_file_identity(_member_info(directory, name)) == identity, "unchanged member identity")
            with _directory(Path(path)) as current:
                _require(_file_identity(os.fstat(current)) == before, "unchanged directory identity")
    except (AssetError, OSError) as error:
        raise InputError("Choose an unchanged, unlinked MiniLM input directory with both projected files.") from error
    return _decode(members["bundle.jsonl"][0], members["selection.json"][0])


def _tokenise(text: str, encoder: "MiniLM") -> tuple[tuple[int, ...], str | None]:
    encoding = encoder.tokenise(text)
    if encoding.omitted_utf16_units:
        return (), "omitted_utf16"
    if encoding.content_count > MAX_CONTENT_TOKENS or len(encoding.stretches) != 1:
        return (), "overlength"
    if not encoding.content_count:
        return (), "empty_content"
    ids = encoding.stretches[0].ids
    _require(ids[0] == OPENING_ID and ids[-1] == CLOSING_ID, "MiniLM outer token markers")
    return ids, None


def prepare_training_input(input: MinilmInput, encoder: "MiniLM") -> PreparedTrainingInput:
    """Freeze available IDs and the endpoint-level exclusions before training admission."""
    passages = []
    excluded_passages = {}
    for passage in input.training_passages:
        ids, reason = _tokenise(passage.text, encoder)
        if reason is None:
            passages.append(PreparedPassage(passage.id, ids))
        else:
            excluded_passages[passage.id] = reason

    queries = []
    excluded_queries = []
    excluded_negative_edges = []
    for query in input.training_queries:
        ids, reason = _tokenise(query.text, encoder)
        negatives = []
        for pid in query.negative_ids:
            if pid in excluded_passages:
                excluded_negative_edges.append(ExcludedNegativeEdge(query.id, pid, excluded_passages[pid]))
            else:
                negatives.append(pid)
        if reason is None:
            if any(pid in excluded_passages for pid in query.positive_ids):
                reason = "unusable_positive"
            elif not negatives:
                reason = "no_usable_negative"
        if reason is None:
            queries.append(PreparedQuery(query.id, query.version, ids, query.positive_ids, tuple(negatives)))
        else:
            excluded_queries.append(ExcludedInput(query.id, reason))

    bad_passages = [ExcludedInput(pid, reason) for pid, reason in excluded_passages.items()]
    hashes = {name: _id(encoder.receipt.sha256.get(name), SHA, "tokeniser file digest") for name in TOKENISER_FILES}
    tokeniser_sha = _sha(_canonical(hashes))
    manifest = _canonical({
        "format": "modellab-minilm-training-input", "version": 1,
        "selection_sha256": input.selection_sha256, "tokeniser_sha256": tokeniser_sha,
        "max_content_tokens": MAX_CONTENT_TOKENS, "pad_id": PAD_ID, "opening_id": OPENING_ID,
        "closing_id": CLOSING_ID, "queries": [asdict(query) for query in queries],
        "passages": [asdict(passage) for passage in passages],
        "excluded_queries": [asdict(query) for query in excluded_queries],
        "excluded_passages": [asdict(passage) for passage in bad_passages],
        "excluded_negative_edges": [asdict(edge) for edge in excluded_negative_edges],
    })
    _require(len(manifest) <= MAX_PREPARED_BYTES, "prepared manifest size")
    return PreparedTrainingInput(manifest, _sha(manifest), input.selection_sha256, tokeniser_sha,
                                 tuple(queries), tuple(passages), tuple(excluded_queries), tuple(bad_passages),
                                 tuple(excluded_negative_edges))
