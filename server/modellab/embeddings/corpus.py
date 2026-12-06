"""Frozen records, source extraction and the retrieval lesson's split checks."""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from modellab.text_limits import within_bytes
from modellab.errors import LabError

Split = Literal["train", "validation", "final"]
SPLITS = ("train", "validation", "final")
ChunkSize = Literal[512, 768, 1024, 1536]
MAX_SOURCES = 32
MAX_SOURCE_BYTES = 64 * 1024
MAX_TOTAL_SOURCE_BYTES = 512 * 1024
MAX_PASSAGES = 512
MAX_QUERIES = 200
MAX_JUDGEMENTS = 25_000
MAX_JSONL_BYTES = 8 * 1024 * 1024
MAX_JSONL_LINE_BYTES = 512 * 1024
MAX_QUERY_BYTES = 2048
MAX_EXCERPT_BYTES = 4096
EXACT_CODE = re.compile(r"[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+")
EXACT_TOKEN = re.compile(r"(?<![\w-])[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+(?![\w-])")
SHA = r"[a-f0-9]{64}"


def invalid(code="invalid_embedding_corpus", message="The corpus records are invalid.",
            hint="Check the source, split and grading records before trying again.", status=400):
    return LabError(code, message, hint, status)


def utf8(data: bytes) -> str:
    """Read exact UTF-8, leaving original line endings and any initial BOM intact."""
    try:
        text = data.decode("utf-8")
        if "\0" in text:
            raise ValueError()
    except ValueError:
        raise invalid("invalid_source_encoding", "A source is not plain UTF-8 text.",
                      "Save selected Markdown or text files as UTF-8 without NUL characters.") from None
    return text


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(record_type, **fields) -> str:
    return sha(canonical({"type": record_type, "version": 1, **fields}))


def _utf8_text(value: str, bound: int, *, readable=False) -> str:
    if not within_bytes(value, bound) or "\0" in value:
        raise ValueError("Text exceeds its UTF-8 limit or contains NUL.")
    if readable and (not value.strip() or any(unicodedata.category(c) in {"Cc", "Cf"} for c in value)):
        raise ValueError("Supply a non-blank label without control characters.")
    return value


def component(value: str) -> str:
    _utf8_text(value, 240, readable=True)
    if value in (".", "..") or any(character in value for character in "/\\:"):
        raise ValueError("Supply a simple path component.")
    return value


def logical_path(value: str) -> str:
    _utf8_text(value, 1024, readable=True)
    parts = value.split("/")
    if len(parts) > 12:
        raise ValueError("Source paths can have at most 12 components.")
    for part in parts:
        component(part)
    if not value.lower().endswith((".md", ".txt")):
        raise ValueError("Select a Markdown or plain text source.")
    return value


def _as_tuple(value):
    return tuple(value) if type(value) is list else value


def _literal_int(value):
    if type(value) is not int:
        raise ValueError("Supply a whole number.")
    return value


Short = Annotated[str, AfterValidator(lambda v: _utf8_text(v, 240, readable=True))]
Note = Annotated[str, AfterValidator(lambda v: _utf8_text(v, 2048))]
Notice = Annotated[str, AfterValidator(lambda v: _utf8_text(v, 8 * 1024))]
FamilyId = Annotated[str, AfterValidator(component)]
SourcePath = Annotated[str, AfterValidator(logical_path)]
SourceId = Annotated[str, Field(pattern=f"^src_{SHA}$")]
PassageId = Annotated[str, Field(pattern=f"^pas_{SHA}$")]
CorpusId = Annotated[str, Field(pattern=f"^cor_{SHA}$")]
BundleId = Annotated[str, Field(pattern=f"^pair_{SHA}$")]
QueryId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,95}$")]
Sha = Annotated[str, Field(pattern=f"^{SHA}$")]
GitOid = Annotated[str, Field(pattern=r"^[a-f0-9]{40}$")]
Version = Annotated[Literal[1], BeforeValidator(_literal_int)]
ChunkBytes = Annotated[ChunkSize, BeforeValidator(_literal_int)]
QueryVersion = Annotated[int, Field(ge=1, le=2**31-1)]
ByteIndex = Annotated[int, Field(ge=0, le=MAX_SOURCE_BYTES)]
Span = Annotated[tuple[ByteIndex, ByteIndex], BeforeValidator(_as_tuple)]
Heading = Annotated[tuple[Short, ...], BeforeValidator(_as_tuple), Field(max_length=6)]


class Frozen(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class Extraction(Frozen):
    version: Version = 1
    max_chunk_bytes: ChunkBytes = 768
    overlap_bytes: Annotated[Literal[0], BeforeValidator(_literal_int)] = 0


class Exclusion(Frozen):
    reason: Short
    count: Annotated[int, Field(ge=0, le=1_000_000)]


class SelectionPolicy(Frozen):
    version: Short
    review_version: Short | None
    weak_signal: Short | None
    exclusions: Annotated[tuple[Exclusion, ...], BeforeValidator(_as_tuple), Field(max_length=24)]


class CorpusSettings(Frozen):
    source_kind: Literal["authored", "local", "outpost_docs"]
    source_namespace: FamilyId
    source_revision: Short | None
    licence_notice: Notice | None
    extraction: Extraction
    selection_policy: SelectionPolicy


class BundleHeader(CorpusSettings):
    type: Literal["bundle"] = "bundle"
    version: Version = 1
    bundle_id: BundleId
    corpus_id: CorpusId
    label: Short
    private: bool


class LabelHeader(Frozen):
    type: Literal["labels"] = "labels"
    version: Version
    base_bundle_id: BundleId
    corpus_id: CorpusId


class Family(Frozen):
    type: Literal["family"] = "family"
    id: FamilyId
    split: Split


class Source(Frozen):
    type: Literal["source"] = "source"
    id: SourceId
    family_id: FamilyId
    path: SourcePath
    revision: Short | None
    licence: Notice | None
    byte_sha256: Sha
    text: Annotated[str, AfterValidator(lambda v: _utf8_text(v, MAX_SOURCE_BYTES))]
    git_blob_oid: GitOid | None = None


class Passage(Frozen):
    type: Literal["passage"] = "passage"
    id: PassageId
    source_id: SourceId
    family_id: FamilyId
    split: Split
    heading_path: Heading
    ranges: Annotated[tuple[Span, ...], BeforeValidator(_as_tuple), Field(min_length=1, max_length=768)]
    text: Annotated[str, AfterValidator(lambda v: _utf8_text(v, 1536))]
    text_sha256: Sha
    exact_keys: Annotated[tuple[str, ...], BeforeValidator(_as_tuple), Field(max_length=384)]


class Evidence(Frozen):
    kind: Literal["authored_teaching", "weak_heading", "reviewed", "independent_human"]
    label: Short
    note: Note | None = None


class Query(Frozen):
    type: Literal["query"] = "query"
    id: QueryId
    version: QueryVersion
    corpus_id: CorpusId
    family_id: FamilyId
    split: Split
    text: Annotated[str, AfterValidator(lambda v: _utf8_text(v, MAX_QUERY_BYTES))]
    inventory: Literal["all", "split"]
    inventory_sha256: Sha
    coverage: Literal["complete", "partial", "unknown"]
    answer_status: Literal["known_answer", "declared_no_answer", "undetermined"]
    answer_source: Evidence | None
    use: Literal["train_example", "evaluation"]


class Judgement(Frozen):
    type: Literal["judgement"] = "judgement"
    query_id: QueryId
    query_version: QueryVersion
    passage_id: PassageId
    grade: Annotated[int, Field(ge=0, le=3)]
    source: Evidence


class NearMatch(Frozen):
    type: Literal["near_match"] = "near_match"
    family_a: FamilyId
    family_b: FamilyId
    reason: Short


@dataclass(frozen=True)
class PairBundle:
    """Immutable, verified sources, passages and labels for a training or scoring run."""

    header: BundleHeader
    families: tuple[Family, ...]
    sources: tuple[Source, ...]
    passages: tuple[Passage, ...]
    near_matches: tuple[NearMatch, ...]
    queries: tuple[Query, ...]
    judgements: tuple[Judgement, ...]

    @property
    def bundle_id(self) -> str:
        return self.header.bundle_id

    @property
    def corpus_id(self) -> str:
        return self.header.corpus_id

    def records(self):
        yield self.header
        yield from self.families
        yield from self.sources
        yield from self.passages
        yield from self.near_matches
        yield from self.queries
        yield from self.judgements


def row(record: Frozen) -> dict:
    item = record.model_dump(mode="json")
    if isinstance(record, Source) and record.git_blob_oid is None:
        del item["git_blob_oid"]
    return item


def read_record(model, value):
    try:
        # Typed defaults help builders, but the file must state all required evidence.
        optional = {"git_blob_oid"} if model is Source else set()
        if model is Evidence:
            optional.add("note")
        if not isinstance(value, dict) or set(model.model_fields) - optional - value.keys():
            raise ValueError()
        if model is Source and "git_blob_oid" in value and value["git_blob_oid"] is None:
            raise ValueError()
        extraction = value.get("extraction")
        if model is BundleHeader:
            if not isinstance(extraction, dict) or set(extraction) != set(Extraction.model_fields):
                raise ValueError()
        if model in (Judgement, Query):
            key = "source" if model is Judgement else "answer_source"
            if value[key] is not None:
                read_record(Evidence, value[key])
        return model.model_validate(value)
    except (ValidationError, ValueError, UnicodeError):
        raise invalid("invalid_embedding_record", f"A {model.__name__.lower()} record has missing or invalid fields.",
                      "Use the version 1 JSONL fields and exact data types.") from None


def source_record(namespace, family_id, path, text, revision=None, licence=None, git_blob_oid=None):
    return Source(id="src_" + digest("source", namespace=namespace, path=path), family_id=family_id,
                  path=path, revision=revision, licence=licence, text=text,
                  byte_sha256=sha(text.encode("utf-8")), git_blob_oid=git_blob_oid)


def normalise(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def words(text):
    return re.findall(r"\w+", normalise(text))


def trigrams(text):
    tokens = words(text)
    return set(zip(tokens, tokens[1:], tokens[2:]))


def near(left, right):
    small, large = sorted((len(left), len(right)))
    if small < 8:
        return False
    common = len(left & right)
    return 5 * common >= 4 * (small + large - common) or 10 * common >= 9 * small


def _split_conflict(a, b, reason):
    return invalid("embedding_split_overlap", f"{reason} links families {a.id!r} and {b.id!r} across splits.",
                   "Merge the equivalent material into one family or assign both families to the same split.")


def _unique_index(records, key, what):
    index = {}
    for record in records:
        value = key(record)
        if value in index:
            raise invalid("duplicate_embedding_record", f"The corpus contains a duplicate {what}.")
        index[value] = record
    return index


def _exact_split_check(text_families, families, reason):
    seen = {}
    for key, family_id in text_families:
        family = families[family_id]
        other = seen.setdefault(key, family)
        if other.split != family.split:
            raise _split_conflict(other, family, reason)


def _near_split_check(records, families):
    groups = defaultdict(list)
    for record in records:
        grams = trigrams(record.text)
        if len(grams) >= 8:
            groups[record.split].append((record.family_id, grams))
    for first, second in combinations(SPLITS, 2):
        for a, left in groups[first]:
            for b, right in groups[second]:
                if near(left, right):
                    raise _split_conflict(families[a], families[b], "An overlapping word-trigram match")


@dataclass(frozen=True)
class Section:
    heading_path: tuple[str, ...]
    occurrence: int
    heading_line: int
    paragraphs: tuple[tuple[int, int], ...]


ATX = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?)|[ \t]*)$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
STANDALONE = re.compile(r"^(?:>|\[?!\[|<)")
HTML_OPEN = re.compile(r"^<([a-z][a-z0-9-]*)(?=[\s/>])", re.IGNORECASE | re.ASCII)
VOID_TAGS = frozenset("area base br col embed hr img input link meta param source track wbr".split())


def _html_tags(tag):
    return re.compile(r"</?" + re.escape(tag) + r"(?=[\s/>])[^>]*>", re.IGNORECASE)


def _html_depth(line, pattern):
    return sum(-1 if m[0].startswith("</") else not m[0].endswith("/>")
               for m in pattern.finditer(line))


def _trim(raw, start, end):
    text = raw[start:end].decode("utf-8")
    left = len(text) - len(text.lstrip())
    right = len(text.rstrip())
    if right <= left:
        return None
    return start + len(text[:left].encode("utf-8")), start + len(text[:right].encode("utf-8"))


def _literal_sections(raw, lines):
    paragraphs = []
    first = last = None
    for start, end, line in lines:
        if line.strip():
            if first is None:
                first = start
            last = end
        elif first is not None:
            paragraphs.append(_trim(raw, first, last))
            first = None
    if first is not None:
        paragraphs.append(_trim(raw, first, last))
    return (Section((), 1, 0, tuple(paragraphs)),) if paragraphs else ()


def sections(source: Source) -> tuple[Section, ...]:
    """Read Markdown sections or literal text paragraphs in original UTF-8 bytes."""
    raw = source.text.encode("utf-8")
    lines = [(m.start(), m.end(), m[0].decode("utf-8").rstrip("\r\n"))
             for m in re.finditer(rb"[^\r\n]*(?:\r\n|\n|\r|$)", raw) if m[0]]
    if lines and lines[0][2].startswith("\ufeff"):
        _, end, line = lines[0]
        lines[0] = (3, end, line[1:])
    if source.path.lower().endswith(".txt"):
        return _literal_sections(raw, lines)

    skip = 0
    if lines and lines[0][2].strip() == "---":
        skip = next((i + 1 for i, line in enumerate(lines[1:], 1)
                     if line[2].strip() in ("---", "...")), 0)
    result, paragraphs, stem = [], [], []
    occurrence = Counter()
    heading_path, heading_line = (), 0
    first, last = None, None
    fence = None
    html_comment = False
    html, html_depth = None, 0

    def flush_paragraph():
        nonlocal first, last
        if first is not None:
            bound = _trim(raw, first, last)
            if bound is not None:
                paragraphs.append(bound)
        first, last = None, None

    def flush_section():
        flush_paragraph()
        if heading_line or paragraphs:
            occurrence[heading_path] += 1
            result.append(Section(heading_path, occurrence[heading_path], heading_line, tuple(paragraphs)))
        paragraphs.clear()

    for line_no, (start, end, line) in enumerate(lines, 1):
        if line_no <= skip:
            continue
        stripped = line.strip()
        marker = FENCE.fullmatch(line)
        if fence:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = None
            continue
        if html_comment or stripped.startswith("<!--"):
            flush_paragraph()
            html_comment = "-->" not in stripped
            continue
        if html is not None:
            html_depth += _html_depth(stripped, html)
            if html_depth <= 0:
                html = None
            continue
        opening = HTML_OPEN.match(stripped)
        if opening and opening[1].lower() not in VOID_TAGS:
            flush_paragraph()
            pattern = _html_tags(opening[1])
            html_depth = _html_depth(stripped, pattern)
            if html_depth > 0 or ">" not in stripped:
                html, html_depth = pattern, max(1, html_depth)
            continue
        if marker and (marker[1][0] == "~" or "`" not in marker[2]):
            flush_paragraph()
            fence = marker[1]
            continue
        heading = ATX.fullmatch(line)
        if heading:
            flush_section()
            depth = len(heading[1])
            title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", heading[2] or "").strip()
            stem = [pair for pair in stem if pair[0] < depth]
            stem.append((depth, title))
            heading_path = tuple(name for _, name in stem if name)
            heading_line = line_no
            continue
        if not stripped or STANDALONE.match(stripped):
            flush_paragraph()
            continue
        if first is None:
            first = start
        last = end
    flush_section()
    return tuple(result)


def _within(raw, start, end, limit):
    """Choose a trimmed prefix at whitespace when possible, with a UTF-8 fallback."""
    if end - start <= limit:
        return (start, end), None
    stop = start + limit
    while raw[stop] & 0xc0 == 0x80:
        stop -= 1
    prefix = raw[start:stop].decode("utf-8")
    next_character = raw[stop:min(end, stop + 4)].decode("utf-8", errors="ignore")[:1]
    if next_character and not next_character.isspace() and prefix and not prefix[-1].isspace():
        spaces = list(re.finditer(r"\s+", prefix))
        if spaces and spaces[-1].start() > 0:
            stop = start + len(prefix[:spaces[-1].start()].encode("utf-8"))
    return _trim(raw, start, stop), _trim(raw, stop, end)


def extract_section(source, family, section, extraction, *, omit_titles=False):
    """Make nonoverlapping chunks in one direct section, retaining exact original spans."""
    raw = source.text.encode("utf-8")
    spans = []
    used = 0
    title_texts = {normalise(title) for title in section.heading_path
                   and (section.heading_path[0], section.heading_path[-1])}

    def chunk():
        text = "\n\n".join(raw[a:b].decode("utf-8") for a, b in spans)
        checksum = sha(text.encode("utf-8"))
        return Passage(id="pas_" + digest("passage", source_id=source.id,
                                         extraction_version=extraction.version,
                                         ranges=spans, text_sha256=checksum),
                       source_id=source.id, family_id=family.id, split=family.split,
                       heading_path=section.heading_path, ranges=tuple(spans), text=text,
                       text_sha256=checksum, exact_keys=tuple(sorted(set(EXACT_TOKEN.findall(text)))))

    for paragraph in section.paragraphs:
        start, end = paragraph
        if omit_titles and normalise(raw[start:end].decode("utf-8")) in title_texts:
            continue
        # Whole paragraphs are preferable when they fit. Long paragraphs split at
        # their last word boundary within the byte budget, regardless of script.
        if spans and (used + 2 + end - start > extraction.max_chunk_bytes
                      or end - spans[0][0] > MAX_EXCERPT_BYTES):
            yield chunk()
            spans, used = [], 0
        remainder = paragraph
        while remainder is not None:
            span, remainder = _within(raw, *remainder, extraction.max_chunk_bytes)
            if span:
                used += (2 if spans else 0) + span[1] - span[0]
                spans.append(span)
            if remainder is not None and spans:
                yield chunk()
                spans, used = [], 0
    if spans:
        yield chunk()


def inventory_passage_ids(passages, inventory, split):
    return tuple(sorted(p.id for p in passages if inventory == "all" or p.split == split))


def inventory_digest(passage_ids):
    return digest("inventory", passage_ids=sorted(passage_ids))


@dataclass(frozen=True)
class Candidates:
    positive_ids: tuple[str, ...] = ()
    negative_ids: tuple[str, ...] = ()


def _eligible(query, labels, passages, flagged):
    if query.use != "train_example" or query.split != "train":
        return Candidates()
    positives, positive_texts, possible = [], [], []
    positive_families = {query.family_id}
    for label in labels:
        passage = passages[label.passage_id]
        if label.grade >= 2:
            positive_texts.append(passage.text)
            positive_families.add(passage.family_id)
            if passage.split == "train" and passage.family_id == query.family_id:
                positives.append(passage.id)
        if label.grade == 0 and label.source.kind != "weak_heading" and passage.split == "train":
            possible.append(passage)
    checks = [(normalise(text), trigrams(text)) for text in positive_texts]
    negatives = []
    for passage in possible:
        if any(passage.family_id == family or tuple(sorted((passage.family_id, family))) in flagged
               for family in positive_families):
            continue
        norm, grams = normalise(passage.text), trigrams(passage.text)
        if all(norm != p_norm and not near(grams, p_grams) for p_norm, p_grams in checks):
            negatives.append(passage.id)
    return Candidates(tuple(sorted(positives)), tuple(sorted(negatives)))


def eligible_candidates(bundle: PairBundle, query_id: str) -> Candidates:
    """Resolve the explicit positive and permitted negative IDs for a training query."""
    query = next((q for q in bundle.queries if q.id == query_id), None)
    if query is None:
        raise KeyError(query_id)
    return _eligible(query, (j for j in bundle.judgements if j.query_id == query_id),
                     {p.id: p for p in bundle.passages},
                     {(n.family_a, n.family_b) for n in bundle.near_matches})


def _validate_labels(corpus_id, queries, judgements, passages, families, flagged):
    indexed = _unique_index(queries, lambda q: q.id, "query ID")
    if len({normalise(q.text) for q in queries}) != len(queries):
        raise invalid("duplicate_embedding_query", "Two questions have the same normalised text.",
                      "Use one canonical question with its matching grade rows.")
    _unique_index(judgements, lambda j: (j.query_id, j.passage_id), "judgement pair")
    by_passage = {p.id: p for p in passages}
    by_query = defaultdict(list)
    for label in judgements:
        query, passage = indexed.get(label.query_id), by_passage.get(label.passage_id)
        if (query is None or passage is None or label.query_version != query.version
                or (query.inventory == "split" and passage.split != query.split)):
            raise invalid("invalid_embedding_judgement", "A grade refers to the wrong question version or passage inventory.",
                          "Use the current corpus ID and question version with passages in its selected inventory.")
        by_query[query.id].append(label)
    inventories = {"all": inventory_passage_ids(passages, "all", "train")}
    inventories.update({s: inventory_passage_ids(passages, "split", s) for s in SPLITS})
    hashes = {key: inventory_digest(ids) for key, ids in inventories.items()}
    for query in queries:
        family = families.get(query.family_id)
        if query.corpus_id != corpus_id or family is None or family.split != query.split or not query.text.strip():
            raise invalid("invalid_embedding_query", "A question does not match this corpus, family or split.")
        labels = by_query[query.id]
        inventory = query.split if query.inventory == "split" else "all"
        count, size = len(labels), len(inventories[inventory])
        if not size or query.inventory_sha256 != hashes[inventory]:
            raise invalid("invalid_embedding_inventory", "A question has an empty or changed passage inventory.")
        if ((query.coverage == "complete" and count != size)
                or (query.coverage == "partial" and not 0 < count < size)
                or (query.coverage == "unknown" and count == size)):
            raise invalid("invalid_embedding_coverage", "A question's coverage does not match its saved grades.")
        answered = any(label.grade >= 2 for label in labels)
        if (answered != (query.answer_status == "known_answer")
                or (query.answer_status == "declared_no_answer" and query.answer_source is None)):
            raise invalid("invalid_embedding_answer", "A question's recorded answer status lacks supporting evidence.")
        if query.use == "train_example":
            options = _eligible(query, labels, by_passage, flagged)
            if not options.positive_ids or not options.negative_ids:
                raise invalid("embedding_training_ineligible", "A training question needs a same-family answer and an eligible grade-zero passage.",
                              "Check the split, grade, family and provenance, or change the question's use to evaluation.")
    texts = (*passages, *queries)
    _exact_split_check(((normalise(item.text), item.family_id) for item in texts), families,
                       "Identical normalised question or passage text")
    _near_split_check(texts, families)


def freeze(settings, label, private, families, sources, raw_passages, near_matches=(), plan_labels=None):
    """Validate and freeze a corpus; derive labels only after passage deduplication."""
    if len(sources) > MAX_SOURCES or sum(len(s.text.encode("utf-8")) for s in sources) > MAX_TOTAL_SOURCE_BYTES:
        raise invalid("embedding_source_limit", "The selected source files exceed the corpus size limit.", status=413)
    families = tuple(sorted(families, key=lambda f: f.id))
    sources = tuple(sorted(sources, key=lambda s: s.id))
    near_matches = tuple(sorted(near_matches, key=lambda n: (n.family_a, n.family_b)))
    family_lookup = _unique_index(families, lambda f: f.id, "family ID")
    source_lookup = _unique_index(sources, lambda s: s.id, "source ID")
    _unique_index(sources, lambda s: s.path, "source path")
    if not sources or {s.family_id for s in sources} != family_lookup.keys():
        raise invalid("invalid_embedding_family", "Each family must contain at least one selected source.")
    flagged = _unique_index(near_matches, lambda n: (n.family_a, n.family_b), "near-match pair")
    for a, b in flagged:
        first, second = family_lookup.get(a), family_lookup.get(b)
        if a >= b or first is None or second is None:
            raise invalid("invalid_embedding_near_match", "An overlap note must name two different, sorted family IDs in this corpus.")
        if first.split != second.split:
            raise _split_conflict(first, second, "An explicit near-match note")
    _exact_split_check(((s.byte_sha256, s.family_id) for s in sources), family_lookup, "Identical source bytes")
    _exact_split_check(((normalise(s.text), s.family_id) for s in sources), family_lookup, "Identical normalised source text")
    raw_passages = list(raw_passages)
    if len(raw_passages) > MAX_PASSAGES:
        raise invalid("embedding_passage_limit", "The corpus would contain more than 512 passages.",
                      "Select fewer sources or choose a larger chunk size.", 413)
    normalised = {p.id: normalise(p.text) for p in raw_passages}
    _exact_split_check(((normalised[p.id], p.family_id) for p in raw_passages), family_lookup,
                       "Identical normalised passage text")
    # Run the approximate check before dropping same-split copies, so a family
    # assignment can never hide a suspicious cross-split copy.
    _near_split_check(raw_passages, family_lookup)
    keep = {}
    for passage in sorted(raw_passages, key=lambda p: (source_lookup[p.source_id].path, p.ranges)):
        keep.setdefault((passage.split, normalised[passage.id]), passage)
    passages = tuple(sorted(keep.values(), key=lambda p: p.id))
    exclusions = {e.reason: e.count for e in settings.selection_policy.exclusions}
    exclusions["duplicate_passages"] = len(raw_passages) - len(passages)
    make_labels = None
    if plan_labels is not None:
        label_exclusions, make_labels = plan_labels(passages)
        exclusions.update(label_exclusions)
    policy = settings.selection_policy.model_copy(update={
        "exclusions": tuple(Exclusion(reason=reason, count=count) for reason, count in sorted(exclusions.items())),
    })
    settings = settings.model_copy(update={"selection_policy": policy})
    corpus_id = "cor_" + digest("corpus", **row(settings),
                                families=[row(f) for f in families], sources=[row(s) for s in sources],
                                passages=[row(p) for p in passages], near_matches=[row(n) for n in near_matches])
    queries, judgements = make_labels(corpus_id, passages) if make_labels else ((), ())
    return attach(settings, label, private, corpus_id, families, sources, passages, near_matches,
                  queries, judgements, family_lookup, flagged)


def attach(settings, label, private, corpus_id, families, sources, passages, near_matches, queries, judgements,
           family_lookup=None, flagged=None):
    """Attach checked, version-bound labels without changing the frozen corpus identity."""
    if len(queries) > MAX_QUERIES or len(judgements) > MAX_JUDGEMENTS:
        raise invalid("embedding_label_limit", "The question or judgement limit was exceeded.", status=413)
    queries = tuple(sorted(queries, key=lambda q: q.id))
    judgements = tuple(sorted(judgements, key=lambda j: (j.query_id, j.passage_id)))
    _validate_labels(corpus_id, queries, judgements, passages,
                     family_lookup if family_lookup is not None else {f.id: f for f in families},
                     flagged if flagged is not None else {(n.family_a, n.family_b) for n in near_matches})
    bundle_id = "pair_" + digest("pair", corpus_id=corpus_id, label=label, private=private,
                                 queries=[row(q) for q in queries], judgements=[row(j) for j in judgements])
    header = BundleHeader(**settings.model_dump(), bundle_id=bundle_id, corpus_id=corpus_id,
                          label=label, private=private)
    return PairBundle(header, families, sources, passages, near_matches, queries, judgements)


def settings_from(header):
    return CorpusSettings(**header.model_dump(include=set(CorpusSettings.model_fields)))


def exact_matches(bundle, text, split=None):
    """Return sorted exact code or passage ID matches in the selected split."""
    text = text.strip()
    if not (EXACT_CODE.fullmatch(text) or re.fullmatch(f"pas_{SHA}", text)):
        return ()
    return tuple(p for p in bundle.passages
                 if (split is None or p.split == split) and (p.id == text or text in p.exact_keys))
