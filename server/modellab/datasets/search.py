"""Find literal text in a saved split. One Parquet row group or UTF-8 page per request."""

import codecs
import hmac
import json
import os
import re
import secrets
import stat
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

from modellab.datasets import records
from modellab.datasets.export_read import record_groups
from modellab.datasets.linked import version
from modellab.datasets.store import open_dataset_folder, dataset_dir, get_dataset, split_source
from modellab.errors import LabError

PAGE_BYTES = 1_000_000
CONTEXT = 60
MAX_EXAMPLES = 20
_EXACT_CURSOR_KEY = secrets.token_bytes(32)
_EXACT_CURSOR_DOMAIN = "modellab.dataset.exact-search.v1"


def _bad_page():
    return LabError("search_page_missing", "That part of the dataset could not be read.",
                    "Start the search again. If it still fails, check the dataset files.")


def _stale():
    return LabError("search_page_changed", "This part of the search no longer matches the saved split and query.",
                    "Start the search again from its first part.", status=409)


def _canonical(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _signature(context, payload):
    signed = f"{_EXACT_CURSOR_DOMAIN}\n{context}\n{payload}".encode("ascii")
    return hmac.digest(_EXACT_CURSOR_KEY, signed, "sha256").hex()


def _read_cursor(context, cursor):
    signature, separator, payload = cursor.partition(".")
    if not separator or not cursor.isascii() or not hmac.compare_digest(signature, _signature(context, payload)):
        raise _stale()
    return json.loads(payload)


@contextmanager
def _unchanged(stream, expected):
    opened = version(os.fstat(stream.fileno()))
    if expected is not None and expected != opened:
        raise _stale()
    try:
        yield opened
    finally:
        if version(os.fstat(stream.fileno())) != opened:
            raise _stale()


@dataclass
class Passage:
    document: str
    position: int
    text: str
    # Only matches starting in the page belong to it. The rest is look-ahead.
    starts: int
    source_index: int | None = None
    doc_index: int | None = None


def _record_passages(groups, extra):
    rows, following = next(groups)
    passages = []
    previous, pieces = None, []
    for row in rows:
        if row["doc_index"] != previous:
            if pieces:
                text = "".join(pieces)
                passages.append(Passage(document, position, text, len(text), source, previous))
            previous, pieces = row["doc_index"], []
            document, position, source = row["doc"], row["position"], row.get("source")
        pieces.append(row["text"])
    if pieces:
        text = "".join(pieces)
        tail = Passage(document, position, text, len(text), source, previous)
        passages.append(tail)
        # A word can cross both a row group and a shard. Stop at the
        # document boundary so unrelated files never form a phrase.
        for later, _ in groups:
            for row in later:
                if row["doc_index"] != previous:
                    return passages, following
                piece = row["text"][:extra]
                tail.text += piece
                extra -= len(piece)
                if not extra:
                    return passages, following
    return passages, following


def _next_shard_version(data, files, split, index):
    leaf = f"{records.FILE_SPLITS[split]}-{index:05d}-of-{len(files):05d}.parquet"
    entry = files[index]
    if entry["path"] != f"data/{leaf}":
        raise _bad_page()
    node = data.lstat(leaf)
    if node is None or not stat.S_ISREG(node.st_mode) or node.st_nlink != 1 or node.st_size != entry["bytes"]:
        raise _bad_page()
    return version(node)


def _record_page(folder, files, split, cursor, extra, match_case, saved_version):
    opened = {}
    current = cursor["file"]

    @contextmanager
    def guard(index, stream):
        with _unchanged(stream, saved_version if index == current else None) as stamp:
            opened[index] = stamp
            yield

    try:
        with folder.folder(records.DATA_FOLDER) as data:
            groups = record_groups(data, files, split, cursor,
                                   guard=guard if match_case else None, with_source=match_case)
            with closing(groups):
                passages, following = _record_passages(groups, extra)
            following_version = None
            if match_case and following is not None:
                index = following["file"]
                following_version = opened.get(index)
                if following_version is None:
                    # Look-ahead usually already checked this shard's descriptor.
                    # Otherwise inspect only the next regular file's metadata.
                    following_version = _next_shard_version(data, files, split, index)
            return passages, following, following_version
    except OSError as error:
        if saved_version is not None and current not in opened:
            raise _stale() from error
        raise


def _legacy_page(folder, split, cursor, extra, match_case, saved_version):
    if cursor["file"] != 0:
        raise _bad_page()
    name = f"{split}.txt"
    try:
        file = folder.open(name, "rb")
    except OSError as error:
        if saved_version is not None:
            raise _stale() from error
        raise
    with file, (_unchanged(file, saved_version) if match_case else nullcontext()) as opened:
        size = opened[2] if opened is not None else os.fstat(file.fileno()).st_size
        start = PAGE_BYTES * cursor["group"]
        if start and start >= size:
            raise _bad_page()
        file.seek(start)
        raw = file.read(PAGE_BYTES + 4 + extra * 4)
    # Give the entire UTF-8 character to the page where its first byte occurs.
    first = 0
    while first < len(raw) and raw[first] & 0xC0 == 0x80:
        first += 1
    end = min(PAGE_BYTES, len(raw))
    while end < len(raw) and raw[end] & 0xC0 == 0x80:
        end += 1
    text = raw[first:end].decode("utf-8")
    # The read-ahead can finish half-way through its last UTF-8 character.
    ahead = codecs.getincrementaldecoder("utf-8")().decode(raw[end:], final=False)[:extra]
    following = {"file": 0, "group": cursor["group"] + 1} if start + end < size else None
    return [Passage(name, start + first, text + ahead, len(text))], following, opened


def search_page(directory, files, split, cursor, query, legacy, *, match_case=False, saved_version=None, empty_records=False):
    """Count starts of a literal phrase, keeping a bounded number of original contexts."""
    with open_dataset_folder(Path(directory)) as folder:
        extra = len(query) + CONTEXT
        if legacy:
            passages, following, following_version = _legacy_page(folder, split, cursor, extra, match_case, saved_version)
        elif empty_records:
            passages, following, following_version = [], None, None
        else:
            passages, following, following_version = _record_page(folder, files, split, cursor, extra, match_case, saved_version)
    # Count overlapping occurrences so ownership by starting position gives
    # the same count regardless of where a row group or text page ends.
    pattern = re.compile(f"(?=({re.escape(query)}))", 0 if match_case else re.IGNORECASE)
    matches, count = [], 0
    for passage in passages:
        for occurrence in pattern.finditer(passage.text):
            start, end = occurrence.span(1)
            if start >= passage.starts:
                break
            count += 1
            if len(matches) < MAX_EXAMPLES:
                offset = len(passage.text[:start].encode("utf-8")) if legacy else start
                match = {"document": passage.document, "position": passage.position + offset,
                         "before": passage.text[max(0, start - CONTEXT):start], "match": passage.text[start:end],
                         "after": passage.text[end:end + CONTEXT]}
                if match_case and not legacy:
                    match.update(source_index=passage.source_index, doc_index=passage.doc_index)
                matches.append(match)
    result = {"matches": matches, "count": count, "next": following, "position_unit": "byte" if legacy else "character"}
    if match_case and following is not None:
        result["next"] = [following["file"], following["group"], following_version]
    return result


def _worker(manifest, out, progress, **options):
    try:
        result = search_page(**options)
    except LabError as error:
        if error.code == "search_page_changed":
            raise
        raise _bad_page() from error
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise _bad_page() from error
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


def _exact_options(data_dir, info, split, query, exact_cursor):
    try:
        source = split_source(data_dir, info, split, stored=True)
        files = source["files"]
        shards = [[entry["path"], entry["bytes"], entry["rows"], entry["sha256"]] for entry in files or []]
        context = _canonical([info.id, split, query, info.format_version, info.fingerprint, source["chars"], shards])
    except (TypeError, KeyError, ValueError) as error:
        raise _bad_page() from error
    file, group, saved_version = (0, 0, None) if exact_cursor is None else _read_cursor(context, exact_cursor)
    return context, dict(directory=source["directory"], files=files, split=split, query=query,
                         cursor={"file": file, "group": group}, legacy=files is None, match_case=True,
                         saved_version=saved_version, empty_records=files == [] and source["chars"] == 0)


def search(data_dir, dataset_id, split, query, cursor, *, match_case=False, exact_cursor=None):
    """Search one stored part, signing the continuation of an exact lookup."""
    from modellab.datasets import builds

    info = get_dataset(data_dir, dataset_id)
    if match_case:
        context, options = _exact_options(data_dir, info, split, query, exact_cursor)
    else:
        files = [entry for entry in info.data_files if entry["split"] == records.FILE_SPLITS[split]]
        options = dict(directory=dataset_dir(data_dir, dataset_id), files=files, split=split, query=query,
                       cursor=cursor, legacy=info.format_version < 2)
    try:
        result = builds.read_split_in_child(_worker, options, busy_code="search_busy")
    except LabError as error:
        if error.code == "search_page_changed":
            raise _stale() from error
        if error.code == "dataset_failed":
            raise LabError("search_failed", "The reader could not finish searching this part within its limits.",
                           "Try again when the machine is less busy.", status=503) from error
        raise
    if match_case:
        following = result.pop("next")
        result["exact_next"] = None
        if following is not None:
            payload = _canonical(following)
            result["exact_next"] = f"{_signature(context, payload)}.{payload}"
    return result
