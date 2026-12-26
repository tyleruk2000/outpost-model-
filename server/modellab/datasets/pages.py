"""Read a page of the logical saved split, resuming in its file or Parquet group."""
import codecs
import hmac
import json
import os
import secrets
from contextlib import closing, contextmanager
from pathlib import Path

from modellab.datasets import builds, records
from modellab.datasets.export_read import record_groups
from modellab.datasets.linked import version
from modellab.datasets.store import open_dataset_folder, get_dataset, split_source
from modellab.errors import LabError

PAGE_CHARS = 512
_CURSOR_KEY = secrets.token_bytes(32)


def _stale():
    return LabError("data_page_changed", "This page no longer matches the saved split.",
                    "Start again from its first page.", status=409)


def _unavailable():
    return LabError("split_unavailable", "The saved dataset text could not be read.",
                    "Check that the dataset files are available.", status=409)


def _signature(context, payload):
    return hmac.digest(_CURSOR_KEY, f"{context}:{payload}".encode(), "sha256").hex()


def _legacy(file, position):
    node = os.fstat(file.fileno())
    file_version = version(node)
    offset = 0
    if position is not None:
        offset, saved = position
        if saved != file_version or not 0 <= offset < node.st_size:
            raise _stale()
    file.seek(offset)
    raw = file.read(4 * PAGE_CHARS)
    end = offset + len(raw) == node.st_size
    text = codecs.getincrementaldecoder("utf-8")().decode(raw, final=end)[:PAGE_CHARS]
    following = offset + len(text.encode("utf-8"))
    if version(os.fstat(file.fileno())) != file_version:
        raise _stale()
    return text, [following, file_version] if following < node.st_size else None


def _fragment_origins(row, separator_length, begin, end, page_start):
    """Describe the selected slice of a separator plus one cleaned document row."""
    segments = []
    if begin < separator_length:
        stop = min(end, separator_length)
        segments.append({"start": page_start, "end": page_start + stop - begin, "kind": "separator"})
    document_begin = max(begin, separator_length)
    if end > document_begin:
        segments.append({
            "start": page_start + document_begin - begin, "end": page_start + end - begin,
            "kind": "document", "source_index": row["source"], "doc_index": row["doc_index"],
            "document": row["doc"], "document_start": row["position"] + document_begin - separator_length,
        })
    return segments


def _records(data, source, position, *, with_origin=False):
    # A cursor records where to start in a single group, including the document
    # immediately before that group so a cross-group join retains its blank line.
    file, group, skip, previous, saved_version = position or [0, 0, 0, None, None]
    open_version = None

    @contextmanager
    def guard(index, stream):
        nonlocal open_version
        open_version = version(os.fstat(stream.fileno()))
        if index == file and saved_version is not None and saved_version != open_version:
            raise _stale()
        try:
            yield
        finally:
            if version(os.fstat(stream.fileno())) != open_version:
                raise _stale()

    current = {"file": file, "group": group}
    parts, remaining, segments = [], PAGE_CHARS, []
    with closing(record_groups(data, source["files"], source["split"], current, guard=guard, with_source=with_origin)) as groups:
        for rows, following in groups:
            before_group, index = previous, 0
            for row in rows:
                piece = row["text"]
                separator_length = 0
                if previous is not None and previous != row["doc_index"]:
                    piece = records.SEPARATOR + piece
                    separator_length = len(records.SEPARATOR)
                previous = row["doc_index"]
                begin = max(0, skip - index)
                part = piece[begin:]
                index += len(piece)
                if part and remaining:
                    parts.append(part[:remaining])
                    if with_origin:
                        segments.extend(_fragment_origins(row, separator_length, begin,
                                                          begin + min(len(part), remaining), PAGE_CHARS - remaining))
                if len(part) > remaining:
                    within = index - len(part) + remaining
                    return "".join(parts), [current["file"], current["group"], within, before_group, open_version], segments
                remaining -= len(part)
            if skip > index:
                raise _stale()
            current, skip = following, 0
    return "".join(parts), None, segments


def _worker(manifest, out, progress, *, source, position, start, with_origin=False):
    try:
        with open_dataset_folder(Path(source["directory"])) as folder:
            if source["files"] is None:
                with folder.open(f"{source['split']}.txt", "rb") as file:
                    text, following = _legacy(file, position)
                    segments = [{"start": 0, "end": len(text), "kind": "legacy"}] if text and with_origin else []
            elif source["files"]:
                with folder.folder(records.DATA_FOLDER) as data:
                    text, following, segments = _records(data, source, position, with_origin=with_origin)
            else:
                text, following, segments = "", None, []
        end = start + len(text)
        if (end > source["chars"] or (following is None) != (end == source["chars"])):
            raise _unavailable()
    except LabError as error:
        if error.code == "data_page_changed":
            raise
        raise _unavailable() from error
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise _unavailable() from error
    result = {"text": text, "following": following}
    if with_origin:
        result["segments"] = segments
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


def read_page(data_dir, dataset_id, split, cursor, *, with_origin=False):
    """Read the first page or resume a position previously issued for this split."""
    info = get_dataset(data_dir, dataset_id)
    # Bind a continuation to the exact manifest representation. Conversion can
    # preserve the text fingerprint while changing all its physical positions.
    try:
        source = split_source(data_dir, info, split, stored=True)
        shards = [(entry["path"], entry["sha256"]) for entry in source["files"] or []]
    except (TypeError, KeyError, ValueError) as error:
        raise _unavailable() from error
    context = json.dumps([dataset_id, split, info.format_version, info.fingerprint, source["chars"], shards])
    start, position = 0, None
    if cursor is not None:
        signature, _, payload = cursor.partition(".")
        if not hmac.compare_digest(signature.encode(), _signature(context, payload).encode()):
            raise _stale()
        start, position = json.loads(payload)
        if not 0 < start < source["chars"]:
            raise _stale()
    try:
        result = builds.read_split_in_child(_worker, dict(source=source, start=start, position=position, with_origin=with_origin),
                                            busy_code="data_page_busy")
    except LabError as error:
        if error.code == "data_page_changed":
            raise _stale() from error
        if error.code == "split_unavailable":
            raise _unavailable() from error
        if error.code == "dataset_failed":
            raise LabError("data_page_failed", "The reader could not finish this page within its limits.",
                           "Try again when the machine is less busy.", status=503) from error
        raise
    text, following = result["text"], result["following"]
    next_cursor = None
    if following is not None:
        payload = json.dumps([start + len(text), following], separators=(",", ":"))
        next_cursor = f"{_signature(context, payload)}.{payload}"
    page = {"start": start, "text": text, "next": next_cursor}
    if with_origin:
        page["segments"] = result["segments"]
    return page
