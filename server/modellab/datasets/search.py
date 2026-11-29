"""Find literal text in a saved split. One Parquet row group or UTF-8 page per request."""

import codecs
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from modellab.datasets import records
from modellab.datasets.export_read import checked_parquet
from modellab.datasets.store import _dataset_folder, dataset_dir, get_dataset
from modellab.errors import LabError

PAGE_BYTES = 1_000_000
CONTEXT = 60
MAX_EXAMPLES = 20
_searches = threading.BoundedSemaphore(2)


def _bad_page():
    return LabError("search_page_missing", "That part of the dataset could not be read.",
                    "Start the search again. If it still fails, check the dataset files.")


@dataclass
class Passage:
    document: str
    position: int
    text: str
    # Only matches starting in the page belong to it. The rest is look-ahead.
    starts: int


def _groups(folder, files, split, cursor):
    """Yield successive groups from verified regular files, without opening earlier groups."""
    file_number, group = cursor["file"], cursor["group"]
    if file_number >= len(files):
        raise _bad_page()
    for index in range(file_number, len(files)):
        entry = files[index]
        leaf = f"{records.FILE_SPLITS[split]}-{index:05d}-of-{len(files):05d}.parquet"
        if entry["path"] != f"data/{leaf}":
            raise _bad_page()
        with folder.open(leaf, "rb") as file:
            if os.fstat(file.fileno()).st_size != entry["bytes"]:
                raise _bad_page()
            table = checked_parquet(file, entry["rows"])
            if group >= table.num_row_groups:
                raise _bad_page()
            for number in range(group, table.num_row_groups):
                if number + 1 < table.num_row_groups:
                    following = {"file": index, "group": number + 1}
                elif index + 1 < len(files):
                    following = {"file": index + 1, "group": 0}
                else:
                    following = None
                rows = table.iter_batches(row_groups=[number], columns=["doc_index", "doc", "position", "text"],
                                          batch_size=32, use_threads=False)
                yield (row for batch in rows for row in batch.to_pylist()), following
            group = 0


def _record_page(folder, files, split, cursor, extra):
    passages = []
    with folder.folder(records.DATA_FOLDER) as data:
        groups = _groups(data, files, split, cursor)
        try:
            rows, following = next(groups)
            previous, pieces = None, []
            for row in rows:
                if row["doc_index"] != previous:
                    if pieces:
                        text = "".join(pieces)
                        passages.append(Passage(document, position, text, len(text)))
                    previous, pieces = row["doc_index"], []
                    document, position = row["doc"], row["position"]
                pieces.append(row["text"])
            if pieces:
                text = "".join(pieces)
                tail = Passage(document, position, text, len(text))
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
        finally:
            groups.close()


def _legacy_page(folder, split, cursor, extra):
    if cursor["file"] != 0:
        raise _bad_page()
    name = f"{split}.txt"
    with folder.open(name, "rb") as file:
        size = os.fstat(file.fileno()).st_size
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
    return [Passage(name, start + first, text + ahead, len(text))], following


def search_page(directory, files, split, cursor, query, legacy):
    """Count starts of a literal phrase, keeping a bounded number of original contexts."""
    with _dataset_folder(Path(directory)) as folder:
        extra = len(query) + CONTEXT
        passages, following = (_legacy_page(folder, split, cursor, extra) if legacy else
                               _record_page(folder, files, split, cursor, extra))
    # Count overlapping occurrences so ownership by starting position gives
    # the same count regardless of where a row group or text page ends.
    pattern = re.compile(f"(?=({re.escape(query)}))", re.IGNORECASE)
    matches, count = [], 0
    for passage in passages:
        for occurrence in pattern.finditer(passage.text):
            start, end = occurrence.span(1)
            if start >= passage.starts:
                break
            count += 1
            if len(matches) < MAX_EXAMPLES:
                offset = len(passage.text[:start].encode("utf-8")) if legacy else start
                matches.append({"document": passage.document, "position": passage.position + offset,
                                "before": passage.text[max(0, start - CONTEXT):start], "match": passage.text[start:end],
                                "after": passage.text[end:end + CONTEXT]})
    return {"matches": matches, "count": count, "next": following, "position_unit": "byte" if legacy else "character"}


def _worker(manifest, out, progress, **options):
    try:
        result = search_page(**options)
    except (LabError, OSError, ValueError, KeyError, TypeError) as error:
        raise _bad_page() from error
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")


def search(data_dir, dataset_id, split, query, cursor):
    from modellab.datasets import builds

    info = get_dataset(data_dir, dataset_id)
    files = [entry for entry in info.data_files if entry["split"] == records.FILE_SPLITS[split]]
    options = dict(directory=dataset_dir(data_dir, dataset_id), files=files, split=split, query=query,
                   cursor=cursor, legacy=info.format_version < 2)
    if not _searches.acquire(blocking=False):
        raise LabError("search_busy", "Two searches are already reading text.", "Try again in a moment.", status=409)
    try:
        with TemporaryDirectory() as temporary:
            return builds._read_in_child([], Path(temporary), lambda: False, None, read=_worker,
                                         options=options, seconds_limit=8)
    except LabError as error:
        if error.code == "dataset_failed":
            raise LabError("search_failed", "The reader could not finish searching this part within its limits.",
                           "Try again when the machine is less busy.", status=503) from error
        raise
    finally:
        _searches.release()
