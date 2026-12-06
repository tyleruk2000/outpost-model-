"""One format for every source: read back one real row per source from each dataset's
saved training records, to show that a pasted note, a web page, a Hub row and a Parquet
upload all end up in the same six columns (`records.py`).

Read only. Each dataset's first training file is opened with pyarrow and read a batch
at a time until a row from every source has been seen (or `ROW_LIMIT` rows). The text of
a dataset marked private is not returned, only its counts.
"""

import json
from pathlib import Path

from fastapi import APIRouter, Request

router = APIRouter()
DATASET_LIMIT = 12  # the most recent datasets shown
ROW_LIMIT = 20_000  # rows read at most per dataset while looking for each source's first row
TEXT_CHARS = 240  # the most of one row's text returned


# [excerpt: one_format_rows]
def first_rows(path: Path, wanted: set[int]) -> tuple[list[dict], dict[int, dict]]:
    """The file's columns (name and Arrow type) and, for each source index in `wanted`,
    the first row that came from it, in file order."""
    import pyarrow.parquet

    found: dict[int, dict] = {}
    read = 0
    with pyarrow.parquet.ParquetFile(path) as table:
        columns = [{"name": field.name, "type": str(field.type)} for field in table.schema_arrow]
        for batch in table.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                if row["source"] in wanted and row["source"] not in found:
                    found[row["source"]] = row
            read += batch.num_rows
            if len(found) == len(wanted) or read >= ROW_LIMIT:
                break
    return columns, found
# [/excerpt: one_format_rows]


def describe(data_dir: Path) -> dict:
    """The newest ready datasets kept as records, each with one row per source."""
    infos = []
    for folder in (Path(data_dir) / "datasets").glob("*/info.json"):
        try:
            info = json.loads(folder.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if info.get("status") == "ready" and info.get("format_version") == 2 and info.get("data_files"):
            infos.append((folder.parent, info))
    infos.sort(key=lambda item: item[1].get("created_at") or "", reverse=True)
    datasets, schemas = [], []
    for folder, info in infos[:DATASET_LIMIT]:
        train = next((file for file in info["data_files"] if file.get("split") == "train" and file.get("rows")), None)
        if train is None:
            continue
        sources = info.get("sources") or []
        try:
            columns, rows = first_rows(folder / train["path"], set(range(len(sources))))
        except (OSError, ValueError, KeyError):
            continue
        schemas.append(columns)
        private = bool(info.get("private"))
        listed = []
        for index, source in enumerate(sources):
            row = rows.get(index)
            if row is not None:
                text = row["text"]
                row = {**row, "text": None if private else text[:TEXT_CHARS], "text_cut": not private and len(text) > TEXT_CHARS}
            listed.append({"index": index, "type": source.get("type"), "label": source.get("label"), "row": row})
        datasets.append({"id": info["id"], "name": info.get("name"), "private": private, "file": train["path"],
                         "rows": train["rows"], "bytes": train.get("bytes"), "sources": listed})
    return {"columns": schemas[0] if schemas else [], "same_columns": all(s == schemas[0] for s in schemas),
            "datasets": datasets}


@router.get("/api/datasets/one-format")
def one_format(request: Request) -> dict:
    """One saved row per source of each recent dataset, with the records' columns."""
    return describe(request.app.state.data_dir)
