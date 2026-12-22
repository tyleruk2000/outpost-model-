"""The rows of a Hugging Face Hub dataset as text: which columns count as text, how a
cell and a row become a passage, and decoding a Parquet file into passages.

Nothing here touches the network or the request models: it is what the build's child
process runs (`read_parquet`), and what `hub.py` uses to describe and preview columns.

What counts as text: a string column; a list of strings (one per line); a conversation,
a list of `{role, content}` turns (each turn on its own line as `role: content`).
Anything else (numbers, labels, images, audio, records) is listed as "not text" and
cannot be chosen. A row's chosen columns are joined by a line break into one passage.
"""

import json
import time
from pathlib import Path

from modellab.errors import LabError

_BATCH_ROWS = 256  # rows decoded at a time
_PROGRESS_SECONDS = 0.2  # the least time between two progress messages while decoding
# The most one row group, or one chosen column of it, may hold once unpacked: it is
# read whole into memory, and the child's memory limit is not applied everywhere
# (macOS ignores it), so a file that says it holds more is refused before reading.
LARGEST_PART = 512 * 1024**2

# ---------------------------------------------------------------- columns, and what counts as text

Rule = str  # how a column is read as text: "string", "strings" or "chat"


def _is_string(feature: object) -> bool:
    return isinstance(feature, dict) and feature.get("_type") == "Value" and feature.get("dtype") in ("string", "large_string")


def describe_column(feature: object) -> tuple[Rule | None, str]:
    """How a column (its type as the viewer describes it) is read as text, or None when
    it is not text; and its type in words."""
    if isinstance(feature, list):  # a list, written as [the type of an item]
        return _list_of(feature[0] if len(feature) == 1 else None)
    if not isinstance(feature, dict):
        return None, "not text (a type the lab does not know)"
    kind = feature.get("_type")
    if kind == "Value":
        if _is_string(feature):
            return "string", "text"
        return None, f"not text ({feature.get('dtype', 'a value')})"
    if kind in ("Sequence", "List", "LargeList"):
        return _list_of(feature.get("feature"))
    if kind is None:
        return None, "not text (a record of several fields)"
    words = {"ClassLabel": "a class label", "Image": "an image", "Audio": "audio", "Video": "video", "Pdf": "a PDF"}
    return None, f"not text ({words.get(kind, kind)})"


def _list_of(item: object) -> tuple[Rule | None, str]:
    if _is_string(item):
        return "strings", "a list of texts (read one per line)"
    if isinstance(item, dict) and "_type" not in item and _is_string(item.get("role")) and _is_string(item.get("content")):
        return "chat", "a conversation (read a turn a line, as role: content)"
    return None, "not text (a list of something else)"


def flatten(value: object, rule: Rule) -> str:
    """One cell as text, by the column's rule (see the module docstring). A missing cell
    is ""; NUL characters are dropped (they would make the text look binary)."""
    if value is None:
        return ""
    if rule == "string":
        text = value if isinstance(value, str) else ""
    elif rule == "strings":
        text = "\n".join(item for item in value if isinstance(item, str) and item) if isinstance(value, list) else ""
    else:  # "chat"
        turns = value
        if isinstance(value, dict):  # stored as a record of lists: {"role": [...], "content": [...]}
            lists = list(value.values())
            if not lists or not all(isinstance(item, list) and len(item) == len(lists[0]) for item in lists):
                return ""  # some other record: not a conversation
            turns = [dict(zip(value, items, strict=True)) for items in zip(*lists, strict=True)]
        lines = []
        for turn in turns if isinstance(turns, list) else []:
            if isinstance(turn, dict) and isinstance(turn.get("content"), str) and turn["content"]:
                lines.append(f"{turn.get('role') or 'unknown'}: {turn['content']}")
        text = "\n".join(lines)
    return text.replace("\x00", "")


def passage(row: dict, columns: list[tuple[str, Rule]]) -> str:
    """A row's chosen columns as one passage: each column's text, a line break between."""
    return "\n".join(text for text in (flatten(row.get(name), rule) for name, rule in columns) if text)


def read_parquet(manifest: list[dict], out: Path, progress=None) -> dict:
    """Decode Parquet files' chosen columns into text: the child process's job (any
    reader `build_process.start` runs has this shape).

    `manifest` holds one entry: {"file", "rows" (the file to append rows to), "columns"
    [[name, rule]], "join", "budget" (the most bytes of text in all), "written" (bytes
    of text already taken, the joins between rows included), "label"}. Each row's
    passage is appended to "rows" as one line of JSON (a string), so a row stays one row
    whatever it holds: each becomes a document of its own (`records.RowSplit`). Rows are
    read in order, a batch at a time; a row whose passage would take the text, joined by
    "join", past the budget ends the reading ("full"), so only whole rows are taken.
    Empty passages are skipped (counted in "empty"). Writes and returns {"rows" (read,
    empty ones included), "empty", "taken" (rows appended), "chars" (their characters,
    without joins), "written", "full", "rows_in_file"}.
    """
    import pyarrow  # here, not at the top: only the child that decodes needs it
    import pyarrow.parquet

    (entry,) = manifest
    columns = [(name, rule) for name, rule in entry["columns"]]
    join = entry["join"].encode("utf-8")
    written, budget = entry["written"], entry["budget"]
    rows = empty = taken = chars = 0
    full = False
    try:
        source = entry["download"].open() if "download" in entry else open(entry["file"], "rb")
        with source as stream, pyarrow.parquet.ParquetFile(stream) as parquet:
            total = parquet.metadata.num_rows
            missing = [name for name, _ in columns if name not in parquet.schema_arrow.names]
            if missing:
                raise LabError(
                    "hub_column_not_found",
                    f"The dataset's Parquet file has no column {missing[0]!r}.",
                    "Choose a column from the dataset's list.",
                )
            _check_parts(parquet.metadata, chosen_chunks(parquet.schema_arrow, {name for name, _ in columns}, parquet.metadata.num_columns))
            last = 0.0
            with open(entry["rows"], "a", encoding="utf-8", newline="") as lines:
                for batch in parquet.iter_batches(batch_size=_BATCH_ROWS, columns=[name for name, _ in columns]):
                    values = {name: batch.column(name).to_pylist() for name, _ in columns}
                    for index in range(batch.num_rows):
                        piece = passage({name: values[name][index] for name, _ in columns}, columns)
                        if not piece:
                            rows += 1
                            empty += 1
                            continue
                        encoded = len(piece.encode("utf-8")) + (len(join) if written else 0)
                        if written + encoded > budget:
                            full = True
                            break
                        lines.write(json.dumps(piece, ensure_ascii=False) + "\n")
                        written += encoded
                        taken += 1
                        chars += len(piece)
                        rows += 1
                    if progress is not None and (full or time.monotonic() - last >= _PROGRESS_SECONDS):
                        last = time.monotonic()
                        progress(rows, total, entry["label"])
                    if full:
                        break
    except (pyarrow.ArrowException, OSError) as error:
        raise LabError(
            "hub_file_unreadable",
            f"A Parquet file of the dataset could not be read ({type(error).__name__}).",
            "Try again; if it fails again, the file on the Hub may be damaged.",
        ) from None
    result = {"rows": rows, "empty": empty, "taken": taken, "chars": chars, "written": written, "full": full, "rows_in_file": total}
    (Path(out) / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def _leaves(kind) -> int:
    """How many column chunks (leaf columns) an Arrow type is stored as in Parquet."""
    import pyarrow.types as types

    if types.is_struct(kind):
        return sum(_leaves(kind.field(index).type) for index in range(kind.num_fields))
    if types.is_map(kind):
        return _leaves(kind.key_type) + _leaves(kind.item_type)
    if types.is_list(kind) or types.is_large_list(kind) or types.is_fixed_size_list(kind):
        return _leaves(kind.value_type)
    return 1


def chosen_chunks(schema, chosen: set[str], num_columns: int) -> set[int] | None:
    """The indexes of the column chunks, within each row group, that hold the top-level
    columns `chosen`. Counted from the schema, field by field, rather than matched by
    dotted path, so a column whose own name holds a "." ("a.b") is not mistaken for a
    field inside another ("a"). None if the count does not come to the file's
    `num_columns` (then every chunk is checked)."""
    found, start = set(), 0
    for field in schema:
        count = _leaves(field.type)
        if field.name in chosen:
            found.update(range(start, start + count))
        start += count
    return found if start == num_columns else None


def _check_parts(metadata, chunks: set[int] | None) -> None:
    """Refuse a file whose row groups, or chosen columns within one, say they unpack to
    more than `LARGEST_PART` (read whole, they could use up the machine's memory).

    This reads what the file's own metadata says. It does not bound a file whose
    metadata lies about its sizes: that is left to the child's limits (memory, CPU time
    and wall clock on Linux; on macOS, which ignores the memory limit, only CPU time and
    wall clock).
    """
    for group in range(metadata.num_row_groups):
        row_group = metadata.row_group(group)
        checked = range(row_group.num_columns) if chunks is None else chunks
        sizes = [row_group.total_byte_size] + [row_group.column(index).total_uncompressed_size for index in checked]
        if max(sizes) > LARGEST_PART:
            raise LabError(
                "hub_part_too_large",
                f"A Parquet file of the dataset holds a part of {max(sizes) / 1024**2:,.0f} MB to unpack at once, "
                f"more than the {LARGEST_PART // 1024**2} MB the lab reads at a time.",
                "Choose another split or dataset.",
            )
