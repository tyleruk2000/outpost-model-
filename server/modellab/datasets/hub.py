"""Datasets from the Hugging Face Hub: searching it, looking inside one dataset, and
taking the text of one split for a dataset source (`sources.HubSource`).

Every request here is made because the person asked for it: a search they typed, a
dataset they opened, or a dataset they asked the lab to make. Nothing is fetched at
start-up or in the background on the lab's own account. Every request goes through
the lab's defensive fetcher (`fetch.py`): https, public addresses only, each redirect
checked again (the Hub sends file downloads on to its storage hosts, which must pass
the same checks), size counted as bytes arrive. Nothing the person typed is put in an
address without being encoded, and no token, cookie or name is sent: the only
identifying header is the fetcher's generic User-Agent.

Two services of the Hub are used:

- the Hub's own API (`HUB_URL`): `/api/datasets?search=…` (search) and
  `/api/datasets/<id>` (one dataset: its licence, whether it is gated, its revision, the
  start of its card);
- the dataset viewer (`VIEWER_URL`), which has converted most public datasets to
  Parquet files: `/info` (configurations, splits, columns, row counts), `/parquet` (the
  converted files, with their sizes) and `/first-rows` (a preview).

The rows come from those Parquet files, a file at a time, in order, stopping once
`max_bytes` of text has been taken. No code from a dataset is ever run: a dataset the
viewer has not converted (often one with a loading script) is refused. Decoding
Parquet is the CPU-heavy part, so `read_parquet` runs in the build's child process
(`build_process.py`), and `pyarrow` is imported only there.

What counts as text: a string column; a list of strings (one per line); a conversation,
a list of `{role, content}` turns (each turn on its own line as `role: content`).
Anything else (numbers, labels, images, audio, records) is listed as "not text" and
cannot be chosen. A row's chosen columns are joined by a line break into one passage.
"""

import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlencode

from modellab.datasets import fetch as fe
from modellab.datasets.sources import check_hub_id, check_hub_name, resolve_inside, safe_file_name
from modellab.errors import LabError

# Where the Hub is. Tests point these at a local fixture server; nothing else sets them
# (not a request, a setting or the environment).
HUB_URL = "https://huggingface.co"
VIEWER_URL = "https://datasets-server.huggingface.co"

PREVIEW_ROWS = 20  # rows shown before fetching
PREVIEW_CHARS = 1000  # the most of one cell shown in a preview
CARD_PARAGRAPHS = 3  # paragraphs of the dataset card shown
SEARCH_LIMIT = 100  # the most results one search may ask for
_BATCH_ROWS = 256  # rows decoded at a time
_PROGRESS_SECONDS = 0.2  # the least time between two progress messages while decoding


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------- names and addresses


def _bad_name(error: ValueError) -> LabError:
    return LabError("hub_bad_name", f"{str(error).rstrip('.')}.", "Copy the name from the dataset's page on the Hub.", status=422)


def checked_id(dataset_id: str) -> str:
    """The id, if it has the form of a Hub dataset id; `hub_bad_name` (422) if not."""
    try:
        return check_hub_id(dataset_id)
    except ValueError as error:
        raise _bad_name(error) from None


def _checked_name(name: str, what: str) -> str:
    try:
        return check_hub_name(name, what)
    except ValueError as error:
        raise _bad_name(error) from None


def _id_path(dataset_id: str) -> str:
    """The id as it goes in an address: each part encoded, the slash between kept."""
    return "/".join(quote(part, safe="") for part in dataset_id.split("/"))


def page_url(dataset_id: str) -> str:
    """The dataset's page on the Hub, for the person to open."""
    return f"{HUB_URL}/datasets/{_id_path(dataset_id)}"


def _viewer(endpoint: str, **query: str) -> str:
    return f"{VIEWER_URL}/{endpoint}?{urlencode(query)}"


def _get_json(url: str, should_stop: Callable[[], bool] | None = None) -> tuple[int, object]:
    """(200, the JSON) or (the status the server answered, None). Anything else that
    goes wrong raises the fetcher's `fetch_failed`."""
    try:
        fetched = fe.fetch(url, should_stop=should_stop)
    except fe.ServerAnswered as answer:
        return answer.answered, None
    try:
        return 200, json.loads(fetched.data)
    except ValueError:
        raise LabError(
            "hub_unexpected",
            f"The Hugging Face Hub's answer from {url} was not the JSON the lab expected.",
            "Try again later; the Hub may be having trouble.",
            status=502,
        ) from None


# ---------------------------------------------------------------- what the Hub says about a dataset


def _licence(info: dict) -> str | None:
    """The licence the dataset's card states, else the one its tags name, else None."""
    card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    stated = card.get("license")
    if isinstance(stated, list):
        stated = ", ".join(str(item) for item in stated if item)
    if stated:
        name = card.get("license_name")
        return f"{stated} ({name})" if stated == "other" and isinstance(name, str) and name else str(stated)
    tags = [tag.removeprefix("license:") for tag in info.get("tags") or [] if isinstance(tag, str) and tag.startswith("license:")]
    return ", ".join(tags) or None


def _tags(info: dict, prefix: str) -> list[str]:
    return [tag.removeprefix(prefix) for tag in info.get("tags") or [] if isinstance(tag, str) and tag.startswith(prefix)]


_MORE = re.compile(r"\s*…\s*See the full description on the dataset page:.*$", re.DOTALL)


def _card_paragraphs(info: dict, count: int = CARD_PARAGRAPHS) -> list[str]:
    """The first paragraphs of the dataset card, as the Hub's API gives them (as plain
    text, already shortened by the Hub), with its layout whitespace taken out."""
    text = _MORE.sub("", str(info.get("description") or ""))
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        cleaned = re.sub(r"[ \t]+", " ", block).strip()
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs[:count]


def _gated_reason(info: dict) -> str | None:
    """Why the lab cannot fetch this dataset's files, or None if it can."""
    if info.get("private"):
        return "It is private: only its owners can read it."
    if info.get("disabled"):
        return "It has been disabled on the Hub."
    if info.get("gated"):
        return (
            "It is gated: its owners ask each person to accept their terms on the Hub, and fetching it "
            "needs that person's own access token, which the lab does not use yet."
        )
    return None


def _has_loading_script(info: dict, dataset_id: str) -> bool:
    """True if the dataset's files include a loading script (a Python file named after it)."""
    name = dataset_id.rsplit("/", 1)[-1]
    files = {entry.get("rfilename") for entry in info.get("siblings") or [] if isinstance(entry, dict)}
    return f"{name}.py" in files


def dataset_info(dataset_id: str, should_stop: Callable[[], bool] | None = None) -> dict:
    """The Hub's description of one dataset; `hub_not_found` (404) if the Hub has none
    it will show without signing in."""
    status, info = _get_json(f"{HUB_URL}/api/datasets/{_id_path(dataset_id)}", should_stop)
    if status in (401, 403, 404) or (status == 200 and not isinstance(info, dict)):
        raise LabError(
            "hub_not_found",
            f"The Hugging Face Hub has no public dataset called {dataset_id}.",
            "Check the spelling; a private dataset cannot be read by the lab.",
            status=404,
        )
    if status != 200:
        raise LabError(
            "hub_unexpected",
            f"The Hugging Face Hub answered {status} when asked about {dataset_id}.",
            "Try again later; the Hub may be having trouble.",
            status=502,
        )
    return info


# ---------------------------------------------------------------- searching


def search(query: str, limit: int = 20) -> list[dict]:
    """Public datasets on the Hub matching `query`, as the Hub orders them. Datasets the
    Hub tags only with modalities other than text (images, audio) are left out; one with
    no modality tags is kept, since many text datasets have none."""
    if not 1 <= limit <= SEARCH_LIMIT:
        raise LabError("hub_bad_limit", f"A search can ask for 1 to {SEARCH_LIMIT} results.", status=422)
    status, found = _get_json(f"{HUB_URL}/api/datasets?{urlencode({'search': query, 'limit': limit})}")
    if status != 200 or not isinstance(found, list):
        raise LabError(
            "hub_unexpected",
            f"The Hugging Face Hub's search answered {status}." if status != 200 else "The Hub's search gave no list.",
            "Try again later; the Hub may be having trouble.",
            status=502,
        )
    results = []
    for info in found:
        if not isinstance(info, dict) or not isinstance(info.get("id"), str) or info.get("private"):
            continue
        modalities = _tags(info, "modality:")
        if modalities and "text" not in modalities:
            continue
        paragraphs = _card_paragraphs(info, 1)
        reason = _gated_reason(info)
        sizes = _tags(info, "size_categories:")
        results.append({
            "id": info["id"],
            "description": paragraphs[0][:300] if paragraphs else "",
            "downloads": info.get("downloads"),
            "likes": info.get("likes"),
            "licence": _licence(info),
            "rows": sizes[0] if sizes else None,  # the Hub's size category, such as "1M<n<10M"
            "modalities": modalities,
            "gated": reason is not None,
            "gated_reason": reason,
            "url": page_url(info["id"]),
        })  # fmt: skip
    return results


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
            turns = [dict(zip(value, items, strict=False)) for items in zip(*value.values(), strict=False)]
        lines = []
        for turn in turns if isinstance(turns, list) else []:
            if isinstance(turn, dict) and isinstance(turn.get("content"), str) and turn["content"]:
                lines.append(f"{turn.get('role') or 'unknown'}: {turn['content']}")
        text = "\n".join(lines)
    return text.replace("\x00", "")


def passage(row: dict, columns: list[tuple[str, Rule]]) -> str:
    """A row's chosen columns as one passage: each column's text, a line break between."""
    return "\n".join(text for text in (flatten(row.get(name), rule) for name, rule in columns) if text)


def _columns(features: dict) -> list[dict]:
    described = []
    for name, feature in features.items():
        rule, kind = describe_column(feature)
        described.append({"name": name, "type": kind, "text": rule is not None, "rule": rule})
    return described


# ---------------------------------------------------------------- one dataset, in detail


def _no_conversion(dataset_id: str, script: bool) -> str:
    if script:
        return (
            f"{dataset_id} is made by a loading script (code that would have to be run), and the Hub has not "
            "converted it to Parquet files. The lab never runs a dataset's code, so it cannot be used."
        )
    return f"The Hub has not converted {dataset_id} to Parquet files (or could not), so the lab cannot read its rows."


def _viewer_info(dataset_id: str, config: str | None = None, should_stop=None) -> dict | None:
    """The viewer's `/info`: {config: {"features", "splits"}}, or None if it has none."""
    query = {"dataset": dataset_id, **({"config": config} if config is not None else {})}
    status, answer = _get_json(_viewer("info", **query), should_stop)
    found = answer.get("dataset_info") if status == 200 and isinstance(answer, dict) else None
    if not isinstance(found, dict) or not found:
        return None
    if config is not None and "features" in found:  # asked for one configuration: given bare
        found = {config: found}
    return {name: entry for name, entry in found.items() if isinstance(entry, dict)}


def _parquet_listing(dataset_id: str, config: str | None = None, should_stop=None) -> tuple[list[dict], bool] | None:
    """The viewer's converted files [{config, split, url, filename, size}] (only those
    under this dataset's own address on the Hub) and whether the conversion is partial
    (the viewer converts only the start of a very large dataset); None if there is none."""
    query = {"dataset": dataset_id, **({"config": config} if config is not None else {})}
    status, answer = _get_json(_viewer("parquet", **query), should_stop)
    if status != 200 or not isinstance(answer, dict) or not isinstance(answer.get("parquet_files"), list):
        return None
    own = page_url(dataset_id) + "/"
    files = []
    for entry in answer["parquet_files"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("url"), str) or not isinstance(entry.get("size"), int):
            continue
        # A listing names files to fetch; only files of this dataset on the Hub are taken.
        if not entry["url"].startswith(own):
            continue
        files.append(entry)
    files.sort(key=lambda entry: (str(entry.get("config")), str(entry.get("split")), str(entry.get("filename"))))
    return files, bool(answer.get("partial"))


def dataset_detail(dataset_id: str, config: str | None = None, split: str | None = None) -> dict:
    """One dataset: licence, card, whether it can be fetched, its configurations with
    their splits (rows, sizes, Parquet files) and columns, and a preview of the first
    `PREVIEW_ROWS` rows of `config`/`split` (by default the first of each)."""
    dataset_id = checked_id(dataset_id)
    if config is not None:
        config = _checked_name(config, "configuration")
    if split is not None:
        split = _checked_name(split, "split")
    info = dataset_info(dataset_id)
    reason = _gated_reason(info)
    script = _has_loading_script(info, dataset_id)
    licence = _licence(info)
    detail = {
        "id": dataset_id,
        "url": page_url(dataset_id),
        "revision": info.get("sha"),
        "licence": licence,
        "licence_note": None if licence else "The dataset's card states no licence.",
        "card": _card_paragraphs(info),
        "downloads": info.get("downloads"),
        "likes": info.get("likes"),
        "gated": reason is not None,
        "gated_reason": reason,
        "loading_script": script,
        "usable": False,
        "reason": reason,
        "partial": False,
        "configs": [],
        "preview": None,
    }
    if reason is not None:
        return detail  # its files are not fetched, nor its rows previewed
    configs = _viewer_info(dataset_id)
    listing = _parquet_listing(dataset_id)
    if configs is None or listing is None or not listing[0]:
        return {**detail, "reason": _no_conversion(dataset_id, script)}
    files, partial = listing
    for name, entry in configs.items():
        splits = []
        for split_name, numbers in (entry.get("splits") or {}).items():
            mine = [file for file in files if file.get("config") == name and file.get("split") == split_name]
            first = mine[0]["size"] if mine else None
            splits.append({
                "name": split_name,
                "rows": numbers.get("num_examples") if isinstance(numbers, dict) else None,
                "bytes": numbers.get("num_bytes") if isinstance(numbers, dict) else None,
                "parquet_files": len(mine),
                "parquet_bytes": sum(file["size"] for file in mine),
                "fetchable": bool(mine) and first <= fe.MAX_BYTES,
                "reason": None if mine and first <= fe.MAX_BYTES else (_too_large(first) if mine else "No Parquet files."),
            })  # fmt: skip
        detail["configs"].append({"name": name, "splits": splits, "columns": _columns(entry.get("features") or {})})
    detail.update(usable=True, reason=None, partial=partial)
    chosen = _choose(detail["configs"], config, split)
    detail["preview"] = _preview(dataset_id, *chosen)
    return detail


def _choose(configs: list[dict], config: str | None, split: str | None) -> tuple[str, str, list[dict]]:
    """The configuration and split to preview, and the configuration's columns."""
    if not configs:
        raise LabError("hub_config_not_found", "The dataset has no configurations.", status=404)
    by_name = {entry["name"]: entry for entry in configs}
    if config is not None and config not in by_name:
        raise LabError(
            "hub_config_not_found",
            f"The dataset has no configuration called {config}.",
            f"Choose one of: {', '.join(list(by_name)[:10])}.",
            status=404,
        )
    entry = by_name[config] if config is not None else configs[0]
    names = [item["name"] for item in entry["splits"]]
    if split is not None and split not in names:
        raise LabError(
            "hub_split_not_found",
            f"The configuration {entry['name']} has no split called {split}.",
            f"Choose one of: {', '.join(names[:10])}." if names else "It has no splits.",
            status=404,
        )
    if not names:
        raise LabError("hub_split_not_found", f"The configuration {entry['name']} has no splits.", status=404)
    return entry["name"], split if split is not None else names[0], entry["columns"]


def _preview(dataset_id: str, config: str, split: str, columns: list[dict]) -> dict:
    """The first rows of a split as the viewer gives them, text columns only, each read
    by its rule (the text a dataset would take), cells cut at `PREVIEW_CHARS`."""
    text = [(column["name"], column["rule"]) for column in columns if column["text"]]
    status, answer = _get_json(_viewer("first-rows", dataset=dataset_id, config=config, split=split))
    preview = {"config": config, "split": split, "columns": [name for name, _ in text], "rows": [], "reason": None}
    if status != 200 or not isinstance(answer, dict) or not isinstance(answer.get("rows"), list):
        return {**preview, "reason": f"The Hub gave no preview of this split (it answered {status})."}
    for item in answer["rows"][:PREVIEW_ROWS]:
        row = item.get("row") if isinstance(item, dict) else None
        if isinstance(row, dict):
            preview["rows"].append({name: flatten(row.get(name), rule)[:PREVIEW_CHARS] for name, rule in text})
    return preview


# ---------------------------------------------------------------- fetching one split's text


def _too_large(size: int) -> str:
    return (
        f"Its first Parquet file is {size / 1_000_000:.0f} MB, more than the {fe.MAX_BYTES // 1_000_000} MB "
        "the lab fetches in one go. Choose a smaller split (validation splits are often small), or a smaller dataset."
    )


def fetch_file(url: str, dest: Path, size: int, on_progress=None, should_stop=None) -> None:
    """Fetch one Parquet file of `size` bytes (as the Hub's listing gives it) to `dest`.

    The one step that brings a file's bytes in: the defensive fetcher, holding the file in
    memory up to its 50 MB limit, so a larger file is refused (`hub_file_too_large`)
    before any of it is fetched. Large files are for a resumable download to bring in,
    replacing this function.
    """
    if size > fe.MAX_BYTES:
        raise LabError("hub_file_too_large", _too_large(size), "Large datasets need a download, which the lab cannot do yet.")
    fetched = fe.fetch(url, on_progress=on_progress, should_stop=should_stop)
    if len(fetched.data) != size:
        raise LabError(
            "fetch_failed",
            f"Could not fetch {url}: {len(fetched.data):,} bytes arrived where the Hub listed {size:,}.",
            "Try again; the file may have changed on the Hub.",
        )
    dest.write_bytes(fetched.data)


def read_parquet(manifest: list[dict], out: Path, progress=None) -> dict:
    """Decode Parquet files' chosen columns into text: the child process's job (any
    reader `build_process.start` runs has this shape).

    `manifest` holds one entry: {"file", "text" (the file to append passages to),
    "columns" [[name, rule]], "join", "budget" (the most bytes of text in all),
    "written" (bytes already in "text"), "label"}. Rows are read in order, a batch at a
    time; a row whose passage would take the text past the budget ends the reading
    ("full"), so only whole rows are taken. Empty passages are skipped (counted in
    "empty"). Writes and returns {"rows", "empty", "written", "full", "rows_in_file"}.
    """
    import pyarrow  # here, not at the top: only the child that decodes needs it
    import pyarrow.parquet

    (entry,) = manifest
    columns = [(name, rule) for name, rule in entry["columns"]]
    join = entry["join"].encode("utf-8")
    written, budget = entry["written"], entry["budget"]
    rows = empty = 0
    full = False
    try:
        parquet = pyarrow.parquet.ParquetFile(entry["file"])
        total = parquet.metadata.num_rows
        missing = [name for name, _ in columns if name not in parquet.schema_arrow.names]
        if missing:
            raise LabError(
                "hub_column_not_found",
                f"The dataset's Parquet file has no column {missing[0]!r}.",
                "Choose a column from the dataset's list.",
            )
        last = 0.0
        with open(entry["text"], "a", encoding="utf-8", newline="") as text:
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
                    text.write((entry["join"] if written else "") + piece)
                    written += encoded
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
    result = {"rows": rows, "empty": empty, "written": written, "full": full, "rows_in_file": total}
    (Path(out) / "result.json").write_text(json.dumps(result), encoding="utf-8")
    return result


def _split_features(source, should_stop) -> tuple[dict, int | None]:
    """The chosen configuration's columns and the split's row count, from the viewer."""
    configs = _viewer_info(source.id, source.config, should_stop)
    if configs is None:
        return {}, None
    entry = configs.get(source.config)
    if entry is None:
        raise LabError(
            "hub_config_not_found",
            f"{source.id} has no configuration called {source.config}.",
            "Open the dataset to see its configurations.",
            status=404,
        )
    splits = entry.get("splits") or {}
    if source.split not in splits:
        raise LabError(
            "hub_split_not_found",
            f"The configuration {source.config} of {source.id} has no split called {source.split}.",
            "Open the dataset to see its splits.",
            status=404,
        )
    numbers = splits[source.split]
    return entry.get("features") or {}, numbers.get("num_examples") if isinstance(numbers, dict) else None


def _chosen_columns(source, features: dict) -> list[tuple[str, Rule]]:
    chosen = []
    for name in source.chosen:
        if name not in features:
            raise LabError(
                "hub_column_not_found",
                f"{source.id} ({source.config}) has no column called {name!r}.",
                f"Its columns: {', '.join(list(features)[:10])}.",
            )
        rule, kind = describe_column(features[name])
        if rule is None:
            raise LabError(
                "hub_column_not_text",
                f"The column {name!r} of {source.id} is {kind}, so it cannot be read as training text.",
                "Choose a column of text.",
            )
        chosen.append((name, rule))
    return chosen


def gather(source, kept: Path, number: int, should_stop, progress_for, decode, fetch=fetch_file) -> tuple[Path, dict]:
    """Take a `HubSource`'s text into `kept/<number>-<name>.txt`; returns that file and a
    summary of where it came from (its provenance).

    `progress_for(stage, label)` gives a `(done, total)` callback; `decode(entry)` runs
    `read_parquet` on one file (in the child process) and returns its result; `fetch` is
    `fetch_file` (a test may pass another). Files are fetched in order, each decoded and
    deleted before the next is fetched, and none is fetched once the text is full.
    """
    info = dataset_info(source.id, should_stop)
    reason = _gated_reason(info)
    if reason is not None:
        raise LabError("hub_gated", f"{source.id} cannot be fetched. {reason}", f"See {page_url(source.id)}.", status=409)
    script = _has_loading_script(info, source.id)
    features, rows_total = _split_features(source, should_stop)
    listing = _parquet_listing(source.id, source.config, should_stop)
    if not features or listing is None:
        raise LabError("hub_no_parquet", _no_conversion(source.id, script), "Choose another dataset.")
    columns = _chosen_columns(source, features)
    files = [file for file in listing[0] if file.get("config") == source.config and file.get("split") == source.split]
    if not files:
        raise LabError("hub_no_parquet", _no_conversion(source.id, script), "Choose another dataset.")

    name = safe_file_name(f"{source.id.replace('/', '-')}-{source.config}-{source.split}", "hub")
    text_path = resolve_inside(kept, f"{number}-{name}.txt")
    text_path.write_bytes(b"")
    written = rows = empty = 0
    full = False
    used = []
    for index, file in enumerate(files):
        if should_stop():
            raise fe.FetchStopped
        label = f"{source.id} {source.config}/{source.split}, file {index + 1} of {len(files)}"
        part = resolve_inside(kept, f".{number}-{index:04d}.parquet")
        fetch(file["url"], part, file["size"], progress_for("download", label), should_stop)
        try:
            result = decode({
                "file": str(part), "text": str(text_path), "columns": [list(column) for column in columns],
                "join": source.join, "budget": source.max_bytes, "written": written, "label": label,
            })  # fmt: skip
        finally:
            part.unlink(missing_ok=True)  # the text taken is kept, not the Parquet file
        rows += result["rows"]
        empty += result["empty"]
        written = result["written"]
        used.append({"url": file["url"], "bytes": file["size"]})
        progress_for("rows", f"{source.id} {source.config}/{source.split}")(rows, rows_total)
        if result["full"]:
            full = True
            break
    if written == 0:
        why = "the first row is larger than the limit set" if full else "the chosen columns are empty"
        raise LabError("hub_no_text", f"No text was taken from {source.id}: {why}.", "Raise the limit, or choose other columns.")
    every = not full and not listing[1]
    of = f" of {rows_total:,}" if rows_total is not None else ""
    summary = {
        "hub_id": source.id,
        "revision": info.get("sha"),
        "config": source.config,
        "split": source.split,
        "columns": [name for name, _ in columns],
        "join": source.join,
        "rows": rows,
        "rows_total": rows_total,
        "empty_rows": empty,
        "complete": every,
        "taken": f"all {rows:,} rows" if every else f"first {rows:,} rows{of}",
        "max_bytes": source.max_bytes,
        "bytes": written,
        "licence": _licence(info),
        "fetched_at": _now(),
        "url": page_url(source.id),
        "parquet_files": used,
    }
    return text_path, summary
