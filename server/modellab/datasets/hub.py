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
`max_bytes` of text has been taken. A file up to 50 MB (`FILE_LIMIT`) is fetched in one
go; a larger one comes through a download (`modellab.downloads`), resumable, once the
person has confirmed the split's size (`HubSource.confirmed_bytes`), and is checked
against the SHA-256 the Hub publishes for it: the viewer's `/parquet` listing gives
each file's size but no checksum, so the checksums are read from the Hub's file tree
at the conversion's commit (`/api/datasets/<id>/tree/<commit>/<config>/<split>`, each
file's `lfs.oid`), one request, made only when a file needs a download. No code from a dataset is ever run: a dataset the
viewer has not converted (often one with a loading script) is refused. Decoding
Parquet is the CPU-heavy part, so it runs in the build's child process
(`hub_rows.read_parquet`, through `build_process.py`), and `pyarrow` is imported only
there. What counts as text, and how a row becomes a passage, is in `hub_rows.py`. Each
row is kept as a document of its own, and its rows are held back for validation whole
(`records.RowSplit`); a dataset made before 20 December 2026 kept the split as one
document and keeps it so (docs/data-pipeline.md, "The row rule").

How the Hub's answers are read: a 429, or a 5xx other than 501, means the Hub is busy
or limiting requests (`hub_busy`: try again later), never that a dataset is unusable;
only the viewer's 501, or its 404 for a dataset as a whole, means it has no Parquet
conversion. A configuration or split is checked by name against the dataset's own list
(`/splits`) before it is asked about, since the viewer answers 503, not 404, for one it
does not know. An answer of the wrong shape is `hub_unexpected`. A dataset the Hub knows
by a newer name is asked about by that name (`renamed_from` records the old one).
"""

import email.utils
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from dataclasses import dataclass
from urllib.parse import quote, unquote, urlencode, urlsplit

from modellab.datasets import fetch as fe
from modellab.datasets.hub_rows import Rule, describe_column, flatten
from modellab.datasets.sources import check_hub_id, check_hub_name, max_dataset_bytes, resolve_inside, safe_file_name
from modellab.errors import LabError

# Where the Hub is. Tests point these at a local fixture server; nothing else sets them
# (not a request, a setting or the environment).
HUB_URL = "https://huggingface.co"
VIEWER_URL = "https://datasets-server.huggingface.co"

PREVIEW_ROWS = 20  # rows shown before fetching
PREVIEW_CHARS = 1000  # the most of one cell shown in a preview
CARD_PARAGRAPHS = 3  # paragraphs of the dataset card shown
SEARCH_LIMIT = 100  # the most results one search may ask for
API_MAX_BYTES = 5_000_000  # the most one answer of the Hub's API or viewer may hold
# Each row is a document, and documents are joined by a blank line (`records.SEPARATOR`):
# the text limit counts it between rows, as it counted the old "Between rows" choice.
ROW_SEPARATOR = "\n\n"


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


@dataclass
class _Answer:
    """What one request to the Hub brought back."""

    status: int
    value: object  # the JSON, when the status is 200
    said: str | None = None  # the Hub's own reason, when it gave a short plain one
    retry_after: str | None = None


def _what_it_said(body: bytes) -> str | None:
    """The `error` text of a JSON error answer, if it is short plain text."""
    try:
        said = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return None
    if isinstance(said, str) and 0 < len(said) <= 300 and not re.search(r"[<>\x00-\x1f]", said):
        return said
    return None


def _get(url: str, should_stop: Callable[[], bool] | None = None) -> _Answer:
    """One request to the Hub's API or viewer, its answer limited to `API_MAX_BYTES`.
    Anything other than an answer (no connection, say) raises the fetcher's error."""
    try:
        fetched = fe.fetch(url, should_stop=should_stop, max_bytes=API_MAX_BYTES)
    except fe.ServerAnswered as answer:
        return _Answer(answer.answered, None, _what_it_said(answer.body), answer.retry_after)
    try:
        return _Answer(200, json.loads(fetched.data))
    except ValueError:
        raise _unexpected(url, "was not JSON") from None


def _unexpected(what: str, how: str = "was not what the lab expected") -> LabError:
    return LabError(
        "hub_unexpected",
        f"The Hugging Face Hub's answer to {what} {how}.",
        "Try again later; the Hub may be having trouble or may have changed.",
        status=502,
    )


def _is_busy(status: int) -> bool:
    return status == 429 or (status >= 500 and status != 501)


def _busy(answer: _Answer, what: str) -> LabError:
    said = f" It said: {answer.said}" if answer.said else ""
    wait = _wait(answer.retry_after)
    return LabError(
        "hub_busy",
        f"The Hugging Face Hub is busy or limiting requests (it answered {answer.status} to {what}).{said}",
        f"The Hub is busy or limiting requests; wait a minute and try again.{wait}",
        status=503,
    )


_LONGEST_WAIT = 24 * 60 * 60  # a wait asked for beyond this is "later"


def _wait(retry_after: str | None) -> str:
    """The Hub's Retry-After (seconds, or an HTTP date) as words for a hint, or ""."""
    value = (retry_after or "").strip()
    if not value:
        return ""
    if value.isascii() and value.isdecimal():
        # At most six digits: a longer number is no sensible wait (and a very long digit
        # string is more than Python will turn into an int).
        value = value.lstrip("0") or "0"
        seconds = int(value) if len(value) <= 6 else _LONGEST_WAIT + 1
    else:
        try:
            when = email.utils.parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError):
            return ""
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = max(0, int((when - datetime.now(UTC)).total_seconds()))
    if seconds > _LONGEST_WAIT:
        return " The Hub asks to be tried again later."
    return f" The Hub asks for {seconds} seconds' wait."


def _dict(value: object, what: str) -> dict:
    if not isinstance(value, dict):
        raise _unexpected(what)
    return value


def _list(value: object, what: str) -> list:
    if not isinstance(value, list):
        raise _unexpected(what)
    return value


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
    tags = _tags(info, "license:")
    return ", ".join(tags) or None


def _tags(info: dict, prefix: str) -> list[str]:
    tags = info.get("tags") if isinstance(info.get("tags"), list) else []
    return [tag.removeprefix(prefix) for tag in tags if isinstance(tag, str) and tag.startswith(prefix)]


_MORE = re.compile(r"\s*…\s*See the full description on the dataset page:.*$", re.DOTALL)


def _card_paragraphs(info: dict, count: int = CARD_PARAGRAPHS) -> list[str]:
    """The first paragraphs of the dataset card, as the Hub's API gives them (as plain
    text, already shortened by the Hub), with its layout whitespace taken out."""
    description = info.get("description")
    text = _MORE.sub("", description if isinstance(description, str) else "")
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
    siblings = info.get("siblings") if isinstance(info.get("siblings"), list) else []
    return f"{name}.py" in {entry.get("rfilename") for entry in siblings if isinstance(entry, dict)}


def _number(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def dataset_info(dataset_id: str, should_stop: Callable[[], bool] | None = None) -> dict:
    """The Hub's description of one dataset; `hub_not_found` (404) if the Hub has none
    it will show without signing in, `hub_busy` (503) if it is busy."""
    what = f"a question about {dataset_id}"
    answer = _get(f"{HUB_URL}/api/datasets/{_id_path(dataset_id)}", should_stop)
    if answer.status in (401, 403, 404):
        raise LabError(
            "hub_not_found",
            f"The Hugging Face Hub has no public dataset called {dataset_id}.",
            "Check the spelling; a private dataset cannot be read by the lab.",
            status=404,
        )
    if _is_busy(answer.status):
        raise _busy(answer, what)
    if answer.status != 200:
        raise _unexpected(what, f"was {answer.status}")
    return _dict(answer.value, what)


def _canonical_id(info: dict, asked: str) -> str:
    """The name the Hub knows the dataset by now (it redirects an old name to it)."""
    current = info.get("id")
    try:
        return check_hub_id(current) if isinstance(current, str) else asked
    except ValueError:
        raise _unexpected(f"a question about {asked}", "named it in a form the lab does not accept") from None


# ---------------------------------------------------------------- searching


def search(query: str, limit: int = 20) -> dict:
    """Public datasets on the Hub matching `query`, as the Hub orders them:
    {"results": [...], "filtered": how many the Hub gave that were left out}. Datasets
    the Hub tags only with modalities other than text (images, audio) are left out, as
    are private ones; one with no modality tags is kept, since many text datasets have
    none."""
    if not 1 <= limit <= SEARCH_LIMIT:
        raise LabError("hub_bad_limit", f"A search can ask for 1 to {SEARCH_LIMIT} results.", status=422)
    answer = _get(f"{HUB_URL}/api/datasets?{urlencode({'search': query, 'limit': limit})}")
    if _is_busy(answer.status):
        raise _busy(answer, "a search")
    if answer.status != 200:
        raise _unexpected("a search", f"was {answer.status}")
    found = _list(answer.value, "a search")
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
            "downloads": _number(info.get("downloads")),
            "likes": _number(info.get("likes")),
            "licence": _licence(info),
            "rows": sizes[0] if sizes else None,  # the Hub's size category, such as "1M<n<10M"
            "modalities": modalities,
            "gated": reason is not None,
            "gated_reason": reason,
            "url": page_url(info["id"]),
        })  # fmt: skip
    return {"results": results, "filtered": len(found) - len(results)}


def _columns(features: dict) -> list[dict]:
    described = []
    for name, feature in features.items():
        rule, kind = describe_column(feature)
        described.append({"name": name, "type": kind, "text": rule is not None, "rule": rule})
    return described


# ---------------------------------------------------------------- the dataset viewer


def _no_conversion(dataset_id: str, script: bool, said: str | None = None) -> str:
    viewer = f" (the Hub's viewer said: {said})" if said else ""
    if script:
        return (
            f"{dataset_id} is made by a loading script (code that would have to be run), and the Hub has not "
            f"converted it to Parquet files{viewer}. The lab never runs a dataset's code, so it cannot be used."
        )
    return f"The Hub has not converted {dataset_id} to Parquet files{viewer}, so the lab cannot read its rows."


def _viewer_get(endpoint: str, dataset_id: str, script: bool, should_stop=None, **query: str) -> object:
    """The viewer's answer to `endpoint` about `dataset_id` (and `config`/`split`, when
    given), read by the rules in the module docstring."""
    answer = _get(_viewer(endpoint, dataset=dataset_id, **query), should_stop)
    what = f"the viewer's {endpoint} for {dataset_id}"
    if answer.status == 200:
        return answer.value
    if _is_busy(answer.status):
        raise _busy(answer, what)
    if answer.status == 501 or (answer.status == 404 and not query):
        raise LabError("hub_no_parquet", _no_conversion(dataset_id, script, answer.said), "Choose another dataset.", status=409)
    if answer.status == 404 and "split" in query:
        raise _not_found("split", query["split"], dataset_id)
    if answer.status == 404:
        raise _not_found("configuration", query.get("config", ""), dataset_id)
    said = f" ({answer.said})" if answer.said else ""
    raise _unexpected(what, f"was {answer.status}{said}")


def _not_found(what: str, name: str, dataset_id: str, choices: list[str] | None = None) -> LabError:
    code = "hub_split_not_found" if what == "split" else "hub_config_not_found"
    hint = f"Choose one of: {', '.join(choices[:10])}." if choices else f"Open {dataset_id} to see its {what}s."
    return LabError(code, f"{dataset_id} has no {what} called {name}.", hint, status=404)


def _splits(dataset_id: str, script: bool, should_stop=None) -> dict[str, list[str]]:
    """The dataset's own list of configurations and their splits, from `/splits`."""
    what = f"the viewer's splits for {dataset_id}"
    answer = _dict(_viewer_get("splits", dataset_id, script, should_stop), what)
    found: dict[str, list[str]] = {}
    for entry in _list(answer.get("splits"), what):
        entry = _dict(entry, what)
        config, split = entry.get("config"), entry.get("split")
        if not (isinstance(config, str) and isinstance(split, str)):
            raise _unexpected(what)
        found.setdefault(config, []).append(split)
    if not found:
        raise LabError("hub_no_parquet", _no_conversion(dataset_id, script), "Choose another dataset.", status=409)
    return found


def _check_choice(dataset_id: str, splits: dict[str, list[str]], config: str | None, split: str | None) -> str:
    """Refuse, by name, a configuration or split the dataset does not have; returns the
    configuration to use (`config`, or by default the first in the dataset's own list,
    the one place the default is decided)."""
    if config is not None and config not in splits:
        raise _not_found("configuration", config, dataset_id, list(splits))
    config = config if config is not None else next(iter(splits))
    if split is not None and split not in splits[config]:
        raise _not_found("split", split, dataset_id, splits[config])
    return config


def _viewer_info(dataset_id: str, script: bool, should_stop=None, config: str | None = None) -> dict:
    """The viewer's `/info`: {config: {"features": {...}, "splits": {...}}}."""
    what = f"the viewer's info for {dataset_id}"
    query = {"config": config} if config is not None else {}
    found = _dict(_dict(_viewer_get("info", dataset_id, script, should_stop, **query), what).get("dataset_info"), what)
    if config is not None and "features" in found:  # asked for one configuration: given bare
        found = {config: found}
    configs = {}
    for name, entry in found.items():
        entry = _dict(entry, what)
        configs[name] = {
            "features": _dict(entry.get("features") or {}, what),
            "splits": _dict(entry.get("splits") or {}, what),
        }
    if not configs:
        raise LabError("hub_no_parquet", _no_conversion(dataset_id, script), "Choose another dataset.", status=409)
    return configs


def _own_file(url: str, dataset_id: str) -> bool:
    """True for a file of this dataset on the Hub: under its `/resolve/` address, with no
    `.` or `..` part that could lead elsewhere."""
    if not url.startswith(page_url(dataset_id) + "/resolve/"):
        return False
    try:
        parts = unquote(urlsplit(url).path).split("/")
    except ValueError:
        return False
    return "." not in parts and ".." not in parts


def _parquet_listing(dataset_id: str, script: bool, should_stop=None, config: str | None = None) -> tuple[list[dict], bool]:
    """The viewer's converted files [{config, split, url, filename, size}] (only files of
    this dataset on the Hub, see `_own_file`) and whether the conversion is partial (the
    viewer converts only the start of a very large dataset)."""
    what = f"the viewer's Parquet files for {dataset_id}"
    query = {"config": config} if config is not None else {}
    answer = _dict(_viewer_get("parquet", dataset_id, script, should_stop, **query), what)
    files = []
    for entry in _list(answer.get("parquet_files"), what):
        if not isinstance(entry, dict) or not isinstance(entry.get("url"), str) or _number(entry.get("size")) is None:
            continue
        # A listing names files to fetch; only files of this dataset on the Hub are taken.
        if _own_file(entry["url"], dataset_id):
            files.append(entry)
    files.sort(key=lambda entry: (str(entry.get("config")), str(entry.get("split")), str(entry.get("filename"))))
    return files, bool(answer.get("partial"))


_CONVERSION_BRANCH = "refs/convert/parquet"
_SHA = re.compile(r"[0-9a-f]{40}")


def _conversion_revision(dataset_id: str, should_stop=None) -> str:
    """The commit the Hub's Parquet conversion (the `refs/convert/parquet` branch) is at
    now; a `LabError` if the Hub will not say (busy, or an answer of the wrong shape)."""
    what = f"a question about {dataset_id}'s Parquet conversion"
    answer = _get(f"{HUB_URL}/api/datasets/{_id_path(dataset_id)}/revision/{quote(_CONVERSION_BRANCH, safe='')}", should_stop)
    if _is_busy(answer.status):
        raise _busy(answer, what)
    if answer.status != 200:
        raise _unexpected(what, f"was {answer.status}")
    sha = _dict(answer.value, what).get("sha")
    if not (isinstance(sha, str) and _SHA.fullmatch(sha)):
        raise _unexpected(what)
    return sha


def _at_revision(url: str, dataset_id: str, sha: str | None) -> tuple[str, str | None]:
    """The URL to fetch and the immutable commit named in that URL, when known."""
    prefix = page_url(dataset_id) + "/resolve/"
    if not url.startswith(prefix):
        return url, None
    tail = url[len(prefix):]
    # The branch has three components. The viewer may encode its two slashes,
    # either or both. Decode only the revision, preserving the file's own escapes.
    boundary = 0
    for _ in range(3):
        boundary = tail.find("/", boundary)
        if boundary < 0:
            break
        revision = unquote(tail[:boundary])
        if _SHA.fullmatch(revision):
            return url, revision
        if revision == _CONVERSION_BRANCH and sha:
            return f"{prefix}{sha}{tail[boundary:]}", sha
        boundary += 1
    return url, None


# ---------------------------------------------------------------- one dataset, in detail


def dataset_detail(dataset_id: str, config: str | None = None, split: str | None = None) -> dict:
    """One dataset: licence, card, whether it can be fetched, its configurations with
    their splits (rows, sizes, Parquet files) and columns, and a preview of the first
    `PREVIEW_ROWS` rows of `config`/`split` (by default the first of each)."""
    asked = checked_id(dataset_id)
    if config is not None:
        config = _checked_name(config, "configuration")
    if split is not None:
        split = _checked_name(split, "split")
    info = dataset_info(asked)
    dataset_id = _canonical_id(info, asked)
    reason = _gated_reason(info)
    script = _has_loading_script(info, dataset_id)
    licence = _licence(info)
    detail = {
        "id": dataset_id,
        "renamed_from": asked if dataset_id != asked else None,
        "url": page_url(dataset_id),
        "revision": info.get("sha") if isinstance(info.get("sha"), str) else None,
        "licence": licence,
        "licence_note": None if licence else "The dataset's card states no licence.",
        "card": _card_paragraphs(info),
        "downloads": _number(info.get("downloads")),
        "likes": _number(info.get("likes")),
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
    try:
        splits = _splits(dataset_id, script)
        config = _check_choice(dataset_id, splits, config, split)
        configs = _viewer_info(dataset_id, script)
        files, partial = _parquet_listing(dataset_id, script)
    except LabError as error:
        if error.code != "hub_no_parquet":
            raise
        return {**detail, "reason": error.message}
    if not files:
        return {**detail, "reason": _no_conversion(dataset_id, script)}
    for name, entry in configs.items():
        detail["configs"].append({
            "name": name,
            "splits": [_split_detail(split_name, numbers, [file for file in files if file.get("config") == name and file.get("split") == split_name])
                       for split_name, numbers in entry["splits"].items()],
            "columns": _columns(entry["features"]),
        })  # fmt: skip
    detail.update(usable=True, reason=None, partial=partial)
    chosen = _choose(detail["configs"], config, split)
    detail["preview"] = _preview(dataset_id, *chosen)
    return detail


def _split_detail(name: str, numbers: object, files: list[dict]) -> dict:
    """One split as the detail shows it: whether it can be taken, why not if not, and
    what it may fetch. `needs_confirmation`: its files come to more than 50 MB, so taking
    it needs `confirmed_bytes`, the most the person lets it fetch (as does a source
    asking for more than 50 MB of text, `max_bytes`, from any split): files are fetched a
    file at a time until the text limit is reached, so `download_bytes_at_most`, all of
    them, is the most it could ever fetch, and less is usually enough.
    `needs_download`: some file is over 50 MB and comes through the download manager."""
    numbers = numbers if isinstance(numbers, dict) else {}
    sizes = [file["size"] for file in files]
    large = [size for size in sizes if size > FILE_LIMIT]
    cap = max_dataset_bytes()
    fetchable = bool(sizes) and sizes[0] <= cap
    if not sizes:
        reason = "No Parquet files."
    elif not fetchable:
        reason = f"Its first Parquet file is {sizes[0] / 1_000_000:,.0f} MB, more than the {cap / 1_000_000:,.0f} MB a dataset may take."
    else:
        reason = None
    return {
        "name": name,
        "rows": _number(numbers.get("num_examples")),
        "bytes": _number(numbers.get("num_bytes")),
        "parquet_files": len(sizes),
        "parquet_bytes": sum(sizes),
        "first_file_bytes": sizes[0] if sizes else None,
        "largest_file_bytes": max(sizes) if sizes else None,
        "cap_bytes": cap,
        "fetchable": fetchable,
        "needs_download": bool(large),
        "needs_confirmation": sum(sizes) > FILE_LIMIT,
        "download_bytes_at_most": sum(sizes),
        "reason": reason,
    }


def _choose(configs: list[dict], config: str, split: str | None) -> tuple[str, str, list[dict]]:
    """The split to preview (`split`, or the configuration's first) and the columns of
    `config`, the configuration `_check_choice` chose."""
    by_name = {entry["name"]: entry for entry in configs}
    if config not in by_name:
        raise _not_found("configuration", config, "The dataset", list(by_name))
    entry = by_name[config]
    names = [item["name"] for item in entry["splits"]]
    if split is not None and split not in names:
        raise _not_found("split", split, f"The configuration {entry['name']}", names)
    if not names:
        raise LabError("hub_split_not_found", f"The configuration {entry['name']} has no splits.", status=404)
    return entry["name"], split if split is not None else names[0], entry["columns"]


def _preview(dataset_id: str, config: str, split: str, columns: list[dict]) -> dict:
    """The first rows of a split as the viewer gives them, text columns only, each read
    by its rule (the text a dataset would take), cells cut at `PREVIEW_CHARS`. A preview
    the viewer cannot give says why instead."""
    text = [(column["name"], column["rule"]) for column in columns if column["text"]]
    preview = {"config": config, "split": split, "columns": [name for name, _ in text], "rows": [], "reason": None}
    answer = _get(_viewer("first-rows", dataset=dataset_id, config=config, split=split))
    rows = answer.value.get("rows") if answer.status == 200 and isinstance(answer.value, dict) else None
    if not isinstance(rows, list):
        said = f" It said: {answer.said}" if answer.said else ""
        if _is_busy(answer.status):
            return {**preview, "reason": f"The Hub is busy or limiting requests, so it gave no preview; try again in a minute.{said}"}
        return {**preview, "reason": f"The Hub gave no preview of this split (it answered {answer.status}).{said}"}
    for item in rows[:PREVIEW_ROWS]:
        row = item.get("row") if isinstance(item, dict) else None
        if isinstance(row, dict):
            preview["rows"].append({name: flatten(row.get(name), rule)[:PREVIEW_CHARS] for name, rule in text})
    return preview


# ---------------------------------------------------------------- fetching one split's text

FILE_LIMIT = fe.MAX_BYTES  # the largest Parquet file `fetch_file` brings in; a larger one is downloaded


def _too_large(size: int, which: str | None = None) -> str:
    subject = f"Its {which} Parquet file" if which else "This Parquet file"
    return f"{subject} is {size / 1_000_000:.0f} MB, more than the {FILE_LIMIT // 1_000_000} MB the lab fetches in one go."


def fetch_file(url: str, dest: Path, size: int, on_progress=None, should_stop=None) -> None:
    """Fetch one Parquet file of `size` bytes (as the Hub's listing gives it) to `dest`.

    The defensive fetcher, holding the file in memory up to its 50 MB limit
    (`FILE_LIMIT`), so a larger file is refused (`hub_file_too_large`) before any of it
    is fetched: `gather` brings those in through a download instead.
    """
    if size > FILE_LIMIT:
        raise LabError(
            "hub_file_too_large",
            _too_large(size),
            "Confirm the split's size so that its large files are downloaded, or choose a smaller split.",
        )
    fetched = fe.fetch(url, on_progress=on_progress, should_stop=should_stop)
    if len(fetched.data) != size:
        raise LabError(
            "fetch_failed",
            f"Could not fetch {url}: {len(fetched.data):,} bytes arrived where the Hub listed {size:,}.",
            "Try again; the file may have changed on the Hub.",
        )
    dest.write_bytes(fetched.data)


def _chosen_columns(source, dataset_id: str, features: dict) -> list[tuple[str, Rule]]:
    chosen = []
    for name in source.chosen:
        if name not in features:
            raise LabError(
                "hub_column_not_found",
                f"{dataset_id} ({source.config}) has no column called {name!r}.",
                f"Its columns: {', '.join(list(features)[:10])}.",
            )
        rule, kind = describe_column(features[name])
        if rule is None:
            raise LabError(
                "hub_column_not_text",
                f"The column {name!r} of {dataset_id} is {kind}, so it cannot be read as training text.",
                "Choose a column of text.",
            )
        chosen.append((name, rule))
    return chosen


_LFS_OID = re.compile(r"[0-9a-f]{64}")


def _checksums(dataset_id: str, revision: str, config: str, split: str, should_stop=None) -> dict[str, str]:
    """The SHA-256 the Hub publishes for each Parquet file of the split at `revision`
    (its file tree's `lfs.oid`), keyed by the decoded URL path at this commit.
    An unavailable tree has no usable published digests."""
    path = "/".join(quote(part, safe="") for part in (config, split))
    answer = _get(f"{HUB_URL}/api/datasets/{_id_path(dataset_id)}/tree/{quote(revision, safe='')}/{path}", should_stop)
    if answer.status != 200 or not isinstance(answer.value, list):
        return {}
    found = {}
    prefix = f"{unquote(urlsplit(page_url(dataset_id)).path)}/resolve/{revision}/"
    for entry in answer.value:
        lfs = entry.get("lfs") if isinstance(entry, dict) else None
        name = entry.get("path") if isinstance(entry, dict) else None
        if isinstance(lfs, dict) and isinstance(name, str) and isinstance(lfs.get("oid"), str) and _LFS_OID.fullmatch(lfs["oid"]):
            found[prefix + name] = lfs["oid"]
    return found


def plan_split(dataset_id: str, config: str, split: str) -> dict:
    """The Parquet files of one split, to download from the Downloads page (lab-52o): each
    file's URL at the conversion's commit, its size and the SHA-256 the Hub publishes for
    it, with the dataset's licence. Asks the Hub only; downloads nothing. A gated dataset
    is refused before its files are listed, as `gather` refuses it."""
    asked = checked_id(dataset_id)
    config = _checked_name(config, "configuration")
    split = _checked_name(split, "split")
    info = dataset_info(asked)
    dataset_id = _canonical_id(info, asked)
    reason = _gated_reason(info)
    if reason is not None:
        raise LabError("hub_gated", f"{dataset_id} cannot be fetched. {reason}", f"See {page_url(dataset_id)}.", status=409)
    script = _has_loading_script(info, dataset_id)
    _check_choice(dataset_id, _splits(dataset_id, script), config, split)
    try:
        conversion: str | None = _conversion_revision(dataset_id)
    except LabError:
        conversion = None  # the files are then named by the branch, and their digests are not known
    listing, partial = _parquet_listing(dataset_id, script, config=config)
    files = [file for file in listing if file.get("config") == config and file.get("split") == split]
    if not files:
        raise LabError("hub_no_parquet", _no_conversion(dataset_id, script), "Choose another dataset.", status=409)
    for file in files:
        file["url"], file["commit"] = _at_revision(file["url"], dataset_id, conversion)
    checksums = _checksums(dataset_id, conversion, config, split) if conversion else {}
    planned = []
    for index, file in enumerate(files):
        path = unquote(urlsplit(file["url"]).path)
        planned.append({"url": file["url"], "file_name": safe_file_name(f"{dataset_id.replace('/', '-')}-{config}-{split}-{index:04d}.parquet", "hub"),
                        "bytes": file["size"], "sha256": checksums.get(path)})  # fmt: skip
    licence = _licence(info)
    return {
        "dataset_id": dataset_id, "renamed_from": asked if dataset_id != asked else None, "config": config, "split": split,
        "url": page_url(dataset_id), "revision": conversion, "licence": licence,
        "licence_note": None if licence else "The dataset's card states no licence.", "partial": partial,
        "files": planned, "total_bytes": sum(file["bytes"] for file in planned),
    }  # fmt: skip


def _download_needed(dataset_id: str, source, files: list[dict], confirmed: int | None = None) -> LabError:
    total = sum(file["size"] for file in files)
    if confirmed is not None:
        return LabError(
            "download_not_confirmed",
            f"{dataset_id} ({source.config}, {source.split}) was confirmed for at most {confirmed:,} bytes, less than "
            f"its first Parquet file, which is {files[0]['size']:,} bytes, so nothing of it can be taken.",
            f"Make the dataset again with confirmed_bytes of at least {files[0]['size']:,} ({total:,} would allow every file).",
            status=409,
        )
    return LabError(
        "download_not_confirmed",
        f"{dataset_id} ({source.config}, {source.split}) may fetch up to {total / 1_000_000:,.0f} MB "
        f"({len(files)} Parquet file{'s' if len(files) != 1 else ''}), taken a file at a time until the text limit is "
        f"reached, more than the {FILE_LIMIT // 1_000_000} MB the lab takes without asking.",
        f"Make the dataset again with confirmed_bytes: the most it may fetch (at least {files[0]['size']:,}, its first "
        f"file; {total:,} would allow every file).",
        status=409,
    )


CHANGED = object()  # `reuse` found the Downloads-page file, but its bytes no longer match


def _reuse_notes(reused: int, read: int, changed: int) -> list[str]:
    notes = []
    if reused and reused == read:
        notes.append(f"All {reused} Parquet files were read from Downloads, where they had already been downloaded and checked "
                     "against their size and SHA-256; none was fetched again." if reused > 1 else
                     "The Parquet file was read from Downloads, where it had already been downloaded and checked against "
                     "its size and SHA-256; it was not fetched again.")  # fmt: skip
    elif reused:
        notes.append(f"{reused} of the {read} Parquet files read came from Downloads, where they had already been downloaded "
                     "and checked against their size and SHA-256; the rest were fetched.")  # fmt: skip
    if changed == 1:
        notes.append("1 Parquet file in Downloads had changed or gone since its SHA-256 was checked, so it was fetched again.")
    elif changed:
        notes.append(f"{changed} Parquet files in Downloads had changed or gone since their SHA-256 was checked, "
                     "so they were fetched again.")  # fmt: skip
    return notes


def gather(
    source, kept: Path, number: int, should_stop, progress_for, decode, fetch=fetch_file, download=None, room=None, take=None, give=None, place_all=False,
    reuse=None,
) -> tuple[Path, dict, dict]:
    """Take a `HubSource`'s rows into `kept/<number>-<name>.jsonl`, one line of JSON per
    row; returns that file, a summary of where it came from (its provenance) and what it
    holds: {"rows" (rows taken), "chars" (their characters), "bytes" (their UTF-8 bytes
    with a blank line between rows, as `max_bytes` counts them)}. Each row becomes a
    document of its own when the dataset is read (`build_process.read_files`), held back
    whole or not at all (`records.RowSplit`).

    `progress_for(stage, label)` gives a `(done, total)` callback; `decode(entry)` runs
    `hub_rows.read_parquet` on one file (in the child process) and returns its result;
    `fetch` is `fetch_file` (a test may pass another). Files are fetched in order, each
    decoded before the next is fetched, and none is fetched once the text is full.

    A file over `FILE_LIMIT` comes through `download(url, size, sha256, label, key,
    file_name, keep_as) -> CompletedFile` (from `builds._downloader`) when the person confirmed the
    split's size; it is read where it is and removed once the dataset is ready.

    Before a file is fetched or downloaded, `reuse(url, size, sha256)` (from
    `builds._borrower`) may offer the same file the Downloads page already fetched and
    checked (lab-52o): only at the same address, which names the conversion's commit, the
    same size and the SHA-256 its plan named (and the Hub's own, when known here), with its
    bytes checked again. It is read where it is, stays in Downloads, and the note says so.

    A source that could take more than 50 MB by any route (its listed files come to more,
    or it asks for more than 50 MB of text) needs `source.confirmed_bytes`, the most it
    may fetch (`download_not_confirmed` without, or if not even the first file fits in it).
    Just before each file is fetched, its size is charged to that, to the dataset's cap
    (`take(bytes, what)`, given back with `give(bytes)` if it is not fetched after all) and
    to the free disk (`room(bytes, key, url, sha256)`). The taking stops at the
    text limit, or before a file that would pass the confirmed bytes or the cap (saying
    so in the note); it fails only if not even the first file can be taken.
    """
    info = dataset_info(source.id, should_stop)
    dataset_id = _canonical_id(info, source.id)
    reason = _gated_reason(info)
    if reason is not None:
        raise LabError("hub_gated", f"{dataset_id} cannot be fetched. {reason}", f"See {page_url(dataset_id)}.", status=409)
    script = _has_loading_script(info, dataset_id)
    _check_choice(dataset_id, _splits(dataset_id, script, should_stop), source.config, source.split)
    entry = _viewer_info(dataset_id, script, should_stop, config=source.config).get(source.config)
    if entry is None:
        raise _not_found("configuration", source.config, dataset_id)
    if source.split not in entry["splits"]:
        raise _not_found("split", source.split, dataset_id)
    numbers = entry["splits"][source.split]
    rows_total = _number(numbers.get("num_examples")) if isinstance(numbers, dict) else None
    columns = _chosen_columns(source, dataset_id, entry["features"])
    # The conversion's commit first, and the files fetched at it, so the commit recorded
    # is the one read. It is provenance only: if the Hub will not say, the files are
    # fetched by the branch's name and the dataset says the commit is not known.
    notes = []
    try:
        conversion: str | None = _conversion_revision(dataset_id, should_stop)
    except LabError as error:
        conversion = None
        notes.append(f"The commit of the Hub's Parquet conversion could not be found ({error.message.rstrip('.')}).")
    listing, partial = _parquet_listing(dataset_id, script, should_stop, config=source.config)
    files = [file for file in listing if file.get("config") == source.config and file.get("split") == source.split]
    if not files:
        raise LabError("hub_no_parquet", _no_conversion(dataset_id, script), "Choose another dataset.", status=409)
    for file in files:
        file["url"], file["commit"] = _at_revision(file["url"], dataset_id, conversion)
    large = [file for file in files if file["size"] > FILE_LIMIT]
    listed = sum(file["size"] for file in files)
    # The most that may be fetched: what the person confirmed, whenever they did (even for
    # a split that would not have needed it), else the listing.
    allowed = source.confirmed_bytes if isinstance(source.confirmed_bytes, int) else listed
    if listed > FILE_LIMIT or source.max_bytes > FILE_LIMIT:
        # More than 50 MB could be fetched: only with the person's word, which bounds it.
        if not isinstance(source.confirmed_bytes, int):
            raise _download_needed(dataset_id, source, files)
    if allowed < files[0]["size"]:
        raise _download_needed(dataset_id, source, files, confirmed=allowed)
    taken_bytes = 0
    downloading = download is not None and (place_all or (bool(large) and source.confirmed_bytes is not None))
    checksums: dict[str, str] = {}
    checksum_revision = None
    if downloading:
        # Read one immutable tree for a file that will use the download manager.
        # A digest applies only to the same commit and full path, including when
        # another conversion has kept the filename but replaced its contents.
        checksum_revision = next(
            (file["commit"] for file in files if file["commit"] and (place_all or file["size"] > FILE_LIMIT)),
            None,
        )
        if checksum_revision:
            checksums = _checksums(dataset_id, checksum_revision, source.config, source.split, should_stop)
    unchecked = 0

    name = safe_file_name(f"{source.id.replace('/', '-')}-{source.config}-{source.split}", "hub")
    # One line of JSON per row taken: the rows are documents of their own (`records.RowSplit`).
    text_path = resolve_inside(kept, f"{number}-{name}.jsonl")
    text_path.write_bytes(b"")
    written = rows = empty = taken_rows = row_chars = 0
    full = False
    stopped: str | None = None  # why the taking ended before the split did, other than the limit
    used = []
    used_commits: set[str | None] = set()
    reused = changed = 0  # files read from Downloads; files there whose bytes no longer matched
    for index, file in enumerate(files):
        if should_stop():
            raise fe.FetchStopped
        label = f"{dataset_id} {source.config}/{source.split}, file {index + 1} of {len(files)}"
        # Charged just before it is fetched: to what was confirmed, the dataset's cap and the disk.
        if taken_bytes + file["size"] > allowed:
            stopped = (f"Stopped before file {index + 1} of {len(files)}: it would pass the {allowed:,} bytes "
                       "confirmed for this source.")  # fmt: skip
            break
        if take is not None:
            try:
                take(file["size"], label)
            except LabError as error:
                if error.code != "dataset_too_large" or not written:
                    raise
                stopped = f"Stopped before file {index + 1} of {len(files)}: {error.message}"
                break
        key = f"{source.config}/{source.split}/{file.get('filename') or index}"
        downloaded = downloading and (place_all or file["size"] > FILE_LIMIT)
        published = None  # the SHA-256 the Hub publishes for this file at its commit, when read here
        if checksum_revision and file["commit"] == checksum_revision:
            published = checksums.get(unquote(urlsplit(file["url"]).path))
        sha256 = published if downloaded else None
        borrowed = reuse(file["url"], file["size"], published) if reuse is not None and file["commit"] else None
        refetched = borrowed is CHANGED  # counted in the note only once it has been fetched
        if refetched:
            borrowed = None
        if borrowed is not None:
            downloaded = False
        elif room is not None:
            try:
                room(file["size"], key, file["url"], sha256)
            except LabError:
                if give is not None:
                    give(file["size"])
                raise
        taken_bytes += file["size"]
        if borrowed is not None:
            # Read where it is, in Downloads: nothing is fetched, so no disk room was asked for.
            location = {"download": borrowed.completed, "size": borrowed.completed.size}
        elif downloaded:
            name = safe_file_name(f"{source.id.replace('/', '-')}-{source.config}-{source.split}-{file.get('filename') or index}", "hub.parquet")
            completed = download(file["url"], file["size"], sha256, label, key, name, None)
            location = {"download": completed, "size": completed.size}
        else:
            part = resolve_inside(kept, f".{number}-{index:04d}.parquet")
            location = {"file": str(part)}
            try:
                fetch(file["url"], part, file["size"], progress_for("download", label), should_stop)
            except LabError as error:
                # Not fetched after all: what it was charged is given back.
                if give is not None:
                    give(file["size"])
                taken_bytes -= file["size"]
                if isinstance(error, fe.ServerAnswered) and error.answered in (404, 410) and file["commit"]:
                    raise LabError(error.code, error.message,
                                   "Make the dataset again to read the current Parquet conversion and its file list.",
                                   status=error.status) from error
                if error.code != "hub_file_too_large" or not written:
                    raise
                stopped = f"Stopped before file {index + 1} of {len(files)}: {error.message} Confirm the split's size to download the rest."
                break
        try:
            result = decode({
                **location, "rows": str(text_path), "columns": [list(column) for column in columns],
                "join": ROW_SEPARATOR, "budget": source.max_bytes, "written": written, "label": label,
            })  # fmt: skip
        finally:
            if borrowed is not None:
                borrowed.release()  # it stays in Downloads
            elif not downloaded:
                part.unlink(missing_ok=True)  # the text taken is kept, not the Parquet file
        rows += result["rows"]
        empty += result["empty"]
        taken_rows += result["taken"]
        row_chars += result["chars"]
        written = result["written"]
        used_commits.add(file["commit"])
        if downloaded and sha256 is None:
            unchecked += 1
        if borrowed is not None:
            reused += 1
            used.append({"url": file["url"], "bytes": file["size"], "sha256": borrowed.sha256, "from_downloads": borrowed.download_id})
        else:
            changed += refetched
            used.append({"url": file["url"], "bytes": file["size"], **({"sha256": sha256} if sha256 else {}),
                         **({"downloaded": True} if downloaded else {})})  # fmt: skip
        progress_for("rows", f"{dataset_id} {source.config}/{source.split}")(rows, rows_total)
        if result["full"]:
            full = True
            break
    if written == 0:
        why = "the first row is larger than the limit set" if full else "the chosen columns are empty"
        raise LabError("hub_no_text", f"No text was taken from {dataset_id}: {why}.", "Raise the limit, or choose other columns.")
    complete = rows_total is not None and rows == rows_total
    of = f" of {rows_total:,}" if rows_total is not None else ""
    if full:
        notes.insert(0, f"Stopped at the limit of {source.max_bytes:,} bytes of text.")
    elif stopped is not None:
        notes.insert(0, stopped)
    elif partial and not complete:
        notes.insert(0, "The Hub converted only the start of this split to Parquet files.")
    notes.extend(_reuse_notes(reused, len(used), changed))
    if unchecked:
        files_taken = "file" if unchecked == 1 else "files"
        notes.append(f"The lab checked {unchecked} downloaded {files_taken} by size alone because no matching checksum was available.")
    common_commit = used_commits.pop() if len(used_commits) == 1 else None
    if common_commit is None:
        notes.append("The files read do not all name a single Parquet commit. Their addresses are recorded below.")
    note = " ".join(notes) or None
    summary = {
        "hub_id": dataset_id,
        "renamed_from": source.id if dataset_id != source.id else None,
        "revision": info.get("sha") if isinstance(info.get("sha"), str) else None,
        "parquet_revision": common_commit,
        "config": source.config,
        "split": source.split,
        "columns": [name for name, _ in columns],
        "rows": rows,
        "documents": taken_rows,
        "rows_total": rows_total,
        "empty_rows": empty,
        "complete": complete,
        "taken": f"all {rows:,} rows" if complete else f"first {rows:,} rows{of}",
        "note": note,
        "max_bytes": source.max_bytes,
        "bytes": written,
        "licence": _licence(info),
        "fetched_at": _now(),
        "url": page_url(dataset_id),
        "parquet_files": used,
    }
    return text_path, summary, {"rows": taken_rows, "chars": row_chars, "bytes": written}
