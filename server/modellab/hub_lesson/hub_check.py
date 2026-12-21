"""Check the Hub now: ask huggingface.co whether the facts the lesson recorded still hold.

The only Hub request the lesson makes besides its downloads, and only when the person
presses the button (`POST /api/hub-lesson/check`, which also needs the lab's page header,
`hosts.require_page`). For each of the two models it sends two GETs to the Hub's public
API and nothing else: `/api/models/<repo>` (to read which revision `main` is now) and
`/api/models/<repo>/revision/<pinned>?blobs=true` (the pinned revision's tags and its
files' sizes and digests). No picture, phrase, token, cookie or account is sent: the
requests carry the fetcher's fixed headers only, whatever `HF_TOKEN` says.

Each request goes through the lab's checked fetcher (`datasets/fetch.py`: public
addresses only, each redirect checked, never https down to http), within 10 seconds and
with a reply of at most 1 MiB. The answer compares each recorded fact with what the Hub
says now. Nothing is changed by it: the lab stays on the revision it recorded, whatever
`main` is now. If the Hub cannot be reached at all the answer is `hub_unreachable` (503),
and the recorded facts still stand.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends

from modellab.datasets import fetch as fe
from modellab.errors import LabError
from modellab.hosts import require_page
from modellab.hub_lesson import catalogue
from modellab.hub_lesson.catalogue import ModelFacts

HUB_API = "https://huggingface.co/api/models"  # tests point it at a server on this machine
REPLY_LIMIT = 1024 * 1024  # the most of one reply that is read
SECONDS = 10.0  # each request: the first byte, and the whole reply, within this
TIME_RULES = fe.TimeRules(
    first_byte_seconds=SECONDS, min_bytes_per_second=1.0, speed_window_seconds=SECONDS, longest_seconds=SECONDS
)
_ACCEPT = {"Accept": "application/json"}

router = APIRouter()


def model_url(repository: str) -> str:
    return f"{HUB_API}/{repository}"


def revision_url(repository: str, revision: str) -> str:
    return f"{HUB_API}/{repository}/revision/{revision}?blobs=true"


class _Answered(Exception):
    """The Hub answered, but not with a 200 (a revision removed, say)."""

    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


def _unexpected(url: str, how: str) -> LabError:
    return LabError(
        "hub_unexpected",
        f"The Hugging Face Hub's answer to {url} {how}.",
        "Try again later; the Hub may be having trouble or may have changed. The recorded facts still stand.",
        status=502,
    )


def _get(url: str) -> dict[str, Any]:
    """One GET to the Hub's API through the checked fetcher: its JSON object.

    Raises `_Answered` for an answer other than 200, `LabError("fetch_failed")` (from the
    fetcher) when there is no answer at all, and `hub_unexpected` for a reply too large or
    not a JSON object."""
    with fe.open_stream(url, headers=_ACCEPT, rules=TIME_RULES) as stream:
        if stream.status != 200:
            raise _Answered(stream.status)
        received = bytearray()
        for chunk in stream.chunks():
            received += chunk
            if len(received) > REPLY_LIMIT:
                raise _unexpected(url, f"was larger than {REPLY_LIMIT:,} bytes")
    try:
        value = json.loads(bytes(received))
    except ValueError:
        raise _unexpected(url, "was not JSON") from None
    if not isinstance(value, dict):
        raise _unexpected(url, "was not a JSON object")
    return value


def _licence_tag(reply: dict[str, Any]) -> str | None:
    tags = reply.get("tags")
    if not isinstance(tags, list):
        return None
    found = [tag.removeprefix("license:") for tag in tags if isinstance(tag, str) and tag.startswith("license:")]
    return found[0] if len(found) == 1 else None


LONGEST_VALUE = 200  # characters of one value from the Hub passed on to the page
_REVISION = re.compile(r"[0-9a-f]{40}")


def _plain(value: Any) -> str | int | float | bool | None:
    """A value from the Hub's reply as the page may show it: short text, a number, true
    or false. Anything else (an object, a list, a long text) reads as not given."""
    if isinstance(value, (bool, int, float)) or (isinstance(value, str) and len(value) <= LONGEST_VALUE):
        return value
    return None


def _fact(name: str, recorded: Any, now: Any) -> dict[str, Any]:
    now = _plain(now)
    return {"name": name, "recorded": recorded, "now": now, "same": now == recorded and now is not None}


def compare(facts: ModelFacts, pinned: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Each recorded fact beside what the pinned revision's reply says now (None: the
    reply did not say, or there was no reply)."""
    reply = pinned or {}
    rows = [
        _fact("Revision", facts.revision, reply.get("sha")),
        _fact("Gated", facts.gated, reply.get("gated")),
        _fact("Licence tag", facts.licence_tag, _licence_tag(reply)),
        _fact("Task tag", facts.task_tag, reply.get("pipeline_tag")),
        _fact("Library", facts.library, reply.get("library_name")),
    ]
    siblings = reply.get("siblings") if isinstance(reply.get("siblings"), list) else []
    listed = {s.get("rfilename"): s for s in siblings if isinstance(s, dict)}
    for file in facts.files:
        sibling = listed.get(file.name, {})
        rows.append(_fact(f"{file.name} size", file.bytes, sibling.get("size")))
        if file.upstream_algorithm == "sha256":
            lfs = sibling.get("lfs") if isinstance(sibling.get("lfs"), dict) else {}
            rows.append(_fact(f"{file.name} SHA-256", file.upstream_digest, lfs.get("sha256")))
        else:
            rows.append(_fact(f"{file.name} git blob", file.upstream_digest, sibling.get("blobId")))
    if not facts.files:
        # A model the lab does not run: its weights file's size, as the page shows it.
        rows.append(_fact("model.safetensors size", facts.total_bytes, listed.get("model.safetensors", {}).get("size")))
    return rows


def check_model(facts: ModelFacts) -> dict[str, Any]:
    """One model: whether both replies came, each fact compared, and `main`'s revision now."""
    reachable = True
    try:
        main = _get(model_url(facts.repository))
    except _Answered:
        main, reachable = None, False
    try:
        pinned = _get(revision_url(facts.repository, facts.revision))
    except _Answered:
        pinned, reachable = None, False
    sha = main.get("sha") if main is not None else None
    main_revision = sha if isinstance(sha, str) and _REVISION.fullmatch(sha) else None
    return {"reachable": reachable, "facts": compare(facts, pinned), "main_revision": main_revision}


@router.post("/check", dependencies=[Depends(require_page)])
def check() -> dict[str, Any]:
    """Ask the Hub about both models now (four GETs, nothing sent but their names)."""
    pinned = catalogue.manifest()
    try:
        models = {repository: check_model(facts) for repository, facts in pinned.models.items()}
    except LabError as error:
        if error.code != "fetch_failed":
            raise
        raise LabError(
            "hub_unreachable",
            "The lab could not reach the Hugging Face Hub, so nothing was checked. "
            f"The facts recorded on {pinned.recorded_on} still stand.",
            "Check this computer's internet connection, then try again.",
            status=503,
        ) from None
    return {"checked_at": datetime.now(UTC).isoformat(timespec="seconds"), "models": models}

