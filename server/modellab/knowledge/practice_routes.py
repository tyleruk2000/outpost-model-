"""Explicit fixed practice operations and verified immutable saved evidence."""
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
import json
import re
from pathlib import Path
from time import monotonic
from uuid import uuid4

from fastapi import APIRouter, Request
from pydantic import Field

from modellab.downloads.safefs import Folder
from modellab.errors import LabError

from .generation_types import Strict
from .limits import EXPERIMENT_SECONDS
from .practice_answers import answer_preview, answer_trial
from .practice_lesson import INPUT_SHA, fixture_inputs, grades_for, search_case
from .types import Digest, EvidenceId, canonical_bytes, content_digest

_MAX_RECEIPT = 1024 * 1024
_EXAMPLE = Path(__file__).with_name("practice") / "example.json"
_EXAMPLE_SHA = "76141ac1d3ebc18971b31122f4fe55abfab7d9fbce0e812b93a8c1c0087504b1"


class PracticeCase(Strict):
    """Only a bounded identifier from the authored case inventory."""
    case_id: str = Field(min_length=1, max_length=32, pattern="^[a-z-]+$")


class PracticePreview(Strict):
    """Select an exact saved public search."""
    search_id: EvidenceId


class PracticeAnswer(PracticePreview):
    """Acknowledge the exact answer requests previously reviewed."""
    expected_prompt_digest: Digest


def _damaged():
    return LabError("practice_receipt_changed", "This saved practice evidence could not be verified.",
                    "Open the recorded example or run the fixed search again.", 409)


@contextmanager
def _store(data, *, create=False):
    with Folder.registered(data) as root, root.folder("knowledge_bases", create=create) as knowledge, \
            knowledge.folder("practice", create=create) as practice:
        yield practice


def _save(data, kind, evidence):
    payload = {"version": 1, "id": uuid4().hex, "kind": kind, "fixture_sha256": INPUT_SHA,
               "created_at": datetime.now(UTC).isoformat(), "evidence": evidence}
    saved = {**payload, "digest": content_digest(payload)}
    raw = canonical_bytes(saved)
    if len(raw) > _MAX_RECEIPT:
        raise _damaged()
    try:
        with _store(data, create=True) as folder:
            folder.write(payload["id"] + ".json", raw, durable=True, strict=True)
    except OSError:
        raise _damaged() from None
    return saved


def _read(data, identifier, kind=None):
    try:
        with _store(data) as folder, folder.open(identifier + ".json", "rb") as stream:
            raw = stream.read(_MAX_RECEIPT + 1)
        if len(raw) > _MAX_RECEIPT:
            raise _damaged()
        record = json.loads(raw)
        digest = record.pop("digest")
        if (record["id"] != identifier or type(record["version"]) is not int or record["version"] != 1
                or record["fixture_sha256"] != INPUT_SHA or record["kind"] not in {"search", "answers"}
                or (kind is not None and kind != record["kind"]) or content_digest(record) != digest):
            raise _damaged()
        return {**record, "digest": digest}
    except FileNotFoundError:
        raise LabError("practice_receipt_missing", "The saved practice attempt is unavailable.", status=404) from None
    except (OSError, ValueError, TypeError, KeyError):
        raise _damaged() from None


def _bounded(check_stop):
    deadline = monotonic() + EXPERIMENT_SECONDS

    def check():
        check_stop()
        if monotonic() >= deadline:
            raise LabError("practice_deadline", "The local practice reached its time limit.", status=503)

    return check


def practice_cases():
    """List the public questions without starting a search or model."""
    source = fixture_inputs()
    return {"fixture_id": source["fixture_id"], "input_sha256": INPUT_SHA, "cases": source["cases"]}


def practice_example():
    """Open the exact recorded public model observation on explicit request."""
    try:
        with _EXAMPLE.open("rb") as file:
            raw = file.read(_MAX_RECEIPT + 1)
        if len(raw) > _MAX_RECEIPT or sha256(raw).hexdigest() != _EXAMPLE_SHA:
            raise _damaged()
        return json.loads(raw)
    except FileNotFoundError:
        raise LabError("practice_example_unavailable", "A verified recorded example is unavailable.", status=404) from None
    except (OSError, ValueError):
        raise _damaged() from None


def practice_saved(identifier: EvidenceId, request: Request):
    """Reopen a saved lesson attempt without model calls."""
    return _read(request.app.state.knowledge.data_dir, identifier)


_ATTEMPT = re.compile(r"[0-9a-f]{32}")


def saved_attempts(data) -> list[dict]:
    """Every saved practice attempt, newest first: its id, kind, question, time and size.
    A file that cannot be verified is still listed (as damaged), so it can be deleted."""
    found = []
    try:
        with _store(data) as folder:
            names = [name for name in folder.names() if name.endswith(".json") and _ATTEMPT.fullmatch(name[:-5])]
            sizes = {name: folder.size(name) for name in names}
    except FileNotFoundError:
        return []
    for name in names:
        identifier = name[:-5]
        row = {"id": identifier, "kind": None, "case_id": None, "question": None, "created_at": None,
               "bytes": sizes[name], "damaged": False}
        try:
            record = _read(data, identifier)
            case = record["evidence"]["search"]["case"]
            row.update(kind=record["kind"], case_id=case["id"], question=case["question"], created_at=record["created_at"])
        except (LabError, KeyError, TypeError):
            row["damaged"] = True
        found.append(row)
    return sorted(found, key=lambda row: (row["created_at"] or "", row["id"]), reverse=True)


def practice_list(request: Request):
    """List the saved practice attempts without opening a model."""
    return saved_attempts(request.app.state.knowledge.data_dir)


def practice_search(body: PracticeCase, request: Request):
    """Run and save exact ranks for one chosen authored question."""
    service = request.app.state.knowledge

    def work(check_stop):
        check = _bounded(check_stop)
        found = search_case(service.data_dir, body.case_id, check_stop=check)
        checked = {"search": found, "grades": grades_for(found)}
        check()
        return _save(service.data_dir, "search", checked)

    return service.inspect(work)


def practice_preview(body: PracticePreview, request: Request):
    """Bind the reviewed model identity, case and actual ordered passage inputs."""
    service = request.app.state.knowledge

    def work(check_stop):
        record = _read(service.data_dir, body.search_id, "search")
        return answer_preview(record["evidence"]["search"], request.app.state.knowledge_ollama,
                              check_stop=_bounded(check_stop))

    return service.inspect(work)


def practice_answer(body: PracticeAnswer, request: Request):
    """Generate the exact public requests, then atomically publish their observations."""
    service = request.app.state.knowledge

    def work(check_stop):
        record = _read(service.data_dir, body.search_id, "search")
        observation = answer_trial(record["evidence"]["search"], request.app.state.knowledge_ollama,
                                   body.expected_prompt_digest, check_stop=_bounded(check_stop))
        return _save(service.data_dir, "answers", {**record["evidence"], "answers": observation})

    return service.inspect(work)


def add_practice_routes(router: APIRouter):
    """Register the fixed lesson ahead of the general evidence routes."""
    for leaf, handler, method in (
        ("", practice_cases, "GET"), ("/example", practice_example, "GET"), ("/saved", practice_list, "GET"),
        ("/saved/{identifier}", practice_saved, "GET"), ("/search", practice_search, "POST"),
        ("/preview", practice_preview, "POST"), ("/answer", practice_answer, "POST"),
    ):
        router.add_api_route("/practice" + leaf, handler, methods=[method])
