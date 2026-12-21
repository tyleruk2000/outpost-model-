"""What the Hub lesson pinned, and the passive status the page opens with.

`manifest.json` records the facts read from the Hub and the transformers sources on
20 December 2026: CLIPSeg's revision and its 8 files with their sizes and SHA-256, SAM 3's
recorded facts (gated, not run), the two pinned code excerpts, the example picture with its
attribution, SAM 3's card headings and the tour of kinds of model. `load_manifest` reads it
strictly: an unknown or missing key, a malformed SHA-256 or a total that does not add up
is an error, so a mistaken edit fails the tests rather than reaching the page.

`GET /api/hub-lesson` (`routes.py`) sends `recorded()`, `local_tools()` and the state of
the files and the latest run. It reads no file's bytes, starts no process and connects to
nothing: whether the environment and `sandbox-exec` are there is a `stat`. The files'
state comes from `assets.files_state` (plan task 2), the latest run's from
`runs.latest_summary` (plan task 5).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

from modellab.config import REPO_ROOT
from modellab.errors import LabError

MANIFEST_PATH = Path(__file__).with_name("manifest.json")
CLIPSEG = "CIDAS/clipseg-rd64-refined"
SAM3 = "facebook/sam3"
SANDBOX_EXEC = Path("/usr/bin/sandbox-exec")
ENVIRONMENT_VARIABLE = "MODELLAB_HUB_MODELS_PYTHON"
DEFAULT_PYTHON = REPO_ROOT / "examples" / "hub_models" / ".venv" / "bin" / "python"

FilesState = Literal["absent", "downloading", "verifying", "ready", "failed", "changed"]
FileKind = Literal["model", "picture"]

_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_BLOB = re.compile(r"[0-9a-f]{40}")
_REVISION = re.compile(r"[0-9a-f]{40}")
_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


@dataclass(frozen=True)
class PinnedFile:
    name: str
    bytes: int
    sha256: str
    upstream_algorithm: Literal["sha256", "git"]
    upstream_digest: str


@dataclass(frozen=True)
class ModelFacts:
    repository: str
    revision: str
    licence: str
    licence_tag: str  # the Hub's `license:` tag, which Check the Hub now compares
    licence_url: str
    task_tag: str
    library: str
    gated: bool | str  # False, or the Hub's kind of gating ("manual", "auto")
    runs_in_lab: bool
    reason_not_run: str | None
    files: tuple[PinnedFile, ...]  # what the lab downloads; empty for a model it does not run
    total_bytes: int  # the files' sum; for a model not run, its weights file as recorded
    minimum_transformers: str


@dataclass(frozen=True)
class PinnedExcerpt:
    tag: str
    path: str
    first_line: int
    last_line: int
    bytes: int
    sha256: str
    local_path: str  # from the repository's root


@dataclass(frozen=True)
class PinnedPicture:
    url: str
    bytes: int
    sha256: str
    title: str
    author: str
    source_page: str
    licence: str
    licence_url: str


@dataclass(frozen=True)
class CardHeading:
    level: int  # the heading's level on the rendered card, 2 to 5
    text: str


@dataclass(frozen=True)
class TourModel:
    kind: str
    repository: str
    revision_prefix: str
    licence: str
    weights_bytes: int
    in_lab: bool


@dataclass(frozen=True)
class Manifest:
    models: dict[str, ModelFacts]
    examples: dict[str, PinnedExcerpt]
    picture: PinnedPicture
    sam3_card_headings: tuple[CardHeading, ...]
    sam3_card_recorded_on: str
    sam3_card_source_page: str
    tour: tuple[TourModel, ...]
    recorded_on: str


def _fields(record: Any, keys: set[str], where: str) -> dict[str, Any]:
    if not isinstance(record, dict) or set(record) != keys:
        found = sorted(record) if isinstance(record, dict) else type(record).__name__
        raise ValueError(f"{where}: expected the keys {sorted(keys)}, found {found}")
    return record


def _check(condition: bool, where: str, what: str) -> None:
    if not condition:
        raise ValueError(f"{where}: {what}")


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _text(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _date(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is not None


def _file(record: Any, where: str) -> PinnedFile:
    record = _fields(record, {"name", "bytes", "sha256", "upstream_algorithm", "upstream_digest"}, where)
    # Published as a file of that name in the lab's folder beside `receipt.json`.
    _check(isinstance(record["name"], str) and _FILE_NAME.fullmatch(record["name"]) is not None
           and record["name"] != "receipt.json", where, "a plain file name")
    _check(record["name"] != "pytorch_model.bin", where, "the lab loads safetensors only")
    _check(_count(record["bytes"]), where, "bytes must be a positive whole number")
    _check(isinstance(record["sha256"], str) and _SHA256.fullmatch(record["sha256"]) is not None,
           where, "sha256 must be 64 lower-case hex digits")
    algorithm, digest = record["upstream_algorithm"], record["upstream_digest"]
    _check(algorithm in ("sha256", "git"), where, "upstream_algorithm is sha256 or git")
    pattern = _SHA256 if algorithm == "sha256" else _GIT_BLOB
    _check(isinstance(digest, str) and pattern.fullmatch(digest) is not None, where, "a malformed upstream digest")
    _check(algorithm != "sha256" or digest == record["sha256"], where, "an LFS digest must equal the sha256")
    return PinnedFile(**record)


def _model(key: str, record: Any) -> ModelFacts:
    where = f"models[{key}]"
    record = _fields(record, {f for f in ModelFacts.__dataclass_fields__}, where)
    _check(record["repository"] == key, where, "the key is the repository")
    _check(isinstance(record["revision"], str) and _REVISION.fullmatch(record["revision"]) is not None,
           where, "a 40-digit revision")
    for name in ("licence", "licence_tag", "licence_url", "task_tag", "library", "minimum_transformers"):
        _check(_text(record[name]), where, f"{name} must be text")
    _check(record["gated"] is False or record["gated"] in ("manual", "auto"), where, "gated is false, manual or auto")
    _check(isinstance(record["runs_in_lab"], bool), where, "runs_in_lab is true or false")
    files = tuple(_file(f, f"{where}.files[{i}]") for i, f in enumerate(record["files"]))
    _check(len({f.name for f in files}) == len(files), where, "each file once")
    _check(_count(record["total_bytes"]), where, "total_bytes must be a positive whole number")
    if record["runs_in_lab"]:
        _check(record["reason_not_run"] is None, where, "a model the lab runs has no reason not to")
        _check(files != () and sum(f.bytes for f in files) == record["total_bytes"], where,
               "total_bytes must be the sum of the files")
    else:
        _check(_text(record["reason_not_run"]), where, "a model the lab does not run says why")
        _check(files == (), where, "nothing of a model the lab does not run is downloaded")
    return ModelFacts(**{**record, "files": files})


def _excerpt(key: str, record: Any) -> PinnedExcerpt:
    where = f"examples[{key}]"
    record = _fields(record, {f for f in PinnedExcerpt.__dataclass_fields__}, where)
    for name in ("tag", "path", "local_path"):
        _check(_text(record[name]), where, f"{name} must be text")
    _check(record["local_path"].startswith("examples/hub_models/pinned/"), where, "excerpts live in examples/hub_models/pinned/")
    _check(_count(record["first_line"]) and _count(record["last_line"]) and record["first_line"] <= record["last_line"],
           where, "a line range")
    _check(_count(record["bytes"]), where, "bytes must be a positive whole number")
    _check(isinstance(record["sha256"], str) and _SHA256.fullmatch(record["sha256"]) is not None,
           where, "sha256 must be 64 lower-case hex digits")
    return PinnedExcerpt(**record)


def _picture(record: Any) -> PinnedPicture:
    record = _fields(record, {f for f in PinnedPicture.__dataclass_fields__}, "picture")
    for name in ("url", "title", "author", "source_page", "licence", "licence_url"):
        _check(_text(record[name]), "picture", f"{name} must be text")
    _check(_count(record["bytes"]), "picture", "bytes must be a positive whole number")
    _check(isinstance(record["sha256"], str) and _SHA256.fullmatch(record["sha256"]) is not None,
           "picture", "sha256 must be 64 lower-case hex digits")
    return PinnedPicture(**record)


def _heading(index: int, record: Any) -> CardHeading:
    where = f"sam3_card.headings[{index}]"
    record = _fields(record, {"level", "text"}, where)
    _check(record["level"] in (2, 3, 4, 5) and _text(record["text"]), where, "a level from 2 to 5 and text")
    return CardHeading(**record)


def _tour(index: int, record: Any) -> TourModel:
    where = f"tour[{index}]"
    record = _fields(record, {f for f in TourModel.__dataclass_fields__}, where)
    for name in ("kind", "repository", "licence"):
        _check(_text(record[name]), where, f"{name} must be text")
    _check(isinstance(record["revision_prefix"], str) and re.fullmatch(r"[0-9a-f]{8}", record["revision_prefix"]) is not None,
           where, "an 8-digit revision prefix")
    _check(_count(record["weights_bytes"]) and isinstance(record["in_lab"], bool), where, "bytes and in_lab")
    return TourModel(**record)


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    """Read the manifest strictly; raise ValueError on anything it does not expect."""
    raw = _fields(json.loads(path.read_text(encoding="utf-8")),
                  {"recorded_on", "models", "examples", "picture", "sam3_card", "tour"}, "manifest")
    _check(_date(raw["recorded_on"]), "manifest", "recorded_on is a date")
    _check(isinstance(raw["models"], dict) and set(raw["models"]) == {CLIPSEG, SAM3}, "models", "CLIPSeg and SAM 3")
    _check(isinstance(raw["examples"], dict) and set(raw["examples"]) == {CLIPSEG, SAM3}, "examples",
           "one excerpt for each model")
    card = _fields(raw["sam3_card"], {"recorded_on", "source_page", "headings"}, "sam3_card")
    _check(_date(card["recorded_on"]) and _text(card["source_page"]) and isinstance(card["headings"], list)
           and card["headings"] != [], "sam3_card", "a date, a page and headings")
    _check(isinstance(raw["tour"], list) and raw["tour"] != [], "tour", "a list of models")
    return Manifest(
        models={key: _model(key, record) for key, record in raw["models"].items()},
        examples={key: _excerpt(key, record) for key, record in raw["examples"].items()},
        picture=_picture(raw["picture"]),
        sam3_card_headings=tuple(_heading(i, h) for i, h in enumerate(card["headings"])),
        sam3_card_recorded_on=card["recorded_on"],
        sam3_card_source_page=card["source_page"],
        tour=tuple(_tour(i, t) for i, t in enumerate(raw["tour"])),
        recorded_on=raw["recorded_on"],
    )


@cache
def manifest() -> Manifest:
    """The pinned manifest, read once."""
    return load_manifest()


def hub_models_python() -> Path:
    """The optional environment's Python: `MODELLAB_HUB_MODELS_PYTHON`, else the example's .venv."""
    return Path(os.environ.get(ENVIRONMENT_VARIABLE, str(DEFAULT_PYTHON))).expanduser()


def relative_python(python: Path) -> LabError:
    """A relative `MODELLAB_HUB_MODELS_PYTHON` is refused: the model process starts in its
    own job folder, where a relative path names nothing (it crashed there), and resolving it
    against wherever the lab happened to be started would be a guess."""
    return LabError("hub_environment_relative",
                    f"{ENVIRONMENT_VARIABLE} is set to {str(python)!r}, which is not a full path, so the lab "
                    "cannot tell which Python it means.",
                    f"Set {ENVIRONMENT_VARIABLE} to the environment's Python from / (for example the lab's folder "
                    "followed by /examples/hub_models/.venv/bin/python), or unset it, then restart the lab.",
                    status=409)


def recorded() -> dict[str, Any]:
    """The manifest's recorded facts as the status route sends them."""
    pinned = manifest()
    return {
        "recorded_on": pinned.recorded_on,
        "models": {key: asdict(facts) for key, facts in pinned.models.items()},
        "examples": {key: asdict(excerpt) for key, excerpt in pinned.examples.items()},
        "example_picture": asdict(pinned.picture),
        "sam3_card": {"recorded_on": pinned.sam3_card_recorded_on, "source_page": pinned.sam3_card_source_page,
                      "headings": [asdict(h) for h in pinned.sam3_card_headings]},
        "tour": [asdict(row) for row in pinned.tour],
    }


def local_tools() -> dict[str, Any]:
    """Whether the optional environment and `sandbox-exec` are on this computer: `stat` only."""
    python = hub_models_python()
    absolute = python.is_absolute()
    return {"environment": {"present": absolute and python.is_file(), "absolute": absolute, "python": str(python)},
            "sandbox": SANDBOX_EXEC.is_file()}
