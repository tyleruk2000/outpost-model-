"""Read completed frozen retrieval measurements and explicitly rerun local tools."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Query, Request

from modellab import storage
from modellab.downloads.safefs import Folder
from modellab.embeddings.optional import MiniLMExportSession
from modellab.errors import LabError
from modellab.paths import REPOSITORY

router = APIRouter(prefix="/api/embeddings/development")
_ROOT = REPOSITORY
_EXAMPLE = _ROOT / "examples" / "embeddings" / "evaluate.py"
_PROFILE = _ROOT / "runtime" / "embeddings" / "offline.sb"
_FILE = "development-report.json"
_RECORDED = Path(__file__).with_name("development-example.json")
_RECORDED_DIGEST = "ffef507cc2503d4bae46b0a89d0ff2de64ab765cdfe78b9700e150e3bfbecc39"
_MAX_BYTES = 12 * 1024 * 1024
_SOURCE = "491722a2d32d66a705c12edffd07ccf956046ae69a230dece2777080605610ae"
_PROTOCOL = "2932b5c58db014b66c8f24a15ba28f5be91c834d21bafdd217e12a09cab00efd"
_OFFLINE = Path("/usr/bin/sandbox-exec")
# lab-539: the rerun's sandbox also refuses file writes outside the job's own folder
# (`confined_profile`). On since 26 December 2026, when the real rerun (core Python,
# MiniLM Python, node and the staged Outpost app) passed under it on the owner's Mac and
# gave the same ranks and metrics as unconfined. The only writes it refused were ones
# the tools do without: /dev/dtracehelper (every process), libomp's
# /private/tmp/__KMP_REGISTERED_LIB_<pid> marker (both Pythons), and Python's
# tempfile probes of /private/tmp and /private/var/tmp (the MiniLM Python, whose
# children start with no TMPDIR, evaluate.py _CHILD_ENV), which then uses the job
# folder, its working directory. Off, the rerun uses offline.sb: offline, writes anywhere.
_CONFINE_WRITES = True
# The whole rerun's time limit, for evaluate.py and every tool it starts (lab-edz). Measured
# on the owner's Mac, the real confined rerun through this route: 56 s on 26 December 2026;
# 265 s and 279 s on 28 December at load averages of 60 to 96 (another project's tests).
# The earlier 360 s left 1.3 times the slower of those; 600 s leaves just over twice. A
# rerun that finishes is not made to wait longer; only one that is stuck is found later.
_RERUN_SECONDS = 600
# evaluate.py's exit status for a refused Outpost stage (its STAGE_REFUSED), with one of
# these lines on stdout.
_STAGE_REFUSED = 3
_STAGE_WHY = {
    b"outpost-stage-changed": "The staged Outpost app's stage-receipt.json is not the receipt this version of the lab expects",
    b"outpost-stage-missing": "The staged Outpost app has no readable stage-receipt.json",
}
_STAGE_HINT = ("Stage the Outpost app again with examples/embeddings/stage_development.py outpost-app into a new "
               "folder, point comparison.json at it, then rerun. A stage made before 26 December 2026 is refused this way.")


def _profile_path(path: Path) -> str:
    """One path as a profile string literal, written as UTF-8, as the guarded native
    children write theirs (`gpt2_product/supervision.profile_string`): `json.dumps` with
    its default `\\uXXXX` would be read by the profile language as a plain `u`. Control
    characters and undecodable bytes are refused before any launch."""
    text = str(path)
    if any(unicodedata.category(character) in ("Cc", "Cs") for character in text):
        raise ValueError("Sandbox profile path contains a control character or undecodable byte")
    return json.dumps(text, ensure_ascii=False)


def confined_profile(job: Path) -> str:
    """The rerun's profile with file writes confined (lab-539): offline.sb's rules (all
    else allowed, no network), then no file writes except under `job`, resolved (macOS
    matches real paths, so /var is /private/var), and to /dev/null."""
    _profile_path(job)  # refused before anything is looked up
    root = Path(job).resolve(strict=True)
    return ("(version 1)\n(allow default)\n(deny network*)\n(deny file-write*)\n"
            f'(allow file-write* (subpath {_profile_path(root)}) (literal "/dev/null"))\n')


def _sandbox(job: Path) -> list[str]:
    """The sandbox-exec prefix for one rerun in `job`: the confined profile, given inline
    so nothing is read from disk after it is built, or offline.sb if `_CONFINE_WRITES`
    is turned off."""
    if _CONFINE_WRITES:
        return [str(_OFFLINE), "-p", confined_profile(job)]
    return [str(_OFFLINE), "-f", str(_PROFILE)]


def _local_config():
    raw = os.environ.get("MODELLAB_DEVELOPMENT_EVAL_CONFIG")
    if not raw or sys.platform != "darwin" or not _OFFLINE.is_file() or not _PROFILE.is_file():
        return None
    path = Path(raw)
    try:
        if not path.is_absolute() or not path.is_file() or path.stat().st_size > 8192:
            return None
        body = json.loads(path.read_bytes())
        fields = {"core_python", "node", "optional_python", "base", "tuned", "scratch_data", "scratch_run", "config"}
        if type(body) is not dict or body.keys() != fields or any(type(value) is not str for value in body.values()):
            return None
        if any(not Path(body[name]).is_absolute() or not Path(body[name]).is_file()
               for name in ("core_python", "node", "optional_python", "config")):
            return None
        if any(not Path(body[name]).is_absolute() or not Path(body[name]).is_dir()
               for name in ("base", "tuned", "scratch_data")):
            return None
    except (OSError, ValueError):
        return None
    return body


def _read(folder, name=_FILE):
    with folder.open(name, "rb") as reader:
        raw = reader.read(_MAX_BYTES + 1)
    if len(raw) > _MAX_BYTES:
        raise ValueError("The result is too large.")
    report = json.loads(raw)
    if (type(report["version"]) is not int or report["version"] != 1
            or report["sources_sha256"] != _SOURCE or report["protocol_sha256"] != _PROTOCOL):
        raise ValueError("The report used different evaluation inputs.")
    return raw, report


def _error():
    return LabError("development_evidence", "The saved development comparison could not be verified.",
                    "Rerun the comparison with the pinned local tools.", status=409)


def _saved(data):
    with ExitStack() as opened:
        try:
            held = opened.enter_context(Folder.at(data))
            exports = opened.enter_context(held.folder("minilm-exports"))
            root = opened.enter_context(exports.folder("retrieval-development"))
        except FileNotFoundError:
            return None
        except OSError:
            raise _error() from None
        try:
            with root.open("latest.json", "rb") as current:
                receipt = current.read(128)
        except FileNotFoundError:
            return None
        except OSError:
            raise _error() from None
        try:
            digest = json.loads(receipt)
            if type(digest) is not str or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid report receipt.")
            with root.folder(digest) as saved:
                raw, report = _read(saved)
            if sha256(raw).hexdigest() != digest:
                raise ValueError("Changed report bytes.")
            return digest, report
        except (OSError, KeyError, TypeError, ValueError):
            raise _error() from None


def _hybrid_changes(arms):
    earlier, later = (arms[name]["metrics"]["rows"] for name in ("shipping", "tuned"))
    changes = {"wins": 0, "ties": 0, "losses": 0}
    for before, after in zip(earlier, later, strict=True):
        left, right = (row["fixed"]["ndcg_at_5"] for row in (before, after))
        if before["id"] != after["id"] or (left is None) != (right is None):
            raise ValueError("The hybrid comparison has different eligible rows.")
        if left is not None:
            changes["wins" if right > left else "losses" if right < left else "ties"] += 1
    return [{"before": "shipping", "after": "tuned", "changes": {"ndcg_at_5": changes}}]


def _overview(report, revision, configured):
    encoder = report["encoder"]
    collections = {}
    for name, corpus in encoder["corpora"].items():
        collections[name] = {
            "questions": [{key: row[key] for key in ("id", "text")} for row in corpus["queries"]],
            "arms": {arm: {key: group["corpora"][name][key] for key in ("coverage", "metrics")}
                     for arm, group in encoder["arms"].items()},
            "comparisons": [{"before": row["before"], "after": row["after"], "changes": row["corpora"][name]}
                            for row in encoder["pairs"]],
        }
    hybrid = report["hybrid"]
    hybrid_arms = hybrid["arms"]
    collections["hybrid"] = {
        "questions": [{"id": row["id"], "text": row["query"]} for row in hybrid_arms["shipping"]["metrics"]["rows"]],
        "arms": {name: {"coverage": arm["metrics"]["coverage"], "metrics": arm["metrics"]["fixed"],
                        "pattern": arm["metrics"]["pattern"], "policy": arm["build"]["policy"],
                        "resources": {**{key: arm[key] for key in ("p50_ms", "p95_ms", "cold_original_ms", "warm_observations")},
                                      "index_bytes": arm["build"]["storage"]["database_bytes"],
                                      "model_bytes": arm["build"]["provider"]["artifact_bytes"],
                                      "build_ms": arm["build"]["build_ms"]}}
                 for name, arm in hybrid_arms.items()},
        "comparisons": _hybrid_changes(hybrid_arms),
    }
    return {"revision": revision, "configured": configured, "collections": collections, "index": hybrid["index"]}


@router.get("")
def development(request: Request) -> dict:
    """Return small summaries and question labels without starting a model or search."""
    configured = _local_config() is not None
    saved = _saved(request.app.state.data_dir)
    if saved is None:
        return {"revision": None, "configured": configured, "collections": {}}
    revision, report = saved
    try:
        return _overview(report, revision, configured)
    except (KeyError, TypeError, ValueError):
        raise _error() from None


def _recorded():
    try:
        with Folder.anchored(_RECORDED.parent) as fixtures:
            raw, evidence = _read(fixtures, _RECORDED.name)
        if sha256(raw).hexdigest() != _RECORDED_DIGEST:
            raise ValueError("The recorded example changed.")
        return _RECORDED_DIGEST, evidence
    except (OSError, KeyError, ValueError, TypeError):
        raise _error() from None


@router.get("/example")
def recorded_example() -> dict:
    """Read the published public observation without acquiring the local model slot."""
    revision, evidence = _recorded()
    return {**_overview(evidence, revision, False), "recorded_on": "2026-12-26"}


def _passage(hit):
    first = next(iter(hit["passages"]), None)
    if first is None:
        return None
    return {key: first[key] for key in ("chunkId", "heading", "segments")}


def _detail(name, query_id, report):
    if name == "hybrid":
        arms = {}
        for name, arm in report["hybrid"]["arms"].items():
            for row, trace in zip(arm["metrics"]["rows"], arm["traces"], strict=True):
                if row["id"] == query_id:
                    results = trace["scored"]["body"]["results"]
                    ranking = [dict(rank, text=hit["title"], sources=hit["sources"], score=hit["score"],
                                    why=hit.get("why"), passage=_passage(hit))
                               for rank, hit in zip(row["ranking"], results, strict=True)]
                    arms[name] = {"ranking": ranking, "judged_count": row["judged_entities"],
                                  "original": trace["original"]["query"], "scored": trace["scored"]["query"],
                                  "followed": trace["followed"], "metrics": row["fixed"]}
                    break
        return arms
    encoder = report["encoder"]
    corpus = encoder["corpora"][name]
    texts = {row["id"]: row["text"] for row in corpus["passages"]}
    return {
        arm: {"ranking": [dict(rank, text=texts[rank["id"]]) for rank in row["ranking"]],
              "judged_count": row["judged_count"], "candidate_count": row["candidate_count"],
              "vector_width": group["provenance"]["width"],
              "metrics": {key: row[key] for key in ("ndcg_at_5", "success_at_3", "recall_at_5", "no_answer_false_positive")}}
        for arm, group in encoder["arms"].items() for row in group["corpora"][name]["queries"]
        if row["query_id"] == query_id
    }


@router.get("/question")
def question(request: Request, corpus: Literal["outpost", "authored", "hybrid"],
             query_id: Annotated[str, Query(min_length=1, max_length=96)],
             revision: Annotated[str, Query(pattern=r"^[a-f0-9]{64}$")], recorded: bool = False) -> dict:
    """Open per-arm saved ranks for one question in the chosen exact report revision."""
    saved = _recorded() if recorded and revision == _RECORDED_DIGEST else (
        _saved(request.app.state.data_dir) if not recorded else None)
    if saved is None or saved[0] != revision:
        raise LabError("development_revision", "The selected comparison changed.", "Open the latest report.", status=409)
    try:
        arms = _detail(corpus, query_id, saved[1])
    except (KeyError, TypeError, ValueError):
        raise _error() from None
    if not arms:
        raise LabError("development_question", "This question is unavailable in the saved report.", status=404)
    return {"revision": revision, "arms": arms}


def _run_rerun(session, command) -> bytes:
    """Run evaluate.py and say what ended it in the rerun's own terms. The session's general
    MiniLM messages point at a checkpoint; the rerun has none. Whatever ends it, its job
    folder, with all it wrote, is removed when the session closes, and the comparison saved
    before (latest.json) is left as it was."""
    try:
        return session.run_command(command, timeout=_RERUN_SECONDS, allowed=(0, _STAGE_REFUSED))
    except LabError as error:
        if error.code == "minilm_timeout":
            raise LabError("development_time_limit",
                           f"Stopped: the rerun reached its {_RERUN_SECONDS // 60}-minute time limit before it finished.",
                           "Nothing from this attempt was kept, so the next rerun starts from the beginning. "
                           "A comparison saved before is unchanged. Try again when the Mac is less busy.",
                           status=503) from None
        if error.code in ("minilm_worker", "minilm_protocol"):  # a failed exit; an oversized or replaced reply
            raise LabError("development_failed",
                           "The rerun stopped with an error before it finished, so no comparison was saved.",
                           "Nothing from this attempt was kept. To see the error, run examples/embeddings/evaluate.py "
                           "by hand with the same paths, as examples/embeddings/README.md describes.",
                           status=503) from None
        raise


@router.post("/rerun")
def rerun(request: Request) -> dict:
    """Remeasure the configured public fixtures with bounded child and reset ownership."""
    paths = _local_config()
    if paths is None:
        raise LabError("development_setup", "The pinned local comparison tools are unavailable.",
                       "Use the development evaluation instructions to configure them.", status=503)
    # The whole rerun runs inside one sandbox-exec with runtime/embeddings/offline.sb,
    # which denies all network access: the configured core Python running this
    # repository's examples/embeddings/evaluate.py, and every tool it starts (the
    # optional Python that loads outside model files and the node that runs Outpost's
    # code), because a child inherits its parent's sandbox. macOS refuses to nest
    # sandbox-exec (sandbox_apply: Operation not permitted), so evaluate.py checks
    # sandbox_check and starts its tools directly when it is already offline; run by
    # hand, it wraps each tool itself with offline.sb, which does not restrict file
    # writes. Started here, the sandbox is `confined_profile` (`_CONFINE_WRITES`): the
    # same network denial, and no file writes outside this job's folder.
    # tests/test_development_embedding_routes.py pins both halves and measures the nesting.
    data = Path(request.app.state.data_dir)
    with MiniLMExportSession(data, "retrieval-development") as session:
        output = session.root / "receipt"
        command = [*_sandbox(session.root), paths["core_python"], str(_EXAMPLE), "--output", str(output)]
        for name in ("config", "node", "optional_python", "base", "tuned", "scratch_data", "scratch_run"):
            command.extend(["--" + name.replace("_", "-"), paths[name]])
        said = _run_rerun(session, command)
        if (why := _STAGE_WHY.get(said.strip())) is not None:
            raise LabError("development_stage", why + ", so the rerun measured nothing "
                           "and saved nothing.", _STAGE_HINT, status=409)
        try:
            with Folder.anchored(output) as staged:
                raw, report = _read(staged)
            digest = sha256(raw).hexdigest()
            overview = _overview(report, digest, True)
            publication = session.root / "publication"
            publication.mkdir(mode=0o700)
            with Folder.anchored(publication) as target:
                target.write(_FILE, raw, durable=True, strict=True)
            with storage.transfer_lock, Folder.at(data) as held, held.folder("minilm-exports", create=True) as exports, \
                    exports.folder("retrieval-development", create=True) as root, Folder.anchored(session.root) as source:
                session.check_live()
                source.rename_exclusive("publication", root, digest)
                root.fsync(strict=True)
                root.write("latest.json", json.dumps(digest).encode(), durable=True, strict=True)
        except (OSError, KeyError, TypeError, ValueError):
            raise _error() from None
    return overview
