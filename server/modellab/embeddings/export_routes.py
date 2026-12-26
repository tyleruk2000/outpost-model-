"""Explicit, pinned MiniLM export and offline worker comparison for a saved step."""

from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import re
import sys

from fastapi import APIRouter, Request
from pydantic import Field

from modellab import storage
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.embeddings.corpus import canonical
from modellab.embeddings.minilm_routes import SavedSelection, SavedStep, _export_for_step, _hash_file, _selection
from modellab.embeddings.optional import MiniLMExportSession
from modellab.errors import LabError
from modellab.minilm_session_protocol import decode_object
from modellab.paths import REPOSITORY

router = APIRouter(prefix="/api/embeddings/minilm/onnx")
_REPO = REPOSITORY
_OPTIONAL = _REPO / "examples" / "embeddings" / "minilm"
_RUNTIME = _REPO / "runtime" / "embeddings"
_SANDBOX = Path("/usr/bin/sandbox-exec")
_CANDIDATE = re.compile(r"minilm-onnx-[a-f0-9]{64}")
_PROJECTION_SHA = "9a1de78fb1bd0faee0562ab9d315b404d5832a60064dbec3a0fc1b60712f904f"
_REPORT_BYTES = 1024 * 1024


class OnnxSelection(SavedSelection):
    """Use the exact opened checkpoint and choose an explicit weight-scale recipe."""

    per_channel: bool = Field(default=True, strict=True)
    reuse_only: bool = Field(default=False, strict=True)


def _config():
    paths = {name: Path(os.environ.get(variable, "")).expanduser() for name, variable in {
        "python": "MODELLAB_MINILM_EXPORT_PYTHON", "node": "MODELLAB_MINILM_EXPORT_NODE",
        "worker": "MODELLAB_MINILM_EXPORT_WORKER", "projection": "MODELLAB_MINILM_EXPORT_PROJECTION",
    }.items()}
    status = {name: path.is_absolute() and (path.is_dir() if name == "worker" else path.is_file())
              for name, path in paths.items()}
    status["offline_guard"] = sys.platform == "darwin" and _SANDBOX.is_file() and (_RUNTIME / "offline.sb").is_file()
    status["configured"] = all(status.values())
    return paths, status


@router.get("/setup")
def setup(request: Request) -> dict:
    """Report configured local prerequisites without launching or installing software."""
    return _config()[1]


def _unavailable():
    return LabError("minilm_export_runtime", "The separate ONNX and pinned worker tools are unavailable.",
                    "Use the local export setup instructions, then check the selected save again.", status=503)


def _corrupt():
    return LabError("minilm_export_artifact", "The saved ONNX graph or comparison evidence could not be verified.",
                    "Verify the exact export and its local files.", status=409)


def _json(folder, name, maximum=_REPORT_BYTES):
    file = CompletedFile.capture(folder, name)
    if not 0 < file.size <= maximum:
        raise _corrupt()
    with file.open() as source:
        raw = source.read(maximum + 1)
    file.check(folder.lstat(name))
    if len(raw) != file.size:
        raise _corrupt()
    return decode_object(raw), hashlib.sha256(raw).hexdigest()


def _check_published(folder, run_id, step, revision, per_channel):
    report, _ = _json(folder, "report.json")
    if ((report["run_id"], report["step"], report["revision"], report["per_channel"]) != (run_id, step, revision, per_channel)
            or not _CANDIDATE.fullmatch(report["id"])):
        raise _corrupt()
    with folder.folder("graphs") as graphs, graphs.folder(report["id"]) as candidate:
        manifest, digest = _json(candidate, "candidate.json", 64 * 1024)
        if digest != report["candidate_sha256"] or manifest["parent"]["checkpoint_sha256"] != revision:
            raise _corrupt()
        for filename, spec in {**manifest["files"], **{graph["path"]: graph for graph in manifest["graphs"].values()}}.items():
            if _hash_file(candidate, filename, spec["size"]) != spec["sha256"]:
                raise _corrupt()
    with folder.folder("evidence") as evidence:
        for name, spec in report["evidence"].items():
            if not 0 < spec["size"] <= 16 * 1024**2 or _hash_file(evidence, name, spec["size"]) != spec["sha256"]:
                raise _corrupt()
    rederived = _summary(folder, report["id"], run_id, step, revision, per_channel)
    if canonical(report) != canonical(rederived):
        raise _corrupt()
    return rederived


def _summary(folder, expected_id, run_id, step, revision, per_channel):
    with folder.folder("graphs") as graphs, graphs.folder(expected_id) as candidate:
        manifest, identity = _json(candidate, "candidate.json", 64 * 1024)
        checks, checks_sha = _json(candidate, "native-checks.json", 64 * 1024)
        if (manifest["files"]["native-checks.json"]["sha256"] != checks_sha
                or manifest["id"] != expected_id or manifest["parent"]["checkpoint_sha256"] != revision
                or manifest["quantisation"]["per_channel"] is not per_channel):
            raise _corrupt()
    with folder.folder("evidence") as evidence:
        workers, workers_sha = _json(evidence, "worker-comparison.json")
        float_comparison, torch_sha = _json(evidence, "pytorch-fp32-comparison.json")
        if (workers["candidate_id"] != expected_id or float_comparison["candidate_id"] != expected_id
                or float_comparison["worker_comparison_sha256"] != workers_sha or len(workers["precision"]) != 47
                or len(float_comparison["rows"]) != 47 or len(workers["diagnostic"]) != 141):
            raise _corrupt()
        q8_diags, _ = _json(evidence, "q8-diagnostic.json", 4 * 1024**2)
        encoded = {item["path"]: {"size": item["bytes"], "sha256": item["sha256"]}
                   for pair in workers["receipts"].values() for item in pair.values()}
        encoded.update({"worker-comparison.json": {"size": evidence.lstat("worker-comparison.json").st_size, "sha256": workers_sha},
                        "pytorch-fp32-comparison.json": {"size": evidence.lstat("pytorch-fp32-comparison.json").st_size, "sha256": torch_sha}})
        if encoded.keys() != {f"{arm}-{kind}.json" for arm in ("fp32", "q8", "shipped") for kind in ("worker", "diagnostic")} | {
            "worker-comparison.json", "pytorch-fp32-comparison.json"
        }:
            raise _corrupt()
    example = next(row for row in q8_diags["measured"] if row["id"] == "different-stretches")
    ranking = workers["ranking"]
    example_id = next(row["id"] for row in ranking["rows"]["fp32"] if row["grade"] in (2, 3))
    arms = {**ranking["rows"], "pytorch": float_comparison["ranking"]}
    return {"id": expected_id, "run_id": run_id, "step": step, "revision": revision, "per_channel": per_channel,
            "candidate_sha256": identity, "bytes": workers["bytes"], "quantised_matmuls": manifest["graphs"]["q8"]["q8_matmul_count"],
            "initializers": checks["q8"]["initializers"],
            "passed": workers["passed"] is True and float_comparison["passed"] is True,
            "diagnostic_max_abs": max(row["max_abs"] for row in workers["diagnostic"]),
            "float_hidden_max_abs": max(row["token_state_max_abs"] or 0 for row in float_comparison["rows"]),
            "q8_case_count": len(workers["precision"]), "q8_failures": sum(row["passed"] is not True for row in workers["precision"]),
            "q8_min_cosine": min(row["cosine"] for row in workers["precision"]),
            "q8_max_abs": max(row["max_abs"] for row in workers["precision"]),
            "tolerances": workers["tolerance"], "question": ranking["question"], "passage": ranking["passages"][example_id],
            "ranking_bundle_id": ranking["bundle_id"], "question_id": ranking["id"], "passage_id": example_id,
            "ranks": {name: next(row for row in rows if row["id"] == example_id) for name, rows in arms.items()},
            "reversals": len(ranking["float_to_q8"]["reversals"]), "overlap": ranking["float_to_q8"]["top_k_overlap"],
            "trace": {"id": example["id"], "coordinate": example["coordinate"],
                      "stretches": [{"shape": row["shape"], "weight": row["weight"], "mean": row["mean_coordinate"],
                                     "unit": row["unit_coordinate"]} for row in example["stretches"]],
                      "weighted_coordinate": example["weighted_coordinate"], "norm": example["combined_norm"],
                      "final_coordinate": example["final"][example["coordinate"]]},
            "evidence": encoded}


def _invoke(session, paths, tuned, publication, per_channel):
    graph_store = publication / "graphs"
    graph_store.mkdir(mode=0o700)
    evidence = publication / "evidence"
    prefix = [str(_SANDBOX), "-f", str(_RUNTIME / "offline.sb")]
    python = [*prefix, str(paths["python"]), "-I", "-B"]
    node = [*prefix, str(paths["node"])]
    lineage = ["--expected-lineage-sha256", tuned["lineage_sha256"]]
    model_dir = session.data_dir / tuned["folder"]
    raw = session.run_command([*python, str(_OPTIONAL / "export.py"), str(model_dir), str(graph_store), *lineage,
                               "--per-channel" if per_channel else "--no-per-channel"], timeout=180)
    created = Path(raw.decode("utf-8").strip())
    if created.parent != graph_store or not _CANDIDATE.fullmatch(created.name):
        raise _corrupt()
    session.run_command([*node, str(_RUNTIME / "worker-compare.mjs"), str(paths["worker"]),
                         str(paths["worker"] / "reference"), str(created), str(paths["projection"]), str(evidence)],
                        timeout=180, allowed=(0, 2))
    session.run_command([*python, str(_OPTIONAL / "export_compare.py"), str(model_dir), str(evidence), *lineage],
                        timeout=120, allowed=(0, 2))
    return created.name


@router.post("/runs/{run_id}/steps/{step}/compare")
def compare_onnx(request: Request, run_id: str, step: SavedStep, body: OnnxSelection) -> dict:
    """Build or reopen exact candidate files and the unchanged offline worker measurements."""
    _, run, _, _, receipt = _selection(request, run_id, step, body)
    if step == 0:
        raise LabError("minilm_no_update", "Choose a MiniLM checkpoint saved after an update.", status=409)
    data_dir = Path(request.app.state.data_dir)
    suffix = "channel" if body.per_channel else "tensor"
    folder_name = f"onnx-{run.id}-{step}-{receipt.sha256}-{suffix}"
    with ExitStack() as opened:
        try:
            data = opened.enter_context(Folder.at(data_dir))
            exports = opened.enter_context(data.folder("minilm-exports"))
            existing = opened.enter_context(exports.folder(folder_name))
        except FileNotFoundError:
            existing = None
        if existing is not None:
            try:
                report = _check_published(existing, run.id, step, receipt.sha256, body.per_channel)
            except (OSError, KeyError, TypeError, ValueError):
                raise _corrupt() from None
            return {**report, "folder": "minilm-exports/" + folder_name}
    if body.reuse_only:
        raise LabError("minilm_export_missing", "This recipe has no saved comparison for the selected update.",
                       "Check the export after configuring the local tools.", status=404)
    paths, available = _config()
    if not available["configured"]:
        raise _unavailable()
    try:
        with Folder.anchored(paths["projection"].parent) as source:
            checked = CompletedFile.capture(source, paths["projection"].name)
            if checked.size > 16 * 1024**2 or checked.sha256(1024**2, lambda _: None) != _PROJECTION_SHA:
                raise _unavailable()
    except OSError:
        raise _unavailable() from None
    tuned = _export_for_step(request, run.id, step, body, reuse=True)
    try:
        with MiniLMExportSession(data_dir, run.id) as session:
            publication = session.root / "publication"
            publication.mkdir(mode=0o700)
            candidate_id = _invoke(session, paths, tuned, publication, body.per_channel)
            with Folder.anchored(publication) as staged:
                report = _summary(staged, candidate_id, run.id, step, receipt.sha256, body.per_channel)
                staged.write("report.json", canonical(report), durable=True, strict=True)
                _check_published(staged, run.id, step, receipt.sha256, body.per_channel)
                with storage.transfer_lock, Folder.at(data_dir) as data, data.folder("minilm-exports") as destination:
                    session.check_live()
                    _selection(request, run.id, step, body)
                    with Folder.anchored(session.root) as root:
                        root.rename_exclusive("publication", destination, folder_name)
                        with destination.folder(folder_name) as result:
                            if not os.path.samestat(staged.stat(), result.stat()):
                                raise _corrupt()
                    destination.fsync(strict=True)
    except (OSError, KeyError, TypeError, ValueError):
        raise _corrupt() from None
    return {**report, "folder": "minilm-exports/" + folder_name}
