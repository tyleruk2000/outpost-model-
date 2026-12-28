"""Explicit, local-only reset, guarded against requests and background writers.

The allowlist is deliberately not a recursive deletion of the configured data root.
No recorded source, download destination or archive path is used as a delete target.
Prepared symlinks are not followed; as with storage, a hostile local process racing
filesystem changes is outside the lab's threat model.
"""
import hashlib
import os
import secrets
import stat
import threading
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from modellab.downloads.safefs import Folder
from modellab.errors import LabError
from modellab.hosts import refuse
from modellab.settings import read_settings

router = APIRouter()
PHRASE = "DELETE MODEL LAB DATA"
COLLECTIONS = {
    "captures": "Recorder sessions, questions, supplied passages and raw model replies",
    "recorder": "Recorder ownership and image preparation records",
    "outpost_chat": "Frozen Outpost case sets, model comparisons and their exact requests and replies",
    "agents": "Agents lab runs: every model request and reply, tool request, verdict and result, durable runs' journals and notes files, browser runs' saved shop state, the state folders of agents that sleep (conversation, memory, timers, mailbox, noticeboard, turns and wakes), the gateway's settings, request log, kept request and reply bytes, cache and experiments, and the safety lesson's experiments and single runs with their practice outboxes",
    "datasets": "Datasets, copied source text and encoded text",
    "tokenisers": "Tokenisers",
    "ngram": "Saved N-gram lab models and frozen tokenisers",
    "runs": "Runs, local checkpoints, snapshots and neuron indexes",
    "model_tree": "Model trees: base, fine-tune, adapter, merged, averaged and quantised copies of fine-tuned lab GPTs, and their measurements",
    "edge": "Speed, size and quality benches: each variant's file, its measurements, and any bench a stopped lab left unfinished",
    "inference": "Inside a reply measurements: each section's record (its settings, the prompt's token ids, every timing and reply) and any record a stopped lab left unfinished",
    "interventions": "Saved patching maps from Swap one activation: both prompts, every patched run's margin and share, the readings and the ablations",
    "evaluation": "Evaluation lesson: test sets with their cases, prompts and held-out look counts, the lab-wide count of looks at each held-out case, every run's plan and results, and the saved model replies",
    "distil": "Distillation lesson: synthetic sets (each plan, every request's hash and the teacher's replies, the labelling replies, the funnel, the kept lines and the datasets saved from them), the latest teacher check, and the students: their weights, the lines they were trained on, each read of the authored test split and their scores",
    "narrow": "Narrow-model lesson: each run's settings, weights, development scores, reads of the authored test and its counts",
    "experiments": "Saved experiment records",
    "embedding_corpora": "Embedding corpora, copied source text, questions and grades",
    "chat-tuning-assets": "Copied chat training model and prepared lesson inputs",
    "chat-tuning-jobs": "Chat training worker and device check records, with the workers' own copies of the saves each chat training run and comparison wrote or started from",
    "chat-export": "Merged copies and GGUF files made from chat lesson steps, their receipts and Ollama import records. A model you imported stays in Ollama: remove it with ollama rm and its name",
    "gpt2-work": "GPT-2 product job and worker records",
    "gpt2-assets": "Owned GPT-2 model copies and admission evidence",
    "gpt2-preparations": "Owned GPT-2 prepared lesson inputs",
    "qwen-examples": "Your own Qwen chat examples: the uploaded file, its checked rows and their permission records",
    "qwen-examples-work": "Interrupted uploads of own Qwen chat examples",
    "qwen-prepare-work": "Own-example Qwen preparation jobs under way or not yet archived, with their custody records",
    "qwen-preparations": "Prepared own Qwen chat examples: token IDs, token texts and labels made from your private examples",
    "qwen-prepare-archive": "Finished own-example Qwen preparation records, including token IDs made from your private examples",
    "qwen-train-work": "Own-example Qwen training jobs under way or not yet archived, with their custody records and staged copies",
    "qwen-train-archive": "Finished own-example Qwen training jobs: custody records, each update's evidence and the adapter saves",
    "qwen-training-runs": "Saved own-example Qwen training run records: losses, save hashes and the base model's hash before and after",
    "qwen-evaluate-work": "Own-example Qwen held-back comparisons under way or not yet archived, with their custody records and staged copies",
    "qwen-evaluate-archive": "Finished own-example Qwen held-back comparison jobs: custody records and each row's exact input and replies",
    "qwen-evaluations": "Saved own-example Qwen held-back comparisons: each row's exact input, both replies and the base model's hash before and after",
    "chat-export-jobs": "Records of chat export children (merge, convert and the reference check) run from the app",
    "qwen-export": "Merged copies and GGUF files made from own-example Qwen training runs, their receipts and Ollama import records. A model you imported stays in Ollama: remove it with ollama rm and its name",
    "minilm-work": "Interrupted MiniLM working files",
    "minilm-exports": "Local MiniLM inference exports",
    "remote-run": "Workers AI exports and deploy records: adapter files made for Cloudflare Workers AI, their reports, and a record of each deploy you made (no token or account ID); also the downloaded Mistral 7B files (about 14.5 GB) and the Mistral adapter runs. Deleting them here deletes nothing on Cloudflare: delete a deployed fine-tune first on Train, Run elsewhere",
    "knowledge_bases": "Knowledge-base snapshots, source text, questions and saved answers, saved thinking runs, worked-steps runs and learn-or-look-up comparisons",
    "uploads": "Uploaded copies",
    "courses": "Course progress: the steps you finished in each course and the answers kept for review",
    "notes": "Notes collections: numbered snapshots of imported note exports and their page text",
    "hub-models": "Use a model from the Hub: the downloaded CLIPSeg model files and the example picture",
    "hub-lesson": "Use a model from the Hub: the latest run's picture, phrases and results",
    "downloads": "Downloads, partial files, history and download settings",
    "fleet": "Machines added to this lab with their keys, copies of results fetched from them, and records of runs other control labs sent here",
    "settings.json": "Lab settings, including storage location connections, the archive connection, the chat API switch and the MCP server switch",
}
# Some workers remove their task-register entry before their last write. Keep this
# list alongside the actual thread names whenever adding a new background writer.
WRITER_PREFIXES = ("gpt2-", "chat-tuning-assets-", "hub-lesson-", "dataset-", "tokeniser-", "run-", "convert-", "neurons-", "storage-", "download-", "knowledge-", "outpost-chat-", "agents-", "model-tree-", "edge-", "evaluation-", "inference-", "distil-", "narrow-")
WRITER_NAMES = {"encode", "queue-hand-over"}


def busy() -> LabError:
    return LabError("reset_busy", "The lab is still doing work.",
                    "Stop training, knowledge-base work, dataset jobs and downloads. Wait for the work to finish, then preview deletion again.", status=409)


class ResetGate:
    """Track whole API responses (including generation streams), excluding idle events."""
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.resetting = False
        self.failed = False
        self.preview = None


class ResetMiddleware:
    """Give reset exclusive access without waiting on or cancelling other requests."""
    def __init__(self, app, gate):
        self.app, self.gate = app, gate

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or path == "/api/events" or not path.startswith(("/api/", "/v1/")):
            await self.app(scope, receive, send)
            return
        deleting = path == "/api/settings/reset" and scope["method"] == "POST"
        gate = self.gate
        with gate.lock:
            denied = gate.failed or gate.resetting or (deleting and gate.active > 0)
            failed = gate.failed
            if not denied:
                if deleting:
                    gate.resetting = True
                else:
                    gate.active += 1
        if denied:
            await refuse(scope, send, 503 if failed else 409, "reset_failed" if failed else "reset_busy",
                         "The lab needs a restart after an incomplete reset." if failed else "The lab is still doing work.",
                         "Restart the lab and inspect Settings before trying again." if failed else "Wait for other requests and tasks to finish, then try again.")
            return
        try:
            await self.app(scope, receive, send)
        finally:
            with gate.lock:
                if deleting:
                    gate.resetting = False
                else:
                    gate.active -= 1


def _inventory(data_dir: Path):
    root = data_dir.absolute()
    # Allow the OS's /tmp and /var aliases, but never a linked data root itself.
    if root.is_symlink() or not root.is_dir():
        raise LabError("reset_unsafe_path", "The lab data folder is linked or unavailable.", "Use a plain local data folder before resetting.", status=409)
    root = root.resolve()
    settings_file = root / "settings.json"
    if settings_file.is_symlink() or (settings_file.exists() and not stat.S_ISREG(settings_file.lstat().st_mode)):
        raise LabError("reset_unsafe_path", "The settings file is linked or is not a plain file.", "Inspect the data folder before resetting; no files were deleted.", status=409)
    archive = read_settings(root).get("archive_dir")
    if archive:
        archive_path = Path(archive).expanduser().resolve()
        if archive_path == root or archive_path.is_relative_to(root) or root.is_relative_to(archive_path):
            raise LabError("reset_unsafe_path", "The archive overlaps the local data folder.", "Choose a separate archive folder before resetting; no files were deleted.", status=409)
    digest = hashlib.sha256()
    digest.update(str(root).encode())
    device = root.stat().st_dev
    entries = []

    def visit(path):
        info = path.lstat()
        if info.st_dev != device or (stat.S_ISDIR(info.st_mode) and os.path.ismount(path)):
            raise LabError("reset_unsafe_path", "A data folder contains another mounted disk.", "Move that disk outside the lab data folder before resetting.", status=409)
        digest.update(repr((str(path.relative_to(root)), info.st_mode, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)).encode())
        if stat.S_ISDIR(info.st_mode):
            for child in sorted(path.iterdir()):
                visit(child)
        elif not (stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)):
            raise LabError("reset_unsafe_path", "The data folder contains a special file.", "Inspect the data folder before resetting; no files were deleted.", status=409)

    for name, label in COLLECTIONS.items():
        path = root / name
        if not path.exists() and not path.is_symlink():
            continue
        if name != "settings.json" and (path.is_symlink() or not path.is_dir()):
            raise LabError("reset_unsafe_path", f"The {name} folder is linked or is not a folder.", "Inspect the data folder before resetting; no files were deleted.", status=409)
        visit(path)
        entry = {"path": name, "label": label}
        if name == "captures":
            from modellab.recorder.capture import ID
            entry["count"] = sum(1 for child in path.iterdir() if ID.fullmatch(child.name)
                                 and not child.is_symlink() and child.is_dir())
        if name == "ngram":
            from modellab.ngram.store import MODEL_ID
            entry["count"] = sum(1 for child in path.iterdir() if child.suffix == ".json" and MODEL_ID.fullmatch(child.stem)
                                 and stat.S_ISREG(child.lstat().st_mode))
        if name in ("qwen-prepare-archive", "qwen-train-archive", "qwen-evaluate-archive"):
            from uuid import UUID

            def operation(child):
                try:
                    return str(UUID(child.name)) == child.name and not child.is_symlink() and child.is_dir()
                except ValueError:
                    return False
            entry["count"] = sum(1 for child in path.iterdir() if operation(child))
        entries.append(entry)
    return root, entries, digest.hexdigest()


def _assert_idle(state):
    from modellab.embeddings.optional import active_session_count
    from modellab.tuning.chat_ownership import assert_jobs_settled

    preparation = getattr(state, "qwen_preparation", None)
    if preparation is not None and preparation.active():
        raise busy()
    if (state.worker.work_status()[2] or (getattr(state, "gpt2_jobs", None) is not None and state.gpt2_jobs.active()) or state.chat_assets.busy() or state.chat_runs.busy
            or (getattr(state, "hub_assets", None) is not None and state.hub_assets.busy())
            or (getattr(state, "hub_runs", None) is not None and state.hub_runs.busy())
            or (getattr(state, "mistral_assets", None) is not None and state.mistral_assets.busy())
            or active_session_count(state.data_dir) or state.ngram.busy() or state.classic.busy() or state.model_tree.busy() or state.edge.busy() or state.inference.busy() or state.knowledge.busy() or state.recorder.reset_busy() or state.tasks.tasks() or state.debugger_jobs.occupied
            or state.projection_jobs.occupied or state.token_frequency_jobs.occupied or state.prompt_work.occupied
            or state.interventions.occupied):
        raise busy()
    # Covers cancelled builds and a failed tokeniser's watcher after deregistration.
    if any(thread.name in WRITER_NAMES or thread.name.startswith(WRITER_PREFIXES) for thread in threading.enumerate()):
        raise busy()
    if state.storage._threads:
        raise busy()
    # Every request going through the gateway, not only those with Ollama: one may still be
    # writing its log line or its cache entry. And an experiment, which sends requests itself.
    gateway = getattr(state, "gateway", None)
    if gateway is not None and (gateway.busy() or state.gateway_experiments.running() is not None):
        raise busy()
    # An evaluation run, or one call being asked again, writes under evaluation/.
    evaluation = getattr(state, "evaluation", None)
    if evaluation is not None and evaluation.busy() is not None:
        raise busy()
    # A set being written, the teacher being checked, a student being trained or scored:
    # each writes under distil/.
    distil = getattr(state, "distil", None)
    if distil is not None and distil.busy() is not None:
        raise busy()
    # A narrow-model run training or being scored writes under narrow/.
    narrow = getattr(state, "narrow", None)
    if narrow is not None and narrow.busy() is not None:
        raise busy()
    service = state.downloads
    if service is not None:
        with service._lock:
            if service._workers or any(record.get("state") in {"queued", "running", "verifying"} for record in service._records.values()):
                raise busy()
    # Last, so that work this lab is running (a chat or Hub lesson run, whose job folder has
    # no receipt until it ends) is named as busy; this refuses a child no running work owns.
    assert_jobs_settled(state.data_dir)


@router.get("/api/settings/reset-preview")
def preview(request: Request):
    """Name only the allowlisted local entries, with an expiring confirmation token."""
    state = request.app.state
    root, entries, fingerprint = _inventory(state.data_dir)
    token = secrets.token_urlsafe(32)
    with state.reset_gate.lock:
        state.reset_gate.preview = (token, fingerprint, time.monotonic() + 300)
    return {"token": token, "data_dir": str(root), "entries": entries, "confirmation": PHRASE}


class ResetRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmation: Literal["DELETE MODEL LAB DATA"]
    token: str


@router.post("/api/settings/reset")
def reset(body: ResetRequest, request: Request):
    """Delete a freshly previewed, idle lab's allowlisted state, never its sources."""
    from contextlib import nullcontext

    from modellab.catalogue import owner as catalogue_owner
    from modellab.downloads import service as downloads
    from modellab.kinds import registry
    from modellab.storage import StorageService, transfer_lock
    from modellab.training import one_step
    from modellab.training.retention import browser as retention_browser

    state = request.app.state
    gate = state.reset_gate
    with gate.lock:
        plan, gate.preview = gate.preview, None  # an attempt reaching this handler consumes the preview
    if plan is None or not secrets.compare_digest(plan[0], body.token) or time.monotonic() > plan[2]:
        raise LabError("reset_preview_expired", "The deletion preview is no longer current.", "Preview deletion again and confirm the listed data.", status=409)
    host = catalogue_owner.current(state.data_dir)
    service = state.downloads
    scheduler_stopped = False
    deletion_started = False

    def selected():
        root, entries, fingerprint = _inventory(state.data_dir)
        if fingerprint != plan[1]:
            raise LabError("reset_preview_changed", "The lab data changed after the preview.",
                           "Preview deletion again before confirming.", status=409)
        return root, entries

    def reopen_downloads():
        state.downloads = downloads.open_service(state.data_dir, state.bus,
                                                 checkpoint_bytes=state.worker.checkpoint_bytes_ahead)
        state.downloads_failure = None
        state.chat_runs.rebind_downloads(state.downloads)

    try:
        with host.quiesce() if host is not None else transfer_lock:
            _assert_idle(state)
            root, entries = selected()
            state.recorder.protect_paths(root / entry["path"] for entry in entries)
            if service is not None:
                # Close scheduling outside the storage lock. A worker may need
                # that lock before releasing its last reservation.
                with service._lock:
                    if service._workers or any(r.get("state") in {"queued", "running", "verifying"}
                                               for r in service._records.values()):
                        raise busy()
                    service._closed = True
                    service._wake.notify_all()
                service.close()
                if service._thread is not None and service._thread.is_alive():
                    gate.failed = True
                    raise LabError("reset_failed", "The download scheduler did not stop; no data was deleted.",
                                   "Restart the lab before trying again.", status=503)
                scheduler_stopped = True
            _assert_idle(state)
            if not (state.debugger_jobs.revoke_all() and state.projection_jobs.revoke_all()
                    and state.token_frequency_jobs.revoke_all() and state.interventions.revoke_all()):
                raise busy()
            run_root = root / "runs"
            if run_root.is_dir():
                for run in run_root.iterdir():
                    registry.forget_adapters(run.name)
            one_step.forget_session()
            # The legacy reset already holds the transfer lock. Managed reset
            # takes it here, after quiescing the scheduler and real work.
            with transfer_lock if host is not None else nullcontext():
                if host is not None:
                    host.verify()
                root, entries = selected()
                from modellab.tuning.chat_ownership import assert_jobs_settled
                assert_jobs_settled(state.data_dir)
                _assert_idle(state)
                deletion_started = True
                from modellab.fine_tuning import gpt2_services
                gpt2_services.close_services(state.gpt2_assets, state.gpt2_jobs)
                # Releases the preparation folder lock; reopened below on the empty folder.
                if getattr(state, "qwen_preparation", None) is not None:
                    state.qwen_preparation.close()
                # Through safefs, by descriptor, as every file operation under downloads/
                # must be: a link in an entry's place is removed as a link, and no link
                # inside one is followed (`Folder.remove_folder`).
                # The Hub lesson's published folders are read-only (0500): writable again first.
                from modellab.hub_lesson.assets import make_removable
                make_removable(root)
                # No gateway request starts while its files go (each is answered 503).
                gateway = getattr(state, "gateway", None)
                with gateway.paused() if gateway is not None else nullcontext(), Folder.at(root) as holder:
                    for entry in entries:
                        holder.remove_folder(entry["path"])
                retention_browser.clear(state.data_dir)
            state.ngram.reset()
            state.classic.reset()
            state.model_tree.reset()
            state.edge.reset()
            state.inference.reset()
            if getattr(state, "inference_ollama", None) is not None:
                state.inference_ollama.reset()
            if getattr(state, "evaluation", None) is not None:
                state.evaluation.reset()
            if getattr(state, "distil", None) is not None:
                state.distil.reset()
            if getattr(state, "narrow", None) is not None:
                state.narrow.reset()
            state.knowledge.reset()
            state.recorder.reset()
            if getattr(state, "gateway", None) is not None:
                # Its settings, log and cache are read again from the emptied folder; every
                # caller's bucket starts full.
                state.gateway.reopen(forget_buckets=True)
            state.storage = StorageService(state.data_dir, state.bus)
            with state.tasks._lock:
                state.tasks._seen.clear()
                state.tasks._queue = None
            from modellab.tuning import chat_services
            chat_services.close_assets(state.chat_assets)
            state.chat_runs.close()
            reopen_downloads()
            state.chat_assets, state.chat_runs = chat_services.open_services(
                state.data_dir, state.worker, state.downloads)
            if getattr(state, "hub_assets", None) is not None:
                state.hub_assets.forget_failures()
            state.gpt2_assets, state.gpt2_jobs = gpt2_services.open_services(
                state.data_dir, state.worker, state.bus, host=host,
                acceptance=state.gpt2_assets.executor.acceptance)
            state.gpt2_runs = state.worker.gpt2_runs
            state.tasks.gpt2_jobs = state.gpt2_jobs
            if getattr(state, "qwen_preparation", None) is not None:
                from modellab.fine_tuning import qwen_activation
                from modellab.fine_tuning.qwen_data import ExamplesService
                state.qwen_examples = ExamplesService(state.worker)
                state.qwen_preparation = qwen_activation.open_service(
                    state.data_dir, state.worker, state.qwen_examples, network=state.network, host=host)
                state.tasks.qwen_preparation = state.qwen_preparation
        state.downloads.start_scheduler()
        state.bus.publish({"type": "lab.reset"})
    except Exception as error:
        if not deletion_started:
            if scheduler_stopped:
                if host is not None:
                    host.verify()
                reopen_downloads()
                state.downloads.start_scheduler()
            raise
        # Once deletion begins, never let a stale service resume after failure.
        gate.failed = True
        raise LabError("reset_failed", "The reset could not finish; some local data may already be deleted.",
                       "Restart the lab, inspect the remaining data and preview deletion again.", status=503) from error
    return {"deleted": True}
