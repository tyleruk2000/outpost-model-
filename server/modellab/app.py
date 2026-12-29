"""The FastAPI application: shared state, error handling and every router."""

import logging
import os
import platform
import shutil

import psutil
from collections.abc import AsyncIterator, Iterable
from contextlib import asynccontextmanager, nullcontext
from threading import Lock
from pathlib import Path

import torch
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import FileResponse, PlainTextResponse, Response

from modellab.recorder import routes as recorder_routes
from modellab.outpost_chat import routes as outpost_chat_routes
from modellab.outpost_chat.replay import OutpostChat
from modellab.recorder.service import RecorderService
from modellab.fine_tuning import gpt2_routes, gpt2_services, gpt2_run_routes
from modellab import access, deletion, events, reset_data, settings, storage_routes, tasks
from modellab.catalogue import owner as catalogue_owner
from modellab.chat import routes as chat_routes
from modellab.config import WEB_DIST, Network, apply_torch_threads, available_devices, network_settings, pick_device, torch_threads
from modellab.datasets import encoded, export_routes
from modellab.fleet import compare as fleet_compare
from modellab.fleet import controller_routes as fleet_controller_routes
from modellab.fleet.identity import existing_machine_identity, load_fleet_peer
from modellab.datasets import routes as datasets_routes
from modellab.datasets import sources, store
from modellab.downloads import routes as downloads_routes
from modellab.downloads import hub_routes as downloads_hub_routes
from modellab.downloads import service as downloads
from modellab.embeddings import development_routes, minilm_routes, routes as embeddings_routes
from modellab.embeddings import export_routes as onnx_routes
from modellab.embeddings.optional import active_session_count, start_local_sessions, stop_local_sessions
from modellab.embeddings import scratch_routes
from modellab.knowledge import routes as knowledge_routes
from modellab.thinking import routes as thinking_routes
from modellab.thinking.runs import ThinkingRuns
from modellab.thinking.steps_runs import StepsRuns
from modellab.learn_lookup import routes as learn_lookup_routes
from modellab.courses import agents as courses_agents
from modellab.courses import routes as courses_routes
from modellab.learn_lookup.runs import LearnLookupRuns
from modellab.agents import actor_routes
from modellab.agents import routes as agents_routes
from modellab.agents import mcp_client as agents_mcp_client
from modellab.agents import mcp_routes as agents_mcp_routes
from modellab.agents.actor_host import ActorHost
from modellab.agents.gateway import routes as gateway_routes
from modellab.agents.gateway.core import Gateway
from modellab.agents.gateway.experiments import Experiments as GatewayExperiments
from modellab.agents.gateway.local_only import GatewayLocalOnlyMiddleware
from modellab.agents.safety import routes as agents_safety_routes
from modellab.agents.safety.experiment import KIND as SAFETY_KIND, Experiments as SafetyExperiments
from modellab.agents.service import AgentsLab
from modellab.knowledge.service import KnowledgeService
from modellab.knowledge.ollama import OllamaProvider
from modellab.knowledge.recovery import recover_attempts
from modellab.knowledge.generation_types import Comparison
from modellab.knowledge.retrieval_types import SearchReceipt
from modellab.tuning import chat_assets_routes, chat_export_routes, chat_run_routes, chat_services
from modellab.tuning.chat_services import close_assets as _close_chat_assets
from modellab.tiny.routes import router as tiny_router
from modellab.errors import LabError, install_error_handler
from modellab.events import EventBus
from modellab.fine_tuning.native_routes import router as native_fine_tuning_router
from modellab.hosts import SecurityHeadersMiddleware, TrustedHostMiddleware
from modellab.inspect import (
    model_debugger_routes, model_projections_routes, model_prompt_routes, model_state_routes, model_target_routes,
    model_tensor_routes, model_token_frequency_routes, neurons,
)
from modellab.inspect.model_debugger_host import make_capture_jobs
from modellab.inspect.model_projections_host import make_projection_jobs
from modellab.inspect.model_prompt_host import PromptWork
from modellab.inspect.model_token_frequency_host import make_frequency_jobs
from modellab.inspect import routes as inspect_routes
from modellab.lab import Lab
from modellab.kinds import registry
from modellab.kinds import routes as kinds_routes
from modellab.classic import routes as classic_routes
from modellab.classic.service import ClassicService
from modellab.model_tree import routes as model_tree_routes
from modellab.remote_run import mistral_assets as remote_run_mistral
from modellab.remote_run import routes as remote_run_routes
from modellab.remote_run.fake_cloudflare import FakeCloudflare, fake_mode as fake_cloudflare_mode
from modellab.hub_lesson import assets as hub_lesson_assets
from modellab.hub_lesson import routes as hub_lesson_routes
from modellab.hub_lesson import runs as hub_lesson_runs
from modellab.model_tree.service import ModelTreeService
from modellab.edge import routes as edge_routes
from modellab.interventions import routes as interventions_routes
from modellab.interventions.jobs import InterventionJobs
from modellab.distil import routes as distil_routes
from modellab.distil.lab import DistilLab
from modellab.narrow import routes as narrow_routes
from modellab.narrow.jobs import NarrowLab
from modellab.evaluation import routes as evaluation_routes
from modellab.evaluation.runner import EvaluationLab, ollama_work
from modellab.edge.ollama_reference import OllamaReference
from modellab.edge.service import EdgeBenchService
from modellab.inference import routes as inference_routes
from modellab.inference.ollama_json import OllamaJsonRow
from modellab.inference.service import InferenceService
from modellab.ngram import routes as ngram_routes
from modellab.ngram.service import NgramService
from modellab.openai import routes as openai_routes
from modellab.mcp_server import calls as mcp_calls
from modellab.mcp_server import endpoint as mcp_endpoint
from modellab import limits_routes
from modellab.snippets import routes as snippets_routes
from modellab.source import excerpts
from modellab.source import routes as source_routes
from modellab import locations
from modellab.storage import StorageService
from modellab.tokenisers import routes as tokenisers_routes
from modellab.tokenisers.store import fail_interrupted_training, stop_training
from modellab.coding_laboratory.bridge import router as coding_runner_router
from modellab.training import one_step
from modellab.training.retention import preview_routes as retention_preview_routes, retire as retention_retire
from modellab.training import routes as runs_routes
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker, mark_interrupted_runs
# Re-exported: it lived here before `modellab/version.py`, and callers import it from here.
from modellab.version import software_version  # noqa: F401

system_router = APIRouter()


def _downloads_or_refusal(state):
    """The lab's download manager, or the reason it could not start (`downloads_unavailable`)."""
    if state.downloads is None:
        raise state.downloads_failure or downloads.unavailable("it did not start")
    return state.downloads


@system_router.get("/api/system")
def system(request: Request, response: Response) -> dict:
    state = request.app.state
    active_run, queued, training_busy = state.worker.work_status()
    inspections = {
        "debugger": int(state.debugger_jobs.occupied),
        "projections": int(state.projection_jobs.occupied),
        "token_frequencies": int(state.token_frequency_jobs.occupied),
        "interventions": int(state.interventions.occupied),
        "prompt": int(state.prompt_work.occupied),
        "minilm": active_session_count(state.data_dir),
    }
    task_count = state.tasks.count(training=int(active_run is not None) + queued)
    download_count = state.downloads.active_count if state.downloads is not None else 0
    from modellab.tuning.chat_ownership import assert_jobs_settled
    unsettled_chat_jobs = False
    try:
        assert_jobs_settled(state.data_dir)
    except LabError:
        unsettled_chat_jobs = True
    # These registers have separate locks. This describes observed activity and
    # does not acquire any lease or issue permission to stop a changing system.
    busy = bool(training_busy or task_count or download_count or any(inspections.values())
                or state.ngram.busy() or state.classic.busy() or state.model_tree.busy() or state.edge.busy() or state.inference.busy() or state.inference_ollama.busy() or state.recorder.activity_busy
                or state.chat_assets.busy() or state.chat_runs.busy or unsettled_chat_jobs or state.hub_assets.busy()
                or state.hub_runs.busy() or state.mistral_assets.busy() or state.evaluation.busy() is not None
                or state.distil.busy() is not None or state.narrow.busy() is not None)
    response.headers["Cache-Control"] = "no-store"
    return {
        "network": state.network.enabled,
        "saved_source_protection": catalogue_owner.current(state.data_dir) is not None,
        "access_token_required": state.network.enabled and state.network.require_access_token,
        "signed_in_with_cookie": access.signed_in_with_cookie(request),
        "machine": state.network.machine,
        "roots": list(map(str, state.network.roots)),
        "version": software_version(),
        "cpu_count": os.cpu_count(),
        # Several optional features run only under macOS's sandbox-exec (lab-9bu).
        "operating_system": platform.system(),
        "container": os.environ.get("MODELLAB_CONTAINER") == "1",
        "memory_bytes": psutil.virtual_memory().total,
        "free_disk_bytes": shutil.disk_usage(state.data_dir).free,
        "activity": {"active_run": active_run, "queued": queued, "tasks": task_count, "downloads": download_count,
                     "inspections": inspections, "busy": busy, "unsettled_chat_jobs": unsettled_chat_jobs},
        "device": pick_device(),
        "devices": available_devices(),
        "torch_version": torch.__version__,
        "data_dir": str(request.app.state.data_dir),
        "threads": request.app.state.threads,
        "fleet": _fleet_summary(state),
    }


def _shares_ollama(state) -> str | None:
    """Other work of the Agents lab that would share Ollama with a gateway experiment."""
    active = state.agents.active()
    if active and active.get("state") in ("running", "stopping"):
        return "A safety experiment is running" if active.get("kind") == SAFETY_KIND else "An agents run is going"
    if state.actors.held() is not None:
        return "An agent that sleeps is awake"
    evaluation = getattr(state, "evaluation", None)
    if evaluation is not None and evaluation.busy() is not None:
        return evaluation.busy()
    return None


def _fleet_summary(state) -> dict:
    """Whether this lab is a machine, its fleet identity if it has one (a control lab's
    is made at its first add, so it may have none), and its key's short id (never the key)."""
    if state.fleet is not None:
        return {"peer": True, "machine": state.fleet.machine, "short_key_id": state.fleet.short_key_id}
    try:
        machine = existing_machine_identity(state.data_dir)
    except LabError:
        machine = None
    return {"peer": False, "machine": machine, "short_key_id": None}


# How long stopping the lab waits for a training run to save and stop. Less than the
# server's own limit for open responses (`GRACEFUL_SHUTDOWN_SECONDS`), so Ctrl-C is quick
# even mid-run; a run that is not done by then is marked interrupted at the next start
# and carries on from its last checkpoint.
STOP_RUN_SECONDS = 2.0

# Every method a request can use, so an unknown API path is the same 404 for each.
ALL_METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]

# Vite names everything under `assets/` after its content, so a changed file gets a
# new name and the old one can be cached for good. Anything else (the page above
# all) must be asked for afresh, or the browser would keep running an old app.
CACHE_FOREVER = "public, max-age=31536000, immutable"
CACHE_NEVER = "no-cache"

NOT_BUILT = """The web app has not been built yet, so there is nothing to show here.

To build it and start the lab, run this from the repository:

    scripts/start.sh

Or build it by hand, then reload this page:

    cd web && pnpm install && pnpm build

(The server looked for {index}.)
"""


def add_web_app(app: FastAPI, web_dist: Path) -> None:
    """Serve the built web app from `web_dist`, after every API route.

    A file in it is sent as it is; any other path that is not under /api gets the
    page, whose router shows the screen for it. Unknown /api paths are LabError 404s.
    """

    @app.api_route("/api", methods=ALL_METHODS, include_in_schema=False)
    @app.api_route("/api/{rest:path}", methods=ALL_METHODS, include_in_schema=False)
    def unknown_api(request: Request) -> None:
        raise LabError(
            "not_found",
            f"There is nothing at {request.method} {request.url.path}.",
            "Check the address and the method; if this page is from an older version of the lab, reload it.",
            status=404,
        )

    root = web_dist.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def web_page(path: str) -> Response:
        index = root / "index.html"
        if not index.is_file():
            return PlainTextResponse(NOT_BUILT.format(index=index), status_code=503)
        try:
            # `resolve` follows any `..` and any link; whatever ends up outside the folder is not sent.
            wanted = (root / path).resolve()
            found = wanted != root and wanted.is_relative_to(root) and wanted.is_file()
        except (OSError, ValueError):
            # A path no file can have (one holding a NUL byte, say): there is no such file.
            found = False
        if found:
            cache = CACHE_FOREVER if wanted.is_relative_to(root / "assets") else CACHE_NEVER
            return FileResponse(wanted, headers={"Cache-Control": cache})
        if path.startswith("assets/"):
            # A page from an older build asking for a bundle that has gone: the page
            # (HTML) in its place would only fail later, as a script that will not parse.
            return PlainTextResponse(f"There is no file at /{path}.", status_code=404)
        return FileResponse(index, headers={"Cache-Control": CACHE_NEVER})


def create_app(
    data_dir: Path,
    web_dist: Path = WEB_DIST,
    allowed_hosts: Iterable[str] | None = None,
    allowed_storage_folders: Iterable[Path] | None = None,
    network: Network | None = None,
) -> FastAPI:
    """Build the app around `data_dir`, which holds all of its state and is created if
    missing, serving the built web app from `web_dist` (which need not exist yet).

    Only requests addressed to one of `allowed_hosts` (any port) are answered, and only
    from pages on them; see `modellab.hosts`. The tests add their client's `testserver`.
    """
    data_dir = Path(data_dir)
    network = network or network_settings()
    from modellab.fine_tuning.gpt2_activation import open_isolated_acceptance
    acceptance = open_isolated_acceptance(data_dir, network, flag=os.environ.get('MODELLAB_GPT2_ACCEPTANCE', '0'))
    data_dir.mkdir(parents=True, exist_ok=True)
    host = catalogue_owner.elect(data_dir)
    with catalogue_owner.constructing(host):
        if network.enabled and not network.require_access_token:
            # Checked before an interrupted removal is settled in this folder.
            access.check_data_directory(data_dir)
        if host is not None:
            # Finish an interrupted snapshot removal; a full checkpoint's waits for the person (D4).
            retention_retire.settle_at_startup(host)
            # Then remove an empty staging folder a killed removal left before its record.
            retention_retire.remove_abandoned_stages(host)
        return _build_app(data_dir, web_dist, allowed_hosts, allowed_storage_folders, network, host, acceptance)


def _build_app(data_dir, web_dist, allowed_hosts, allowed_storage_folders, network, host, acceptance=None):
    if network is None:
        network = network_settings()
    threads = torch_threads()
    apply_torch_threads(threads)

    async def start_services(app):
        # Runs left queued by the last session wait their turn as before; the first starts
        # on a background thread, so the lab opens without waiting for its inputs to load.
        start_local_sessions(data_dir)
        await catalogue_owner.to_thread(app.state.recorder.startup)
        app.state.worker.start_queued()
        # Downloads the person started and has not paused or cancelled carry on: the one
        # thing the lab does on the network at start-up, and only because they asked.
        if app.state.downloads is not None:
            app.state.downloads.start_scheduler()

    async def stop_services(app):
        errors = []

        async def stop_owned(function, *args, **kwargs):
            try:
                await catalogue_owner.to_thread(function, *args, **kwargs)
            except Exception as error:
                # Every owner still gets its ordered cleanup attempt. Refusal is
                # reported afterwards; it must never mean a falsely clean exit.
                errors.append(error)

        await stop_owned(stop_local_sessions, data_dir, include_training=False)
        await stop_owned(app.state.debugger_jobs.shutdown)
        await stop_owned(app.state.projection_jobs.shutdown)
        await stop_owned(app.state.token_frequency_jobs.shutdown)
        await stop_owned(app.state.interventions.shutdown)
        # Let a transfer finish or leave a recoverable copy before closing its event bus.
        await stop_owned(app.state.ngram.shutdown)
        await stop_owned(app.state.classic.shutdown)
        await stop_owned(app.state.model_tree.shutdown)
        await stop_owned(app.state.edge.shutdown)
        await stop_owned(app.state.inference.shutdown)
        await stop_owned(app.state.inference_ollama.shutdown)
        # A student training stops between updates (the arm in flight is discarded) and a set
        # after its call in flight, before the knowledge-base lab whose lease a student holds.
        await stop_owned(app.state.distil.shutdown)
        # A narrow-model run stops between updates; its seed in flight is kept as stopped.
        await stop_owned(app.state.narrow.shutdown)
        await stop_owned(app.state.knowledge.shutdown)
        await stop_owned(app.state.recorder.shutdown)
        await stop_owned(app.state.actors.shutdown)
        # No request reaches the routes now: a run going ends after its call in flight, its
        # thread is waited for, and no run starts afterwards.
        await stop_owned(app.state.evaluation.shutdown)
        # No further experiment request is sent (one already sent ends at its limit); the
        # cache's hit counts, kept in memory, are written.
        await stop_owned(app.state.gateway_experiments.shutdown)
        # No further safety call or cell starts; a call already sent ends at its limits.
        await stop_owned(app.state.agents_safety.shutdown)
        await stop_owned(app.state.gateway.close)
        await stop_owned(locations.stop_benchmarks, data_dir)
        await stop_owned(app.state.storage.shutdown)
        # Open event streams end, so nothing waits on them.
        encoded.release_publisher(data_dir, app.state.bus)
        app.state.bus.close()
        # A neuron index being built stops at the end of its batch, unwritten; it can be
        # built again. Leftover temporary files are cleared at the next start.
        await stop_owned(neurons.stop_building, data_dir, bus=app.state.bus)
        # A dataset still downloading stops at its next chunk and is marked interrupted.
        await stop_owned(store.stop_building, data_dir)
        await stop_owned(app.state.qwen_preparation.close)
        await stop_owned(gpt2_services.close_services, app.state.gpt2_assets, app.state.gpt2_jobs)
        await stop_owned(_close_chat_assets, app.state.chat_assets)
        await stop_owned(app.state.hub_assets.close)
        await stop_owned(app.state.mistral_assets.close)
        # A download stops where it is and carries on from its partial file next time.
        await stop_owned(downloads.close_service, data_dir)
        # Shutting down stops the run cleanly: it saves a checkpoint, is "stopped",
        # and can carry on next time. Waited for off the event loop, which keeps
        # serving, and for at most STOP_RUN_SECONDS.
        # A Hub lesson run is stopped and its model process reaped before the slot's owner stops.
        await stop_owned(app.state.hub_runs.close)
        await stop_owned(app.state.worker.shutdown, STOP_RUN_SECONDS)
        await stop_owned(app.state.chat_runs.close)
        await stop_owned(stop_local_sessions, data_dir)
        # A byte-pair tokeniser still training is ended; it can be made again.
        await stop_owned(stop_training, data_dir)
        # The model One step keeps in memory goes; it was never saved anywhere.
        one_step.forget_session()
        if errors:
            raise ExceptionGroup("The lab could not finish every shutdown operation.", errors)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if host is not None:
            host.start()
        try:
            with host.active() if host is not None else nullcontext():
                await start_services(app)
            yield
        finally:
            if host is None:
                await stop_services(app)
            else:
                async with host.teardown():
                    await stop_services(app)

    # FastAPI's /docs and /redoc pages load their scripts from a CDN, and the lab
    # makes no outbound request, so they are off (with the schema they read).
    app = FastAPI(title="Model lab", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    if host is not None:
        app.add_middleware(catalogue_owner.HostMiddleware, host=host)
        app.state.close_unstarted = lambda: host.close(unstarted=True)
    app.state.network = network
    app.state.access = access.Access(data_dir) if network.enabled and network.require_access_token else None
    # Fleet access (MODELLAB_FLEET_PEER=1): the key and identity are made or checked here,
    # so a bad key file stops the start with its message, as a bad access token does.
    # Off, nothing fleet-related is made or served.
    app.state.fleet = load_fleet_peer(data_dir) if network.fleet_peer else None
    app.state.data_dir = data_dir
    # Train → Run elsewhere sends to Cloudflare only on a press. In the browser tests' own
    # disposable lab a stand-in answers instead (refused anywhere else, stopping the start).
    app.state.remote_run_fake = FakeCloudflare() if fake_cloudflare_mode(data_dir) else None
    app.state.remote_run_transport = app.state.remote_run_fake.transport() if app.state.remote_run_fake else None
    if app.state.remote_run_fake is not None:
        logging.getLogger(__name__).warning(
            "Train, Run elsewhere: Cloudflare's requests are answered by the lab's stand-in (browser tests only); "
            "nothing is sent to Cloudflare and no deploy in this lab is real.")
    app.state.embedding_corpus_lock = Lock()
    app.state.embedding_inspect_lock = Lock()
    app.state.threads = threads
    app.state.bus = EventBus()
    app.state.ngram = NgramService(data_dir)
    app.state.classic = ClassicService(data_dir)
    # A tree growing, a speed, size and quality bench and an Inside a reply section
    # exclude each other (each is a long processor-bound pass over a lab GPT's save, or a
    # measurement, that would change the others' timings); the shared lock stops two
    # starting at once.
    heavy_gpt_work = Lock()
    measuring = "An Inside a reply section is being measured"
    asking = "Ollama is answering the Inside a reply row"
    app.state.model_tree = ModelTreeService(
        data_dir, admission=heavy_gpt_work,
        excluded=lambda: ("A speed, size and quality bench is running" if app.state.edge.busy()
                          else measuring if app.state.inference.busy()
                          else asking if app.state.inference_ollama.busy() else None))
    app.state.edge = EdgeBenchService(
        data_dir, admission=heavy_gpt_work,
        excluded=lambda: ("A tree is growing on the Model tree" if app.state.model_tree.busy()
                          else "Ollama is timing a reference reply" if app.state.edge_ollama.busy()
                          else measuring if app.state.inference.busy()
                          else asking if app.state.inference_ollama.busy()
                          else app.state.distil.teacher_busy()),
        observe=lambda: {"training": app.state.worker.active_run_id is not None,
                         "knowledge": app.state.knowledge.busy()})
    app.state.inference = InferenceService(
        data_dir, admission=heavy_gpt_work,
        excluded=lambda: ("A tree is growing on the Model tree" if app.state.model_tree.busy()
                          else "A speed, size and quality bench is running" if app.state.edge.busy()
                          else "Ollama is timing a reference reply" if app.state.edge_ollama.busy()
                          else asking if app.state.inference_ollama.busy() else None),
        observe=lambda: {"training": app.state.worker.active_run_id is not None,
                         "knowledge": app.state.knowledge.busy()})
    # Section 9's Ollama row: the same record cards asked of a local Qwen3 model, only from
    # the person's button. It holds the lock a section and a bench share (its replies would
    # change their timings, and theirs its), and refuses while other Ollama work is going.
    app.state.inference_ollama = OllamaJsonRow(
        admission=heavy_gpt_work,
        excluded=lambda: ("A tree is growing on the Model tree" if app.state.model_tree.busy()
                          else "A speed, size and quality bench is running" if app.state.edge.busy()
                          else "Ollama is timing a reference reply" if app.state.edge_ollama.busy()
                          else measuring if app.state.inference.busy()
                          else app.state.distil.teacher_busy() or app.state.distil.busy()
                          or app.state.evaluation.busy()
                          or next(iter(ollama_work(
                              agents=app.state.agents, actors=app.state.actors, gateway=app.state.gateway,
                              experiments=app.state.gateway_experiments, knowledge=app.state.knowledge,
                              outpost_chat=app.state.outpost_chat)), None)),
        observe=lambda: {"training": app.state.worker.active_run_id is not None,
                         "knowledge": app.state.knowledge.busy()})
    # One reply timed in the local Ollama, only from the person's button. It and a bench
    # refuse each other (each would change the other's timings), through the same lock;
    # a training run, the knowledge-base lab or a tree growing is recorded, not refused.
    app.state.edge_ollama = OllamaReference(
        admission=heavy_gpt_work,
        excluded=lambda: ("A speed, size and quality bench is running" if app.state.edge.busy()
                          else measuring if app.state.inference.busy()
                          else asking if app.state.inference_ollama.busy()
                          else app.state.distil.teacher_busy()),
        observe=lambda: {"training": app.state.worker.active_run_id is not None,
                         "knowledge": app.state.knowledge.busy(), "tree": app.state.model_tree.busy()})
    app.state.knowledge = KnowledgeService(data_dir)
    app.state.knowledge.store.register("searches", SearchReceipt)
    app.state.knowledge.store.register("comparisons", Comparison)
    recover_attempts(app.state.knowledge.store)
    app.state.knowledge_ollama = OllamaProvider()
    app.state.thinking_runs = ThinkingRuns(data_dir, app.state.knowledge)
    app.state.thinking_steps = StepsRuns(data_dir, app.state.knowledge)
    app.state.learn_lookup_runs = LearnLookupRuns(data_dir, app.state.knowledge,
                                                  chat_runs=lambda: getattr(app.state, "chat_runs", None))
    app.state.debugger_jobs = make_capture_jobs(data_dir)
    app.state.projection_jobs = make_projection_jobs(data_dir)
    app.state.prompt_work = PromptWork(data_dir)
    app.state.token_frequency_jobs = make_frequency_jobs(data_dir)
    # The "Swap one activation" lesson's map job: one at a time, through the microscope's slot.
    app.state.interventions = InterventionJobs(data_dir, training=lambda: app.state.worker.work_status()[2])
    app.state.recorder = RecorderService(data_dir, app.state.bus)
    app.state.outpost_chat = OutpostChat(data_dir, app.state.recorder)
    app.state.agents = AgentsLab(data_dir, app.state.recorder)
    app.state.agents.mcp_log = agents_mcp_client.call_log(app)
    app.state.actors = ActorHost(data_dir, app.state.agents)
    # The gateway lesson: reads its files (a damaged one is named, never fatal) and sends nothing.
    app.state.gateway = Gateway(data_dir, app.state.agents)
    app.state.gateway_experiments = GatewayExperiments(
        app.state.gateway, data_dir, others=lambda: _shares_ollama(app.state))
    # The agent safety lesson holds the agents lab's one slot while it runs (so a gateway
    # experiment and an evaluation run refuse through it) and refuses while a gateway
    # experiment or an evaluation run is going. Opening it sends nothing; an experiment a
    # stopped lab left running is read as interrupted.
    app.state.agents_safety = SafetyExperiments(
        data_dir, app.state.agents,
        others=lambda: ("A gateway experiment is running" if app.state.gateway_experiments.running()
                        else app.state.evaluation.busy()))
    # The evaluation lesson: one lab, which marks a run a stopped lab left going as
    # interrupted (sends nothing). A run refuses to start while any other feature's Ollama
    # work is going, each read through that feature's own accessor.
    app.state.evaluation = EvaluationLab(data_dir, others=lambda: ollama_work(
        agents=app.state.agents, actors=app.state.actors, gateway=app.state.gateway,
        experiments=app.state.gateway_experiments, knowledge=app.state.knowledge,
        outpost_chat=app.state.outpost_chat) + ([asking] if app.state.inference_ollama.busy() else []))
    # The distillation lesson: its teacher jobs (a set, the teacher check, a student being
    # scored) and an edge bench or Ollama reference refuse each other through the lock the
    # edge lesson shares (each would change the other's timings), and refuse while other
    # Ollama work is going; a student trains inside the knowledge-base lab's lease. Opening
    # it sends nothing; a job a stopped lab left going reads as left running.
    app.state.distil = DistilLab(
        data_dir, knowledge=app.state.knowledge, admission=heavy_gpt_work, bus=app.state.bus,
        excluded=lambda: ("A speed, size and quality bench is running" if app.state.edge.busy()
                          else "Ollama is timing a reference reply" if app.state.edge_ollama.busy() else None),
        others=lambda: ollama_work(agents=app.state.agents, actors=app.state.actors, gateway=app.state.gateway,
                                   experiments=app.state.gateway_experiments, outpost_chat=app.state.outpost_chat)
        + ([app.state.evaluation.busy()] if app.state.evaluation.busy() else []))
    # The narrow-model lesson: one run at a time on the CPU, its own lock, not the lab's model
    # slot; a Train run alongside is recorded in the run's conditions. Sends nothing.
    app.state.narrow = NarrowLab(data_dir, others=lambda: (
        ["A Train run was going"] if app.state.worker.work_status()[2] else []))
    roots = network.roots if network.enabled else None
    if not network.enabled and allowed_storage_folders is not None:
        roots = tuple(Path(path).resolve() for path in allowed_storage_folders)
    binding = locations.configure_policy(app, data_dir, roots)
    app.state.storage = StorageService(data_dir, app.state.bus)
    app.state.storage.recover()
    storage_routes.clear_interrupted_deletes(data_dir)
    # Confirmed deletions a stopped lab cut short are finished now, not at a preview.
    deletion.finish_interrupted(data_dir)
    runs = RunStore(data_dir)
    app.state.worker = TrainingWorker(data_dir, app.state.bus, runs)
    app.state.gpt2_assets, app.state.gpt2_jobs = gpt2_services.open_services(
        data_dir, app.state.worker, app.state.bus, host=host, acceptance=acceptance)
    app.state.gpt2_runs = app.state.worker.gpt2_runs
    # Own Qwen chat examples: checking, saving and the template view work everywhere;
    # preparation starts sandboxed tokeniser processes, so it exists only behind the
    # owner's switch in a disposable practice lab (modellab/fine_tuning/qwen_activation.py).
    from modellab.fine_tuning import qwen_activation
    from modellab.fine_tuning.qwen_data import ExamplesService
    app.state.qwen_examples = ExamplesService(app.state.worker)
    app.state.qwen_preparation = qwen_activation.open_service(
        data_dir, app.state.worker, app.state.qwen_examples, network=network, host=host)
    if acceptance is not None:
        from modellab.fine_tuning.gpt2_activation import AcceptanceLoopbackMiddleware
        app.add_middleware(AcceptanceLoopbackMiddleware, authority=acceptance)
    app.state.lab = Lab(data_dir, worker=app.state.worker)
    install_error_handler(app)
    app.state.reset_gate = reset_data.ResetGate()
    app.add_middleware(reset_data.ResetMiddleware, gate=app.state.reset_gate)
    # The gateway answers this computer only, in every mode (the owner's decision, 28 December
    # 2026): inside the access check, so a remote caller without the token gets the lab's usual
    # refusal, and one with it is told why (modellab/agents/gateway/local_only.py). compose.yaml
    # sets MODELLAB_CONTAINER=1 in both modes, so the container's hint is given in network mode too.
    app.add_middleware(GatewayLocalOnlyMiddleware, container=os.environ.get("MODELLAB_CONTAINER") == "1")
    if network.enabled:
        app.add_middleware(access.AccessMiddleware, access=app.state.access, binding=binding,
                           fleet_peer=app.state.fleet is not None)
        app.include_router(access.signin_router)
        app.include_router(openai_routes.settings_router)
    app.include_router(access.router)
    if app.state.fleet is not None:
        # Between the Host and origin checks (outside) and the access check (inside):
        # the machine API is signed with the fleet key, never the browser's token.
        from modellab.fleet import peer_mount
        peer_mount.add_peer_middleware(app, app.state.fleet)
    # Outermost, so it covers every route: the API, the event stream and the web app's files.
    app.add_middleware(TrustedHostMiddleware, allowed=network.hosts if allowed_hosts is None else allowed_hosts)
    # Around the whole stack, so refusals and the server's own unexpected-error replies
    # (rendered outside every added middleware) carry them too: no other site may frame the lab.
    build_stack = app.build_middleware_stack
    app.build_middleware_stack = lambda: SecurityHeadersMiddleware(build_stack())
    # Background work does not survive a restart; say so instead of showing it as running.
    fail_interrupted_training(data_dir)
    # So is an Outpost chat comparison: one saved as running is saved as interrupted, its
    # replies kept. A folder that cannot be read leaves them to read as interrupted.
    try:
        app.state.outpost_chat.settle_left_running()
    except (LabError, OSError, ValueError):
        logging.getLogger(__name__).warning("Could not settle Outpost chat comparisons left running", exc_info=True)
    # An agent that sleeps whose wake a stopped lab left open: recorded as ended with the lab
    # (when its process ended is not known). Nothing is sent and no timer fires.
    try:
        app.state.actors.settle_left_awake()
    except (LabError, OSError, ValueError):
        logging.getLogger(__name__).warning("Could not settle agents that sleep left awake", exc_info=True)
    # Uploads are kept only until a dataset is made from them (it keeps its own copy).
    sources.clear_stale_uploads(data_dir)
    # Encoded splits are announced on this app's bus; one cut short left a temporary file.
    encoded.publish_to(data_dir, app.state.bus)
    encoded.clear_temporary_files(data_dir)
    mark_interrupted_runs(runs)
    # Every download's record is read now; those cut short carry on once the lab is serving.
    # A downloads folder the lab cannot read (damaged, say) leaves downloads unavailable,
    # with the reason on their routes; the lab itself starts and everything else works.
    app.state.downloads, app.state.downloads_failure = None, None
    try:
        app.state.downloads = downloads.open_service(data_dir, app.state.bus, checkpoint_bytes=app.state.worker.checkpoint_bytes_ahead)
    except LabError as error:
        app.state.downloads_failure = error
    app.state.chat_assets, app.state.chat_runs = chat_services.open_services(
        data_dir, app.state.worker, app.state.downloads)
    app.state.hub_assets = hub_lesson_assets.HubAssets(data_dir, downloads=lambda: _downloads_or_refusal(app.state))
    # A Hub lesson download the lab's stopping cut short: wait for it again (starts nothing).
    app.state.hub_assets.rejoin()
    # Train here, run there: Mistral's files, downloaded only on a press (starts nothing).
    app.state.mistral_assets = remote_run_mistral.MistralAssets(data_dir, downloads=lambda: _downloads_or_refusal(app.state))
    # A Mistral download the lab's stopping cut short: wait for it again (starts nothing).
    app.state.mistral_assets.rejoin()
    # Hub lesson runs: the start-up sweep of earlier job folders happens here (starts nothing).
    app.state.hub_runs = hub_lesson_runs.HubRuns(
        data_dir, app.state.worker, app.state.bus,
        model_state=lambda: hub_lesson_assets.files_state(data_dir, "model", app.state.hub_assets))
    store.fail_interrupted_builds(data_dir, app.state.downloads)
    # No fleet upload outlives the lab that announced it: its staging goes (fleet/incoming/).
    from modellab.fleet.peer_receive import clear_incoming
    clear_incoming(data_dir)
    # Nor does an export a control lab made to send (fleet/outbox/); a send that still
    # needs it makes it again. Nothing is sent or asked at start-up.
    from modellab.fleet.send import clear_outbox
    clear_outbox(data_dir)
    # The tasks list keeps up with the progress events of the lab's background work.
    app.state.tasks = tasks.TaskBoard(data_dir, app.state.worker, app.state.recorder, app.state.knowledge, app.state.gpt2_jobs)
    app.state.tasks.qwen_preparation = app.state.qwen_preparation
    app.state.bus.listen(app.state.tasks.listen)
    registry.register_builtin()
    # Read the code excerpts now, so a broken region fails here, not on a request.
    excerpts.all_excerpts()

    _include_routers(app, Path(web_dist))

    return app


def _include_routers(app: FastAPI, web_dist: Path) -> None:
    """Register the routers that come after the access routes (`_build_app` adds those
    first), in the order a request is matched against them: the lab's own system route,
    a machine's fleet routes, each feature's, and the web app last."""
    from modellab.fine_tuning import (qwen_evaluation_routes, qwen_export_routes, qwen_prepare_routes, qwen_routes,
                                      qwen_train_routes)

    app.include_router(system_router)
    if app.state.fleet is not None:
        from modellab.fleet import peer_mount
        peer_mount.include_peer_routes(app)
    for router in (
        ngram_routes.router,
        classic_routes.router,
        model_tree_routes.router,
        remote_run_routes.router,
        edge_routes.router,
        inference_routes.router,
        interventions_routes.router,
        evaluation_routes.router,
        distil_routes.router,
        narrow_routes.router,
        hub_lesson_routes.router,
        embeddings_routes.router,
        development_routes.router,
        minilm_routes.router,
        onnx_routes.router,
        scratch_routes.router,
        knowledge_routes.router,
        thinking_routes.router,
        learn_lookup_routes.router,
        courses_routes.router,
        courses_agents.router,
        tiny_router,
        events.router,
        datasets_routes.router,
        export_routes.router,
        tokenisers_routes.router,
        kinds_routes.router,
        runs_routes.router,
        gpt2_routes.router,
        gpt2_run_routes.router,
        qwen_routes.router,
        qwen_prepare_routes.router,
        qwen_train_routes.router,
        qwen_export_routes.router,
        qwen_evaluation_routes.router,
        native_fine_tuning_router,
        chat_assets_routes.router,
        chat_run_routes.router,
        chat_export_routes.router,
        inspect_routes.router,
        model_state_routes.router,
        model_target_routes.router,
        model_tensor_routes.router,
        model_debugger_routes.router,
        model_projections_routes.router,
        model_prompt_routes.router,
        model_token_frequency_routes.router,
        chat_routes.router,
        source_routes.router,
        snippets_routes.router,
        limits_routes.router,
        settings.router,
        reset_data.router,
        deletion.router,
        fleet_controller_routes.router,
        fleet_compare.router,
        storage_routes.router,
        retention_preview_routes.router,
        locations.router,
        downloads_hub_routes.router,  # before the routes with a download id
        downloads_routes.router,
        tasks.router,
        recorder_routes.router,
        outpost_chat_routes.router,
        agents_routes.router,
        agents_mcp_routes.router,
        actor_routes.router,
        gateway_routes.router,
        agents_safety_routes.router,
        coding_runner_router,
        mcp_calls.router,
        # The MCP server for other programs; it matches only while switched on.
        mcp_endpoint.router,
        # The OpenAI-compatible API, before the web app, so no /v1 path is ever given its page.
        openai_routes.router,
    ):
        app.include_router(router)
    # Last, so every API route above is matched first.
    add_web_app(app, web_dist)
