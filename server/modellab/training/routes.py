"""HTTP routes for training runs (list, start or queue, watch, pause, resume, stop,
continue and delete), one training step taken apart, and guided experiments."""

from dataclasses import asdict
from typing import Any, Literal

from fastapi import APIRouter, Request, Body, Query
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from fastapi.exceptions import RequestValidationError
from modellab.fine_tuning.gpt2_run_routes import RunActionRoute

from modellab import hardware, locations
from modellab.datasets import provenance
from modellab.datasets.store import get_dataset
from modellab.errors import LabError
from modellab.fleet import received
from modellab.kinds import registry
from modellab.tokenisers.store import get_tokeniser
from modellab.training import experiments, one_step
from modellab.training.environment import read_environment, record_environment
from modellab.training.experiments import ExperimentStore
from modellab.training.lesson import LESSON_MARKER, LESSON_VERSION
from modellab.training.runs import RunStore
from modellab.training.schedule import FINAL_FRACTION, lr_at
from modellab.training.worker import NewRun as WorkerRun
from modellab.training.worker import TrainingWorker, admit_run, check_can_train

router = APIRouter()


class NewRun(BaseModel):
    """What to train: a run of model kind `kind` with its settings."""

    kind: str
    config: dict


class NewTrainingLessonRun(BaseModel):
    """The saved inputs for the lesson. The run settings are fixed."""

    model_config = ConfigDict(extra="forbid", strict=True)
    dataset_id: str = Field(min_length=1)
    tokeniser_id: str = Field(min_length=1)


class CarryOn(BaseModel):
    """Where to carry a run on from: its latest full checkpoint, the only step allowed."""

    step: int | None = None  # None: the latest full checkpoint
    confirm_private: bool = Field(default=False, strict=True)


class Weight(BaseModel):
    """One weight of the model: a parameter's name and the weight's index in it."""

    parameter: str
    index: list[int]


class OneStep(BaseModel):
    """Which step to take apart: from which full checkpoint (None: fresh weights), on
    which batches (`seed` None: the ones the run itself would draw next), how many
    steps, and which weight's update to write out."""

    step: int | None = None
    seed: int | None = Field(default=None, ge=0, le=2**62)
    steps: int = Field(default=1, ge=1, le=one_step.MAX_STEPS)
    weight: Literal["largest"] | Weight = "largest"


class NewExperiment(BaseModel):
    """Which guided experiment to start, on which dataset and tokeniser(s), with
    `overrides` applied to both runs (a number of steps, say)."""

    catalogue_id: str
    dataset_id: str
    tokeniser_id: str
    # The variant's tokeniser, for an experiment that compares two (its `needs` says so).
    variant_tokeniser_id: str | None = None
    variant_location_id: str | None = None
    overrides: dict = Field(default_factory=dict)


def _store(request: Request) -> RunStore:
    """The app's run store, which reads and writes the runs' files."""
    return request.app.state.worker.store


def _worker(request: Request) -> TrainingWorker:
    """The app's training worker, which runs one training run at a time."""
    return request.app.state.worker


def _run(request: Request, run_id: str) -> dict:
    """The stored run as JSON, with its status, latest step and checkpoint steps, and
    `sent_by`: `{"name"}` of the control lab that sent it here, or None (fleet/received.py)."""
    run = asdict(_store(request).get(run_id))
    name = received.sender(request.app.state.data_dir, run_id)
    return {**run, "sent_by": {"name": name} if name is not None else None}


@router.get("/api/runs")
def runs(request: Request, read_only: bool = False) -> list[dict]:
    """Every run, newest first. Read-only metadata leaves interrupted weight operations
    untouched. `sent_by` as in `_run`."""
    sent = received.senders(request.app.state.data_dir)
    return [{**asdict(run), "sent_by": {"name": sent[run.id]} if run.id in sent else None}
            for run in _store(request).list(read_only=read_only)]


@router.post("/api/runs")
def new_run(body: NewRun, request: Request) -> dict:
    """Check the settings, store the run and start training it, or queue it (status
    "queued", with its `queue_position`) while another run trains.

    Everything is checked before the run's directory is made, so a refused run leaves
    nothing behind. Refused with `queue_full` when the queue has no room.
    """
    if body.kind == "gpt2_lora" or "gpt2_product" in body.config:
        from modellab.fine_tuning.gpt2_training import unavailable
        raise unavailable()
    _reject_lesson_marker(body.config)
    return _admit_run(request, body.kind, body.config)


def _reject_lesson_marker(config: dict) -> None:
    if LESSON_MARKER in config:
        raise LabError("bad_config", "The training lesson sets its own run marker.",
                       "Start the guided training lesson from Train.", status=422)


def _admit_run(request: Request, kind: str, config: dict) -> dict:
    """Prepare the inputs and check room again when claiming a queue slot."""
    run = admit_run(_worker(request), kind, config, prepare=check_can_train)
    if run.kind == "gpt":
        _record_environment(request, run.id)
    return _run(request, run.id)


def _record_environment(request: Request, run_id: str) -> None:
    """Write the GPT run's environment record, "when the run was queued" (see
    `training/environment.py`). A failure is logged and leaves the run as it is."""
    record_environment(request.app.state.data_dir, run_id, threads=request.app.state.threads,
                       lock=_worker(request)._changed)


@router.post("/api/training-lesson/runs")
def start_training_lesson(body: NewTrainingLessonRun, request: Request) -> dict:
    """Start or queue one Tiny GPT lesson on a dataset and its own saved tokeniser."""
    _worker(request).check_queue_room()
    data_dir = request.app.state.data_dir
    get_dataset(data_dir, body.dataset_id)
    tokeniser = get_tokeniser(data_dir, body.tokeniser_id)
    if tokeniser.dataset_id != body.dataset_id:
        raise LabError("tokeniser_dataset_mismatch", "That tokeniser was fitted on a different dataset.",
                       "Choose a tokeniser fitted on the selected dataset.", status=409)
    # The ordinary input path also checks that the tokeniser is ready.
    settings = registry.get("gpt").settings()
    # The strict lesson's own marker has always required step zero.
    defaults = {field["name"]: field["default"] for field in settings["fields"] if field["name"] != "save_initial"}
    config = {
        **defaults, **settings["presets"]["tiny"], **body.model_dump(), LESSON_MARKER: LESSON_VERSION,
        "device": "cpu", "batch_size": 4, "block_size": 64, "steps": 24, "warmup_steps": 4,
        "eval_interval": 12, "checkpoint_interval": 12, "snapshot_interval": 0,
    }
    return _admit_run(request, "gpt", config)


@router.get("/api/runs/{run_id}")
def run(run_id: str, request: Request) -> dict:
    """One run: its settings, status, latest step, error and checkpoint steps, and
    `environment`: the record of a GPT run's environment when it was queued, or None
    for a run made before the record existed or of another kind ("not recorded")."""
    stored = _run(request, run_id)
    gpt = stored["kind"] == "gpt"
    return {**stored, "environment": read_environment(request.app.state.data_dir, run_id) if gpt else None}


@router.get("/api/runs/{run_id}/metrics")
def metrics(run_id: str, request: Request) -> dict:
    """Every `run.step` row as `steps` and every `run.eval` row as `evals`, in order, and
    `saved`: every step the run reported saving, as a checkpoint or a snapshot.

    The rows stay when a saved file is later deleted or removed by checkpoint retention
    (carrying a run on drops the rows after its step, and saves them again), so a step
    in `saved` with no file is one that was saved and is no longer there.
    """
    store = _store(request)
    run = store.get(run_id, measure=False)
    rows = store.read_metrics(run_id)

    def reported(kind: str) -> list[int]:
        return sorted({row["step"] for row in rows if row.get("type") == kind and type(row.get("step")) is int})

    result = {
        "steps": [row for row in rows if row.get("type") == "run.step"],
        "evals": [row for row in rows if row.get("type") == "run.eval"],
        "saved": {"checkpoints": reported("run.checkpoint"), "snapshots": reported("run.snapshot")},
    }
    if run.kind in {"embedding", "minilm"}:
        result["embedding_evals"] = [row for row in rows if row.get("type") == "run.embedding_eval"]
    return result


@router.get("/api/runs/{run_id}/losses")
def losses(run_id: str, request: Request) -> dict:
    """The run's losses alone, for comparing runs: each step's `{"step", "loss"}`, each
    evaluation's `{"step", "train_loss", "val_loss", "sample"}` (no layer statistics),
    and `tokens_per_step` (batch size times context length; None for a kind without
    them), to put runs on a tokens-seen axis."""
    store = _store(request)
    run = store.get(run_id, measure=False)
    if run.kind == "gpt2_lora":
        from modellab.kinds.gpt2_kind import dedicated_reader_required
        raise dedicated_reader_required()
    if run.kind == "chat_tuning":
        from modellab.kinds.chat_tuning_kind import dedicated_reader_required
        raise dedicated_reader_required()
    if run.kind in {"embedding", "minilm"}:
        raise LabError("ability_unavailable", "An encoder cannot supply next-token loss or samples.",
                       f"Open Evaluate in Embeddings for run {run_id}.")
    config = run.config
    rows = store.read_metrics(run_id)
    batch_size, block_size = config.get("batch_size"), config.get("block_size")
    return {
        "steps": [{"step": row["step"], "loss": row["loss"]} for row in rows if row.get("type") == "run.step"],
        "evals": [
            {key: row.get(key) for key in ("step", "train_loss", "val_loss", "sample")}
            for row in rows
            if row.get("type") == "run.eval"
        ],
        "tokens_per_step": batch_size * block_size if batch_size and block_size else None,
    }


@router.get("/api/runs/{run_id}/hardware")
def run_hardware(run_id: str, request: Request) -> list[dict]:
    """The run's `run.hardware` rows, in order, thinned evenly to at most
    `hardware.MAX_ROWS`; none for a run trained before they were recorded."""
    return hardware.thin(_store(request).read_hardware(run_id))


@router.get("/api/runs/{run_id}/phases")
def run_phases(run_id: str, request: Request) -> list[dict]:
    """Every measured interval. Keep all durations so shares and step averages are exact."""
    return _store(request).read_hardware(run_id, "run.phases")


# More steps than this are drawn from evenly spaced steps plus the schedule's turning
# points; a chart a few hundred pixels wide cannot show more.
PREVIEW_POINTS = 1_000


@router.get("/api/schedule/preview")
def schedule_preview(
    learning_rate: float = Query(gt=0, le=1),
    warmup_steps: int = Query(ge=0, le=100_000),
    steps: int = Query(ge=1, le=100_000),
) -> dict:
    """The learning rate a run with these settings would use at each training step, from
    `lr_at`, the function the training loop calls, so a preview cannot drift from a run.

    Steps run from 1, as in the loop. Up to `PREVIEW_POINTS` steps every step is given;
    beyond that, evenly spaced steps plus step 1, the end of warm-up, the step after it
    and the last step (`sampled` is then true). Reads nothing and changes nothing.
    """
    if steps <= PREVIEW_POINTS:
        chosen = range(1, steps + 1)
    else:
        spaced = {1 + round(i * (steps - 1) / (PREVIEW_POINTS - 1)) for i in range(PREVIEW_POINTS)}
        turning = {step for step in (1, warmup_steps, warmup_steps + 1, steps) if 1 <= step <= steps}
        chosen = sorted(spaced | turning)
    points = [{"step": step, "lr": lr_at(step, base_lr=learning_rate, warmup_steps=warmup_steps, total_steps=steps)}
              for step in chosen]
    return {"points": points, "sampled": steps > PREVIEW_POINTS, "final_fraction": FINAL_FRACTION}


@router.get("/api/hardware")
def live_hardware(request: Request) -> dict:
    """One reading of the machine now, for the header's meter: the active run's latest
    sample, with its `run_id`, `device` and `step`, while one trains; otherwise a fresh
    reading with those None (see `TrainingWorker.live_hardware`)."""
    return _worker(request).live_hardware()


@router.post("/api/runs/{run_id}/pause")
def pause(run_id: str, request: Request) -> dict:
    """Pause the run after the step it is on."""
    _worker(request).pause(run_id)
    return _run(request, run_id)


@router.post("/api/runs/{run_id}/resume")
def resume(run_id: str, request: Request) -> dict:
    """Let a paused run carry on."""
    _worker(request).resume(run_id)
    return _run(request, run_id)


@router.post("/api/runs/{run_id}/stop")
def stop(run_id: str, request: Request) -> dict:
    """Ask the run to save and stop; it is "stopped" once it has (watch for `run.status`).
    A queued run is taken out of the queue, as "stopped", at once."""
    _worker(request).stop(run_id)
    return _run(request, run_id)


def carry_on(run_id: str, request: Request, body: Any = Body(default=None)) -> dict:
    """Carry an interrupted, stopped or failed run on from its last full checkpoint, or
    queue it to carry on when its turn comes while another run trains.

    A snapshot step is refused with `needs_full_checkpoint`: it has no optimiser state.
    """
    if _store(request).get(run_id,measure=False).kind == "gpt2_lora":
        from modellab.fine_tuning.gpt2_contracts import ContinueRequest
        from modellab.fine_tuning.gpt2_run_routes import service
        try:product=ContinueRequest.model_validate(body)
        except ValidationError as error:raise RequestValidationError(error.errors()) from error
        return asdict(service(request).continue_run(run_id,product))
    try:body=CarryOn.model_validate(body) if body is not None else None
    except ValidationError as error:
        from modellab.errors import _field_name
        problems = "; ".join(f"{_field_name(item['loc'])}: {item['msg']}" for item in error.errors())
        raise LabError("invalid_request", f"The request was not valid ({problems}).",
                       "Correct the fields named and try again.", status=422) from error
    _worker(request).start(run_id, resume=True, step=body.step if body else None,
                           confirm_private=body.confirm_private if body else False)
    return _run(request, run_id)


router.add_api_route("/api/runs/{run_id}/continue",carry_on,methods=["POST"],route_class_override=RunActionRoute)


@router.post("/api/runs/{run_id}/one-step")
def take_one_step(run_id: str, body: OneStep, request: Request) -> dict:
    """Take `steps` training steps in memory from a full checkpoint (or fresh weights)
    and report the last one stage by stage: the batch, the forward pass, the gradients,
    one weight's AdamW update written out, and the loss after. Nothing is written to
    the run. A snapshot step is refused with `needs_full_checkpoint`.

    The stepped model is kept in memory, so asking for one more step takes only that one."""
    weight = body.weight if isinstance(body.weight, str) else body.weight.model_dump()
    return one_step.one_step(
        request.app.state.data_dir,
        run_id,
        body.step,
        body.seed,
        body.steps,
        weight,
        training_shares_generator=_worker(request).shares_cpu_generator,
    )


@router.get("/api/runs/{run_id}/trained-on")
def run_trained_on(run_id: str, request: Request) -> dict:
    """What a run trained on, and whether its dataset and tokeniser are still exactly that."""
    run = _store(request).get(run_id, measure=False)
    if run.kind == "gpt2_lora":
        from modellab.kinds.gpt2_kind import dedicated_reader_required
        raise dedicated_reader_required()
    if run.kind == "chat_tuning":
        from modellab.kinds.chat_tuning_kind import dedicated_reader_required
        raise dedicated_reader_required()
    if run.kind in {"embedding", "minilm"}:
        raise LabError("ability_unavailable", "An encoder trains on its saved passage and question bundle.",
                       f"Open the corpus for run {run_id} in Embeddings.")
    return {"run_id": run.id, **provenance.check_trained_on(request.app.state.data_dir, run.config, run.step)}


# A run, or only its snapshots, is deleted through the shared preview and confirmation,
# `/api/deletions/run/<id>` and `/api/deletions/run-snapshots/<id>` (deletion_run_kinds.py).
# The direct DELETE routes here, which skipped the preview, were removed on 18 December 2026.


# Guided experiments


@router.get("/api/experiments/catalogue")
def catalogue(request: Request) -> list[dict]:
    """Every guided experiment the lab offers, with its two runs' changes to the Tiny preset."""
    entries = list(experiments.CATALOGUE)
    if len(locations.list_locations(request.app.state.data_dir)) > 1:
        entries.append(experiments.STORAGE_PAIR)
    return [dict(entry) for entry in entries]


@router.post("/api/experiments")
def new_experiment(body: NewExperiment, request: Request) -> dict:
    """Start a guided experiment: create its baseline and variant runs, tagged with it,
    and queue them in that order (the baseline starts at once if nothing trains).

    Both runs' settings are checked before either is made; if either is refused,
    nothing is created. Returns the experiment's record with `runs`, the two runs.
    """
    _reject_lesson_marker(body.overrides)
    entry = experiments.find(body.catalogue_id)
    if "variant_tokeniser" in entry["needs"] and body.variant_tokeniser_id is None:
        raise LabError(
            "variant_tokeniser_needed",
            f"The experiment {entry['title']!r} compares two tokenisers, so it needs a second one for the variant.",
            "Choose a tokeniser for the variant (a byte-pair one, to compare with characters).",
        )
    worker = _worker(request)
    worker.check_queue_room(2)
    data_dir = request.app.state.data_dir
    configs = experiments.build_configs(
        entry, body.dataset_id, body.tokeniser_id, body.variant_tokeniser_id, body.overrides, body.variant_location_id
    )
    if "variant_location" in entry["needs"]:
        storage = locations.location_status(data_dir, body.variant_location_id)
        if not storage["connected"]:
            raise LabError("location_offline", f"The storage location {storage['name']!r} is disconnected.",
                           "Reconnect the folder before starting this pair.", 409)
    # Share one reader only when the dataset, tokeniser and token placement agree.
    baseline_inputs = check_can_train(data_dir, experiments.KIND, configs[0])
    same_text = all(configs[1].get(key) == configs[0].get(key) for key in ("tokeniser_id", "token_location_id"))
    variant_inputs = check_can_train(data_dir, experiments.KIND, configs[1], baseline_inputs if same_text else None)

    # The record is written first, naming the runs about to be made, so no run ever
    # carries the tag of an experiment that cannot be found.
    store = ExperimentStore(data_dir)
    experiment_id = store.new_id()
    run_ids = [RunStore.new_id(), RunStore.new_id()]
    record = store.record(experiment_id, entry, run_ids)
    new_runs = [
        WorkerRun(
            experiments.KIND,
            config,
            built,
            experiment={"id": experiment_id, "name": entry["title"], "role": role},
            run_id=run_id,
        )
        for config, built, role, run_id in zip(
            configs, (baseline_inputs, variant_inputs), ("baseline", "variant"), run_ids, strict=True
        )
    ]
    try:
        runs = worker.create_runs(new_runs)
    except Exception:
        store.remove(experiment_id)  # neither run was made
        raise
    for made in runs:
        if made.kind == "gpt":
            _record_environment(request, made.id)
    return {**record, "runs": [_run(request, run.id) for run in runs]}


@router.get("/api/experiments")
def experiments_started(request: Request) -> list[dict]:
    """Every experiment started, newest first."""
    return ExperimentStore(request.app.state.data_dir).list()


@router.get("/api/experiments/{experiment_id}")
def experiment(experiment_id: str, request: Request) -> dict:
    """One experiment's record, with `runs`: those of its runs that still exist, in order."""
    record = ExperimentStore(request.app.state.data_dir).get(experiment_id)
    runs = []
    for run_id in record["run_ids"]:
        try:
            runs.append(_run(request, run_id))
        except LabError as error:
            if error.code != "run_not_found":
                raise
    return {**record, "runs": runs}
