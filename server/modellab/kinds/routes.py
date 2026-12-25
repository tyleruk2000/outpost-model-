"""HTTP routes for model kinds: what each can train, and what a run of it would cost."""

import sys

from fastapi import APIRouter, Request
from pydantic import BaseModel

from modellab.datasets.encoded import known_tokens
from modellab.datasets.shards import sampling_plan
from modellab.errors import LabError
from modellab.fleet import run_limits
from modellab.kinds import registry
from modellab.kinds.memory import gpt_memory, scratch_memory
from modellab.tokenisers.store import ReadyTokeniser, read_ready_tokeniser
from modellab.training.embedding_input import encoder_settings, resolve_embedding_inputs
from modellab.training.loop import model_config
from modellab.training.weight_updates import weight_update_budget
from modellab.training.worker import resolve_device

router = APIRouter()


class EstimateRequest(BaseModel):
    """The settings of a run that has not started yet."""

    config: dict


@router.get("/api/kinds")
def kinds() -> list[dict]:
    """Every kind the lab can train, with what it can do, the optional views it can
    offer at best (`abilities`) and its settings form."""
    return [
        {
            "id": kind.id,
            "name": kind.name,
            "capabilities": kind.capabilities,
            "explore_panels": kind.explore_panels,
            "abilities": kind.abilities,
            "settings": kind.settings(),
        }
        for kind in registry.all()
    ]


def _ready_tokeniser(request: Request, config: dict) -> ReadyTokeniser | None:
    """The ready lab tokeniser `config` names, or None when it names
    none, or one that is missing or not ready: the form may still be being filled in,
    and starting the run checks the tokeniser properly."""
    tokeniser_id = config.get("tokeniser_id")
    if not isinstance(tokeniser_id, str):
        return None
    try:
        return read_ready_tokeniser(request.app.state.data_dir, tokeniser_id)
    except LabError:
        return None


@router.post("/api/kinds/{kind_id}/estimate")
def estimate(kind_id: str, body: EstimateRequest, request: Request) -> dict:
    """`{"parameters", "device", "disk", "data", "memory"}` for a run of this kind with `config`:
    how many parameters it will have, the device "auto" stands for at that size, the disk
    its checkpoints and snapshots will take (the kind's `disk_estimate`), and what its
    steps come to against the training text (`shards.sampling_plan`: tokens per epoch,
    and how many epochs, or for random windows how many times the text; None without a
    dataset and tokeniser). Memory accounts for named arrays, independent of saved files.
    For a GPT, `training_peak` is the estimate of its peak memory while training that a
    machine checks a sent run against (`fleet.run_limits.training_peak`), on the device
    this lab would train it on, with this machine's memory (`machine_memory_bytes`, as
    `hello` reports it); None with `memory`, and for other kinds.

    Settings the kind refuses are refused with its own error (`bad_config` for the
    GPT). The dataset is not read, so a dataset too small for the context length is
    found only when the run starts. Parameters and disk are None when the kind cannot
    say, or the tokeniser is not known yet.
    """
    kind = registry.get(kind_id)
    if kind_id == "embedding":
        settings = encoder_settings(body.config, allow_missing_bundle=True)
        result = {"parameters": None, "device": "cpu", "disk": None, "data": None, "memory": None,
                  "training_peak": None, "vocab_size": None, "embedding_input_evidence": None}
        if settings.pair_bundle_id is not None:
            inputs = resolve_embedding_inputs(request.app.state.data_dir, settings.pair_bundle_id)
            vocab_size = inputs.data.tokeniser.vocab_size
            config = settings.model_dump()
            parameters = kind.parameter_count(config, vocab_size)
            result.update(parameters=parameters, vocab_size=vocab_size, memory=scratch_memory(parameters),
                          disk=kind.disk_estimate(config, vocab_size, checkpoint_bytes=inputs.checkpoint_estimate()),
                          embedding_input_evidence=inputs.evidence)
        return result
    # Every split is taken to be long enough: only the settings are checked here.
    kind.validate(body.config, sys.maxsize, sys.maxsize)
    tokeniser = _ready_tokeniser(request, body.config)
    vocab_size = tokeniser.tokeniser.vocab_size if tokeniser else None
    if kind_id == "gpt":
        parameters, disk = kind.parameter_and_disk_estimate(
            body.config, vocab_size, tokeniser_bytes=len(tokeniser.raw) if tokeniser else 0,
        )
    else:
        count = getattr(kind, "parameter_count", None)
        parameters = count(body.config, vocab_size) if count is not None else None
        disk_estimate = getattr(kind, "disk_estimate", None)
        disk = disk_estimate(body.config, vocab_size) if disk_estimate is not None else None
    data = None
    if isinstance(body.config.get("dataset_id"), str) and isinstance(body.config.get("tokeniser_id"), str):
        tokens = known_tokens(request.app.state.data_dir, body.config["dataset_id"], body.config["tokeniser_id"],
                             location_id=body.config.get("token_location_id", "local"))
        if all(key in body.config for key in ("batch_size", "block_size", "steps")):
            data = sampling_plan(body.config, tokens)
    device = resolve_device(body.config, parameters)
    memory = peak = None
    if kind_id == "gpt" and vocab_size is not None and parameters is not None:
        measurement = (weight_update_budget(parameters, device)
                       if body.config.get("measure_weight_updates") is True else None)
        memory = gpt_memory(model_config(body.config, vocab_size), parameters, body.config["batch_size"], device,
                            weight_update_measurement=measurement)
        # The sent-run check's own function and device rule, so the two figures cannot disagree.
        peak = {**run_limits.training_peak(body.config, vocab_size, parameters),
                "machine_memory_bytes": run_limits.reported_memory_bytes()}
    return {"parameters": parameters, "device": device, "disk": disk, "data": data, "memory": memory,
            "training_peak": peak}
