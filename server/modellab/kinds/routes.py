"""HTTP routes for model kinds: what each can train, and what a run of it would cost."""

import sys

from fastapi import APIRouter, Request
from pydantic import BaseModel

from modellab.datasets.encoded import known_tokens
from modellab.datasets.shards import sampling_plan
from modellab.errors import LabError
from modellab.kinds import registry
from modellab.tokenisers.store import load_tokeniser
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


def _vocab_size(request: Request, config: dict) -> int | None:
    """The vocabulary size of the lab tokeniser `config` names, or None when it names
    none, or one that is missing or not ready: the form may still be being filled in,
    and starting the run checks the tokeniser properly."""
    tokeniser_id = config.get("tokeniser_id")
    if not isinstance(tokeniser_id, str):
        return None
    try:
        return load_tokeniser(request.app.state.data_dir, tokeniser_id).vocab_size
    except LabError:
        return None


@router.post("/api/kinds/{kind_id}/estimate")
def estimate(kind_id: str, body: EstimateRequest, request: Request) -> dict:
    """`{"parameters", "device", "disk", "data"}` for a run of this kind with `config`:
    how many parameters it will have, the device "auto" stands for at that size, the disk
    its checkpoints and snapshots will take (the kind's `disk_estimate`), and what its
    steps come to against the training text (`shards.sampling_plan`: tokens per epoch,
    and how many epochs, or for random windows how many times the text; None without a
    dataset and tokeniser).

    Settings the kind refuses are refused with its own error (`bad_config` for the
    GPT). The dataset is not read, so a dataset too small for the context length is
    found only when the run starts. Parameters and disk are None when the kind cannot
    say, or the tokeniser is not known yet.
    """
    kind = registry.get(kind_id)
    # Every split is taken to be long enough: only the settings are checked here.
    kind.validate(body.config, sys.maxsize, sys.maxsize)
    vocab_size = _vocab_size(request, body.config)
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
    return {"parameters": parameters, "device": resolve_device(body.config, parameters), "disk": disk, "data": data}
