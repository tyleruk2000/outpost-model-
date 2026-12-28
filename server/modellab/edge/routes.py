"""The speed, size and quality lesson's routes: what can be benched, the disk before Start, the job, saved benches.

Nothing here contacts anything outside the lab or starts a process except `POST
/benches`, which starts one bench job (its children start one at a time), and `POST
/ollama-reference`, which times one reply in the local Ollama (`ollama_reference.py`)
and is sent only from the person's button. The overview and the plan read the runs'
records and the edge folder only. A bench is deleted from
Storage (the `edge-bench` deletion kind).
"""

import os
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.edge import bench, host, protocol, store, variants
from modellab.hosts import require_page
from modellab.training.runs import RunStore

router = APIRouter(prefix="/api/edge")
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]


class Reference(BaseModel):
    """One reply to time in the local Ollama: the model's full local tag and the person's prompt."""

    model_config = ConfigDict(extra="forbid", strict=True)
    model: str = Field(min_length=1, max_length=256)
    prompt: str = Field(min_length=1, max_length=bench.MAX_PROMPT_CHARACTERS)


class Start(BaseModel):
    """One bench: one to three runs (the first followed), its step, the device, threads and prompt."""

    model_config = ConfigDict(extra="forbid", strict=True)
    run_ids: list[RunId] = Field(min_length=1, max_length=bench.MAX_RUNS)
    step: int | None = Field(default=None, ge=0)
    device: Literal["cpu", "mps"] = "cpu"
    # A strict whole number, then 1 or 4 (`bench.check_body`): `Literal[1, 4]` would take
    # `true` and `4.0` as equal to 1 and 4.
    threads: Annotated[int, Field(strict=True)] = 1
    prompt: str | None = Field(default=None, max_length=bench.MAX_PROMPT_CHARACTERS)
    confirm_private: bool = False


def _run_row(data_dir, run) -> dict:
    config = bench.run_config(data_dir, run)
    return {"run_id": run.id, "status": run.status, "steps": list(run.steps_available),
            "last_step": run.steps_available[-1], "private": bench.is_private(run),
            "dataset_id": run.config.get("dataset_id"), "tokeniser_id": run.config.get("tokeniser_id"),
            "n_layer": run.config.get("n_layer"), "n_head": run.config.get("n_head"),
            "n_embd": run.config.get("n_embd"), "block_size": run.config.get("block_size"),
            "vocab_size": config.vocab_size if config else None,
            "f32_bytes": variants.worked_out_bytes(config, "f32") if config else None}


@router.get("/overview")
def overview(request: Request):
    """What can be benched here: devices, engines, cores, limits, what is kept, and the saved GPT runs."""
    state = request.app.state
    data_dir = state.data_dir
    # Newest first, as the run store lists them: the screen benches the first by default.
    runs = [_run_row(data_dir, run) for run in RunStore(data_dir).list(read_only=True)
            if run.kind == "gpt" and run.steps_available]
    return {
        "devices": bench.devices(), "default_device": "cpu",
        "threads": list(bench.THREADS), "default_threads": 1, "cpu_count": os.cpu_count(),
        "engines": {"supported": variants.supported_engines(), "chosen": variants.engine()},
        "variants": [{"id": variant.id, "label": variant.label, "stores": variant.stores,
                      "computes_in": variant.computes_in, "deprecated": variant.deprecated,
                      "available": variants.unavailable_reason(variant.id) is None,
                      "reason": variants.unavailable_reason(variant.id)} for variant in variants.VARIANTS],
        "limits": {"max_runs": bench.MAX_RUNS, "max_new_tokens": bench.MAX_NEW_TOKENS,
                   "max_prompt_characters": bench.MAX_PROMPT_CHARACTERS, "repetitions": bench.REPETITIONS,
                   "warm_replies": bench.WARM_REPLIES, "max_weight_bytes": protocol.MAX_WEIGHT_BYTES,
                   "max_benches": store.MAX_BENCHES, "max_bytes": store.MAX_BYTES,
                   "startup_seconds": host.STARTUP_SECONDS, "quality_max_seconds": bench.QUALITY_MAX_SECONDS,
                   "timing_max_seconds": bench.TIMING_MAX_SECONDS},
        "kept": store.kept(data_dir),
        "busy": {"bench": state.edge.busy(), "excluded": state.edge.excluded()},
        "runs": runs,
    }


@router.get("/plan")
def plan(request: Request, run_ids: Annotated[list[RunId], Query(min_length=1, max_length=bench.MAX_RUNS)]):
    """The disk a bench of these runs would write, worked out from the shapes, before Start."""
    return bench.plan(request.app.state.data_dir, run_ids)


@router.post("/benches")
def start(body: Start, request: Request):
    """Start one bench in the background; returns the job's ID."""
    return {"job_id": request.app.state.edge.start(body.model_dump())}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, request: Request):
    """The job's state and progress, with the saved bench's ID once it has finished."""
    return request.app.state.edge.status(job_id)


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str, request: Request):
    """Ask the running bench to stop: its current child is killed and nothing it made is kept."""
    return request.app.state.edge.status(job_id, cancel=True)


@router.get("/benches")
def benches(request: Request):
    """Every saved bench's summary, newest first."""
    return store.list_benches(request.app.state.data_dir)


@router.get("/benches/{bench_id}")
def saved(bench_id: str, request: Request, confirm_private: bool = False):
    """One saved bench, whole: its `bench.json`."""
    return store.read_bench(request.app.state.data_dir, bench_id, confirm_private=confirm_private)


@router.post("/ollama-reference", dependencies=[Depends(require_page)])
def ollama_reference(body: Reference, request: Request):
    """Time one reply in the local Ollama, as Ollama reports it, beside the lab's own clock. Saves nothing.

    It connects to another program, so only the lab's own page may ask (`hosts.require_page`)."""
    return request.app.state.edge_ollama.time_reply(body.model, body.prompt)
