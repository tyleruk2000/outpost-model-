"""The Inside a reply lesson's routes: what can be measured, a section's plan, one distribution, the job, saved records.

Only the two Ollama row routes that start something, `POST /ollama/look` and `POST
/ollama/jobs`, contact another program (the local Ollama, through the agents lab's guarded
client, only on the person's press and only from the lab's own page); nothing else here
contacts anything outside the lab. Only `POST /jobs` starts a process (one child for one
section); `POST /distribution` runs one forward pass in the server on the
CPU, as Explore's next-token odds do, and saves nothing. The setup and the plan read the
runs' records and the inference folder only. A record is deleted from Storage (the
`inference-record` deletion kind).
"""

import os
import threading
from typing import Annotated, Any, Literal

import torch
from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from modellab.edge import bench
from modellab.edge.host import STARTUP_SECONDS, load_average
from modellab.errors import LabError
from modellab.hosts import require_page
from modellab.inference import jobs, ollama_json, store
from modellab.training.runs import RunStore

router = APIRouter(prefix="/api/inference")
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{12}$")]
# One distribution at a time: each reads a whole save into memory.
_distribution_slot = threading.BoundedSemaphore(1)
DISTRIBUTION_PROMPT_TOKENS = 32


class Section(BaseModel):
    """One section to measure: its number, the run and step, device, threads, the prompt and its settings."""

    model_config = ConfigDict(extra="forbid", strict=True)
    section: int
    run_id: RunId
    step: int | None = Field(default=None, ge=0)
    device: Literal["cpu", "mps"] = "cpu"
    threads: int = 1
    text: str | None = Field(default=None, min_length=1, max_length=jobs.MAX_PROMPT_CHARACTERS)
    confirm_private: bool = False
    # Checked key by key against the section's own settings and caps (`jobs.check_body`).
    settings: dict[str, Any] = Field(default_factory=dict, max_length=8)


class Distribution(BaseModel):
    """One prompt's next-token scores: the run and step, and the person's prompt (or the held-back text)."""

    model_config = ConfigDict(extra="forbid", strict=True)
    run_id: RunId
    step: int | None = Field(default=None, ge=0)
    text: str | None = Field(default=None, min_length=1, max_length=jobs.MAX_PROMPT_CHARACTERS)
    confirm_private: bool = False


def _run_row(data_dir, run) -> dict:
    config = bench.run_config(data_dir, run)
    return {"run_id": run.id, "status": run.status, "steps": list(run.steps_available),
            "last_step": run.steps_available[-1], "private": bench.is_private(run),
            "dataset_id": run.config.get("dataset_id"), "tokeniser_id": run.config.get("tokeniser_id"),
            "n_layer": run.config.get("n_layer"), "n_head": run.config.get("n_head"),
            "n_embd": run.config.get("n_embd"), "block_size": run.config.get("block_size"),
            "vocab_size": config.vocab_size if config else None,
            "use_causal_mask": run.config.get("use_causal_mask", True) is not False}


SECTION_SETTINGS = {
    2: {"defaults": {}, "caps": {}},
    3: {"defaults": {"prompt_length": "32, or half the context if smaller", "max_new_tokens": 64,
                     "temperature": 0.0, "top_k": None, "seed": 0},
        "caps": {"max_new_tokens": jobs.MAX_REPLY_3, "temperature": 2.0}},
    5: {"defaults": {"prompt_length": "32, or the context if smaller", "position": "the middle of the prompt",
                     "replacement": "the next token id"}, "caps": {}},
    6: {"defaults": {"batch_sizes": list(jobs.BATCH_SIZES), "prompt_length": "64, or half the context if smaller",
                     "reply_length": "64, or half the context if smaller", "uneven_prompts": False,
                     "uneven_replies": False},
        "caps": {"prompt_length": jobs.MAX_PROMPT_6, "reply_length": jobs.MAX_REPLY_6}},
    8: {"defaults": {"settings": [dict(entry) for entry in jobs.DEFAULT_SETTINGS_8], "seeds": 16,
                     "max_new_tokens": "48, or what the context leaves", "prompt_length": "16, or a quarter of the context"},
        "caps": {"settings": jobs.MAX_SETTINGS_8, "seeds": jobs.MAX_SEEDS_8, "max_new_tokens": jobs.MAX_REPLY_8}},
    9: {"defaults": {"shape": "record", "cards": 16, "max_new_tokens": "64, or what the context leaves",
                     "temperature": 1.0, "top_k": None},
        "caps": {"cards": jobs.MAX_CARDS_9, "max_new_tokens": jobs.MAX_REPLY_9, "fields": 4,
                 "kinds": list(jobs.KINDS_9)}},
}


@router.get("/setup")
def setup(request: Request):
    """What can be measured here: devices, threads, the load now, each section's settings, limits, what is kept, the runs."""
    state = request.app.state
    data_dir = state.data_dir
    runs = [_run_row(data_dir, run) for run in RunStore(data_dir).list(read_only=True)
            if run.kind == "gpt" and run.steps_available]
    return {
        "devices": jobs.devices(), "default_device": "cpu", "threads": list(jobs.THREADS), "default_threads": 1,
        "cpu_count": os.cpu_count(), "load_average": load_average(),
        "sections": {str(number): {**entry, "repetitions": jobs.REPETITIONS.get(number)}
                     for number, entry in SECTION_SETTINGS.items()},
        "limits": {"startup_seconds": STARTUP_SECONDS, "base_seconds": jobs.BASE_SECONDS, "margin": jobs.MARGIN,
                   "max_limit_seconds": jobs.MAX_LIMIT_SECONDS, "max_prompt_characters": jobs.MAX_PROMPT_CHARACTERS},
        "kept": store.kept(data_dir),
        # `job`: the running section's ID and number, so a page opened meanwhile follows it.
        "busy": {"section": state.inference.busy(), "job": state.inference.running(),
                 "excluded": state.inference.excluded()},
        "runs": sorted(runs, key=lambda row: row["run_id"]),
        # Section 9's Ollama row: what it would ask, and its most recent job. Ollama is not asked here.
        "ollama": {"tags": list(ollama_json.TAGS), "busy": state.inference_ollama.busy(),
                   "latest": state.inference_ollama.latest(),
                   "defaults": {"cards": ollama_json.DEFAULT_CARDS, "temperature": ollama_json.DEFAULT_TEMPERATURE,
                                "num_predict": ollama_json.DEFAULT_NUM_PREDICT},
                   "caps": {"cards": ollama_json.MAX_CARDS, "temperature": ollama_json.MAX_TEMPERATURE,
                            "num_predict": ollama_json.MAX_NUM_PREDICT},
                   "instruction": ollama_json.INSTRUCTION},
    }


@router.post("/plan")
def plan(body: Section, request: Request):
    """The settings as the section will run them, its work and its time limit, before Measure. Starts nothing."""
    return jobs.plan(request.app.state.data_dir, body.model_dump())


@router.post("/distribution")
def distribution(body: Distribution, request: Request):
    """One forward pass in the server on the CPU: the prompt's tokens, the last position's scores, every token's text."""
    if not _distribution_slot.acquire(blocking=False):
        raise LabError("inference_distribution_busy", "Another distribution is being worked out.",
                       "Try again in a moment.", status=409)
    try:
        return _distribution(request.app.state.data_dir, body)
    finally:
        _distribution_slot.release()


def _distribution(data_dir, body: Distribution) -> dict:
    run, step, adapter = jobs.open_step(data_dir, body.run_id, body.step, body.confirm_private)
    model, tokeniser = adapter.model, adapter.tokeniser
    block = model.config.block_size
    if body.text is not None:
        ids, source = [int(token) for token in tokeniser.encode(body.text)], "typed"
        if not ids:
            raise LabError("inference_bad_request", "The prompt has no tokens this run's tokeniser knows.",
                           "Type another prompt.", status=422)
        ids = ids[-block:]  # the last context's worth, as Explore reads a long prompt
    else:
        rows, reason = jobs.held_back_rows(data_dir, run)
        if rows is None:
            raise LabError("inference_no_held_back", f"{reason} Type a prompt instead.",
                           "Type a prompt, or choose another run.", status=409)
        ids, source = rows[0][:min(DISTRIBUTION_PROMPT_TOKENS, block)], "held-back text"
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]))  # (1, T, V)
    last = logits[0, -1].float()  # (V,)
    if not bool(torch.isfinite(last).all()):
        raise LabError("inference_nonfinite", "The model gave a score that is not a finite number.",
                       "Choose another saved step.", status=409)
    vocab = model.config.vocab_size
    return {"run_id": run.id, "step": step, "private": bench.is_private(run), "vocab_size": vocab,
            "prompt": {"source": source, "ids": ids, "texts": [tokeniser.token_text(token) for token in ids]},
            "token_texts": [tokeniser.token_text(index) for index in range(vocab)],
            "logits": [float(value) for value in last.tolist()], "dtype": "float32", "device": "cpu"}


@router.post("/jobs")
def start(body: Section, request: Request):
    """Start one section's measurement in the background; returns the job's ID."""
    return {"job_id": request.app.state.inference.start(body.model_dump())}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, request: Request):
    """The job's state, stage, section and limit, with the saved record's ID once it has finished."""
    return request.app.state.inference.status(job_id)


@router.post("/jobs/{job_id}/stop")
def stop(job_id: str, request: Request):
    """Ask the running section to stop: its child is killed and nothing is kept."""
    return request.app.state.inference.status(job_id, stop=True)


@router.post("/ollama/look", dependencies=[Depends(require_page)])
def ollama_look(request: Request):
    """Which of the lesson's two Qwen3 tags the local Ollama has installed. Asks Ollama, so only on the person's press.

    It connects to another program, so only the lab's own page may ask (`hosts.require_page`)."""
    return request.app.state.inference_ollama.look()


class OllamaRow(BaseModel):
    """Section 9's Ollama row: the model, how many record cards, the temperature and Ollama's token limit."""

    model_config = ConfigDict(extra="forbid", strict=True)
    model: str = Field(max_length=64)
    cards: int = ollama_json.DEFAULT_CARDS
    temperature: float = ollama_json.DEFAULT_TEMPERATURE
    num_predict: int = ollama_json.DEFAULT_NUM_PREDICT


@router.post("/ollama/jobs", dependencies=[Depends(require_page)])
def ollama_start(body: OllamaRow, request: Request):
    """Ask the chosen Qwen3 model about each card, without and with the record's schema; returns the job's ID."""
    return {"job_id": request.app.state.inference_ollama.start(body.model_dump())}


@router.get("/ollama/jobs/{job_id}")
def ollama_status(job_id: str, request: Request):
    """The row's state and progress, with its result once it has finished. Asks Ollama nothing."""
    return request.app.state.inference_ollama.status(job_id)


@router.post("/ollama/jobs/{job_id}/stop")
def ollama_stop(job_id: str, request: Request):
    """Ask the row to stop after the reply being written; nothing of it is kept."""
    return request.app.state.inference_ollama.status(job_id, stop=True)


@router.get("/records")
def records(request: Request, run_id: Annotated[str | None, Query(pattern=r"^[0-9a-f]{12}$")] = None,
            step: Annotated[int | None, Query(ge=0)] = None):
    """Every saved record's summary, newest first, optionally of one run and step."""
    return store.list_records(request.app.state.data_dir, run_id=run_id, step=step)


@router.get("/records/{record_id}")
def record(record_id: str, request: Request, confirm_private: bool = False):
    """One saved record, whole: its `record.json`."""
    return store.read_record(request.app.state.data_dir, record_id, confirm_private=confirm_private)
