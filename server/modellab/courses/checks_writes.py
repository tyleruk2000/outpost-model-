"""Checks for "How a language model writes": a dataset, a tokeniser, a finished run."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from modellab.datasets.store import list_datasets
from modellab.fine_tuning import NATIVE_MARKER
from modellab.tokenisers.store import list_tokenisers

from .checks import fresh_says, made_since, register

TYPE_NAMES = {"char": "character", "word": "whole-word", "bpe": "byte-pair"}


@register("dataset_ready")
def dataset_ready(state, params) -> dict:
    """Any dataset that finished building."""
    ready = [dataset for dataset in list_datasets(state.data_dir) if dataset.status == "ready"]
    if not ready:
        return {"passed": False, "says": "The lab holds no finished dataset yet."}
    newest = ready[0]
    return {"passed": True, "says": f"Found the dataset “{newest.name}”.",
            "found": {"kind": "dataset", "id": newest.id, "name": newest.name}}


class TokeniserParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["char", "word", "bpe"] | None = None
    vocab_size: int | None = Field(default=None, ge=2)


@register("tokeniser_ready", TokeniserParams)
def tokeniser_ready(state, params: TokeniserParams) -> dict:
    """A ready tokeniser of the asked type and vocabulary size."""
    ready = [tok for tok in list_tokenisers(state.data_dir) if tok.status == "ready"]
    wanted = [tok for tok in ready if params.type is None or tok.type == params.type]
    exact = [tok for tok in wanted if params.vocab_size is None or tok.vocab_size == params.vocab_size]
    kind = TYPE_NAMES[params.type] if params.type else ""
    asked = " ".join(part for part in (kind, "tokeniser") if part)
    if params.vocab_size is not None:
        asked += f" with a vocabulary of {params.vocab_size:,}"
    if exact:
        found = exact[0]
        return {"passed": True, "says": f"Found a {TYPE_NAMES.get(found.type, found.type)} tokeniser with a vocabulary of {found.vocab_size:,}.",
                "found": {"kind": "tokeniser", "id": found.id, "type": found.type, "vocab_size": found.vocab_size}}
    if wanted:
        sizes = ", ".join(f"{tok.vocab_size:,}" for tok in wanted[:5])
        says = f"No {asked} yet. The {kind or 'ready'} tokenisers here have vocabularies of {sizes}."
        if params.type == "bpe" and params.vocab_size is not None and all(tok.vocab_size < params.vocab_size for tok in wanted):
            # bpe.py BPETokeniser.train stops early once no pair of neighbouring pieces occurs twice.
            says += " Byte-pair fitting stops early when no pair of neighbouring pieces occurs twice, so a short text gives fewer entries than asked: fit it on a longer dataset, such as the built-in sample."
        return {"passed": False, "says": says}
    return {"passed": False, "says": f"No {asked} yet."}


class RunParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_steps: int = Field(ge=1)


@register("run_finished", RunParams, fresh=True)
def run_finished(state, params: RunParams, since=None) -> dict:
    """The newest finished GPT run trained from scratch that has a saved step, with at least
    `min_steps` updates.

    Only the newest counts: the lessons' live views read the newest run, so an older
    long run must not pass "train for longer" while a newer short one is what they use.
    A fine-tune (Train, Fine-tune a saved model) is not a run trained from scratch, and a
    run whose saved steps were all deleted has nothing for those views to read, so neither
    counts: the same choice as the web's (`web/src/features/courses/labData.ts` `pickLab`).
    With `since` (a build's do-it), only a run started since then counts.
    """
    every = [run for run in state.worker.store.list(read_only=True)  # newest first
             if run.kind == "gpt" and NATIVE_MARKER not in run.config]
    runs = every if since is None else [run for run in every if made_since(run.created_at, since)]
    finished = [run for run in runs if run.status == "finished" and run.steps_available]
    if since is not None and not runs and any(run.status == "finished" for run in every):
        return {"passed": False, "says": f"Your finished runs were all started before this lesson. {fresh_says(since)}"}
    if finished and finished[0].step >= params.min_steps:
        run = finished[0]
        return {"passed": True, "says": f"Found your newest finished run, of {run.step:,} updates.",
                "found": {"kind": "run", "id": run.id, "step": run.step}}
    if finished:
        return {"passed": False, "says": f"Your newest finished run has {finished[0].step:,} updates; this step asks for at least {params.min_steps:,}."}
    training = [run for run in runs if run.status in ("running", "queued", "paused")]
    if training:
        return {"passed": False, "says": f"A run is still {training[0].status}, at update {training[0].step:,}. Check again when it has finished."}
    if any(run.status == "finished" for run in runs):
        return {"passed": False, "says": "Your finished runs have no saved step left to read: their saved steps were deleted. Train a new run."}
    return {"passed": False, "says": "The lab holds no finished run yet."}
