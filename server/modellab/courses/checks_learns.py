"""Checks for "How a model learns": a second dataset, a finished fine-tune, a model tree."""

from pydantic import BaseModel, ConfigDict, Field

from modellab.datasets.store import list_datasets
from modellab.fine_tuning import NATIVE_MARKER
from modellab.model_tree.build import list_trees

from .checks import fresh_says, made_since, register


class DatasetsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_count: int = Field(ge=1, le=20)


@register("datasets_ready", DatasetsParams, fresh=True)
def datasets_ready(state, params: DatasetsParams, since=None) -> dict:
    """At least `min_count` finished datasets; with `since`, one of them made since then."""
    ready = [dataset for dataset in list_datasets(state.data_dir) if dataset.status == "ready"]
    new = [dataset for dataset in ready if made_since(dataset.created_at, since)]
    if len(ready) >= params.min_count and since is not None and not new:
        return {"passed": False, "says": f"The lab holds {len(ready):,} finished datasets, all made before this lesson. {fresh_says(since)}"}
    if len(ready) >= params.min_count:
        newest = new[0]
        return {"passed": True, "says": f"Found {len(ready):,} finished datasets; the newest is “{newest.name}”.",
                "found": {"kind": "dataset", "id": newest.id, "name": newest.name}}
    return {"passed": False, "says": f"The lab holds {len(ready):,} finished dataset{'' if len(ready) == 1 else 's'}; this step asks for {params.min_count:,}."}


class FineTuneParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_steps: int = Field(default=1, ge=1)


@register("fine_tune_finished", FineTuneParams, fresh=True)
def fine_tune_finished(state, params: FineTuneParams, since=None) -> dict:
    """A finished fine-tune of a saved lab GPT (Train → Fine-tune a saved model) of at least
    `min_steps` updates; with `since`, one started since then."""
    every = [run for run in state.worker.store.list(read_only=True) if run.kind == "gpt" and NATIVE_MARKER in run.config]
    runs = every if since is None else [run for run in every if made_since(run.created_at, since)]
    if since is not None and every and not runs:
        return {"passed": False, "says": f"Your fine-tunes were all started before this lesson. {fresh_says(since)}"}
    done = [run for run in runs if run.status == "finished" and run.step >= params.min_steps]
    if done:
        run = done[0]
        return {"passed": True, "says": f"Found a finished fine-tune of {run.step:,} updates.",
                "found": {"kind": "run", "id": run.id, "step": run.step}}
    busy = [run for run in runs if run.status in ("running", "queued", "paused")]
    if busy:
        return {"passed": False, "says": f"A fine-tune is still {busy[0].status}, at update {busy[0].step:,}. Check again when it has finished."}
    if runs:
        return {"passed": False, "says": f"Your newest fine-tune is {runs[0].status}, at update {runs[0].step:,}; this step asks for a finished one of at least {params.min_steps:,}."}
    return {"passed": False, "says": "The lab holds no fine-tune yet."}


@register("model_tree_ready", fresh=True)
def model_tree_ready(state, params, since=None) -> dict:
    """A saved model tree, grown from a finished fine-tune; with `since`, one grown since then."""
    every = list_trees(state.data_dir)
    trees = [tree for tree in every if made_since(tree.get("made_at"), since)]
    if since is not None and every and not trees:
        return {"passed": False, "says": f"Your model trees were all grown before this lesson. {fresh_says(since)}"}
    if trees:
        tree = trees[0]
        return {"passed": True, "says": f"Found a model tree grown from fine-tune {tree['fine_tune_run']}, with an adapter of rank {tree['rank']}.",
                "found": {"kind": "model-tree", "id": tree["id"], "private": tree["private"]}}
    return {"passed": False, "says": "The lab holds no model tree yet."}


class RunsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_count: int = Field(ge=1, le=20)


@register("scratch_runs_finished", RunsParams)
def scratch_runs_finished(state, params: RunsParams) -> dict:
    """At least `min_count` finished GPT runs trained from scratch, each with a saved step:
    the runs course 2 compares (`web/src/features/courses/labData.ts` `pickLab`, `scratchRuns`)."""
    runs = [run for run in state.worker.store.list(read_only=True)  # newest first
            if run.kind == "gpt" and NATIVE_MARKER not in run.config and run.status == "finished" and run.steps_available]
    if len(runs) >= params.min_count:
        return {"passed": True, "says": f"Found {len(runs):,} finished runs trained from scratch; the newest has {runs[0].step:,} updates.",
                "found": {"kind": "run", "id": runs[0].id, "step": runs[0].step}}
    held = "no finished run" if not runs else "one finished run" if len(runs) == 1 else f"{len(runs):,} finished runs"
    return {"passed": False, "says": f"The lab holds {held} trained from scratch; this step asks for {params.min_count:,}."}
