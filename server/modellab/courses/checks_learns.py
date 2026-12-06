"""Checks for "How a model learns": a second dataset, a finished fine-tune, a model tree."""

from pydantic import BaseModel, ConfigDict, Field

from modellab.datasets.store import list_datasets
from modellab.fine_tuning import NATIVE_MARKER
from modellab.model_tree.build import list_trees

from .checks import register


class DatasetsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_count: int = Field(ge=1, le=20)


@register("datasets_ready", DatasetsParams)
def datasets_ready(state, params: DatasetsParams) -> dict:
    """At least `min_count` finished datasets."""
    ready = [dataset for dataset in list_datasets(state.data_dir) if dataset.status == "ready"]
    if len(ready) >= params.min_count:
        newest = ready[0]
        return {"passed": True, "says": f"Found {len(ready):,} finished datasets; the newest is “{newest.name}”.",
                "found": {"kind": "dataset", "id": newest.id, "name": newest.name}}
    return {"passed": False, "says": f"The lab holds {len(ready):,} finished dataset{'' if len(ready) == 1 else 's'}; this step asks for {params.min_count:,}."}


class FineTuneParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min_steps: int = Field(default=1, ge=1)


@register("fine_tune_finished", FineTuneParams)
def fine_tune_finished(state, params: FineTuneParams) -> dict:
    """A finished fine-tune of a saved lab GPT (Train → Fine-tune a saved model) of at least `min_steps` updates."""
    runs = [run for run in state.worker.store.list(read_only=True) if run.kind == "gpt" and NATIVE_MARKER in run.config]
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


@register("model_tree_ready")
def model_tree_ready(state, params) -> dict:
    """A saved model tree, grown from a finished fine-tune."""
    trees = list_trees(state.data_dir)
    if trees:
        tree = trees[0]
        return {"passed": True, "says": f"Found a model tree grown from fine-tune {tree['fine_tune_run']}, with an adapter of rank {tree['rank']}.",
                "found": {"kind": "model-tree", "id": tree["id"], "private": tree["private"]}}
    return {"passed": False, "says": "The lab holds no model tree yet."}
