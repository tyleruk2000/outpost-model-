"""The person's saved adapters, by the kind of run that made them, each assessed by its
kind's recipe. Lists only identities and step numbers: no adapter file is opened (a Mistral
run's own report is read, bounded, for its saved steps), no example text or run name is read, and one store that cannot be read does not hide the others. Each store
lists at most `MAX_LISTED`, in the order it gives them (runs and model trees newest first),
and says how many it left out."""
from dataclasses import replace
import logging

from modellab.model_tree import build as model_tree

from . import eligibility, lab_adapters
from .rules import Rules, load

log = logging.getLogger(__name__)
UNREADABLE_RUNS = "The saved runs could not be read."
UNREADABLE_TREES = "The saved model trees could not be read."
UNREADABLE_QWEN = "The saved own-example runs could not be read."
UNREADABLE_MISTRAL = "The saved Mistral runs could not be read."
# The most saved adapters of one kind the page lists, as other lists in the lab are bounded
# (learn_lookup.runs.MAX_LISTED): enough to find a recent one, and the rest are counted.
MAX_LISTED = 50


def _source(source_id, read, error):
    kind = next(item for item in lab_adapters.lab_kinds() if item["id"] == source_id)
    try:
        adapters, message = read(), None
        total = len(adapters)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as failure:
        log.warning("remote-run: %s listing failed: %s", source_id, type(failure).__name__)
        adapters, message, total = [], error, None
    return dict(id=source_id, name=kind["name"], made_in=kind["made_in"], link=kind["link"],
                error=message, adapters=adapters[:MAX_LISTED], total=total,
                left_out=None if total is None else max(0, total - MAX_LISTED))


def saved_adapters(runs, data_dir, *, qwen, rules: Rules | None = None) -> list[dict]:
    """`runs` and `qwen` are callables, so a failure in one is reported for that store only."""
    rules = rules or load()

    def from_runs(kind, facts):
        return [dict(id=run.id, steps=list(run.checkpoints), rank=None, link=f"/runs/{run.id}",
                     assessment=eligibility.assess(facts, rules))
                for run in runs() if run.kind == kind and not run.archived and run.checkpoints]

    def trees():
        found = []
        for tree in model_tree.list_trees(data_dir):
            rank = tree["rank"]
            if type(rank) is not int:
                # Left out, as `list_trees` leaves out a damaged tree, so it hides no other tree.
                continue
            facts = replace(lab_adapters.MODEL_TREE_RECIPE, rank=(rank,))
            found.append(dict(id=tree["id"], steps=[], rank=rank, link="/model-tree",
                              assessment=eligibility.assess(facts, rules)))
        return found

    def own_qwen():
        return [dict(id=item["operation_id"], steps=sorted(int(step) for step in item["saves"]), rank=None,
                     link="/train/fine-tune?origin=qwen", assessment=eligibility.assess(lab_adapters.QWEN_RECIPE, rules))
                for item in qwen() if item["state"] == "completed" and item["saves"]]

    def mistral():
        from . import mistral_runs
        return [dict(id=item["id"], steps=item["steps"], rank=None, link="/train/run-elsewhere",
                     assessment=eligibility.assess(lab_adapters.MISTRAL_PATH, rules))
                for item in mistral_runs.run_steps(data_dir)]

    return [
        _source("chat_lesson", lambda: from_runs("chat_tuning", lab_adapters.QWEN_RECIPE), UNREADABLE_RUNS),
        _source("own_qwen", own_qwen, UNREADABLE_QWEN),
        _source("gpt2", lambda: from_runs("gpt2_lora", lab_adapters.GPT2_RECIPE), UNREADABLE_RUNS),
        _source("model_tree", trees, UNREADABLE_TREES),
        _source("mistral", mistral, UNREADABLE_MISTRAL),
    ]
