"""Could an adapter run on Workers AI? Each stated rule checked, with the quoted source.

The base decides first: an adapter is a correction to one exact set of base weights, so
it runs only where that base runs. The shape checks are still made, so a person can see
when the shape would fit and only the base does not. A rule Cloudflare does not state
(the number type inside the file) is shown as not stated, never as passed.
"""
from dataclasses import dataclass

from .rules import Rules


@dataclass(frozen=True)
class AdapterFacts:
    """What an adapter is, from the fixed recipe that made it (phase 1 does not open files)."""

    base: str                       # the base model's name, as the lab shows it
    base_repository: str | None     # its Hugging Face repository; None for the lab's own GPT
    rank: tuple[int, ...]           # the ranks the recipe can make
    target_modules: tuple[str, ...]
    number_type: str
    tensor_bytes: int | None        # the adapter's numbers in bytes, worked out; None when not worked out
    size_note: str                  # where tensor_bytes comes from


REASONS = {"base": "wrong_base", "model_type": "model_type_not_allowed", "rank": "rank_too_large",
           "size": "file_too_large"}


def _bytes(n: int) -> str:
    return f"{n:,} bytes"


def _ranks(ranks: tuple[int, ...]) -> str:
    if len(ranks) == 1:
        return str(ranks[0])
    return ", ".join(str(r) for r in ranks[:-1]) + f" or {ranks[-1]}"


def assess(facts: AdapterFacts, rules: Rules) -> dict:
    checks = []
    accepted = rules.accepted(facts.base_repository)
    count = len(rules.accepted_bases)
    survey = ["lora_models"] + [fact for base in rules.accepted_bases for fact in base["facts"][1:2]]
    if accepted is None:
        checks.append(dict(id="base", label="Accepted base", value=facts.base, outcome="fail",
                           rule=f"One of the {count} Workers AI models whose page shows LoRA: Yes",
                           detail=(f"Workers AI does not offer {facts.base}, so it cannot apply an adapter "
                                   "trained on it. An adapter only works on the exact model it was trained on."),
                           facts=survey))
    else:
        checks.append(dict(id="base", label="Accepted base",
                           value=f"{facts.base}, served as {accepted['model_id']}", outcome="pass",
                           rule=f"One of the {count} Workers AI models whose page shows LoRA: Yes",
                           detail=(f"Cloudflare's AutoTrain tutorial names {accepted['upstream']} as the base; "
                                   "which exact copy of those weights it serves is not stated."),
                           facts=survey + accepted["upstream_facts"]))
        model_type = accepted["model_type"]
        allowed = ", ".join(rules.model_types)
        checks.append(dict(id="model_type", label="model_type in adapter_config.json",
                           value=model_type or "not stated for this model",
                           outcome="not_stated" if model_type is None else
                           ("pass" if model_type in rules.model_types else "fail"),
                           rule=f"One of {allowed}", detail="The export writes it into adapter_config.json.",
                           facts=["lora_model_type", *accepted["model_type_facts"]]))
    largest = max(facts.rank)
    checks.append(dict(id="rank", label="Rank", value=_ranks(facts.rank),
                       outcome="pass" if largest <= rules.max_rank else "fail",
                       rule=f"Up to {rules.max_rank}", detail="", facts=["lora_rank", "lora_rank_changelog"]))
    limit = rules.max_file_bytes_exclusive
    if facts.tensor_bytes is None:
        checks.append(dict(id="size", label="File size", value="Not worked out", outcome="not_worked_out",
                           rule=f"Under {_bytes(limit)}", detail=facts.size_note, facts=["lora_file_size"]))
    else:
        checks.append(dict(id="size", label="File size", value=f"{_bytes(facts.tensor_bytes)} of numbers (worked out)",
                           outcome="pass" if facts.tensor_bytes < limit else "fail",
                           rule=f"Under {_bytes(limit)}", detail=facts.size_note + " A file adds a small header.",
                           facts=["lora_file_size"]))
    checks.append(dict(id="number_type", label="Number type", value=facts.number_type, outcome="not_stated",
                       rule="Not stated by Cloudflare", detail="No page read says which number types the file may hold.",
                       facts=["lora_file_types"]))
    failed = next((check for check in checks if check["outcome"] == "fail"), None)
    return dict(verdict="cannot_run" if failed else "can_export",
                reason=REASONS[failed["id"]] if failed else None, checks=checks)
