"""Judge plans: a model used as a scorer, on replies already saved and already scored by code.

A judge plan is made from a finished (or stopped) scoring run. It chooses up to `MAX_REPLIES`
= 60 of that run's replies, **balanced**: as many right as not right by the tolerant
scorer (the lesson's code scorer to judge against), chosen with `random.Random(sample_seed)`.
Each chosen reply is asked under every single-reply judge prompt at every judge seed. It
also chooses up to `MAX_PAIRS` = 15 cases on which the run has both a right and a not-right
reply, one of each, and asks the pairwise prompt in **both orders** (the right reply as A,
then as B) at every seed. The pairwise prompt is sent with Ollama's `format` set to
`request.PAIR_SCHEMA`, so the judge must answer `{"choice": "A"}` or `{"choice": "B"}`.

Judge calls go through the same reply store, plan bounds and runner as scoring calls
(bounded, stoppable, resumable). Order: seed by seed; within a seed, each reply under every
single prompt, then each pair under every pair prompt in both orders, so every reply
finished at a seed has all its prompts.

**Judge prompts.** A set may keep its own (`judge_prompts`, at most 6, each `{id, kind:
"single" | "pair", inverted, text}`); without them the four the lesson ships are used
(`fixtures/garden.json`). A single prompt's text names `{question}` and `{reply}`, and may
name `{reference}`; a pair prompt's names `{question}`, `{reply_a}` and `{reply_b}`. An
`inverted` prompt asks "is it wrong?", so its YES is read as "wrong" (`scorers`).

The defaults are the design's: judge seeds 1 and 2 (self-agreement) at temperature 0.7,
`num_predict` 8, `think: false`, `num_ctx` 4096: 60 × 3 × 2 + 15 × 2 × 2 = 420 calls.
"""

import random
import re
import string

from . import cases as case_sets
from . import plan as plans
from . import request, scorers
from .cases import Refusal

MAX_REPLIES = 60
MAX_PAIRS = 15
MAX_JUDGE_PROMPTS = 6
MAX_TEXT = 4000
SEEDS = [1, 2]
TEMPERATURE = 0.7
CODE_SCORER = "tolerant"  # the code scorer a judge is measured against (number cases)
KINDS = ("single", "pair")
SINGLE_FIELDS = {"question", "reference", "reply"}
PAIR_FIELDS = {"question", "reply_a", "reply_b"}
ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def _fields_in(text: str) -> set[str] | None:
    """The plain field names in braces, or None when the text is not a template or a field has
    a format, a conversion or an index (`{reply:>99999}` would grow one prompt without bound)."""
    try:
        parsed = list(string.Formatter().parse(text))
    except ValueError:
        return None
    if any(name is not None and (spec or conversion) for _, name, spec, conversion in parsed):
        return None
    return {name for _, name, _, _ in parsed if name is not None}


def check_prompts(prompts: object) -> list[Refusal]:
    """Every rule a set's own judge prompts must keep, each refusal naming its field."""
    refusals: list[Refusal] = []
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= MAX_JUDGE_PROMPTS:
        return [Refusal("judge_prompts", f"a set keeps 1 to {MAX_JUDGE_PROMPTS} judge prompts")]
    ids = set()
    for i, prompt in enumerate(prompts):
        where = f"judge_prompts[{i}]"
        if not isinstance(prompt, dict):
            refusals.append(Refusal(where, "a judge prompt must be an object"))
            continue
        if not (isinstance(prompt.get("id"), str) and ID.fullmatch(prompt["id"])) or prompt["id"] in ids:
            refusals.append(Refusal(f"{where}.id", "an id is 1 to 64 lower-case letters, digits and hyphens, "
                                                   "different from the others"))
        ids.add(prompt.get("id"))
        kind = prompt.get("kind")
        if kind not in KINDS:
            refusals.append(Refusal(f"{where}.kind", "a judge prompt's kind is single or pair"))
            continue
        if not isinstance(prompt.get("inverted"), bool) or (kind == "pair" and prompt["inverted"]):
            refusals.append(Refusal(f"{where}.inverted", "inverted is true or false, and false for a pair prompt"))
        text = prompt.get("text")
        names = _fields_in(text) if isinstance(text, str) and 1 <= len(text.strip()) and len(text) <= MAX_TEXT else None
        allowed, needed = (SINGLE_FIELDS, {"question", "reply"}) if kind == "single" else (PAIR_FIELDS, PAIR_FIELDS)
        if names is None or not needed <= names or not names <= allowed:
            refusals.append(Refusal(f"{where}.text", f"the text is 1 to {MAX_TEXT:,} characters and names "
                                    + ", ".join("{" + n + "}" for n in sorted(needed))
                                    + (" (and may name {reference})" if kind == "single" else "")
                                    + " and nothing else in braces"))
    return refusals


def prompts_of(case_set: dict) -> list[dict]:
    """The set's own judge prompts, or the four the lesson ships."""
    own = case_set.get("judge_prompts")
    return own if own is not None else case_sets.garden()["judge_prompts"]


def _reference(expected) -> str:
    return f"{expected:g}" if isinstance(expected, float) else str(expected)


def read(call: plans.Call, text: str) -> dict:
    """The judge's reading of one reply: its verdict, or for a pair its choice and whether it
    picked the right reply."""
    if call.meta.get("order") is None:
        return {"verdict": scorers.read_judge_verdict(text, inverted=bool(call.meta.get("inverted")))}
    choice = scorers.read_pair_choice(text)
    right = "A" if call.meta["order"] == "right-first" else "B"
    return {"choice": choice, "picked": None if choice is None else "right" if choice == right else "wrong"}


def _eligible(case_set: dict, source: list[dict], replies) -> tuple[list[dict], int]:
    """The source run's scored replies that can be judged: one per key, of a tuning case (never
    a held-out one, phase 3), still a result of the set as it is now (`plan.current`: same
    case, prompt and expected answer), its text still in the store. `source` lines carry their run's settings (`plan.with_run`)."""
    by_id = {c["id"]: c for c in case_set.get("cases") or [] if isinstance(c, dict) and "id" in c}
    prompts = {p["id"]: p for p in case_set.get("prompts") or [] if isinstance(p, dict) and "id" in p}
    found: dict[str, dict] = {}
    dropped = stale = 0
    for line in source:
        if line.get("kind") != "score" or line.get("ended") != "ok" or line.get("key") in found:
            continue
        outcome = (line.get("scores") or {}).get(CODE_SCORER)
        # The case and prompt as they are now, and the answer the line was scored against (`plan.current`).
        if outcome is None:
            continue
        if not plans.current(line, by_id, prompts):
            stale += 1
            continue
        case = by_id[line["case"]]
        # A verdict on a held-out reply would be a look no counter sees.
        if case.get("part") != "tuning" or plans.held_out_line(line, by_id):
            continue
        entry = replies.get(line.get("key"))
        if entry is None:
            dropped += 1
            continue
        found[line["key"]] = {"key": line["key"], "case": case, "code": outcome, "reply": entry["reply"],
                              "prompt": line.get("prompt"), "model": line.get("model"), "seed": line.get("seed")}
    return list(found.values()), dropped, stale


def make(case_set: dict, spec: object, digests: dict[str, str | None], replies, source: list[dict] | None,
         timings=None) -> plans.Plan:
    """The judge plan for `spec`: `{kind: "judge", source_run, model, prompts?, replies?, pairs?,
    seeds?, temperature?, sample_seed?}`. `source` is the scoring run's results (None when
    there is no such run). Sends nothing."""
    refusals: list[Refusal] = []
    if not isinstance(spec, dict) or spec.get("kind") != "judge":
        return plans.refused("judge", spec, [Refusal("kind", "a judge plan's kind is judge")])
    judge_prompts = prompts_of(case_set)
    refusals.extend(check_prompts(judge_prompts))
    if source is None:
        refusals.append(Refusal("source_run", "choose a scoring run of this set to judge"))
    model = spec.get("model")
    if model not in digests:
        refusals.append(Refusal("model", f"{model} is not among the models Ollama listed; press Connect again"))
    elif not digests[model]:
        refusals.append(Refusal("model", plans.no_digest(model)))
    known = [p["id"] for p in judge_prompts if isinstance(p, dict)]
    chosen = spec.get("prompts", known)
    if not isinstance(chosen, list) or not chosen or len(set(map(str, chosen))) != len(chosen) \
            or any(p not in known for p in chosen):
        refusals.append(Refusal("prompts", "choose different judge prompts of the set"))
    count = spec.get("replies", MAX_REPLIES)
    pairs = spec.get("pairs", MAX_PAIRS)
    if isinstance(count, bool) or not isinstance(count, int) or not 2 <= count <= MAX_REPLIES:
        refusals.append(Refusal("replies", f"choose 2 to {MAX_REPLIES} replies to judge"))
    if isinstance(pairs, bool) or not isinstance(pairs, int) or not 0 <= pairs <= MAX_PAIRS:
        refusals.append(Refusal("pairs", f"choose 0 to {MAX_PAIRS} pairs"))
    seeds = spec.get("seeds", SEEDS)
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= plans.MAX_SEEDS or len(set(map(repr, seeds))) != len(seeds) \
            or any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s <= plans.MAX_SEED for s in seeds):
        refusals.append(Refusal("seeds", f"choose 1 to {plans.MAX_SEEDS} different whole-number seeds"))
    temperature = spec.get("temperature", TEMPERATURE)
    if isinstance(temperature, bool) or temperature not in plans.TEMPERATURES:
        refusals.append(Refusal("temperature", "the temperature is 0, 0.3, 0.7 or 1.0"))
    sample_seed = spec.get("sample_seed", 0)
    if isinstance(sample_seed, bool) or not isinstance(sample_seed, int) or sample_seed < 0:
        refusals.append(Refusal("sample_seed", "the sample's seed is a whole number of at least 0"))
    if refusals:
        return plans.refused("judge", spec, refusals)

    eligible, dropped, stale = _eligible(case_set, source, replies)
    rng = random.Random(sample_seed)
    right = [r for r in eligible if r["code"] == "right"]
    other = [r for r in eligible if r["code"] != "right"]
    half = min(len(right), len(other), count // 2)
    sample = rng.sample(right, half) + rng.sample(other, half)
    rng.shuffle(sample)
    by_case: dict[str, tuple[list, list]] = {}
    for r in eligible:
        by_case.setdefault(r["case"]["id"], ([], []))[0 if r["code"] == "right" else 1].append(r)
    both = sorted(case_id for case_id, (good, bad) in by_case.items() if good and bad)
    pair_prompts = [p for p in judge_prompts if p["id"] in chosen and p["kind"] == "pair"]
    single_prompts = [p for p in judge_prompts if p["id"] in chosen and p["kind"] == "single"]
    picked = rng.sample(both, min(pairs, len(both))) if pair_prompts else []
    matched = [(rng.choice(by_case[c][0]), rng.choice(by_case[c][1])) for c in picked]
    if not sample and not matched:
        return plans.refused("judge", spec, [Refusal("source_run", "the run has no right and not-right replies "
                                                                   "saved to judge")])

    held = replies.keys()
    calls: list[plans.Call] = []

    def add(case_id, prompt, text, seed, format, meta):
        body = request.judge_body(model, text, seed=seed, temperature=temperature, format=format)
        key = request.key(body, digests[model])
        calls.append(plans.Call(len(calls) + 1, "judge", case_id, prompt["id"], model, digests[model], seed, key,
                                body, key in held, meta))

    for seed in seeds:
        for judged in sample:
            case = judged["case"]
            for prompt in single_prompts:
                text = prompt["text"].format(question=case["question"], reference=_reference(case["expected"]),
                                             reply=judged["reply"])
                add(case["id"], prompt, text, seed, None,
                    {"judged": judged["key"], "code": judged["code"], "inverted": prompt["inverted"], "order": None})
        for good, bad in matched:
            case = good["case"]
            for prompt in pair_prompts:
                for order, (a, b) in (("right-first", (good, bad)), ("right-second", (bad, good))):
                    text = prompt["text"].format(question=case["question"], reply_a=a["reply"], reply_b=b["reply"])
                    add(case["id"], prompt, text, seed, request.PAIR_SCHEMA,
                        {"judged": [a["key"], b["key"]], "code": None, "inverted": False, "order": order})
    public = {"kind": "judge", "source_run": spec.get("source_run"), "model": model, "prompts": chosen,
              "replies": count, "pairs": pairs, "seeds": seeds, "temperature": temperature,
              "sample_seed": sample_seed, "digests": {model: digests[model]},
              "chosen": {"right": half, "not_right": half, "pairs": len(matched), "not_in_store": dropped,
                         "stale": stale}}
    return plans.finish("judge", public, calls, replies, timings, [])
