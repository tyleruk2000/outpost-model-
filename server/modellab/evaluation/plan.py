"""A run's plan: every call it will make, in order, named and counted before anything is sent.

A scoring plan is the product of models (at most 2), prompts (at most 6), cases (at most
200) and seeds (1 to 5), at one temperature, and is refused above `MAX_CALLS` = 2,000
calls with its size stated. Making a plan sends nothing: the models' digests are the ones
last listed (the runner lists them again when Start is pressed and plans again with them).

**Order.** Seed by seed; within a seed, case by case in a fixed shuffled order
(`random.Random(0).shuffle` of the chosen case ids, in the set's order); within a case,
every setting (model, then prompt) one after another. So at any moment every case finished
at a seed has every setting at that seed, and paired comparisons on the finished cases are
valid. The order does not depend on what the store holds.

**The held-out cases** are planned for one setting only (one model, one prompt): the one
chosen on the tuning cases (`held_out_rule`). Seeds run smallest first, so a stopped run
holds its smallest seed (the report's one outcome per case) before any other.

**Saved calls.** A call whose key is in the reply store is marked `saved`: the runner reads
it from the store and does not send it. The plan counts them.

**The estimate.** For each model, the median wall time of its last 20 calls of the same
kind (`timings`), times its calls not yet saved; "not known" when a model has none.

**The leak rule** (phase 1 review, 28 December 2026; narrowed in phase 3). A case whose
expected answer a planned prompt's system text gives as an example answer (such as 42 in
"End with a line like 'Answer: 42'", read as the scorers read an answer line) would be
scored right for a model that copies the example line. The generator draws such a case
again (it avoids every number in the starter prompts); a set loaded with one (written or
edited by hand) is refused here, naming the prompt and the cases, so no plan scores it. So is
a prompt whose system text holds a planned case's question, or whose worked example is a
held-out case's question (`copied_questions`); and a tuning call that is the call of a scored
held-out case, in any set (`answered_from_held_out`), since the saved held-out reply would
answer it and its outcome would be shown uncounted.

**A model listed without a digest** is refused: its keys would hold a null digest, so a
model pulled again under the same name would be answered from the first one's replies.
"""

import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from . import cases as case_sets
from . import request, scorers
from .cases import Refusal

MAX_CALLS = 2000
MAX_MODELS = 2
MAX_SEEDS = 5
MAX_SEED = 2**31 - 1
TEMPERATURES = (0, 0.3, 0.7, 1.0)
CASE_CHOICES = ("tuning", "held-out", "both")
TIMINGS = 20  # the estimate's window: a model's last 20 calls of the kind
KINDS = ("score", "judge")


@dataclass(frozen=True)
class Call:
    """One planned call: what it asks, the body sent, its key, and whether the store holds it.

    `prompt` is the prompt's id (a judge prompt's for a judge call); `meta` holds what a
    judge call judges."""

    n: int
    kind: str
    case: str
    prompt: str
    model: str
    digest: str | None
    seed: int
    key: str
    body: dict
    saved: bool
    meta: dict

    def public(self) -> dict:
        """The call without its body, for the page and the run's record."""
        return {"n": self.n, "kind": self.kind, "case": self.case, "prompt": self.prompt, "model": self.model,
                "digest": self.digest, "seed": self.seed, "key": self.key, "saved": self.saved, **self.meta}


@dataclass(frozen=True)
class Plan:
    """A run's calls in order, or the refusals that stop it; `size` is stated either way."""

    kind: str
    spec: dict
    calls: tuple[Call, ...]
    refusals: tuple[Refusal, ...]
    size: int
    estimate: dict

    @property
    def saved(self) -> int:
        """Calls the reply store already answers."""
        return sum(1 for c in self.calls if c.saved)

    @property
    def to_send(self) -> int:
        """Calls that will be sent to Ollama."""
        return len(self.calls) - self.saved

    def summary(self) -> dict:
        """What the page shows before Start: the size, saved, to send, the estimate, refusals."""
        return {"kind": self.kind, "spec": self.spec, "calls": self.size, "saved": self.saved,
                "to_send": self.to_send, "estimate": self.estimate, "max_calls": MAX_CALLS,
                "refusals": [{"field": r.field, "message": r.message} for r in self.refusals],
                "first_calls": [c.public() for c in self.calls[:20]]}


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


QUOTES = "'\"‘’“”`"


def example_answers(system: str) -> tuple[list[Decimal], list[str]]:
    """The answers a prompt's system text gives as examples, read as the scorers read a reply.

    Numbers: every number the tolerant answer line reads after an "Answer:" (so "Answer: 42",
    "Answer: <42>", "**Answer:** 42"), not only the last, as `Decimal`. Texts: the text after
    each "Answer:" to the end of its line or the next "Answer:", with the decorations the
    exact-text scorer drops and any quotation marks around it removed, folded for case."""
    numbers = []
    for found in scorers.TOLERANT.findall(system):
        try:
            numbers.append(Decimal(found.replace(",", "")))
        except InvalidOperation:
            continue
    texts = []
    for line in system.splitlines():
        for piece in line.split("Answer:")[1:]:
            match = scorers.TEXT_LINE.search("Answer:" + piece)
            text = match.group(1) if match else ""
            text = text.strip().strip(QUOTES).strip().strip("*<>$. \t").strip(QUOTES).strip()
            if text:
                texts.append(text.casefold())
    return numbers, texts


def _expected_text(case: dict) -> str:
    expected = case.get("expected")
    return f"{expected:g}" if isinstance(expected, float) else str(expected)


def leaks(case_set: dict, prompt_ids=None, case_ids=None) -> list[Refusal]:
    """For each planned prompt whose system text gives a planned case's answer as an example
    answer (`example_answers`), one refusal naming the prompt and every such case.

    A model that copies the prompt's example line would be scored right on those cases
    (phase 1 review: the starter prompts' "Answer: 42"). Narrowed in phase 3 from "any
    number in the system text", which refused a whole plan for a prompt saying "answer in
    1 line" when one case's answer was 1. What it therefore misses: an answer written in
    another form (a number in the prose, "the answer is 42", "42 litres"), which a model
    could still copy. A case's question copied into a prompt is refused by
    `copied_questions` (phase 3 review), except a worked example of a tuning case, which is
    the `leaky` prompt's lesson and which the report counts apart. `prompt_ids` and
    `case_ids` limit the check to a plan's prompts and cases."""
    found = []
    chosen = [c for c in case_set.get("cases") or []
              if isinstance(c, dict) and (case_ids is None or c.get("id") in case_ids)]
    for i, prompt in enumerate(case_set.get("prompts") or []):
        if not isinstance(prompt, dict) or (prompt_ids is not None and prompt.get("id") not in prompt_ids):
            continue
        numbers, texts = example_answers(prompt.get("system") or "")
        if not numbers and not texts:
            continue
        hit = []
        for case in chosen:
            expected = case.get("expected")
            if case.get("kind") == "number" and (_whole(expected) or isinstance(expected, float)):
                if any(Decimal(str(expected)) == number for number in numbers):
                    hit.append(case)
            elif case.get("kind") == "text" and isinstance(expected, str):
                if expected.strip().casefold() in texts:
                    hit.append(case)
        if hit:
            named = ", ".join(f"{c.get('id')} (answer {_expected_text(c)})" for c in hit)
            answers = sorted({f"Answer: {_expected_text(c)}" for c in hit})
            found.append(Refusal(f"prompts[{i}].system",
                                 f"prompt {prompt.get('id')}'s system text gives {', '.join(answers)} as an example "
                                 f"answer, which is the answer of case{'s' if len(hit) > 1 else ''} {named}; a "
                                 "model that copies the example line would be scored right there. Change the "
                                 "example in the prompt or the numbers of those cases"))
    found.extend(copied_questions(case_set, chosen, prompt_ids))
    return found


def question_text(text: object) -> str:
    """A question as the copy check compares it: folded for case, every run of spaces and
    line breaks one space, no space at either end."""
    return " ".join(text.casefold().split()) if isinstance(text, str) else ""


def copied_questions(case_set: dict, chosen: list[dict], prompt_ids=None) -> list[Refusal]:
    """Planned cases a planned prompt copies, which the report cannot count apart.

    A prompt's system text that holds a case's question (`question_text` of each, so other
    capitals or spacing still match) is a worked example written into the prompt: refused,
    naming the prompt and the cases. A worked example (`examples[j].question`) that is a
    held-out case's question would put the held-out case in the prompt: refused. A worked
    example that is a tuning case's question is the `leaky` prompt's lesson: the report counts
    those cases apart (`leak`), so it is not refused here. What this misses: a question
    reworded, or copied with other numbers, and a copy inside a worked example's reply."""
    found = []
    by_text = {}
    for case in chosen:
        text = question_text(case.get("question"))
        if text:
            by_text.setdefault(text, case)
    for i, prompt in enumerate(case_set.get("prompts") or []):
        if not isinstance(prompt, dict) or (prompt_ids is not None and prompt.get("id") not in prompt_ids):
            continue
        system = question_text(prompt.get("system"))
        inside = [case for text, case in by_text.items() if system and text in system]
        if inside:
            named = ", ".join(str(c.get("id")) for c in inside)
            found.append(Refusal(f"prompts[{i}].system",
                                 f"prompt {prompt.get('id')}'s system text holds the question of case"
                                 f"{'s' if len(inside) > 1 else ''} {named}, so the model is shown "
                                 f"{'those cases' if len(inside) > 1 else 'that case'} before it is asked; the "
                                 "report cannot count that apart. Take the question out of the prompt, or make it "
                                 "a worked example of a tuning case, which the report counts apart"))
        for j, example in enumerate(prompt.get("examples") or []):
            case = by_text.get(question_text(example.get("question"))) if isinstance(example, dict) else None
            if case is not None and case.get("part") == "held-out":
                found.append(Refusal(f"prompts[{i}].examples[{j}].question",
                                     f"prompt {prompt.get('id')}'s worked example {j + 1} is the question of "
                                     f"held-out case {case.get('id')}, so the held-out case would be in the prompt "
                                     "and no longer unseen. Use a tuning case or another question as the example"))
    return found


def answered_from_held_out(calls: list[Call], held_out_keys) -> list[Refusal]:
    """Tuning calls whose key is the key of a held-out case's scored call, in any set.

    The same question with the same setting is the same request, so the reply store would
    answer the tuning call with the held-out reply (or, once deleted, a seeded call sent again
    would likely repeat it), and its outcome would be shown on the tuning cases without a look
    being counted."""
    if not held_out_keys:
        return []
    hit = sorted({c.case for c in calls if c.meta.get("part") == "tuning" and c.key in held_out_keys})
    if not hit:
        return []
    shown = ", ".join(hit[:8]) + (f" (and {len(hit) - 8} more)" if len(hit) > 8 else "")
    return [Refusal("cases", f"tuning case{'s' if len(hit) > 1 else ''} {shown} "
                             f"{'ask' if len(hit) > 1 else 'asks'} what a held-out case asked, with the same "
                             "setting, so the call is the one made for that held-out case (the saved replies answer it "
                             "with the held-out reply, and a seeded call sent again is likely to repeat it): "
                             "scoring it here would show a held-out outcome that the look counter does not see. "
                             "Change the question, or leave the case out")]


def held_out_rule(selected: list[dict], models: list, prompts: list) -> list[Refusal]:
    """The held-out cases are for one look at one setting: the prompt (and model) chosen on
    the tuning cases. A plan that would score more than one setting on any held-out case is
    refused, so no choice between settings can be made on them; seeds are not a choice and
    are allowed."""
    if len(models) * len(prompts) <= 1 or not any(c.get("part") == "held-out" for c in selected):
        return []
    return [Refusal("cases", "the held-out cases are checked with one prompt and one model only, the ones "
                             "chosen on the tuning cases; scoring several settings on them would let a "
                             "choice be made on them, and they would then be tuning cases")]


def with_run(record: dict, lines: list[dict]) -> list[dict]:
    """A run's lines, each with its run's `temperature` and `num_predict` (which `current` reads)."""
    spec = record.get("spec") or {}
    temperature, num_predict = spec.get("temperature"), spec.get("num_predict") or request.NUM_PREDICT
    return [{**line, "temperature": temperature, "num_predict": num_predict} for line in lines]


def current(line: dict, cases_by_id: dict, prompts_by_id: dict) -> bool:
    """Whether a scoring call's result line is still a result of the set as it is now.

    True only when its case and prompt are still in the set, the request the set would
    send now for that call (question, system text, worked examples, the line's model,
    digest, seed, and its run's `temperature` and `num_predict`, which the caller puts on
    the line) has the line's key, and the case's expected answer is the one the line was
    scored against. So a case or prompt edited, or a case's answer corrected, after a run
    makes that run's lines for it stale: they are counted apart, never scored again under
    the new text (review, 28 December 2026)."""
    case = cases_by_id.get(line.get("case"))
    prompt = prompts_by_id.get(line.get("prompt"))
    if case is None or prompt is None or "expected" not in line or line["expected"] != case.get("expected"):
        return False
    temperature, seed = line.get("temperature"), line.get("seed")
    num_predict = line.get("num_predict") or request.NUM_PREDICT
    if not isinstance(line.get("model"), str) or not _whole(seed) or isinstance(temperature, bool) \
            or not isinstance(temperature, (int, float)):
        return False
    try:
        body = request.score_body(line["model"], prompt, case, seed=seed, temperature=temperature,
                                  num_predict=num_predict)
    except (KeyError, TypeError):
        return False
    return request.key(body, line.get("digest")) == line.get("key")


def held_out_line(line: dict, cases_by_id: dict) -> bool:
    """Whether a result line is a held-out case's: its case is held-out now, or was when the
    call was planned (the line records the part), so its outcome is shown only by the
    held-out check, which counts the look."""
    return line.get("part") == "held-out" or (cases_by_id.get(line.get("case")) or {}).get("part") == "held-out"


def no_digest(model: str) -> str:
    """Why a model Ollama listed without a digest cannot be planned."""
    return (f"Ollama listed {model} without a digest, so the lab cannot tell this model from another pulled "
            "later under the same name, and that one would be answered from this one's saved replies; pull "
            "the model again or choose another")


def _check_spec(case_set: dict, spec: object, digests: dict, refuse) -> dict | None:
    """The spec's fields, checked; None when it cannot be planned at all."""
    if not isinstance(spec, dict):
        refuse("spec", "a plan's settings must be an object")
        return None
    if spec.get("kind", "score") != "score":
        refuse("kind", "this plan is for scoring calls (judge plans are made from a scored run)")
        return None
    models = spec.get("models")
    if not isinstance(models, list) or not 1 <= len(models) <= MAX_MODELS or len(set(map(str, models))) != len(models):
        refuse("models", f"choose 1 to {MAX_MODELS} different models")
    else:
        for i, model in enumerate(models):
            if model not in digests:
                refuse(f"models[{i}]", f"{model} is not among the models Ollama listed; press Connect again")
            elif not digests[model]:
                refuse(f"models[{i}]", no_digest(model))
    prompt_ids = {p["id"] for p in case_set.get("prompts") or [] if isinstance(p, dict) and "id" in p}
    prompts = spec.get("prompts")
    if not isinstance(prompts, list) or not 1 <= len(prompts) <= case_sets.MAX_PROMPTS \
            or len(set(map(str, prompts))) != len(prompts):
        refuse("prompts", f"choose 1 to {case_sets.MAX_PROMPTS} different prompts of the set")
    else:
        for i, prompt in enumerate(prompts):
            if prompt not in prompt_ids:
                refuse(f"prompts[{i}]", f"the set has no prompt {prompt!r}")
    seeds = spec.get("seeds")
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= MAX_SEEDS or len(set(map(repr, seeds))) != len(seeds):
        refuse("seeds", f"choose 1 to {MAX_SEEDS} different seeds")
    else:
        for i, seed in enumerate(seeds):
            if not _whole(seed) or not 0 <= seed <= MAX_SEED:
                refuse(f"seeds[{i}]", f"a seed is a whole number from 0 to {MAX_SEED:,}")
    temperature = spec.get("temperature")
    if isinstance(temperature, bool) or temperature not in TEMPERATURES:
        refuse("temperature", "the temperature is 0, 0.3, 0.7 or 1.0")
    num_predict = spec.get("num_predict", request.NUM_PREDICT)
    if not _whole(num_predict) or num_predict not in request.NUM_PREDICT_CHOICES:
        refuse("num_predict", "num_predict is 128, 256, 384 or 512")
    first = spec.get("first")
    if first is not None and (not _whole(first) or not 1 <= first <= case_sets.MAX_CASES):
        refuse("first", f"first is a number of cases from 1 to {case_sets.MAX_CASES}")
    chosen = spec.get("cases", "tuning")
    set_cases = [c for c in case_set.get("cases") or [] if isinstance(c, dict)]
    if isinstance(chosen, str):
        if chosen not in CASE_CHOICES:
            refuse("cases", "choose the tuning cases, the held-out cases, both, or a list of case ids")
            selected = []
        else:
            selected = [c for c in set_cases if chosen == "both" or c.get("part") == chosen]
    elif isinstance(chosen, list) and chosen:
        by_id = {c.get("id"): c for c in set_cases}
        if len(set(map(repr, chosen))) != len(chosen):
            refuse("cases", "a case is chosen once")
        for i, case_id in enumerate(chosen):
            if case_id not in by_id:
                refuse(f"cases[{i}]", f"the set has no case {case_id!r}")
        wanted = set(c for c in chosen if isinstance(c, str))
        selected = [c for c in set_cases if c.get("id") in wanted]
    else:
        refuse("cases", "choose the tuning cases, the held-out cases, both, or a list of case ids")
        selected = []
    if first is not None and _whole(first):
        selected = selected[:first]
    if not selected and isinstance(chosen, str) and chosen in CASE_CHOICES:
        refuse("cases", "the set has no cases of this part")
    return {"kind": "score", "models": models, "prompts": prompts, "seeds": seeds, "temperature": temperature,
            "num_predict": num_predict, "cases": chosen, "first": first, "selected": selected}


def estimate(calls, kind: str, timings: Callable[[str, str], list[float]] | None) -> dict:
    """The time the unsaved calls should take, from each model's last calls of this kind."""
    per_model: dict[str, dict] = {}
    for call in calls:
        entry = per_model.setdefault(call.model, {"to_send": 0})
        entry["to_send"] += 0 if call.saved else 1
    known = True
    seconds = 0.0
    for model, entry in per_model.items():
        times = list(timings(model, kind))[:TIMINGS] if timings is not None else []
        entry["calls"] = len(times)
        entry["median_ms"] = statistics.median(times) if times else None
        if entry["median_ms"] is None:
            known = known and entry["to_send"] == 0
        else:
            seconds += entry["median_ms"] * entry["to_send"] / 1000
    return {"seconds": round(seconds, 1) if known else None, "known": known,
            "models": {m: {"median_ms": e["median_ms"], "calls": e["calls"], "to_send": e["to_send"]}
                       for m, e in per_model.items()}}


def refused(kind: str, spec: object, refusals, size: int = 0) -> Plan:
    """A plan that cannot run: no calls, its refusals, and its size when it was known."""
    return Plan(kind, spec if isinstance(spec, dict) else {}, (), tuple(refusals), size,
                {"seconds": None, "known": False, "models": {}})


def finish(kind: str, spec: dict, calls: list[Call], replies, timings, refusals: list[Refusal]) -> Plan:
    """Bound a list of calls: the call limit and the store's room, with the estimate."""
    size = len(calls)
    timed = estimate(calls, kind, timings)
    if size > MAX_CALLS:
        when = f", about {timed['seconds'] / 60:.0f} minutes" if timed["known"] else ""
        refusals.append(Refusal("calls", f"this plan is {size:,} calls{when}; a run is at most {MAX_CALLS:,}: "
                                         "choose fewer models, prompts, cases or seeds"))
    to_send = sum(1 for c in calls if not c.saved)
    if not replies.room(to_send):
        sizes = replies.sizes()
        refusals.append(Refusal("store", f"the saved replies hold {sizes['replies']:,} replies "
                                         f"({sizes['bytes'] / 1024 / 1024:.1f} MiB), and this plan's {to_send:,} new "
                                         f"replies would pass the limit of {sizes['max_replies']:,} replies or "
                                         f"{sizes['max_bytes'] // 1024 // 1024} MiB; delete saved replies first"))
    if refusals:
        return Plan(kind, spec, (), tuple(refusals), size, timed)
    return Plan(kind, spec, tuple(calls), (), size, timed)


def make(case_set: dict, spec: object, digests: dict[str, str | None], replies,
         timings: Callable[[str, str], list[float]] | None = None, held_out_keys=frozenset()) -> Plan:
    """The scoring plan for `spec` on `case_set`: its calls, or the refusals naming each field.

    `digests` maps each model Ollama last listed to its digest; `replies` is the reply
    store (read only: which keys it holds and whether it has room); `timings(model, kind)`
    gives a model's recent wall times in ms, newest first; `held_out_keys` are the keys of
    every held-out case's scored calls the lab keeps (`answered_from_held_out`). Sends
    nothing."""
    checked = case_sets.check(case_set)
    refusals: list[Refusal] = list(checked.refusals)
    if not checked.ok:
        return refused("score", spec, refusals)
    fields = _check_spec(case_set, spec, digests, lambda field, message: refusals.append(Refusal(field, message)))
    if fields is None or refusals:
        size = 0
        if fields is not None and all(isinstance(fields[n], list) for n in ("models", "prompts", "seeds")):
            size = len(fields["models"]) * len(fields["prompts"]) * len(fields["seeds"]) * len(fields["selected"])
        return refused("score", spec, refusals, size)
    selected = fields["selected"]
    refusals.extend(leaks(case_set, set(fields["prompts"]), {c["id"] for c in selected}))
    refusals.extend(held_out_rule(selected, fields["models"], fields["prompts"]))
    order = [c["id"] for c in selected]
    random.Random(0).shuffle(order)
    by_id = {c["id"]: c for c in selected}
    prompts = {p["id"]: p for p in case_set["prompts"]}
    held = replies.keys()
    calls: list[Call] = []
    for seed in sorted(fields["seeds"]):
        for case_id in order:
            for model in fields["models"]:
                for prompt_id in fields["prompts"]:
                    body = request.score_body(model, prompts[prompt_id], by_id[case_id], seed=seed,
                                              temperature=fields["temperature"], num_predict=fields["num_predict"])
                    key = request.key(body, digests[model])
                    calls.append(Call(len(calls) + 1, "score", case_id, prompt_id, model, digests[model], seed, key,
                                      body, key in held, {"expected": by_id[case_id]["expected"],
                                                          "part": by_id[case_id]["part"]}))
    refusals.extend(answered_from_held_out(calls, held_out_keys))
    public = {k: v for k, v in fields.items() if k != "selected"}
    public["digests"] = {m: digests[m] for m in fields["models"]}
    return finish("score", public, calls, replies, timings, refusals)
