"""The recorded experiment: choose the GPT's setting on the development words, freeze it, then read the test once.

Three steps, kept apart so the order can be checked from the repository's history:

1. **Development** (`development`): each candidate setting, declared before any was run
   (`CANDIDATES`), trains the GPT on the new-words split's lines with each of `SEEDS`;
   its curve holds the development cases' right answers held to the list and free at
   every check. `choose` applies `CHOOSING_RULE`. Nothing here reads the authored test's
   items or outcomes: these functions take the development cases (from which
   `examples.development_cases` leaves out any slip equal to a word of a query the read scores) and
   the training lines as arguments. The recorded development (`development.json`, frozen by
   its SHA-256) was made on 444 cases, before 3 were taken out on 29 December 2026; it is kept
   as it was, and `amendment.json` records the change.
2. **Freeze** (`frozen_configuration`): the chosen setting, the seeds, the splits, the
   word list's, split's and authored file's SHA-256 and the two counts no arm can beat,
   written to `frozen.json` and committed in a commit of its own before step 3.
3. **The one read** (`final`, phase 3).
"""

import hashlib
import json
import os
import statistics
import time

import torch

from . import answer, examples, rule, train
from .words import WordList

SEEDS = (0, 1, 2)
# Declared on 28 December 2026 before any of them was trained, after one timing run (Tiny,
# 500 updates, seed 0, new-words split, 8 threads, load average 37 on 12 cores: 23 s; its
# development rate held to the list was 208 of 444 against the rule's 362, on the 444 development
# cases of that day; 3 were taken out on 29 December 2026, `amendment.json`). Each is Tiny
# (107,008 parameters) with the Train form's defaults but for the keys named.
CANDIDATES = (
    {"name": "tiny-2000", "steps": 2000},
    {"name": "tiny-4000", "steps": 4000},
    {"name": "tiny-8000", "steps": 8000},
    {"name": "tiny-8000-batch-64", "steps": 8000, "batch_size": 64},
)
CHOOSING_RULE = ("The candidate with the highest median over seeds 0, 1 and 2 of the development cases right, held "
                 "to the list, on the new-words split, at the last update; a tie goes to the candidate earlier in "
                 "the list. The seeds are not a setting.")


def candidate_settings(candidate: dict) -> dict:
    """The training settings for a candidate: Tiny with its keys (but `name`) as overrides."""
    return train.settings(**{key: value for key, value in candidate.items() if key != "name"})


def machine_load() -> dict:
    """The one-minute load average and the number of cores now."""
    try:
        one = round(os.getloadavg()[0], 2)
    except (AttributeError, OSError):
        one = None
    return {"load_1m": one, "cores": os.cpu_count()}


def peak_memory_bytes() -> int | None:
    """The process's peak resident memory so far, in bytes (macOS reports bytes, Linux kibibytes)."""
    try:
        import resource
        import sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak) if sys.platform == "darwin" else int(peak) * 1024
    except (ImportError, OSError):
        return None


def dev_check(cases, allowed: answer.Allowed):
    """A check for `train.train`: the development cases right, held to the list and free."""
    typed = [case.slip for case in cases]

    def check(model) -> dict:
        held = answer.held_offers(model, typed, allowed)
        free = answer.free_offers(model, typed)
        return {"dev_held": sum(held[case.slip] == case.word for case in cases),
                "dev_free": sum(free[case.slip] == case.word for case in cases), "dev_n": len(cases)}

    return check


def rule_development(cases, listed: WordList) -> int:
    """The rule's development cases right: the line the page draws across the curve."""
    return sum(rule.correct(case.slip, listed) == case.word for case in cases)


def development(listed: WordList, *, log=print) -> dict:
    """Every candidate at every seed on the new-words split, with each run's time, threads, load and memory."""
    chosen_split = examples.split(listed)
    built = examples.training_lines(listed, chosen_split, "new")
    cases = examples.development_cases(listed, chosen_split)
    allowed = answer.Allowed(listed.offerable)
    runs = []
    for candidate in CANDIDATES:
        for seed in SEEDS:
            before = machine_load()
            started = time.perf_counter()
            trained = train.train(built.lines, seed, candidate_settings(candidate), check=dev_check(cases, allowed),
                                  max_seconds=float("inf"))
            record = trained.record()
            record.update({"candidate": candidate["name"], "wall_seconds": round(time.perf_counter() - started, 2),
                           "load_before": before, "load_after": machine_load(),
                           "peak_memory_bytes": peak_memory_bytes()})
            log(f"{candidate['name']} seed {seed}: {record['curve'][-1]} in {record['wall_seconds']} s, "
                f"load {before['load_1m']} to {record['load_after']['load_1m']}")
            runs.append(record)
    return {"lesson": "narrow model phase 2 (lab-6t3)", "candidates": list(CANDIDATES), "seeds": list(SEEDS),
            "rule": CHOOSING_RULE, "lines_sha256": built.sha256(), "lines": len(built.lines),
            "dev_cases": len(cases), "rule_dev_right": rule_development(cases, listed),
            "threads": torch.get_num_threads(), "runs": runs}


def choose(record: dict) -> str:
    """The candidate `CHOOSING_RULE` picks from a development record."""
    best, best_median = None, None
    for candidate in record["candidates"]:
        finals = [run["curve"][-1]["dev_held"] for run in record["runs"] if run["candidate"] == candidate["name"]]
        median = statistics.median(finals)
        if best_median is None or median > best_median:
            best, best_median = candidate["name"], median
    return best


PASS_RULE = ("Exactly two primary comparisons: the counted model (new-words split) against the rule, and the GPT "
             "held to the list (new-words split) against the rule. A primary arm is better than the rule only if, "
             "on the one read over the 260 slip cases, stats.paired gives the verdict a-more for each of seeds 0, 1 "
             "and 2 (once for the counted model), and on the development cases it was right more often than the "
             "rule at each of those seeds. Worse is the mirror. Anything else is not shown to be better. The "
             "verdict is paired's alone; the bootstrap over words is shown beside it and never changes it.")


def frozen_configuration(listed: WordList, development_record: dict, *, lines: dict, authored_sha256: str,
                         ceiling: dict) -> dict:
    """The settings fixed before the authored test is read, with everything a read depends on."""
    chosen = next(c for c in CANDIDATES if c["name"] == choose(development_record))
    medians = {}
    for candidate in development_record["candidates"]:
        finals = [run["curve"][-1]["dev_held"] for run in development_record["runs"]
                  if run["candidate"] == candidate["name"]]
        medians[candidate["name"]] = statistics.median(finals)
    return {"lesson": "narrow model phase 3 (lab-6t3)", "candidate": chosen, "settings": candidate_settings(chosen),
            "seeds": list(SEEDS), "splits": list(examples.SPLITS), "beam": answer.BEAM,
            "choosing_rule": CHOOSING_RULE, "development_medians": medians,
            "development_sha256": configuration_sha256(development_record),
            "pass_rule": PASS_RULE, "counted": "noisy channel and three-gram, add one",
            "word_list_sha256": listed.sha256(), "split_sha256": examples.split_sha256(examples.split(listed)),
            "lines": {name: {"n": len(built.lines), "sha256": built.sha256()} for name, built in lines.items()},
            "authored_sha256": authored_sha256,
            "ceiling": {key: ceiling[key] for key in ("slips", "beyond_limit", "another_as_near")}}


def configuration_sha256(configuration: dict) -> str:
    """The SHA-256 of a configuration as canonical JSON (sorted keys, no spaces)."""
    raw = json.dumps(configuration, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
