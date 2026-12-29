"""The lesson's recorded run: train the frozen settings through the lab's own run path, read the authored test once.

    cd server && uv run --offline python -m modellab.narrow.record --data <empty folder> --out tests/fixtures/narrow

A lab of its own in `--data` (never the person's data folder) starts one run of the frozen
setting (`frozen.json`), both splits, seeds 0, 1 and 2, through `NarrowLab.start`, the same
path the page's Start takes, then reads the authored test once through `NarrowLab.read_test`.
It writes `final.json` (the run's record, its development scores, every figure of the read
and each item's offers by every arm, which only the tests read) and `test_reads.json` (the
read, as the run kept it), and `reduce` makes the page's `narrowRecorded.json` from it
(counts only: no test item's text or outcome).

**The amendment of 29 December 2026** (`amendment.json`): after the read, 3 development slips
were found to be the same strings as words of queries the read scored (2 authored slips and a
word of a nonsense string), and `examples.development_cases` now leaves such slips out. `final.json` is kept as it was made, on all 444 development cases;
`reduce` gives the page the development figures on the 441 that remain, worked out from the
offer each arm made on each development case, which `final.json` records (`on_development`),
so no model is run again and the authored test is not read. The curves at each check, the
candidates' development record and the times per answer were counted on all 444 and are
kept as measured.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from modellab import paths
from modellab.evaluation import stats
from . import authored, evaluate, examples, experiment, jobs, words
from .store import TEST_READS, MAX_TEST_READS_BYTES

FINAL = "final.json"
READS = "test_reads.json"
AMENDMENT = Path(__file__).with_name("amendment.json")


def run(data_dir: Path, out: Path, log=print, *, steps: int | None = None, items=None, cases=None,
        completion_words=None) -> dict:
    """The recorded run and its one read; `steps`, `items`, `cases` and `completion_words` are for the tests' dry
    run only."""
    frozen = evaluate.frozen()
    if frozen is None:
        raise SystemExit("no frozen configuration: freeze the settings first")
    if frozen["authored_sha256"] != authored.file_sha256():
        raise SystemExit("the authored file is not the one the frozen configuration names")
    data_dir.mkdir(parents=True, exist_ok=True)
    lab = jobs.NarrowLab(data_dir, items=items, completion_words=completion_words)
    if cases is not None:
        lab._cache["cases"] = cases
    load_start = experiment.machine_load()
    memory_start = experiment.peak_memory_bytes()
    started = time.perf_counter()
    run_id = _train_frozen(lab, frozen, steps, log)
    training_seconds = time.perf_counter() - started
    log("training done; reading the test once")
    result = lab.read_test(lab.store.record(run_id), None, keep_items=True)
    reads = json.loads(lab.store.read_raw(run_id, TEST_READS, MAX_TEST_READS_BYTES))
    final = {
        "lesson": "narrow model phase 3 (lab-6t3), the one read",
        "frozen_sha256": experiment.configuration_sha256(frozen),
        "frozen": frozen,
        "authored": authored.summary(),
        "authored_sha256": authored.file_sha256(),
        "run": lab.store.record(run_id),
        "dev": lab.get(run_id)["dev"],
        "test": result,
        "measured": {"training_wall_seconds": round(training_seconds, 1), "load_start": load_start,
                     "load_end": experiment.machine_load(), "peak_memory_bytes_start": memory_start,
                     "peak_memory_bytes_end": experiment.peak_memory_bytes()},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / FINAL).write_text(json.dumps(final, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / READS).write_text(json.dumps(reads, indent=1) + "\n", encoding="utf-8")
    return final


def _train_frozen(lab: jobs.NarrowLab, frozen: dict, steps: int | None, log, *, poll: float = 5) -> str:
    """Start one run of the frozen setting, both splits, seeds 0, 1 and 2, through `NarrowLab.start` (the page's
    Start), wait for it, and give its id; a run that does not complete ends the program."""
    body = {"candidate": frozen["candidate"]["name"], "seeds": len(experiment.SEEDS), "splits": list(examples.SPLITS)}
    reply = lab.start(body if steps is None else {**body, "steps": steps})
    run_id = reply["id"]
    last = None
    while True:
        record = lab.get(run_id)
        if record["state"] not in jobs.RUNNING:
            break
        progress = record.get("progress") or {}
        now = (progress.get("split"), progress.get("seed"), progress.get("step"))
        if now != last:
            log(f"{now} load {experiment.machine_load()['load_1m']}")
            last = now
        time.sleep(poll)
    if record["state"] != "complete":
        raise SystemExit(f"the run ended {record['state']}: {record['error']}")
    return run_id


RETRAINED = "retrained.json"
RETRAINED_RECORD = paths.SERVER / "tests" / "fixtures" / "narrow" / RETRAINED
RETRAIN_CAUSE = (
    "Found on 29 December 2026, after the one read of 28 December 2026, by a review that counted by code. "
    "examples.training_lines applied its protect step to the known-words split only. The new-words split kept out "
    "the test and development words but not a training word's slip that is the same string as an authored slip of a "
    "test word, which can happen because two words can share a slip. And the protect step's set "
    "(authored.protected_slips and the development slips) never held the words of the 30 nonsense strings the read "
    "also scores, so neither split kept those out.")
RETRAIN_FIX = (
    "Both splits now leave out, after the protect step, every line but word>word. whose typed word equals a word of "
    "a query the read scores (authored.held_out_words), and no nothing string is such a word. Exact equality only: "
    "the one-edit rule stays the known-words split's alone, as the design has it, since the owner asked for the "
    "leaked lines to be removed.")


def removed_counts(lab: jobs.NarrowLab) -> dict:
    """For each split, the lines of 28 December 2026 that the clean lines leave out, by where their typed word is
    held out: counts only, never which."""
    slips = set(authored.protected_slips())
    nonsense = {word for item in authored.nonsense() for word in words.split(item["query"])}
    held_out = authored.held_out_words()
    found = {}
    for name in examples.SPLITS:
        before, now = lab.lines(name, before=True), lab.lines(name)
        out = [typed for typed, answer in map(examples.parse, before.lines) if typed in held_out and typed != answer]
        typed_out = set(out)
        found[name] = {
            "lines": len(out), "typed_words": len(typed_out),
            "authored_slips": {"lines": sum(typed in slips for typed in out), "words": len(typed_out & slips)},
            "nonsense_words": {"lines": sum(typed in nonsense and typed not in slips for typed in out),
                               "words": len((typed_out & nonsense) - slips)},
            "other_query_words": {"lines": sum(typed not in nonsense and typed not in slips for typed in out)},
            "nothing_lines": {"before": before.kinds.count("nothing"), "now": now.kinds.count("nothing")},
            "before": {"n": len(before.lines), "sha256": before.sha256()},
            "now": {"n": len(now.lines), "sha256": now.sha256()}}
    return found


def retrain(data_dir: Path, out: Path, log=print, *, steps: int | None = None, cases=None) -> dict:
    """The frozen setting trained again on the clean lines (lab-jr5) through the lab's own run path, scored on the
    development cases only; the authored test is not read. `steps` and `cases` are for the tests' dry run only."""
    frozen = evaluate.frozen()
    if frozen is None:
        raise SystemExit("no frozen configuration")
    data_dir.mkdir(parents=True, exist_ok=True)
    # No authored item is given: nothing here reads the authored test (read_test is never called).
    lab = jobs.NarrowLab(data_dir, items=lambda: [], completion_words=lambda: ())
    if cases is not None:
        lab._cache["cases"] = cases
    load_start = experiment.machine_load()
    memory_start = experiment.peak_memory_bytes()
    started = time.perf_counter()
    run_id = _train_frozen(lab, frozen, steps, log)
    training_seconds = time.perf_counter() - started
    got = lab.get(run_id)
    if got["test_reads"] or got["test"] is not None:
        raise SystemExit("the retrained run read the authored test")
    retrained = {
        "lesson": "narrow model (lab-jr5): the frozen setting trained again on clean lines, scored on development only",
        "on": got["ended"][:10],
        "decided_by": "the owner, on 29 December 2026: remove the leaked lines, retrain on the CPU and recount on "
                      "development data only; the one read cannot be repeated",
        "cause": RETRAIN_CAUSE, "fix": RETRAIN_FIX,
        "removed": removed_counts(lab),
        "frozen_sha256": experiment.configuration_sha256(frozen),
        "candidate": frozen["candidate"],
        "run": lab.store.record(run_id),
        "dev": got["dev"],
        "authored_test_read": False,
        "measured": {"training_wall_seconds": round(training_seconds, 1), "load_start": load_start,
                     "load_end": experiment.machine_load(), "peak_memory_bytes_start": memory_start,
                     "peak_memory_bytes_end": experiment.peak_memory_bytes()},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / RETRAINED).write_text(json.dumps(retrained, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return retrained


def retrained_summary(retrained: dict, final: dict, cases=None) -> dict:
    """What the page shows of the retraining: each development count of the recorded run on the 441 beside the
    retrained run's, arm by arm, and each arm's margin over the rule, with the lines left out (counts only)."""
    wanted = development_now() if cases is None else cases
    before = on_development(final["dev"], wanted)
    after = on_development(retrained["dev"], wanted)
    return {
        "on": retrained["on"], "removed": retrained["removed"], "candidate": retrained["candidate"]["name"],
        "seeds": retrained["run"]["seeds"], "splits": retrained["run"]["splits"],
        "arms": {arm: {"before": before["arms"][arm], "after": after["arms"][arm]} for arm in before["arms"]},
        "margins": {arm: {"before": before["rights"][arm] - before["rights"]["rule"],
                          "after": after["rights"][arm] - after["rights"]["rule"]}
                    for arm in before["rights"] if arm != "rule"},
        "trained": {name: {key: entry[key] for key in ("seconds", "steps_done", "threads", "load_before", "load_after")}
                    for name, entry in retrained["run"]["trained"].items()},
        "measured": retrained["measured"], "threads": retrained["run"]["conditions"]["threads"],
    }


DISTIL_RECORDED = paths.REPOSITORY / "web" / "src" / "features" / "distil" / "distilRecorded.json"
STEPS_RECORDED = paths.PACKAGE / "thinking" / "steps_recorded.json"


def measured_before() -> dict:
    """What the lab measured before this lesson on a narrow job (section 2): the topic task's recorded test read and
    the worked-steps sums, read from their own records."""
    topics = json.loads(DISTIL_RECORDED.read_text(encoding="utf-8"))
    sums = json.loads(STEPS_RECORDED.read_text(encoding="utf-8"))
    by_form: dict = {}
    for arm in sums["arms"]:
        last = arm["curve"][-1]
        by_form.setdefault(arm["form"], []).append({"seed": arm["seed"], "right": last["right"],
                                                    "checked": last["checked"]})
    return {"topics": {model["id"]: model["test"] for model in topics["models"]},
            "unseen": topics["words"], "sums": by_form, "sums_steps": sums["steps"],
            "sums_recorded_at": sums["recorded_at"]}


DEVELOPMENT = paths.SERVER / "tests" / "fixtures" / "narrow" / "development.json"


def development_summary(development: dict) -> dict:
    """Each candidate's seeds on the development cases: right held and free, of how many, the time and the load."""
    by_candidate: dict = {}
    for entry in development["runs"]:
        last = entry["curve"][-1]
        by_candidate.setdefault(entry["candidate"], []).append({
            "seed": entry["seed"], "dev_held": last["dev_held"], "dev_free": last["dev_free"], "dev_n": last["dev_n"],
            "seconds": entry["wall_seconds"], "threads": entry["threads"], "load_1m": entry["load_before"]["load_1m"],
            "load_after_1m": entry["load_after"]["load_1m"], "peak_memory_bytes": entry["peak_memory_bytes"]})
    return by_candidate


def amendment() -> dict:
    """The dated amendment to the lesson's development cases, made after the one read."""
    return json.loads(AMENDMENT.read_text(encoding="utf-8"))


def on_development(recorded: dict, cases) -> dict:
    """A run's recorded development scores (its `dev`, with each arm's offer on each case) on `cases` only: each
    recorded case is kept when it is one of `cases` (same id, slip, word and kind), and every count and interval is
    worked out again from the kept offers. Nothing is run."""
    wanted = {case.id: case for case in cases}
    kept = [examples.Case(row["id"], row["slip"], row["word"], row["kind"]) for row in recorded["cases"]
            if row["id"] in wanted]
    if kept != list(wanted.values()):
        raise ValueError("the recorded development cases are not the cases asked for, as the code makes them")
    offers = {row["id"]: row["offers"] for row in recorded["cases"] if row["id"] in wanted}
    arms = list(recorded["arms"])
    outcomes = {arm: {case.id: offers[case.id][arm] == case.word for case in kept} for arm in arms}
    rights = {arm: sum(outcomes[arm].values()) for arm in arms}
    return {"arms": {arm: asdict(stats.rate(rights[arm], len(kept), unit="cases")) for arm in arms},
            "by_kind": {arm: evaluate.by_kind(kept, outcomes[arm]) for arm in arms},
            "rights": rights}


def verdicts_on(verdicts: dict, rights: dict) -> dict:
    """The read's verdicts with each development margin, and the pass rule's conclusion, worked out again from
    development `rights`; each paired verdict on the authored slips is the read's own, unchanged."""
    found = {}
    for comparison, verdict in verdicts.items():
        margins = [rights[arm] - rights["rule"] for arm in verdict["arms"]]
        conclusion = evaluate.conclusion([{"verdict": v} for v in verdict["verdicts"]], margins)
        if verdict.get("note"):  # the pass rule needs seeds 0, 1 and 2
            conclusion = "not shown"
        found[comparison] = {**verdict, "development_margins": margins, "conclusion": conclusion}
    return found


def development_now() -> list:
    """The development cases as the code makes them now, on the built-in sample."""
    listed = words.sample()
    return examples.development_cases(listed, examples.split(listed))


def reduce(final: dict, development: dict | None = None, *, cases=None) -> dict:
    """What the page shows of the recorded run: counts and intervals, never a test item's text or outcome. Its
    development scores are on `cases`, by default the development cases as the code makes them now
    (`on_development`); the tests' dry run gives its own few."""
    test = final["test"]
    run_record = final["run"]
    dev = on_development(final["dev"], development_now() if cases is None else cases)
    return {
        "read_at": run_record["ended"],
        "frozen": {key: final["frozen"][key] for key in ("candidate", "development_medians", "choosing_rule",
                                                          "pass_rule", "ceiling") if key in final["frozen"]},
        "authored": final["authored"],
        "candidate": run_record["candidate"], "settings": run_record["settings"], "seeds": run_record["seeds"],
        "splits": run_record["splits"], "lines": run_record["lines"], "conditions": run_record["conditions"],
        "trained": {name: {key: entry[key] for key in ("curve", "seconds", "steps_done", "threads", "parameters",
                                                         "weight_bytes", "weights_bytes", "load_before", "load_after",
                                                         "peak_memory_bytes")}
                    for name, entry in run_record["trained"].items()},
        "dev": {"arms": dev["arms"], "by_kind": dev["by_kind"]},
        "amendment": amendment(),
        "scores": test["scores"],
        "against_rule": test["against_rule"],
        "verdicts": verdicts_on(test["verdicts"], dev["rights"]),
        "right_beyond_limit": test["right_beyond_limit"],
        "completion": test["completion"],
        "outpost_slips": test["outpost_slips"],
        "timing": test["timing"],
        "looks_before": test["looks_before"], "looks_after": test["looks_after"],
        "reads": 1,
        "measured": final["measured"],
        "before": measured_before(),
        "development": development_summary(development or json.loads(DEVELOPMENT.read_text(encoding="utf-8"))),
        "retrained": retrained_summary(retrained, final) if (retrained := _retrained(cases)) else None,
    }


def _retrained(cases) -> dict | None:
    """The committed record of the retraining (lab-jr5), for the built-in sample's cases only: the tests' dry run,
    which gives its own few cases, has none."""
    if cases is not None or not RETRAINED_RECORD.exists():
        return None
    return json.loads(RETRAINED_RECORD.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retrain", action="store_true",
                        help="train the frozen setting again on the clean lines and score development only (lab-jr5)")
    parser.add_argument("--steps", type=int, default=None, help="updates a seed, for timing only (with --retrain)")
    args = parser.parse_args(argv)
    if args.data.exists() and any(args.data.iterdir()):
        raise SystemExit("--data must be an empty or new folder, never a lab's own data")
    if args.retrain:
        retrain(args.data, args.out, log=lambda line: print(line, flush=True), steps=args.steps)
        print(f"written: {args.out / RETRAINED}", flush=True)
        return 0
    run(args.data, args.out, log=lambda line: print(line, flush=True))
    print(f"written: {args.out / FINAL} and {args.out / READS}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
