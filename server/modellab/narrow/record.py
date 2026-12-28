"""The lesson's recorded run: train the frozen settings through the lab's own run path, read the authored test once.

    cd server && uv run --offline python -m modellab.narrow.record --data <empty folder> --out tests/fixtures/narrow

A lab of its own in `--data` (never the person's data folder) starts one run of the frozen
setting (`frozen.json`), both splits, seeds 0, 1 and 2, through `NarrowLab.start`, the same
path the page's Start takes, then reads the authored test once through `NarrowLab.read_test`.
It writes `final.json` (the run's record, its development scores, every figure of the read
and each item's offers by every arm, which only the tests read) and `test_reads.json` (the
read, as the run kept it), and `reduce` makes the page's `narrowRecorded.json` from it
(counts only: no test item's text or outcome).

"""

import argparse
import json
import sys
import time
from pathlib import Path

from . import authored, evaluate, experiment, jobs
from .store import TEST_READS, MAX_TEST_READS_BYTES

FINAL = "final.json"
READS = "test_reads.json"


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
    body = {"candidate": frozen["candidate"]["name"], "seeds": 3, "splits": ["new", "known"]}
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
        time.sleep(5)
    training_seconds = time.perf_counter() - started
    if record["state"] != "complete":
        raise SystemExit(f"the run ended {record['state']}: {record['error']}")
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


DISTIL_RECORDED = Path(__file__).parents[3] / "web" / "src" / "features" / "distil" / "distilRecorded.json"
STEPS_RECORDED = Path(__file__).parents[1] / "thinking" / "steps_recorded.json"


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


DEVELOPMENT = Path(__file__).parents[2] / "tests" / "fixtures" / "narrow" / "development.json"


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


def reduce(final: dict, development: dict | None = None) -> dict:
    """What the page shows of the recorded run: counts and intervals, never a test item's text or outcome."""
    test = final["test"]
    run_record = final["run"]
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
        "dev": {"arms": final["dev"]["arms"], "by_kind": final["dev"]["by_kind"]},
        "scores": test["scores"],
        "against_rule": test["against_rule"],
        "verdicts": test["verdicts"],
        "right_beyond_limit": test["right_beyond_limit"],
        "completion": test["completion"],
        "outpost_slips": test["outpost_slips"],
        "timing": test["timing"],
        "looks_before": test["looks_before"], "looks_after": test["looks_after"],
        "reads": 1,
        "measured": final["measured"],
        "before": measured_before(),
        "development": development_summary(development or json.loads(DEVELOPMENT.read_text(encoding="utf-8"))),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.data.exists() and any(args.data.iterdir()):
        raise SystemExit("--data must be an empty or new folder, never a lab's own data")
    run(args.data, args.out, log=lambda line: print(line, flush=True))
    print(f"written: {args.out / FINAL} and {args.out / READS}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
