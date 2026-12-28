"""What the small model kept and lost: every score of the distillation lesson, with intervals from the shared module.

Every interval and paired comparison comes from `modellab.evaluation.stats` (Wilson for a
rate, Bonett and Price with McNemar's exact p for a paired difference); nothing here
computes one. Pure functions over answers keyed by item id, so a test can check every
figure from hand-made answers.

- **Accuracy** on a split: right answers over items, `stats.rate` with unit `cases`. A
  teacher reply with no label counts as wrong (its answer is None) and is counted apart.
- **Paired**: two answer sets on the same items, matched by item id
  (`stats.paired_shared`), a as the first named.
- **Seeds**: each seed's student is scored on its own (the interval is over items, not
  seeds); the headline is the median seed (with three seeds, the middle one by accuracy;
  a tie goes to the lower seed); every seed is kept. A result from one seed says so.
- **Agreement with the teacher**: the share of items where the student's label equals the
  teacher's, a rate over the items both answered.
- **Copied mistakes**, on the items the teacher got wrong: how many the student got wrong
  with the teacher's same wrong label, wrong with another label, and right; beside the
  count expected if its wrong answers there were spread evenly over the six wrong labels
  ((items both got wrong) / 6, worked out). With fewer than `MIN_TEACHER_ERRORS` teacher
  errors the items are listed and no expectation is given.
- **Outside the task**: the share of strings labelled `other` and the mean top probability.
"""

import hashlib
import json
import statistics
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from modellab.errors import LabError
from modellab.evaluation import stats

from . import task

MIN_TEACHER_ERRORS = 5
WRONG_LABELS = len(task.LABELS) - 1


def _rate(k: int, n: int) -> dict:
    return asdict(stats.rate(k, n, unit="cases"))


def accuracy(items, answers: dict) -> dict:
    """Overall, per label and per tag, with the confusion matrix (gold -> predicted -> count) and unreadable count."""
    right = {item.id: answers.get(item.id) == item.label for item in items}
    by_label, by_tag = {}, {}
    for label in task.LABELS:
        mine = [item for item in items if item.label == label]
        by_label[label] = _rate(sum(right[item.id] for item in mine), len(mine))
    tags = sorted({tag for item in items for tag in (item.tags or ("plain",))})
    for tag in tags:
        mine = [item for item in items if tag in (item.tags or ("plain",))]
        by_tag[tag] = _rate(sum(right[item.id] for item in mine), len(mine))
    confusion = {gold: {said: 0 for said in (*task.LABELS, "none")} for gold in task.LABELS}
    for item in items:
        confusion[item.label][answers.get(item.id) or "none"] += 1
    return {"overall": _rate(sum(right.values()), len(items)), "by_label": by_label, "by_tag": by_tag,
            "confusion": confusion, "unreadable": sum(1 for item in items if answers.get(item.id) is None)}


def outcomes(items, answers: dict) -> dict:
    """Each item's id mapped to whether its answer equals its label."""
    return {item.id: answers.get(item.id) == item.label for item in items}


def paired(items, a: dict, b: dict) -> dict:
    """a minus b on the same items, matched by id."""
    return asdict(stats.paired_shared(outcomes(items, a), outcomes(items, b), unit="cases"))


def agreement(items, student: dict, teacher: dict) -> dict:
    """The rate at which the student's label equals the teacher's, over the items both answered."""
    shared = [item for item in items if student.get(item.id) is not None and teacher.get(item.id) is not None]
    return _rate(sum(student[item.id] == teacher[item.id] for item in shared), len(shared))


def copied(items, teacher: dict, student: dict) -> dict:
    """The teacher's mistakes and what the student did on each."""
    rows, same, other, right = [], 0, 0, 0
    for item in items:
        said = teacher.get(item.id)
        if said == item.label:
            continue
        mine = student.get(item.id)
        kind = "right" if mine == item.label else ("same wrong label" if mine == said else "other wrong label")
        same += kind == "same wrong label"
        other += kind == "other wrong label"
        right += kind == "right"
        rows.append({"id": item.id, "query": item.query, "label": item.label, "teacher": said, "student": mine,
                     "kind": kind})
    errors = len(rows)
    both_wrong = same + other
    expected = both_wrong / WRONG_LABELS if errors >= MIN_TEACHER_ERRORS else None
    return {"teacher_errors": errors, "same_wrong_label": same, "other_wrong_label": other, "right": right,
            "both_wrong": both_wrong, "expected_same_if_even": expected, "items": rows}


def outside(strings: list[dict], answers: dict) -> dict:
    """`answers` maps an outside item's id to (label, top probability) or None."""
    given = [answers.get(item["id"]) for item in strings]
    labelled = [answer for answer in given if answer is not None]
    other = sum(1 for label, _ in labelled if label == "other")
    return {"other": _rate(other, len(strings)), "answered": len(labelled),
            "mean_top_probability": statistics.fmean(p for _, p in labelled) if labelled else None,
            "labels": dict(Counter(label for label, _ in labelled))}


def median_seed(per_seed: dict) -> int:
    """The seed whose overall accuracy is the median: the middle by (right, then lower seed first)."""
    ordered = sorted(per_seed, key=lambda seed: (per_seed[seed]["overall"]["k"], -seed))
    return ordered[(len(ordered) - 1) // 2] if len(ordered) % 2 == 0 else ordered[len(ordered) // 2]


def over_seeds(per_seed_scores: dict) -> dict:
    """Every seed's overall rate and which seed is the headline."""
    seeds = sorted(per_seed_scores)
    middle = median_seed(per_seed_scores)
    return {"seeds": seeds, "median_seed": middle,
            "note": "one seed; another may differ" if len(seeds) == 1 else None,
            "right_by_seed": {str(seed): per_seed_scores[seed]["overall"]["k"] for seed in seeds}}


def soft_against_hard(items, soft: dict, hard: dict) -> dict:
    """Soft minus hard, seed by seed (matched by seed), and the design's sentence rule.

    "The soft arm scored higher" (or lower) only when, for the median seed of the soft arm,
    the paired interval excludes zero and every shared seed's difference has the same sign;
    otherwise the two kinds of target cannot be told apart on this set."""
    shared = sorted(set(soft) & set(hard))
    by_seed = {seed: paired(items, soft[seed], hard[seed]) for seed in shared}
    if not shared:
        return {"by_seed": {}, "sentence": None}
    scores = {seed: accuracy(items, soft[seed]) for seed in shared}
    middle = median_seed(scores)
    signs = {(by_seed[seed]["difference"] > 0) - (by_seed[seed]["difference"] < 0) for seed in shared}
    head = by_seed[middle]
    excludes = head["shown"] and (head["low"] > 0 or head["high"] < 0)
    if excludes and len(signs) == 1 and 0 not in signs:
        sentence = "The soft arm scored higher." if signs == {1} else "The soft arm scored lower."
    else:
        sentence = "On this set the two kinds of target cannot be told apart."
    return {"by_seed": {str(seed): by_seed[seed] for seed in shared}, "median_seed": middle,
            "seeds": len(shared), "note": "one seed; another may differ" if len(shared) == 1 else None,
            "sentence": sentence}


def spread(values: list[float]) -> dict | None:
    """The median, minimum, maximum and count of the values, or None when there are none."""
    if not values:
        return None
    return {"median": statistics.median(values), "min": min(values), "max": max(values), "n": len(values)}


# ---- reading the test split once ----


class TestReadRefused(LabError):
    """The test split was read before with another configuration, and no change was recorded."""

    __test__ = False  # not a pytest test class

    def __init__(self, before: str, now: str):
        super().__init__(
            "distil_test_read",
            "The authored test split has already been read with another configuration.",
            hint=f"It was read with configuration {before[:12]}; this one is {now[:12]}. Record the change and "
                 "its reason, or score with the configuration that was read.", status=409)


def configuration_sha256(configuration: dict) -> str:
    """The SHA-256 of the configuration as canonical JSON (sorted keys, no spaces)."""
    raw = json.dumps(configuration, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class TestReads:
    """The record of every time the authored test split was opened for final scores (a JSON file).

    `open(configuration)` gives the test items. The first read records the configuration's
    SHA-256. A later read with the same configuration is allowed and recorded as a repeat
    (the scores are the same computation). A read with another configuration is refused
    (`TestReadRefused`) unless `change` gives the reason, which is recorded with it, so
    any second look at the test with a changed choice is visible in the record. A reason
    given for a repeat is recorded with it too.

    The file is a path, or (for a student's own folder, kept through `safefs`) a `read()`
    giving its bytes or None and a `write(raw)`."""

    __test__ = False

    def __init__(self, path: Path | None = None, *, read=None, write=None):
        self.path = Path(path) if path is not None else None
        self._read = read or (lambda: self.path.read_bytes() if self.path.exists() else None)
        self._write = write or (lambda raw: self.path.write_bytes(raw))

    def reads(self) -> list[dict]:
        """Every recorded read, oldest first; empty when the file does not exist yet."""
        raw = self._read()
        if raw is None:
            return []
        return json.loads(raw)["reads"]

    def open(self, configuration: dict, *, change: str | None = None, items=None):
        """Record this read and give the test items (`items` if given); refused if the configuration differs from
        the last read's and no `change` is given."""
        digest = configuration_sha256(configuration)
        reads = self.reads()
        entry = {"configuration_sha256": digest, "at": datetime.now(UTC).isoformat(timespec="seconds")}
        if reads:
            last = reads[-1]["configuration_sha256"]
            if last == digest:
                entry["repeat"] = True
                if change is not None and change.strip():
                    entry["change"] = change.strip()
            elif change is None or not change.strip():
                raise TestReadRefused(last, digest)
            else:
                entry["change"] = change.strip()
        reads.append(entry)
        self._write((json.dumps({"about": "Each time the authored test split was opened for the "
                                          "distillation lesson's final scores.", "reads": reads},
                                indent=1) + "\n").encode("utf-8"))
        return task.load_authored().test if items is None else items
