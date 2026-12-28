"""The topic task's side of a synthetic set: its plan, and the funnel steps that need its labels.

**The plan.** Labels × styles × repeats calls, each asking the teacher for `count` queries
with the generation prompt (`task.GENERATION_TEMPLATE`); by default 7 × 6 × 8 = 336 calls
and 3,360 lines asked for. Calls go repeat by repeat (every label in every style, then the
next repeat), so a set stopped early still has every label and style alike; call `n` has
the seed `seed + n`. Sampling as the design gives it: temperature 0.9, top-p 0.95, at most
400 tokens, thinking off, no log-probabilities. At most `MAX_CALLS` calls and
`MAX_RAW_LINES` lines asked for; an edited prompt is at most 2,000 bytes and keeps
`{count}`, `{label}` and `{description}`.

**The funnel, in order.** Plan, generate, then the task-free steps of `funnel.py` (parse
and check, exact duplicates, near duplicates, protect the held-back sets), then the steps
here: the teacher labels again, balance, split.

**Protect before the teacher labels again** (the design drew them the other way round). A
labelling call sends the line to the teacher, and phase 1 settled that no query of the
authored test split is ever sent to a model; a generated line that copies one is exactly
such a query. So the protect step runs first and the labelling pass never sees what it
removes, and `labelling_body` refuses a line that is a test query whatever the funnel did.
The protected sets are every authored development and test query and every outside-task
string (70 + 210 + 70); the thresholds are three-grams at 0.6 (chosen in phase 2's review on
the development split and copies planted in it, `funnel.PROTECT_THRESHOLD`) and words less
the stop list at 0.8 (the design review's).

**The teacher labels again.** Each surviving line is labelled with phase 1's labelling
call (`task.labelling_request`: temperature 0, the reply held to the seven labels, the top
20 log-probabilities). The line's label for training is the teacher's hard label from that
call (`teacher.hard_label`); the label the generation prompt asked for is kept beside it
(`written_for`), so a disagreement can be shown. Its soft target is the distribution read
at the label's own token (`Call.reading`). Removed: lines whose relabel disagrees with the
label they were written for (the filter is on by default and can be switched off, when
such a line is kept under the teacher's label and counted); unreadable lines (no label, or
unmatched mass above a half); lines the labelling pass has not reached ("not labelled",
after a stopped job or a re-run with another threshold). The teacher's mean entropy and
the share with top probability below 0.9 are recorded before and after the step.

**Balance.** Each label is capped at 1.5 times the smallest label's count (among labels
with any lines), keeping the earliest by call number.

**Split.** A tenth of each label (rounded down), chosen by `random.Random(seed)` over the
lines sorted by call, is held back as the teacher-written test.

**Coverage**, beside the funnel (nothing removed): lengths in bins of five characters,
distinct words, the ten commonest words per label (stop list removed), the share of
lines containing their own label's name set beside the same share in the authored test
split, the share of the authored test's words found anywhere in the kept lines, and kept
lines per style. Reading the test split's words here chooses nothing and sends nothing.
"""

import random
import re
import statistics
from collections import Counter
from dataclasses import dataclass

from modellab.errors import LabError
from modellab.knowledge.ollama_transport import DISTIL_GENERATE, DISTIL_LABEL

from . import funnel, rule, task, teacher
from .funnel import Line, Removals, Step, by_group
from .generate import PlannedCall, chat_body, reply_bytes, reply_content

VERSION = 1
TEACHER = "qwen3:1.7b"
DEFAULTS = {"model": TEACHER, "repeats": 8, "count": 10, "seed": 1, "template": task.GENERATION_TEMPLATE,
            "temperature": 0.9, "top_p": 0.95, "num_predict": 400}
MAX_CALLS = 600
MAX_RAW_LINES = 6000
MAX_COUNT = 20
MAX_NUM_PREDICT = 1000
MAX_MODEL_CHARACTERS = 200
UNCERTAIN_BELOW = 0.9
CAP_FACTOR = 1.5
HELD_SHARE = 0.1
CLEANING = {"near_threshold": funnel.NEAR_THRESHOLD, "relabel_filter": True}
TOP_WORDS = 10


class TestQuerySent(LabError):
    """A labelling request was about to send a query of the authored test split."""

    __test__ = False  # not a pytest class

    def __init__(self):
        super().__init__("distil_test_query", "A line about to be labelled is a query of the authored test split, "
                         "which no model may see.", "This is a fault in the lab; nothing was sent.", 500)


# ---- the plan ----


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def settings(spec: dict) -> tuple[dict, list[str]]:
    """The plan's settings, defaults filled in, and every reason it cannot run (in words)."""
    chosen = {**DEFAULTS, **{key: value for key, value in (spec or {}).items() if key in DEFAULTS}}
    refusals = []
    model = chosen["model"]
    if not isinstance(model, str) or not model.strip() or len(model) > MAX_MODEL_CHARACTERS:
        refusals.append("the model must be named")
    if not _whole(chosen["repeats"]) or chosen["repeats"] < 1:
        refusals.append("repeats must be a whole number from 1")
    if not _whole(chosen["count"]) or not 1 <= chosen["count"] <= MAX_COUNT:
        refusals.append(f"the queries asked for in each call must be a whole number from 1 to {MAX_COUNT}")
    if not _whole(chosen["seed"]) or not 0 <= chosen["seed"] <= 2**31 - 1 - MAX_CALLS:
        refusals.append("the seed must be a whole number from 0")
    if not _number(chosen["temperature"]) or not 0 <= chosen["temperature"] <= 2:
        refusals.append("the temperature must be a number from 0 to 2")
    if not _number(chosen["top_p"]) or not 0 < chosen["top_p"] <= 1:
        refusals.append("top-p must be above 0 and at most 1")
    if not _whole(chosen["num_predict"]) or not 1 <= chosen["num_predict"] <= MAX_NUM_PREDICT:
        refusals.append(f"the token limit must be a whole number from 1 to {MAX_NUM_PREDICT:,}")
    template = chosen["template"]
    if not isinstance(template, str):
        refusals.append("the prompt must be text")
    else:
        missing = [mark for mark in task.REQUIRED_PLACEHOLDERS if mark not in template]
        if missing:
            refusals.append(f"the prompt must contain {', '.join(missing)}")
        if len(template.encode("utf-8")) > task.MAX_TEMPLATE_BYTES:
            refusals.append(f"the prompt may be at most {task.MAX_TEMPLATE_BYTES:,} bytes")
        elif _holds_test_query(template):
            refusals.append("the prompt holds a query of the authored test split, which is never sent to a model")
    if _whole(chosen["repeats"]) and chosen["repeats"] >= 1:
        calls = len(task.LABELS) * len(task.STYLES) * chosen["repeats"]
        if calls > MAX_CALLS:
            refusals.append(f"a set may make at most {MAX_CALLS} calls; this plan makes {calls:,}")
        elif _whole(chosen["count"]) and calls * chosen["count"] > MAX_RAW_LINES:
            refusals.append(f"a set may ask for at most {MAX_RAW_LINES:,} lines; this plan asks for "
                            f"{calls * chosen['count']:,}")
    return chosen, refusals


def _words_of(text: str) -> str:
    return " " + " ".join(re.findall(r"[a-z0-9']+", task.normalise(text))) + " "


def _holds_test_query(template: str) -> bool:
    """Whether the prompt holds an authored test query as whole words (case, accents and spacing ignored)."""
    words = _words_of(template)
    return any(_words_of(query) in words for query in _TEST_QUERIES)


def planned_calls(settings: dict) -> list[PlannedCall]:
    """One generation call per repeat, label and style, numbered from 1, each with its prompt."""
    calls = []
    for repeat in range(1, settings["repeats"] + 1):
        for label in task.LABELS:
            for style in task.STYLES:
                prompt = task.generation_prompt(settings["template"], count=settings["count"], label=label,
                                                style=style)
                calls.append(PlannedCall(number=len(calls) + 1, prompt=prompt,
                                         meta={"label": label, "style": style, "repeat": repeat}))
    return calls


def generation_body(settings: dict, call: PlannedCall) -> dict:
    """The chat body of one planned call, its seed the settings' seed plus the call's number."""
    return chat_body(settings["model"], call.prompt, temperature=settings["temperature"], top_p=settings["top_p"],
                     seed=settings["seed"] + call.number, num_predict=settings["num_predict"])


_TEST_QUERIES = frozenset(item.query for item in task.load_authored().test)


def labelling_body(model: str, text: str) -> dict:
    """Phase 1's labelling request for one line; refuses a query of the authored test split."""
    if task.normalise(text).strip() in _TEST_QUERIES:
        raise TestQuerySent()
    return task.labelling_request(model, text)


def protected() -> list[funnel.Protected]:
    """The authored development and test queries and the outside strings, each marked with its set."""
    authored = task.load_authored()
    return ([funnel.Protected(item.query, "dev") for item in authored.dev]
            + [funnel.Protected(item.query, "test") for item in authored.test]
            + [funnel.Protected(item["query"], "outside") for item in task.load_outside()])


# ---- the teacher labels again ----


@dataclass(frozen=True)
class Labelled:
    """A line the teacher labelled: where it came from, the label it was written for and the teacher's reading."""

    text: str
    written_for: str  # the label the generation prompt asked for
    call: int
    index: int
    label: str  # the teacher's hard label from the labelling pass: the label trained on
    distribution: dict  # the teacher's distribution over the seven labels, at the label's token
    top_p: float
    entropy: float
    unmatched: float

    @property
    def group(self) -> str:
        """The teacher's label, by which the later steps count lines."""
        return self.label


def _certainty(readings) -> dict:
    readings = list(readings)
    uncertain = sum(1 for reading in readings if reading.top_p < UNCERTAIN_BELOW)
    return {"readable": len(readings), "uncertain": uncertain,
            "share": uncertain / len(readings) if readings else None,
            "mean_entropy": statistics.fmean(reading.entropy for reading in readings) if readings else None}


def soft_target(distribution: dict) -> dict:
    """The distribution divided by its own sum, so it sums to one.

    `teacher.read_labels` divides the seven sums by their total clamped at one; Ollama's
    rounded log-probabilities can make that total a little over one (by 6 x 10^-8 in a real
    reply), so its distribution may sum to a little over one. The training target may not."""
    total = sum(distribution.values())
    return {label: value / total for label, value in distribution.items()}


def relabel(entering: list[Line], calls: dict, *, filter_on: bool = True) -> tuple[list[Labelled], Step, dict]:
    """`calls` maps a line's text to its labelling `teacher.Call`, or to None when the reply could not be read.

    Every disagreement's line is kept with its pair (up to `funnel.PROTECT_PAIRS`), not only
    three: the lines written for one label that the teacher put under another are what the
    page shows of the teacher's labels."""
    kept, removals = [], Removals(funnel.PROTECT_PAIRS)
    readable, kept_readings, disagreed, disagreed_kept, not_labelled, unreadable = [], [], 0, 0, 0, 0
    disagreements: Counter = Counter()  # (written for, the teacher's label) -> lines
    for line in entering:
        if line.text not in calls:
            not_labelled += 1
            removals.add("not labelled", line.text)
            continue
        call = calls[line.text]
        reading = call.reading if call is not None else None
        if call is None or call.label is None or reading is None or not reading.readable:
            unreadable += 1
            removals.add("unreadable", line.text)
            continue
        readable.append(reading)
        if call.label != line.group:
            disagreed += 1
            disagreements[(line.group, call.label)] += 1
            if filter_on:
                removals.add("disagrees with the label it was written for", line.text,
                             {"text": line.text, "written_for": line.group, "teacher": call.label})
                continue
            disagreed_kept += 1
        soft = soft_target(reading.distribution)
        kept.append(Labelled(text=line.text, written_for=line.group, call=line.call, index=line.index,
                             label=call.label, distribution=soft, top_p=soft[reading.top],
                             entropy=reading.entropy, unmatched=reading.unmatched))
        kept_readings.append(reading)
    certainty = {"before": _certainty(readable), "after": _certainty(kept_readings), "below": UNCERTAIN_BELOW}
    groups = by_group(entering, [Line(line.text, line.written_for) for line in kept])
    step = Step(id="relabel", label="The teacher labels again", entered=len(entering), left=len(kept),
                removed=removals.list(), by_group=groups,
                figures={"filter": filter_on, "disagreed": disagreed, "disagreed_kept": disagreed_kept,
                         "not_labelled": not_labelled, "unreadable": unreadable, "certainty": certainty,
                         "mean_unmatched": statistics.fmean(r.unmatched for r in readable) if readable else None,
                         "by_teacher_label": dict(Counter(line.label for line in kept)),
                         # Every disagreement as [written for, the teacher's label, lines], so all can be shown.
                         "disagreements": [[written, said, n] for (written, said), n in sorted(disagreements.items())]})
    return kept, step, certainty


def label_calls(model: str, entries: list[dict]) -> dict:
    """Each labelled line's call, read again from its journalled reply (the latest that ended ok)."""
    calls = {}
    for entry in entries:
        text = entry.get("text")
        if entry.get("ended") != "ok" or not isinstance(text, str):
            continue
        body = teacher.encode(task.labelling_request(model, text))
        raw = reply_bytes(entry)
        if raw is None or teacher.sha256(body) != entry.get("request_sha256"):
            calls[text] = None
            continue
        try:
            calls[text] = teacher.read_reply(text, 0, body, raw, entry.get("status") or 200,
                                             entry.get("lab_ms") or 0.0)
        except LabError:
            calls[text] = None
    return calls


# ---- balance and split ----


def balance(entering: list[Labelled], factor: float = CAP_FACTOR) -> tuple[list[Labelled], Step]:
    """Keep at most the smallest present label's count times `factor` lines of each label, the earliest by call
    and place."""
    counts = Counter(line.label for line in entering)
    present = [counts[label] for label in task.LABELS if counts[label]]
    cap = int(min(present) * factor) if present else 0
    keep_ids = set()
    for label in task.LABELS:
        mine = sorted((line for line in entering if line.label == label), key=lambda line: (line.call, line.index))
        keep_ids.update(id(line) for line in mine[:cap])
    kept, removals = [], Removals()
    for line in entering:
        if id(line) in keep_ids:
            kept.append(line)
        else:
            removals.add(f"over the cap for {line.label}", line.text)
    step = funnel.make_step("balance", "Balance", entering, kept, removals, cap=cap, factor=factor,
                            missing=[label for label in task.LABELS if not counts[label]])
    return kept, step


def split(entering: list[Labelled], seed: int) -> tuple[list[Labelled], list[Labelled], Step]:
    """Per label, shuffle the lines with `seed` and hold out `HELD_SHARE` of them: training, held and the step."""
    rng = random.Random(seed)
    held_ids = set()
    for label in task.LABELS:
        mine = sorted((line for line in entering if line.label == label), key=lambda line: (line.call, line.index))
        rng.shuffle(mine)
        held_ids.update(id(line) for line in mine[:int(len(mine) * HELD_SHARE)])
    train = [line for line in entering if id(line) not in held_ids]
    held = [line for line in entering if id(line) in held_ids]
    step = funnel.make_step("split", "Split", entering, entering, Removals())
    step.figures = {"train": len(train), "held": len(held), "seed": seed, "share": HELD_SHARE}
    return train, held, step


# ---- coverage ----


def _has_name(text: str, label: str) -> bool:
    return label in rule.words(text)


def coverage(lines: list[Labelled], styles: dict, test_items) -> dict:
    """What the lines cover: distinct words, lengths, each label's top words, how often a line names its own label
    (beside the test items), how many test words appear in training, and lines by style."""
    words = [rule.words(line.text) for line in lines]
    trained_words = {word for these in words for word in these}
    lengths = Counter((len(line.text) // 5) * 5 for line in lines)
    top = {}
    for label in task.LABELS:
        counted = Counter(word for line, these in zip(lines, words) if line.label == label for word in these
                          if word not in rule.STOP_WORDS)
        if counted:
            top[label] = [[word, n] for word, n in sorted(counted.items(), key=lambda kv: (-kv[1], kv[0]))[:TOP_WORDS]]

    def own(rows):
        found = {}
        for text, label in rows:
            entry = found.setdefault(label, [0, 0])
            entry[0] += _has_name(text, label)
            entry[1] += 1
        return found

    test_words = {word for item in test_items for word in rule.words(item.query)}
    return {
        "lines": len(lines), "distinct_words": len(trained_words),
        "lengths": {str(start): lengths[start] for start in sorted(lengths)},
        "top_words": top,
        "own_label_name": {"training": own((line.text, line.label) for line in lines),
                           "authored_test": own((item.query, item.label) for item in test_items)},
        "test_words_in_training": {"found": len(test_words & trained_words), "of": len(test_words)},
        "by_style": dict(Counter(styles.get(line.call) for line in lines)),
    }


# ---- the whole funnel ----


def _latest_ok(entries: list[dict]) -> dict[int, dict]:
    found = {}
    for entry in entries:
        if entry.get("kind", "generate") == "generate" and entry.get("ended") == "ok" and _whole(entry.get("call")):
            found[entry["call"]] = entry
    return found


# [excerpt: distil_funnel]
def _through_protect(settings: dict, planned: list[PlannedCall], entries: list[dict], cleaning: dict):
    ok = _latest_ok(entries)
    tried = {entry.get("call") for entry in entries}
    replies = []
    for call in planned:
        entry = ok.get(call.number)
        content = reply_content(entry) if entry is not None else None
        if content is not None:
            replies.append((call.number, call.meta.get("label"), content))
    parsed = funnel.parse(replies, alphabet=task.ALPHABET.replace(task.SEPARATOR, ""),
                          min_characters=task.MIN_CHARACTERS, max_characters=task.MAX_CHARACTERS)
    numbers = {call.number for call in planned}
    plan_step = Step(id="plan", label="Plan", entered=0, left=len(planned),
                     figures={"calls": len(planned), "lines_asked": len(planned) * settings["count"],
                              "labels": len(task.LABELS), "styles": len(task.STYLES), "repeats": settings["repeats"],
                              "unit": "calls"})
    generate_step = Step(id="generate", label="Generate", entered=len(planned), left=parsed.step.entered,
                         figures={"planned": len(planned), "ok": len(replies),
                                  "failed": len((tried & numbers) - set(ok)),
                                  "not_sent": len(numbers - tried - set(ok)), "lines": parsed.step.entered})
    exact_kept, exact_step = funnel.exact_duplicates(parsed.kept)
    near_kept, near_step = funnel.near_duplicates(exact_kept, cleaning.get("near_threshold", funnel.NEAR_THRESHOLD))
    kept, protect_step, closest = funnel.protect(near_kept, protected(), three_gram_threshold=funnel.PROTECT_THRESHOLD,
                                                 word_threshold=funnel.WORD_THRESHOLD, stop_words=rule.STOP_WORDS)
    return kept, [plan_step, generate_step, parsed.step, exact_step, near_step, protect_step], closest
# [/excerpt: distil_funnel]


def _cleaning(cleaning: dict) -> dict:
    chosen = {**CLEANING, **{k: v for k, v in (cleaning or {}).items() if k in CLEANING}}
    threshold = chosen["near_threshold"]
    if not _number(threshold) or not 0 < threshold <= 1:
        raise LabError("distil_cleaning", "The near-duplicate threshold must be above 0 and at most 1.",
                       "Choose a threshold such as 0.7, the one the lesson starts with.", status=422)
    if not isinstance(chosen["relabel_filter"], bool):
        raise LabError("distil_cleaning", "The relabel filter is on or off.",
                       "Send true or false for relabel_filter.", status=422)
    return chosen


def to_label(settings: dict, planned: list[PlannedCall], entries: list[dict], cleaning: dict):
    """The lines the labelling pass sends: those that survive the steps up to and including protect."""
    kept, steps, _ = _through_protect(settings, planned, entries, _cleaning(cleaning))
    return [line.text for line in kept], {"steps": [step.record() for step in steps]}


def clean(settings: dict, planned: list[PlannedCall], entries: list[dict], label_entries: list[dict],
          cleaning: dict, *, calls: dict | None = None) -> tuple[dict, list[dict]]:
    """The whole funnel from the two journals: its record (stages, counts, coverage) and the kept lines.

    `calls` (text to a labelling result with `label` and `reading`) replaces the labelling
    journal when given: the recorded set in the tests keeps the readings, not the replies."""
    chosen = _cleaning(cleaning)
    kept, steps, closest = _through_protect(settings, planned, entries, chosen)
    calls = label_calls(settings["model"], label_entries) if calls is None else calls
    labelled, relabel_step, certainty = relabel(kept, calls, filter_on=chosen["relabel_filter"])
    balanced, balance_step = balance(labelled)
    train, held, split_step = split(balanced, settings["seed"])
    styles = {call.number: call.meta.get("style") for call in planned}
    repeats = {call.number: call.meta.get("repeat") for call in planned}
    steps += [relabel_step, balance_step, split_step]
    protect_step = next(step for step in steps if step.id == "protect")
    record = {
        "version": VERSION, "cleaning": chosen, "stages": [step.record() for step in steps],
        "leakage": {"removed": protect_step.entered - protect_step.left, **protect_step.figures["by_kind"]},
        "closest": closest, "certainty": certainty,
        "coverage": coverage(balanced, styles, task.load_authored().test),
        "counts": {"train": len(train), "held": len(held)},
        "order_note": "Protect runs before the teacher labels again, so no line close to a held-back query is sent "
                      "to the teacher.",
    }
    held_ids = {id(line) for line in held}
    rows = [{"text": line.text, "label": line.label, "written_for": line.written_for,
             "split": "held" if id(line) in held_ids else "train", "call": line.call, "index": line.index,
             "style": styles.get(line.call), "repeat": repeats.get(line.call), "distribution": line.distribution,
             "top_p": line.top_p, "entropy": line.entropy, "unmatched": line.unmatched} for line in balanced]
    return record, rows


class Pipeline:
    """The topic task for `generate.SetJobs`."""

    settings = staticmethod(settings)
    planned_calls = staticmethod(planned_calls)
    generation_body = staticmethod(generation_body)
    labelling_body = staticmethod(labelling_body)
    to_label = staticmethod(to_label)
    clean = staticmethod(clean)

    @staticmethod
    def limits(key: str):
        """The transport limits for a job: labelling for `labelled`, generation otherwise."""
        return DISTIL_LABEL if key == "labelled" else DISTIL_GENERATE
