"""The distillation guide's figures (lab-asr.4, phase 5), tied to the committed record.

`docs/concepts/distillation.md` leads with the one read of 28 December 2026. Every number in
its prose (code blocks and code spans left out) must be one the record holds, worked out from
it as the page works it out, or a constant of the lab's code; and the sentences that carry the
lead are rebuilt here from the record, so an edit to either that makes them disagree fails.
No sentence outside "Common misunderstandings" may promise that a student keeps its teacher's
skill or that a word counter beats neural students in general.
"""

import json
import re
from pathlib import Path

import distil_world as world
from modellab.distil import funnel, task

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "concepts" / "distillation.md"
RECORDED = REPO / "web" / "src" / "features" / "distil" / "distilRecorded.json"


def _recorded() -> dict:
    return json.loads(RECORDED.read_text(encoding="utf-8"))


def _summary() -> dict:
    return json.loads((world.HERE / "recorded_set" / "summary.json").read_text(encoding="utf-8"))


def _dev_check() -> dict:
    return json.loads((world.HERE / "teacher_check_dev.json").read_text(encoding="utf-8"))


def _prose(text: str) -> str:
    """The guide without fenced blocks, code spans and link targets: the words a person reads as figures."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    return re.sub(r"\]\([^)]*\)", "]", text)


def _forms(value) -> set[str]:
    """The ways the guide may write a recorded number: whole, with commas, and rounded to 0 to 3 places."""
    found: set[str] = set()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return found
    if isinstance(value, int) or float(value).is_integer():
        whole = int(value)
        found |= {str(abs(whole)), f"{abs(whole):,}"}
    for places in (0, 1, 2, 3):
        rounded = round(abs(float(value)), places)
        found |= {f"{rounded:.{places}f}", f"{rounded:,.{places}f}"}
    return found


def _walk(value, out: set[str]) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _walk(item, out)
    elif isinstance(value, list):
        for item in value:
            _walk(item, out)
    else:
        out |= _forms(value)


def _allowed() -> set[str]:
    record, summary, dev = _recorded(), _summary(), _dev_check()
    allowed: set[str] = set()
    _walk(record, allowed)
    _walk(summary["stages"], allowed)
    _walk(summary["timing"], allowed)
    _walk(dev["readout"], allowed)
    allowed |= _forms(dev["n"])
    # Worked out as the guide works them out.
    words = record["words"]
    allowed |= {f"{round(100 * words['test']['unseen'] / words['test']['words'])}",
                f"{100 * words['held']['unseen'] / words['held']['words']:.1f}"}
    allowed |= _forms(summary["timing"]["generation_seconds"] / 60) | _forms(summary["timing"]["labelling_seconds"] / 60)
    allowed |= _forms(len(record["development"]["candidates"]))
    plan = next(stage for stage in summary["stages"] if stage["id"] == "plan")
    allowed |= _forms(plan["left"] * summary["settings"]["count"])  # the lines the plan asked for
    # The lab's own constants and sets the guide names.
    authored = task.load_authored()
    outside = task.load_outside()
    kinds: dict[str, int] = {}
    for item in outside:
        kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
    for value in (funnel.PROTECT_THRESHOLD, funnel.WORD_THRESHOLD, funnel.NEAR_THRESHOLD, task.TOP_LOGPROBS,
                  len(task.LABELS), len(authored.dev), len(authored.test), len(authored.dev) + len(authored.test),
                  (len(authored.dev) + len(authored.test)) // len(task.LABELS), len(outside), *kinds.values(),
                  95, 32):  # a 95% interval; 32-bit numbers
        allowed |= _forms(value)
    allowed |= {"28", "2026"}  # the date of the read
    return allowed


def test_every_number_in_the_guide_is_in_the_record_or_the_code():
    text = _prose(GUIDE.read_text(encoding="utf-8"))
    record = _recorded()
    text = text.replace(record["teacher"]["version"], " ").replace("SHA-256", "SHA")
    allowed = _allowed()
    numbers = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)
    stray = sorted({number.rstrip(",") for number in numbers} - allowed)
    assert stray == [], stray


def _flat() -> str:
    """The guide with its line breaks and runs of spaces as one space, so a sentence is found across lines."""
    return " ".join(GUIDE.read_text(encoding="utf-8").split())


def test_the_guide_leads_with_what_was_measured_on_28_december():
    text = _flat()
    record = _recorded()
    right = {model["id"]: model["test"]["k"] for model in record["models"]}
    held = {model["id"]: model["teacher_written"]["k"] for model in record["models"] if model["teacher_written"]}
    seeds = [right[f"gpt-hard-seed-{seed}"] for seed in record["seeds"]]
    lead = text.index("## What was measured on 28 December 2026")
    assert lead < text.index("## The one read of the test queries") < text.index("## Cleaning")
    for row in (f"| Teacher `{record['teacher']['model']}` | {right['teacher']} |",
                f"| Keyword rule (no training) | {right['rule']} |",
                f"| Word counter, hard labels | {right['word-counts-hard']} |",
                f"| Word counter, soft targets | {right['word-counts-soft']} |",
                f"| GPT student, untrained | {right['gpt-untrained']} |"):
        assert row in text, row
    assert f"reached {seeds[0]}, {seeds[1]} and {seeds[2]}: below the rule" in text
    assert f"right on {min(held[f'gpt-hard-seed-{s}'] for s in record['seeds'])} to " \
           f"{max(held[f'gpt-hard-seed-{s}'] for s in record['seeds'])} of {record['held_rows']}" in text
    words = record["words"]
    assert (f"{round(100 * words['test']['unseen'] / words['test']['words'])}% of the words in the test queries never "
            f"occur in the training lines, against {100 * words['held']['unseen'] / words['held']['words']:.1f}%") in text
    assert f"{record['training_rows']:,} training lines, {record['test_n']} test queries read once" in text
    assert "Soft against hard rests on one seed" in text and record["reads"] == 1


def test_the_guides_tables_are_the_records_rows():
    text = GUIDE.read_text(encoding="utf-8")
    record = _recorded()
    for model in record["models"]:
        rate = model["test"]
        assert f"| {rate['k']} | {rate['low']:.3f} to {rate['high']:.3f} |" in text, model["id"]
    for stage in record["set"]["stages"]:
        if stage["id"] in ("plan", "generate", "split"):
            continue
        assert f"| {stage['entered']:,} | {stage['left']:,} |" in text, stage["id"]
    copied = record["copied_by_model"]
    for key, name in (("gpt-hard-seed-1", "GPT student, seed 1 (the median)"), ("word-counts-hard", "Word counter, hard labels"),
                      ("rule", "Keyword rule")):
        model = next(entry for entry in record["models"] if entry["id"] == key)
        both, only_teacher = model["minus_teacher"]["both_right"], model["minus_teacher"]["only_b"]
        assert (f"| {name} | {both} of {both + only_teacher} | {copied[key]['same_wrong_label']} of "
                f"{copied[key]['teacher_errors']} | {copied[key]['expected_same_if_even']:.1f} |") in text, key
    lost = record["lost"]
    assert f"| Teacher | {lost['teacher']['nonsense']['other']['k']} | {lost['teacher']['not in library']['other']['k']} |" in text
    median = lost[f"gpt-hard-seed-{record['median_hard_seed']}"]
    assert f"| GPT student, seed 1 | {median['nonsense']['other']['k']} | {median['not in library']['other']['k']} |" in text


def test_no_sentence_promises_a_student_keeps_its_teachers_skill():
    text = _flat()
    body = text[:text.index("## Common misunderstandings")].lower()
    for promise in (r"keeps? (most|much|all) of (the|its) teacher", r"retains? (most|much)", r"nearly as well",
                    r"word counters? (beat|outperform|are better than)", r"always (beat|better|help)"):
        assert not re.search(promise, body), promise
    # The unmeasured synonym share the phase 4 review removed stays out.
    assert not re.search(r"24 (in|times in|per cent|%)", text)


def test_the_guides_figures_in_prose_are_rebuilt_from_the_record():
    """A figure changed in a sentence fails here even when the new number happens to be elsewhere in the record."""
    text = _flat()
    record, summary, dev = _recorded(), _summary(), _dev_check()
    right = {model["id"]: model["test"]["k"] for model in record["models"]}
    seeds = [right[f"gpt-hard-seed-{seed}"] for seed in record["seeds"]]
    comparisons = record["comparisons"]
    by_id = {model["id"]: model for model in record["models"]}

    def signed(value: float) -> str:
        return f"{value:+.3f}".replace("-", "−")

    sentences = [
        # The lead, before the idea.
        (f"On {record['test_n']} test queries the teacher never wrote, the teacher was right on {right['teacher']}, a "
         f"word counter trained on the teacher's {record['training_rows']:,} labelled lines on {right['word-counts-hard']}, "
         f"a keyword rule with no training on {right['rule']}, and the lab's small GPT trained on the same lines on "
         f"{seeds[0]}, {seeds[1]} and {seeds[2]} (three seeds): below the rule."),
        f"rule (difference {signed(comparisons['teacher_minus_rule']['difference'])})",
        f"so was the word counter ({signed(comparisons['word_counts_hard_minus_rule']['difference'])})",
        "on each of the three seeds (the GPT student minus the rule: " + ", ".join(
            signed(comparisons["gpt_hard_minus_rule"][str(seed)]["difference"]) for seed in record["seeds"][:-1])
        + " and " + signed(comparisons["gpt_hard_minus_rule"][str(record["seeds"][-1])]["difference"]) + ")",
        f"could not be told apart ({signed(comparisons['soft_minus_hard']['by_seed']['0']['difference'])}, interval "
        f"{signed(comparisons['soft_minus_hard']['by_seed']['0']['low'])} to "
        f"{comparisons['soft_minus_hard']['by_seed']['0']['high']:.3f})",
        f"took a word counter from the rule's {right['rule']} to {right['word-counts-hard']}",
        f"the load average was {record['conditions']['load_start']['load_1m']:.2f} when scoring started and "
        f"{record['conditions']['load_end']['load_1m']:.2f} when it ended",
        f"took {summary['timing']['generation_seconds'] / 60:.1f} minutes and its "
        f"{summary['timing']['labelling_lab_ms']['n']:,} labelling calls {summary['timing']['labelling_seconds'] / 60:.1f} minutes",
        f"passed {record['general_requests']['k']} of the {record['general_requests']['n']} general requests",
        f"of its {dev['n']} replies on the development queries, {dev['readout']['uncertain']} had a top probability "
        f"below {dev['readout']['uncertain_below']}",
        f"matched the teacher's wrong label on {record['copied_by_model']['rule']['same_wrong_label']} of its "
        f"{record['copied_by_model']['rule']['teacher_errors']} mistakes",
        f"right on {min(seeds)} to {max(seeds)} of {record['test_n']} against the teacher's {right['teacher']}",
        f"The teacher was right on {right['teacher']} and wrong on {record['test_n'] - right['teacher']}.",
    ]
    for sentence in sentences:
        assert sentence in text, sentence

    balance = next(stage for stage in record["set"]["stages"] if stage["id"] == "balance")["removed"]
    assert ("over the cap: " + ", ".join(f"{label} {balance[f'over the cap for {label}']}"
                                         for label in ("hazard", "medical", "water", "power", "contact"))) in text
    trade = record["trade"]
    assert (f"{trade['gpt']['parameters']:,} parameters, {trade['gpt']['bytes_as_32_bit']:,} bytes as 32-bit numbers, "
            f"and took a median of {trade['gpt']['ms']['median']:.1f} ms") in text
    assert f"keeps {trade['word_counts']['numbers']:,} numbers and took a median of {trade['word_counts']['ms']['median']:.2f} ms" in text
    teacher_ms = trade["teacher"]
    assert f"reported a median of {round(teacher_ms['ollama_prompt_and_generation_ms']['median'])} ms" in text
    # The 20 tokens of the line the guide names, divided over the labels.
    line = next(entry for entry in record["twenty_tokens"]["lines"] if entry["text"].startswith("what are the signs"))
    shares = sorted(((value, label) for label, value in line["distribution"].items() if value >= 0.005), reverse=True)
    assert ("they put " + ", ".join(f"{value:.2f} on {label}" for value, label in shares[:-1])
            + f" and {shares[-1][0]:.2f} on {shares[-1][1]}") in text
