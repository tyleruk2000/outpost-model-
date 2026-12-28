"""The topic task's plan and funnel steps: the plan, the teacher labels again, balance, split, coverage (lab-asr.4, phase 2).

Hand-worked on small sets; labelling replies are copies of the real teacher's
(`fakes/distil_teacher.py`). The whole funnel is run on journal entries with an exact copy
and a near copy of a test query planted on purpose: both are removed and counted, and
neither is ever made into a labelling request.
"""

import json
import math

import pytest

from fakes import distil_teacher as fake
from modellab.distil import funnel, task, teacher, topics
from modellab.distil.funnel import Line

AUTHORED = task.load_authored()


# ---- the plan ----


def test_the_default_plan_is_seven_labels_by_six_styles_by_eight_repeats():
    settings, refusals = topics.settings({})
    assert refusals == []
    calls = topics.planned_calls(settings)
    assert len(calls) == 336 and settings["count"] * len(calls) == 3360
    assert [call.number for call in calls] == list(range(1, 337))
    # Repeat by repeat, so a set stopped early has every label and style alike.
    assert [call.meta["label"] for call in calls[:7 * 6:6]] == list(task.LABELS)
    assert {(call.meta["label"], call.meta["style"]) for call in calls[:42]} == {
        (label, style) for label in task.LABELS for style in task.STYLES}
    assert calls[42].meta == {"label": "water", "style": task.STYLES[0], "repeat": 2}


def test_call_one_has_the_exact_prompt_the_page_shows():
    settings, _ = topics.settings({})
    first = topics.planned_calls(settings)[0]
    assert first.prompt == (
        "Write 10 different short search queries that a person might type into the search box of an offline "
        "home emergency library when they need information about water: storing, finding, purifying or "
        "rationing drinking water. Write them as two or three words in a hurry. Lower case, one per line, "
        "no numbering, nothing else.")
    other = next(call for call in topics.planned_calls(settings)
                 if call.meta["label"] == "other" and call.meta["style"] == task.STYLES[4])
    assert "about other: something an emergency library would not cover" in other.prompt
    assert "without using the word other" in other.prompt


def test_the_generation_request_has_the_designs_sampling_and_a_seed_per_call():
    settings, _ = topics.settings({"seed": 100})
    call = topics.planned_calls(settings)[88]
    body = topics.generation_body(settings, call)
    assert body == {"model": "qwen3:1.7b", "messages": [{"role": "user", "content": call.prompt}],
                    "stream": False, "think": False,
                    "options": {"temperature": 0.9, "top_p": 0.95, "seed": 189, "num_predict": 400}}
    assert "format" not in body and "logprobs" not in body


@pytest.mark.parametrize("spec, words", [
    ({"repeats": 0}, "repeats"),
    ({"repeats": 15}, "600 calls"),  # 7 x 6 x 15 = 630
    ({"count": 20, "repeats": 8}, "6,000 lines"),  # 336 x 20 = 6,720
    ({"template": "Write {count} queries about {label}."}, "{description}"),
    ({"template": "x" * 1990 + "{count}{label}{description}"}, "2,000 bytes"),
    ({"model": ""}, "model"),
    ({"temperature": "hot"}, "temperature"),
])
def test_a_plan_out_of_bounds_is_refused_with_the_reason(spec, words):
    _, refusals = topics.settings(spec)
    assert any(words in refusal for refusal in refusals), refusals


def test_the_smallest_plan_is_one_repeat():
    settings, refusals = topics.settings({"repeats": 1})
    assert refusals == [] and len(topics.planned_calls(settings)) == 42


# ---- the protected sets and the labelling request ----


def test_every_authored_and_outside_query_is_protected():
    protected = topics.protected()
    kinds = {}
    for item in protected:
        kinds[item.kind] = kinds.get(item.kind, 0) + 1
    assert kinds == {"dev": 70, "test": 210, "outside": 70}


def test_the_labelling_request_is_phase_ones_and_refuses_a_test_query():
    assert topics.labelling_body("qwen3:1.7b", "tinned peaches") == task.labelling_request("qwen3:1.7b",
                                                                                           "tinned peaches")
    with pytest.raises(topics.TestQuerySent):
        topics.labelling_body("qwen3:1.7b", AUTHORED.test[0].query)



def test_a_prompt_that_holds_a_test_query_is_refused_before_anything_is_sent():
    """The person's own prompt is sent with every generation call, so a test query copied into it (from the
    funnel's closest pairs, say) would send the test split to the teacher."""
    query = AUTHORED.test[0].query
    template = task.GENERATION_TEMPLATE + "\nFor example: " + query.upper().replace(" ", "  ") + "."
    _, refusals = topics.settings({"template": template})
    assert any("query of the authored test split" in refusal for refusal in refusals)
    _, refusals = topics.settings({})
    assert refusals == []
    dev = AUTHORED.dev[0].query  # a development query is not refused here
    assert topics.settings({"template": task.GENERATION_TEMPLATE + " " + dev})[1] == []

# ---- the teacher labels again ----


def call_for(text, reply):
    raw = json.dumps(reply).encode("utf-8")
    body = teacher.encode(task.labelling_request("qwen3:1.7b", text))
    return teacher.read_reply(text, 0, body, raw, 200, 100.0)


def test_relabel_keeps_the_teachers_label_and_drops_disagreements_and_unreadable_lines():
    entering = [Line("boil water notice", "water", 1, 0), Line("tins of soup", "water", 1, 1),
                Line("candles", "power", 2, 0), Line("garden hose", "water", 3, 0)]
    calls = {"boil water notice": call_for("boil water notice", fake.label_reply("water")),
             "tins of soup": call_for("tins of soup", fake.label_reply("food")),
             "candles": call_for("candles", fake.unreadable_reply())}
    kept, step, certainty = topics.relabel(entering, calls, filter_on=True)
    assert [(line.text, line.label, line.written_for) for line in kept] == [("boil water notice", "water", "water")]
    assert {row["reason"]: row["count"] for row in step.removed} == {
        "disagrees with the label it was written for": 1, "unreadable": 1, "not labelled": 1}
    disagree = next(row for row in step.removed if row["reason"].startswith("disagrees"))
    assert disagree["pairs"][0] == {"text": "tins of soup", "written_for": "water", "teacher": "food"}
    assert step.figures["disagreements"] == [["water", "food", 1]]  # every one, not only three examples
    assert kept[0].distribution["water"] == pytest.approx(1.0, abs=1e-6)
    assert certainty["before"]["readable"] == 2 and certainty["after"]["readable"] == 1


def test_every_disagreement_is_kept_with_its_line_not_only_three():
    # The page shows the lines written for one label that the teacher put under another
    # (a student learns the teacher's labels), so the record keeps each of them.
    entering = [Line(f"tins of soup {n}", "water", 1, n) for n in range(5)]
    calls = {line.text: call_for(line.text, fake.label_reply("food")) for line in entering}
    _, step, _ = topics.relabel(entering, calls, filter_on=True)
    row = next(row for row in step.removed if row["reason"].startswith("disagrees"))
    assert row["count"] == 5 and len(row["examples"]) == 3
    assert [pair["text"] for pair in row["pairs"]] == [line.text for line in entering]


def test_with_the_filter_off_a_disagreement_is_kept_under_the_teachers_label_and_counted():
    entering = [Line("tins of soup", "water", 1, 0)]
    calls = {"tins of soup": call_for("tins of soup", fake.label_reply("food"))}
    kept, step, _ = topics.relabel(entering, calls, filter_on=False)
    assert [(line.label, line.written_for) for line in kept] == [("food", "water")]
    assert step.removed == [] and step.figures["disagreed_kept"] == 1 and step.figures["filter"] is False


def test_the_uncertain_share_before_and_after_the_step():
    entering = [Line("preparing for a storm", "hazard", 1, 0), Line("boil water notice", "water", 1, 1)]
    calls = {"preparing for a storm": call_for("preparing for a storm", fake.label_reply("food", uncertain=True)),
             "boil water notice": call_for("boil water notice", fake.label_reply("water"))}
    _, _, certainty = topics.relabel(entering, calls, filter_on=True)
    # The uncertain one (top 0.61) disagreed and was dropped, so the share falls from 1 in 2 to 0 in 1.
    assert certainty["before"] == {"readable": 2, "uncertain": 1, "share": 0.5,
                                   "mean_entropy": pytest.approx(certainty["before"]["mean_entropy"])}
    assert certainty["after"]["uncertain"] == 0 and certainty["after"]["share"] == 0.0
    assert certainty["below"] == 0.9


# ---- balance and split ----


def labelled(label, n, start_call=1):
    return [topics.Labelled(text=f"{label} line {i}", written_for=label, call=start_call + i, index=0, label=label,
                            distribution={label: 1.0}, top_p=1.0, entropy=0.0, unmatched=0.0) for i in range(n)]


def test_balance_caps_each_label_at_one_and_a_half_times_the_smallest_keeping_the_earliest():
    lines = labelled("water", 20) + labelled("food", 4) + labelled("power", 7)
    kept, step = topics.balance(lines, factor=1.5)
    # The smallest label has 4, so the cap is 6: water loses 14, power 1, food none.
    assert step.figures["cap"] == 6
    counts = {}
    for line in kept:
        counts[line.label] = counts.get(line.label, 0) + 1
    assert counts == {"water": 6, "food": 4, "power": 6}
    assert [line.call for line in kept if line.label == "water"] == [1, 2, 3, 4, 5, 6]
    assert {row["reason"]: row["count"] for row in step.removed} == {"over the cap for water": 14,
                                                                     "over the cap for power": 1}
    assert step.figures["missing"] == ["medical", "hazard", "contact", "other"]


def test_split_holds_back_a_tenth_of_each_label_by_the_seed():
    lines = labelled("water", 30) + labelled("food", 25) + labelled("power", 9)
    train, held, step = topics.split(lines, seed=7)
    assert sum(line.label == "water" for line in held) == 3 and sum(line.label == "food" for line in held) == 2
    assert sum(line.label == "power" for line in held) == 0
    assert len(train) + len(held) == 64 and not {line.text for line in train} & {line.text for line in held}
    again, held_again, _ = topics.split(lines, seed=7)
    assert [line.text for line in held_again] == [line.text for line in held]
    assert step.removed == [] and step.figures == {"train": 59, "held": 5, "seed": 7, "share": 0.1}


# ---- coverage ----


def test_coverage_by_hand():
    lines = [topics.Labelled("boil water now", "water", 1, 0, "water", {}, 1.0, 0.0, 0.0),
             topics.Labelled("water filter jug", "water", 1, 1, "water", {}, 1.0, 0.0, 0.0),
             topics.Labelled("tinned beans", "food", 2, 0, "food", {}, 1.0, 0.0, 0.0)]
    styles = {1: "as a full question", 2: "with one typing mistake"}
    cover = topics.coverage(lines, styles, test_items=[task.Item("t1", "water for tea", "water", ("plain",)),
                                                     task.Item("t2", "beans on toast", "food", ("plain",))])
    assert cover["lines"] == 3 and cover["distinct_words"] == 7
    assert cover["lengths"] == {"10": 2, "15": 1}  # 14, 16 and 12 characters, in bins of five
    assert cover["top_words"]["water"][0] == ["water", 2]
    assert cover["own_label_name"]["training"] == {"water": [2, 2], "food": [0, 1]}
    assert cover["own_label_name"]["authored_test"] == {"water": [1, 1], "food": [0, 1]}
    # The authored test's words: water, for, tea, beans, on, toast; "water" and "beans" are in training lines.
    assert cover["test_words_in_training"] == {"found": 2, "of": 6}
    assert cover["by_style"] == {"as a full question": 2, "with one typing mistake": 1}


# ---- the whole funnel, with a leak planted on purpose ----


def generation_entry(call, lines):
    return {"kind": "generate", "call": call, "ended": "ok", "reply": json.dumps(fake.generation_reply(lines))}


def label_entry(text, label):
    body = teacher.encode(task.labelling_request("qwen3:1.7b", text))
    return {"kind": "label", "text": text, "ended": "ok", "status": 200, "lab_ms": 50.0,
            "request_sha256": teacher.sha256(body), "reply": json.dumps(fake.label_reply(label))}


def test_a_planted_exact_and_near_copy_of_test_queries_are_removed_counted_and_never_labelled():
    settings, _ = topics.settings({"repeats": 1})
    planned = topics.planned_calls(settings)
    exact = AUTHORED.test[0].query
    near = AUTHORED.test[1].query + "s"  # one letter more
    assert funnel.jaccard(funnel.three_grams(near), funnel.three_grams(AUTHORED.test[1].query)) >= 0.7
    entries = [generation_entry(1, ["1. boil water for drinking", exact, near, "storing water in old milk bottles"]),
               generation_entry(2, ["boil water for drinking", "rain butt water safe"])]
    to_label, _ = topics.to_label(settings, planned, entries, {})
    assert exact not in to_label and near not in to_label
    assert to_label == ["boil water for drinking", "storing water in old milk bottles", "rain butt water safe"]
    # As if the labelling pass stopped before its last line.
    labels = [label_entry(text, "water") for text in to_label[:2]]
    record, rows = topics.clean(settings, planned, entries, labels, {})
    stages = {stage["id"]: stage for stage in record["stages"]}
    assert [stage["id"] for stage in record["stages"]] == ["plan", "generate", "parse", "exact", "near", "protect",
                                                           "relabel", "balance", "split"]
    assert stages["protect"]["figures"]["by_kind"]["test"] == 2
    protected = [pair["text"] for row in stages["protect"]["removed"] for pair in row["pairs"]]
    assert sorted(protected) == sorted([exact, near])
    assert record["leakage"] == {"removed": 2, "test": 2, "dev": 0, "outside": 0}
    assert stages["exact"]["removed"][0]["reason"] == "repeat"
    assert stages["relabel"]["figures"]["not_labelled"] == 1  # "rain butt water safe": Resume labels it
    assert stages["generate"]["figures"] == {"planned": 42, "ok": 2, "failed": 0, "not_sent": 40, "lines": 6}
    assert {row["text"] for row in rows} <= {"boil water for drinking", "storing water in old milk bottles"}
    for row in rows:
        assert set(row) >= {"text", "label", "written_for", "split", "call", "style", "distribution", "top_p"}
    assert math.isclose(sum(rows[0]["distribution"].values()), 1.0, abs_tol=1e-9)
