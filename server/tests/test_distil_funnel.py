"""The task-free cleaning steps of the distillation lesson's funnel (lab-asr.4, phase 2).

Each step is a pure function over line records; each is checked here on lines written for
the test, with the counts, reasons and similarities worked out by hand. The near-duplicate
threshold was measured on the authored development split, and the test at the end
recomputes that measurement.
"""

import ast
import itertools
import statistics
from pathlib import Path

import pytest

from modellab.distil import funnel, rule, task
from modellab.distil.funnel import Line


def lines(*texts, group="g", call=1):
    return [Line(text=text, group=group, call=call, index=i) for i, text in enumerate(texts)]


# ---- parse and check ----


def test_a_reply_is_split_into_lines_tidied_and_lower_cased():
    reply = "1. Boil Water Notice\n- how long to boil water\n\"water purification tablets\"\n  café water filter  "
    result = funnel.parse([(1, "g", reply)])
    assert [line.text for line in result.kept] == ["boil water notice", "how long to boil water",
                                                   "water purification tablets", "cafe water filter"]
    assert [line.index for line in result.kept] == [0, 1, 2, 3]
    assert all(line.call == 1 and line.group == "g" for line in result.kept)
    # A number, bullet or quotes stripped is counted as tidied, not removed.
    assert result.tidied == 3
    assert result.step.removed == []
    assert result.step.entered == 4 and result.step.left == 4


def test_every_reason_a_line_is_removed_is_counted_with_three_examples():
    reply = "\n".join([
        "Here are ten search queries:",  # preamble
        "Sure, here you go",  # preamble
        "water sources:",  # ends with a colon
        "",  # empty
        "   ",  # empty
        "search box for water",  # the prompt echoed
        "a query about storms",  # the prompt echoed
        "water + food",  # outside the alphabet
        "ok",  # shorter than 3
        "x" * 61,  # longer than 60
        "a b c d e f g h i j k l m",  # 13 words in 25 characters
        "kept line here",
    ])
    result = funnel.parse([(4, "g", reply)])
    assert [line.text for line in result.kept] == ["kept line here"]
    removed = {row["reason"]: row for row in result.step.removed}
    assert {reason: row["count"] for reason, row in removed.items()} == {
        "preamble": 3, "empty": 2, "prompt echoed": 2, "outside the alphabet": 1, "too short": 1,
        "too long": 1, "too many words": 1}
    assert removed["preamble"]["examples"] == ["here are ten search queries:", "sure, here you go", "water sources:"]
    assert result.step.entered == 12 and result.step.left == 1


def test_examples_are_at_most_three_and_the_counts_are_by_group():
    reply = "\n".join(["ok", "no", "hi", "yo", "kept one"])
    result = funnel.parse([(1, "water", reply), (2, "food", "fine line\nab")])
    short = next(row for row in result.step.removed if row["reason"] == "too short")
    assert short["count"] == 5 and len(short["examples"]) == 3
    assert result.step.by_group == {"water": {"entered": 5, "left": 1}, "food": {"entered": 2, "left": 1}}


def test_a_line_with_the_separator_is_outside_the_alphabet():
    # ">" separates query and label in the student's lines, so a query may not hold one.
    result = funnel.parse([(1, "g", "water > food\nfine line")])
    assert [line.text for line in result.kept] == ["fine line"]


# ---- exact duplicates ----


def test_exact_duplicates_ignore_punctuation_and_spaces_and_count_conflicts_apart():
    entering = [Line("boil water notice", "water", 1, 0), Line("boil  water notice?", "water", 2, 0),
                Line("boil water, notice", "hazard", 3, 0), Line("tinned food", "food", 3, 1)]
    kept, step = funnel.exact_duplicates(entering)
    assert [line.text for line in kept] == ["boil water notice", "tinned food"]
    removed = {row["reason"]: row for row in step.removed}
    assert removed["repeat"]["count"] == 1 and removed["repeat"]["examples"] == ["boil  water notice?"]
    # Asked for under another group: counted as a conflict.
    assert removed["conflict"]["count"] == 1
    assert removed["conflict"]["pairs"][0] == {"text": "boil water, notice", "group": "hazard",
                                               "kept": "boil water notice", "kept_group": "water"}


def test_the_key_drops_apostrophes_and_turns_other_marks_into_spaces():
    assert funnel.exact_key("Can't  boil-water?") == "cant boil water"


# ---- near duplicates ----


def test_three_grams_have_a_space_at_each_end():
    assert funnel.three_grams("ab") == {" ab", "ab "}
    assert funnel.three_grams("cat") == {" ca", "cat", "at "}


def test_exact_jaccard_by_hand():
    # " cat " and " cot ": {" ca","cat","at "} and {" co","cot","ot "} share nothing.
    assert funnel.jaccard(funnel.three_grams("cat"), funnel.three_grams("cot")) == 0.0
    # "boil water" and "boil waters": 10 grams and 11, 9 shared, 12 in all.
    a, b = funnel.three_grams("boil water"), funnel.three_grams("boil waters")
    assert (len(a), len(b), len(a & b), len(a | b)) == (10, 11, 9, 12)
    assert funnel.jaccard(a, b) == pytest.approx(9 / 12)
    assert funnel.jaccard(set(), set()) == 0.0


def test_near_duplicates_drop_a_line_too_like_a_kept_one_and_show_the_closest_pair():
    entering = [Line("how long to boil water", "water", 1, 0), Line("how long to boil watter", "water", 2, 0),
                Line("storing tinned food", "food", 2, 1), Line("how long to boil water for", "hazard", 3, 0)]
    kept, step = funnel.near_duplicates(entering, threshold=0.7)
    assert [line.text for line in kept] == ["how long to boil water", "storing tinned food"]
    rows = {row["reason"]: row for row in step.removed}
    assert rows["near repeat"]["count"] == 1 and rows["conflict"]["count"] == 1
    pair = rows["near repeat"]["pairs"][0]
    assert pair["text"] == "how long to boil watter" and pair["kept"] == "how long to boil water"
    assert 0.7 <= pair["similarity"] <= 1.0
    assert step.figures["threshold"] == 0.7


def test_near_duplicates_use_the_shared_minhash_estimate():
    from modellab.datasets import cleaning
    a, b = "how long to boil water", "how long to boil watter"
    expected = cleaning.similarity(cleaning.minhash(funnel.three_grams(a)), cleaning.minhash(funnel.three_grams(b)))
    _, step = funnel.near_duplicates([Line(a, "g", 1, 0), Line(b, "g", 1, 1)], threshold=0.0)
    assert step.removed[0]["pairs"][0]["similarity"] == expected


def test_a_threshold_of_one_keeps_lines_that_differ_at_all():
    entering = lines("how long to boil water", "how long to boil watter")
    kept, step = funnel.near_duplicates(entering, threshold=1.0)
    assert len(kept) == 2 and step.removed == []


# ---- protect the test set ----


PROTECTED = [funnel.Protected("sandbags for floods", "test"), funnel.Protected("torches and candles", "dev"),
             funnel.Protected("football results", "outside")]


def test_protect_removes_an_exact_copy_a_near_copy_and_the_same_words_in_another_order():
    entering = [Line("sandbags for floods", "hazard", 1, 0),  # exact copy of a test query
                Line("sandbags for flooods", "hazard", 1, 1),  # one slip
                Line("candles or torches", "power", 2, 0),  # the same words, another order and stop word
                Line("first aid for burns", "medical", 3, 0)]
    kept, step, closest = funnel.protect(entering, PROTECTED, three_gram_threshold=0.7, word_threshold=0.8,
                                         stop_words=rule.STOP_WORDS)
    assert [line.text for line in kept] == ["first aid for burns"]
    assert step.left == 1 and step.entered == 4
    pairs = {pair["text"]: pair for row in step.removed for pair in row["pairs"]}
    assert pairs["sandbags for floods"]["protected"] == "sandbags for floods"
    assert pairs["sandbags for floods"]["kind"] == "test" and pairs["sandbags for floods"]["three_grams"] == 1.0
    assert pairs["sandbags for flooods"]["measure"] == "three-grams"
    assert pairs["sandbags for flooods"]["three_grams"] >= 0.7
    # "candles or torches" against "torches and candles": the three-grams miss it (0.619), the words
    # catch it. (The design's own example, "how long boil water" against "boil water how long",
    # shares 0.9 of its three-grams, so the three-grams catch that one.)
    assert pairs["candles or torches"]["three_grams"] == pytest.approx(0.619, abs=1e-3)
    assert pairs["candles or torches"]["words"] == 1.0 and pairs["candles or torches"]["measure"] == "words"
    assert {row["reason"]: row["count"] for row in step.removed} == {"close to a test query": 2,
                                                                     "close to a development query": 1}
    assert step.figures["by_kind"] == {"test": 2, "dev": 1, "outside": 0}
    # The ten closest surviving pairs are kept, so a person can judge the thresholds.
    assert closest["three_grams"][0]["text"] == "first aid for burns"


def test_the_word_measure_leaves_out_stop_words_and_two_empty_sets_are_not_alike():
    assert funnel.word_set("the food for a week", rule.STOP_WORDS) == {"food", "week"}
    assert funnel.jaccard(funnel.word_set("the a", rule.STOP_WORDS), funnel.word_set("of and", rule.STOP_WORDS)) == 0


def test_the_closest_surviving_pairs_are_the_ten_highest_by_each_measure():
    entering = [Line(f"line number {i} about floods", "hazard", 1, i) for i in range(12)]
    _, _, closest = funnel.protect(entering, PROTECTED, three_gram_threshold=0.7, word_threshold=0.8,
                                   stop_words=rule.STOP_WORDS)
    assert len(closest["three_grams"]) == 10 and len(closest["words"]) == 10
    values = [pair["three_grams"] for pair in closest["three_grams"]]
    assert values == sorted(values, reverse=True)


# ---- the step record ----


def test_a_step_record_has_the_shape_the_flow_figure_reads():
    _, step = funnel.exact_duplicates(lines("a b c", "a b c"))
    record = step.record()
    assert set(record) >= {"id", "label", "state", "entered", "left", "removed", "by_group", "figures"}
    assert record["id"] == "exact" and record["state"] == "done"


# ---- task-free ----


def test_the_task_free_modules_name_none_of_the_topics():
    # lab-6t3 imports these three; they may not depend on the topic task.
    here = Path(funnel.__file__).parent
    for name in ("funnel.py", "generate.py", "journal.py", "store.py"):
        tree = ast.parse((here / name).read_text(encoding="utf-8"))
        imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        assert not any(module and module.startswith(("modellab.distil.task", "modellab.distil.topics",
                                                     "modellab.distil.rule", "modellab.distil.teacher",
                                                     "modellab.distil.check")) for module in imported), name
        source = (here / name).read_text(encoding="utf-8")
        for label in task.LABELS:
            assert f'"{label}"' not in source, (name, label)


# ---- the threshold, measured on the development split ----


def test_the_near_duplicate_threshold_measured_on_development_pairs():
    # Measured 28 December 2026 and recorded in the design's phase 2 notes. Of the 2,415
    # pairs of different development queries, the most alike share a third of their
    # three-grams (exact) and 0.375 by MinHash; a copy of a development query with one slip
    # (a letter dropped, doubled or two swapped) shares at least 0.636, and 97 per cent
    # share 0.7 or more. So 0.7 removes no pair of different queries written by hand and
    # nearly every one-slip copy.
    queries = [item.query for item in task.load_authored().dev]
    exact = [funnel.jaccard(funnel.three_grams(a), funnel.three_grams(b))
             for a, b in itertools.combinations(queries, 2)]
    assert len(exact) == 2415 and max(exact) == pytest.approx(1 / 3)
    slipped = [funnel.jaccard(funnel.three_grams(q), funnel.three_grams(s)) for q in queries
               for s in funnel.one_slip_copies(q)]
    assert len(slipped) == 5020
    assert min(slipped) == pytest.approx(0.6364, abs=1e-4)
    assert sum(value >= funnel.NEAR_THRESHOLD for value in slipped) / len(slipped) == pytest.approx(0.970, abs=0.001)
    assert statistics.median(slipped) == pytest.approx(0.8718, abs=1e-4)
    assert funnel.NEAR_THRESHOLD == 0.7 and funnel.WORD_THRESHOLD == 0.8


def test_the_protect_threshold_measured_on_planted_copies_of_development_queries():
    # Chosen in phase 2's review (28 December 2026) from the development split and copies
    # planted in it only; no test query was looked at to choose it. At 0.6 every one-slip
    # copy of a development query is caught (the least alike shares 0.636), and so is every
    # copy with a word added at either end, which 0.7 misses 2.7 per cent of; no pair of
    # different development queries comes near either measure. A synonym for one word is
    # what it still misses most (about a quarter): the step compares letters and words,
    # not meanings.
    queries = [item.query for item in task.load_authored().dev]
    targets = [funnel.Protected(query, "dev") for query in queries]

    def caught(text):
        _, step, _ = funnel.protect([Line(text, None)], targets, stop_words=rule.STOP_WORDS)
        return step.left == 0

    assert funnel.PROTECT_THRESHOLD == 0.6 and funnel.WORD_THRESHOLD == 0.8
    assert all(caught(copy) for query in queries for copy in funnel.one_slip_copies(query))
    added = ("how to", "best", "uk", "now", "at home", "please", "quickly", "emergency")
    assert all(caught(f"{word} {query}") and caught(f"{query} {word}") for query in queries for word in added)
    for a, b in itertools.combinations(queries, 2):
        three = funnel.jaccard(funnel.three_grams(a), funnel.three_grams(b))
        words = funnel.jaccard(funnel.word_set(a, rule.STOP_WORDS), funnel.word_set(b, rule.STOP_WORDS))
        assert three < funnel.PROTECT_THRESHOLD - 0.2 and words < funnel.WORD_THRESHOLD, (a, b)
    # At 0.7 (the threshold before the review) a word added at the end slips through.
    _, step, _ = funnel.protect([Line("signs of a broken wrist emergency", None)], targets,
                                three_gram_threshold=0.7, stop_words=rule.STOP_WORDS)
    assert step.left == 1


def test_one_slip_copies_by_hand():
    assert funnel.one_slip_copies("ab") == {"b", "a", "aab", "abb", "ba"}
    assert "a" not in funnel.one_slip_copies("a b")  # spaces are not slipped
