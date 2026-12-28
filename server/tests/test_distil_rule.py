"""The keyword rule of the distillation lesson (lab-asr.4, phase 1).

The rule is defined in the design's review so that two builders get the same number:
each label's list is its name plus the words of its line in the label guide, lower-cased,
split on anything not a letter, with a fixed stop list removed and any word in two
labels' lists removed from both; `other` has no list. Words match whole and exactly; the
label with most matches wins; none or a tie gives `other`. These tests pin the lists and
check the rule on hand-worked queries.
"""

from modellab.distil import rule, task


def test_the_lists_are_the_guide_words_with_the_stop_list_and_shared_words_removed():
    # Worked by hand from the guide in the design: "power" is in the food line and is the
    # power label's name, so it counts for neither; "heat" is in the power and hazard lines.
    assert rule.keyword_lists() == {
        "water": ("water", "storing", "finding", "purifying", "rationing", "drinking"),
        "food": ("food", "keeps", "cooking", "stores"),
        "power": ("light", "batteries", "generators", "cuts"),
        "medical": ("medical", "first", "aid", "medicines", "injuries", "illness"),
        "hazard": ("hazard", "floods", "storms", "snow", "fire"),
        "contact": ("contact", "neighbours", "family", "plans", "radios", "news", "messages"),
    }
    assert "other" not in rule.keyword_lists()


def test_the_stop_list_is_the_designs():
    assert rule.STOP_WORDS == frozenset({"a", "or", "that", "for", "the", "and", "of", "about", "without",
                                         "does", "not"})


def test_words_split_on_anything_not_a_letter():
    assert rule.words("Boil-water? notice, 24h  ok's") == ["boil", "water", "notice", "h", "ok", "s"]
    assert rule.words("") == []


def test_the_label_with_most_matches_wins():
    assert rule.classify("drinking water for the dog") == "water"  # two water words
    assert rule.classify("first aid kit") == "medical"
    assert rule.classify("snow and fire and news") == "hazard"  # two hazard words against one contact word
    assert rule.classify("cooking food in a flat") == "food"


def test_no_match_or_a_tie_gives_other():
    assert rule.classify("how long does a car battery last") == "other"  # "battery" is not "batteries"
    assert rule.classify("power cut") == "other"  # "power" counts for neither; "cut" is not "cuts"
    assert rule.classify("food water") == "other"  # one each: a tie
    assert rule.classify("") == "other"


def test_words_match_whole_and_exactly_with_no_stemming():
    assert rule.classify("flood") == "other"  # the list has "floods"
    assert rule.classify("floods") == "hazard"
    assert rule.classify("waterproof bag") == "other"
    assert rule.classify("WATER") == "water"  # lower-cased first


def test_a_repeated_word_counts_each_time():
    # "Most matches" counts the query's words that are in a list, each occurrence once.
    assert rule.classify("light light food") == "power"


def test_matches_reports_the_count_per_label():
    assert rule.matches("first aid for storms") == {"medical": 2, "hazard": 1}
    assert rule.matches("football results") == {}


def test_the_lists_are_read_from_the_guide_the_teacher_is_sent():
    # If the guide is reworded, the lists follow it: they are not a second copy.
    guide = {"water": "Water to drink", "food": "Food to drink", "other": "Anything else"}
    assert rule.keyword_lists(guide) == {"water": ("water",), "food": ("food",)}
    assert set(task.GUIDE) == set(task.LABELS)
