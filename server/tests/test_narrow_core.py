"""The narrow-model lesson's core (lab-6t3, phase 1): words, the rule, slips, the split, the counted arm.

Every expectation here is worked out by hand from the rule as the design states it, or
counted in the built-in sample, never read back from the code under test.
"""

import random

import pytest

from modellab.narrow import counted, examples, rule, slips, words


# ---------------------------------------------------------------- words


def test_words_fold_case_and_marks_and_split_on_anything_not_a_letter():
    assert words.split("Café  RÉSUMÉ, naïve") == ["cafe", "resume", "naive"]
    # The design: "9x7y5z" is the words "x", "y", "z".
    assert words.split("9x7y5z") == ["x", "y", "z"]


def test_the_sample_holds_430_offerable_words_of_1056():
    listed = words.sample()
    assert listed.passages == 82
    assert len(listed.counts) == 1056
    assert len(listed.offerable) == 430
    assert len(listed.rare) == 626
    assert listed.counts["battery"] == 2 and listed.counts["batteries"] == 5 and listed.counts["matters"] == 1


def test_a_word_triggers_when_held_by_fewer_than_two_passages_and_of_three_letters_or_more():
    listed = words.from_passages(["the dog ran", "the dog sat", "a cat"])
    assert listed.offerable == ("dog", "the")
    assert listed.triggers("cat") and listed.triggers("zzqx")
    assert not listed.triggers("dog")
    assert not listed.triggers("ox")  # under 3 letters never triggers


def test_the_word_lists_hash_changes_with_its_counts():
    a = words.from_passages(["the dog ran", "the dog sat"])
    b = words.from_passages(["the dog ran", "the dog sat", "the cat"])
    assert a.sha256() != b.sha256() and a.sha256() == words.from_passages(["the dog ran", "the dog sat"]).sha256()


# ---------------------------------------------------------------- the rule


def test_damerau_levenshtein_counts_a_swap_as_one_edit():
    assert rule.distance("purifiy", "purify") == 1  # Outpost's own test
    assert rule.distance("battrey", "battery") == 1
    assert rule.distance("vattery", "battery") == 1
    assert rule.distance("sizzers", "scissors") == 4  # the design: four edits
    assert rule.distance("", "abc") == 3
    assert rule.distance("ca", "abc") == 3  # optimal string alignment: a swapped pair is not edited again


def test_the_limit_is_one_edit_for_four_letters_or_fewer():
    assert rule.limit_for("tins") == 1
    assert rule.limit_for("torch") == 2


def test_vattery_is_corrected_to_battery_on_the_sample():
    assert rule.correct("vattery", words.sample()) == "battery"


def test_the_rule_offers_nothing_for_an_offerable_word_or_a_string_with_no_near_word():
    # A list written for the test, standing in for the library of Outpost's own test.
    listed = words.from_passages(["filter water with sand", "filter water with sand", "zinc"])
    assert rule.correct_query("water", listed) == "water"
    assert rule.offers("filter water with sand", listed) == {}
    assert rule.offers("zzqx flurble", listed) == {"zzqx": None, "flurble": None}


def test_the_four_letter_limit_refuses_a_second_edit():
    listed = words.from_passages(["tins cups", "tins cups"])
    assert rule.correct("tans", listed) == "tins"  # one edit
    assert rule.correct("tons", listed) == "tins"
    assert rule.correct("taps", listed) is None  # two edits from "tins" and from "cups": beyond the limit of 1


def test_nearest_first_then_same_first_letter_then_commoner():
    listed = words.from_passages(["bit cat", "bit cat", "cat", "rat", "rat"])
    # "dat" is one edit from cat and rat: neither shares its first letter, so the commoner, cat (3), wins.
    assert rule.ranked("dat", listed)[:2] == [("cat", 1), ("rat", 1)]
    # "bat" (not in the list) is one edit from bit, cat and rat: "bit" shares its first letter and wins.
    assert rule.correct("bat", listed) == "bit"
    # "biit" is one edit from "bit" and two from the others; nearest first.
    assert rule.correct("biit", listed) == "bit"


def test_the_rule_never_offers_a_word_outside_the_offerable_list():
    listed = words.sample()
    for typed in ("vattery", "kettel", "matter", "zzqx"):
        offer = rule.correct(typed, listed)
        assert offer is None or offer in listed.offerable


def test_the_prefix_index_ranks_words_by_passage_count():
    listed = words.from_passages(["pure purify", "pure purify", "pure", "puri"])
    index = rule.PrefixIndex(listed)
    assert index.complete("pu") == ["pure", "purify"]
    assert index.complete("puri") == ["purify"]
    assert index.complete("zz") == []


# ---------------------------------------------------------------- slips


def test_uk_qwerty_neighbours():
    assert set(slips.NEIGHBOURS["b"]) == {"v", "n", "g", "h"}
    assert set(slips.NEIGHBOURS["a"]) == {"q", "w", "s", "z"}
    assert set(slips.NEIGHBOURS["p"]) == {"o", "l"}


def test_each_kind_makes_the_edit_it_names():
    for _ in range(50):
        rng = random.Random(_)
        word = "battery"
        dropped = slips.make("drop", word, rng)
        assert len(dropped) == 6 and rule.distance(dropped, word) == 1
        doubled = slips.make("double", word, rng)
        assert len(doubled) == 8 and any(doubled[i] == doubled[i + 1] == word[min(i, 6)] for i in range(7))
        swapped = slips.make("swap", word, rng)
        assert sorted(swapped) == sorted(word) and swapped != word and rule.distance(swapped, word) == 1
        near = slips.make("near_key", word, rng)
        changed = [i for i in range(7) if near[i] != word[i]]
        assert len(changed) == 1 and changed[0] > 0 and near[changed[0]] in slips.NEIGHBOURS[word[changed[0]]]
        first = slips.make("first_key", word, rng)
        assert first[1:] == word[1:] and first[0] in slips.NEIGHBOURS["b"]
        anyone = slips.make("any_letter", word, rng)
        assert len(anyone) == 7 and sum(a != b for a, b in zip(anyone, word)) == 1
        two = slips.make("two", word, rng)
        assert 1 <= rule.distance(two, word) <= 2


def test_slips_by_kind_are_fixed_by_the_seed_and_dropped_when_they_cannot_be_asked():
    listed = words.from_passages(["bat bit cat", "bat bit cat"])
    made, dropped = slips.for_words(["bat", "cat"], listed, seed=7)
    again, _ = slips.for_words(["bat", "cat"], listed, seed=7)
    assert made == again
    for slip in made:
        assert slip.slip != slip.word
        assert listed.triggers(slip.slip), "a slip that comes out as an offerable word or under 3 letters is dropped"
    # A dropped letter of a three-letter word is two letters: it never triggers, so every one is dropped.
    assert not [slip for slip in made if slip.kind == "drop"]
    assert dropped["drop"] == 2
    # No two kinds give the same string for one word.
    for word in ("bat", "cat"):
        mine = [slip.slip for slip in made if slip.word == word]
        assert len(mine) == len(set(mine))
    assert sum(dropped.values()) + len(made) == 2 * len(slips.KINDS)


# ---------------------------------------------------------------- the split and the lines


def test_the_split_is_130_65_235_with_battery_among_the_test_words():
    split = examples.split(words.sample())
    assert (len(split.test), len(split.dev), len(split.train)) == (130, 65, 235)
    assert "battery" in split.test
    assert not set(split.test) & set(split.dev) and not set(split.test) & set(split.train)
    assert set(split.test) | set(split.dev) | set(split.train) == set(words.sample().offerable)
    assert examples.split(words.sample()) == split


def test_the_committed_split_matches_the_code():
    split = examples.split(words.sample())
    assert examples.split_record(split) == examples.committed_split()


def test_no_test_word_is_in_any_training_line_under_the_new_words_split():
    listed = words.sample()
    split = examples.split(listed)
    built = examples.training_lines(listed, split, "new")
    for line in built.lines:
        slip, answer = examples.parse(line)
        assert slip not in split.test and answer not in split.test
        assert answer not in split.dev and slip not in split.dev


def test_training_lines_fit_tinys_positions_and_include_nothing_lines():
    listed = words.sample()
    built = examples.training_lines(listed, examples.split(listed), "new")
    assert all(len(line) <= 64 and line.endswith(".") and line.count(">") == 1 for line in built.lines)
    nothing = [line for line in built.lines if line.endswith(">.")]
    drops = sum(1 for line in built.kinds if line == "drop")
    assert len(nothing) == drops > 0
    for line in nothing:
        typed, _ = examples.parse(line)
        assert all(rule.distance(typed, word) > 3 for word in listed.offerable)


def test_the_known_words_protect_step_removes_an_equal_slip_and_one_a_single_edit_away_but_keeps_the_identity_line():
    lines = ["battrey>battery.", "battery>battery.", "battrye>battery.", "bxttexy>battery.", "kettle>kettle."]
    kept, removals = examples.protect(lines, ["battrey"])
    assert kept == ["battery>battery.", "bxttexy>battery.", "kettle>kettle."]
    rows = {row["reason"]: row for row in removals}
    assert rows["equal to a protected slip"]["count"] == 1
    assert rows["one edit from a protected slip"]["count"] == 1
    assert rows["one edit from a protected slip"]["pairs"][0] == {"removed": "battrye", "protected": "battrey",
                                                                  "edits": 1}
    # The closest slips kept, nearest first: "bxttexy" is three edits from "battrey".
    assert examples.closest_kept(kept, ["battrey"])[0] == {"kept": "bxttexy", "protected": "battrey", "edits": 3}


def test_development_cases_are_slips_of_the_development_words_only():
    listed = words.sample()
    split = examples.split(listed)
    cases = examples.development_cases(listed, split)
    assert {case.word for case in cases} == set(split.dev)
    assert len(cases) > 6 * 65 * 0.8


# ---------------------------------------------------------------- the counted arm


def test_edits_along_the_fewest_turn_a_word_into_its_slip():
    assert counted.edits("battery", "batery") == [("drop", "t")]
    assert counted.edits("battery", "batttery") == [("double", "t")]
    assert counted.edits("battery", "battrey") == [("swap", "er")]
    assert counted.edits("battery", "vattery") == [("replace", "bv")]
    assert counted.edits("battery", "bastery") == [("replace", "ts")]
    assert counted.edits("cat", "cart") == [("insert", "r")]
    assert counted.edits("cat", "cat") == []


def test_the_noisy_channel_prefers_the_edit_the_training_slips_made():
    listed = words.from_passages(["bat cat", "bat cat", "cat"])
    # "vat" is one edit from both. "cat" is commoner, but every training slip typed "b" as "v".
    channel = counted.NoisyChannel(listed, counted.ChannelCounts.fit([("bob", "vob")] * 40))
    assert channel.offer("vat") == "bat"
    plain = counted.NoisyChannel(listed, counted.ChannelCounts.fit([]))
    assert plain.offer("vat") == "cat"
    assert channel.offer("zzzz") is None


def test_the_noisy_channel_scores_by_hand():
    import math
    listed = words.from_passages(["bat cat", "bat cat", "cat"])
    counts = counted.ChannelCounts.fit([("bob", "vob")] * 4)
    channel = counted.NoisyChannel(listed, counts)
    # P(word) = (count + 1) / (sum of counts + words): bat (2 + 1) / (5 + 2), cat (3 + 1) / 7.
    # P(edit) = (count + 1) / (edits counted + possible edits): b->v (4 + 1) / (4 + 1430), c->v 1 / 1434.
    scores = dict(channel.ranked("vat"))
    assert math.isclose(scores["bat"], math.log(3 / 7) + math.log(5 / 1434), rel_tol=1e-12)
    assert math.isclose(scores["cat"], math.log(4 / 7) + math.log(1 / 1434), rel_tol=1e-12)


def test_the_counted_arm_offers_only_within_the_rules_limit():
    listed = words.sample()
    channel = counted.NoisyChannel(listed, counted.ChannelCounts.fit([]))
    for typed in ("vattery", "zzqx", "kettel", "batrey"):
        offer = channel.offer(typed)
        assert offer is None or (offer in listed.offerable and rule.distance(typed, offer) <= rule.limit_for(typed))


def test_the_three_gram_completer_ranks_words_the_prefix_starts():
    listed = words.from_passages(["pure purify", "pure purify"])
    completer = counted.Completer(["pure", "purr", "purse", "fury"], listed)
    ranked = completer.complete("pu")
    assert set(ranked) == {"pure", "purify"}
    assert completer.complete("zz") == []
    assert completer.size() > 0
