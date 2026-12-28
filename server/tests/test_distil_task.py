"""The distillation lesson's task as data, and the authored sets (lab-asr.4, phase 1).

The authored development and test sets were written by an AI agent for this repository
before any teacher data existed; these tests check their shape, counts, tags and split,
not whether each label is right (the phase 1 reviewer checks every label by reading).
"""

import json
from collections import Counter

import pytest

from modellab.distil import funnel, rule, task


def test_seven_labels_with_seven_different_first_letters():
    assert task.LABELS == ("water", "food", "power", "medical", "hazard", "contact", "other")
    assert len({label[0] for label in task.LABELS}) == 7


def test_the_alphabet_is_43_characters_and_the_student_vocabulary_44():
    assert len(task.ALPHABET) == 43 and len(set(task.ALPHABET)) == 43
    assert task.ALPHABET[-1] == ">"
    assert task.VOCAB_SIZE == 44  # id 0, the tokeniser's unknown id, is the lesson's padding


def test_normalise_lower_cases_and_drops_accents():
    assert task.normalise("Café  CRÈME") == "cafe  creme"
    assert task.normalise("naïve") == "naive"


def test_fits_checks_the_alphabet_and_length():
    assert task.fits("boil water notice")
    assert not task.fits("ab")  # under 3 characters
    assert not task.fits("a" * 61)
    assert task.fits("a" * 60)
    assert not task.fits("water!")  # "!" is outside the alphabet
    assert not task.fits("water>food")  # ">" separates the query from the label


def test_the_labelling_prompt_is_the_guide_the_question_then_the_query():
    # Prompt 1's layout (attempt 4 of the teacher gate): only the reply-form sentence changed.
    prompt = task.labelling_prompt("tarp over a broken window")
    lines = prompt.split("\n")
    assert lines[0:7] == [f"{label}: {task.GUIDE[label]}" for label in task.LABELS]
    assert lines[7] == ""
    assert lines[8] == ("Which topic is this search query about? "
                        "Answer with a JSON object whose label is the topic.")
    assert lines[9] == ""
    assert lines[10] == "Query: tarp over a broken window"
    assert len(lines) == 11


def test_the_reply_format_is_an_object_whose_one_field_is_one_of_the_seven_labels():
    assert task.REPLY_FORMAT == {
        "type": "object",
        "properties": {"label": {"type": "string",
                                 "enum": ["water", "food", "power", "medical", "hazard", "contact", "other"]}},
        "required": ["label"],
    }


def test_the_labelling_request_holds_the_reply_to_the_format_with_sixteen_tokens():
    request = task.labelling_request("qwen3:1.7b", "boil water notice")
    assert request == {
        "model": "qwen3:1.7b",
        "messages": [{"role": "user", "content": task.labelling_prompt("boil water notice")}],
        "stream": False, "think": False, "format": task.REPLY_FORMAT, "logprobs": True, "top_logprobs": 20,
        "options": {"temperature": 0, "num_predict": 16},
    }
    assert task.labelling_request("m:1", "q x", temperature=1)["options"]["temperature"] == 1


# ---- the authored sets ----


@pytest.fixture(scope="module")
def authored():
    return task.load_authored()


def test_the_authored_file_says_who_wrote_it_in_words_the_page_will_show(authored):
    record = json.loads(task.AUTHORED_PATH.read_text(encoding="utf-8"))
    assert record["written_by"] == ("an AI agent (the coding agent that built this lesson; 7 test queries reworded "
                                    "by the reviewing agent)")
    assert record["written_on"] == "2026-12-28"
    words = task.authorship_sentence(record)
    assert words.startswith("These 280 queries were written by an AI agent")
    assert "28 December 2026" in words and "No person typed them into a search box." in words
    assert "real users" not in json.dumps(record)


def test_forty_queries_per_label_with_unique_ids_and_queries(authored):
    assert Counter(item.label for item in authored.items) == {label: 40 for label in task.LABELS}
    assert len({item.id for item in authored.items}) == 280
    assert len({item.query for item in authored.items}) == 280


def test_every_query_fits_the_students_format(authored):
    for item in authored.items:
        assert item.query == task.normalise(item.query), item.id
        assert task.fits(item.query), item.id
        assert item.query == item.query.strip() and "  " not in item.query, item.id


def test_the_computed_tags_are_the_ones_recorded(authored):
    for item in authored.items:
        assert ("no keyword" in item.tags) == (rule.matches(item.query) == {}), item.id
        assert ("long" in item.tags) == (len(item.query.split()) >= 8), item.id
        assert ("plain" in item.tags) == (set(item.tags) == {"plain"}), item.id
        assert set(item.tags) <= {"plain", "no keyword", "slip", "long"}, item.id
        assert item.tags, item.id


def test_the_split_is_ten_dev_and_thirty_test_per_label_by_the_fixed_seed(authored):
    dev, test = authored.dev, authored.test
    assert Counter(item.label for item in dev) == {label: 10 for label in task.LABELS}
    assert Counter(item.label for item in test) == {label: 30 for label in task.LABELS}
    assert not {item.id for item in dev} & {item.id for item in test}
    # The split is made by code from the seed, so loading again gives the same one.
    assert [item.id for item in task.load_authored().dev] == [item.id for item in dev]


def _three_grams(query):
    padded = f" {query} "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def test_no_test_query_is_a_near_copy_of_a_development_query(authored):
    # The prompt is chosen on dev, so a test query that is a dev query with a slip would be
    # partly chosen on. Measured as the design's protect step measures leakage (character
    # three-grams with a space at each end; word sets less the stop list), each kept at
    # least 0.1 below that step's thresholds of 0.7 and 0.8. Before the reviewer reworded
    # seven test queries, "sandbags for floodds" and "sandbags for floods" scored 0.86.
    for dev in authored.dev:
        for test in authored.test:
            grams = _jaccard(_three_grams(dev.query), _three_grams(test.query))
            words = _jaccard(set(rule.words(dev.query)) - rule.STOP_WORDS,
                             set(rule.words(test.query)) - rule.STOP_WORDS)
            assert grams < funnel.NEAR_THRESHOLD - 0.1 and words < funnel.WORD_THRESHOLD - 0.1, (dev.id, test.id)


def test_the_review_record_lists_each_reworded_query():
    record = json.loads(task.AUTHORED_PATH.read_text(encoding="utf-8"))
    review = record["review"]
    assert review["disputed_and_removed"] == []
    queries = {row["id"]: row["query"] for row in record["items"]}
    test_ids = {item.id for item in task.load_authored().test}
    assert len(review["reworded"]) == 7
    for row in review["reworded"]:
        assert row["id"] in test_ids and queries[row["id"]] == row["now"] != row["was"], row


def test_each_label_has_each_tag_at_least_five_times_in_the_test_split(authored):
    for label in task.LABELS:
        rows = [item for item in authored.test if item.label == label]
        for tag in ("plain", "no keyword", "slip", "long"):
            assert sum(tag in item.tags for item in rows) >= 5, (label, tag)


def test_the_rules_for_ambiguous_queries_are_written_down(authored):
    # Some queries are ambiguous on purpose; the rule that decides each is in the file.
    record = json.loads(task.AUTHORED_PATH.read_text(encoding="utf-8"))
    assert len(record["label_rules"]) >= 5


def test_the_outside_sets_have_the_designs_sizes():
    outside = task.load_outside()
    assert Counter(item["kind"] for item in outside) == {"nonsense": 30, "general": 20, "not in library": 20}
    queries = [item["query"] for item in outside]
    assert len(set(queries)) == 70
    authored_queries = {item.query for item in task.load_authored().items}
    assert not set(queries) & authored_queries
    for item in outside:
        assert item["query"] == task.normalise(item["query"]) and task.fits(item["query"]), item
        if item["kind"] == "general":
            assert task.check_general(item, f"The answer is {item['expect'][0]}.") is True, item
            assert task.check_general(item, "I do not know") is False, item
