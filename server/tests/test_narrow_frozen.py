"""The frozen configuration (lab-6t3, phase 3): committed in a commit of its own before the authored test was read.

It must name the committed authored file and the two counts no arm can beat, and everything in
it must follow from the committed development record and the code: the choice by the choosing
rule, the medians, the lines of each split, the word list and the split. Integer counts and
hashes are compared exactly; the medians are medians of integers, compared exactly too.
"""

import json
import statistics
from pathlib import Path

import pytest

from modellab.narrow import answer, authored, evaluate, examples, experiment, jobs, words

DEVELOPMENT = Path(__file__).parent / "fixtures" / "narrow" / "development.json"


@pytest.fixture(scope="module")
def frozen():
    found = evaluate.frozen()
    assert found is not None, "server/modellab/narrow/frozen.json is missing"
    return found


@pytest.fixture(scope="module")
def development():
    return json.loads(DEVELOPMENT.read_text(encoding="utf-8"))


def test_the_frozen_configuration_names_the_committed_authored_file_and_its_ceiling(frozen):
    assert frozen["authored_sha256"] == authored.file_sha256()
    ceiling = json.loads(authored.CEILING_FILE.read_text(encoding="utf-8"))
    assert frozen["ceiling"] == {key: ceiling[key] for key in ("slips", "beyond_limit", "another_as_near")}
    assert frozen["ceiling"]["slips"] == authored.COUNTS["slip"]


def test_the_choice_and_the_medians_follow_from_the_development_record(frozen, development):
    assert frozen["development_sha256"] == experiment.configuration_sha256(development)
    assert frozen["candidate"]["name"] == experiment.choose(development) == development["chosen"]
    for candidate in development["candidates"]:
        finals = [run["curve"][-1]["dev_held"] for run in development["runs"] if run["candidate"] == candidate["name"]]
        assert len(finals) == len(experiment.SEEDS)
        assert frozen["development_medians"][candidate["name"]] == statistics.median(finals)
    assert frozen["settings"] == experiment.candidate_settings(frozen["candidate"])
    assert frozen["choosing_rule"] == experiment.CHOOSING_RULE and frozen["pass_rule"] == experiment.PASS_RULE
    assert frozen["seeds"] == list(experiment.SEEDS) and frozen["beam"] == answer.BEAM


def test_the_word_list_split_and_lines_are_the_ones_the_code_makes(frozen, development, tmp_path):
    listed = words.sample()
    assert frozen["word_list_sha256"] == listed.sha256()
    assert frozen["split_sha256"] == examples.split_sha256(examples.split(listed))
    lab = jobs.NarrowLab(tmp_path)
    for name in examples.SPLITS:
        # The lines of 28 December 2026, which the recorded runs were trained on; since 29 December 2026 a run trains
        # on lines that also leave out every word of a held-out query (lab-jr5, `test_narrow_clean_lines`).
        built = lab.lines(name, before=True)
        # Counts and hashes worked out first: these lines hold some whose typed word is a word of the test's
        # queries, and a failure must print none of them.
        built_n, built_sha, now_sha = len(built.lines), built.sha256(), lab.lines(name).sha256()
        assert frozen["lines"][name] == {"n": built_n, "sha256": built_sha}
        assert now_sha != built_sha
    assert development["lines_sha256"] == frozen["lines"]["new"]["sha256"]
