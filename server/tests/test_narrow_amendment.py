"""The amendment of 29 December 2026 (lab-6t3): 2 development slips equal to authored slips taken out, 444 to 442.

Every figure in `server/modellab/narrow/amendment.json` is worked out again here from the code
and the committed records: the development cases before and after (counts, ids, SHA-256), the
training lines (unchanged, as frozen), the choice of setting and the pass rule's development
clause on the 442. Nothing is trained or run: the development figures come from the offers
each arm made on each development case, which `fixtures/narrow/final.json` records. The
authored test is used only for its slips' strings, as sets whose overlaps are counted; no
authored string is printed, here or in a failure message.

Counts and hashes are compared exactly; the medians are medians of integers, exact too.
"""

import json
import statistics
from pathlib import Path

import pytest

from modellab.narrow import authored, evaluate, examples, experiment, record, words

HERE = Path(__file__).parent / "fixtures" / "narrow"


@pytest.fixture(scope="module")
def amendment():
    return record.amendment()


@pytest.fixture(scope="module")
def made():
    listed = words.sample()
    chosen = examples.split(listed)
    return examples.development_cases(listed, chosen, withheld=()), examples.development_cases(listed, chosen)


@pytest.fixture(scope="module")
def final():
    return json.loads((HERE / "final.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def development():
    return json.loads((HERE / "development.json").read_text(encoding="utf-8"))


def test_the_development_cases_hold_no_authored_slip_and_keep_their_ids(amendment, made):
    every, now = made
    protected = set(authored.protected_slips())
    assert sum(case.slip in protected for case in every) == 2  # counted, never printed
    assert sum(case.slip in protected for case in now) == 0
    assert now == [case for case in every if case.slip not in protected]
    cases = amendment["development_cases"]
    assert (cases["before"], cases["after"]) == (len(every), len(now)) == (444, 442)
    assert cases["removed"] == [case.id for case in every if case not in now]
    assert cases["sha256_before"] == examples.cases_sha256(every)
    assert cases["sha256_after"] == examples.cases_sha256(now)
    assert record.development_now() == now


def test_the_frozen_record_and_its_development_record_are_kept_as_they_were(amendment, final, development):
    frozen = evaluate.frozen()
    assert final["frozen"] == frozen and final["frozen_sha256"] == experiment.configuration_sha256(frozen)
    assert frozen["development_sha256"] == experiment.configuration_sha256(development)
    assert development["dev_cases"] == amendment["development_cases"]["before"]
    assert len(final["dev"]["cases"]) == amendment["development_cases"]["before"]
    assert "f67da95f" in amendment["frozen"]


def test_the_training_lines_are_the_frozen_ones(amendment):
    """`test_narrow_frozen` makes the lines from the code and compares them with `frozen.json`; the amendment says
    the same lines, which the models were trained on."""
    lines = amendment["training_lines"]
    assert lines["unchanged"] is True
    assert {name: lines[name] for name in examples.SPLITS} == evaluate.frozen()["lines"]


def test_the_choice_of_setting_is_unchanged_on_the_442(amendment, made, final, development):
    _, now = made
    frozen = evaluate.frozen()
    chosen = frozen["candidate"]["name"]
    # The recorded run's new-words seeds were trained by the frozen setting with the same curve at every check as
    # the development record's runs of that setting, so the run's kept offers are that setting's.
    for seed in experiment.SEEDS:
        kept = [entry for entry in development["runs"] if entry["candidate"] == chosen and entry["seed"] == seed]
        curve = final["run"]["trained"][f"new-{seed}"]["curve"]
        assert [(p["step"], p["dev_held"], p["dev_free"]) for p in kept[0]["curve"]] == \
            [(p["step"], p["dev_held"], p["dev_free"]) for p in curve]
    rights = record.on_development(final["dev"], now)["rights"]
    median = statistics.median(rights[f"held-new-{seed}"] for seed in experiment.SEEDS)
    choice = amendment["choice"]
    assert choice["chosen"] == chosen and choice["median_after"] == {chosen: median}
    # Taking cases out can only lower a count, so each other setting's median is at most its median on the 444.
    others = {name: value for name, value in frozen["development_medians"].items() if name != chosen}
    assert choice["at_most_after"] == others
    assert choice["unchanged"] is (median > max(others.values()))
    assert choice["unchanged"] is True


def test_the_pass_rules_development_clause_is_unchanged_on_the_442(amendment, made, final):
    _, now = made
    rights = record.on_development(final["dev"], now)["rights"]
    clause = amendment["pass_rule_development"]
    assert clause["rule"] == rights["rule"]
    verdicts = record.verdicts_on(final["test"]["verdicts"], rights)
    assert clause["margins"] == {name: verdicts[name]["development_margins"] for name in clause["margins"]}
    same = all(verdicts[name]["conclusion"] == final["test"]["verdicts"][name]["conclusion"] for name in verdicts)
    assert clause["unchanged"] is same is True


def test_the_recorded_development_scores_on_the_442_are_counted_from_the_kept_offers(made, final):
    _, now = made
    found = record.on_development(final["dev"], now)
    kept = {case.id for case in now}
    rows = [row for row in final["dev"]["cases"] if row["id"] in kept]
    for arm, rate in found["arms"].items():
        assert rate["n"] == len(now)
        assert rate["k"] == sum(row["offers"][arm] == row["word"] for row in rows)
        assert sum(entry["n"] for entry in found["by_kind"][arm].values()) == len(now)
    # Each count on the 444 is the count on the 442 plus the removed cases it got right: 0, 1 or 2.
    for arm, k in final["dev"]["rights"].items():
        assert 0 <= k - found["rights"][arm] <= 2


def test_cases_that_are_not_the_codes_are_refused(final):
    stand_in = [examples.Case("dev-001", "not-a-slip", "word", "drop")]
    with pytest.raises(ValueError):
        record.on_development(final["dev"], stand_in)
