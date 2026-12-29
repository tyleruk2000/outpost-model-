"""The frozen setting trained again on clean lines (lab-jr5, the owner's decision of 29 December 2026), recounted.

`fixtures/narrow/retrained.json` is one run made by `record.retrain` through the lab's own run
path (`NarrowLab.start`, the page's Start): the frozen setting (tiny-2000), both splits, seeds 0,
1 and 2, on the lines that leave out every word of a held-out query, scored on the 441
development cases only. The authored test was not read: the run was given no authored item.

This test works out again, by its own counting, every figure the record holds: the lines left
out per split (counts only, from the code), that the run trained on today's lines with the
frozen settings, each arm's development count from the offer it made on each case, and the
rule's and the counted corrector's offers by making them again (neither has weights; the counted
corrector is built from the clean lines' slips). The GPT is not run again. Counts, ids and
hashes are compared exactly; no authored string is printed, here or in a failure message.

`frozen.json`, `final.json` and `development.json` are not touched: the comparison is the
recorded run's development figures on the same 441 cases (`record.on_development`) against the
retrained run's, one run per seed.
"""

import json
from pathlib import Path

import pytest

from modellab.narrow import authored, evaluate, examples, experiment, jobs, record, scoring, words

HERE = Path(__file__).parent / "fixtures" / "narrow"


@pytest.fixture(scope="module")
def retrained():
    return json.loads((HERE / record.RETRAINED).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def final():
    return json.loads((HERE / record.FINAL).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    return jobs.NarrowLab(tmp_path_factory.mktemp("narrow"))


def test_the_lines_left_out_are_counted_from_the_code(retrained, lab):
    assert retrained["removed"] == record.removed_counts(lab)
    removed = retrained["removed"]
    # Counted on 29 December 2026 (never printed): new words 7 lines of 5 authored slips and 1 line of a nonsense
    # string's word; known words 2 lines of nonsense strings' words; no other word of a held-out query.
    assert {name: (entry["authored_slips"]["lines"], entry["authored_slips"]["words"], entry["nonsense_words"]["lines"],
                   entry["other_query_words"]["lines"]) for name, entry in removed.items()} == \
        {"new": (7, 5, 1, 0), "known": (0, 0, 2, 0)}
    frozen = evaluate.frozen()
    for name in examples.SPLITS:
        assert removed[name]["before"] == frozen["lines"][name]
        now = lab.lines(name)
        now_n, now_sha = len(now.lines), now.sha256()  # worked out first, so a failure prints no line
        assert removed[name]["now"] == {"n": now_n, "sha256": now_sha}
        assert removed[name]["before"]["n"] - removed[name]["now"]["n"] == removed[name]["lines"] + \
            removed[name]["nothing_lines"]["before"] - removed[name]["nothing_lines"]["now"]


def test_the_run_is_the_frozen_setting_on_todays_lines_and_read_no_test(retrained, lab):
    frozen = evaluate.frozen()
    run = retrained["run"]
    assert retrained["frozen_sha256"] == experiment.configuration_sha256(frozen)
    assert retrained["candidate"] == frozen["candidate"] and run["candidate"] == frozen["candidate"]["name"]
    assert run["settings"] == frozen["settings"] and run["steps_changed"] is False
    assert run["seeds"] == frozen["seeds"] == [0, 1, 2] and run["splits"] == frozen["splits"]
    assert run["state"] == "complete" and run["stopped"] == {}
    assert run["lines"] == {name: retrained["removed"][name]["now"] for name in examples.SPLITS}
    assert lab.lines_from(run) == "now"
    assert retrained["authored_test_read"] is False and "test" not in retrained
    for name, entry in run["trained"].items():
        assert entry["steps_done"] == frozen["settings"]["steps"], name
        assert {point["dev_n"] for point in entry["curve"]} == {441}, name
        assert entry["load_before"]["load_1m"] is not None and entry["seconds"] > 0
    assert retrained["measured"]["load_start"]["load_1m"] is not None
    assert retrained["measured"]["load_end"]["load_1m"] is not None


def test_the_development_cases_are_the_441_and_every_count_recomputes_from_the_offers(retrained):
    dev = retrained["dev"]
    now = record.development_now()
    assert [row["id"] for row in dev["cases"]] == [case.id for case in now]
    assert examples.cases_sha256([examples.Case(r["id"], r["slip"], r["word"], r["kind"]) for r in dev["cases"]]) == \
        examples.cases_sha256(now)
    held_out = authored.held_out_words()
    assert sum(row["slip"] in held_out for row in dev["cases"]) == 0  # counted, never printed
    for arm, rate in dev["arms"].items():
        k = sum(row["offers"][arm] == row["word"] for row in dev["cases"])
        assert (rate["k"], rate["n"]) == (k, len(now)) == (dev["rights"][arm], 441), arm
        assert sum(entry["k"] for entry in dev["by_kind"][arm].values()) == k, arm
    found = record.on_development(dev, now)
    assert found["rights"] == dev["rights"]
    # The last check of each curve is the same model on the same cases held to the list and free.
    for name, entry in retrained["run"]["trained"].items():
        last = entry["curve"][-1]
        assert (last["dev_held"], last["dev_free"]) == (dev["rights"][f"held-{name}"], dev["rights"][f"free-{name}"])


def test_the_rule_and_the_counted_corrector_make_the_same_offers_again(retrained, lab):
    """Neither has weights: the rule reads the word list only, and the counted corrector is built from the clean
    lines' slips, so each is made again here and must offer the same on every case."""
    arms = scoring.Arms(lab.listed(), {name: lab.lines(name).lines for name in examples.SPLITS}, {})
    cases = record.development_now()
    arms.prepare(case.slip for case in cases)
    for arm in ("rule", "counted-new", "counted-known"):
        offers = {row["id"]: row["offers"][arm] for row in retrained["dev"]["cases"]}
        assert sum(offers[case.id] != arms.cache[arm][case.slip] for case in cases) == 0, arm


def test_the_record_and_the_page_hold_no_word_of_a_held_out_query_as_a_string(retrained):
    """Counted, never printed: no unlisted word of a query the read scores appears quoted in the page's file, nor in
    the record outside the offers on development cases. (A free GPT writes any letters; on development cases its
    offers can happen to spell such a string, as the recorded run's did: those are outputs, kept server-side.)"""
    listed = words.sample()
    held_out = [word for word in authored.held_out_words() if len(word) > 2 and not listed.count(word)]
    page = Path(__file__).parents[2] / "web" / "src" / "features" / "narrow" / "narrowRecorded.json"
    rest = {**retrained, "dev": {key: value for key, value in retrained["dev"].items() if key != "cases"}}
    for text in (page.read_text(encoding="utf-8"), json.dumps(rest, ensure_ascii=False)):
        assert sum(f'"{word}"' in text for word in held_out) == 0
    slips_and_words = [{"slip": row["slip"], "word": row["word"]} for row in retrained["dev"]["cases"]]
    assert sum(f'"{word}"' in json.dumps(slips_and_words) for word in held_out) == 0


def test_the_comparison_on_the_441_is_the_recorded_runs_against_the_retrained_runs(retrained, final):
    summary = record.retrained_summary(retrained, final)
    before = record.on_development(final["dev"], record.development_now())
    for arm, pair in summary["arms"].items():
        assert pair["before"]["k"] == before["rights"][arm] and pair["after"]["k"] == retrained["dev"]["rights"][arm]
        assert pair["before"]["n"] == pair["after"]["n"] == 441
    # The rule reads the word list only: the same on both.
    assert summary["arms"]["rule"]["before"]["k"] == summary["arms"]["rule"]["after"]["k"] == 361
    for arm, margin in summary["margins"].items():
        assert margin["after"] == retrained["dev"]["rights"][arm] - retrained["dev"]["rights"]["rule"]
