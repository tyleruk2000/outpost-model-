"""The narrow lesson's one read (lab-6t3, phase 3), recomputed from what each arm offered on each item.

`fixtures/narrow/final.json` keeps, server-side only, every arm's offer for every triggering
word of every authored item (`per_item`). From those offers and the authored file this test
works out again, by its own counting, which items each arm got right and every count the
record holds; every offer is checked to be one its arm could make (a listed word, within the
rule's limit for the rule and the counted corrector), with no arm run on the authored items
again. Intervals and tests are recomputed by `modellab.evaluation.stats`,
the shared code every lesson uses, from the recounted outcomes.

**Float bound.** A recomputed float is compared within REL = 1e-12 relative (ABS = 1e-15
near zero), never exactly. The figures are made by the same operations in the same order;
the only part a platform may round differently is its maths library (`sqrt`, `exp`, `lgamma`,
each within a few units in the last place, about 4.4e-16 relative), and the exact test sums at
most 261 terms (n = 260 slips), so the error is below 261 × 4.4e-16 ≈ 1.2e-13 < 1e-12.

Without `MODELLAB_WRITE_NARROW_RECORDED=1` the page's `narrowRecorded.json` must equal
`record.reduce` of the record; with it the file is written again:

    cd server && MODELLAB_WRITE_NARROW_RECORDED=1 uv run --offline pytest tests/test_narrow_final_record.py -q -n0
"""

import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import pytest

from modellab.evaluation import stats
from modellab.narrow import authored, evaluate, examples, experiment, record, rule, scoring, words
from modellab.narrow.words import split

HERE = Path(__file__).parent / "fixtures" / "narrow"
FINAL = HERE / "final.json"
READS = HERE / "test_reads.json"
RECORDED = Path(__file__).parents[2] / "web" / "src" / "features" / "narrow" / "narrowRecorded.json"
REL, ABS = 1e-12, 1e-15


def close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=REL, abs_tol=ABS)


def same(made, kept, where=""):
    """Equal, with floats within the bound."""
    if isinstance(made, dict):
        assert set(made) == set(kept), where
        for key in made:
            same(made[key], kept[key], f"{where}.{key}")
    elif isinstance(made, (list, tuple)):
        assert len(made) == len(kept), where
        for index, (a, b) in enumerate(zip(made, kept)):
            same(a, b, f"{where}[{index}]")
    elif isinstance(made, float) or isinstance(kept, float):
        assert close(made, kept), (where, made, kept)
    else:
        assert made == kept, (where, made, kept)


@pytest.fixture(scope="module")
def final():
    return json.loads(FINAL.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def items():
    return evaluate.authored_for_scoring()


@pytest.fixture(scope="module")
def listed():
    return words.sample()


def right_by_counting(item, offers) -> bool | None:
    """This test's own reading of the scoring rule: a slip is right when every triggering word of its query,
    replaced by the arm's offer, gives the query with the slip replaced by its word; a clean rare query or a
    nonsense string is right when nothing is offered; the other parts are not scored."""
    typed = split(item["query"])
    corrected = [offers.get(word) or word for word in typed]
    if item["part"] == "slip":
        meant = [item["word"] if word == item["slip"] else word for word in typed]
        return corrected == meant
    if item["part"] in ("clean_rare", "nonsense"):
        return all(offer is None for offer in offers.values())
    return None


def test_the_record_is_the_one_read_of_the_committed_file_with_the_frozen_settings(final):
    frozen = evaluate.frozen()
    assert final["authored_sha256"] == authored.file_sha256() == frozen["authored_sha256"]
    assert final["frozen_sha256"] == experiment.configuration_sha256(frozen)
    assert final["frozen"] == frozen
    reads = json.loads(READS.read_text(encoding="utf-8"))["reads"]
    assert len(reads) == 1 and reads[0]["frozen_sha256"] == final["frozen_sha256"]
    assert final["test"]["read"] == 1
    run = final["run"]
    assert run["candidate"] == frozen["candidate"]["name"] and run["seeds"] == [0, 1, 2]
    assert run["splits"] == ["new", "known"] and run["state"] == "complete"
    assert set(run["trained"]) == {f"{s}-{seed}" for s in ("new", "known") for seed in (0, 1, 2)}
    assert all(seed["steps_done"] == frozen["settings"]["steps"] for seed in run["trained"].values())
    for name in examples.SPLITS:
        assert run["lines"][name]["sha256"] == frozen["lines"][name]["sha256"]


def test_every_look_was_counted_once_by_the_read(final):
    before, after = final["test"]["looks_before"], final["test"]["looks_after"]
    assert before["looked"] == 0 and before["most"] == 0
    assert after["looked"] == after["cases"] and after["least"] == 1 and after["most"] == 1


def test_every_recorded_offer_is_one_the_arm_could_make(final, items, listed):
    """Checked by the shared trigger, the word list and the edit distance alone. No arm is run on the authored
    items here: a test that ran the rule or the counted corrector on them on every push would read the test again,
    item by item, and would tell whoever changed `rule.py` or `counted.py` whether a test offer moved (review,
    28 December 2026). That the record was made by the frozen code is checked through the hashes the read kept."""
    per_item = final["test"]["per_item"]
    assert set(per_item) == {item["id"] for item in items}
    offerable = set(listed.offerable)
    for item in items:
        offers = per_item[item["id"]]
        triggering = [word for word in dict.fromkeys(split(item["query"])) if listed.triggers(word)]
        for arm, made in offers.items():
            assert list(made) == triggering, (item["id"], arm)
            for typed, offer in made.items():
                if offer is None or arm.startswith("free-"):
                    continue
                assert offer in offerable, (item["id"], arm)
                if arm == "rule" or arm.startswith("counted-"):
                    assert rule.distance(typed, offer) <= rule.limit_for(typed), (item["id"], arm)


def test_every_count_recomputes_from_the_offers(final, items):
    per_item = final["test"]["per_item"]
    scores = final["test"]["scores"]
    slipped = [item for item in items if item["part"] == "slip"]
    assert len(slipped) == final["frozen"]["ceiling"]["slips"] == 260
    outcomes = {}
    for arm in scores:
        right = {item["id"]: right_by_counting(item, per_item[item["id"]][arm]) for item in items}
        outcomes[arm] = right
        kept = scores[arm]
        assert kept["slips"]["k"] == sum(right[item["id"]] for item in slipped)
        assert kept["slips"]["n"] == 260
        generator = [item for item in slipped if item["kind"] != "outside"]
        assert kept["generator"]["k"] == sum(right[item["id"]] for item in generator)
        assert kept["generator"]["n"] == len(generator)
        assert kept["outside"]["k"] == kept["slips"]["k"] - kept["generator"]["k"]
        for kind, entry in kept["by_kind"].items():
            ofkind = [item for item in slipped if item["kind"] == kind]
            assert (entry["k"], entry["n"]) == (sum(right[item["id"]] for item in ofkind), len(ofkind))
        said = {"right word": 0, "another word": 0, "nothing": 0}
        for item in slipped:
            offer = per_item[item["id"]][arm].get(item["slip"])
            said["nothing" if offer is None else "right word" if offer == item["word"] else "another word"] += 1
        assert kept["said"] == said
        rare = [item for item in items if item["part"] == "clean_rare"]
        assert (kept["clean_rare"]["k"], kept["clean_rare"]["n"]) == (sum(right[item["id"]] for item in rare), len(rare))
        nonsense = [item for item in items if item["part"] == "nonsense"]
        asked = [item for item in nonsense if per_item[item["id"]][arm]]
        assert kept["nonsense"]["by_construction"] == len(nonsense) - len(asked)
        assert (kept["nonsense"]["rate"]["k"], kept["nonsense"]["rate"]["n"]) == (sum(right[item["id"]] for item in asked), len(asked))
        for part in ("clean_offerable", "real_word"):
            ofpart = [item for item in items if item["part"] == part]
            offered = sum(1 for item in ofpart if any(o is not None for o in per_item[item["id"]][arm].values()))
            assert kept[part] == {"n": len(ofpart), "offered": offered}
        # Every interval, by the shared code, from the recounted counts.
        for entry in (kept["slips"], kept["generator"], kept["outside"], kept["clean_rare"], kept["nonsense"]["rate"],
                      *kept["by_kind"].values()):
            same(asdict(stats.rate(entry["k"], entry["n"], unit="cases")), entry, arm)
    # Each arm against the rule: the four counts by this test's counting, the rest by the shared code.
    for arm, kept in final["test"]["against_rule"].items():
        a = [outcomes[arm][item["id"]] for item in slipped]
        b = [outcomes["rule"][item["id"]] for item in slipped]
        assert kept["only_a"] == sum(x and not y for x, y in zip(a, b))
        assert kept["only_b"] == sum(y and not x for x, y in zip(a, b))
        assert kept["both_right"] == sum(x and y for x, y in zip(a, b))
        made = asdict(stats.paired_shared(dict(zip([i["id"] for i in slipped], a)),
                                          dict(zip([i["id"] for i in slipped], b)), unit="cases"))
        same(made, {key: value for key, value in kept.items() if key != "over_words"}, arm)


def test_the_verdicts_follow_from_the_pass_rule(final):
    test, dev = final["test"], final["dev"]["arms"]
    rule_dev = dev["rule"]["k"]
    for comparison, verdict in test["verdicts"].items():
        assert verdict["verdicts"] == [test["against_rule"][arm]["verdict"] for arm in verdict["arms"]]
        assert verdict["development_margins"] == [dev[arm]["k"] - rule_dev for arm in verdict["arms"]]
        verdicts, margins = verdict["verdicts"], verdict["development_margins"]
        expected = ("better" if all(v == "a-more" for v in verdicts) and all(m > 0 for m in margins)
                    else "worse" if all(v == "b-more" for v in verdicts) and all(m < 0 for m in margins)
                    else "not shown")
        assert verdict["conclusion"] == expected
    assert [key for key, verdict in test["verdicts"].items() if verdict["primary"]] == list(scoring.PRIMARY)


def test_the_page_record_is_the_reduction_and_holds_no_item(final, items):
    """The reduction works out the development intervals on the 441 again (Wilson: a square root and a few
    operations on numbers below 1000, well inside the bound above), so floats are compared within it."""
    reduced = record.reduce(final)
    if os.environ.get("MODELLAB_WRITE_NARROW_RECORDED") == "1":
        RECORDED.write_text(json.dumps(reduced, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    same(json.loads(json.dumps(reduced)), json.loads(RECORDED.read_text(encoding="utf-8")), "narrowRecorded")
    assert reduced["dev"]["arms"]["rule"]["n"] == reduced["amendment"]["development_cases"]["after"]
    text = RECORDED.read_text(encoding="utf-8")
    assert "per_item" not in text
    for item in items:
        if item["part"] == "slip":
            assert f'"{item["slip"]}"' not in text, item["id"]
        if len(item["query"]) > 8:
            assert item["query"] not in text, item["id"]
