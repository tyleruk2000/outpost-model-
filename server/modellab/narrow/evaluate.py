"""Scores of the narrow-model lesson: every arm on the same cases, with intervals from the shared module only.

Every interval and paired comparison comes from `modellab.evaluation.stats` (Wilson for a
rate, Bonett and Price with McNemar's exact p for a paired difference, the case bootstrap
as a picture); nothing here computes one.

**An answer** (`answers`): each word of the query that triggers is given to the arm
(`propose(typed)`, a word or None) and its offer is put in its place. A slip query is
right when the corrected query equals the intended one (the slip replaced by its word); a
clean query with a word held by one passage, and a nonsense string, are right when
nothing is offered (a nonsense string in which nothing triggers is right by construction
and counted apart); clean queries with every word offerable and real words typed for
another are shown, not scored: nothing triggers in them, so every arm offers nothing.

**Over words** (`by_word`): the 260 slip cases are 130 words twice, so the case bootstrap
is given one entry per word with its two outcomes, which resamples words (`stats.bootstrap_rate`,
`stats.paired_bootstrap`). It is shown beside the verdict and never changes it.

**The pass rule** (`conclusion`, written in the design before any run): an arm is "better
than the rule" only if `stats.paired`'s verdict on the slip cases is `a-more` for each of
seeds 0, 1 and 2 (once for the counted model, which has no seed), and it was right more
often than the rule on the development cases at each; "worse" is the mirror (`b-more` at
each seed and right less often on development at each); anything
else is "not shown to be better".

**The authored test is scored only through `authored_for_scoring`**, which refuses while
no frozen configuration (`frozen.json`) exists, and when the file's SHA-256 is not the one
the frozen configuration names.
"""

import json
from dataclasses import asdict
from pathlib import Path

from modellab.errors import LabError
from modellab.evaluation import stats

from . import authored, slips
from .words import WordList, split

HERE = Path(__file__).parent
FROZEN_FILE = HERE / "frozen.json"
CONCLUSIONS = {
    "better": "{arm} was better than the rule on this test, by the rule written before the read.",
    "worse": "{arm} was worse than the rule on this test, by the rule written before the read.",
    "not shown": "{arm} was not shown to be better than the rule on this test.",
}
SAID = ("right word", "another word", "nothing")


def frozen() -> dict | None:
    """The frozen configuration committed before the authored test was read, or None when there is none yet."""
    try:
        return json.loads(FROZEN_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def not_frozen() -> LabError:
    return LabError("narrow_not_frozen", "The authored test is not scored yet: no settings have been frozen for it.",
                    "The lesson freezes its settings on the development words first; this is a fault if you see it "
                    "in a released lab.", 409)


def authored_for_scoring() -> list[dict]:
    """The authored items and the 30 nonsense strings, for scoring, only once the settings are frozen."""
    configuration = frozen()
    if configuration is None:
        raise not_frozen()
    if configuration.get("authored_sha256") != authored.file_sha256():
        raise LabError("narrow_authored_changed", "The authored test's file is not the one the frozen settings name "
                       "(its SHA-256 differs), so it is not scored.", "Put the committed authored_test.json back.",
                       409)
    return [*authored.load()["items"], *authored.nonsense()]


def intended(item: dict) -> str:
    """The query as it was meant, as single-spaced words."""
    typed = split(item["query"])
    if item["part"] == "slip":
        typed = [item["word"] if word == item["slip"] else word for word in typed]
    return " ".join(typed)


def answers(items, listed: WordList, propose) -> dict[str, dict]:
    """Each item's offers, corrected query, whether it is right (None when not scored) and what the arm said."""
    found = {}
    for item in items:
        typed = split(item["query"])
        offers = {word: propose(word) for word in dict.fromkeys(typed) if listed.triggers(word)}
        corrected = " ".join(offers.get(word) or word for word in typed)
        part = item["part"]
        said = None
        if part == "slip":
            right = corrected == intended(item)
            offer = offers.get(item["slip"])
            said = "nothing" if offer is None else ("right word" if offer == item["word"] else "another word")
        elif part in ("clean_rare", "nonsense"):
            right = all(offer is None for offer in offers.values())
        else:
            right = None
        found[item["id"]] = {"offers": offers, "corrected": corrected, "right": right, "said": said,
                             "by_construction": part == "nonsense" and not offers}
    return found


def _rate(k: int, n: int) -> dict:
    return asdict(stats.rate(k, n, unit="cases"))


def _part(items, part: str) -> list[dict]:
    return [item for item in items if item["part"] == part]


def by_word(items, found: dict) -> list[list[bool]]:
    """The slip cases' outcomes grouped by intended word, in the order each word first appears."""
    grouped: dict[str, list[bool]] = {}
    for item in _part(items, "slip"):
        grouped.setdefault(item["word"], []).append(bool(found[item["id"]]["right"]))
    return list(grouped.values())


def score(items, found: dict) -> dict:
    """Every figure of one arm on one set of items."""
    slipped = _part(items, "slip")
    right = {item["id"]: bool(found[item["id"]]["right"]) for item in slipped}
    kinds = sorted({item["kind"] for item in slipped})
    nonsense = _part(items, "nonsense")
    triggered = [item for item in nonsense if not found[item["id"]]["by_construction"]]
    over = stats.bootstrap_rate(by_word(items, found))
    shown = lambda part: {"n": len(_part(items, part)),  # noqa: E731
                          "offered": sum(1 for item in _part(items, part)
                                         if any(o is not None for o in found[item["id"]]["offers"].values()))}
    said = {name: 0 for name in SAID}
    for item in slipped:
        said[found[item["id"]]["said"]] += 1
    generator = [item for item in slipped if item["kind"] != "outside"]
    outside = [item for item in slipped if item["kind"] == "outside"]
    return {
        "slips": _rate(sum(right.values()), len(slipped)),
        "generator": _rate(sum(right[item["id"]] for item in generator), len(generator)),
        "outside": _rate(sum(right[item["id"]] for item in outside), len(outside)),
        "by_kind": {kind: _rate(sum(right[item["id"]] for item in slipped if item["kind"] == kind),
                                sum(1 for item in slipped if item["kind"] == kind)) for kind in kinds},
        "said": said,
        "over_words": list(over) if over is not None else None,
        "clean_rare": _rate(sum(1 for item in _part(items, "clean_rare") if found[item["id"]]["right"]),
                            len(_part(items, "clean_rare"))),
        "nonsense": {"rate": _rate(sum(1 for item in triggered if found[item["id"]]["right"]), len(triggered)),
                     "triggered": len(triggered), "by_construction": len(nonsense) - len(triggered)},
        "clean_offerable": shown("clean_offerable"),
        "real_word": shown("real_word"),
    }


def outcomes(items, found: dict) -> dict[str, bool]:
    """The slip cases' outcomes by id."""
    return {item["id"]: bool(found[item["id"]]["right"]) for item in _part(items, "slip")}


def paired(items, a: dict, b: dict) -> dict:
    """a minus b on the slip cases, matched by id, with the bootstrap over words beside it (a picture)."""
    compared = asdict(stats.paired_shared(outcomes(items, a), outcomes(items, b), unit="cases"))
    over = stats.paired_bootstrap(by_word(items, a), by_word(items, b))
    compared["over_words"] = list(over) if over is not None else None
    return compared


def conclusion(verdicts: list[dict], development_margins: list[int]) -> str:
    """The design's pass rule over each seed's paired verdict and its development right answers minus the rule's."""
    if not verdicts or len(verdicts) != len(development_margins):
        return "not shown"
    if all(v["verdict"] == "a-more" for v in verdicts) and all(margin > 0 for margin in development_margins):
        return "better"
    if all(v["verdict"] == "b-more" for v in verdicts) and all(margin < 0 for margin in development_margins):
        return "worse"
    return "not shown"


def development(cases, propose) -> dict:
    """One arm on the development cases: right when its offer is the word the slip was made from."""
    offers = {case.id: propose(case.slip) for case in cases}
    right = {case.id: offers[case.id] == case.word for case in cases}
    return {"rate": _rate(sum(right.values()), len(cases)), "outcomes": right, "offers": offers}


def by_kind(cases, outcomes: dict) -> dict:
    """Development cases right by kind of slip: `{kind: {k, n}}` for each of the generator's kinds."""
    found = {}
    for kind in slips.KINDS:
        mine = [case for case in cases if case.kind == kind]
        found[kind] = {"k": sum(outcomes[case.id] for case in mine), "n": len(mine)}
    return found
