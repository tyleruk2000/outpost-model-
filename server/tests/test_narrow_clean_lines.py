"""The training lines leave out every word of a held-out query (lab-jr5, the owner's decision of 29 December 2026).

Found after the one read (counted by code, never printed): the frozen new-words lines held 7
lines whose typed word is one of 5 authored slips and 1 whose typed word is a word of a scored
nonsense string; the known-words lines held 2 lines whose typed word is a word of a scored
nonsense string. The cause, in the code as it was: `training_lines` applied the protect step to
the known-words split only, and the protect step's set (`authored.protected_slips` and the
development slips) never held the nonsense strings' words.

Now both splits leave out every line other than `word>word.` whose typed word equals a word of a
query the read scores (`authored.held_out_words`), and a nothing string is never one. The lines
the recorded runs were trained on are still made, with `withheld=()`, so a run trained before
this keeps its own lines (`NarrowLab.lines_of`). Every assertion compares counts, hashes or ids,
so a failure never prints an authored string.
"""

import hashlib

import pytest

from modellab.narrow import authored, evaluate, examples, jobs, store, words
from modellab.narrow.words import split


@pytest.fixture(scope="module")
def made():
    listed = words.sample()
    chosen = examples.split(listed)
    lab = jobs.NarrowLab.__new__(jobs.NarrowLab)  # no data folder: only the lines are made
    lab._cache = {}
    return listed, chosen, lab


def _sha(lines) -> str:
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _paired(lines, words_):
    """How many lines pair a word of `words_` typed with another answer (a slip line or a nothing line)."""
    return sum(1 for text in lines if (lambda typed, answer: typed in words_ and typed != answer)(*examples.parse(text)))


def test_no_training_line_of_either_split_pairs_a_held_out_word_with_an_answer(made):
    _, _, lab = made
    held_out = authored.held_out_words()
    assert held_out  # the authored file is committed
    for name in examples.SPLITS:
        paired = _paired(lab.lines(name).lines, held_out)  # a count first, so a failure prints no word
        assert paired == 0, name


def test_the_lines_before_29_december_are_the_frozen_ones_and_held_the_overlaps(made):
    listed, chosen, lab = made
    frozen = evaluate.frozen()
    slips = set(authored.protected_slips())
    nonsense = {word for item in authored.nonsense() for word in split(item["query"])}
    found = {}
    for name in examples.SPLITS:
        before = lab.lines(name, before=True)
        before_n, before_sha = len(before.lines), before.sha256()  # these lines hold the overlaps: never printed
        assert {"n": before_n, "sha256": before_sha} == frozen["lines"][name]
        found[name] = (_paired(before.lines, slips), len({examples.parse(t)[0] for t in before.lines
                                                           if examples.parse(t)[0] in slips}),
                       _paired(before.lines, nonsense - slips))
    # Counted on 29 December 2026: (lines with an authored slip typed, distinct slips, lines with a nonsense word).
    assert found == {"new": (7, 5, 1), "known": (0, 0, 2)}
    # Each of those new-words lines answered its slip with a training word: never the word an authored item with that
    # slip expects (the page says so). Counted only.
    expected = {}
    for item in authored.load()["items"]:
        if item.get("part") == "slip":
            expected.setdefault(item["slip"], set()).add(item["word"])
    pairs = [examples.parse(t) for t in lab.lines("new", before=True).lines]
    leaked = [(typed, answer) for typed, answer in pairs if typed in slips and typed != answer]
    leaked_n, expected_n = len(leaked), sum(answer in expected[typed] for typed, answer in leaked)
    assert (leaked_n, expected_n) == (7, 0)
    assert sum(answer in chosen.test for _, answer in leaked) == 0
    # The lines with a nonsense string's word typed each answered it with a word, where the read expects nothing.
    for name in examples.SPLITS:
        found_pairs = [examples.parse(t) for t in lab.lines(name, before=True).lines]
        assert sum(1 for typed, answer in found_pairs if typed in nonsense - slips and typed != answer and not answer) == 0


def test_the_clean_lines_are_the_old_ones_less_the_lines_left_out_and_their_nothing_lines(made):
    _, _, lab = made
    held_out = authored.held_out_words()
    for name in examples.SPLITS:
        before, now = lab.lines(name, before=True), lab.lines(name)
        out = [t for t in before.lines if examples.parse(t)[0] in held_out and examples.parse(t)[1] != examples.parse(t)[0]]
        kept = [t for t, kind in zip(before.lines, before.kinds) if kind != "nothing" and t not in set(out)]
        mine = [t for t, kind in zip(now.lines, now.kinds) if kind != "nothing"]
        # Compared by count and hash only, worked out first, so a failure prints no line.
        mine_n, mine_sha, kept_n, kept_sha = len(mine), _sha(mine), len(kept), _sha(kept)
        assert (mine_n, mine_sha) == (kept_n, kept_sha), name
        out_n, out_words = len(out), len({examples.parse(t)[0] for t in out})
        assert now.withheld == {"lines": out_n, "words": out_words}, name
        assert now.kinds.count("nothing") == now.kinds.count("drop"), name
        assert sum(examples.parse(t)[0] in held_out for t, kind in zip(now.lines, now.kinds) if kind == "nothing") == 0


def test_the_counted_completer_learns_the_same_words_from_the_clean_lines(made):
    """The completer counts the lines' answers; every answer of a line left out is a trained word with its own
    `word>word.` line, so the completer is the same."""
    _, _, lab = made
    for name in examples.SPLITS:
        answers = [{examples.parse(t)[1] for t in lab.lines(name, before=flag).lines} - {""} for flag in (True, False)]
        # By count and hash: the answers include words of the test's queries, which a failure must not print.
        found = [(len(found_), _sha(sorted(found_))) for found_ in answers]
        assert found[0] == found[1], name


def test_a_run_trained_on_the_old_lines_is_scored_with_its_own_lines(tmp_path):
    """A person's run trained before 29 December 2026 names the old lines' SHA-256: its counted arms and completer
    are made from those, so it shows its own counts; a run trained now names the clean lines."""
    lab = jobs.NarrowLab(tmp_path)
    old = {name: lab.lines(name, before=True) for name in examples.SPLITS}
    now = {name: lab.lines(name) for name in examples.SPLITS}
    record = {"v": store.VERSION, "id": store.new_id(), "splits": list(examples.SPLITS),
              "lines": {name: {"n": len(old[name].lines), "sha256": old[name].sha256()} for name in examples.SPLITS}}
    # Hashes worked out first, so a failure prints no line.
    found = {name: lab.lines_of(record, name).sha256() for name in examples.SPLITS}
    assert found == {name: old[name].sha256() for name in examples.SPLITS}
    assert lab.lines_from(record) == "before"
    record["lines"] = {name: {"n": len(now[name].lines), "sha256": now[name].sha256()} for name in examples.SPLITS}
    found = {name: lab.lines_of(record, name).sha256() for name in examples.SPLITS}
    assert found == {name: now[name].sha256() for name in examples.SPLITS}
    assert lab.lines_from(record) == "now"
    unnamed = lab.lines_of({"splits": ["new"]}, "new").sha256()  # a record naming no lines
    assert unnamed == now["new"].sha256() and lab.lines_from({"splits": ["new"]}) is None
