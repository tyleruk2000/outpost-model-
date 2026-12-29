"""The narrow-model guide's figures (lab-6t3, phase 6), tied to the committed records.

`docs/concepts/narrow-models.md` leads with the one read of 28 December 2026 and reports the
reference arm's one measurement of 29 December 2026 on the development slips. Every number in
its prose (code blocks and code spans left out) must be one the two records hold, worked out
from them as the guide works it out, or a constant of the lab's code; its tables' rows and the
sentences that carry the result are rebuilt here from the records, so an edit to either that
makes them disagree fails. The reference arm's figures must be said to be from the development
slips and not comparable with the one read, and no sentence before "Common misunderstandings"
may call the counted corrector as good as the rule or any arm better than it.
"""

import json
import re
from pathlib import Path

from modellab.narrow import examples, reference, rule, words
from modellab.narrow.words import sample

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "concepts" / "narrow-models.md"
NARROW = REPO / "web" / "src" / "features" / "narrow"
NAMES = {"rule": "The rule", "counted-new": "Counted corrector, new words", "counted-known": "Counted corrector, known words",
         **{f"{mode}-{split}-{seed}": f"GPT {'held to the list' if mode == 'held' else 'free'}, {split} words, seed {seed}"
            for mode in ("held", "free") for split in ("new", "known") for seed in (0, 1, 2)}}
SHOWN = ["rule", "counted-new", "counted-known", "held-new-0", "held-new-1", "held-new-2", "held-known-0", "held-known-1",
         "held-known-2", "free-new-0", "free-known-1"]


def _read() -> dict:
    return json.loads((NARROW / "narrowRecorded.json").read_text(encoding="utf-8"))


def _reference() -> dict:
    return json.loads((NARROW / "narrowReference.json").read_text(encoding="utf-8"))


def _prose(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    return re.sub(r"\]\([^)]*\)", "]", text)


def _flat() -> str:
    return " ".join(GUIDE.read_text(encoding="utf-8").split())


def _forms(value) -> set[str]:
    found: set[str] = set()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return found
    if isinstance(value, int) or float(value).is_integer():
        found |= {str(abs(int(value))), f"{abs(int(value)):,}"}
    for places in (0, 1, 2, 3):
        rounded = round(abs(float(value)), places)
        found |= {f"{rounded:.{places}f}", f"{rounded:,.{places}f}"}
    return found


def _walk(value, out: set[str]) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _walk(item, out)
    elif isinstance(value, list):
        for item in value:
            _walk(item, out)
    else:
        out |= _forms(value)


def _allowed() -> set[str]:
    read, ref = _read(), _reference()
    allowed: set[str] = set()
    _walk(read, allowed)
    _walk(ref, allowed)
    listed = sample()
    chosen = examples.split(listed)
    items = sum(read["authored"]["parts"].values())
    for value in (len(listed.counts), len(listed.offerable), len(listed.rare), listed.passages,
                  len(chosen.test), len(chosen.dev), len(chosen.train), items,
                  read["looks_after"]["cases"] - items,  # distinct completion beginnings in the ledger
                  words.MIN_PASSAGES, words.MIN_LETTERS, rule.LIMIT, rule.SHORT, rule.SHORT_LIMIT, reference.WARM_UP,
                  reference.OUTPOST_WAIT_MS, len(reference.MODELS),
                  3, 10, 95):  # a beam of 3 and "within 3 edits"; 10 items fixed or replaced; a 95% interval
        allowed |= _forms(value)
    allowed |= {"25", "28", "29", "2026"}  # the dates of the record, the read and the measurement
    return allowed


def test_every_number_in_the_guide_is_in_the_records_or_the_code():
    text = _prose(GUIDE.read_text(encoding="utf-8")).replace("SHA-256", "SHA")
    text = re.sub(r"tiny-\d+(?:-batch-\d+)?", " ", text)  # the candidates' names
    numbers = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)
    stray = sorted({number.rstrip(",") for number in numbers} - _allowed())
    assert stray == [], stray


def _signed(value: float) -> str:
    return f"{value:+.3f}".replace("-", "−")


def _minus(value: float) -> str:
    return f"{value:.3f}".replace("-", "−")


def test_the_read_table_is_the_records_rows():
    text = GUIDE.read_text(encoding="utf-8")
    read = _read()
    for arm in SHOWN:
        rate = read["scores"][arm]["slips"]
        cells = f"| {NAMES[arm]} | {rate['k']} | {rate['low']:.3f} to {rate['high']:.3f} |"
        if arm == "rule":
            row = cells + " | |"
        else:
            paired = read["against_rule"][arm]
            row = cells + f" {_signed(paired['difference'])} | {_minus(paired['low'])} to {_minus(paired['high'])} |"
        assert row in text, row


def test_the_lead_and_the_verdicts_are_rebuilt_from_the_read():
    text = _flat()
    read = _read()
    right = {arm: score["slips"]["k"] for arm, score in read["scores"].items()}
    held = [right[f"held-new-{seed}"] for seed in read["seeds"]]
    assert text.index("## What was measured on 28 December 2026") < text.index("## How the examples are made")
    counted = read["against_rule"]["counted-new"]
    assert read["verdicts"]["counted-new"]["conclusion"] == "not shown" and counted["verdict"] == "cannot-tell"
    assert read["verdicts"]["held-new"]["conclusion"] == "worse"
    sentences = [
        (f"Of {read['frozen']['ceiling']['slips']} slips written by hand for the test, the rule was right on "
         f"{right['rule']}, a counted corrector on {right['counted-new']}, which could not be told apart from the rule, "
         f"and the lab's Tiny GPT, held to the library's words, on {held[0]}, {held[1]} and {held[2]} (three seeds): "
         "the rule was right more often at every seed."),
        (f"The counted corrector was right on {counted['only_a']} slips the rule got wrong and wrong on "
         f"{counted['only_b']} the rule got right; McNemar's exact p was {counted['p_exact']:.2f}."),
        "the counted corrector was **not shown to be better** than the rule. That is not the same as doing equally well.",
        "so it was **worse** than the rule on this test.",
        f"{counted['only_a']} slips against {counted['only_b']} cannot tell the two apart.",
        (f"On those {read['scores']['rule']['outside']['n']} the rule and the counted corrector were each right on "
         f"{read['scores']['rule']['outside']['k']}."),
        (f"the GPT held to the list got {read['right_beyond_limit']['held-new-0']} right at each new-words seed and "
         f"{min(read['right_beyond_limit'][f'held-known-{s}'] for s in read['seeds'])} to "
         f"{max(read['right_beyond_limit'][f'held-known-{s}'] for s in read['seeds'])} at the known-words seeds"),
        (f"Of the {read['frozen']['ceiling']['slips']} slips, {read['frozen']['ceiling']['beyond_limit']} lie beyond the "
         f"rule's limit, and on {read['frozen']['ceiling']['another_as_near']} another offerable word"),
        (f"with a load average of {read['conditions']['load_start']['load_1m']:.2f} when it started and "
         f"{read['conditions']['load_end']['load_1m']:.2f} when it ended"),
    ]
    assert len({read["right_beyond_limit"][f"held-new-{s}"] for s in read["seeds"]}) == 1
    assert read["scores"]["counted-new"]["outside"]["k"] == read["scores"]["rule"]["outside"]["k"]
    for sentence in sentences:
        assert sentence in text, sentence


def test_development_completion_and_costs_are_rebuilt_from_the_read():
    text = _flat()
    read = _read()
    medians = read["frozen"]["development_medians"]
    amendment = read["amendment"]
    cases = amendment["development_cases"]
    assert {seed["dev_n"] for seeds in read["development"].values() for seed in seeds} == {cases["before"]}
    assert (f"tiny-2000 (median {medians['tiny-2000']} of {cases['before']}), ahead of tiny-4000 "
            f"({medians['tiny-4000']}), tiny-8000 ({medians['tiny-8000']}) and tiny-8000 with batches of 64 lines "
            f"({medians['tiny-8000-batch-64']})") in text
    # The amendment of 29 December 2026, said once, and the development figures on the cases that remain.
    removed = cases["before"] - cases["after"]
    inside = cases["inside"]
    assert sum(inside.values()) == removed
    assert (f"On 29 December 2026, after the read, {removed} development slips were found to be the same strings as "
            f"words in queries the test scored ({inside['authored slips']} authored slips and a word of "
            f"{inside['nonsense strings']} nonsense string), and they were removed, leaving {cases['after']}; no "
            "result changed direction.") in text
    assert text.count("no result changed direction") == 1
    dev = read["dev"]["arms"]
    assert {rate["n"] for rate in dev.values()} == {cases["after"]}
    choice, clause = amendment["choice"], amendment["pass_rule_development"]
    assert choice["unchanged"] and clause["unchanged"]
    assert (f"tiny-2000's median is still {choice['median_after']['tiny-2000']}, and each other setting's is at most "
            "its figure above, so the choice stands") in text
    assert choice["at_most_after"] == {name: value for name, value in medians.items() if name != "tiny-2000"}
    held = [dev[f"held-new-{seed}"]["k"] for seed in read["seeds"]]
    assert all(k < dev["rule"]["k"] for k in held)
    assert (f"On the {cases['after']} the rule was right on {dev['rule']['k']} and the counted corrector (new words) "
            f"on {dev['counted-new']['k']}; the GPT held to the list (new words) on {held[0]}, {held[1]} and {held[2]}, "
            "fewer than the rule at every seed") in text
    assert f"so {cases['after']} slips are counted" in text
    completion = read["completion"]
    rule_c, counted_c = completion["arms"]["rule"], completion["arms"]["counted-new"]
    assert f"{completion['cases']} beginnings of {completion['words']} words" in text
    assert (f"put the word first on {rule_c['at_1']['k']} and among the first three on {rule_c['at_3']['k']}; a counted "
            f"three-letter model on {counted_c['at_1']['k']} and {counted_c['at_3']['k']}") in text
    arms = read["timing"]["arms"]
    assert (f"the rule a median of {arms['rule']['median_ms']:.2f} ms, the counted corrector "
            f"{arms['counted']['median_ms']:.2f} ms, the GPT held to the list {arms['held']['median_ms']:.2f} ms and free "
            f"{arms['free']['median_ms']:.2f} ms") in text
    seconds = [seed["seconds"] for seed in read["trained"].values()]
    seed = read["trained"]["new-0"]
    assert (f"Each Tiny GPT has {seed['parameters']:,} parameters, {seed['weight_bytes']:,} bytes as 32-bit numbers. "
            f"Training the six models of the read took {min(seconds):.2f} to {max(seconds):.2f} s each") in text
    assert f"and {read['measured']['training_wall_seconds']} s in all" in text
    assert f"peaked at {read['measured']['peak_memory_bytes_end']:,} bytes of memory" in text
    assert (f"This gave {read['lines']['new']['n']:,} training lines for the new-words split and "
            f"{read['lines']['known']['n']:,} for the known-words split.") in text


def test_the_caveat_and_the_retraining_are_rebuilt_from_the_record():
    """lab-jr5: the caveat on the read, said once, and the development recount on clean lines, from
    `narrowRecorded.json`'s `retrained` (reduced from `fixtures/narrow/retrained.json`)."""
    text, raw = _flat(), GUIDE.read_text(encoding="utf-8")
    read = _read()
    retrained = read["retrained"]
    fresh, known = retrained["removed"]["new"], retrained["removed"]["known"]
    arms = retrained["arms"]
    held = [arms[f"held-new-{seed}"] for seed in read["seeds"]]
    rule = arms["rule"]["after"]
    assert all(pair["after"]["k"] < rule["k"] for pair in held)
    caveat = (f"Found after the read, on 29 December 2026: {fresh['authored_slips']['words']} of the "
              f"{read['frozen']['ceiling']['slips']} authored slips were also typed words in the new-words training lines "
              f"({fresh['authored_slips']['lines']} lines, each answered with a training word, never the word the test "
              f"expects), and in {fresh['nonsense_words']['lines']} line of the new-words lines and "
              f"{known['nonsense_words']['lines']} lines of the known-words lines the typed word was a word of a nonsense "
              "string the test scores, answered with a word. The rule uses no training lines. The read cannot be "
              "repeated, so its counts stand as recorded; which way those lines moved any count on the test was not "
              f"measured. Trained again without them and counted on the {rule['n']} development slips, the GPT held to "
              f"the list (new words) was right on {held[0]['after']['k']}, {held[1]['after']['k']} and "
              f"{held[2]['after']['k']} ({held[0]['before']['k']}, {held[1]['before']['k']} and {held[2]['before']['k']} "
              f"before), still fewer than the rule's {rule['k']} at every seed")
    assert caveat in text
    assert text.count("Found after the read") == 1
    assert not re.search(r"did not matter|made no difference", text)
    for arm, name in NAMES.items():
        pair = arms[arm]
        assert f"| {name} | {pair['before']['k']} | {pair['after']['k']} |" in raw, arm
    assert "| Arm | Recorded run | Trained again |" in raw and f"right of {rule['n']}." in text
    assert (f"{fresh['lines']} of the new-words lines ({fresh['authored_slips']['lines']} whose typed word is one of "
            f"{fresh['authored_slips']['words']} authored slips, {fresh['nonsense_words']['lines']} whose typed word is a "
            f"word of a nonsense string) and {known['lines']} of the known-words lines") in text
    dropped = sum(entry["nothing_lines"]["before"] - entry["nothing_lines"]["now"] for entry in (fresh, known))
    assert f"with {dropped} lines answered with nothing fewer" in text
    assert (f"{fresh['now']['n']:,} lines for new words and {known['now']['n']:,} for known words") in text
    assert all((m["before"] > 0) == (m["after"] > 0) for m in retrained["margins"].values())
    assert arms["counted-new"]["before"]["k"] == arms["counted-new"]["after"]["k"]
    assert arms["counted-known"]["before"]["k"] == arms["counted-known"]["after"]["k"]
    spread = max(p["before"]["k"] for p in held) - min(p["before"]["k"] for p in held)
    assert f"three new-words seeds already differed by {spread}." in text
    seconds = [seed["seconds"] for seed in retrained["trained"].values()]
    measured = retrained["measured"]
    assert (f"Training the six models took {measured['training_wall_seconds']} s in all, {min(seconds):.2f} to "
            f"{max(seconds):.2f} s each, on {retrained['threads']} threads, with a load average of "
            f"{measured['load_start']['load_1m']:.2f} when it started and {measured['load_end']['load_1m']:.2f} when it "
            f"ended, on {measured['load_end']['cores']} cores.") in text


def test_the_reference_arm_is_said_to_be_from_development_slips_and_rebuilt_from_its_record():
    text = _flat()
    ref = _reference()
    assert ("**These figures are from the development slips, not the authored test, and are not comparable with the "
            "one read above.**") in text
    assert "it never enters the pass rule" in text
    raw = GUIDE.read_text(encoding="utf-8")
    for model, entry in ref["models"].items():
        summary = entry["summary"]
        paired = summary["against_rule"]
        assert paired["verdict"] == "b-more"
        row = (f"| `{model}` | {summary['rate']['k']} | {summary['rate']['low']:.3f} to {summary['rate']['high']:.3f} | "
               f"{summary['rule']['k']} | {_signed(paired['difference'])} | {summary['wall_ms']['median']:.0f} ms | "
               f"{summary['within_wait']} of {summary['n']} |")
        assert row in raw, row
    small, large = ref["models"]["qwen3:0.6b"], ref["models"]["qwen3:1.7b"]
    assert f"| Model | Right of {small['summary']['n']} |" in raw
    assert (f"{small['summary']['unchanged']} of the replies of `qwen3:0.6b` and {large['summary']['unchanged']} of "
            "`qwen3:1.7b`") in text
    assert (f"with the load average {small['conditions']['load_start']['load_1m']:.2f} to "
            f"{small['conditions']['load_end']['load_1m']:.2f} for the first model and "
            f"{large['conditions']['load_start']['load_1m']:.2f} to {large['conditions']['load_end']['load_1m']:.2f} "
            "for the second") in text
    assert (f"Ollama counted a median of {small['summary']['ollama_ms']['median']:.1f} ms and "
            f"{large['summary']['ollama_ms']['median']:.1f} ms of its own") in text
    assert f"so {small['summary']['n']} slips are counted" in text
    assert "Measured once, on 29 December 2026" in text
    # The verdict with its counts, and the busy machine named beside the larger model's count within the wait.
    a, b = small["summary"]["against_rule"], large["summary"]["against_rule"]
    assert (f"On these slips the rule was right more often than each model: the rule alone was right on {a['only_b']} "
            f"slips and `qwen3:0.6b` alone on {a['only_a']}; against `qwen3:1.7b`, {b['only_b']} and {b['only_a']}.") in text
    end = large["conditions"]["load_end"]
    assert end["load_1m"] > end["cores"]
    assert (f"The load average rose to {end['load_1m']:.2f} on {end['cores']} cores while `qwen3:1.7b` ran, so its "
            f"times, and its {large['summary']['within_wait']} within {reference.OUTPOST_WAIT_MS} ms, are a busy "
            "computer's") in text


def test_no_sentence_says_more_than_was_shown():
    text = _flat()
    body = text[:text.index("## Common misunderstandings")].lower()
    for claim in (r"counted corrector (was|is) (as good|the same|equal)", r"significant", r"(beat|better than) the rule[,.]",
                  r"outpost (uses|will use|should use)"):
        assert not re.search(claim, body), claim


def test_every_place_that_gives_the_reads_counts_gives_the_caveat_with_them():
    """lab-jr5 review: wherever the read's GPT range is given, the same text says that some of the test's slips were
    found in the training lines after the read and that the read cannot be repeated."""
    places = [REPO / "README.md", REPO / "docs" / "CURRENT-STATE.md", GUIDE, REPO / "docs" / "engineering-patterns.md",
              REPO / "web" / "src" / "features" / "map" / "patterns.ts"]
    found = {}
    for place in places:
        text = re.sub(r"\s+", " ", place.read_text(encoding="utf-8"))
        for at in [match.start() for match in re.finditer("145 to 158|158, 156 and 145", text)]:
            near = text[at:at + 1200]
            found.setdefault(place.name, []).append("cannot be repeated" in near and "after the read" in near.lower())
    assert set(found) == {place.name for place in places}
    assert {name: all(flags) for name, flags in found.items()} == {name: True for name in found}
