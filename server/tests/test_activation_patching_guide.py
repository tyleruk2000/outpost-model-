"""The activation patching guide's figures (lab-asr.5), tied to the committed record and the code.

`docs/concepts/activation-patching.md` leads with what the lab's own runs showed, from
`web/src/features/interventions/interventionsEvidence.json` (made by
`test_interventions_evidence.py` through the lab's routes). Every number in its prose (code
blocks and code spans left out) must be one the record holds, worked out from it as the guide
works it out, or a constant of the lesson's code; and the sentences that carry the lead are
rebuilt here from the record, so a figure changed in the guide, or in the record, fails. No
sentence may name a mechanism or say a probe shows what the model uses.
"""

import json
import math
import re
from pathlib import Path

from modellab.interventions import copying, job, jobs, pairs, suggest

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "concepts" / "activation-patching.md"
EVIDENCE = REPO / "web" / "src" / "features" / "interventions" / "interventionsEvidence.json"
SENTENCES = REPO / "web" / "src" / "features" / "interventions" / "sentences.ts"
WORDS = REPO / "web" / "src" / "features" / "interventions" / "copyingWords.ts"
FORM = {"fixed": "Fixed form", "varying": "Varying form"}


def _record() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _web_constant(path: Path, name: str) -> float:
    found = re.search(rf"export const {name} = ([0-9.]+);", path.read_text(encoding="utf-8"))
    assert found, name
    return float(found.group(1))


MATTERS = _web_constant(SENTENCES, "MATTERS")
READS = _web_constant(WORDS, "READS")


def _printed(value: float) -> float:
    return round(value, 3)


def _three(value: float) -> str:
    return f"{value:.3f}".replace("-", "−")


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def moved_inside(mean: list[list[float]]) -> tuple[int, int, int] | None:
    """`copyingWords.movedInside`: the first block where the row before and the row after each
    reach MATTERS (printed) at exactly one position, and at different positions."""
    def only(row):
        found = [c for c, value in enumerate(row) if _printed(value) >= MATTERS]
        return found[0] if len(found) == 1 else None

    for k in range(1, len(mean)):
        p, q = only(mean[k - 1]), only(mean[k])
        if p is not None and q is not None and p != q:
            return k - 1, p, q
    return None


def _seeds(seeds: list[int]) -> str:
    return f"{'seed' if len(seeds) == 1 else 'seeds'} {_join([str(seed) for seed in seeds])}"


def form_sentence(entries: list[dict], form: str) -> str:
    """`recordedRuns.formSentence`, the sentence the page and the guide give for one form."""
    these = [entry for entry in entries if entry["form"] == form]
    name = FORM[form]
    seeds = [entry["seed"] for entry in these]
    averaged = [entry for entry in these if entry["average"]["resid"]["mean"] is not None]
    if not averaged:
        return f"{name}, {_seeds(seeds)}: no seed had {these[0]['average']['min_usable']} usable written pairs, so no average was drawn."
    groups: dict[str, list[int]] = {}
    for entry in averaged:
        move = moved_inside(entry["average"]["resid"]["mean"])
        key = f"from {move[1]} to {move[2]} inside block {move[0]}" if move else ""
        groups.setdefault(key, []).append(entry["seed"])
    moves = [(key, group) for key, group in groups.items() if key]
    first = "the one position where copying the residual stream restores 0.5 or more"
    clauses = [f"in {_seeds(group)} {'it' if index else first} moved {key}" for index, (key, group) in enumerate(moves)]
    if "" in groups:
        clauses.append(f"in {_seeds(groups[''])} no block has one such position before it and a different one after it" if moves else
                       f"in {_seeds(groups[''])} no block has one position where copying the residual stream restores 0.5 or more "
                       "before it and a different one after it")
    not_drawn = [entry["seed"] for entry in these if entry["average"]["resid"]["mean"] is None]
    if not_drawn:
        clauses.append(f"{_seeds(not_drawn)} had too few usable pairs to average")
    usable = _join([str(entry["average"]["usable"]) for entry in these])
    return (f"{name}, {_seeds(seeds)} ({usable} of {these[0]['average']['pairs']} written pairs usable), "
            f"averaged over the usable pairs: {'; '.join(clauses)}.")


def top_head(mean: list[list[float]]) -> tuple[int, int, float]:
    best = (0, 0, -math.inf)
    for layer, row in enumerate(mean):
        for head, value in enumerate(row):
            if value > best[2]:
                best = (layer, head, value)
    return best


def head_sentence(entries: list[dict], form: str) -> str:
    these = [entry for entry in entries if entry["form"] == form and entry["average"]["heads"]["mean"] is not None]
    parts = []
    for entry in these:
        layer, head, value = top_head(entry["average"]["heads"]["mean"])
        parts.append(f"seed {entry['seed']}, block {layer} head {head} ({_three(value)})")
    return (f"In the {FORM[form].lower()}, the head whose output, copied at every position, restores most on "
            f"average: {'; '.join(parts)}.")


def needed_heads(entry: dict) -> list[dict]:
    """On the map of the pair the lab writes: heads whose mean ablation takes away at least half of
    the clean margin (the page's "needed") while copying them restores under 0.05 in size."""
    found = entry["check_pair"].get("map")
    if not found:
        return []
    clean = found["margins"]["clean"]
    out = []
    for ablation in found["ablations"]:
        share = found["heads"]["restored"][ablation["layer"]][ablation["head"]]
        if clean - ablation["mean"] >= clean / 2 and abs(_printed(share)) < job.DOES_NOT_MATTER:
            out.append({**ablation, "share": share, "clean": clean})
    return out


def needed_sentence(entry: dict) -> str | None:
    heads = needed_heads(entry)
    if not heads:
        return None
    head = heads[0]
    return (f"On {FORM[entry['form']].lower()} seed {entry['seed']}'s map of the pair the lab writes, switching off "
            f"block {head['layer']} head {head['head']} by mean ablation takes the clean margin from "
            f"{_three(head['clean'])} to {_three(head['mean'])}, yet copying that head's output from the clean run "
            f"restores {_three(head['share'])}.")


def sample_sentence(sample: dict) -> str:
    passed = sum(pair["usable"] for pair in sample["pairs"])
    offered = sum(pair["suggestion"]["best"] is not None for pair in sample["pairs"])
    return (f"Of the {len(sample['pairs'])} hand-written pairs, {passed} passed every check; the search offered a "
            f"corrupted prompt for {offered} of their {len(sample['pairs'])} clean prompts.")


def _prose(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    return re.sub(r"\]\([^)]*\)", "]", text)


def _forms(value) -> set[str]:
    found: set[str] = set()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return found
    if float(value).is_integer():
        found |= {str(abs(int(value))), f"{abs(int(value)):,}"}
    for places in (1, 2, 3):
        found |= {f"{round(abs(float(value)), places):.{places}f}"}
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
    record = _record()
    allowed: set[str] = set()
    _walk(record, allowed)
    for entry in record["copying"]:
        allowed |= _forms(entry["training"]["seconds"] / 60)
    allowed |= _forms(record["sample"]["training"]["seconds"] / 60)
    allowed |= _forms(len(record["sample"]["pairs"]))
    for value in (pairs.TOLD_APART, pairs.MIN_POSITIONS, pairs.MAX_POSITIONS, pairs.MANY_CHANGES, job.DIFFERS,
                  job.DOES_NOT_MATTER, MATTERS, READS, job.MAX_PATCHED_RUNS, jobs.DEADLINE_SECONDS,
                  jobs.AVERAGE_DEADLINE_SECONDS, copying.AVERAGE_PAIRS, job.MIN_USABLE_PAIRS, copying.PROBE_TRAIN,
                  copying.PROBE_TEST, copying.LINES, copying.FIXED_LETTERS, *copying.VARYING_LETTERS,
                  copying.PROMPT_LENGTH, copying.CHANGED, copying.COPIED, copying.PAIR_LETTERS,
                  *(s["steps"] for s in copying.SUGGESTED.values()), *(s["learning_rate"] for s in copying.SUGGESTED.values()),
                  suggest.CANDIDATES, len(copying.LETTERS), copying.CHANGED_LETTER + 1):
        allowed |= _forms(value)
    allowed |= {f"{math.e:.1f}", "0", "1", "2", "3"}  # a factor of e; 0, 1 and −1 on the share's scale; blocks 0 to 2
    allowed |= {"28", "2026"}  # the date of the runs
    return allowed


def _flat() -> str:
    return " ".join(GUIDE.read_text(encoding="utf-8").split())


def test_every_number_in_the_guide_is_in_the_record_or_the_code():
    text = _prose(GUIDE.read_text(encoding="utf-8"))
    numbers = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)
    stray = sorted({number.rstrip(",").rstrip(".") for number in numbers} - _allowed())
    assert stray == [], stray


def test_the_guide_leads_with_what_the_lab_measured_and_rebuilds_it_from_the_record():
    text = _flat()
    record = _record()
    assert text.index("## What the lab's own runs showed") < text.index("## The idea")
    made = record["made_on"]
    assert made == "2026-12-28" and "28 December 2026" in text
    for form in copying.FORMS:
        assert form_sentence(record["copying"], form) in text, form
        assert head_sentence(record["copying"], form) in text, form
    needed = next((needed_sentence(entry) for entry in record["copying"] if needed_sentence(entry)), None)
    if needed is not None:
        assert needed in text
    assert sample_sentence(record["sample"]) in text
    runs = record["copying"]
    assert all(row[copying.CHANGED] == 1.0 and entry["probe"]["accuracy"][-1][-1] == 1.0
               for entry in runs for row in entry["probe"]["accuracy"])
    control = max(max(max(row) for row in entry["probe"]["control"]) for entry in runs)
    assert f"labels, read at most {control:.3f}." in text
    spread = [max(entry["average"]["resid"]["mean"][1]) for entry in runs if entry["form"] == "fixed" and entry["seed"] in (1, 2)]
    assert f"after block 0 the largest mean share is {_three(spread[0])} and {_three(spread[1])}," in text
    found = record["sample"]["suggested_map"]["map"]
    assert all(_printed(value) == (1.0 if c == len(row) - 1 else 0.0)
               for row in found["resid"]["restored"] for c, value in enumerate(row))
    assert f"the first of them (margin gap {_three(found['margins']['gap'])}) restores 1.000 at the last position" in text
    offered = [pair["suggestion"]["best"] for pair in record["sample"]["pairs"]]
    assert all(best and best["position"] == len(pair["clean"]) - 1 for best, pair in zip(offered, record["sample"]["pairs"]))
    assert "all three changes it offered here were of the last token itself" in text
    assert not any(pair["usable"] for pair in record["sample"]["pairs"])


def test_the_guides_table_is_the_records_rows():
    text = GUIDE.read_text(encoding="utf-8")
    for entry in _record()["copying"]:
        row = (f"| {FORM[entry['form']].split()[0]} | {entry['seed']} | {entry['validation_loss']:.3f} | "
               f"{entry['average']['usable']} of {entry['average']['pairs']} | "
               f"{entry['training']['seconds'] / 60:.1f} |")
        assert row in text, row
    for pair in _record()["sample"]["pairs"]:
        gap = "not measured" if pair["margins"] is None else _three(pair["margins"]["gap"])
        assert f"| {pair['clean']} | {pair['corrupted']} | {gap} |" in text, pair["clean"]


def test_no_sentence_names_a_mechanism_or_says_a_probe_shows_use():
    text = _flat().lower()
    for word in ("circuit", "induction", "previous-token", "the model knows", "the model thinks", "stores the"):
        assert not re.search(rf"\b{word}", text), word
    assert not re.search(r"probe (shows|proves) (that )?the model uses", text)
