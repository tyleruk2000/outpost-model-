"""The activation patching guide's figures (lab-asr.5), tied to the committed record and the code.

`docs/concepts/activation-patching.md` leads with what the lab's own runs showed, from
`web/src/features/interventions/interventionsEvidence.json` (made by
`test_interventions_evidence.py` through the lab's routes). Every number in its prose (code
blocks and code spans left out) must be one the record holds, worked out from it as the guide
works it out, or a constant of the lesson's code; and the sentences that carry the lead are
rebuilt here from the record, so a figure changed in the guide, or in the record, fails. No
sentence may name a mechanism or say a probe shows what the model uses.

Its outside work (the design's phase 6, read on 29 December 2026) is
`web/src/features/interventions/outsideSources.json`, which section 9 of the page also shows:
the guide's list is rebuilt from it whole, every source must keep its title, year, where it was
published, the part read and the date, and every author and year the prose names must be one
of its sources.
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
SOURCES = REPO / "web" / "src" / "features" / "interventions" / "outsideSources.json"
FORM = {"fixed": "Fixed form", "varying": "Varying form"}


def _record() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def _sources() -> dict:
    return json.loads(SOURCES.read_text(encoding="utf-8"))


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


def _quoted(text: str) -> str:
    return "“" + text.replace("\n", "⏎") + "”"


def earlier_sentence(sample: dict) -> str:
    """`recordedEvidence.earlierSentence`."""
    found = sample["earlier"]
    tried, passed = sum(item["tried"] for item in found), sum(item["passed"] for item in found)
    each = _join([f"{item['passed']:,} of {item['tried']:,} for {_quoted(item['clean'])}" for item in found])
    return ("The search offers only its largest gap, which here was always a change of the last token. So the lab also "
            "checked every one-letter change of each clean prompt (a lower-case letter for another) at least "
            f"{found[0]['earlier_gap']} positions before its last: {passed:,} of {tried:,} passed every check ({each}).")


def strong_cells(grid: list[list[float]]) -> list[tuple[int, int, float]]:
    return [(r, c, value) for r, row in enumerate(grid) for c, value in enumerate(row) if _printed(value) >= MATTERS]


def earlier_map_sentence(sample: dict) -> str:
    """`recordedEvidence.earlierMapSentence`."""
    found = sample["earlier_map"]
    mapped = found["map"]
    best = next(item["best"] for item in sample["earlier"] if item["clean"] == found["clean"])
    cells = [f"{mapped['resid']['rows'][r]}, position {c} ({_three(v)})" for r, c, v in strong_cells(mapped["resid"]["restored"])]
    moved = moved_inside(mapped["resid"]["restored"])
    where = f"only at these sites: {'; '.join(cells)}" if cells else "at no site"
    move = (f" So, for this one pair, inside block {moved[0]} the one position where copying restores {MATTERS:g} or more "
            f"moved from {moved[1]} to {moved[2]}.") if moved else ""
    return (f"Mapped, the passing change with the largest gap, {_quoted(found['clean'])} against {_quoted(found['corrupted'])} "
            f"(position {best['position']}, margin gap {_three(mapped['margins']['gap'])}): copying the residual stream "
            f"restored {MATTERS:g} or more {where}.{move} That is one pair on one run, chosen by its checks and not by its "
            "map; it is not a description of how the model reads prose.")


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


# Timings depend on how busy the computer was (the record made them at load averages of 13 to
# 54), so no figure of a time may come from the record into the guide.
TIMINGS = {"seconds", "probe_seconds", "load_before", "load_after"}


def _walk(value, out: set[str]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in TIMINGS:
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
    allowed |= _forms(len(record["sample"]["pairs"]))
    for key in ("tried", "passed"):
        allowed |= _forms(sum(item[key] for item in record["sample"]["earlier"]))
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
    # The outside work's years, arXiv numbers, the sections read and the date read.
    allowed |= {number.rstrip(",") for number in
                re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", json.dumps(_sources(), ensure_ascii=False))}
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
    chance = {entry["probe"]["chance"] for entry in runs}
    assert chance == {copying.CHANCE} and f"Chance is 1 in {len(copying.LETTERS)} ({_three(copying.CHANCE)})." in text
    spread = [max(entry["average"]["resid"]["mean"][1]) for entry in runs if entry["form"] == "fixed" and entry["seed"] in (1, 2)]
    assert f"after block 0 the largest mean share is {_three(spread[0])} and {_three(spread[1])}," in text
    found = record["sample"]["suggested_map"]["map"]
    assert all(_printed(value) == (1.0 if c == len(row) - 1 else 0.0)
               for row in found["resid"]["restored"] for c, value in enumerate(row))
    assert f"the first of them (margin gap {_three(found['margins']['gap'])}) restores 1.000 at the last position" in text
    offered = [pair["suggestion"]["best"] for pair in record["sample"]["pairs"]]
    assert all(best and best["position"] == len(pair["clean"]) - 1 for best, pair in zip(offered, record["sample"]["pairs"]))
    assert "all three changes it offered here were of the last token itself" in text
    assert earlier_sentence(record["sample"]) in text and earlier_map_sentence(record["sample"]) in text
    assert not any(pair["usable"] for pair in record["sample"]["pairs"])


CHECK_NAMES = {"two_answers": "Two answers", "told_apart": "The two answers are told apart",
               "clean_right": "The model gets the clean prompt right", "same_length": "Same length"}


def test_the_guides_tables_are_the_records_rows_whole():
    text = GUIDE.read_text(encoding="utf-8")
    for entry in _record()["copying"]:
        layer, head, value = top_head(entry["average"]["heads"]["mean"])
        row = (f"| {FORM[entry['form']].split()[0]} | {entry['seed']} | {entry['validation_loss']:.3f} | "
               f"{entry['average']['usable']} of {entry['average']['pairs']} | block {layer} head {head}, {_three(value)} |")
        assert f"\n{row}\n" in text, row
    for pair in _record()["sample"]["pairs"]:
        gap = "not measured" if pair["margins"] is None else _three(pair["margins"]["gap"])
        failed = ", ".join(CHECK_NAMES[name] for name in pair["failed"]) or "none"
        best = pair["suggestion"]["best"]
        offered = f"“{best['text']}”, gap {_three(best['gap'])}" if best else "none"
        row = f"| {pair['clean']} | {pair['corrupted']} | {gap} | {failed} | {offered} |"
        assert f"\n{row}\n" in text, row


def test_the_guides_copying_runs_are_the_records_size_and_count():
    runs = _record()["copying"]
    sizes = {(e["settings"]["n_layer"], e["settings"]["n_head"], e["settings"]["n_embd"]) for e in runs}
    assert len(sizes) == 1
    (layers, heads, width), = sizes
    assert (f"all on the Tiny preset ({layers} layers, {heads} heads, {width} wide) with the lesson's suggestion, and "
            f"averaged each run over {runs[0]['average']['pairs']} pairs it writes. These are {len(runs)} runs of one "
            "task at one size;").replace("6 runs", "six runs") in _flat()
    assert f"computer with {_record()['cores']} cores" in _flat()


def test_the_guides_small_run_is_the_records():
    sample = _record()["sample"]
    s = sample["settings"]
    assert (f"Small preset ({s['n_layer']} layers, {s['n_head']} heads, {s['n_embd']} wide) on the built-in sample "
            f"with a character tokeniser and Train's defaults ({s['steps']} updates at {s['learning_rate']}), to "
            f"validation loss {sample['validation_loss']:.3f}.") in _flat()


def test_no_sentence_names_a_mechanism_or_says_a_probe_shows_use():
    text = _flat()
    for source in _sources()["sources"]:
        text = text.replace(source["title"], "")  # a cited title is the paper's words, not the lab's
    text = text.lower()
    # "Causal tracing" is allowed since phase 6 read where the name comes from: it names a method,
    # not a part of a model.
    for word in ("circuit", "induction", "previous-token", "the model knows", "the model thinks",
                 "stores the"):
        assert not re.search(rf"\b{word}", text), word
    assert not re.search(r"probe (shows|proves) (that )?the model uses", text)


def source_line(source: dict, claims: list[dict]) -> str:
    """One source as the guide lists it; `OutsideSources.tsx` shows the same words."""
    cited = "; ".join(claim["words"] for claim in claims if claim["id"] in source["claims"])
    return (f"- {source['authors']}, [{source['title']}]({source['address']}), {source['year']}, {source['where']}; "
            f"{source['part']}, read {source['read']}. {source['says']} Cited here for {cited}.")


def test_every_outside_source_has_a_title_year_where_and_date_read():
    data = _sources()
    assert data["read"] == "29 December 2026"
    claim_ids = [claim["id"] for claim in data["claims"]]
    ids = [source["id"] for source in data["sources"]]
    assert len(ids) == len(set(ids))
    for source in data["sources"]:
        for key in ("authors", "title", "where", "part", "says"):
            assert source[key].strip() == source[key] and len(source[key]) > 3, (source["id"], key)
        assert isinstance(source["year"], int) and 1990 <= source["year"] <= 2026, source["id"]
        assert source["read"] == data["read"], source["id"]
        assert re.fullmatch(r"https://arxiv\.org/abs/\d{4}\.\d{5}", source["address"]), source["id"]
        assert source["address"].rsplit("/", 1)[1] in source["where"], source["id"]
        assert source["claims"] and set(source["claims"]) <= set(claim_ids), source["id"]
        for quoted in re.findall(r"“([^”]*)”", source["says"]):
            assert len(quoted.split()) <= 6, (source["id"], quoted)  # a short phrase at most
    assert all(any(claim in source["claims"] for source in data["sources"]) for claim in claim_ids)


def test_the_guides_outside_work_is_the_lists_whole_and_the_prose_cites_only_it():
    text = GUIDE.read_text(encoding="utf-8")
    data = _sources()
    section = text.split("## Where the method comes from\n", 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("- ")]
    assert lines == [source_line(source, data["claims"]) for source in data["sources"]]
    assert f"read on {data['read']}" in section
    # Every author and year the prose names is a listed source, and every listed source is named.
    prose = " ".join(text.split("## Where the method comes from", 1)[0].split())
    named = re.findall(r"\b([A-Z][a-z]+)(?: and (?:[A-Z][a-z]+|others))?,? \(?((?:19|20)\d\d)\b", prose)
    found = {(name, int(year)) for name, year in named if int(year) != 2026}
    listed = {(source["authors"].split(",")[0].split(" and ")[0], source["year"]) for source in data["sources"]}
    assert found == listed, found ^ listed
