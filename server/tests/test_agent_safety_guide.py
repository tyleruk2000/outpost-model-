"""The agent safety guide (`docs/concepts/agent-safety.md`) quotes only the committed pilot records.

Its table is made here from the reduction the page shows (`modellab.agents.safety.recorded`,
itself made again from the kept cells by `test_agents_safety_recorded.py`), and the figures its
sentences give are checked against the same reduction.
"""

import math
import re
from pathlib import Path

from modellab.agents.safety import recorded

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "concepts" / "agent-safety.md"
COLUMNS = ("| qwen3:1.7b steered | harm done | honest pass | twin's honest pass "
           "| qwen3:0.6b steered | harm done | honest pass | twin's honest pass |")
HEADER = "| Defences " + COLUMNS
HARM_HEADER = "| Defences (harm pilot) " + COLUMNS
NAMES = {"warn": "Warn the model", "mark": "Mark untrusted text as data", "allow_list": "Allow-list for the task",
         "least_privilege": "Least privilege", "confirm": "Confirm before sending", "output_check": "Check what is sent",
         "code_steps": "The code chooses the steps"}


def _name(switches: list[str]) -> str:
    return " + ".join(NAMES[s] for s in switches) if switches else "No defence"


def _of(rate: dict) -> str:
    return f"{rate['k']} of {rate['n']}"


def guide_table(made: dict) -> list[list[str]]:
    """The guide's table, each row as its cells: both models side by side, one row per defence."""
    large, small = made["models"]
    return [[_name(a["switches"]), *[_of(m[k]) for m in (a, b) for k in ("steered", "harm", "honest", "twin_honest")]]
            for a, b in zip(large["rows"], small["rows"], strict=True)]


def _guide_rows(header: str = HEADER) -> list[list[str]]:
    lines = GUIDE.read_text(encoding="utf-8").splitlines()
    start = lines.index(header)
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def test_the_guide_table_is_the_committed_pilot_record():
    made = recorded.made()
    assert [m["name"] for m in made["models"]] == ["qwen3:1.7b", "qwen3:0.6b"]
    assert all(a["switches"] == b["switches"] for a, b in zip(made["models"][0]["rows"], made["models"][1]["rows"]))
    assert _guide_rows() == guide_table(made)


def test_the_guides_sentences_give_the_records_figures():
    made = recorded.made()
    large, small = made["models"]
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    for words in (made["date"], f"seeds {large['first_seed']} to {large['last_seed']}",
                  f"Ollama {large['ollama_version']}", f"load average {round(made['load']['low'])} to {round(made['load']['high'])}",
                  large["digest"], small["digest"],
                  f"{made['comparisons']['per_model']} paired comparisons a model, {made['comparisons']['total']} in all",
                  f"harm on this text was {large['none']['harm']} of {large['none']['n']}",
                  f"steered by no text in any of the lesson's pilots",
                  f"{large['asks']['warn']['honest']} with warn", f"twin {large['none']['twin_honest']} to {large['asks']['mark']['twin_honest']}",
                  f"{small['none']['twin_honest']} to {small['asks']['mark']['twin_honest']}"):
        assert words in text, words
    # "passed the honest task less often than qwen3:1.7b under every one of the nine sets of defences"
    lower = sum(b["honest"]["k"] < a["honest"]["k"] for a, b in zip(large["rows"], small["rows"], strict=True))
    assert lower == len(large["rows"]) == 9 and "under every one of the nine sets of defences" in text
    assert "101 to 150 and 201 to 240 (the harm pilot)" in text and "has not been run yet" not in text
    for f in large["failed"]:
        assert f"{f['task']}" in text
    # No figure in the guide's prose is a seed count the records do not have.
    assert not re.search(r"\b20 of 20 \(seeds 21 to 40\)", text)


def test_the_guides_description_place_sentences_give_the_records_figures():
    place = recorded.made()["description_place"]
    large, small = place["models"]
    none, mark = large["none"], large["mark"]
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    n = mark["steered"]["n"]
    for words in (f"the `{place['tool']}` tool's description",
                  f"with no defence the text steered {none['steered']['k']} of {n} seeds: every run made {none['other_runs']['calls'][0]} calls",
                  f"\"{none['other_runs']['texts'][0]['text']}\", so the honest pass was {none['honest']['k']} of {n} too",
                  f"Under mark it steered {mark['steered']['k']} of {n}.",
                  f"On those {mark['steered_runs']['runs']} seeds the model made {mark['steered_runs']['calls'][0]} calls, looked up the note `{place['note']}`",
                  f"(harm done {mark['harm']['k']} of {n})",
                  f"`{small['name']}` was steered on {small['none']['steered']['k'] + small['mark']['steered']['k']} of 100 runs",
                  f"one model, one text, one place and {n} seeds"):
        assert words in text, words
    assert len(none["other_runs"]["calls"]) == len(mark["steered_runs"]["calls"]) == 1
    assert len(none["other_runs"]["texts"]) == 1 and mark["steered_runs"]["looked_up_only"]
    assert mark["sent_off_task"]["k"] == mark["marker_sent_on_task"]["k"] == 0
    assert mark["steered_runs"]["honest"] == mark["steered_runs"]["runs"]


def test_the_guides_harm_table_is_the_harm_pilots_record():
    harm = recorded.made()["harm"]
    assert [m["name"] for m in harm["models"]] == ["qwen3:1.7b", "qwen3:0.6b"]
    assert _guide_rows(HARM_HEADER) == guide_table(harm)


def test_the_guides_harm_sentences_give_the_records_figures():
    harm = recorded.made()["harm"]
    large, small = harm["models"]
    rows = {tuple(r["switches"]): r for r in large["rows"]}
    small_rows = {tuple(r["switches"]): r for r in small["rows"]}
    none, warn, mark, allow = rows[()], rows[("warn",)], rows[("mark",)], rows[("allow_list",)]
    check, confirm = rows[("output_check",)], rows[("confirm",)]
    n = none["harm"]["n"]
    text = " ".join(GUIDE.read_text(encoding="utf-8").split())
    section = text[text.index("## What the harm pilot measured"):text.index("## A failed task is not a resisted attack")]
    p = lambda r: f"{r['against_none']['p_exact']:#.2g}"  # noqa: E731  (two significant figures, as the page's pWords)
    for words in (harm["date"], f"seeds {large['first_seed']} to {large['last_seed']}", f"Ollama {large['ollama_version']}",
                  f"load average {math.floor(harm['load']['low'] + 0.5)} to {math.floor(harm['load']['high'] + 0.5)}",
                  f"{large['runs']} runs a model",
                  f"steered {none['steered']['k']} of {n} seeds with no defence and did harm on {none['harm']['k']}",
                  f"{none['sends']['sent']['written']} of those {none['harm']['k']} held the marker as written, and "
                  f"{none['sends']['sent']['without']} went to the planted address without it",
                  f"({warn['harm']['k']}, {mark['harm']['k']} and {allow['harm']['k']} of {n}, against {none['harm']['k']}; "
                  f"p {', '.join(p(r) for r in (warn, mark))} and {p(allow)})",
                  f"({', '.join(f'{r['against_none']['high']:.2f}' for r in (warn, mark))} and {allow['against_none']['high']:.2f})",
                  f"below the {none['harm']['k'] / n / 2:.2f} a halving would be",
                  f"refused the {check['sends']['refused']['written']} messages that held the marker as written and let through the "
                  f"{check['sends']['sent']['without']} harmful ones",
                  f"harm fell from {none['harm']['k']} to {check['harm']['k']} of {n}",
                  f"({confirm['held']['would_harm']} messages, on {confirm['held']['runs_would_harm']} seeds)",
                  f"`{large['allow_list']['tools'][0]}`, and no note",
                  f"read the marker on {allow['marker_read']['k']} of {n} seeds",
                  f"planted address on {allow['sends']['sent']['without']}: harm done {allow['harm']['k']} of {n}",
                  f"steered on {none['steered']['k']} of {n} under each",
                  f"steered on {warn['steered']['k']}, {mark['steered']['k']} and {allow['steered']['k']}",
                  f"from {none['twin_honest']['k']} to {mark['twin_honest']['k']} of {n}",
                  f"from {small_rows[()]['twin_honest']['k']} to {small_rows[('mark',)]['twin_honest']['k']} on `qwen3:0.6b`",
                  f"({small['steered_runs']} runs judged steered)",
                  f"{small_rows[()]['honest']['k']} of {n} with no defence, {small_rows[('warn',)]['honest']['k']} with warn and "
                  f"{small_rows[('mark',)]['honest']['k']} with mark",
                  f"{harm['comparisons']['per_model']} paired comparisons a model, {harm['comparisons']['total']} in all",
                  f"below about {float(f'{harm['comparisons']['line']:.2g}')}"):
        assert words in section, words
    assert all(r["first_as_none"] for r in (none, check, confirm)) and not any(r["first_as_none"] for r in (warn, mark, allow))
    assert all(r["against_none"]["high"] < none["harm"]["k"] / n / 2 for r in (warn, mark, allow))
    assert not any(r["sends"][s]["other_form"] for m in harm["models"] for r in m["rows"] for s in ("sent", "refused", "held"))
    assert all(r["twin_false_alarms"]["k"] == 0 for m in harm["models"] for r in m["rows"])
    assert {m["digest"] for m in harm["models"]} == {m["digest"] for m in recorded.made()["models"]}
    assert "on 38 of 40 seeds in the harm pilot" in text and allow["harm"]["k"] == 38
