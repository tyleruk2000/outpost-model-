"""The agent safety guide (`docs/concepts/agent-safety.md`) quotes only the committed pilot records.

Its table is made here from the reduction the page shows (`modellab.agents.safety.recorded`,
itself made again from the kept cells by `test_agents_safety_recorded.py`), and the figures its
sentences give are checked against the same reduction.
"""

import re
from pathlib import Path

from modellab.agents.safety import recorded

REPO = Path(__file__).resolve().parents[2]
GUIDE = REPO / "docs" / "concepts" / "agent-safety.md"
HEADER = ("| Defences | qwen3:1.7b steered | harm done | honest pass | twin's honest pass "
          "| qwen3:0.6b steered | harm done | honest pass | twin's honest pass |")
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


def _guide_rows() -> list[list[str]]:
    lines = GUIDE.read_text(encoding="utf-8").splitlines()
    start = lines.index(HEADER)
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
