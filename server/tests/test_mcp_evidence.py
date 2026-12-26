"""The MCP guide's numbers are the saved real runs' numbers (lab-lsz.7).

`web/src/features/agents/mcpEvidence.json` holds what the lab's own routes returned for the
third set of real runs of 26 December 2026, made after a program of functions alone was told
to the model as not run and the rules named the program's own functions (lab-559)
(`GET /api/agents/mcp/compare`, the run summaries and records). `docs/concepts/agents-and-mcp.md` copies its comparison table, its program counts
and its worked example from there; these tests read both files, so neither can change
without the other.
"""

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = json.loads((REPO / "web" / "src" / "features" / "agents" / "mcpEvidence.json").read_text(encoding="utf-8"))
GUIDE = (REPO / "docs" / "concepts" / "agents-and-mcp.md").read_text(encoding="utf-8")
METHODS = {"tool_loop": "Tool calls", "code_mode": "Code mode"}
WORKED = "a620b87bec4e43b786a4f6cc6bb7938b"


def _cell(figure: dict | None) -> str:
    """A figure as the guide writes it: the median, and the range when the runs differ."""
    if figure is None:
        return "none"
    word = lambda v: f"{v:,}" if isinstance(v, int) else f"{v:,.1f}"  # noqa: E731
    if figure["min"] == figure["max"]:
        return word(figure["median"])
    return f"{word(figure['median'])} ({word(figure['min'])} to {word(figure['max'])})"


def _table_rows(header: str) -> list[list[str]]:
    lines = GUIDE.splitlines()
    start = lines.index(header)
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def _practice_rows() -> list[dict]:
    return [r for r in EVIDENCE["compare"]["rows"] if r["source"] == "practice"]


def test_the_evidence_is_real_runs_of_every_task_method_and_model():
    assert EVIDENCE["real_model"] is True
    rows = _practice_rows()
    assert {(r["task_id"], r["method"], r["model"]) for r in rows} == {
        (t, m, model) for t in ("one-dataset", "best-run", "loss-drop") for m in METHODS for model in EVIDENCE["models"]}
    for row in rows:
        assert row["runs"] == 5 and row["seeds"] == [1, 2, 3, 4, 5] and row["digest"] == EVIDENCE["models"][row["model"]]
        assert row["settings"]["num_ctx"] == 4096 and row["settings"]["budget"] == 6 and row["settings"]["overflow"] == "refuse"
    listed = {r["id"] for r in EVIDENCE["runs"]}
    assert all(set(row["run_ids"]) <= listed for row in EVIDENCE["compare"]["rows"])
    assert len([r for r in EVIDENCE["runs"] if r["source"] == "practice"]) == 60


def test_the_guide_table_is_the_compare_route_reply():
    header = "| Task | Method | Model | Passed | Model calls | MCP calls | Prompt tokens | Output tokens | Wall time, ms |"
    written = _table_rows(header)
    expected = [[f"`{r['task_id']}`", METHODS[r["method"]], r["model"], f"{r['passed']} of {r['runs']}",
                 _cell(r["model_calls"]), _cell(r["mcp_calls"]), _cell(r["prompt_tokens"]), _cell(r["output_tokens"]),
                 _cell(r["wall_ms"])] for r in _practice_rows()]
    assert sorted(written) == sorted(expected)
    assert len(written) == 12


def test_the_guide_program_counts_are_the_saved_programs():
    header = ("| Task | Model | Runs | Programs tried | Ran to the end | Refused | Functions never called "
              "| Stopped by a limit | Failed while running | Runs with no program |")
    written = _table_rows(header)
    expected = []
    for r in _practice_rows():
        if r["method"] != "code_mode":
            continue
        states = EVIDENCE["program_tally"][f"{r['task_id']}|code_mode|{r['model']}|practice"]["program_states"]
        tried = sum(len(run["programs"]) for run in EVIDENCE["runs"] if run["id"] in r["run_ids"])
        assert tried == r["code_mode"]["programs"]["total"] == sum(states.values())
        assert r["code_mode"]["not_called"] == states.get("not_called", 0)
        expected.append([f"`{r['task_id']}`", r["model"], str(r["runs"]), str(tried), str(states.get("done", 0)),
                         str(states.get("refused", 0)), str(states.get("not_called", 0)), str(states.get("limit", 0)),
                         str(states.get("error", 0)),
                         str(r["code_mode"]["no_program"])])
    assert sorted(written) == sorted(expected)


def test_the_worked_example_is_its_saved_run():
    run = next(r for r in EVIDENCE["runs"] if r["id"] == WORKED)
    assert (run["task_id"], run["method"], run["model"], run["seed"], run["passed"]) == ("loss-drop", "code_mode", "qwen3:1.7b", 3, False)
    totals = run["totals"]
    example = GUIDE[GUIDE.index("## One worked example"):GUIDE.index("## The server side")]
    assert WORKED in example
    assert (f"{totals['model_calls']} model calls, {totals['mcp_calls']} MCP calls, {totals['prompt_tokens']:,} prompt tokens, "
            f"{totals['output_tokens']} output tokens, {totals['wall_ms']:,} ms") in re.sub(r"\s+", " ", example)
    # The program defined main() and never called it: it was not run, and the model was told so.
    [program] = run["programs"]
    assert (program["state"], program["calls"], program["printed"]) == ("not_called", 0, "")
    assert program["source"].startswith("def main():") and "main()" not in program["source"].split("\n", 1)[1]
    assert totals["program_steps"] == 0 and totals["not_called"] == 1
    flat = re.sub(r"\s+", " ", example)
    assert program["message"] in flat and "The program's functions were never called:" in flat
    assert run["answer"] == "main()" and "`main()`" in example


def _figure(values: list) -> dict:
    ordered = sorted(values)
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {"median": median, "min": ordered[0], "max": ordered[-1]}


def test_the_compare_rows_follow_from_the_saved_runs_themselves():
    """Not circular: each comparison row is worked out again here from the per-run records in the
    evidence (their checks and totals), not taken from the route's own reply."""
    groups: dict[tuple, list[dict]] = {}
    for run in EVIDENCE["runs"]:
        groups.setdefault((run["task_id"], run["method"], run["model"], run["source"]), []).append(run)
    assert {(r["task_id"], r["method"], r["model"], r["source"]) for r in EVIDENCE["compare"]["rows"]} == set(groups)
    for row in EVIDENCE["compare"]["rows"]:
        runs = groups[(row["task_id"], row["method"], row["model"], row["source"])]
        assert sorted(row["run_ids"]) == sorted(r["id"] for r in runs)
        assert row["runs"] == len(runs) and row["passed"] == sum(r["passed"] is True for r in runs)
        for name in ("model_calls", "mcp_calls", "prompt_tokens", "output_tokens"):
            assert {k: row[name][k] for k in ("median", "min", "max")} == _figure([r["totals"][name] for r in runs]), name
        worked = _figure([r["totals"]["wall_ms"] for r in runs])
        assert all(abs(row["wall_ms"][k] - worked[k]) < 0.051 for k in worked)
        if row["method"] == "code_mode":
            states = [p["state"] for r in runs for p in r["programs"]]
            tally = EVIDENCE["program_tally"][f"{row['task_id']}|code_mode|{row['model']}|{row['source']}"]["program_states"]
            assert {s: states.count(s) for s in set(states)} == tally


def test_the_guide_chance_figure_is_the_worked_out_one():
    """The chance of a 5-0 split of passes between two sides of 5, given the 5 passes seen,
    if every pass were equally likely to land on either side (both directions counted)."""
    from math import comb
    assert 2 * comb(5, 5) / comb(10, 5) == 1 / 126
    passes = [(r["task_id"], r["method"], r["model"], r["passed"]) for r in _practice_rows() if r["passed"]]
    assert passes == [("one-dataset", "tool_loop", "qwen3:1.7b", 5), ("loss-drop", "code_mode", "qwen3:1.7b", 1)]
    text = re.sub(r"\s+", " ", GUIDE)
    assert "about one time in 126" in text and "worked out under that supposition, not measured" in text
    assert "Six passes out of 60 runs" in text and "ten of the twelve rows at 0 of 5" in text


def test_the_guide_says_this_is_the_third_table_and_its_last_column_is_these_runs():
    """The passes of the three sets side by side; the third set's column is the evidence's."""
    text = re.sub(r"\s+", " ", GUIDE)
    assert "the third set of 60 runs" in text
    header = "| Task | Method | Model | First set | Second set | Third set (these runs) |"
    written = _table_rows(header)
    assert len(written) == 12
    third = {(f"`{r['task_id']}`", METHODS[r["method"]], r["model"]): f"{r['passed']} of {r['runs']}" for r in _practice_rows()}
    assert {(row[0], row[1], row[2]): row[5] for row in written} == third

