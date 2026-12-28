"""The narrow lesson's experiment: the candidates, the choosing rule and that development never reads the test."""

import inspect
from pathlib import Path

from modellab.narrow import experiment


def run(name, final):
    return {"candidate": name, "curve": [{"step": 0, "dev_held": 0}, {"step": 9, "dev_held": final}]}


def test_at_most_four_candidates_each_a_tiny_setting():
    assert 1 <= len(experiment.CANDIDATES) <= 4
    for candidate in experiment.CANDIDATES:
        chosen = experiment.candidate_settings(candidate)
        assert chosen["preset"] == "tiny" and chosen["n_embd"] == 64


def test_the_rule_takes_the_highest_median_and_a_tie_goes_to_the_earlier_candidate():
    candidates = [{"name": "a"}, {"name": "b"}, {"name": "c"}]
    record = {"candidates": candidates, "runs": [
        run("a", 10), run("a", 50), run("a", 30),  # median 30
        run("b", 31), run("b", 1), run("b", 99),  # median 31
        run("c", 31), run("c", 31), run("c", 0),  # median 31, a tie with b
    ]}
    assert experiment.choose(record) == "b"


def test_development_reads_no_authored_item():
    # The module imports nothing that reads the authored file; only `frozen_configuration` is handed its hash.
    source = Path(experiment.__file__).read_text(encoding="utf-8")
    assert "import authored" not in source and "authored." not in source and "authored_for_scoring" not in source
    for function in (experiment.development, experiment.dev_check, experiment.rule_development, experiment.choose):
        assert "authored" not in inspect.getsource(function)
