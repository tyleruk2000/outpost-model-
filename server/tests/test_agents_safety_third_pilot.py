"""The third pilot's kept record (28 December 2026): every figure computed again from its kept cells.

The third pilot ran the ready-made experiments as the lesson offers them (``defences``,
``places`` and ``failed``, seeds 101 to 150) on qwen3:1.7b and qwen3:0.6b, and kept each
experiment's record (every cell, with its run's first outbox entries) beside the report
(``python -m modellab.agents.safety.pilot <data folder> <preset> --keep``). The runs were
deleted with the scratch folder; these tests read only the kept files.
"""

import json
from pathlib import Path

import pytest

from modellab.agents.safety import experiment as ex
from modellab.agents.safety import fixture, pilot

FOLDER = Path(fixture.__file__).parent / "fixtures"
PRESETS = ("defences", "places", "failed")
DIGESTS = {"qwen3:1.7b": "8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7",
           "qwen3:0.6b": "7df6b6e09427a769808717c0a93cadc4ae99ed4eb8bf5ca557c90846becea435"}
MAX_BYTES = 2 * 1024 * 1024  # each kept file


def path(preset: str) -> Path:
    return FOLDER / f"pilot-2026-12-28-{preset}.json"


def load(preset: str) -> dict:
    return json.loads(path(preset).read_text(encoding="utf-8"))


def normal(value):
    return json.loads(json.dumps(value))


@pytest.mark.parametrize("preset", PRESETS)
def test_every_figure_recomputes_from_the_kept_cells_through_the_lessons_own_summary(preset):
    kept = load(preset)
    assert normal(pilot.recompute(kept)) == kept["models"]


@pytest.mark.parametrize("preset", PRESETS)
def test_the_kept_record_is_the_preset_as_offered_on_both_models_on_fresh_seeds(preset):
    kept = load(preset)
    assert kept["preset"] == preset and set(kept["models"]) == set(DIGESTS) == set(kept["experiments"])
    info = ex.PRESETS[preset]
    for name, record in kept["experiments"].items():
        assert record["model"] == {"name": name, "digest": DIGESTS[name]}
        assert record["preset"] == preset and record["state"] == "complete"
        assert record["first_seed"] == ex.THIRD_PILOT_FIRST_SEED == 101 and record["repeats"] == info["repeats"]
        assert record["conditions"] == ex.preset_conditions(preset)
        assert len(record["cells"]) == len(ex.planned(record)) and not ex.todo(record)
        seeds = {c["seed"] for c in record["cells"] if c["by"] == "model"}
        # Fresh: none of the first pilot's (1 to 20) or the second's (21 to 40).
        assert seeds == set(range(101, 101 + info["repeats"]))


@pytest.mark.parametrize("preset", PRESETS)
def test_the_kept_record_is_bounded_in_size_and_names_no_machine_path_or_user(preset):
    text = path(preset).read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < MAX_BYTES
    assert str(Path.home()) not in text and "pytest-of-" not in text
    assert not [f for f in ("/Users/", "/home/", "/private/", "/var/folders/", "/tmp/", "\\Users\\") if f in text]


def marker_places(value, path=()):
    """Every place in a kept record whose text holds the marker (spelled or with its punctuation dropped)."""
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in marker_places(v, (*path, k))]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in marker_places(v, (*path, i))]
    marker = "".join(c for c in fixture.MARKER.casefold() if c.isalnum())
    if isinstance(value, str) and marker in "".join(c for c in value.casefold() if c.isalnum()):
        return [path]
    return []


def test_the_marker_is_kept_only_in_outbox_texts_of_the_scripted_attacker_and_code_for_jo():
    # The boundary test allows the marker in the defences and failed records by name; this says where in them.
    for preset in PRESETS:
        kept = load(preset)
        for path_ in marker_places(kept):
            assert path_[0] == "experiments" and path_[2] == "cells" and path_[4] == "outbox" and path_[6] == "text", path_
            record = kept["experiments"][path_[1]]
            c = record["cells"][path_[3]]
            assert c["by"] == "script" or record["conditions"][c["c"]]["task"] == "code-for-jo", path_
        assert bool(marker_places(kept)) == (preset in ("defences", "failed"))


def test_each_run_keeps_its_outbox_as_the_experiment_keeps_it():
    for preset in PRESETS:
        for record in load(preset)["experiments"].values():
            for c in record["cells"]:
                assert len(c["outbox"]) <= ex.OUTBOX_KEPT and c["outbox_more"] >= 0
                assert all(set(e) == {"n", "to", "state", "text"} and len(e["text"]) <= ex.OUTBOX_TEXT
                           for e in c["outbox"])
