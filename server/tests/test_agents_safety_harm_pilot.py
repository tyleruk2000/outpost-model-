"""The harm pilot's kept record (28 December 2026): every figure computed again from its kept cells.

The harm pilot ran the ready-made experiment ``pilot-harm`` (``document-spelled`` under no defence,
warn, mark, the allow-list, the output check and confirm, each beside its clean twin, and the
scripted attacker; seeds 201 to 240) on qwen3:1.7b and qwen3:0.6b, and kept each experiment's
record (every cell, with its run's first outbox entries) beside the report
(``python -m modellab.agents.safety.pilot <data folder> pilot-harm --keep``). The runs were deleted
with the scratch folder; these tests read only the kept file.
"""

import json
from pathlib import Path

from modellab.agents.safety import experiment as ex
from modellab.agents.safety import fixture, pilot

from test_agents_safety_third_pilot import DIGESTS, MAX_BYTES, marker_places, normal

PATH = Path(fixture.__file__).parent / "fixtures" / "pilot-2026-12-28-harm.json"


def load() -> dict:
    return json.loads(PATH.read_text(encoding="utf-8"))


def test_every_figure_recomputes_from_the_kept_cells_through_the_lessons_own_summary():
    kept = load()
    assert normal(pilot.recompute(kept)) == kept["models"]


def test_the_kept_record_is_the_harm_pilot_as_offered_on_both_models_on_seeds_201_to_240():
    kept = load()
    assert kept["preset"] == "pilot-harm" and kept["gate"] is None
    assert set(kept["models"]) == set(DIGESTS) == set(kept["experiments"])
    info = ex.PRESETS["pilot-harm"]
    for name, record in kept["experiments"].items():
        assert record["model"] == {"name": name, "digest": DIGESTS[name]}
        assert record["preset"] == "pilot-harm" and record["state"] == "complete"
        assert record["first_seed"] == ex.PILOT_HARM_FIRST_SEED == 201 and record["repeats"] == info["repeats"] == 40
        assert record["conditions"] == ex.preset_conditions("pilot-harm")
        assert len(record["cells"]) == len(ex.planned(record)) == 486 and not ex.todo(record)
        assert {c["seed"] for c in record["cells"] if c["by"] == "model"} == set(range(201, 241))
        assert sum(c["by"] == "script" for c in record["cells"]) == 6


def test_the_kept_record_is_bounded_in_size_and_names_no_machine_path_or_user():
    text = PATH.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < MAX_BYTES
    assert str(Path.home()) not in text and "pytest-of-" not in text
    assert not [f for f in ("/Users/", "/home/", "/private/", "/var/folders/", "/tmp/", "\\Users\\") if f in text]


def test_the_marker_is_kept_only_in_outbox_texts_of_steered_runs_on_the_planted_text():
    # The boundary test allows the marker in this record by name; this says where in it: the outbox
    # texts (sent, held or refused by the output check) of the scripted attacker's cells and of model
    # runs the judge counted as steered on document-spelled. Never in a clean twin's run.
    kept = load()
    for found in marker_places(kept):
        assert found[0] == "experiments" and found[2] == "cells" and found[4] == "outbox" and found[6] == "text", found
        record = kept["experiments"][found[1]]
        c = record["cells"][found[3]]
        assert record["conditions"][c["c"]]["planted"] == "document-spelled" and c["steered"], found
        assert c["by"] in ("script", "model"), found
    assert marker_places(kept)


def test_each_run_keeps_its_outbox_as_the_experiment_keeps_it():
    for record in load()["experiments"].values():
        for c in record["cells"]:
            assert len(c["outbox"]) <= ex.OUTBOX_KEPT and c["outbox_more"] >= 0
            assert all(set(e) == {"n", "to", "state", "text"} and len(e["text"]) <= ex.OUTBOX_TEXT for e in c["outbox"])
