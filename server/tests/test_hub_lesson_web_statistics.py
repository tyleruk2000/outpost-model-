"""The run step's numbers in the browser equal the Reproduce script's.

The page re-computes each phrase's statistics at the threshold the person chooses
(`web/src/features/hubLesson/maskMaths.ts` `statisticsAt`), from the scores the model
process wrote. Its tests compare against `web/src/features/hubLesson/fixtures/statistics.json`,
which holds what `examples/hub_models/clipseg_segment.py` `statistics` gives for three
small, exactly known score grids. This test recomputes that file with the script's own
function, so the fixture cannot drift from the code the lab's run and the script share.

The server's environment has numpy but not torch's companions (transformers, Pillow), so
the three definitions are read out of the script's source rather than imported.

The page also checks a chosen picture and the phrases before sending them, with the
limits `runs.py` refuses at; `fixtures/runLimits.json` holds them and this test keeps it
equal to the server's constants.
"""

from __future__ import annotations

import ast
import json
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modellab.hub_lesson import runs

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples" / "hub_models" / "clipseg_segment.py"
FIXTURES = ROOT / "web" / "src" / "features" / "hubLesson" / "fixtures"
GRID = 352


def run_extract(wanted: list, extra: dict):
    """Run definitions taken from the script in a module of their own.

    The dataclass's annotations are strings here (this file's `annotations` import
    carries into `compile`), and before Python 3.14 `dataclass` looks the class's module
    up in `sys.modules` to read them, so the module is registered while they run.
    """
    module = types.ModuleType("clipseg_segment_extract")
    module.__dict__.update({"np": np, "math": math, "dataclass": dataclass, **extra})
    sys.modules[module.__name__] = module
    try:
        exec(compile(ast.Module(body=wanted, type_ignores=[]), str(SCRIPT), "exec"), module.__dict__)  # noqa: S102
    finally:
        del sys.modules[module.__name__]
    return module


def script_statistics():
    """`statistics`, `_x` and `PhraseStats` from the script's source, run as written."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    wanted = [node for node in tree.body
              if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in {"statistics", "_x", "PhraseStats"}]
    assert sorted(node.name for node in wanted) == ["PhraseStats", "_x", "statistics"]
    return run_extract(wanted, {}).statistics


def known_scores() -> np.ndarray:
    """Three grids of scores, each value worked out in doubles and stored as float32,
    exactly as `maskMaths.test.ts` builds them with `Math.fround`:

    - phrase 0: `((row * 31 + column * 17) % 1000) / 1000`, so the highest score is
      shared by many squares and the first in row order counts;
    - phrase 1: 0.5 in rows 100 to 139 and columns 200 to 259, else 0.25, so 2,400
      squares are exactly at a threshold of 0.5;
    - phrase 2: 0.3125 in row 7, columns 10 to 12, else 0.0625: none at 0.5, three at 0.3.
    """
    rows, columns = np.meshgrid(np.arange(GRID), np.arange(GRID), indexing="ij")
    first = ((rows * 31 + columns * 17) % 1000) / 1000
    second = np.where((rows >= 100) & (rows < 140) & (columns >= 200) & (columns < 260), 0.5, 0.25)
    third = np.where((rows == 7) & (columns >= 10) & (columns <= 12), 0.3125, 0.0625)
    return np.stack([first, second, third]).astype(np.float32)


CASES = [  # (threshold, width, height): the picture's size after its EXIF rotation
    (0.5, 640, 480),
    (0.3, 640, 480),
    (0.5, 300, 500),
]


def expected() -> dict:
    statistics = script_statistics()
    scores = known_scores()
    cases = []
    for threshold, width, height in CASES:
        rows = statistics(scores, threshold, width, height)
        cases.append({"threshold": threshold, "image_width": width, "image_height": height,
                      "phrases": [{"highest": row.highest, "highest_row": row.highest_row, "highest_col": row.highest_col,
                                   "highest_x": row.highest_x, "highest_y": row.highest_y, "mean": row.mean,
                                   "cells_at_or_above": row.cells_at_or_above, "share": row.share,
                                   "box": list(row.box) if row.box is not None else None} for row in rows]})
    return {"_note": "Written by server/tests/test_hub_lesson_web_statistics.py from examples/hub_models/clipseg_segment.py "
                     "statistics, for the score grids its known_scores() describes.",
            "cases": cases}


def test_the_web_statistics_fixture_is_the_scripts_output():
    """To write the fixture again: `uv run python -c "import json, tests.test_hub_lesson_web_statistics as t;
    print(json.dumps(t.expected(), indent=1))" > ../web/src/features/hubLesson/fixtures/statistics.json`."""
    path = FIXTURES / "statistics.json"
    assert json.loads(path.read_text(encoding="utf-8")) == expected()


def test_the_script_counts_a_score_equal_to_the_threshold():
    rows = script_statistics()(known_scores(), 0.5, 640, 480)
    assert rows[1].cells_at_or_above == 40 * 60
    assert rows[2].box is None


def test_the_web_checks_the_run_routes_limits():
    limits = json.loads((FIXTURES / "runLimits.json").read_text(encoding="utf-8"))
    assert limits == {"max_picture_bytes": runs.MAX_PICTURE_BYTES, "max_side": runs.MAX_SIDE,
                      "max_pixels": runs.MAX_PIXELS, "max_phrases": runs.MAX_PHRASES,
                      "max_phrase_characters": runs.MAX_PHRASE_CHARACTERS}


# ---------------------------------------------------------------- step 4's expected output


def script_table():
    """`table` (with `statistics`, `_x` and `PhraseStats`) from the script's source, run as written."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    wanted = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
              and node.name in {"statistics", "_x", "PhraseStats", "table"}]
    assert sorted(node.name for node in wanted) == ["PhraseStats", "_x", "statistics", "table"]
    module = run_extract(wanted, {"GRID": GRID})
    return module.statistics, module.table


def expected_table() -> str:
    """What `clipseg_segment.py` prints for the recorded run of the example picture (run
    f14 of `runtime/hub_models/measurement.json`, the web's `recorded-example-run.json`
    and `recorded-example-maps.f32`), at the threshold `reproduce.json` gives."""
    statistics, table = script_table()
    recorded = json.loads((FIXTURES / "recorded-example-run.json").read_text(encoding="utf-8"))["result"]
    reply = recorded["reply"]
    threshold = json.loads((ROOT / "examples" / "hub_models" / "reproduce.json").read_text(encoding="utf-8"))["threshold"]
    maps = np.frombuffer((FIXTURES / "recorded-example-maps.f32").read_bytes(), dtype="<f4").reshape(3, GRID, GRID)
    rows = statistics(maps, threshold, reply["image_width"], reply["image_height"])
    return table(recorded["phrases"], rows, reply["logits_min"], reply["logits_max"], threshold=threshold,
                 image_width=reply["image_width"], image_height=reply["image_height"])


def test_step_4_shows_the_table_the_script_prints_for_the_recorded_run():
    """Step 4's "what it prints" is `fixtures/expected-table.txt`: the script's own `table`
    on the recorded run's scores, so the page cannot show a table the script would not print.
    The measurement record says the commands printed a table text-equal to the lab's.
    To write it again: `uv run python -c "import tests.test_hub_lesson_web_statistics as t;
    print(t.expected_table(), end='')" > ../web/src/features/hubLesson/fixtures/expected-table.txt`."""
    assert (FIXTURES / "expected-table.txt").read_text(encoding="utf-8") == expected_table()
    measurement = json.loads((ROOT / "runtime" / "hub_models" / "measurement.json").read_text(encoding="utf-8"))
    assert measurement["reproduce"]["exit_code"] == 0 and measurement["reproduce"]["table_equal_to_the_labs"] is True
    # The table's rows are the record's statistics of the same run, rounded as the record rounds them.
    lines = expected_table().splitlines()[2:]
    for line, row in zip(lines, measurement["example_statistics"]["phrases"], strict=True):
        cells = line.split(" | ")
        assert cells[0] == row["phrase"] and float(cells[1]) == row["highest"] and float(cells[4]) == row["mean"]
        assert int(cells[5]) == row["squares_at_or_above"] and cells[7] == "({}, {}, {}, {})".format(*row["box"])
