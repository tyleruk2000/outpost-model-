""""Reproduce this" for a patch: the program the page offers redoes one cell of a saved map.

A map is drawn and saved through the lesson's routes on the session's trained run
(`conftest.intervention_files`). For one cell of every kind of map, the page's request
(`POST /api/snippets/patch`, as `PatchMaps.tsx` sends it) writes a program; every program
runs in one separate Python, without the lab server, and what it prints is compared with
the saved map's raw margins and restored share.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from shutil import copytree

import pytest

from conftest import running_lab
from test_interventions_routes import PREFIX, body, finished
from test_snippets import ALLOWED_IMPORTS, RUNNER, parse

SERVER = Path(__file__).resolve().parents[1]
# Batched against one-row runs (phase 1 measured up to 3.8e-6 on a width-16 fixture), and
# the program's own rounding to 6 decimals.
MARGIN_TOLERANCE = 1e-5


@pytest.fixture(scope="module")
def saved(intervention_files, tmp_path_factory):
    """A saved map of the session's run, and a lab on a copy of its folder."""
    folder = tmp_path_factory.mktemp("reproduce") / "data"
    copytree(intervention_files[0], folder)
    with running_lab(folder) as lab:
        started = lab.client.post(f"{PREFIX}/start", json=body(lab, intervention_files))
        assert started.status_code == 202, started.text
        done = finished(lab.client, started.json()["ticket"])
        assert done["state"] == "ready", done
        summary = lab.client.post(f"{PREFIX}/save", json={"ticket": done["ticket"]}).json()
        record = lab.client.get(f"{PREFIX}/records/{summary['id']}").json()
        yield lab, record


def cells(record) -> list[tuple[str, dict, float, float]]:
    """(case, the page's snippet request, the saved patched margin, the saved share) for one
    cell of every map: the residual stream at the changed position and at the last block,
    attention and MLP outputs, a head at every position, and a head at one position."""
    maps, prompts = record["maps"], record["prompts"]
    changed, last = prompts["changed"][0], len(prompts["clean"]["ids"]) - 1
    layers = record["architecture"]["n_layer"]
    common = {"run_id": record["source"]["run_id"], "step": record["source"]["step"],
              "ids": prompts["clean"]["ids"]}

    def ask(kind, layer, positions, head=0):
        return {**common, "layer": layer, "head": head, "patch": {
            "corrupted_ids": prompts["corrupted"]["ids"], "answers": record["answers"]["ids"], "kind": kind,
            "positions": positions}}

    found = [
        ("resid-embeddings", ask("resid", 0, [changed]), maps["resid"]["margins"][0][changed],
         maps["resid"]["restored"][0][changed]),
        ("resid-last", ask("resid", layers, [last]), maps["resid"]["margins"][layers][last],
         maps["resid"]["restored"][layers][last]),
        ("resid-middle", ask("resid", 1, [last]), maps["resid"]["margins"][1][last], maps["resid"]["restored"][1][last]),
    ]
    rows = maps["outputs"]["rows"]
    for index, row in enumerate(rows):
        kind = "attn" if row.startswith("attention") else "mlp"
        layer = int(row.rsplit(" ", 1)[1])
        found.append((f"{kind}-{layer}", ask(kind, layer, [last]), maps["outputs"]["margins"][index][last],
                      maps["outputs"]["restored"][index][last]))
    heads = record["architecture"]["n_head"]
    for layer in range(layers):
        for head in range(heads):
            found.append((f"head-{layer}-{head}", ask("head", layer, list(range(last + 1)), head),
                          maps["heads"]["margins"][layer][head], maps["heads"]["restored"][layer][head]))
    one = maps["head_by_position"][0]
    found.append(("head-by-position", ask("head", one["layer"], [last], one["head"]), one["margins"][last],
                  one["restored"][last]))
    return found


@pytest.fixture(scope="module")
def printed(saved, tmp_path_factory):
    lab, record = saved
    folder = tmp_path_factory.mktemp("reproduce-programs")
    programs = {}
    for case, request, _, _ in cells(record):
        response = lab.client.post("/api/snippets/patch", json=request)
        assert response.status_code == 200, (case, response.json())
        programs[case] = response.json()
    (folder / "programs.json").write_text(json.dumps({case: answer["code"] for case, answer in programs.items()}))
    (folder / "runner.py").write_text(RUNNER)
    env = {key: value for key, value in os.environ.items() if key != "MODELLAB_DATA"}
    done = subprocess.run(
        [sys.executable, str(folder / "runner.py"), str(folder / "programs.json"), str(folder / "results.json")],
        cwd=SERVER, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert done.returncode == 0, done.stderr
    return programs, json.loads((folder / "results.json").read_text())


def test_every_cells_program_prints_the_saved_maps_numbers(saved, printed):
    _, record = saved
    programs, results = printed
    for case, _, margin, share in cells(record):
        result = results[case]
        assert result["error"] is None, f"{case}:\n{programs[case]['code']}\n{result['error']}"
        out = parse(result["out"])
        assert out["clean margin"] == pytest.approx(record["margins"]["clean"], abs=MARGIN_TOLERANCE), case
        assert out["corrupted margin"] == pytest.approx(record["margins"]["corrupted"], abs=MARGIN_TOLERANCE), case
        assert out["patched margin"] == pytest.approx(margin, abs=MARGIN_TOLERANCE), case
        # A share is a margin's difference over the gap (about 19 here), so its error is smaller still.
        assert out["restored share"] == pytest.approx(share, abs=MARGIN_TOLERANCE), case


def test_the_exact_cells_come_back_exactly_as_the_arithmetic_says(saved, printed):
    """The embeddings at the only changed position and the last block at the last position
    make the corrupted run the clean run there: a share of 1 (phase 1's exactness)."""
    _, results = printed
    for case in ("resid-embeddings", "resid-last"):
        assert parse(results[case]["out"])["restored share"] == pytest.approx(1.0, abs=1e-6), case


def test_the_programs_are_short_import_only_the_lab_and_torch_and_say_how_to_run_them(printed):
    import ast

    programs, _ = printed
    for case, answer in programs.items():
        code = answer["code"]
        tree = ast.parse(code)
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        assert imported <= ALLOWED_IMPORTS, (case, imported)
        assert len(code.splitlines()) <= 30, (case, code)
        assert code.startswith("# In Terminal, from the server folder of this Model lab checkout,")
        assert answer["expects"].startswith("Prints")


@pytest.mark.parametrize(("change", "code"), [
    ({"patch": None}, "bad_patch"),
    ({"patch": {"kind": "resid", "corrupted_ids": [0, 1], "answers": [0, 1], "positions": [0]}}, "bad_patch"),
    ({"layer": 9}, "bad_layer"),
    ({"patch": {"answers": [0, 0]}}, "bad_patch"),
    ({"patch": {"positions": [0, 0]}}, "bad_position"),
    ({"patch": {"positions": [99]}}, "bad_position"),
    ({"patch": {"answers": [0, 10_000]}}, "bad_token"),
    ({"patch": {"kind": "head"}, "head": 7}, "bad_layer"),
])
def test_a_cell_the_map_does_not_have_is_refused(saved, change, code):
    lab, record = saved
    _, request, _, _ = cells(record)[0]
    asked = {**request, **{key: value for key, value in change.items() if key != "patch"}}
    if "patch" in change:
        asked["patch"] = None if change["patch"] is None else {**request["patch"], **change["patch"]}
    response = lab.client.post("/api/snippets/patch", json=asked)
    assert response.status_code == 400 and response.json()["error"]["code"] == code, response.json()
