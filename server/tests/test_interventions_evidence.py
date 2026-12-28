"""The lab's own runs for "Swap one activation" (lab-asr.5, the recorded example): the copying
task in both forms, seeds 0, 1 and 2, each trained through Train with the lesson's suggestion,
then "Average over 50 pairs" and a map of the pair "Check a pair the lab writes" fills in (with
the probe beside it); and a Small model trained on the built-in sample with Train's defaults,
where three hand-written pairs are checked and "Suggest a corrupted prompt" is tried on each, then
every one-letter change of each clean prompt at least three positions before its last is checked
and the passing change with the largest gap is mapped (the search offers only last-token changes
on that run, whose maps restore at the last position by construction).

The writer trains seven runs, which takes many minutes, so it is `-m slow` and writes
`web/src/features/interventions/interventionsEvidence.json` only with
`MODELLAB_WRITE_INTERVENTIONS_EVIDENCE=1`:

    cd server && MODELLAB_WRITE_INTERVENTIONS_EVIDENCE=1 uv run --offline pytest tests/test_interventions_evidence.py -q -n0 -m slow

The default tests read the committed record: each restored share is worked out again from the
raw margins kept beside it, and each pattern the page and the guide state is read again from
the grids, so an edited number fails.
"""

import json
import os
import time
from pathlib import Path

import pytest

from modellab.interventions import copying, job
from modellab.interventions.metric import restored_share

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "web" / "src" / "features" / "interventions" / "interventionsEvidence.json"
PREFIX = "/api/interventions"
FORMS_SEEDS = [(form, seed) for form in copying.FORMS for seed in (0, 1, 2)]
# Three pairs on the Small sample run: one letter changed in each, so the two prompts have the same
# number of characters (the run's tokeniser reads one character a token).
SAMPLE_PAIRS = [("the kettle full", "the kettle fill"),
                ("You write the important number", "You write the important nimber"),
                ("Being ready is not the same as", "Being ready is not the sane as")]
ABOUT = ("Made by server/tests/test_interventions_evidence.py through the lab's own routes: each run trained "
         "through Train on this computer's processor, then averaged, mapped and checked by the lesson's own code. "
         "One run is one run: these are the lab's own measurements of these runs, not a property of every model. "
         "Remake it with MODELLAB_WRITE_INTERVENTIONS_EVIDENCE=1 and -m slow.")


def _settle(client, ticket, timeout=900):
    from conftest import wait_until

    return wait_until(lambda: (lambda s: s if s["state"] not in ("running", "stopping") else None)(
        client.post(f"{PREFIX}/status", json={"ticket": ticket}).json()), timeout)


def _trained(client, run_id) -> dict:
    run = client.get(f"/api/runs/{run_id}").json()
    keep = ("steps", "learning_rate", "seed", "n_layer", "n_head", "n_embd", "block_size", "batch_size", "warmup_steps")
    return {"settings": {key: run["config"][key] for key in keep}, "validation_loss": run["last_val_loss"],
            "training_loss": run["last_train_loss"]}


def _map_summary(result: dict) -> dict:
    maps = result["maps"]
    return {"margins": result["margins"], "top": result["top"], "answers": result["answers"]["pieces"],
            "resid": {"rows": maps["resid"]["rows"], "margins": maps["resid"]["margins"],
                      "restored": maps["resid"]["restored"]},
            "heads": {"rows": maps["heads"]["rows"], "columns": maps["heads"]["columns"],
                      "margins": maps["heads"]["margins"], "restored": maps["heads"]["restored"]},
            "resid_difference": result["readings"]["resid_difference"],
            "head_difference": result["readings"]["head_difference"],
            "reverse": result["reverse"], "ablations": result["ablations"],
            "probe": None if result["readings"]["probe"] is None else {
                "accuracy": result["readings"]["probe"]["accuracy"], "control": result["readings"]["probe"]["control"]},
            "conditions": result["conditions"]}


def _copying_entry(lab, form, seed, defaults) -> dict:
    from conftest import copying_run
    from test_interventions_copying_job import saved

    load, started = os.getloadavg()[0], time.monotonic()
    run_id, _ = copying_run(lab, {**defaults, **copying.SUGGESTED[form], "seed": seed, "device": "cpu",
                                  "eval_interval": 1_000, "checkpoint_interval": 1_000}, form=form, timeout=3_600)
    seconds = time.monotonic() - started
    client = lab.client
    body = saved(lab, run_id)
    average = _settle(client, client.post(f"{PREFIX}/average", json=body).json()["ticket"])
    assert average["state"] == "ready", average
    result = average["result"]
    pair = copying.check_pair()
    mapped = _settle(client, client.post(f"{PREFIX}/start", json={**body, "clean": pair["clean"],
                                                                   "corrupted": pair["corrupted"]}).json()["ticket"])
    assert mapped["state"] == "ready", mapped
    entry = {"form": form, "seed": seed, **_trained(client, run_id),
             "training": {"seconds": seconds, "load_before": load, "load_after": os.getloadavg()[0]},
             "average": {key: result["average"][key] for key in ("pairs", "usable", "min_usable", "position_labels")}
             | {"resid": {key: result["average"]["resid"][key] for key in ("rows", "mean", "p10", "p90")},
                "heads": {key: result["average"]["heads"][key] for key in ("rows", "columns", "mean", "p10", "p90")},
                "conditions": result["conditions"]},
             "probe": {key: result["probe"][key] for key in ("accuracy", "control", "chance", "label_position", "train",
                                                             "test", "seconds")},
             "check_pair": {"clean": pair["clean"], "corrupted": pair["corrupted"], "usable": mapped["result"]["usable"]}}
    if mapped["result"]["usable"]:
        entry["check_pair"]["map"] = _map_summary(mapped["result"])
    return entry


def _sample_entry(lab, defaults) -> dict:
    from conftest import train_to_completion, wait_for_tokeniser
    from test_interventions_copying_job import saved

    client = lab.client
    dataset = client.post("/api/datasets", json={"name": "Built-in sample", "sources": [{"type": "sample"}]})
    assert dataset.status_code == 200 and dataset.json()["status"] == "ready", dataset.text
    fitted = client.post("/api/tokenisers", json={"dataset_id": dataset.json()["id"], "type": "char"})
    assert fitted.status_code == 200, fitted.text
    wait_for_tokeniser(lab, fitted.json()["id"])
    small = GPT_PRESETS()["small"]
    load, started = os.getloadavg()[0], time.monotonic()
    run_id = train_to_completion(lab, {**defaults, **small, "dataset_id": dataset.json()["id"],
                                       "tokeniser_id": fitted.json()["id"], "device": "cpu"}, timeout=3_600)
    seconds = time.monotonic() - started
    body = saved(lab, run_id)
    pairs = []
    for clean, corrupted in SAMPLE_PAIRS:
        checked = client.post(f"{PREFIX}/check", json={**body, "clean": clean, "corrupted": corrupted}).json()
        suggested = client.post(f"{PREFIX}/suggest", json={**body, "clean": clean}).json()
        found = {"clean": clean, "corrupted": corrupted, "usable": checked["usable"],
                 "failed": [check["name"] for check in checked["checks"] if check["outcome"] == "failed"],
                 "margins": checked.get("margins"), "top": checked.get("top"),
                 "suggestion": {key: suggested["suggestion"][key] for key in ("tried", "changed_top", "largest_gap",
                                                                              "best", "candidates", "threshold")}}
        pairs.append(found)
    offered = next((pair for pair in pairs if pair["suggestion"]["best"] is not None), None)
    entry = {"preset": "small", **_trained(client, run_id),
             "training": {"seconds": seconds, "load_before": load, "load_after": os.getloadavg()[0]}, "pairs": pairs,
             "earlier": [_earlier(client, body, clean) for clean, _ in SAMPLE_PAIRS]}
    picked = next((found for found in entry["earlier"] if found["best"] is not None), None)
    if picked is not None:
        mapped = _settle(client, client.post(f"{PREFIX}/start", json={**body, "clean": picked["clean"],
                                                                       "corrupted": picked["best"]["corrupted"]}).json()["ticket"])
        assert mapped["state"] == "ready", mapped
        entry["earlier_map"] = {"clean": picked["clean"], "corrupted": picked["best"]["corrupted"],
                                "usable": mapped["result"]["usable"]}
        if mapped["result"]["usable"]:
            entry["earlier_map"]["map"] = _map_summary(mapped["result"])
    if offered is not None:
        best = offered["suggestion"]["best"]
        mapped = _settle(client, client.post(f"{PREFIX}/start", json={**body, "clean": offered["clean"],
                                                                       "corrupted": best["text"]}).json()["ticket"])
        assert mapped["state"] == "ready", mapped
        entry["suggested_map"] = {"clean": offered["clean"], "corrupted": best["text"],
                                  "usable": mapped["result"]["usable"]}
        if mapped["result"]["usable"]:
            entry["suggested_map"]["map"] = _map_summary(mapped["result"])
    return entry


# A change at least this many positions before the last, so the map is not the last-token
# change's, which restores 1.000 at the last position by construction (review of phase 5).
EARLIER_GAP = 3


def _earlier(client, body: dict, clean: str) -> dict:
    """Every one-letter change of `clean` (a lower-case letter for another) at a letter at least
    `EARLIER_GAP` positions before the last, through the lesson's own checks; the one with the
    largest margin gap among those that pass every check is kept. Chosen by the checks alone,
    never by a map, as the search is."""
    import string

    last = len(clean) - 1
    tried, failed, passing = 0, {}, []
    for position, letter in enumerate(clean):
        if letter not in string.ascii_lowercase or position > last - EARLIER_GAP:
            continue
        for other in string.ascii_lowercase:
            if other == letter:
                continue
            corrupted = clean[:position] + other + clean[position + 1:]
            checked = client.post(f"{PREFIX}/check", json={**body, "clean": clean, "corrupted": corrupted}).json()
            tried += 1
            for check in checked["checks"]:
                if check["outcome"] == "failed":
                    failed[check["name"]] = failed.get(check["name"], 0) + 1
            if checked["usable"]:
                passing.append({"corrupted": corrupted, "position": position, "gap": checked["margins"]["gap"],
                                "answers": checked["answers"]["pieces"]})
    best = max(passing, key=lambda found: (found["gap"], -found["position"])) if passing else None
    return {"clean": clean, "tried": tried, "passed": len(passing), "failed": failed, "best": best,
            "earlier_gap": EARLIER_GAP}


def GPT_PRESETS() -> dict:
    from modellab.kinds.gpt_kind import GPTKind

    return GPTKind().settings()["presets"]


@pytest.mark.slow
def test_the_evidence_is_made_by_training_through_train(tmp_path):
    from conftest import running_lab
    from modellab.kinds.gpt_kind import GPTKind

    defaults = {field["name"]: field["default"] for field in GPTKind().settings()["fields"]}
    made = {"about": ABOUT, "made_on": time.strftime("%Y-%m-%d"), "cores": os.cpu_count(), "copying": [], "sample": None}
    for form, seed in FORMS_SEEDS:
        with running_lab(tmp_path / f"{form}-{seed}") as lab:
            made["copying"].append(_copying_entry(lab, form, seed, defaults))
    with running_lab(tmp_path / "sample") as lab:
        made["sample"] = _sample_entry(lab, defaults)
    if os.environ.get("MODELLAB_WRITE_INTERVENTIONS_EVIDENCE") == "1":
        EVIDENCE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    kept = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    # Training is deterministic on one machine and thread count; another machine may differ in
    # the last digits, so only what the page states is compared: each run's averaged pattern.
    assert [pattern(entry["average"]["resid"]["mean"]) for entry in kept["copying"]] == \
        [pattern(entry["average"]["resid"]["mean"]) for entry in made["copying"]]


# The committed record.


def evidence() -> dict:
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def pattern(mean) -> list[tuple[int, int]]:
    """The (row, position) cells whose printed mean share is at least `MATTERS` (0.5)."""
    return [(r, c) for r, row in enumerate(mean) for c, value in enumerate(row) if round(value, 3) >= 0.5]


def test_the_record_holds_both_forms_seeds_0_to_2_with_the_suggested_settings():
    kept = evidence()
    assert kept["about"] == ABOUT
    assert [(entry["form"], entry["seed"]) for entry in kept["copying"]] == FORMS_SEEDS
    for entry in kept["copying"]:
        assert entry["settings"]["steps"] == copying.SUGGESTED[entry["form"]]["steps"]
        assert entry["settings"]["learning_rate"] == copying.SUGGESTED[entry["form"]]["learning_rate"]
        assert entry["settings"]["seed"] == entry["seed"] and entry["settings"]["n_layer"] == 2
        assert entry["average"]["pairs"] == copying.AVERAGE_PAIRS
        assert entry["average"]["position_labels"] == copying.position_labels()


def test_every_restored_share_in_the_record_is_its_raw_margins_worked_out_again():
    # The shares and margins are stored as written; working one out again is the same float64
    # division in Python on any machine (no torch, no libm), so it must agree exactly.
    maps = [entry["check_pair"]["map"] for entry in evidence()["copying"] if "map" in entry["check_pair"]]
    sample = evidence()["sample"]
    for key in ("suggested_map", "earlier_map"):
        if sample.get(key, {}).get("map"):
            maps.append(sample[key]["map"])
    assert maps
    for found in maps:
        good, bad = found["margins"]["clean"], found["margins"]["corrupted"]
        for kind in ("resid", "heads"):
            for raw_row, row in zip(found[kind]["margins"], found[kind]["restored"]):
                assert row == [restored_share(m, clean=good, corrupted=bad) for m in raw_row]


def test_the_averaged_maps_are_the_ones_the_guide_and_the_page_describe():
    """What the page's averaged sentences and the guide say of the lab's runs, read from the grids:
    every run restores at the changed position after the embeddings and at the last position after
    the last block (true of any model by construction). Between them, varying-form seeds 0 to 2 all
    still restore at the changed position after block 0; fixed-form seed 0 already restores at the
    last position there, and seeds 1 and 2 restore at no single position after block 0."""
    last = copying.PROMPT_LENGTH - 1
    middle = {("fixed", 0): [(1, last)], ("fixed", 1): [], ("fixed", 2): [],
              ("varying", 0): [(1, copying.CHANGED)], ("varying", 1): [(1, copying.CHANGED)],
              ("varying", 2): [(1, copying.CHANGED)]}
    for entry in evidence()["copying"]:
        assert entry["average"]["usable"] >= entry["average"]["min_usable"], (entry["form"], entry["seed"])
        expected = [(0, copying.CHANGED), *middle[(entry["form"], entry["seed"])], (2, last)]
        assert pattern(entry["average"]["resid"]["mean"]) == expected, (entry["form"], entry["seed"])


def test_the_probe_reads_the_changed_letter_at_its_own_position_in_every_run():
    for entry in evidence()["copying"]:
        accuracy = entry["probe"]["accuracy"]
        assert all(row[copying.CHANGED] >= 0.9 for row in accuracy), (entry["form"], entry["seed"])
        assert max(max(row) for row in entry["probe"]["control"]) < 0.1


def test_the_sample_run_is_small_with_trains_defaults():
    sample = evidence()["sample"]
    small = GPT_PRESETS()["small"]
    assert sample["preset"] == "small"
    assert {key: sample["settings"][key] for key in ("n_layer", "n_head", "n_embd", "block_size", "learning_rate")} == \
        {key: small[key] for key in ("n_layer", "n_head", "n_embd", "block_size", "learning_rate")}
    assert [(pair["clean"], pair["corrupted"]) for pair in sample["pairs"]] == SAMPLE_PAIRS
    for pair in sample["pairs"]:
        assert pair["usable"] == (pair["failed"] == [])
        assert pair["suggestion"]["candidates"] == 20 and pair["suggestion"]["threshold"] == job.TOLD_APART


def test_the_sample_runs_earlier_changes_were_checked_and_the_largest_gap_mapped():
    sample = evidence()["sample"]
    assert [found["clean"] for found in sample["earlier"]] == [clean for clean, _ in SAMPLE_PAIRS]
    for found in sample["earlier"]:
        assert found["earlier_gap"] == EARLIER_GAP and 0 <= found["passed"] <= found["tried"]
        if found["best"] is not None:
            best = found["best"]
            assert best["position"] <= len(found["clean"]) - 1 - EARLIER_GAP and best["gap"] >= job.TOLD_APART
            changed = [i for i, (a, b) in enumerate(zip(found["clean"], best["corrupted"])) if a != b]
            assert changed == [best["position"]] and best["corrupted"][best["position"]].islower()
    picked = next(found for found in sample["earlier"] if found["best"] is not None)
    mapped = sample["earlier_map"]
    assert (mapped["clean"], mapped["corrupted"], mapped["usable"]) == (picked["clean"], picked["best"]["corrupted"], True)
