"""The Hub lesson's first real measurement (`runtime/hub_models/measurement.json`, taken on
the owner's Mac on 21 December 2026), the limits it justifies, the source lock it names
and the web's recorded run. These read committed files only: they run on any computer."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import math
from pathlib import Path

from modellab.config import REPO_ROOT
from modellab.hub_lesson import catalogue, process

LOCK = REPO_ROOT / "runtime" / "hub_models"
MEASUREMENT = json.loads((LOCK / "measurement.json").read_bytes())
FIXTURES = REPO_ROOT / "web" / "src" / "features" / "hubLesson" / "fixtures"
GIB, MIB = 1024**3, 1024**2

# The code whose bytes decide what the record states: the child and what it imports, its
# environment's pins, the supervisor and the module from which it takes the sandbox's base
# rules, the child's environment (including its thread count) and the reaping, the pinned
# manifest, and the Reproduce commands the record says gave the lab's table. Not the routes, the picture
# header or the job folders' guard: they decide which requests start a run, which unit
# tests check, not what a run measures.
MEMBERS = {
    "examples/hub_models/child.py",
    "examples/hub_models/clipseg_segment.py",
    "examples/hub_models/pyproject.toml",
    "examples/hub_models/uv.lock",
    "examples/hub_models/reproduce.json",
    "server/modellab/hub_lesson/process.py",
    "server/modellab/hub_lesson/manifest.json",
    "server/modellab/tuning/chat_process.py",
}


def _relock():
    spec = importlib.util.spec_from_file_location("relock", REPO_ROOT / "scripts" / "relock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finished():
    return [run for run in MEASUREMENT["runs"] if run["state"] == "finished"]


def _rules(runs):
    slowest = max(run["seconds"] for run in runs if run["state"] == "finished")
    highest = max(run["peak_sampled_rss_bytes"] for run in runs)
    return (max(60, math.ceil(3 * slowest / 10) * 10),
            max(2 * GIB, math.ceil(2 * highest / (256 * MIB)) * 256 * MIB))


def test_limits_follow_the_measurement():
    slowest = max(run["seconds"] for run in _finished())
    highest = max(run["peak_sampled_rss_bytes"] for run in MEASUREMENT["runs"])
    deadline, backstop = _rules(MEASUREMENT["runs"])
    assert process.LIMITS.deadline_seconds == deadline == MEASUREMENT["limits"]["deadline_seconds"]
    assert process.LIMITS.rss_backstop_bytes == backstop == MEASUREMENT["limits"]["rss_backstop_bytes"]
    assert process.LIMITS.minimum_available_bytes == backstop == MEASUREMENT["limits"]["minimum_available_bytes"]
    assert process.LIMITS.job_write_bytes == MEASUREMENT["limits"]["job_write_bytes"]
    assert MEASUREMENT["slowest_finished_run"]["seconds"] == slowest
    assert MEASUREMENT["highest_peak"]["bytes"] == highest
    # The independent review's own runs, counted too, give the same limits.
    assert _rules(MEASUREMENT["runs"] + MEASUREMENT["independent_review"]["runs"]) == (deadline, backstop)


def test_the_lock_names_the_plans_members_and_matches_them():
    lock = json.loads((LOCK / "source-hashes.json").read_bytes())
    assert set(lock) == MEMBERS
    for member, digest in lock.items():
        assert hashlib.sha256((REPO_ROOT / member).read_bytes()).hexdigest() == digest, member


def test_measurement_names_the_current_lock():
    """The identity is computed as `scripts/relock.py identity()` does: a change to any
    member changes it, and this test fails until a fresh measurement names the new one."""
    lock = json.loads((LOCK / "source-hashes.json").read_bytes())
    assert MEASUREMENT["source_lock"] == _relock().identity(lock)


def test_the_lock_change_of_25_december_was_measured_again():
    """Locked batch 3 changed chat_process.py (lab-dvy), so the identity moved; the runs in
    `remeasured` were made with the bytes the current identity names, and they leave the
    limits, the example's scores and the stages as recorded."""
    again = MEASUREMENT["remeasured"]
    assert again["measured_on"] == "2026-12-25"
    assert again["source_lock_before"] == "4f9a6dfd7708b230d3ff5f0d037b653ed3d42d6d9b6378937137f0151d9c9fb3"
    assert again["source_lock_measured"] == "fb4881404fb60e2ce0a258c222b8b7f32c77b344083964136c1018fc81c9823c"
    assert again["download"]["model_bytes"] == catalogue.manifest().models[catalogue.CLIPSEG].total_bytes
    runs = again["runs"]
    deadline, backstop = _rules(MEASUREMENT["runs"])
    assert _rules(MEASUREMENT["runs"] + runs) == (deadline, backstop)
    fixture = json.loads((FIXTURES / "recorded-example-run.json").read_bytes())
    example = [run for run in runs if run["picture"] == "example" and run["state"] == "finished"
               and run["phrases"] == ["a cat", "a remote", "a blanket"]]
    assert len(example) >= 3 and all(run["maps_sha256"] == fixture["maps_sha256"] for run in example)
    for run in runs:
        if run["state"] == "finished":
            assert list(run["stages"]) == list(process.STAGES), run["name"]
            assert run["receipt"]["child_exit_confirmed"] is True and run["receipt"]["return_code"] == 0, run["name"]
    assert any(run["state"] == "stopped" for run in runs)


def test_locked_batch_4_was_measured_again_with_a_stop_during_the_model_run():
    """Locked batch 4 changed one hint in process.py, so the identity moved again; the runs in
    `remeasured_batch_4` were made with the bytes the current identity names, from clones of
    the pinned files (no download), and include Stops sent while the child ran the model."""
    again = MEASUREMENT["remeasured_batch_4"]
    assert again["measured_on"] == "2026-12-25"
    assert again["source_lock_before"] == "fb4881404fb60e2ce0a258c222b8b7f32c77b344083964136c1018fc81c9823c"
    assert again["source_lock_measured"] == "685b81c245682012298afb57c3cc914809e865c87e75d60e8aa6919113c97a41"
    _check_remeasured_with_stops(again)


def test_the_lab_cug_change_was_measured_again():
    """lab-cug changed chat_process.py on 29 December 2026, so the identity moved to
    e0f1c846...; the runs in `remeasured_lab_cug` were made with the bytes the current
    identity names, from clones of the pinned files (no download)."""
    again = MEASUREMENT["remeasured_lab_cug"]
    assert again["measured_on"] == "2026-12-29"
    assert again["source_lock_before"] == "685b81c245682012298afb57c3cc914809e865c87e75d60e8aa6919113c97a41"
    assert again["source_lock_measured"] == MEASUREMENT["source_lock"]
    _check_remeasured_with_stops(again)


def test_the_lab_cug_stop_reading_comes_from_runs_of_the_stopped_picture():
    """Which stage a Stop after the weights were mapped fell in is inferred from the
    finished runs of the same picture and phrases as the stopped run (the 4,096 x 4,096
    PNG with four phrases), not from the example's, whose call is shorter and starts
    sooner. The reading first written used the example's runs and put s2's Stop after the
    call (independent review, 29 December 2026)."""
    again = MEASUREMENT["remeasured_lab_cug"]
    runs = again["runs"]
    stopped = [run for run in runs if run["state"] == "stopped" and (run.get("stop") or {}).get("delay_after_weights")]
    kinds = {(run["picture"], tuple(run["phrases"])) for run in stopped}
    assert len(kinds) == 1
    picture, phrases = kinds.pop()
    same = [run for run in runs if run["state"] == "finished" and run["picture"] == picture
            and tuple(run["phrases"]) == phrases and not run["name"].split("/")[1].startswith(("m1-", "s1-"))]
    assert len(same) >= 2
    span = lambda key: (min(run["stages"][key] for run in same), max(run["stages"][key] for run in same))
    (lm0, lm1), (pr0, pr1), (ca0, ca1) = span("load_model"), span("prepare"), span("call")
    begins, ends = lm0 + pr0, lm1 + pr1 + ca1
    # "Inside" must hold however the stages fell: after the latest start of the call and
    # before its earliest end, not merely within the widest span the sentence quotes.
    inside = [lm1 + pr1 < run["stop"]["sent_at_seconds"] - run["stop"]["weights_seen_at_seconds"] < begins + ca0
              for run in stopped]
    sentence = next(line for line in again["found"] if line.startswith("Stop after the weights were mapped"))
    assert f"the call ran from about {begins:.2f} to {ends:.2f} s after the file was mapped" in sentence
    assert all(inside) and "both Stops fell inside the call" in sentence
    assert "inferred, not observed" in sentence


def _check_remeasured_with_stops(again):
    clipseg = catalogue.manifest().models[catalogue.CLIPSEG]
    assert again["files"]["model_bytes"] == clipseg.total_bytes and again["files"]["all_match"] is True
    runs = again["runs"]
    assert _rules(MEASUREMENT["runs"] + runs) == _rules(MEASUREMENT["runs"])
    fixture = json.loads((FIXTURES / "recorded-example-run.json").read_bytes())
    example = [run for run in runs if run["picture"] == "example" and run["state"] == "finished"
               and run["phrases"] == ["a cat", "a remote", "a blanket"]]
    assert len(example) >= 3 and all(run["maps_sha256"] == fixture["maps_sha256"] for run in example)
    for run in runs:
        if run["state"] == "finished":
            assert list(run["stages"]) == list(process.STAGES), run["name"]
            assert run["receipt"]["child_exit_confirmed"] is True and run["receipt"]["return_code"] == 0, run["name"]
    in_model = [run for run in runs if run["state"] == "stopped" and (run.get("stop") or {}).get("delay_after_weights")]
    assert len(in_model) == 2
    for run in in_model:
        assert run["stop"]["stage_seen"] == "running_model" and run["receipt"] == {"child_exit_confirmed": True, "return_code": -15}
    assert again["reproduce"]["exit_code"] == 0 and again["reproduce"]["table_equal_to_the_labs"] is True
    assert again["reproduce"]["scores_equal_to_the_labs"] is True


def test_the_measurement_is_honest_about_its_review_and_its_scope():
    assert MEASUREMENT["measured_on"] == "2026-12-21"
    review = MEASUREMENT["independent_review"]
    assert review["reviewed_on"] == "2026-12-21" and review["runs"] and review["found"]
    # The review measured the code the current identity names; the first measurement named
    # the identity before two members were added (no member's bytes changed).
    assert review["source_lock_measured"] == "2f30608860bfb970617af5b01554bee9dbe3ee030e41f3974b439a4b38500360"
    assert MEASUREMENT["review"].startswith("Reviewed by a second agent on 21 December 2026")
    assert set(MEASUREMENT["machine"]) >= {"operating_system", "cpu_count", "memory_bytes"}
    assert MEASUREMENT["device"] == "cpu"


def test_the_measurement_matches_the_pinned_model():
    clipseg = catalogue.manifest().models[catalogue.CLIPSEG]
    assert MEASUREMENT["download"]["model_bytes"] == clipseg.total_bytes
    weights = next(f for f in clipseg.files if f.name == "model.safetensors")
    assert MEASUREMENT["weights"]["bytes"] == weights.bytes
    types = MEASUREMENT["weights"]["number_types"]
    assert set(types) == {"F32", "I64"} and types["I64"]["values"] == 77 + 197  # the two position-id rows
    assert types["F32"]["values"] * 4 + types["I64"]["values"] * 8 + 8 + MEASUREMENT["weights"]["header_bytes"] \
        == weights.bytes
    assert MEASUREMENT["classes"] == {"tokenizer": "CLIPTokenizerFast", "image_processor": "ViTImageProcessor"}


def test_every_finished_run_stayed_inside_the_limits_it_now_has():
    for run in _finished():
        assert run["seconds"] * 3 <= process.LIMITS.deadline_seconds, run["name"]
        assert run["peak_sampled_rss_bytes"] * 2 <= process.LIMITS.rss_backstop_bytes, run["name"]
        assert list(run["stages"]) == list(process.STAGES), run["name"]


def test_the_web_fixture_is_the_recorded_run():
    fixture = json.loads((FIXTURES / "recorded-example-run.json").read_bytes())
    maps = (FIXTURES / "recorded-example-maps.f32").read_bytes()
    result = fixture["result"]
    assert len(maps) == 3 * 352 * 352 * 4 == 1_486_848
    assert hashlib.sha256(maps).hexdigest() == fixture["maps_sha256"]
    assert result["maps"] is None and result["state"] == "finished"
    assert result["phrases"] == ["a cat", "a remote", "a blanket"] and result["picture"] == "example"
    assert result["limits"] == {"deadline_seconds": process.LIMITS.deadline_seconds,
                                "rss_backstop_bytes": process.LIMITS.rss_backstop_bytes}
    recorded = next(run for run in MEASUREMENT["runs"] if run["name"] == MEASUREMENT["example_statistics"]["run"])
    assert recorded["peak_sampled_rss_bytes"] == result["peak_rss_bytes"]
    assert recorded["stages"] == {s["name"]: round(s["seconds"], 4) for s in result["stages"]}
    # The reply passes the supervisor's own protocol check.
    line = (json.dumps(result["reply"]) + "\n").encode()
    assert process.check_reply(line, 3) == result["reply"]
    # As the route would send it.
    assert base64.b64decode(base64.b64encode(maps)) == maps


def test_the_recorded_statistics_come_from_the_recorded_maps():
    import numpy

    maps = numpy.frombuffer((FIXTURES / "recorded-example-maps.f32").read_bytes(), dtype="<f4").reshape(3, 352, 352)
    for index, row in enumerate(MEASUREMENT["example_statistics"]["phrases"]):
        scores = maps[index]
        at_or_above = scores.astype(numpy.float64) >= 0.5
        assert round(float(scores.max()), 4) == row["highest"]
        assert int(at_or_above.sum()) == row["squares_at_or_above"]
        flat = int(numpy.argmax(scores))
        assert [flat // 352, flat % 352] == row["highest_square"]
