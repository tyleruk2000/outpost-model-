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

MEMBERS = {
    "examples/hub_models/child.py",
    "examples/hub_models/clipseg_segment.py",
    "examples/hub_models/pyproject.toml",
    "examples/hub_models/uv.lock",
    "server/modellab/hub_lesson/process.py",
    "server/modellab/hub_lesson/manifest.json",
}


def _relock():
    spec = importlib.util.spec_from_file_location("relock", REPO_ROOT / "scripts" / "relock.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _finished():
    return [run for run in MEASUREMENT["runs"] if run["state"] == "finished"]


def test_limits_follow_the_measurement():
    slowest = max(run["seconds"] for run in _finished())
    highest = max(run["peak_sampled_rss_bytes"] for run in MEASUREMENT["runs"])
    deadline = max(60, math.ceil(3 * slowest / 10) * 10)
    backstop = max(2 * GIB, math.ceil(2 * highest / (256 * MIB)) * 256 * MIB)
    assert process.LIMITS.deadline_seconds == deadline == MEASUREMENT["limits"]["deadline_seconds"]
    assert process.LIMITS.rss_backstop_bytes == backstop == MEASUREMENT["limits"]["rss_backstop_bytes"]
    assert process.LIMITS.minimum_available_bytes == backstop == MEASUREMENT["limits"]["minimum_available_bytes"]
    assert process.LIMITS.job_write_bytes == MEASUREMENT["limits"]["job_write_bytes"]
    assert MEASUREMENT["slowest_finished_run"]["seconds"] == slowest
    assert MEASUREMENT["highest_peak"]["bytes"] == highest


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


def test_the_measurement_is_honest_about_its_review_and_its_scope():
    assert MEASUREMENT["measured_on"] == "2026-12-21"
    assert MEASUREMENT["independent_review"] is None
    assert MEASUREMENT["review"] == "Not yet reviewed by a second agent."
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
