"""`GET /api/hub-lesson/runs/latest` as the run step reads it.

The web's tests draw the run step from `web/src/features/hubLesson/fixtures/standInRun.json`:
this route's real reply after a run of the stand-in child (`hub_lesson_stand_in_child.py`),
with the values that change from run to run (the id, times, seconds, memory and the
scores' base64) replaced by fixed ones. This test keeps the two equal, so a change to the
reply changes the web's tests too. Nothing here is a measurement of CLIPSeg.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from conftest import running_lab
from hub_lesson_support import ended, header, make_runs, png
from modellab.hub_lesson import runs

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "web" / "src" / "features" / "hubLesson" / "fixtures" / "standInRun.json"
HEADERS = ROOT / "web" / "src" / "features" / "hubLesson" / "fixtures" / "requestHeaders.json"
URL = "/api/hub-lesson/runs"
PHRASES = ["a cat", "a remote", "a blanket"]


@pytest.fixture
def lab(tmp_path):
    with running_lab(tmp_path / "data") as lab:
        lab.app.state.hub_runs = make_runs(lab.data_dir, lab.app.state.worker, tmp=tmp_path, bus=lab.app.state.bus)
        yield lab
        try:
            lab.app.state.hub_runs.close()
        except RuntimeError:
            pass


def run(lab) -> dict:
    response = lab.client.post(URL, content=png(), headers={runs.HEADER: header(PHRASES), "Content-Type": "image/png"})
    assert response.status_code == 200, response.text
    ended(lab.app.state.hub_runs)
    reply = lab.client.get(f"{URL}/latest")
    assert reply.status_code == 200
    return reply.json()


def normalised(body: dict) -> dict:
    """The reply with what changes between runs replaced by fixed values."""
    fixed = json.loads(json.dumps(body))
    fixed["id"] = "0" * 32
    fixed["started_at"], fixed["finished_at"] = 1_766_300_000.0, 1_766_300_001.5
    fixed["seconds"], fixed["peak_rss_bytes"], fixed["rss_sample_count"] = 1.25, 20_971_520, 8
    for stage in fixed["stages"]:
        stage["seconds"] = 0.01
    for stage in fixed["reply"]["stages"]:
        stage["seconds"] = 0.01
    fixed["maps"] = "<base64 of 3 × 352 × 352 float32 scores, every one 0.25 from the stand-in>"
    return fixed


def test_latest_says_when_the_run_started_and_ended(lab):
    body = run(lab)
    assert isinstance(body["started_at"], float) and isinstance(body["finished_at"], float)
    assert body["started_at"] <= body["finished_at"]
    assert len(base64.b64decode(body["maps"])) == 3 * 352 * 352 * 4


def test_the_web_tests_use_the_run_routes_real_reply(lab):
    """To write the fixture again, print `normalised(run(lab))` from this test."""
    assert json.loads(FIXTURE.read_text(encoding="utf-8")) == normalised(run(lab)), (
        "GET /api/hub-lesson/runs/latest changed: update web/src/features/hubLesson/fixtures/standInRun.json "
        "and the web type RunResult in the same commit")


@pytest.mark.parametrize("case", json.loads(HEADERS.read_text(encoding="utf-8"))["cases"], ids=lambda case: case["phrases"][0])
def test_the_pages_header_brings_the_phrases_through_as_typed(lab, case):
    """The header exactly as the page writes it (`maskMaths.requestHeader`, checked against
    the same fixture by `maskMaths.test.ts`) starts a run whose phrases read back unchanged."""
    response = lab.client.post(URL, content=png(), headers={runs.HEADER: case["header"], "Content-Type": "image/png"})
    assert response.status_code == 200, response.text
    ended(lab.app.state.hub_runs)
    assert lab.client.get(f"{URL}/latest").json()["phrases"] == case["phrases"]
