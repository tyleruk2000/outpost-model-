"""GET /api/remote-run/journey: the path from training here to running there, as the lab's
own list of steps, each with what this lab's records hold (lab-4gh.10, phase 5). Local only."""
from dataclasses import replace
import json
from pathlib import Path
import socket

import pytest

from modellab.remote_run import deploys, export, fixture, journey, mistral_assets, mistral_runs, rules

PATH = "/api/remote-run/journey"
FIXTURES = Path(__file__).resolve().parents[2] / "web" / "src" / "features" / "remoteRun" / "fixtures"


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a remote-run test tried to connect out")
    monkeypatch.setattr(socket.socket, "connect", refuse)


def records(body):
    return {step["id"]: step["record"] for step in body["steps"]}


def test_the_steps_run_in_the_lesson_s_order_and_each_arrow_joins_two_of_them():
    ids = [step["id"] for step in journey.STEPS]
    assert ids == ["download", "train", "export", "check", "upload", "run"]
    assert [(edge["from"], edge["to"]) for edge in journey.EDGES] == list(zip(ids, ids[1:]))
    assert {step["where"] for step in journey.STEPS[:4]} == {"this_computer"}
    assert {step["where"] for step in journey.STEPS[4:]} == {"cloudflare"}


def test_a_fresh_lab_holds_a_record_of_no_step(lab):
    reply = lab.client.get(PATH)
    assert reply.status_code == 200
    body = reply.json()
    assert body["source"] == "server/modellab/remote_run/journey.py"
    assert set(records(body).values()) == {"not_done"}


def test_the_web_fixture_is_the_route_s_whole_reply_on_a_fresh_lab(lab):
    assert lab.client.get(PATH).json() == json.loads((FIXTURES / "journey-fresh.json").read_text(encoding="utf-8"))


def test_an_export_of_the_test_adapter_is_not_counted_as_an_export_of_a_mistral_run(tmp_path):
    export.export(tmp_path, fixture.adapter(), rules.load())
    body = journey.journey(tmp_path)
    assert records(body) == dict(download="not_done", train="not_done", export="test_adapter_only",
                                 check="test_adapter_only", upload="not_done", run="not_done")
    step = next(step for step in body["steps"] if step["id"] == "export")
    assert step["count"] == 0 and step["other"] == 1
    assert step["note"] == ("Only 1 export of the lab's test adapter, which is not a real model; no export of a Mistral run.")


def test_an_export_of_a_mistral_run_is_counted_as_done_and_as_checked(tmp_path):
    made = fixture.adapter()
    export.export(tmp_path, replace(made, source={**made.source, "kind": "mistral_lora", "id": "a" * 32}), rules.load())
    body = journey.journey(tmp_path)
    assert records(body)["export"] == "done" and records(body)["check"] == "done"
    check = next(step for step in body["steps"] if step["id"] == "check")
    assert check["note"] == "1 export of a Mistral run in this lab, each kept only after every check passed."


def test_the_download_and_training_steps_follow_their_own_records(tmp_path, monkeypatch):
    monkeypatch.setattr(mistral_assets, "published", lambda data_dir: "ready")
    monkeypatch.setattr(mistral_runs, "list_runs", lambda data_dir: dict(
        runs=[dict(id="a", steps=[4, 8, 12]), dict(id="b", steps=[])], total=2, unreadable=0))
    body = journey.journey(tmp_path)
    assert records(body)["download"] == "done" and records(body)["train"] == "done"
    train = next(step for step in body["steps"] if step["id"] == "train")
    assert train["count"] == 1 and train["note"] == "1 finished Mistral run with saved steps in this lab."
    monkeypatch.setattr(mistral_assets, "published", lambda data_dir: "changed")
    assert records(journey.journey(tmp_path))["download"] == "changed"


def deploy(created, stand_in, state="deployed"):
    return dict(id="0" * 32, state=state, created_on_account=created, stand_in=stand_in)


@pytest.mark.parametrize(("found", "upload", "run"), [
    ([], "not_done", "not_done"),
    ([deploy(False, False, "failed"), deploy("unknown", False, "interrupted")], "not_done", "not_done"),
    ([deploy(True, True)], "stand_in_only", "stand_in_only"),
    ([deploy(True, True), deploy(True, False, "deleted")], "done", "not_recorded"),
])
def test_only_a_deploy_that_created_a_fine_tune_counts_and_the_stand_in_is_counted_apart(tmp_path, monkeypatch,
                                                                                         found, upload, run):
    monkeypatch.setattr(deploys, "list_records", lambda data_dir: found)
    body = journey.journey(tmp_path)
    assert (records(body)["upload"], records(body)["run"]) == (upload, run)


def test_the_route_reads_nothing_it_is_not_asked_for_and_sends_nothing(lab, monkeypatch):
    from modellab.remote_run import cloudflare

    def refuse(*args, **kwargs):
        raise AssertionError("the journey route made a Cloudflare client")
    monkeypatch.setattr(cloudflare, "real_transport", refuse)
    assert lab.client.get(PATH).status_code == 200
