"""The narrow lesson's routes, runs, deletion and reset (lab-6t3, phase 2), through the real app.

Runs train for a few updates of Tiny, so the numbers mean nothing; the paths are what is
checked. No test reads the authored test: where a read is exercised, the lab's items are
replaced by items written here, and the frozen configuration by one written here.
"""

import json
import socket
import time

import pytest

from modellab.evaluation.looks import LookLedger
from modellab.narrow import evaluate, examples, jobs, store

FEW = 6  # development cases each check scores, to keep the tests short


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the narrow lesson tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def narrow(lab):
    found = lab.app.state.narrow
    found._cache["cases"] = found.cases()[:FEW]
    return found


def wait_for(predicate, seconds: float = 120.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timed out waiting")


def finished(lab, run_id):
    return wait_for(lambda: (reply := lab.client.get(f"/api/narrow/runs/{run_id}").json())["state"]
                    not in jobs.RUNNING and reply)


def error(reply) -> dict:
    body = reply.json()["error"]
    assert body["message"] and body["hint"], body
    return body


def test_the_overview_counts_the_sample_and_shows_no_test_word_in_its_rows(lab, narrow):
    reply = lab.client.get("/api/narrow").json()
    assert reply["word_list"] | {"sha256": None} == {"source": "sample", "passages": 82, "words": 1056,
                                                     "offerable": 430, "rare": 626, "sha256": None}
    assert (reply["split"]["test"], reply["split"]["dev"], reply["split"]["train"]) == (130, 65, 235)
    assert [row["kind"] for row in reply["kinds"]] == list(examples.slips.KINDS)
    test_words = set(examples.split(narrow.listed()).test)
    assert reply["first_rows"] and all(row["word"] not in test_words for row in reply["first_rows"])
    assert reply["looks"]["readable"] is True
    assert len(reply["candidates"]) <= 4
    assert "items" not in reply["authored"]


def test_the_overview_shows_no_authored_slip_and_no_slip_near_one(lab, narrow):
    known = lab.client.get("/api/narrow").json()["lines"]["known"]
    assert sum(removal["count"] for removal in known["removals"]) > 0
    development = {case.slip for case in narrow.cases()}
    shown = [pair for removal in known["removals"] for pair in removal["pairs"]] + known["closest"]
    assert all(pair["protected"] in development for pair in shown)
    authored_only = set(jobs.authored.protected_slips()) - development
    text = json.dumps(known)
    assert not any(f'"{slip}"' in text for slip in authored_only)


def test_the_baselines_score_the_rule_and_the_counted_model_on_development(lab, narrow):
    reply = lab.client.get("/api/narrow/baselines").json()
    assert set(reply["arms"]) == {"rule", "counted-new"}
    assert reply["arms"]["rule"]["n"] == FEW and len(reply["cases"]) == FEW


def test_a_short_run_completes_with_a_whole_record(lab, narrow):
    started = lab.client.post("/api/narrow/runs", json={"steps": 100, "seeds": 1, "splits": ["new"]})
    assert started.status_code == 202 and started.json()["state"] == "queued"
    record = finished(lab, started.json()["id"])
    assert record["state"] == "complete", record["error"]
    seed = record["trained"]["new-0"]
    assert [point["step"] for point in seed["curve"]][0] == 0 and seed["curve"][-1]["step"] == 100
    assert seed["curve"][-1]["dev_n"] == FEW and seed["parameters"] == 107_008
    assert 0 < seed["weights_bytes"] <= store.MAX_WEIGHTS_BYTES
    assert set(record["dev"]["arms"]) == {"rule", "counted-new", "held-new-0", "free-new-0"}
    assert record["conditions"]["threads"] >= 1 and record["conditions"]["load_end"] is not None
    listed = lab.client.get("/api/narrow/runs").json()
    assert listed[0]["id"] == record["id"] and listed[0]["trained"] == ["new-0"]
    offered = lab.client.post(f"/api/narrow/runs/{record['id']}/answer", json={"word": "vattery"}).json()
    assert offered["triggers"] and offered["offers"]["rule"] == "battery"
    assert set(offered["offers"]) == {"rule", "counted-new", "held-new-0", "free-new-0"}


def test_stop_ends_between_updates_and_keeps_the_seed_as_stopped(lab, narrow):
    run_id = lab.client.post("/api/narrow/runs", json={"steps": 8000, "seeds": 1, "splits": ["new"]}).json()["id"]
    wait_for(lambda: (lab.client.get(f"/api/narrow/runs/{run_id}").json().get("progress") or {}).get("step"))
    lab.client.post(f"/api/narrow/runs/{run_id}/stop")
    record = finished(lab, run_id)
    assert record["state"] == "stopped" and record["trained"] == {}
    assert record["stopped"]["new-0"]["ended"] == "stopped" and record["stopped"]["new-0"]["curve"]


def test_a_run_left_going_by_a_stopped_lab_reads_ended_by_a_restart(lab, narrow):
    record = {"v": 1, "id": store.new_id(), "created": "2026-12-28T10:00:00+00:00", "state": "training",
              "settings": {}, "seeds": [0], "splits": ["new"], "trained": {}, "candidate": "tiny-2000"}
    narrow.store.write_record(record)
    again = jobs.NarrowLab(lab.data_dir)
    kept = again.store.record(record["id"])
    assert kept["state"] == "left_running" and kept["error"]["code"] == "narrow_restart"


@pytest.mark.parametrize("body, code", [
    ({"seeds": 4}, "narrow_run_refused"), ({"steps": 8001}, "narrow_run_refused"),
    ({"candidate": "huge"}, "narrow_run_refused"), ({"splits": []}, "narrow_run_refused"),
])
def test_refused_limits(lab, narrow, body, code):
    reply = lab.client.post("/api/narrow/runs", json=body)
    assert reply.status_code == 422 and error(reply)["code"] == code


def test_the_routes_refuse_unknown_fields_ids_and_long_words(lab, narrow):
    assert lab.client.post("/api/narrow/runs", json={"splits": ["other"]}).status_code == 422
    assert lab.client.post("/api/narrow/runs", json={"extra": 1}).status_code == 422
    assert lab.client.get("/api/narrow/runs/../../etc").status_code == 404
    assert error(lab.client.get("/api/narrow/runs/nr-20261228-100000000-abcdef"))["code"] == "narrow_run_missing"
    run_id = store.new_id()
    assert lab.client.post(f"/api/narrow/runs/{run_id}/answer", json={"word": "x" * 33}).status_code == 422


def test_a_second_run_is_refused_while_one_trains_and_the_store_has_a_limit(lab, narrow, monkeypatch):
    run_id = lab.client.post("/api/narrow/runs", json={"steps": 8000, "seeds": 1, "splits": ["new"]}).json()["id"]
    second = lab.client.post("/api/narrow/runs", json={"steps": 10, "seeds": 1, "splits": ["new"]})
    assert second.status_code == 409 and error(second)["code"] == "narrow_busy"
    lab.client.post(f"/api/narrow/runs/{run_id}/stop")
    finished(lab, run_id)
    monkeypatch.setattr(jobs, "MAX_RUNS", 1)
    full = lab.client.post("/api/narrow/runs", json={"steps": 10, "seeds": 1, "splits": ["new"]})
    assert full.status_code == 409 and error(full)["code"] == "narrow_runs_full"


STAND_IN = [
    {"id": "t1", "part": "slip", "query": "my car vattery", "slip": "vattery", "word": "battery",
     "kind": "first_key"},
    {"id": "t2", "part": "slip", "query": "spare battrey", "slip": "battrey", "word": "battery", "kind": "swap"},
    {"id": "t3", "part": "clean_rare", "query": "zzqx flurble"},
    {"id": "t4", "part": "nonsense", "query": "qq zz"},
]


def full_run(lab):
    reply = lab.client.post("/api/narrow/runs", json={"steps": 3, "seeds": 3, "splits": ["new", "known"]})
    record = finished(lab, reply.json()["id"])
    assert record["state"] == "complete", record["error"]
    return record["id"]


def test_the_test_is_refused_before_the_settings_are_frozen_and_no_look_is_counted(lab, narrow, monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "FROZEN_FILE", tmp_path / "frozen.json")
    narrow.items = lambda: STAND_IN
    narrow.completion_words = lambda: narrow.split().train[:3]  # never the test words
    run_id = full_run(lab)
    reply = lab.client.post(f"/api/narrow/runs/{run_id}/score", json={"part": "test"})
    assert reply.status_code == 409 and error(reply)["code"] == "narrow_not_frozen"
    assert not (lab.data_dir / "evaluation" / "looks.json").exists()


def test_one_read_counts_a_look_per_case_and_a_second_needs_a_reason(lab, narrow, monkeypatch, tmp_path):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"candidate": {"name": "tiny-2000"}}), encoding="utf-8")
    monkeypatch.setattr(evaluate, "FROZEN_FILE", frozen)
    narrow.items = lambda: STAND_IN
    narrow.completion_words = lambda: narrow.split().train[:3]  # never the test words
    run_id = full_run(lab)
    read = lab.client.post(f"/api/narrow/runs/{run_id}/score", json={"part": "test"})
    assert read.status_code == 200, read.json()
    result = read.json()["test"]
    assert "per_item" not in result and "my car vattery" not in json.dumps(result)
    assert result["scores"]["rule"]["slips"] == {**result["scores"]["rule"]["slips"], "k": 2, "n": 2}
    assert set(result["verdicts"]) >= {"counted-new", "held-new"}
    ledger = LookLedger(lab.data_dir)
    keys = [jobs.case_key(item["query"]) for item in STAND_IN]
    completion = [jobs.case_key(case["prefix"], "complete")
                  for case in jobs.scoring.completion_cases(narrow.completion_words())]
    assert set(ledger.counts(keys)) == {1} and set(ledger.counts(completion)) == {1}
    again = lab.client.post(f"/api/narrow/runs/{run_id}/score", json={"part": "test"})
    assert again.status_code == 409 and error(again)["code"] == "narrow_second_read"
    assert set(ledger.counts(keys)) == {1}
    reasoned = lab.client.post(f"/api/narrow/runs/{run_id}/score", json={"part": "test", "reason": "to show it"})
    assert reasoned.status_code == 200
    reads = reasoned.json()["test_reads"]
    assert len(reads) == 2 and reads[1]["reason"] == "to show it" and set(ledger.counts(keys)) == {2}
    # Deleting the run keeps the count.
    preview = lab.client.get(f"/api/deletions/narrow-run/{run_id}").json()
    deleted = lab.client.post(f"/api/deletions/narrow-run/{run_id}", json={"token": preview["token"]})
    assert deleted.status_code == 200, deleted.json()
    assert run_id not in narrow.store.ids() and set(ledger.counts(keys)) == {2}
