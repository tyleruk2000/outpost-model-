"""The distillation screen's plan and a set's kept lines (phase 4, lab-asr.4): both contact nothing.

`POST /api/distil/plan` works a set's plan out with the lab's own code before anything is
sent: its calls, the exact text and body of call 1, its time and disk worked out from the
one recorded set (`lab.SET_TIMES`, checked here against `recorded_set/summary.json`), and
every reason it cannot run in the server's words. `GET /api/distil/sets/{id}/lines` pages a
set's kept lines.
"""

import json
import socket

import pytest

import distil_world as world
from modellab.distil import lab as distil_lab
from modellab.distil import task, topics


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(distil_lab, "authored_test", lambda: world.STAND_IN)

    def refuse(*args, **kwargs):
        raise AssertionError("the distillation lesson tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def test_the_recorded_sets_times_are_the_ones_the_plan_works_from():
    summary = world.summary()
    times = distil_lab.SET_TIMES
    assert times["set_id"] == summary["set_id"]
    timing = summary["timing"]
    assert times["generation_seconds"] == round(timing["generation_seconds"], 2)
    assert times["labelling_seconds"] == round(timing["labelling_seconds"], 2)
    assert times["generation_call_ms"]["median"] == round(timing["generation_lab_ms"]["median"], 1)
    assert times["labelling_call_ms"]["median"] == round(timing["labelling_lab_ms"]["median"], 1)
    assert times["labelling_calls"] == timing["labelling_lab_ms"]["n"]
    assert times["calls"] == timing["generation_lab_ms"]["n"]
    assert times["tokens_per_second"] == round(timing["generation_tokens_per_second"]["median"], 1)
    assert times["load_1m"] == {"min": timing["load_1m"]["min"], "max": timing["load_1m"]["max"]}
    assert times["bytes"] == sum(summary["bytes"].values())
    assert times["model"] == summary["teacher"]["model"] and times["version"] == summary["teacher"]["version"]


def test_the_default_plan_is_worked_out_without_contacting_anything(lab):
    reply = lab.client.post("/api/distil/plan", json={})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    assert body["refusals"] == [] and body["calls"] == 336 and body["lines_asked"] == 3360
    first = body["first_call"]
    assert (first["number"], first["label"], first["style"], first["repeat"]) == \
        (1, "water", "as two or three words in a hurry", 1)
    assert first["prompt"] == task.generation_prompt(task.GENERATION_TEMPLATE, count=10, label="water",
                                                     style="as two or three words in a hurry")
    assert first["body"] == topics.generation_body(body["settings"], topics.planned_calls(body["settings"])[0])
    assert first["body"]["options"]["seed"] == 2
    estimate = body["estimate"]
    # The default plan is the recorded set's plan, so its worked-out figures are close to what it took.
    assert estimate["labelling_calls"] == round(3360 * 1923 / 3360)
    assert estimate["generation_seconds"] == round(336 * 1.8625) and estimate["seconds"] > estimate["generation_seconds"]
    assert estimate["bytes"] == distil_lab.SET_TIMES["bytes"]
    assert body["kept"] == {"sets": 0, "max_sets": 20, "bytes": 0, "max_bytes": 256 * 1024 * 1024}
    # The funnel's steps in the order the code runs them (protect before the teacher labels again).
    assert [step["id"] for step in body["steps"]] == ["plan", "generate", "parse", "exact", "near", "protect",
                                                      "relabel", "balance", "split"]
    assert [step["id"] for step in body["steps"]] == [stage["id"] for stage in world.summary()["stages"]]


@pytest.mark.parametrize("plan, words", [
    ({"repeats": 20}, "a set may make at most 600 calls; this plan makes 840"),
    ({"count": 20, "repeats": 10}, "a set may ask for at most 6,000 lines; this plan asks for 8,400"),
    ({"template": "Write {count} lines about {label}."}, "the prompt must contain {description}"),
])
def test_a_plan_that_cannot_run_says_why_in_the_servers_words_and_has_no_call(lab, plan, words):
    body = lab.client.post("/api/distil/plan", json=plan).json()
    assert words in body["refusals"]
    assert body["first_call"] is None and body["estimate"] is None and body["lines_asked"] is None
    # Starting the same plan is refused with the first of those words, before anything is sent.
    started = lab.client.post("/api/distil/sets", json=plan, headers=world.PAGE)
    assert started.status_code == 422
    assert started.json()["error"]["message"] == f"This plan cannot run: {body['refusals'][0]}"


def test_a_plan_with_a_test_query_in_its_prompt_is_refused_without_naming_the_query(lab, monkeypatch):
    monkeypatch.setattr(topics, "_holds_test_query", lambda template: "boil" in template)
    body = lab.client.post("/api/distil/plan", json={
        "template": "Write {count} queries about {label}: {description}, like boil it."}).json()
    assert body["refusals"] == ["the prompt holds a query of the authored test split, which is never sent to a model"]
    assert "boil" not in json.dumps({key: value for key, value in body.items() if key != "settings"})


def test_a_sets_kept_lines_are_paged_by_split_and_label(lab):
    rows = world.small_rows()
    set_id = world.write_set(lab.data_dir, rows)
    first = lab.client.get(f"/api/distil/sets/{set_id}/lines", params={"limit": 5}).json()
    train = [row for row in rows if row["split"] == "train"]
    assert first["total"] == len(train) and first["kept"] == len(rows) and len(first["lines"]) == 5
    assert [line["text"] for line in first["lines"]] == [row["text"] for row in train[:5]]
    assert set(first["lines"][0]) == {"text", "label", "written_for", "split", "call", "style", "top_p"}
    held = lab.client.get(f"/api/distil/sets/{set_id}/lines",
                          params={"split": "held", "label": "food", "offset": 1, "limit": 200}).json()
    expected = [row["text"] for row in rows if row["split"] == "held" and row["label"] == "food"][1:]
    assert [line["text"] for line in held["lines"]] == expected
    assert lab.client.get(f"/api/distil/sets/{set_id}/lines", params={"label": "weather"}).status_code == 422
    assert lab.client.get(f"/api/distil/sets/{set_id}/lines", params={"limit": 201}).status_code == 422
    missing = lab.client.get("/api/distil/sets/s-20261228-000000000-abcdef/lines")
    assert missing.status_code == 404 and missing.json()["error"]["hint"]
