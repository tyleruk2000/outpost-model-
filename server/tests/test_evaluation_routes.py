"""The evaluation lesson's routes and its wiring into the app (`evaluation/routes.py`), phase 3.

Against the scripted fake Ollama only. One `EvaluationLab` is made at start-up (so a run a
stopped lab left going reads `interrupted`); the model-calling routes need the page's
header; the routes take ids only; the page's report holds no held-out figure and the
held-out check counts every look; Ask again keeps nothing; deletion, reset and shutdown.
"""

import json
import threading
import time

import httpx
import pytest

from conftest import running_lab
from fakes.ollama import DIGEST, FakeOllama
from modellab import reset_data
from modellab.evaluation import runner
from modellab.evaluation.cases import shipped_set
from modellab.evaluation.runner import EvaluationLab
from modellab.hosts import PAGE_HEADER

PAGE = {PAGE_HEADER: "1"}
SET = shipped_set("2026-12-28T00:00:00Z")
EXPECTED = {c["question"]: c["expected"] for c in SET["cases"]}
SMALL = {"kind": "score", "models": ["qwen3:0.6b"], "prompts": ["template", "steps"], "seeds": [1, 2],
         "temperature": 0.7, "cases": "tuning", "first": 12}


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")


def reply(content):
    return {"model": "qwen3:0.6b", "message": {"role": "assistant", "content": content}, "done": True,
            "done_reason": "stop", "prompt_eval_count": 40, "eval_count": 12, "total_duration": 2_000_000_000,
            "load_duration": 1_000_000, "prompt_eval_duration": 10, "eval_duration": 20}


def answer(body):
    """The template prompt's replies copy the angle brackets; the steps prompt is right on odd seeds."""
    if body["messages"][0]["role"] == "user":  # a judge call
        return reply("YES")
    expected = EXPECTED[body["messages"][-1]["content"]]
    if "<number>" in body["messages"][0]["content"]:
        return reply(f"The plants need water.\nAnswer: <{expected}>")
    seed = body["options"]["seed"]
    return reply(f"Step one.\nAnswer: {expected if seed % 2 or expected % 3 else expected + 1}")


@pytest.fixture
def lab(tmp_path):
    with running_lab(tmp_path / "data") as made:
        made.fake = FakeOllama(models=["qwen3:0.6b", "qwen3:1.7b"], script=answer)
        made.app.state.evaluation.transport = httpx.MockTransport(made.fake)
        yield made


def wait_for(lab, run_id, seconds=30):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = lab.client.get(f"/api/evaluation/runs/{run_id}").json()
        if found["state"] not in ("running", "stopping"):
            return found
        time.sleep(0.02)
    raise AssertionError("the run did not end")


def scored(lab, spec=SMALL):
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    assert lab.client.post("/api/evaluation/connect", headers=PAGE).status_code == 200
    started = lab.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": spec}, headers=PAGE)
    assert started.status_code == 202, started.json()
    return wait_for(lab, started.json()["id"])


def setting_of(report, prompt):
    return next(s["id"] for s in report["settings"] if s["prompt"] == prompt)


# ---- wiring ----


def test_one_lab_is_made_at_start_up_and_a_run_left_going_reads_interrupted(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    folder = data / "evaluation" / "runs" / "r-20261228-000000000-abcdef"
    folder.mkdir(parents=True)
    (folder / "plan.json").write_text(json.dumps({"v": 1, "id": folder.name, "kind": "score", "set_id": "garden",
                                                  "spec": {}, "calls": 4, "state": "running"}))
    with running_lab(data) as made:
        lab = made.app.state.evaluation
        assert isinstance(lab, EvaluationLab) and made.client.get("/api/evaluation").status_code == 200
        assert lab.run(folder.name)["state"] == "interrupted"
        assert lab.others() == []  # every feature's accessor answers
        assert lab.replies is made.app.state.evaluation.replies


def test_every_features_accessor_is_asked_and_named(lab, monkeypatch):
    state = lab.app.state
    monkeypatch.setattr(state.knowledge, "busy", lambda: True)
    monkeypatch.setattr(state.gateway_experiments, "running", lambda: {"id": "e"})
    assert state.evaluation.others() == ["a gateway experiment is running", "the knowledge-base lab is working"]
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    lab.client.post("/api/evaluation/connect", headers=PAGE)
    refused = lab.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": SMALL}, headers=PAGE)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "evaluation_shared"


def test_a_gateway_experiment_waits_for_an_evaluation_run(lab, monkeypatch):
    from modellab.app import _shares_ollama
    monkeypatch.setattr(lab.app.state.evaluation, "busy", lambda: "An evaluation run is going")
    assert _shares_ollama(lab.app.state) == "An evaluation run is going"


def test_a_safety_experiment_and_an_evaluation_run_refuse_each_other(lab, monkeypatch):
    """The safety lesson holds the Agents lab's slot, which an evaluation run reads (and
    names); the safety lesson reads the evaluation lab's `busy()`."""
    state = lab.app.state
    monkeypatch.setattr(state.evaluation, "busy", lambda: "An evaluation run is going")
    assert state.agents_safety.others() == "An evaluation run is going"
    monkeypatch.setattr(state.agents, "active", lambda: {"kind": "safety", "state": "running"})
    assert state.evaluation.others() == ["a safety experiment is running"]


def test_the_writer_thread_is_known_to_the_data_reset():
    assert runner.THREAD.startswith(reset_data.WRITER_PREFIXES)
    assert "evaluation" in reset_data.COLLECTIONS


# ---- the guard and ids ----


@pytest.mark.parametrize("path, body", [
    ("/api/evaluation/connect", None),
    ("/api/evaluation/runs", {"set_id": "garden", "spec": SMALL}),
    ("/api/evaluation/runs/r-20261228-000000000-abcdef/resume", None),
    ("/api/evaluation/sets/garden/held-out", {"setting": "x"}),
    ("/api/evaluation/calls/" + "a" * 64 + "/again", {"set_id": "garden"}),
])
def test_every_model_calling_route_needs_the_pages_header(lab, path, body):
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    refused = lab.client.post(path, json=body)
    assert refused.status_code == 403 and refused.json()["error"]["code"] == "page_request_required"
    assert lab.fake.requests == []


def test_planning_reading_and_editing_send_nothing(lab):
    record = scored(lab)
    before = list(lab.fake.requests)
    client = lab.client
    assert client.get("/api/evaluation").status_code == 200
    assert client.get("/api/evaluation/sets/garden").status_code == 200
    assert client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": SMALL}).status_code == 200
    assert client.get(f"/api/evaluation/runs/{record['id']}").status_code == 200
    assert client.get("/api/evaluation/sets/garden/report").status_code == 200
    assert client.get("/api/evaluation/cases-needed", params={"p1": 0.5, "p2": 0.6}).json()["cases"] == 388
    kept = client.get("/api/evaluation/sets/garden").json()
    assert client.put("/api/evaluation/sets/garden", json={**kept, "name": "Mine"}).json()["name"] == "Mine"
    assert client.post("/api/evaluation/sets/garden/generate",
                       json={"template": "two-steps", "seed": 3, "count": 2, "part": "tuning"}).status_code == 200
    assert lab.fake.requests == before


def test_the_routes_take_ids_only(lab):
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    whole = lab.client.post("/api/evaluation/plans", json={"set": SET, "spec": SMALL})
    assert whole.status_code == 422
    assert lab.client.get("/api/evaluation/sets/..%2Fx").status_code in (404, 422)
    assert lab.client.get("/api/evaluation/runs/not-a-run").status_code == 422
    missing = lab.client.post("/api/evaluation/plans", json={"set_id": "nothing", "spec": SMALL})
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "evaluation_set_missing"


@pytest.mark.parametrize("path, method, limit", [
    ("/api/evaluation/sets", "post", 512 * 1024), ("/api/evaluation/sets/garden", "put", 512 * 1024),
    ("/api/evaluation/plans", "post", 64 * 1024), ("/api/evaluation/runs", "post", 64 * 1024),
])
def test_a_body_is_bounded_before_it_is_read_as_json(lab, path, method, limit):
    """A set's body is at most twice the largest set kept, a plan's 64 KiB, refused (413) before
    any of it is parsed; JSON nested too deep or not JSON is refused in the lab's shape."""
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    before = lab.client.get("/api/evaluation").json()["sets"]
    send = getattr(lab.client, method)
    headers = {"content-type": "application/json", **PAGE}
    big = send(path, content=b'{"name": "' + b"a" * limit + b'"}', headers=headers)
    assert big.status_code == 413 and big.json()["error"]["code"] == "evaluation_request_too_large"
    deep = send(path, content=b"[" * 20_000 + b"]" * 20_000, headers=headers)
    assert deep.status_code == 422 and deep.json()["error"]["code"] in ("invalid_request", "evaluation_set_refused")
    broken = send(path, content=b"{not json", headers=headers)
    assert broken.status_code == 422 and "error" in broken.json()
    assert lab.client.get("/api/evaluation").json()["sets"] == before and lab.fake.requests == []


def test_a_judge_prompt_with_a_format_field_is_refused_through_the_route(lab):
    """Phase 2 refuses a judge prompt whose field has a format (`{reply:>99999999}` would grow
    one prompt without bound) or an attribute; through the route too, naming the field."""
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    kept = lab.client.get("/api/evaluation/sets/garden").json()
    shipped = lab.client.get("/api/evaluation").json()["judge_prompts"]
    kept["judge_prompts"] = [{**shipped[0], "text": shipped[0]["text"] + " {reply:>99999999} {0.__class__}"}]
    changed = lab.client.put("/api/evaluation/sets/garden", json=kept)
    assert changed.status_code == 422 and changed.json()["error"]["code"] == "evaluation_set_refused"
    assert "judge_prompts[0].text" in changed.json()["error"]["message"]


# ---- a run, its report and the held-out check ----


def test_a_plan_uses_the_models_last_listed_and_refuses_one_without_a_digest(lab):
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    before = lab.client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": SMALL}).json()
    assert [r["field"] for r in before["refusals"]] == ["models[0]"]  # nothing listed yet
    lab.client.post("/api/evaluation/connect", headers=PAGE)
    plan = lab.client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": SMALL}).json()
    assert plan["refusals"] == [] and plan["calls"] == 48 and plan["spec"]["digests"] == {"qwen3:0.6b": DIGEST}
    lab.fake.models = [{"name": "qwen3:0.6b", "model": "qwen3:0.6b", "size": 1}]  # listed with no digest
    lab.client.post("/api/evaluation/connect", headers=PAGE)
    refused = lab.client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": SMALL}).json()
    assert [r["field"] for r in refused["refusals"]] == ["models[0]"] and "digest" in refused["refusals"][0]["message"]
    started = lab.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": SMALL}, headers=PAGE)
    assert started.status_code == 422 and "digest" in started.json()["error"]["message"]


def test_a_run_and_its_report_carry_stale_not_ok_and_finished(lab):
    record = scored(lab)
    assert record["state"] == "complete" and record["summary"]["held"] == 48 and record["summary"]["stale"] == 0
    assert len(record["lines"]) == 48 and all("scores" in line for line in record["lines"])
    report = lab.client.get("/api/evaluation/sets/garden/report").json()
    assert report["finished"] == {"cases": 12, "planned": 12} and report["held_out_looks"] == 0
    assert report["runs"][0]["stale"] == 0 and report["runs"][0]["not_ok"] == []
    assert "held_out" not in report and all(set(s["parts"]) == {"tuning"} for s in report["settings"])
    steps = setting_of(report, "steps")
    chosen = lab.client.get("/api/evaluation/sets/garden/report",
                            params={"settings": [steps], "focus": [steps], "runs": [record["id"]]}).json()
    assert [s["id"] for s in chosen["settings"]] == [steps] and chosen["settings"][0]["bootstrap"]["shown"]
    # An edited case makes the run's lines for it stale.
    kept = lab.client.get("/api/evaluation/sets/garden").json()
    first = next(c for c in kept["cases"] if c["id"] == record["case_ids"][0])
    first["question"] += " Show your working."
    lab.client.put("/api/evaluation/sets/garden", json=kept)
    again = lab.client.get("/api/evaluation/sets/garden/report").json()
    assert again["runs"][0]["stale"] == 4 and again["finished"]["cases"] == 11
    assert lab.client.get(f"/api/evaluation/runs/{record['id']}").json()["summary"]["stale"] == 4
    bad = lab.client.get("/api/evaluation/sets/garden/report", params={"focus": [steps, steps, steps]})
    assert bad.status_code == 422


def test_one_resample_and_cases_needed(lab):
    scored(lab)
    report = lab.client.get("/api/evaluation/sets/garden/report").json()
    steps = setting_of(report, "steps")
    step = lab.client.get("/api/evaluation/sets/garden/resample", params={"setting": steps, "draw": 3}).json()
    assert step["shown"] and step["draw"] == 3 and len(step["drawn"]) == 12 and step["total"] == 24
    assert lab.client.get("/api/evaluation/sets/garden/resample",
                          params={"setting": "nobody", "draw": 1}).status_code == 404
    assert lab.client.get("/api/evaluation/sets/garden/resample",
                          params={"setting": steps, "draw": 2001}).status_code == 422
    needed = lab.client.get("/api/evaluation/cases-needed", params={"p1": 0.5, "p2": 0.5}).json()
    assert needed["cases"] is None and [w["cases"] for w in needed["width"]][:2] == [5, 10]


def test_the_held_out_check_starts_its_run_then_counts_every_look(lab):
    record = scored(lab)
    steps = setting_of(lab.client.get("/api/evaluation/sets/garden/report").json(), "steps")
    started = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps}, headers=PAGE)
    assert started.status_code == 202 and started.json()["held_out"] is None and started.json()["looks"] == 0
    run = wait_for(lab, started.json()["run"]["id"])
    assert run["state"] == "complete" and run["calls"] == 100
    assert run["spec"]["prompts"] == ["steps"] and run["spec"]["seeds"] == [1]
    # The held-out run's own record shows its calls, never their outcomes.
    assert all("scores" not in line for line in run["lines"]) and run["progress"]["ok"] == 100
    report = lab.client.get("/api/evaluation/sets/garden/report").json()
    assert "held_out" not in report and report["held_out_looks"] == 0
    looked = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps}, headers=PAGE)
    assert looked.status_code == 200 and looked.json()["looks"] == 1
    check = looked.json()["held_out"]
    assert check["held_out"]["n"] == 100 and check["tuning"]["n"] == 12 and check["difference"]["method"] == "newcombe"
    second = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps, "start": False},
                             headers=PAGE)
    assert second.json()["looks"] == 2 and second.json()["run"] is None
    assert lab.client.get("/api/evaluation/sets/garden").json()["held_out_looks"] == 2
    # The counter cannot be lowered from the page.
    kept = lab.client.get("/api/evaluation/sets/garden").json()
    assert lab.client.put("/api/evaluation/sets/garden", json={**kept, "held_out_looks": 0}).json()["held_out_looks"] == 2
    # No held-out reply is shown or asked again outside the check.
    key = next(line["key"] for line in run["lines"])
    shown = lab.client.get(f"/api/evaluation/sets/garden/calls/{key}")
    assert shown.status_code == 409 and shown.json()["error"]["code"] == "evaluation_held_out"
    asked = lab.client.post(f"/api/evaluation/calls/{key}/again", json={"set_id": "garden"}, headers=PAGE)
    assert asked.status_code == 409 and asked.json()["error"]["code"] == "evaluation_held_out"
    assert record["id"] != run["id"]


def held_out_scored(lab):
    """The garden set scored on 12 tuning cases, then its held-out run (no look counted)."""
    scored(lab)
    steps = setting_of(lab.client.get("/api/evaluation/sets/garden/report").json(), "steps")
    started = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps}, headers=PAGE)
    return steps, wait_for(lab, started.json()["run"]["id"])


def test_a_scored_case_keeps_its_part_so_no_held_out_outcome_reaches_the_report(lab):
    """Moving the held-out cases to the tuning part after their run would put their saved
    outcomes in the report with no look counted: refused, naming the cases."""
    held_out_scored(lab)
    kept = lab.client.get("/api/evaluation/sets/garden").json()
    for case in kept["cases"]:
        case["part"] = "tuning" if case["part"] == "held-out" else case["part"]
    moved = lab.client.put("/api/evaluation/sets/garden", json=kept)
    assert moved.status_code == 422 and moved.json()["error"]["code"] == "evaluation_part_scored"
    assert "h001" in moved.json()["error"]["message"] and "look" in moved.json()["error"]["message"]
    # A scored tuning case keeps its part too (its outcome has been seen).
    kept = lab.client.get("/api/evaluation/sets/garden").json()
    scored_tuning = lab.client.get("/api/evaluation/sets/garden/report").json()["runs"][0]
    first = next(c for c in kept["cases"] if c["part"] == "tuning")
    first["part"] = "held-out"
    assert lab.client.put("/api/evaluation/sets/garden", json=kept).status_code == 422
    # A case never scored may still move.
    kept = lab.client.get("/api/evaluation/sets/garden").json()
    unscored = [c for c in kept["cases"] if c["part"] == "tuning"][-1]
    unscored["part"] = "held-out"
    assert lab.client.put("/api/evaluation/sets/garden", json=kept).status_code == 200
    report = lab.client.get("/api/evaluation/sets/garden/report").json()
    assert report["held_out_looks"] == 0 and scored_tuning["held"] == 48
    assert all(set(s["parts"]) == {"tuning"} and s["rate"]["n"] == 12 for s in report["settings"])


def test_a_held_out_reply_cannot_be_scored_again_as_a_tuning_case_in_any_set(lab):
    """A held-out case deleted and its question added again as a tuning case, or copied into
    another set's tuning cases, has the same key with the same setting: the plan refuses it,
    since the saved held-out reply would answer it uncounted."""
    _, run = held_out_scored(lab)
    kept = lab.client.get("/api/evaluation/sets/garden").json()
    h001 = next(c for c in kept["cases"] if c["id"] == "h001")
    kept["cases"] = [c for c in kept["cases"] if c["id"] != "h001"]
    assert lab.client.put("/api/evaluation/sets/garden", json=kept).status_code == 200
    kept = lab.client.get("/api/evaluation/sets/garden").json()
    kept["cases"].append({"id": "t900", "question": h001["question"], "expected": h001["expected"],
                          "kind": "number", "part": "tuning"})
    assert lab.client.put("/api/evaluation/sets/garden", json=kept).status_code == 200
    spec = {**SMALL, "prompts": ["steps"], "seeds": [1], "cases": ["t900"], "first": None}
    plan = lab.client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": spec}).json()
    assert [r["field"] for r in plan["refusals"]] == ["cases"] and "t900" in plan["refusals"][0]["message"]
    started = lab.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": spec}, headers=PAGE)
    assert started.status_code == 422
    # Another set that copies the held-out question into its tuning cases.
    garden = lab.client.get("/api/evaluation/sets/garden").json()
    other = lab.client.post("/api/evaluation/sets", json={
        "name": "Copied", "prompts": garden["prompts"],
        "cases": [{"id": "t001", "question": h001["question"], "expected": h001["expected"], "kind": "number",
                   "part": "tuning"}]}).json()
    refused = lab.client.post("/api/evaluation/plans", json={"set_id": other["id"], "spec": {
        **spec, "cases": "tuning"}}).json()
    assert [r["field"] for r in refused["refusals"]] == ["cases"]
    assert all(line["part"] == "held-out" for line in run["lines"])


def test_a_line_planned_as_held_out_stays_out_of_the_report_whatever_the_set_says_now(lab):
    """Belt and braces for a set changed outside the lab (or between a run's plan and its
    record): the line records its case's part, and a held-out line is never in the report,
    the run view, the call view or Ask again."""
    _, run = held_out_scored(lab)
    path = lab.app.state.data_dir / "evaluation" / "sets" / "garden.json"
    kept = json.loads(path.read_text())
    for case in kept["cases"]:
        case["part"] = "tuning"
    path.write_text(json.dumps(kept))
    report = lab.client.get("/api/evaluation/sets/garden/report").json()
    assert all(s["rate"]["n"] == 12 for s in report["settings"])
    view = lab.client.get(f"/api/evaluation/runs/{run['id']}").json()
    assert all("scores" not in line for line in view["lines"])
    key = run["lines"][0]["key"]
    assert lab.client.get(f"/api/evaluation/sets/garden/calls/{key}").status_code == 409
    asked = lab.client.post(f"/api/evaluation/calls/{key}/again", json={"set_id": "garden"}, headers=PAGE)
    assert asked.status_code == 409 and asked.json()["error"]["code"] == "evaluation_held_out"


def test_the_held_out_check_refuses_a_setting_not_scored_and_one_whose_model_changed(lab):
    scored(lab)
    unknown = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": "x|y|0.7"}, headers=PAGE)
    assert unknown.status_code == 404
    steps = setting_of(lab.client.get("/api/evaluation/sets/garden/report").json(), "steps")
    nothing = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps, "start": False},
                              headers=PAGE)
    assert nothing.status_code == 409 and nothing.json()["error"]["code"] == "evaluation_held_out_unscored"
    lab.fake.models = [{"name": "qwen3:0.6b", "model": "qwen3:0.6b", "digest": "e" * 64, "size": 1}]
    changed = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps}, headers=PAGE)
    assert changed.status_code == 409 and changed.json()["error"]["code"] == "evaluation_digest_changed"
    assert lab.client.get("/api/evaluation/sets/garden").json()["held_out_looks"] == 0


def test_resuming_a_stopped_held_out_run_keeps_the_model_it_was_chosen_with(lab):
    """Resume plans again with the models as Ollama lists them now; for a held-out run that
    must still be the digest the setting was scored with on the tuning cases, as the
    held-out check's own start requires, or its calls would be another model's."""
    scored(lab)
    steps = setting_of(lab.client.get("/api/evaluation/sets/garden/report").json(), "steps")
    gate = Gate(3)
    lab.fake.script = gate
    started = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps}, headers=PAGE)
    assert started.status_code == 202
    run_id = started.json()["run"]["id"]
    assert gate.entered.wait(30)
    lab.client.post(f"/api/evaluation/runs/{run_id}/stop", headers=PAGE)
    gate.release.set()
    assert wait_for(lab, run_id)["state"] == "stopped"
    lab.fake.models = [{"name": "qwen3:0.6b", "model": "qwen3:0.6b", "digest": "e" * 64, "size": 1}]
    lab.client.post("/api/evaluation/connect", headers=PAGE)
    refused = lab.client.post(f"/api/evaluation/runs/{run_id}/resume", headers=PAGE)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "evaluation_digest_changed"
    assert lab.client.get("/api/evaluation/sets/garden").json()["held_out_looks"] == 0


def test_ask_again_sends_one_call_and_keeps_nothing(lab):
    record = scored(lab)
    line = next(line for line in record["lines"] if line["prompt"] == "steps")
    cell = lab.client.get(f"/api/evaluation/sets/garden/calls/{line['key']}").json()
    assert cell["reply"].startswith("Step one.") and cell["current"] is True and cell["kept"] is True
    store = lab.client.get("/api/evaluation").json()["store"]
    chats = len(lab.fake.chats)
    asked = lab.client.post(f"/api/evaluation/calls/{line['key']}/again", json={"set_id": "garden"}, headers=PAGE)
    assert asked.status_code == 200, asked.json()
    found = asked.json()
    assert len(lab.fake.chats) == chats + 1 and found["same"] is True and found["kept"] is False
    assert found["again"]["reply"] == cell["reply"] and found["again"]["scores"] == line["scores"]
    assert lab.fake.chats[-1]["options"]["seed"] == line["seed"]
    # The reply went into no run's results and not into the store.
    assert lab.client.get("/api/evaluation").json()["store"] == store
    assert len(lab.client.get(f"/api/evaluation/runs/{record['id']}").json()["lines"]) == 48
    assert [r["id"] for r in lab.client.get("/api/evaluation").json()["runs"]] == [record["id"]]
    # Asked again when the model replies differently: the bytes are compared.
    lab.fake.script = lambda body: reply("Something else.\nAnswer: 1")
    other = lab.client.post(f"/api/evaluation/calls/{line['key']}/again", json={"set_id": "garden"},
                            headers=PAGE).json()
    assert other["same"] is False and other["saved"]["reply"] == cell["reply"]
    missing = lab.client.post(f"/api/evaluation/calls/{'b' * 64}/again", json={"set_id": "garden"}, headers=PAGE)
    assert missing.status_code == 404


def test_resume_and_a_judge_run_through_the_routes(lab):
    record = scored(lab)
    lab.client.post("/api/evaluation/connect", headers=PAGE)
    judge = {"kind": "judge", "source_run": record["id"], "model": "qwen3:1.7b", "replies": 6, "pairs": 2,
             "seeds": [1]}
    plan = lab.client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": judge}).json()
    assert plan["refusals"] == [] and plan["kind"] == "judge"
    started = lab.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": judge}, headers=PAGE)
    run = wait_for(lab, started.json()["id"])
    found = lab.client.get(f"/api/evaluation/runs/{run['id']}/judge").json()
    assert found["model"] == "qwen3:1.7b" and found["prompts"]
    assert lab.client.get(f"/api/evaluation/runs/{record['id']}/judge").status_code == 409
    refused = lab.client.post(f"/api/evaluation/runs/{record['id']}/resume", headers=PAGE)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "evaluation_resume"


# ---- deletion, reset and shutdown ----


class Gate:
    """Holds the chat call numbered `at` until released."""

    def __init__(self, at):
        self.at, self.count = at, 0
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self, body):
        self.count += 1
        if self.count == self.at:
            self.entered.set()
            assert self.release.wait(30)
        return answer(body)


def test_deletion_refuses_while_a_run_is_going_and_removes_a_set_with_its_runs_and_replies(lab):
    record = scored(lab)
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})  # garden-2: the same questions
    gate = Gate(2)
    lab.fake.script = gate
    started = lab.client.post("/api/evaluation/runs", json={"set_id": "garden-2", "spec": {**SMALL, "seeds": [3]}},
                              headers=PAGE).json()
    assert gate.entered.wait(10)
    preview = lab.client.get("/api/deletions/evaluation/set.garden").json()
    assert preview["blocked"] and preview["working"] == "An evaluation run is going"
    refused = lab.client.post("/api/deletions/evaluation/set.garden", json={"token": preview["token"]})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "deletion_busy"
    gate.release.set()
    wait_for(lab, started["id"])
    rows = {row["id"]: row for row in lab.client.get("/api/deletions/evaluation").json()}
    assert {"set.garden", "replies.garden", "set.garden-2", "replies.garden-2", "replies"} <= set(rows)
    store = lab.app.state.evaluation.replies
    before = store.sizes()["replies"]
    preview = lab.client.get("/api/deletions/evaluation/set.garden").json()
    kinds = [item["kind"] for item in preview["items"]]
    assert kinds.count("evaluation run") == 1 and kinds[-1] == "evaluation set"
    assert kinds.count("saved evaluation reply") == 48  # its own: garden-2's run asked seed 3 only
    done = lab.client.post("/api/deletions/evaluation/set.garden", json={"token": preview["token"]})
    assert done.status_code == 200 and done.json()["replies_removed"] == 48
    assert store.sizes()["replies"] == before - 48  # the lab's one store knows
    assert lab.client.get("/api/evaluation/sets/garden").status_code == 404
    assert lab.client.get(f"/api/evaluation/runs/{record['id']}").status_code == 404
    assert (lab.data_dir / "evaluation" / "sets" / "garden.json").exists() is False
    # The whole store.
    preview = lab.client.get("/api/deletions/evaluation/replies").json()
    lab.client.post("/api/deletions/evaluation/replies", json={"token": preview["token"]})
    assert store.sizes()["replies"] == 0 and lab.client.get("/api/evaluation").json()["store"]["replies"] == 0
    assert lab.client.get("/api/deletions/evaluation/set.nothing").status_code == 404
    assert lab.client.get("/api/deletions/evaluation/other.garden-2").status_code == 404


def test_a_data_reset_waits_for_a_run_and_the_store_counts_afresh_afterwards(lab):
    from test_reset_data import PHRASE

    scored(lab)
    assert lab.app.state.evaluation.replies.sizes()["replies"] == 48
    gate = Gate(1)
    lab.fake.script = gate
    started = lab.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": {**SMALL, "seeds": [4]}},
                              headers=PAGE).json()
    assert gate.entered.wait(10)
    plan = lab.client.get("/api/settings/reset-preview").json()
    assert "evaluation" in {entry["path"] for entry in plan["entries"]}
    busy = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert busy.status_code == 409 and busy.json()["error"]["code"] == "reset_busy"
    gate.release.set()
    wait_for(lab, started["id"])
    plan = lab.client.get("/api/settings/reset-preview").json()
    done = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert done.status_code == 200, done.text
    assert not (lab.data_dir / "evaluation").exists()
    overview = lab.client.get("/api/evaluation").json()
    assert overview["store"]["replies"] == 0 and overview["sets"] == [] and overview["runs"] == []
    assert overview["listed"] is None


def test_storage_names_the_lessons_folder_and_lists_its_records(lab):
    scored(lab)
    rest = {row["id"]: row for row in lab.client.get("/api/storage").json()["rest"]}
    assert rest["evaluation"]["name"] == reset_data.COLLECTIONS["evaluation"] and rest["evaluation"]["bytes"] > 0
    rows = lab.client.get("/api/deletions/evaluation").json()
    assert [row["id"] for row in rows] == ["set.garden", "replies.garden", "replies"]
    assert rows[0]["name"].startswith("Evaluation set Garden watering (garden)") and rows[0]["used_by"] == []
    # The set, its one run and its replies are all of it but the lab-wide record of looks and
    # tuning runs (`looks.json`), which no deletion removes and the folder's row still counts.
    looks = (lab.data_dir / "evaluation" / "looks.json").stat().st_size
    assert rows[0]["bytes"] + looks == rest["evaluation"]["bytes"]


def test_shutdown_sends_no_call_afterwards_and_ends_the_thread(tmp_path):
    gate = Gate(2)
    fake = FakeOllama(models=["qwen3:0.6b"], script=gate)
    with running_lab(tmp_path / "data") as made:
        evaluation = made.app.state.evaluation
        evaluation.transport = httpx.MockTransport(fake)
        made.client.post("/api/evaluation/sets", json={"from": "garden"})
        made.client.post("/api/evaluation/connect", headers=PAGE)
        started = made.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": SMALL},
                                   headers=PAGE).json()
        assert gate.entered.wait(10)
        thread = evaluation._thread
        releaser = threading.Timer(0.3, gate.release.set)
        releaser.start()
    releaser.join()
    assert not thread.is_alive() and evaluation._closed
    assert len(fake.chats) == 2  # the call in flight finished; nothing was sent after it
    assert EvaluationLab(tmp_path / "data").run(started["id"])["state"] == "stopped"


def _stopped_judge_run(lab):
    record = scored(lab)
    lab.client.post("/api/evaluation/connect", headers=PAGE)
    judge = {"kind": "judge", "source_run": record["id"], "model": "qwen3:1.7b", "replies": 6, "pairs": 0,
             "seeds": [1]}
    gate = Gate(2)
    lab.fake.script = gate
    started = lab.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": judge}, headers=PAGE)
    assert started.status_code == 202, started.json()
    run_id = started.json()["id"]
    assert gate.entered.wait(30)
    lab.client.post(f"/api/evaluation/runs/{run_id}/stop", headers=PAGE)
    gate.release.set()
    assert wait_for(lab, run_id)["state"] == "stopped"
    return run_id


def test_resuming_a_judge_run_keeps_its_judge_model(lab):
    """Review of phase 5: a resumed judge run continues the same judge. With the judge model
    pulled again under its name, its verdicts would be another model's: refused, as a
    held-out run's resume is."""
    run_id = _stopped_judge_run(lab)
    lab.fake.models = [{"name": "qwen3:1.7b", "model": "qwen3:1.7b", "digest": "e" * 64, "size": 1},
                       {"name": "qwen3:0.6b", "model": "qwen3:0.6b", "digest": DIGEST, "size": 1}]
    refused = lab.client.post(f"/api/evaluation/runs/{run_id}/resume", headers=PAGE)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "evaluation_digest_changed"


def test_resuming_a_judge_run_keeps_its_judge_prompts(lab):
    """And with a judge prompt's text edited since, the resumed run would ask another question."""
    run_id = _stopped_judge_run(lab)
    garden = lab.client.get("/api/evaluation/sets/garden").json()
    from modellab.evaluation.cases import garden as shipped

    judge_prompts = json.loads(json.dumps(shipped()["judge_prompts"]))
    judge_prompts[0]["text"] = "Look closely. " + judge_prompts[0]["text"]
    changed = lab.client.put("/api/evaluation/sets/garden", json={**garden, "judge_prompts": judge_prompts})
    assert changed.status_code == 200, changed.json()
    refused = lab.client.post(f"/api/evaluation/runs/{run_id}/resume", headers=PAGE)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "evaluation_judge_changed"
    # Put back as it was, the run resumes.
    lab.fake.script = answer
    back = lab.client.put("/api/evaluation/sets/garden", json={**garden, "judge_prompts": shipped()["judge_prompts"]})
    assert back.status_code == 200, back.json()
    resumed = lab.client.post(f"/api/evaluation/runs/{run_id}/resume", headers=PAGE)
    assert resumed.status_code == 202, resumed.json()
    wait_for(lab, resumed.json()["id"])
