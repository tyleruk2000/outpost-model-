"""The web fixture for the evaluation screen (lab-asr.1 phase 3), made by the lab's own server code.

Every reply in `web/src/features/evaluation/evaluationFixture.json` is made here through the
real routes, with the runner's real calls (the Gateway's `upstream.send`) in front of the
tests' scripted stand-in for Ollama (`fakes/ollama.py`, in process). Its replies are written
by hand (`evaluation_script.answer`, which the end-to-end stand-in answers with too: the
template prompt's replies copy the angle brackets, the steps prompt's are right except at even seeds on cases whose answer is a
multiple of 3, the judge says YES to everything), so no outcome, count or time in it is a
real model's and no claim may be made from them. The plans, refusals, runs, reports,
held-out looks, Ask again, the judge's report and the deletion catalogue are the code's own.

Without `MODELLAB_WRITE_EVALUATION_FIXTURE=1` everything is made again and compared with the
saved file: the same facts (states, counts, outcomes, refusals, intervals; the stand-in is
deterministic) and the same field names everywhere the screen reads. Times, ids and dates
are not compared. With it the file is written again:

    cd server && MODELLAB_WRITE_EVALUATION_FIXTURE=1 uv run --offline pytest tests/test_evaluation_fixture.py -q -n0
"""

import json
import os
import socket
from pathlib import Path

import httpx
import pytest

from conftest import running_lab
from fakes.ollama import FakeOllama
from modellab.evaluation import store as reply_store
from test_evaluation_routes import PAGE, SMALL, Gate, answer, setting_of, wait_for

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "evaluation" / "evaluationFixture.json"
ABOUT = ("Made by the lab's own server code (server/tests/test_evaluation_fixture.py) through its real routes, with "
         "the runner's real calls in front of the tests' scripted stand-in for Ollama: every reply was written by "
         "hand (the template prompt's replies copy the angle brackets, the steps prompt's are wrong at even seeds on "
         "cases whose answer is a multiple of 3, the judge says YES to everything), so no outcome, count or time here "
         "is a real model's. The plans, refusals, runs, reports, held-out looks, Ask again, the judge's report and "
         "the deletion catalogue are the code's own output. Remake it with MODELLAB_WRITE_EVALUATION_FIXTURE=1.")
FIRST_LOOK = {"kind": "score", "models": ["qwen3:0.6b"], "prompts": ["template"], "seeds": [1], "temperature": 0.7,
              "cases": "tuning", "first": 10}
TOO_LARGE = {"kind": "score", "models": ["qwen3:0.6b", "qwen3:1.7b"], "prompts": ["template", "example-line", "steps",
             "leaky"], "seeds": [1, 2, 3, 4, 5], "temperature": 0.7, "cases": "tuning"}


@pytest.fixture(autouse=True)
def no_connections(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")

    def refuse(*args, **kwargs):
        raise AssertionError("the evaluation fixture tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _error(response) -> dict:
    return {"status": response.status_code, "body": response.json()}


def _make(lab, fake) -> dict:
    client = lab.client
    get = lambda path, **params: client.get(path, params=params).json()  # noqa: E731
    out = {"about": ABOUT, "made_with": "the scripted stand-in for Ollama, in process", "real_model": False}
    out["overview_empty"] = get("/api/evaluation")
    out["set"] = client.post("/api/evaluation/sets", json={"from": "garden"}).json()
    out["plan_not_listed"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": SMALL}).json()
    out["connect"] = client.post("/api/evaluation/connect", headers=PAGE).json()
    out["plan_first_look"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": FIRST_LOOK}).json()
    out["plan"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": SMALL}).json()
    out["plan_too_large"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": TOO_LARGE}).json()
    out["no_page_header"] = _error(client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": SMALL}))

    # A run seen going (held at its fifth call), then complete.
    gate = Gate(5)
    fake.script = gate
    out["run_started"] = client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": SMALL},
                                     headers=PAGE).json()
    assert gate.entered.wait(10)
    out["run_going"] = get(f"/api/evaluation/runs/{out['run_started']['id']}")
    out["overview_going"] = get("/api/evaluation")
    out["busy"] = _error(client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": FIRST_LOOK},
                                     headers=PAGE))
    gate.release.set()
    run_id = out["run_started"]["id"]
    out["run_complete"] = wait_for(lab, run_id)

    out["report"] = get("/api/evaluation/sets/garden/report")
    steps, template = setting_of(out["report"], "steps"), setting_of(out["report"], "template")
    out["report_focus"] = get("/api/evaluation/sets/garden/report", focus=[steps, template])
    out["resample"] = get("/api/evaluation/sets/garden/resample", setting=steps, draw=1)
    out["cases_needed"] = get("/api/evaluation/cases-needed", p1=0.5, p2=0.6)
    line = next(x for x in out["run_complete"]["lines"] if x["prompt"] == "template")
    out["call"] = get(f"/api/evaluation/sets/garden/calls/{line['key']}")
    out["again"] = client.post(f"/api/evaluation/calls/{line['key']}/again", json={"set_id": "garden"},
                               headers=PAGE).json()

    # The held-out check: nothing scored there yet, so its run starts; then the look is counted.
    out["held_out_unscored"] = _error(client.post("/api/evaluation/sets/garden/held-out",
                                                  json={"setting": steps, "start": False}, headers=PAGE))
    out["held_out_started"] = client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps},
                                          headers=PAGE).json()
    out["held_out_run"] = wait_for(lab, out["held_out_started"]["run"]["id"])
    out["held_out_look"] = client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps},
                                       headers=PAGE).json()

    # A judge run on the scoring run.
    judge = {"kind": "judge", "source_run": run_id, "model": "qwen3:1.7b", "replies": 10, "pairs": 3}
    out["judge_plan"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": judge}).json()
    started = client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": judge}, headers=PAGE).json()
    out["judge_run"] = wait_for(lab, started["id"])
    out["judge_report"] = get(f"/api/evaluation/runs/{started['id']}/judge")

    # A run stopped after its call in flight, then resumed; and one Ollama refused.
    gate = Gate(3)
    fake.script = gate
    more = {**SMALL, "seeds": [3], "first": 6}
    stopping = client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": more}, headers=PAGE).json()
    assert gate.entered.wait(10)
    out["stop"] = client.post(f"/api/evaluation/runs/{stopping['id']}/stop").json()
    gate.release.set()
    out["run_stopped"] = wait_for(lab, stopping["id"])
    resumed = client.post(f"/api/evaluation/runs/{stopping['id']}/resume", headers=PAGE).json()
    out["run_resumed"] = wait_for(lab, resumed["id"])
    fake.script = lambda body: httpx.Response(500, json={"error": "the model failed to load"})
    failing = client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": {**more, "seeds": [4]}},
                          headers=PAGE).json()
    out["run_failed"] = wait_for(lab, failing["id"])
    fake.script = answer

    out["overview"] = get("/api/evaluation")
    out["set_after"] = get("/api/evaluation/sets/garden")
    out["storage"] = get("/api/deletions/evaluation")
    out["deletion_preview"] = get("/api/deletions/evaluation/replies.garden")

    # The states the screen must show that the path above does not reach (phase 3 review).
    # Each plan refusal: a model listed without a digest, several settings on the held-out
    # cases, a case's question copied into a prompt, and a tuning case asking a held-out question.
    listed = fake.models
    fake.models = [{"name": "qwen3:0.6b", "model": "qwen3:0.6b", "size": 1}]
    client.post("/api/evaluation/connect", headers=PAGE)
    out["plan_no_digest"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": SMALL}).json()
    fake.models = listed
    client.post("/api/evaluation/connect", headers=PAGE)
    out["plan_held_out_settings"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": {
        **SMALL, "cases": "held-out", "seeds": [1], "first": None}}).json()
    kept = get("/api/evaluation/sets/garden")
    moved = json.loads(json.dumps(kept))
    next(c for c in moved["cases"] if c["id"] == "h001")["part"] = "tuning"
    out["part_scored"] = _error(client.put("/api/evaluation/sets/garden", json=moved))
    # A tuning case asking what held-out case h001 asked (h001 taken out first).
    h001 = next(c for c in kept["cases"] if c["id"] == "h001")
    copied = {**kept, "cases": [c for c in kept["cases"] if c["id"] != "h001"]}
    client.put("/api/evaluation/sets/garden", json=copied)
    copied = get("/api/evaluation/sets/garden")
    copied["cases"].append({"id": "t900", "question": h001["question"], "expected": h001["expected"],
                            "kind": "number", "part": "tuning"})
    client.put("/api/evaluation/sets/garden", json=copied)
    out["plan_from_held_out"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": {
        **SMALL, "prompts": ["steps"], "seeds": [1], "cases": ["t900"], "first": None}}).json()
    # A scored tuning case edited: its run's lines for it are stale in the report.
    edited = get("/api/evaluation/sets/garden")
    first = next(c for c in edited["cases"] if c["id"] == out["run_complete"]["case_ids"][0])
    first["question"] += " Show your working."
    client.put("/api/evaluation/sets/garden", json=edited)
    out["report_stale"] = get("/api/evaluation/sets/garden/report", runs=[run_id])
    # Too few cases for an interval: the stopped run alone.
    out["report_too_few"] = get("/api/evaluation/sets/garden/report", runs=[stopping["id"]])
    leaky = get("/api/evaluation/sets/garden")
    leaky["prompts"].append({"id": "copied", "examples": [],
                             "system": f"Example: {leaky['cases'][1]['question']}\nAnswer: <number>"})
    assert client.put("/api/evaluation/sets/garden", json=leaky).status_code == 200
    out["plan_copied_question"] = client.post("/api/evaluation/plans", json={"set_id": "garden", "spec": {
        **SMALL, "prompts": ["copied"]}}).json()
    # A run a stopped lab left going reads interrupted at the next start (`recover`).
    folder = lab.app.state.data_dir / "evaluation" / "runs" / "r-20261228-000000000-abcdef"
    folder.mkdir()
    (folder / "plan.json").write_text(json.dumps({**out["run_stopped"], "id": folder.name, "state": "running",
                                                  "ended": None, "progress": None, "summary": None, "lines": None}))
    lab.app.state.evaluation.recover()
    out["run_interrupted"] = get(f"/api/evaluation/runs/{folder.name}")
    # The two bounds a plan meets (phase 4, the screen shows both refusals): over the call
    # limit (60 cases × 4 prompts × 2 models × 5 seeds = 2,400 calls), on a set of its own so
    # nothing above changes; and the reply store with no room, its limit lowered for this one
    # plan to the replies it already holds.
    sixty = client.post("/api/evaluation/sets", json={"from": "generated", "name": "Sixty cases",
                                                      "template": "two-steps", "seed": 7, "count": 60}).json()
    out["plan_over_limit"] = client.post("/api/evaluation/plans", json={"set_id": sixty["id"],
                                                                         "spec": TOO_LARGE}).json()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(reply_store, "MAX_REPLIES", lab.app.state.evaluation.replies.sizes()["replies"])
        out["plan_store_full"] = client.post("/api/evaluation/plans", json={"set_id": sixty["id"],
                                                                             "spec": FIRST_LOOK}).json()
    # Phase 5: the lab-wide count of looks follows the cases into a copy of the garden set,
    # which has never been looked at itself; then a count the lab cannot read refuses a look.
    client.post("/api/evaluation/sets", json={"from": "garden"})
    out["overview_copy"] = get("/api/evaluation")
    looks_file = lab.app.state.data_dir / "evaluation" / "looks.json"
    kept_looks = looks_file.read_bytes()
    looks_file.write_text("not the lab's count")
    out["looks_damaged"] = _error(client.post("/api/evaluation/sets/garden/held-out",
                                              json={"setting": steps, "start": False}, headers=PAGE))
    out["overview_looks_damaged"] = get("/api/evaluation")
    looks_file.write_bytes(kept_looks)
    return out


def names(value):
    """Every key, everywhere: a dict's keys and each value's names; a list's items merged into one."""
    if isinstance(value, dict):
        return {key: names(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        merged: dict = {}
        for item in value:
            found = names(item)
            if isinstance(found, dict):
                for key, inner in found.items():
                    merged[key] = inner if key not in merged or not isinstance(merged[key], dict) else (
                        {**merged[key], **inner} if isinstance(inner, dict) else merged[key])
        return merged or "list"
    return "value"


KEYED = ("rates",)  # long lists whose values are compared, not their shape
VARYING = {"id", "started", "ended", "at", "created", "wall_ms", "load_start", "load_end", "load_1m", "cores",
           "run", "resumed_from", "source_run", "token", "issued", "expires_in", "seconds", "median_ms",
           "fingerprint", "bytes", "status", "key", "judged", "reply_sha256", "path", "name", "estimate",
           "set_id", "elapsed", "records", "listed"}


def facts(made: dict) -> dict:
    """What must be the same on any machine: states, counts, outcomes, refusals and intervals."""
    def plan(found):
        return found["calls"], found["saved"], found["to_send"], [r["field"] for r in found["refusals"]]

    def settings(report):
        return [(s["prompt"], s["rate"]["k"], s["rate"]["n"], s["rate"]["low"], s["rate"]["high"], s["scorers"],
                 len(s["disagreements"])) for s in report["settings"]]

    held = made["held_out_look"]["held_out"]
    return {
        "plans": [plan(made[name]) for name in ("plan_not_listed", "plan_first_look", "plan", "plan_too_large",
                                                "judge_plan")],
        "errors": [made[name]["body"]["error"]["code"] for name in ("no_page_header", "busy", "held_out_unscored")],
        "states": [made[name]["state"] for name in ("run_going", "run_complete", "held_out_run", "judge_run",
                                                    "run_stopped", "run_resumed", "run_failed")],
        "progress": made["run_complete"]["progress"], "going": made["run_going"]["progress"]["calls"],
        "stopped_held": made["run_stopped"]["summary"]["held"], "resumed": made["run_resumed"]["progress"],
        "failed": made["run_failed"]["error"]["code"],
        "report": settings(made["report"]), "finished": made["report"]["finished"],
        "pairs": [p["paired"] for p in made["report"]["pairs"]],
        "bootstrap": [(s["bootstrap"]["low"], s["bootstrap"]["high"]) for s in made["report_focus"]["settings"]],
        "resample": (made["resample"]["drawn"], made["resample"]["rate"]),
        "cases_needed": made["cases_needed"]["cases"],
        "again": (made["again"]["same"], made["again"]["kept"]),
        "held_out": (made["held_out_started"]["looks"], made["held_out_look"]["looks"],
                     held["held_out"]["k"], held["held_out"]["n"], held["difference"]["low"]),
        "held_out_lines_scored": sum("scores" in x for x in made["held_out_run"]["lines"]),
        "judge": [(p["id"], p["agreement"]["a"], p["agreement"]["c"]) for p in made["judge_report"]["prompts"]],
        "statements": [s["id"] for s in made["judge_report"]["statements"]],
        "looks": made["set_after"]["held_out_looks"],
        "storage": [row["id"] for row in made["storage"]],
        "deletion": len(made["deletion_preview"]["items"]),
        "refused": [[r["field"] for r in made[name]["refusals"]]
                    for name in ("plan_no_digest", "plan_held_out_settings", "plan_from_held_out",
                                 "plan_copied_question", "plan_over_limit", "plan_store_full")],
        "over_limit": made["plan_over_limit"]["calls"],
        "part_scored": made["part_scored"]["body"]["error"]["code"],
        "stale": [r["stale"] for r in made["report_stale"]["runs"]],
        "too_few": [(s["rate"]["n"], s["rate"]["reason"]) for s in made["report_too_few"]["settings"]],
        "interrupted": made["run_interrupted"]["state"],
        "lab_looks": (made["held_out_started"]["lab_looks"], made["held_out_look"]["lab_looks"],
                      made["held_out_look"]["covered"],
                      [(s["id"], s.get("lab_looks")) for s in made["overview_copy"]["sets"] if s["id"].startswith("garden")]),
        "looks_damaged": (made["looks_damaged"]["body"]["error"]["code"],
                          [s["lab_looks"].get("error", {}).get("code") for s in made["overview_looks_damaged"]["sets"]]),
        "leaks": made["report"]["leaks"], "prompts_tried": made["report"]["prompts_tried"],
        "optimism": [(o["prompts"], o["cases"], o["optimism"]) for o in made["report"]["optimism"]],
        "judge_disagreements": [(p["id"], len(p["disagreements"]), len(p["no_verdicts"]))
                                for p in made["judge_report"]["prompts"]],
    }


def test_the_web_fixture_is_made_by_the_server_through_its_routes(tmp_path):
    fake = FakeOllama(models=["qwen3:0.6b", "qwen3:1.7b"], script=answer)
    with running_lab(tmp_path / "data") as lab:
        lab.app.state.evaluation.transport = httpx.MockTransport(fake)
        made = _make(lab, fake)
    found = facts(made)
    assert found["states"] == ["running", "complete", "complete", "complete", "stopped", "complete", "failed"]
    assert found["errors"] == ["page_request_required", "evaluation_busy", "evaluation_held_out_unscored"]
    assert found["held_out"][:2] == (0, 1) and found["looks"] == 1 and found["held_out_lines_scored"] == 0
    assert found["again"] == (True, False) and found["failed"] == "evaluation_calls_failing"
    assert "held_out" not in made["report"]
    assert found["refused"] == [["models[0]"], ["cases"], ["cases"], ["prompts[4].system"], ["calls"], ["store"]]
    assert found["over_limit"] == 2400
    assert found["part_scored"] == "evaluation_part_scored" and found["interrupted"] == "interrupted"
    assert found["stale"] == [4] and all(reason == "too-few" for _, reason in found["too_few"])
    started_looks, looked, covered, copies = found["lab_looks"]
    assert started_looks["most"] == 0 and looked["least"] == looked["most"] == 1 == covered["most"]
    copy = dict(copies)["garden-2"]
    assert copy["most"] == 1 and copy["looked"] == 100 and copy["tuning_elsewhere"] == 1  # h001 is tuning case t900 in garden now
    assert found["looks_damaged"][0] == "evaluation_looks_damaged"
    if os.environ.get("MODELLAB_WRITE_EVALUATION_FIXTURE") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    text = FIXTURE.read_text(encoding="utf-8")
    saved = json.loads(text)
    assert saved["about"] == ABOUT and saved["real_model"] is False
    # Nothing of the machine that made it: no temporary folder, no home folder, no user name.
    assert "pytest-of-" not in text and str(Path.home()) not in text and "/var/folders/" not in text
    assert str(tmp_path) not in text
    assert facts(saved) == found
    assert names(saved) == names(made)
