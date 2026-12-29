"""The distillation lesson's routes, jobs, deletion kinds and reset (phase 3b, lab-asr.4), through the real app.

Every Ollama call goes to the scripted stand-in in process (`distil_world.Teacher`: the
recorded set's real generation replies, copies of the real teacher's labelling replies);
sockets refuse every connection. No test reads the authored test split: a student is
scored on fourteen queries written for these tests (`distil_world.STAND_IN`), which the
lab's `authored_test` is replaced by in every test here. Students train for a few updates
of the Tiny preset, so the numbers mean nothing; the paths are what is checked.
"""

import json
import os
import socket
import threading
from pathlib import Path

import pytest

import distil_world as world
from conftest import running_lab
from modellab.distil import evaluate, experiment, generate, lab as distil_lab, student_jobs, students, task, train
from modellab.errors import LabError
from modellab.knowledge import ollama_transport as ollama

QUICK = {"candidate": "tiny-500", "steps": 3, "seeds": 2, "arms": "both"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setattr(distil_lab, "authored_test", lambda: world.STAND_IN)

    def refuse(*args, **kwargs):
        raise AssertionError("the distillation lesson tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture
def teacher():
    return world.Teacher()


@pytest.fixture
def fake(teacher):
    return world.ollama(teacher)


@pytest.fixture
def connected(lab, fake):
    world.connect(lab, fake)
    return lab


def error(reply) -> dict:
    body = reply.json()["error"]
    assert body["message"] and body["hint"], body
    return body


def trained(lab, set_id, **body):
    started = lab.client.post("/api/distil/students", json={"set_id": set_id, **QUICK, **body})
    assert started.status_code == 200, started.text
    student_id = started.json()["id"]
    world.wait_for(lambda: lab.app.state.distil.students.running() is None)
    return student_id, started.json()


# ---- opening the lesson contacts nothing ----


def test_the_overview_lists_the_task_limits_and_candidates_and_contacts_nothing(lab, fake):
    world.connect(lab, fake)
    body = lab.client.get("/api/distil/overview").json()
    assert fake.requests == []
    assert body["task"]["labels"] == list(task.LABELS) and body["chosen"] == student_jobs.CHOSEN
    assert [c["name"] for c in body["candidates"]] == [c["name"] for c in experiment.CANDIDATES]
    assert body["limits"]["calls"]["general"] == {"read_seconds": 30, "overall_seconds": 60,
                                                  "max_reply_bytes": 16 * 1024}
    assert body["counts"] == {"sets": 0, "students": 0} and body["teacher_check"] is None
    for path in ("/api/distil/sets", "/api/distil/students"):
        assert lab.client.get(path).json() == []
    assert fake.requests == []


def test_the_recorded_choice_is_phase_3s_rule_applied_to_its_development_record():
    development = json.loads((world.HERE / "students" / "development.json").read_text(encoding="utf-8"))
    results = [{"candidate": c["candidate"], "median_dev_right": c["median_dev_right"]}
               for c in development["candidates"]]
    assert experiment.choose(results)["name"] == student_jobs.CHOSEN == development["chosen"]


def test_a_test_query_is_refused_wherever_the_lesson_tunes_or_chooses():
    authored = task.load_authored()
    assert student_jobs.development_only(authored.dev, "x") == authored.dev
    with pytest.raises(LabError) as caught:
        student_jobs.development_only(authored.dev + authored.test[:1], "The training curve")
    assert caught.value.code == "distil_test_item" and authored.test[0].id in caught.value.message


def test_the_general_requests_have_a_limit_of_their_own():
    asked = experiment.GeneralTeacher
    assert "DISTIL_GENERAL" in asked.reply.__code__.co_names
    assert ollama.DISTIL_GENERAL.max_reply_bytes < ollama.DISTIL_LABEL.max_reply_bytes
    assert experiment.GENERAL_TOKENS == 64


# ---- strict bodies, the page header, ids ----


def test_save_as_a_dataset_writes_the_training_lines_only_and_refuses_a_long_name_in_the_labs_words(connected,
                                                                                                    monkeypatch):
    from modellab.datasets import store as datasets_store

    rows = world.small_rows()
    set_id = world.write_set(connected.data_dir, rows)
    sent, original = [], datasets_store.create_dataset

    def watching(data_dir, name, source_dir, sources, *args, **kwargs):
        sent.append(sources)
        return original(data_dir, name, source_dir, sources, *args, **kwargs)

    monkeypatch.setattr(datasets_store, "create_dataset", watching)
    saved = connected.client.post(f"/api/distil/sets/{set_id}/dataset", json={"form": "labelled"})
    assert saved.status_code == 200, saved.text
    lines = sent[0][0].text.splitlines()
    assert sorted(lines) == sorted(f"{row['text']}>{row['label']}" for row in rows if row["split"] == "train")
    authored = {item.query for item in task.load_authored().dev + task.load_authored().test}
    assert not {line.split(">")[0] for line in lines} & authored
    long_name = connected.client.post(f"/api/distil/sets/{set_id}/dataset", json={"name": "n" * 101})
    assert long_name.status_code == 422 and error(long_name)["code"] == "invalid_request"
    record = json.loads((connected.data_dir / "distil" / "sets" / set_id / "plan.json").read_text(encoding="utf-8"))
    record["teacher"]["model"] = "a-very-long-model-name/" + "x" * 170
    (connected.data_dir / "distil" / "sets" / set_id / "plan.json").write_text(json.dumps(record), encoding="utf-8")
    long_model = connected.client.post(f"/api/distil/sets/{set_id}/dataset", json={})
    assert long_model.status_code == 200, long_model.text
    assert len(sent[-1][0].title) <= 200 and "pydantic" not in long_model.text


@pytest.mark.parametrize(("path", "body"), [
    ("/api/distil/sets", {"repeats": 1, "extra": True}),
    ("/api/distil/sets", {"repeats": "1"}),
    ("/api/distil/students", {"set_id": "../../etc"}),
    ("/api/distil/students", {"set_id": "s-20261228-100000000-abcdef", "seeds": 2, "folder": "x"}),
    ("/api/distil/teacher-check", {"model": "qwen3:1.7b; rm -rf"}),
])
def test_a_body_with_an_unknown_field_a_wrong_type_or_a_bad_value_is_refused(lab, path, body):
    reply = lab.client.post(path, json=body, headers=world.PAGE)
    assert reply.status_code == 422 and error(reply)["code"] == "invalid_request"


@pytest.mark.parametrize("path", ["/api/distil/sets/%2E%2E%2F%2E%2E%2Fsettings", "/api/distil/sets/s-1",
                                  "/api/distil/students/st-..%2F..", "/api/distil/students/abc"])
def test_an_id_not_in_the_servers_form_opens_nothing(lab, path):
    assert lab.client.get(path).status_code in (404, 422)


@pytest.mark.parametrize(("path", "body"), [("/api/distil/teacher-check", {}), ("/api/distil/sets", {}),
                                            ("/api/distil/sets/s-20261228-100000000-abcdef/resume", None),
                                            ("/api/distil/students/st-20261228-100000000-abcdef/evaluate", {})])
def test_every_route_that_contacts_ollama_needs_the_page_header(connected, fake, path, body):
    reply = connected.client.post(path, json=body)
    assert reply.status_code == 403 and error(reply)["code"] == "page_request_required"
    assert fake.requests == []


# ---- the teacher check ----


def test_the_teacher_check_reads_development_only_and_is_kept_for_the_overview(connected, teacher):
    reply = connected.client.post("/api/distil/teacher-check", json={}, headers=world.PAGE)
    assert reply.status_code == 200, reply.text
    record = reply.json()
    assert record["split"] == "dev" and record["n"] == 70
    dev = {item.query for item in task.load_authored().dev}
    assert set(teacher.labelled) <= dev
    assert connected.client.get("/api/distil/overview").json()["teacher_check"]["n"] == 70
    assert connected.app.state.distil.busy() is None


# ---- sets through the routes ----


def test_a_set_is_written_stopped_resumed_cleaned_and_saved_as_a_dataset(lab, monkeypatch):
    teacher = world.Teacher(hold_at=3)
    fake = world.ollama(teacher)
    world.connect(lab, fake)
    started = lab.client.post("/api/distil/sets", json={"repeats": 1}, headers=world.PAGE)
    assert started.status_code == 200, started.text
    set_id = started.json()["id"]
    assert teacher.entered.wait(10)
    assert lab.client.post(f"/api/distil/sets/{set_id}/stop").json()["state"] == "stopping"
    teacher.release.set()
    world.wait_for(lambda: lab.app.state.distil.sets.running() is None)
    assert lab.client.get(f"/api/distil/sets/{set_id}").json()["state"] == "stopped"
    teacher.hold_at = None
    resumed = lab.client.post(f"/api/distil/sets/{set_id}/resume", headers=world.PAGE)
    assert resumed.status_code == 200, resumed.text
    world.wait_for(lambda: lab.app.state.distil.sets.running() is None)
    got = lab.client.get(f"/api/distil/sets/{set_id}").json()
    assert got["state"] == "complete" and got["funnel"]["counts"]["train"] > 0
    assert [entry["call"] for entry in lab.app.state.distil.sets.journal(set_id).entries()
            if entry["ended"] == "ok"] == list(range(1, 43))
    listed = lab.client.get("/api/distil/sets").json()
    assert listed[0]["id"] == set_id and listed[0]["counts"] == got["funnel"]["counts"]

    # Re-run cleaning contacts nothing.
    before = len(fake.requests)
    cleaned = lab.client.post(f"/api/distil/sets/{set_id}/clean", json={"relabel_filter": False})
    assert cleaned.status_code == 200 and cleaned.json()["cleaning"]["relabel_filter"] is False
    bad = lab.client.post(f"/api/distil/sets/{set_id}/clean", json={"near_threshold": 2})
    assert bad.status_code == 422 and error(bad)["code"] == "distil_cleaning"
    assert len(fake.requests) == before

    # Save as a dataset, through the datasets' own writer.
    saved = lab.client.post(f"/api/distil/sets/{set_id}/dataset", json={"form": "labelled"})
    assert saved.status_code == 200, saved.text
    made = saved.json()
    dataset = next(d for d in lab.client.get("/api/datasets").json() if d["id"] == made["dataset"]["id"])
    assert dataset["status"] == "ready" and dataset["name"] == f"Distilled set {set_id}"
    assert dataset["sources"][0]["label"].startswith(f"Synthetic set {set_id}: ")
    assert "written and labelled by qwen3:1.7b" in dataset["sources"][0]["label"]
    assert made["saved"]["licence"]["read"] is False and "read it before using" in made["saved"]["licence"]["words"].lower()
    assert made["saved"]["provenance"]["teacher"] == world.TEACHER_FACTS
    queries = lab.client.post(f"/api/distil/sets/{set_id}/dataset", json={"form": "queries", "name": "Queries only"})
    assert queries.status_code == 200 and "without labels" in queries.json()["saved"]["title"]
    assert [d["form"] for d in lab.client.get(f"/api/distil/sets/{set_id}").json()["datasets"]] == ["labelled", "queries"]
    assert len(fake.requests) == before


def test_one_journal_entry_is_read_with_its_exact_request_reply_and_twenty_tokens_and_contacts_nothing(connected,
                                                                                                         fake):
    started = connected.client.post("/api/distil/sets", json={"repeats": 1}, headers=world.PAGE)
    set_id = started.json()["id"]
    world.wait_for(lambda: connected.app.state.distil.sets.running() is None)
    sent = [body for method, url, headers, body in fake.sent if url.endswith("/api/chat")]
    before = len(fake.requests)

    generation = connected.client.get(f"/api/distil/sets/{set_id}/entries/generate/3")
    assert generation.status_code == 200, generation.text
    body = generation.json()
    # The request is rebuilt from the plan and is the exact bytes sent (its SHA-256 is the journal's).
    assert body["request"].encode("utf-8") == sent[2] and body["matches_journal"] is True
    assert body["kind"] == "generate" and body["number"] == 3 and body["of"] == 42 and body["tokens"] is None
    assert body["fields"]["meta"]["label"] == "water" and body["reply"] and body["ended"] == "ok"

    labelling = connected.client.get(f"/api/distil/sets/{set_id}/entries/label/1").json()
    assert labelling["request"].encode("utf-8") in sent and labelling["matches_journal"] is True
    assert labelling["of"] == len(connected.app.state.distil.sets.relabels(set_id).entries())
    view = labelling["tokens"]
    assert len(view["tokens"]) == task.TOP_LOGPROBS and view["label"] in task.LABELS
    assert labelling["fields"]["text"] and labelling["fields"]["text"] in labelling["request"]
    assert sum(token["p"] for token in view["tokens"] if token["label"] == view["top"]) == \
        pytest.approx(view["raw"][view["top"]])

    for path, code in ((f"/api/distil/sets/{set_id}/entries/generate/43", "distil_entry_missing"),
                       (f"/api/distil/sets/{set_id}/entries/label/0", None),
                       (f"/api/distil/sets/{set_id}/entries/other/1", None),
                       ("/api/distil/sets/s-20261228-100000000-abcdef/entries/generate/1", "distil_set_missing")):
        reply = connected.client.get(path)
        assert reply.status_code in (404, 422), path
        if code:
            assert error(reply)["code"] == code
    assert len(fake.requests) == before


def test_a_journal_entry_shows_a_calls_latest_ok_attempt_and_never_a_test_query(connected, fake):
    """A call tried again after a failure is shown by its attempt that ended ok, not the first; and an entry whose line
    is a query of the authored test split (which no labelling call may send) is refused, whatever the journal holds."""
    started = connected.client.post("/api/distil/sets", json={"repeats": 1}, headers=world.PAGE)
    set_id = started.json()["id"]
    world.wait_for(lambda: connected.app.state.distil.sets.running() is None)
    sets = connected.app.state.distil.sets
    entries = sets.journal(set_id).entries()
    first = next(entry for entry in entries if entry["call"] == 2)
    # Rewrite the journal so call 2's first attempt failed and a later one ended ok (as Resume leaves it).
    failed = {**first, "ended": "error", "reply": None, "reply_sha256": None, "error": {"code": "x"}}
    path = Path(sets.store.data_dir) / "distil" / "sets" / set_id / "journal.jsonl"
    lines = [json.dumps(failed if entry is first else entry) for entry in entries] + [json.dumps(first)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    shown = connected.client.get(f"/api/distil/sets/{set_id}/entries/generate/2").json()
    assert shown["ended"] == "ok" and shown["reply"] and shown["matches_journal"] is True

    test_query = task.load_authored().test[0].query
    sets.relabels(set_id).append({**sets.relabels(set_id).entries()[0], "text": test_query})
    number = len(sets.relabels(set_id).entries())
    refused = connected.client.get(f"/api/distil/sets/{set_id}/entries/label/{number}")
    assert refused.status_code == 409 and error(refused)["code"] == "distil_entry_test_query"
    assert test_query not in refused.text


def test_a_set_and_the_teacher_check_refuse_each_other_and_an_ollama_reference_waits_for_both(lab):
    teacher = world.Teacher(hold_at=1)
    world.connect(lab, world.ollama(teacher))
    lab.client.post("/api/distil/sets", json={"repeats": 1}, headers=world.PAGE)
    assert teacher.entered.wait(10)
    check = lab.client.post("/api/distil/teacher-check", json={}, headers=world.PAGE)
    assert check.status_code == 409 and "synthetic set is being written" in error(check)["message"]
    with pytest.raises(LabError) as caught:
        lab.app.state.edge_ollama.time_reply("qwen3:1.7b", "hello")
    assert caught.value.code == "edge_excluded" and "synthetic set" in caught.value.message
    teacher.release.set()
    world.wait_for(lambda: lab.app.state.distil.sets.running() is None)
    # And the other way: a reference being timed refuses a set.
    lab.app.state.edge_ollama.running = True
    try:
        refused = lab.client.post("/api/distil/sets", json={"repeats": 1}, headers=world.PAGE)
        assert refused.status_code == 409 and "reference reply" in error(refused)["message"]
        refused = lab.client.post("/api/distil/teacher-check", json={}, headers=world.PAGE)
        assert refused.status_code == 409 and "reference reply" in error(refused)["message"]
    finally:
        lab.app.state.edge_ollama.running = False


# ---- students ----


def test_a_student_is_queued_trained_and_kept_with_every_arm_and_its_curve(connected):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    student_id, started = trained(connected, set_id)
    assert started["state"] == "queued" and started["plan"] == [{"arm": "hard", "seed": 0}, {"arm": "hard", "seed": 1},
                                                                {"arm": "soft", "seed": 0}]
    got = connected.client.get(f"/api/distil/students/{student_id}").json()
    assert got["state"] == "complete" and sorted(got["arms"]) == ["hard-0", "hard-1", "soft-0"]
    curve = got["arms"]["hard-0"]["curve"]
    assert curve[0]["step"] == 0 and curve[-1]["step"] == 3 and curve[-1]["dev_n"] == 70
    assert got["configuration"]["seeds"] == [0, 1] and got["configuration"]["soft_seeds"] == [0]
    assert got["configuration"]["student"]["settings"]["steps"] == 3 and got["steps_changed"] is True
    assert got["runs"][0]["state"] == "complete" and got["runs"][0]["load_start"]["cores"]
    assert got["result"] is None and got["test_reads"] == []
    folder = connected.data_dir / "distil" / "students" / student_id
    assert sorted(os.listdir(folder)) == ["arm-hard-seed-0.pt", "arm-hard-seed-1.pt", "arm-soft-seed-0.pt",
                                          "rows.jsonl", "student.json"]
    listed = connected.client.get("/api/distil/students").json()
    assert listed[0]["id"] == student_id and listed[0]["arms_done"] == ["hard-0", "hard-1", "soft-0"]
    assert connected.app.state.distil.busy() is None and not connected.app.state.knowledge.busy()
    refused = connected.client.post(f"/api/distil/students/{student_id}/resume")
    assert refused.status_code == 409 and error(refused)["code"] == "distil_student_resume"


def test_a_set_with_too_few_lines_for_a_label_refuses_training_naming_it(connected):
    rows = [row for row in world.small_rows() if not (row["label"] == "food" and row["split"] == "train")][:150]
    set_id = world.write_set(connected.data_dir, rows + world.small_rows(per_label=5)[:0])
    reply = connected.client.post("/api/distil/students", json={"set_id": set_id, **QUICK})
    assert reply.status_code == 422 and "food 0" in error(reply)["message"]
    missing = connected.client.post("/api/distil/students", json={"set_id": "s-20261228-100000000-abcdef", **QUICK})
    assert missing.status_code == 404 and error(missing)["code"] == "distil_set_missing"
    unknown = connected.client.post("/api/distil/students", json={"set_id": set_id, "candidate": "huge"})
    assert unknown.status_code == 422 and "tiny-500" in error(unknown)["hint"]
    assert connected.client.get("/api/distil/students").json() == []


def test_training_is_refused_while_the_knowledge_base_lab_is_busy_and_holds_its_lease(connected):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    knowledge = connected.app.state.knowledge
    held, release = threading.Event(), threading.Event()
    thread = threading.Thread(target=lambda: knowledge.inspect(lambda stop: (held.set(), release.wait(10))))
    thread.start()
    assert held.wait(5)
    try:
        reply = connected.client.post("/api/distil/students", json={"set_id": set_id, **QUICK})
        assert reply.status_code == 409 and error(reply)["code"] == "distil_knowledge_busy"
    finally:
        release.set()
        thread.join()
    seen = []
    original = train.train

    def watching(*args, **kwargs):
        seen.append(knowledge.busy())
        return original(*args, **kwargs)

    connected.app.state.distil.students  # the job calls train.train through the module
    import modellab.distil.student_jobs as jobs_module
    jobs_module.train.train = watching
    try:
        trained(connected, set_id)
    finally:
        jobs_module.train.train = original
    assert seen and all(seen) and not knowledge.busy()


def test_stop_keeps_the_finished_arms_and_resume_trains_only_the_missing_ones(connected, monkeypatch):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    calls, original = [], train.train
    gate = threading.Event()

    def slow_second(rows, arm, seed, chosen, **kwargs):
        calls.append((arm, seed))
        if len(calls) == 2:
            gate.set()
            return original(rows, arm, seed, {**chosen, "steps": 20_000}, **{**kwargs})
        return original(rows, arm, seed, chosen, **kwargs)

    monkeypatch.setattr(train, "train", slow_second)
    started = connected.client.post("/api/distil/students", json={"set_id": set_id, **QUICK}).json()
    assert gate.wait(30)
    stopping = connected.client.post(f"/api/distil/students/{started['id']}/stop").json()
    assert stopping["progress"]["state"] == "stopping"
    world.wait_for(lambda: connected.app.state.distil.students.running() is None)
    got = connected.client.get(f"/api/distil/students/{started['id']}").json()
    assert got["state"] == "stopped" and sorted(got["arms"]) == ["hard-0"]
    assert not (connected.data_dir / "distil" / "students" / started["id"] / "arm-hard-seed-1.pt").exists()
    monkeypatch.setattr(train, "train", lambda rows, arm, seed, chosen, **kw: (calls.append((arm, seed)),
                                                                                 original(rows, arm, seed, chosen,
                                                                                          **kw))[1])
    assert connected.client.post(f"/api/distil/students/{started['id']}/resume").json()["state"] == "queued"
    world.wait_for(lambda: connected.app.state.distil.students.running() is None)
    got = connected.client.get(f"/api/distil/students/{started['id']}").json()
    assert got["state"] == "complete" and sorted(got["arms"]) == ["hard-0", "hard-1", "soft-0"]
    assert calls == [("hard", 0), ("hard", 1), ("hard", 1), ("soft", 0)]
    assert [run["state"] for run in got["runs"]] == ["stopped", "complete"]


def test_a_failing_trainer_ends_the_job_failed_and_leaves_nothing_busy(connected, monkeypatch):
    set_id = world.write_set(connected.data_dir, world.small_rows())

    def broken(*args, **kwargs):
        raise RuntimeError("a fault inside the trainer, with /private/path in its words")

    monkeypatch.setattr(train, "train", broken)
    student_id, _ = trained(connected, set_id)
    got = connected.client.get(f"/api/distil/students/{student_id}").json()
    assert got["state"] == "failed" and got["error"]["code"] == "distil_failed" and "/private" not in json.dumps(got)
    assert connected.app.state.distil.busy() is None and not connected.app.state.knowledge.busy()
    assert connected.app.state.distil.students.running() is None


def test_a_store_that_cannot_save_the_weights_ends_the_job_failed_and_leaves_nothing_busy(connected, monkeypatch):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    jobs = connected.app.state.distil.students

    def full(*args, **kwargs):
        raise OSError(28, "No space left on device", "/private/data/distil")

    monkeypatch.setattr(jobs.store, "write_weights", full)
    student_id, _ = trained(connected, set_id)
    got = connected.client.get(f"/api/distil/students/{student_id}").json()
    assert got["state"] == "failed" and got["error"]["code"] == "distil_failed" and "/private" not in json.dumps(got)
    assert got["arms"] == {} and got["runs"][-1]["state"] == "failed"
    assert jobs.busy() is None and not connected.app.state.knowledge.busy()


def test_stop_before_the_first_update_ends_stopped_and_two_starts_at_once_make_one_job(connected, monkeypatch):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    jobs = connected.app.state.distil.students
    entered, release, original = threading.Event(), threading.Event(), connected.app.state.knowledge.inspect

    def slow_lease(work):  # the job waits here, queued, before it trains
        entered.set()
        release.wait(30)
        return original(work)

    monkeypatch.setattr(connected.app.state.knowledge, "inspect", slow_lease)
    replies = []
    starts = [threading.Thread(target=lambda: replies.append(connected.client.post(
        "/api/distil/students", json={"set_id": set_id, **QUICK}))) for _ in range(2)]
    for start in starts:
        start.start()
    for start in starts:
        start.join()
    assert sorted(reply.status_code for reply in replies) == [200, 409]
    started = next(reply.json() for reply in replies if reply.status_code == 200)
    assert started["state"] == "queued" and entered.wait(30)
    assert connected.client.post(f"/api/distil/students/{started['id']}/stop").json()["progress"]["state"] == "stopping"
    release.set()
    world.wait_for(lambda: jobs.running() is None)
    got = connected.client.get(f"/api/distil/students/{started['id']}").json()
    assert got["state"] == "stopped" and got["arms"] == {} and got["error"] is None
    assert len(connected.client.get("/api/distil/students").json()) == 1
    assert jobs.busy() is None and not connected.app.state.knowledge.busy()


def test_the_time_limit_stops_a_job_and_keeps_what_finished(connected, monkeypatch):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    jobs = connected.app.state.distil.students
    monkeypatch.setattr(jobs, "max_seconds", 0)
    student_id, _ = trained(connected, set_id)
    got = connected.client.get(f"/api/distil/students/{student_id}").json()
    assert got["state"] == "stopped" and got["error"]["code"] == "distil_time_limit" and got["error"]["hint"]
    assert jobs.busy() is None and not connected.app.state.knowledge.busy()


def test_one_student_job_at_a_time(connected, monkeypatch):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    gate, original = threading.Event(), train.train

    def held(rows, arm, seed, chosen, **kwargs):
        gate.set()
        return original(rows, arm, seed, {**chosen, "steps": 20_000}, **kwargs)

    monkeypatch.setattr(train, "train", held)
    started = connected.client.post("/api/distil/students", json={"set_id": set_id, **QUICK}).json()
    assert gate.wait(30)
    second = connected.client.post("/api/distil/students", json={"set_id": set_id, **QUICK})
    assert second.status_code == 409 and error(second)["code"] == "distil_student_busy"
    connected.client.post(f"/api/distil/students/{started['id']}/stop")
    world.wait_for(lambda: connected.app.state.distil.students.running() is None)
    assert len(connected.client.get("/api/distil/students").json()) == 1


def test_a_lab_that_stops_while_a_student_trains_stops_it_and_a_restart_reads_it_left_running(tmp_path, monkeypatch):
    data = tmp_path / "data"
    gate, original = threading.Event(), train.train

    def held(rows, arm, seed, chosen, **kwargs):
        gate.set()
        return original(rows, arm, seed, {**chosen, "steps": 20_000}, **kwargs)

    monkeypatch.setattr(train, "train", held)
    with running_lab(data) as lab:
        set_id = world.write_set(data, world.small_rows())
        started = lab.client.post("/api/distil/students", json={"set_id": set_id, **QUICK}).json()
        assert gate.wait(30)
        distil = lab.app.state.distil
        knowledge = lab.app.state.knowledge
    # The app's shutdown stopped the job between updates and freed the lease.
    assert distil.busy() is None and not knowledge.busy()
    record = students.StudentStore(data).record(started["id"])
    assert record["state"] == "stopped" and record["arms"] == {}
    # A record a lab left training (a crash, not a shutdown) reads as left running.
    record["state"] = "training"
    students.StudentStore(data).write_record(record)
    monkeypatch.setattr(train, "train", original)
    with running_lab(data) as lab:
        assert lab.client.get(f"/api/distil/students/{started['id']}").json()["state"] == "left_running"
        world.connect(lab, world.ollama(world.Teacher()))
        assert lab.client.post(f"/api/distil/students/{started['id']}/resume").status_code == 200
        world.wait_for(lambda: lab.app.state.distil.students.running() is None)
        assert lab.client.get(f"/api/distil/students/{started['id']}").json()["state"] == "complete"


# ---- scoring once on the (stand-in) test split ----


def test_a_student_is_scored_once_and_a_second_read_needs_its_reason(connected, teacher, fake):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    student_id, _ = trained(connected, set_id)
    before = len(fake.requests)
    reply = connected.client.post(f"/api/distil/students/{student_id}/evaluate",
                                  json={"include_teacher_general": True}, headers=world.PAGE)
    assert reply.status_code == 200, reply.text
    world.wait_for(lambda: connected.app.state.distil.students.running() is None)
    got = connected.client.get(f"/api/distil/students/{student_id}").json()
    assert got["evaluation"]["state"] == "complete", got["evaluation"]
    result = got["result"]
    assert result["test_n"] == len(world.STAND_IN) and result["test_ids"] == [item.id for item in world.STAND_IN]
    assert result["models"]["teacher"]["test"]["overall"]["k"] == 10  # the scripted teacher is wrong on four
    assert set(result["models"]) >= {"rule", "word-counts-hard", "gpt-hard-seed-0", "gpt-hard-seed-1",
                                     "gpt-soft-seed-0", "gpt-untrained"}
    assert result["lost"]["general"]["teacher"]["n"] == 20 and len(teacher.general) == 20
    assert len(got["test_reads"]) == 1 and got["test_reads"][0]["configuration_sha256"] == got["configuration_sha256"]
    assert fake.requests[before:before + 4] == ["/api/version", "/api/show", "/api/tags", "/api/ps"]
    stand_in = {item.query for item in world.STAND_IN}
    authored_test = {item.query for item in task.load_authored().test}
    assert stand_in <= set(teacher.labelled) and not authored_test & set(teacher.labelled)
    assert connected.app.state.distil.busy() is None and not connected.app.state.knowledge.busy()

    again = connected.client.post(f"/api/distil/students/{student_id}/evaluate", json={}, headers=world.PAGE)
    assert again.status_code == 409 and error(again)["code"] == "distil_test_read_again"
    reason = "The teacher was reloaded after Ollama was updated."
    third = connected.client.post(f"/api/distil/students/{student_id}/evaluate", json={"change": reason},
                                  headers=world.PAGE)
    assert third.status_code == 200, third.text
    world.wait_for(lambda: connected.app.state.distil.students.running() is None)
    reads = connected.client.get(f"/api/distil/students/{student_id}").json()["test_reads"]
    assert len(reads) == 2 and reads[1]["repeat"] is True and reads[1]["change"] == reason


def test_the_lab_counts_every_read_of_the_test_split_across_students_and_deletions(connected):
    """Each student has its own test reads, so scoring, retraining a new student and scoring again would read
    the same test split twice with each student's record saying once; the lab's own count says how often."""
    def scored(set_id, **body):
        student_id, _ = trained(connected, set_id)
        reply = connected.client.post(f"/api/distil/students/{student_id}/evaluate", json=body, headers=world.PAGE)
        assert reply.status_code == 200, reply.text
        world.wait_for(lambda: connected.app.state.distil.students.running() is None)
        return student_id

    empty = connected.client.get("/api/distil/overview").json()["test_split"]
    assert empty["reads_in_this_lab"] == 0 and empty["readable"] is True and empty["test_n"] == len(world.STAND_IN)
    set_id = world.write_set(connected.data_dir, world.small_rows())
    first = scored(set_id)
    second = scored(set_id)
    got = connected.client.get(f"/api/distil/students/{second}").json()
    assert len(got["test_reads"]) == 1  # this student's own record: once
    assert got["test_split"]["reads_in_this_lab"] == 2 and got["test_split"]["students"] == 2
    assert got["result"]["test_split_read_in_this_lab"] == 2
    # The page's caption is a whole sentence with typographic apostrophes (lab-sq7); the count's file keeps its own
    # note, which no reader compares, so records written before keep the same text.
    shown = got["test_split"]["about"]
    assert shown == student_jobs.LAB_READS_SHOWN and shown[0].isupper() and shown.endswith(".")
    assert "'" not in shown and "’" in shown
    stored = json.loads((connected.data_dir / "distil" / student_jobs.LAB_READS).read_text(encoding="utf-8"))
    assert stored["about"] == student_jobs.LAB_READS_ABOUT
    preview = connected.client.get(f"/api/deletions/distil-student/{first}").json()
    assert connected.client.post(f"/api/deletions/distil-student/{first}",
                                 json={"token": preview["token"]}).status_code == 200
    after = connected.client.get("/api/distil/overview").json()["test_split"]
    assert after["reads_in_this_lab"] == 2  # deleting a student does not take its read back
    listed = connected.client.get("/api/distil/students").json()
    assert listed[0]["test_reads"] == 1

    (connected.data_dir / "distil" / student_jobs.LAB_READS).write_text("{", encoding="utf-8")
    third, _ = trained(connected, set_id)
    refused = connected.client.post(f"/api/distil/students/{third}/evaluate", json={}, headers=world.PAGE)
    assert refused.status_code == 409 and error(refused)["code"] == "distil_lab_reads_damaged"
    assert students.StudentStore(connected.data_dir).read_test_reads(third) is None  # nothing was read
    assert connected.client.get("/api/distil/overview").json()["test_split"]["readable"] is False
    assert connected.app.state.distil.gate.busy() is None and connected.app.state.distil.busy() is None


def test_a_scoring_job_waits_for_the_knowledge_base_lab_rather_than_spend_its_read(connected, teacher):
    """The test split is read and labelled before the students are scored inside that lab's lease: work started
    there meanwhile must not end the scoring with the read spent and nothing kept."""
    set_id = world.write_set(connected.data_dir, world.small_rows())
    student_id, _ = trained(connected, set_id)
    teacher.hold_label_at = 2
    knowledge = connected.app.state.knowledge
    reply = connected.client.post(f"/api/distil/students/{student_id}/evaluate", json={}, headers=world.PAGE)
    assert reply.status_code == 200, reply.text
    assert teacher.entered.wait(30)
    held, release = threading.Event(), threading.Event()
    other = threading.Thread(target=lambda: knowledge.inspect(lambda stop: (held.set(), release.wait(30))))
    other.start()
    assert held.wait(5)
    teacher.release.set()
    try:
        world.wait_for(lambda: (connected.app.state.distil.students.running() or {}).get("id") is None
                       or "waiting" in (connected.client.get(f"/api/distil/students/{student_id}").json()
                                        .get("progress") or {}).get("stage", ""))
    finally:
        release.set()
        other.join()
    world.wait_for(lambda: connected.app.state.distil.students.running() is None)
    got = connected.client.get(f"/api/distil/students/{student_id}").json()
    assert got["evaluation"]["state"] == "complete", got["evaluation"]
    assert len(got["test_reads"]) == 1 and got["result"]["test_n"] == len(world.STAND_IN)
    assert not knowledge.busy() and connected.app.state.distil.busy() is None


@pytest.mark.parametrize("damage", ["a folder", "too large", "not json"])
def test_a_students_test_reads_that_cannot_be_read_refuse_scoring_and_are_never_written_over(connected, damage):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    student_id, _ = trained(connected, set_id)
    path = connected.data_dir / "distil" / "students" / student_id / students.TEST_READS
    if damage == "a folder":
        path.mkdir()
    else:
        path.write_bytes(b" " * (students.MAX_TEST_READS_BYTES + 1) if damage == "too large" else b"{")
    refused = connected.client.post(f"/api/distil/students/{student_id}/evaluate", json={"change": "again"},
                                    headers=world.PAGE)
    assert refused.status_code == 409 and error(refused)["code"] == "distil_test_reads_damaged"
    assert path.is_dir() if damage == "a folder" else path.stat().st_size > 0
    got = connected.client.get(f"/api/distil/students/{student_id}").json()
    assert got["test_reads"] is None and got["test_split"]["reads_in_this_lab"] == 0
    assert connected.client.get("/api/distil/students").json()[0]["test_reads"] is None
    assert connected.app.state.distil.busy() is None and connected.app.state.distil.gate.busy() is None


def test_scoring_is_refused_before_training_ends_and_when_the_teacher_has_changed(connected, fake, monkeypatch):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    student_id, _ = trained(connected, set_id)
    kept = students.StudentStore(connected.data_dir)
    record = kept.record(student_id)
    kept.write_record({**record, "state": "stopped"})
    early = connected.client.post(f"/api/distil/students/{student_id}/evaluate", json={}, headers=world.PAGE)
    assert early.status_code == 409 and error(early)["code"] == "distil_student_not_trained"
    kept.write_record(record)
    fake.version = "0.41.0"
    changed = connected.client.post(f"/api/distil/students/{student_id}/evaluate", json={}, headers=world.PAGE)
    assert changed.status_code == 409 and error(changed)["code"] == "distil_teacher_changed"
    assert "Ollama's version is 0.41.0 now; the set was written with 0.40.16" in error(changed)["message"]
    assert "new set" in error(changed)["hint"]
    assert kept.read_test_reads(student_id) is None  # refused before the test split was opened
    assert connected.app.state.distil.gate.busy() is None and connected.app.state.distil.busy() is None


def test_a_scoring_job_that_fails_after_the_read_keeps_the_read_and_frees_everything(connected, fake):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    student_id, _ = trained(connected, set_id)
    fake.script = lambda body: __import__("httpx").Response(500, json={"error": "gone"})
    connected.client.post(f"/api/distil/students/{student_id}/evaluate", json={}, headers=world.PAGE)
    world.wait_for(lambda: connected.app.state.distil.students.running() is None)
    got = connected.client.get(f"/api/distil/students/{student_id}").json()
    assert got["evaluation"]["state"] == "failed" and got["evaluation"]["error"]["hint"]
    assert len(got["test_reads"]) == 1 and got["result"] is None
    assert connected.app.state.distil.gate.busy() is None and connected.app.state.distil.busy() is None
    assert not connected.app.state.knowledge.busy()


# ---- deletion, reset ----


def test_deleting_a_set_lists_and_deletes_its_students_with_it(connected):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    student_id, _ = trained(connected, set_id)
    other_set = world.write_set(connected.data_dir, world.small_rows())
    preview = connected.client.get(f"/api/deletions/distil-set/{set_id}").json()
    assert [item["kind"] for item in preview["items"]] == ["distilled student", "synthetic set"]
    assert preview["items"][0]["id"] == student_id and not preview["blocked"]
    catalogue = {row["id"] for row in connected.client.get("/api/deletions/distil-set").json()}
    assert catalogue == {set_id, other_set}
    done = connected.client.post(f"/api/deletions/distil-set/{set_id}", json={"token": preview["token"]})
    assert done.status_code == 200, done.text
    assert connected.client.get("/api/distil/students").json() == []
    assert [row["id"] for row in connected.client.get("/api/distil/sets").json()] == [other_set]


def test_a_student_being_trained_cannot_be_deleted_nor_its_set(connected, monkeypatch):
    set_id = world.write_set(connected.data_dir, world.small_rows())
    gate, original = threading.Event(), train.train

    def held(rows, arm, seed, chosen, **kwargs):
        gate.set()
        return original(rows, arm, seed, {**chosen, "steps": 20_000}, **kwargs)

    monkeypatch.setattr(train, "train", held)
    started = connected.client.post("/api/distil/students", json={"set_id": set_id, **QUICK}).json()
    assert gate.wait(30)
    for kind, item in (("distil-student", started["id"]), ("distil-set", set_id)):
        preview = connected.client.get(f"/api/deletions/{kind}/{item}").json()
        assert preview["blocked"] and "being trained" in preview["working"]
        refused = connected.client.post(f"/api/deletions/{kind}/{item}", json={"token": preview["token"]})
        assert refused.status_code == 409 and error(refused)["code"] == "deletion_busy"
    reset = connected.client.get("/api/settings/reset-preview").json()
    refused = connected.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA",
                                                                 "token": reset["token"]})
    assert refused.status_code == 409 and error(refused)["code"] == "reset_busy"
    connected.client.post(f"/api/distil/students/{started['id']}/stop")
    world.wait_for(lambda: connected.app.state.distil.students.running() is None)


def test_a_damaged_student_is_listed_and_can_be_deleted_and_a_link_cannot(connected, tmp_path):
    root = connected.data_dir / "distil" / "students"
    bad = "st-20261228-090000000-000000"
    (root / bad).mkdir(parents=True)
    (root / bad / students.RECORD).write_text("[" * 200_000 + "]" * 200_000, encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "precious").write_text("kept", encoding="utf-8")
    os.symlink(outside, root / "st-20261228-090000000-111111")
    listed = connected.client.get("/api/distil/students")
    assert listed.status_code == 200 and [row["id"] for row in listed.json()] == [bad]
    assert listed.json()[0]["damaged"] is True
    assert connected.client.get("/api/distil/overview").status_code == 200
    got = connected.client.get(f"/api/distil/students/{bad}")
    assert got.status_code == 409 and error(got)["code"] == "distil_student_damaged"
    link = connected.client.get("/api/deletions/distil-student/st-20261228-090000000-111111")
    assert link.status_code == 404
    preview = connected.client.get(f"/api/deletions/distil-student/{bad}").json()
    assert "could not be read" in preview["items"][0]["name"]
    assert connected.client.post(f"/api/deletions/distil-student/{bad}",
                                 json={"token": preview["token"]}).status_code == 200
    assert (outside / "precious").read_text(encoding="utf-8") == "kept"
    assert connected.client.get("/api/distil/students").json() == []


def test_a_damaged_set_is_listed_and_a_link_named_like_a_set_is_not(connected, tmp_path):
    root = connected.data_dir / "distil" / "sets"
    bad = "s-20261228-090000000-000000"
    (root / bad).mkdir(parents=True)
    (root / bad / "plan.json").write_text('{"id": 5', encoding="utf-8")
    os.symlink(tmp_path, root / "s-20261228-090000000-111111")
    listed = connected.client.get("/api/distil/sets")
    assert listed.status_code == 200 and [(row["id"], row.get("damaged")) for row in listed.json()] == [(bad, True)]
    preview = connected.client.get(f"/api/deletions/distil-set/{bad}").json()
    assert "could not be read" in preview["items"][0]["name"]


def test_the_reset_names_the_lesson_and_empties_it(connected):
    from modellab.reset_data import COLLECTIONS, WRITER_PREFIXES

    assert "Distillation lesson" in COLLECTIONS["distil"] and "distil-" in WRITER_PREFIXES
    assert student_jobs.THREAD.startswith("distil-") and generate.THREAD.startswith("distil-")
    set_id = world.write_set(connected.data_dir, world.small_rows())
    trained(connected, set_id)
    preview = connected.client.get("/api/settings/reset-preview").json()
    assert "distil" in [entry["path"] for entry in preview["entries"]]
    done = connected.client.post("/api/settings/reset", json={"confirmation": "DELETE MODEL LAB DATA",
                                                              "token": preview["token"]})
    assert done.status_code == 200, done.text
    assert not (connected.data_dir / "distil").exists()
    assert connected.client.get("/api/distil/students").json() == [] and connected.client.get(
        "/api/distil/sets").json() == []


def test_the_system_reports_the_lab_busy_only_while_the_lesson_works(connected, monkeypatch):
    assert connected.client.get("/api/system").json()["activity"]
    assert connected.app.state.distil.busy() is None


def test_test_reads_record_a_reason_given_for_a_repeat(tmp_path):
    reads = evaluate.TestReads(tmp_path / "reads.json")
    reads.open({"a": 1}, items=())
    reads.open({"a": 1}, change="because", items=())
    assert reads.reads()[1] == {**reads.reads()[1], "repeat": True, "change": "because"}
    assert Path(tmp_path / "reads.json").exists()
