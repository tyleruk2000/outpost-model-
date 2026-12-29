"""The web fixture for the distillation screen (phase 3b, lab-asr.4), made by the lab's own server code.

Every reply in `web/src/features/distil/distilFixture.json` is made here through the real
routes and jobs, with the lesson's calls sent to a scripted stand-in for Ollama in
process (`distil_world.Teacher`). The stand-in answers each generation call with the
recorded set's real reply for that call (phase 2, 28 December 2026), and each labelling
call with a copy of a real labelling reply carrying the label the recorded labelling pass
gave that line, always certain (or, for the 22 lines whose recorded reply could not be
read, a reply cut short); so the set's lines and the funnel's counts are the recorded
set's, its certainty figures are not. The students are Tiny, trained for 20
updates on this machine, and scored on fourteen queries written for the tests in place of
the authored test split, which no test reads: no score of theirs means anything. The
lesson's **recorded** result (`recorded`) is reduced from phase 3's committed record
(`fixtures/distil/students/`), and labelled so.

Without `MODELLAB_WRITE_DISTIL_FIXTURE=1` everything is made again and compared with the
saved file: the same field names everywhere, and the same facts where the code is
deterministic (states, phases, the funnel's counts, every refusal's code and words, the
plans, the recorded result). Times, ids, dates and the trained students' numbers are not
compared. With it the file is written again:

    cd server && MODELLAB_WRITE_DISTIL_FIXTURE=1 uv run --offline pytest tests/test_distil_fixture.py -q -n0
"""

import json
import os
import re
import socket
import threading
from pathlib import Path

import httpx
import pytest

import distil_world as world
from conftest import running_lab
from modellab.distil import lab as distil_lab
from modellab.distil import store, student_jobs, students, task, train
from modellab.knowledge import ollama_transport as ollama

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "distil" / "distilFixture.json"
STUDENTS = world.HERE / "students"
ABOUT = ("Made by the lab's own server code (server/tests/test_distil_fixture.py) through its real routes and jobs, "
         "with the lesson's calls sent to a scripted stand-in for Ollama: generation calls are answered with the "
         "recorded set's real replies (28 December 2026), labelling calls with copies of real labelling replies "
         "carrying the recorded label, always certain (a reply cut short for the 22 lines whose recorded reply could "
         "not be read). So the set's lines and funnel counts are the recorded set's "
         "and its certainty figures are not. The students are Tiny, trained for 20 updates, and scored on fourteen "
         "queries written for the tests in place of the authored test split: none of their scores means anything. "
         "The key 'recorded' holds the lesson's recorded result, reduced from phase 3's committed record. Remake it "
         "with MODELLAB_WRITE_DISTIL_FIXTURE=1.")
STEPS = 20
STUDENT = {"candidate": "tiny-500", "steps": STEPS, "seeds": 2, "arms": "both"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setattr(distil_lab, "authored_test", lambda: world.STAND_IN)

    def refuse(*args, **kwargs):
        raise AssertionError("the distillation fixture tried to connect out")

    monkeypatch.setattr(socket.socket, "connect", refuse)


def _error(reply) -> dict:
    return {"status": reply.status_code, "body": reply.json()}


def _idle(lab):
    world.wait_for(lambda: lab.app.state.distil.busy() is None, 300)


def _recorded() -> dict:
    """The lesson's one read of the authored test split, reduced from phase 3's committed record."""
    final = json.loads((STUDENTS / "final.json").read_text(encoding="utf-8"))
    frozen = json.loads((STUDENTS / "frozen.json").read_text(encoding="utf-8"))
    reads = json.loads((STUDENTS / "test_reads.json").read_text(encoding="utf-8"))["reads"]

    def rate(value):
        return {key: value[key] for key in ("k", "n", "rate", "low", "high", "shown", "reason", "method")}

    def paired(value):
        return {key: value[key] for key in ("n", "both_right", "only_a", "only_b", "both_wrong", "difference", "low",
                                            "high", "p_exact", "shown", "verdict", "method")}

    names = {"teacher": "Teacher qwen3:1.7b", "rule": "Keyword rule", "word-counts-hard": "Word counter, hard",
             "word-counts-soft": "Word counter, soft", "gpt-hard-seed-0": "GPT student, hard, seed 0",
             "gpt-hard-seed-1": "GPT student, hard, seed 1", "gpt-hard-seed-2": "GPT student, hard, seed 2",
             "gpt-soft-seed-0": "GPT student, soft, seed 0", "gpt-untrained": "GPT student, untrained (update 0)"}
    models = []
    for key, label in names.items():
        model = final["models"][key]
        held = model.get("teacher_written") or {}
        models.append({"id": key, "label": label, "test": rate(model["test"]["overall"]),
                       "minus_teacher": paired(model["minus_teacher"]) if "minus_teacher" in model else None,
                       "teacher_written": rate(held) if "k" in held else None,
                       "agreement_with_teacher": rate(model["agreement_with_teacher"])
                       if "agreement_with_teacher" in model else None})
    comparisons = final["comparisons"]
    return {
        "label": "Recorded on 28 December 2026 on the owner's Mac (the lesson's one read of the authored test split)",
        "read_at": reads[0]["at"], "reads": len(reads), "configuration_sha256": reads[0]["configuration_sha256"],
        "teacher": frozen["teacher"], "student": frozen["student"], "seeds": frozen["seeds"],
        "soft_seeds": frozen["soft_seeds"], "threads": frozen["threads"], "training_rows": frozen["training_rows"],
        "held_rows": frozen["held_rows"], "test_n": final["test_n"], "dev_n": final["dev_n"],
        "limits": {"labelling_call": {"read_seconds": 30, "overall_seconds": 120, "max_reply_bytes": 64 * 1024,
                                      "num_predict": 16},
                   "general_requests": {"sent_under": "the labelling call's limits", "num_predict": 64},
                   "student_seconds": train.MAX_SECONDS},
        "models": models, "median_hard_seed": comparisons["median_hard_seed"],
        "comparisons": {
            "teacher_minus_rule": paired(comparisons["teacher_minus_rule"]),
            "word_counts_hard_minus_rule": paired(comparisons["word_counts_hard_minus_rule"]),
            "word_counts_soft_minus_hard": paired(comparisons["word_counts_soft_minus_hard"]),
            "gpt_hard_minus_word_counts_hard": {seed: paired(value) for seed, value in
                                                comparisons["gpt_hard_minus_word_counts_hard"].items()},
            "gpt_hard_minus_rule": {seed: paired(value) for seed, value in comparisons["gpt_hard_minus_rule"].items()},
            "soft_minus_hard": {"by_seed": {seed: paired(value) for seed, value in
                                            comparisons["soft_against_hard"]["by_seed"].items()},
                                "sentence": comparisons["soft_against_hard"]["sentence"],
                                "note": comparisons["soft_against_hard"]["note"]}},
        "general_requests": rate(final["lost"]["general"]["teacher"]),
        "source": "server/tests/fixtures/distil/students/final.json, frozen.json and test_reads.json",
    }


class Held:
    """`train.train` that waits inside arm `at` (arm, seed) at update `step` until released."""

    def __init__(self, original, at, step):
        self.original, self.at, self.step = original, at, step
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self, rows, arm, seed, chosen, **kwargs):
        given = kwargs.pop("progress")

        def progress(step, curve):
            given(step, curve)
            if (arm, seed) == self.at and step == self.step:
                self.entered.set()
                self.release.wait(60)
        return self.original(rows, arm, seed, chosen, progress=progress, **kwargs)


def _make(lab, monkeypatch) -> dict:
    client = lab.client
    page = world.PAGE
    out = {"about": ABOUT, "made_with": "the scripted stand-in for Ollama, in process", "real_model": False}
    out["overview_empty"] = client.get("/api/distil/overview").json()
    out["sets_empty"] = client.get("/api/distil/sets").json()
    out["students_empty"] = client.get("/api/distil/students").json()
    refusals = out["refusals"] = {}
    refusals["no_page_header"] = _error(client.post("/api/distil/sets", json={}))

    teacher = world.Teacher(hold_at=5)
    fake = world.ollama(teacher)
    world.connect(lab, fake)
    refusals["plan_refused"] = _error(client.post("/api/distil/sets", json={"repeats": 20}, headers=page))
    out["teacher_check"] = client.post("/api/distil/teacher-check", json={}, headers=page).json()

    # A set, seen at each stage: generating, stopping, stopped, labelling, complete and cleaned.
    started = client.post("/api/distil/sets", json={}, headers=page).json()
    set_id = started["id"]
    out["set_started"] = started
    assert teacher.entered.wait(30)
    out["set_generating"] = client.get(f"/api/distil/sets/{set_id}").json()
    refusals["teacher_check_while_writing"] = _error(client.post("/api/distil/teacher-check", json={}, headers=page))
    refusals["second_set"] = _error(client.post("/api/distil/sets", json={}, headers=page))
    out["set_stopping"] = client.post(f"/api/distil/sets/{set_id}/stop").json()
    teacher.release.set()
    _idle(lab)
    out["set_stopped"] = client.get(f"/api/distil/sets/{set_id}").json()
    teacher.hold_at, teacher.hold_label_at = None, len(teacher.labelled) + 10
    teacher.entered.clear()
    teacher.release.clear()
    out["set_resumed"] = client.post(f"/api/distil/sets/{set_id}/resume", headers=page).json()
    assert teacher.entered.wait(60)
    out["set_labelling"] = client.get(f"/api/distil/sets/{set_id}").json()
    teacher.release.set()
    _idle(lab)
    out["set_cleaned"] = client.get(f"/api/distil/sets/{set_id}").json()
    out["clean_again_no_relabel_filter"] = client.post(f"/api/distil/sets/{set_id}/clean",
                                                       json={"relabel_filter": False}).json()
    client.post(f"/api/distil/sets/{set_id}/clean", json={})
    out["dataset_saved"] = client.post(f"/api/distil/sets/{set_id}/dataset", json={"form": "labelled"}).json()

    # A set that fails (three calls in a row refused), and its resume refused when the teacher changed.
    teacher.hold_label_at, teacher.fail_from, before = None, teacher.generated + 1, teacher.generated
    failed_id = client.post("/api/distil/sets", json={"repeats": 1}, headers=page).json()["id"]
    _idle(lab)
    out["set_failed"] = client.get(f"/api/distil/sets/{failed_id}").json()
    assert teacher.generated == before + 3
    fake.version = "0.41.0"
    refusals["resume_teacher_changed"] = _error(client.post(f"/api/distil/sets/{failed_id}/resume", headers=page))
    fake.version = "0.40.16"
    teacher.fail_from = None
    out["sets"] = client.get("/api/distil/sets").json()

    # A student: queued, training, stopped, resumed, finished.
    small = world.write_set(lab.data_dir, [row for row in world.small_rows() if row["label"] != "food"])
    refusals["set_too_small"] = _error(client.post("/api/distil/students", json={"set_id": small, **STUDENT}))
    refusals["unknown_candidate"] = _error(client.post("/api/distil/students",
                                                       json={"set_id": set_id, "candidate": "huge"}))
    knowledge, held, release = lab.app.state.knowledge, threading.Event(), threading.Event()
    lease = threading.Thread(target=lambda: knowledge.inspect(lambda stop: (held.set(), release.wait(30))))
    lease.start()
    assert held.wait(10)
    refusals["knowledge_busy"] = _error(client.post("/api/distil/students", json={"set_id": set_id, **STUDENT}))
    release.set()
    lease.join()
    hold = Held(train.train, ("hard", 1), 10)
    monkeypatch.setattr(train, "train", hold)
    out["student_queued"] = client.post("/api/distil/students", json={"set_id": set_id, **STUDENT}).json()
    student_id = out["student_queued"]["id"]
    assert hold.entered.wait(300)
    out["student_training"] = client.get(f"/api/distil/students/{student_id}").json()
    out["overview_busy"] = client.get("/api/distil/overview").json()
    refusals["second_student"] = _error(client.post("/api/distil/students", json={"set_id": set_id, **STUDENT}))
    refusals["evaluate_while_training"] = _error(client.post(f"/api/distil/students/{student_id}/evaluate", json={},
                                                             headers=page))
    preview = client.get(f"/api/deletions/distil-student/{student_id}").json()
    refusals["delete_while_training"] = _error(client.post(f"/api/deletions/distil-student/{student_id}",
                                                           json={"token": preview["token"]}))
    out["student_stopping"] = client.post(f"/api/distil/students/{student_id}/stop").json()
    hold.release.set()
    _idle(lab)
    out["student_stopped"] = client.get(f"/api/distil/students/{student_id}").json()
    refusals["evaluate_not_trained"] = _error(client.post(f"/api/distil/students/{student_id}/evaluate", json={},
                                                          headers=page))
    monkeypatch.setattr(train, "train", hold.original)
    out["student_resumed"] = client.post(f"/api/distil/students/{student_id}/resume").json()
    _idle(lab)
    out["student_finished"] = client.get(f"/api/distil/students/{student_id}").json()
    refusals["resume_complete"] = _error(client.post(f"/api/distil/students/{student_id}/resume"))

    # Scored once on the stand-in for the test split; a second read refused without a reason.
    out["evaluation_started"] = client.post(f"/api/distil/students/{student_id}/evaluate",
                                            json={"include_teacher_general": True}, headers=page).json()
    _idle(lab)
    out["student_evaluated"] = client.get(f"/api/distil/students/{student_id}").json()
    refusals["evaluate_again"] = _error(client.post(f"/api/distil/students/{student_id}/evaluate", json={},
                                                    headers=page))
    fake.version = "0.41.0"
    refusals["evaluate_teacher_changed"] = _error(client.post(f"/api/distil/students/{student_id}/evaluate",
                                                              json={"change": "a reason"}, headers=page))
    fake.version = "0.40.16"
    out["students"] = client.get("/api/distil/students").json()
    out["overview"] = client.get("/api/distil/overview").json()
    out["deletion_sets"] = client.get("/api/deletions/distil-set").json()
    out["deletion_set_preview"] = client.get(f"/api/deletions/distil-set/{set_id}").json()
    out["deletion_students"] = client.get("/api/deletions/distil-student").json()
    _more(lab, monkeypatch, out, set_id=set_id, failed_id=failed_id, fake=fake, teacher=teacher)
    out["recorded"] = _recorded()
    return out


def _quick_student(lab, set_id: str, **body) -> str:
    started = lab.client.post("/api/distil/students", json={"set_id": set_id, "candidate": "tiny-500", "steps": 2,
                                                            "seeds": 1, "arms": "hard", **body})
    assert started.status_code == 200, started.text
    _idle(lab)
    return started.json()["id"]


def _more(lab, monkeypatch, out: dict, *, set_id: str, failed_id: str, fake, teacher) -> None:
    """The states and refusals phase 3b's review found missing (added in phase 4, before the screen used them)."""
    client, page = lab.client, world.PAGE
    distil = lab.app.state.distil
    refusals = out["refusals"]
    out["plan_default"] = client.post("/api/distil/plan", json={}).json()
    out["plan_refused"] = client.post("/api/distil/plan", json={"repeats": 20}).json()
    out["set_lines"] = client.get(f"/api/distil/sets/{set_id}/lines", params={"limit": 20}).json()
    # Read it and the 20-token view: one entry of each journal, as kept (phase 5).
    out["set_entry_generate"] = client.get(f"/api/distil/sets/{set_id}/entries/generate/1").json()
    out["set_entry_label"] = client.get(f"/api/distil/sets/{set_id}/entries/label/1").json()
    refusals["entry_missing"] = _error(client.get(f"/api/distil/sets/{set_id}/entries/generate/100000"))

    # Refusals of a start: other Ollama work, the teacher held by another job, a lab stopping.
    others = distil._others
    distil._others = lambda: ["the evaluation lab is scoring a run"]
    refusals["set_shared"] = _error(client.post("/api/distil/sets", json={}, headers=page))
    distil._others = others
    token = distil.gate.claim("A student is being scored with the teacher")
    refusals["teacher_busy"] = _error(client.post("/api/distil/teacher-check", json={}, headers=page))
    distil.gate.release(token)
    distil._closed = True
    refusals["closed"] = _error(client.post(f"/api/distil/sets/{set_id}/clean", json={}))
    distil._closed = False
    refusals["set_empty"] = _error(client.post("/api/distil/students", json={"set_id": failed_id}))

    # A set a stopped lab left being written reads left running when the lab starts again.
    left = world.write_set(lab.data_dir, [], state="running")
    plans = store.SetStore(lab.data_dir)
    plans.write_plan({**plans.read_plan(left), "phase": "generating"})
    distil.sets.recover()
    out["set_left_running"] = client.get(f"/api/distil/sets/{left}").json()

    # Students that a stopped lab left training, that failed, and that met their time limit.
    leaving = _quick_student(lab, set_id)
    kept = students.StudentStore(lab.data_dir)
    kept.write_record({**kept.record(leaving), "state": "training"})
    distil.students.recover()
    out["student_left_running"] = client.get(f"/api/distil/students/{leaving}").json()

    def broken(*args, **kwargs):
        raise RuntimeError("a fault inside the trainer")

    original = train.train
    monkeypatch.setattr(train, "train", broken)
    out["student_failed"] = client.get(f"/api/distil/students/{_quick_student(lab, set_id)}").json()
    monkeypatch.setattr(train, "train", original)
    monkeypatch.setattr(distil.students, "student_seconds", 0)
    out["student_time_limit"] = client.get(f"/api/distil/students/{_quick_student(lab, set_id)}").json()
    monkeypatch.setattr(distil.students, "student_seconds", train.MAX_SECONDS)

    # A student scored while the knowledge-base lab starts work: the scoring waits for it.
    scored = _quick_student(lab, set_id)
    teacher.entered.clear()
    teacher.release.clear()
    teacher.hold_label_at = len(teacher.labelled) + 2

    def reference_refused(body):
        if body.get("model") == student_jobs.REFERENCE:
            return httpx.Response(500, json={"error": "the stand-in refuses the reference"})
        return teacher(body)

    fake.script = reference_refused
    started = client.post(f"/api/distil/students/{scored}/evaluate", json={"include_small_reference": True},
                          headers=page)
    assert started.status_code == 200, started.text
    assert teacher.entered.wait(30)
    out["student_scoring"] = client.get(f"/api/distil/students/{scored}").json()
    knowledge, held, release = lab.app.state.knowledge, threading.Event(), threading.Event()
    lease = threading.Thread(target=lambda: knowledge.inspect(lambda stop: (held.set(), release.wait(60))))
    lease.start()
    assert held.wait(10)
    teacher.release.set()
    teacher.hold_label_at = None
    world.wait_for(lambda: "waiting" in ((client.get(f"/api/distil/students/{scored}").json().get("progress") or {})
                                         .get("stage") or ""), 60)
    out["student_scoring_waiting"] = client.get(f"/api/distil/students/{scored}").json()
    release.set()
    lease.join()
    _idle(lab)
    out["student_reference_error"] = client.get(f"/api/distil/students/{scored}").json()
    fake.script = teacher

    # The lab's count of test reads unreadable: the overview says so and scoring is refused.
    reads = lab.data_dir / "distil" / student_jobs.LAB_READS
    saved_reads = reads.read_bytes()
    reads.write_bytes(b"{")
    out["overview_count_unreadable"] = client.get("/api/distil/overview").json()
    refusals["lab_reads_damaged"] = _error(client.post(f"/api/distil/students/{scored}/evaluate",
                                                       json={"change": "a reason"}, headers=page))
    reads.write_bytes(saved_reads)
    # A student's own record of its reads unreadable, then its copied lines changed.
    own = lab.data_dir / "distil" / "students" / scored / students.TEST_READS
    saved_own = own.read_bytes()
    own.write_bytes(b"{")
    refusals["test_reads_damaged"] = _error(client.post(f"/api/distil/students/{scored}/evaluate",
                                                        json={"change": "a reason"}, headers=page))
    own.write_bytes(saved_own)
    rows = lab.data_dir / "distil" / "students" / scored / "rows.jsonl"
    saved_rows = rows.read_bytes()
    rows.write_bytes(saved_rows.replace(b"water", b"watre", 1))
    refusals["student_rows"] = _error(client.post(f"/api/distil/students/{scored}/evaluate",
                                                  json={"change": "a reason"}, headers=page))
    rows.write_bytes(saved_rows)
    # A second scoring, with its reason, that fails after the read: the read is kept, the scores are not.
    fake.script = lambda body: httpx.Response(500, json={"error": "the stand-in refuses"})
    client.post(f"/api/distil/students/{scored}/evaluate", json={"change": "Ollama was restarted"}, headers=page)
    _idle(lab)
    out["evaluation_failed"] = client.get(f"/api/distil/students/{scored}").json()
    fake.script = teacher

    # The store full, then damaged records in both lists.
    monkeypatch.setattr(student_jobs, "MAX_STUDENTS", len(kept.ids()))
    refusals["students_full"] = _error(client.post("/api/distil/students", json={"set_id": set_id, **STUDENT}))
    monkeypatch.setattr(student_jobs, "MAX_STUDENTS", students.MAX_STUDENTS)
    # Dated after any real record, so it stays first in the newest-first list whatever day the test runs.
    damaged_set = lab.data_dir / "distil" / "sets" / "s-99991231-235959000-000000"
    damaged_set.mkdir(parents=True)
    (damaged_set / "plan.json").write_text('{"id": 5', encoding="utf-8")
    out["sets_with_damaged"] = client.get("/api/distil/sets").json()
    damaged_student = lab.data_dir / "distil" / "students" / "st-99991231-235959000-000000"
    damaged_student.mkdir(parents=True)
    (damaged_student / students.RECORD).write_text('{"id": 5', encoding="utf-8")
    out["students_with_damaged"] = client.get("/api/distil/students").json()


def _scrub(value, data_dir: str):
    """Ids by their kind, the data folder's path never; everything else as made."""
    text = json.dumps(value, ensure_ascii=False)
    text = text.replace(data_dir, "<data>")
    return json.loads(text)


VOLATILE = re.compile(r"(^|_)(at|created|started|ended|made|saved|finished|seconds|ms|load|loads|duration|token|"
                      r"expires_in|fingerprint|curve|bytes|threads|sha256|digest_now|progress|tokens_per_second|"
                      r"load_start|load_end|load_1m|started_at|finished_at|lab_ms|metrics|timing|time|trade|"
                      r"conditions|students|answers|models|comparisons|lost|dev|free_answer_not_a_label|"
                      r"word_count_heaviest|teacher_certainty|gpt_hard_seeds|reference_error|result|arms|id|"
                      r"dataset_id|set_id|student_id|configuration_sha256|configuration|request_sha256|"
                      r"reply_sha256|rows|teacher_check|items|done|step|index|seed|path|name|files|title)$")


def _shape(value):
    """Field names and kinds, recursively (a list by its first entry)."""
    if isinstance(value, dict):
        return {key: _shape(item) for key, item in sorted(value.items())}
    if isinstance(value, list):
        return [_shape(value[0])] if value else []
    return type(value).__name__ if value is not None else "null"


def _facts(value):
    """What must not drift: every value under keys that the code makes the same each time."""
    if isinstance(value, dict):
        return {key: _facts(item) for key, item in sorted(value.items()) if not VOLATILE.search(key)}
    if isinstance(value, list):
        return [_facts(item) for item in value]
    if isinstance(value, float):
        return round(value, 6)
    return value


def test_the_fixture_is_made_by_the_routes_and_matches_the_saved_file(tmp_path, monkeypatch):
    data = tmp_path / "data"
    with running_lab(data) as lab:
        made = _scrub(_make(lab, monkeypatch), str(data.resolve()))
        made = _scrub(made, str(data))
    text = json.dumps(made, ensure_ascii=False, indent=1) + "\n"
    for marker in ("/Users/", "/private/", "/var/folders", "/home/", "/tmp/", str(tmp_path), os.path.expanduser("~")):
        assert marker not in text, marker
    if os.environ.get("MODELLAB_WRITE_DISTIL_FIXTURE") == "1":
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(text, encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for key in made:
        assert _shape(made[key]) == _shape(saved[key]), key
        assert _facts(made[key]) == _facts(saved[key]), key
    assert sorted(made) == sorted(saved)


def test_the_fixture_holds_every_state_the_screen_needs():
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["sets_empty"] == [] and saved["students_empty"] == []
    assert (saved["set_generating"]["state"], saved["set_generating"]["phase"]) == ("running", "generating")
    assert saved["set_stopping"]["state"] == "stopping" and saved["set_stopped"]["state"] == "stopped"
    assert (saved["set_labelling"]["state"], saved["set_labelling"]["phase"]) == ("running", "labelling")
    assert saved["set_cleaned"]["state"] == "complete" and saved["set_failed"]["state"] == "failed"
    assert saved["student_queued"]["state"] == "queued" and saved["student_training"]["state"] == "training"
    assert saved["student_training"]["progress"]["arm"] == "hard" and saved["student_training"]["progress"]["seed"] == 1
    assert saved["student_stopped"]["state"] == "stopped" and sorted(saved["student_stopped"]["arms"]) == ["hard-0"]
    assert saved["student_resumed"]["state"] == "queued"
    assert saved["student_finished"]["state"] == "complete"
    assert sorted(saved["student_finished"]["arms"]) == ["hard-0", "hard-1", "soft-0"]
    assert saved["student_evaluated"]["evaluation"]["state"] == "complete"
    assert len(saved["student_evaluated"]["test_reads"]) == 1
    for name, refusal in saved["refusals"].items():
        assert refusal["status"] >= 400 and refusal["body"]["error"]["message"], name
        assert refusal["body"]["error"]["hint"], name
    assert saved["refusals"]["evaluate_again"]["body"]["error"]["code"] == "distil_test_read_again"
    assert saved["refusals"]["set_too_small"]["body"]["error"]["code"] == "distil_set_too_small"


def test_the_fixture_holds_one_entry_of_each_journal_for_read_it_and_the_twenty_tokens():
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    generation, labelling = saved["set_entry_generate"], saved["set_entry_label"]
    assert generation["matches_journal"] and generation["fields"]["call"] == 1 and generation["tokens"] is None
    assert labelling["matches_journal"] and len(labelling["tokens"]["tokens"]) == 20
    assert labelling["fields"]["text"] not in {item.query for item in task.load_authored().test}
    assert saved["refusals"]["entry_missing"]["body"]["error"]["code"] == "distil_entry_missing"


def test_the_fixture_holds_the_states_and_refusals_phase_3bs_review_found_missing():
    """Phase 4 (the screen) needs each of these; the review of phase 3b listed them as absent."""
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["plan_default"]["calls"] == 336 and saved["plan_default"]["first_call"]["number"] == 1
    assert saved["plan_refused"]["refusals"] and saved["plan_refused"]["first_call"] is None
    assert saved["set_lines"]["lines"] and saved["set_lines"]["total"] == saved["set_cleaned"]["funnel"]["counts"]["train"]
    assert saved["set_left_running"]["state"] == "left_running"
    assert saved["student_left_running"]["state"] == "left_running"
    assert saved["student_failed"]["state"] == "failed" and saved["student_failed"]["error"]["code"] == "distil_failed"
    assert saved["student_time_limit"]["state"] == "stopped"
    assert saved["student_time_limit"]["error"]["code"] == "distil_time_limit"
    assert saved["student_scoring"]["evaluation"]["state"] == "running"
    assert saved["student_scoring"]["progress"]["stage"].startswith("the teacher labels")
    assert saved["student_scoring_waiting"]["progress"]["stage"] == "waiting for the knowledge-base lab to finish its work"
    assert saved["student_reference_error"]["result"]["reference_error"]["message"]
    assert saved["evaluation_failed"]["evaluation"]["state"] == "failed"
    # A second scoring that failed keeps the first one's scores, and both reads are counted.
    failed = saved["evaluation_failed"]
    assert failed["evaluation"]["error"]["hint"] and failed["evaluation"]["change"] == "Ollama was restarted"
    assert failed["result"]["change"] is None and len(failed["test_reads"]) == 2
    assert any(row.get("damaged") for row in saved["sets_with_damaged"])
    assert any(row.get("damaged") for row in saved["students_with_damaged"])
    busy = saved["overview_busy"]["busy"]
    assert busy["student"] == {"id": saved["student_queued"]["id"], "kind": "training"}
    assert busy["excluded"] is None and saved["overview_busy"]["counts"]["students"] == 1
    unreadable = saved["overview_count_unreadable"]["test_split"]
    assert unreadable["readable"] is False and unreadable["reads_in_this_lab"] is None
    codes = {name: refusal["body"]["error"]["code"] for name, refusal in saved["refusals"].items()}
    for name, code in {"set_shared": "distil_shared", "teacher_busy": "distil_teacher_busy",
                       "students_full": "distil_students_full", "test_reads_damaged": "distil_test_reads_damaged",
                       "lab_reads_damaged": "distil_lab_reads_damaged", "student_rows": "distil_student_rows",
                       "set_empty": "distil_set_empty", "closed": "distil_closed"}.items():
        assert codes.get(name) == code, name


def test_the_fixtures_funnel_is_the_recorded_sets_and_its_record_says_what_is_stand_in():
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    summary = world.summary()
    counts = saved["set_cleaned"]["funnel"]["counts"]
    assert counts == {"train": summary["counts"]["train"], "held": summary["counts"]["held"]}
    assert saved["real_model"] is False and "none of their scores means anything" in saved["about"]


def test_the_recorded_result_is_the_one_read_of_28_december():
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))["recorded"]
    right = {model["id"]: (model["test"]["k"], model["test"]["n"]) for model in recorded["models"]}
    assert right == {"teacher": (175, 210), "rule": (93, 210), "word-counts-hard": (126, 210),
                     "word-counts-soft": (127, 210), "gpt-hard-seed-0": (61, 210), "gpt-hard-seed-1": (66, 210),
                     "gpt-hard-seed-2": (74, 210), "gpt-soft-seed-0": (69, 210), "gpt-untrained": (32, 210)}
    assert recorded["reads"] == 1 and recorded["teacher"]["model"] == "qwen3:1.7b"
    assert recorded["median_hard_seed"] == 1 and recorded["label"].startswith("Recorded on 28 December 2026")
    assert recorded["comparisons"]["teacher_minus_rule"]["verdict"] == "a-more"
    assert {seed: value["verdict"] for seed, value in recorded["comparisons"]["gpt_hard_minus_rule"].items()} == \
        {"0": "b-more", "1": "b-more", "2": "b-more"}
    assert recorded["comparisons"]["soft_minus_hard"]["sentence"] == \
        "On this set the two kinds of target cannot be told apart."
    assert recorded["limits"]["labelling_call"]["read_seconds"] == ollama.DISTIL_LABEL.read_seconds
    assert recorded["general_requests"]["k"] == 12 and student_jobs.CHOSEN == recorded["student"]["candidate"]["name"]
