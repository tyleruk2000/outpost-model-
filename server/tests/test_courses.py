"""Courses: progress kept on the server, do-it steps checked against the lab's own state,
and the course manifest the web app's content generates.

The manifest (`server/modellab/courses/manifest.json`) is written by the web app's
content test (`web/src/content/courses/courses.test.ts`); these tests read the real one.
"""

import json
import math
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from modellab.courses import checks, manifest
from modellab.courses.progress import FOLDER
from modellab.reset_data import COLLECTIONS


def _first(kind: str, *, check: str | None = None):
    """The first step of this kind in any course (with this check), as (course, lesson, step)."""
    for course in manifest.courses():
        for lesson in course["lessons"]:
            for step in lesson["steps"]:
                if step["kind"] == kind and (check is None or (step.get("check") or {}).get("name") == check):
                    return course["id"], lesson["id"], step["id"]
    raise AssertionError(f"no {kind} step" + (f" checked by {check}" if check else ""))


def _first_in(course_id: str, kind: str):
    """The first step of this kind in one course, as (lesson, step)."""
    for lesson in manifest.course(course_id)["lessons"]:
        for step in lesson["steps"]:
            if step["kind"] == kind:
                return lesson["id"], step["id"]
    raise AssertionError(f"no {kind} step in {course_id}")


def post(lab, course, lesson, step, result, review=False):
    return lab.client.post(f"/api/courses/{course}/steps", json={"lesson": lesson, "step": step, "result": result, "review": review})


def test_the_manifest_names_three_courses_with_unique_ids_and_only_registered_checks():
    courses = manifest.courses()
    assert len(courses) == 3
    ids = [course["id"] for course in courses]
    assert len(set(ids)) == 3
    for course in courses:
        assert course["title"] and course["lessons"]
        for lesson in course["lessons"]:
            assert 5 <= len(lesson["steps"]) <= 10, (course["id"], lesson["id"])
            assert len({step["id"] for step in lesson["steps"]}) == len(lesson["steps"])
            for step in lesson["steps"]:
                assert step["kind"] in manifest.KINDS
                if step["kind"] == "doit":
                    assert step["check"]["name"] in checks.CHECKS, step
                    checks.CHECKS[step["check"]["name"]].validate(step["check"]["params"])
                else:
                    assert step.get("check") is None
                for ref in step.get("checklist", []):
                    assert ref["name"] in checks.CHECKS, ref
                    checks.CHECKS[ref["name"]].validate(ref["params"])


def test_every_registered_check_is_tested():
    # Each check has its own test in a test_courses*.py module, which names it in its TESTED_CHECKS.
    import importlib
    from pathlib import Path

    tested = set()
    for path in sorted(Path(__file__).parent.glob("test_courses*.py")):
        tested |= getattr(importlib.import_module(path.stem), "TESTED_CHECKS", set())
    assert set(checks.CHECKS) == tested


def test_every_fact_an_authored_answer_relies_on_matches_the_code():
    facts = {fact["id"]: fact["value"] for fact in manifest.facts()}
    assert facts, "the manifest records no facts"
    assert set(facts) <= set(FACT_SOURCES), set(facts) - set(FACT_SOURCES)
    for name, value in facts.items():
        assert FACT_SOURCES[name]() == value, name


def _training_lesson_steps():
    import inspect

    from modellab.training import routes

    source = inspect.getsource(routes.start_training_lesson)
    return int(source.split('"steps": ')[1].split(",")[0])


def _greedy_below():
    from modellab.model.sampling import GREEDY_BELOW

    return GREEDY_BELOW


def _candidate_count():
    from modellab.model.sampling import CANDIDATE_COUNT

    return CANDIDATE_COUNT


def _byte_ids():
    # Byte-pair IDs 0 to 255 are the single bytes; joined pieces are numbered from 256.
    from modellab.tokenisers.bpe import BYTE_COUNT

    return BYTE_COUNT


def _default_vocab_size():
    from modellab.tokenisers.bpe import DEFAULT_VOCAB_SIZE

    return DEFAULT_VOCAB_SIZE


def _tiny_context():
    # The step says "The Tiny preset and the short training run both use 64".
    from modellab.model.gpt import PRESETS

    assert _training_lesson_setting("block_size") == PRESETS["tiny"]["block_size"]
    return PRESETS["tiny"]["block_size"]


FACT_SOURCES = {
    "training_lesson_steps": _training_lesson_steps,
    "greedy_below": _greedy_below,
    "candidate_count": _candidate_count,
    "bpe_first_join_id": _byte_ids,
    "tiny_context": _tiny_context,
    "bpe_default_vocab_size": _default_vocab_size,
    # How a model learns.
    "training_lesson_batch_size": lambda: _training_lesson_setting("batch_size"),
    "eval_batches": lambda: __import__("modellab.training.lesson", fromlist=["EVAL_BATCHES"]).EVAL_BATCHES,
    "lr_final_fraction": lambda: __import__("modellab.training.schedule", fromlist=["FINAL_FRACTION"]).FINAL_FRACTION,
    "validation_fraction": lambda: __import__("modellab.datasets.store", fromlist=["VALIDATION_FRACTION"]).VALIDATION_FRACTION,
    "bm25_k1": lambda: __import__("modellab.knowledge.lexical", fromlist=["K1"]).K1,
}


def _training_lesson_setting(name: str):
    import inspect

    from modellab.training import routes

    source = inspect.getsource(routes.start_training_lesson)
    return int(source.split(f'"{name}": ')[1].split(",")[0])


def test_progress_starts_empty_and_records_right_wrong_and_review(lab):
    course, lesson, step = _first("choose")
    every = lab.client.get("/api/courses/progress").json()["courses"]
    assert set(every) == {c["id"] for c in manifest.courses()}
    assert every[course] == {"course": course, "steps": {}, "last": None, "updated_at": None}
    assert not (lab.data_dir / FOLDER).exists(), "reading progress writes nothing"

    wrong = post(lab, course, lesson, step, "wrong").json()
    key = f"{lesson}/{step}"
    assert wrong["steps"][key]["done"] is False and wrong["steps"][key]["missed"] is True
    assert wrong["last"]["lesson"] == lesson and wrong["last"]["step"] == step
    # Kept to the millisecond, so the strip at the top can tell which course was used last
    # when two are opened within one second.
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00", wrong["updated_at"]), wrong["updated_at"]
    right = post(lab, course, lesson, step, "right").json()
    # Answered right after a wrong answer: done, and still to review.
    assert right["steps"][key] == {**right["steps"][key], "done": True, "missed": True}
    reviewed = post(lab, course, lesson, step, "right", review=True).json()
    assert reviewed["steps"][key]["missed"] is False and reviewed["steps"][key]["done"] is True
    again = post(lab, course, lesson, step, "wrong", review=True).json()
    assert again["steps"][key]["missed"] is True and again["steps"][key]["done"] is True

    saved = json.loads((lab.data_dir / FOLDER / f"{course}.json").read_text())
    assert saved["course"] == course and saved["steps"][key]["missed"] is True
    assert lab.client.get("/api/courses/progress").json()["courses"][course]["steps"][key]["missed"] is True
    # Written whole under a temporary name and renamed: nothing else is left behind.
    assert sorted(path.name for path in (lab.data_dir / FOLDER).iterdir()) == [f"{course}.json"]


def test_seen_moves_the_place_without_completing(lab):
    course, lesson, step = _first("choose")
    record = post(lab, course, lesson, step, "seen").json()
    assert record["last"]["step"] == step and record["steps"] == {}


def test_a_step_with_nothing_to_answer_is_done_when_reached(lab):
    course, lesson, step = _first("read")
    record = post(lab, course, lesson, step, "done").json()
    assert record["steps"][f"{lesson}/{step}"]["done"] is True
    assert post(lab, course, lesson, step, "right").status_code == 422


def test_unknown_ids_and_results_are_refused(lab):
    course, lesson, step = _first("choose")
    assert post(lab, "no-such-course", lesson, step, "right").status_code == 404
    assert post(lab, course, "no-such-lesson", step, "right").status_code == 404
    assert post(lab, course, lesson, "no-such-step", "right").status_code == 404
    assert post(lab, course, lesson, step, "done").status_code == 422
    assert post(lab, course, lesson, step, "perfect").status_code == 422
    assert lab.client.post(f"/api/courses/{course}/steps", json={"lesson": lesson, "step": step, "result": "right", "extra": 1}).status_code == 422
    assert not (lab.data_dir / FOLDER).exists()


def test_a_doit_is_done_only_when_the_server_check_passes(lab):
    course, lesson, step = _first("doit", check="dataset_ready")
    checked = lab.client.post(f"/api/courses/{course}/{lesson}/{step}/check").json()
    assert checked["passed"] is False and checked["says"]
    refused = post(lab, course, lesson, step, "done")
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "course_check_not_passed"
    make_dataset(lab)
    checked = lab.client.post(f"/api/courses/{course}/{lesson}/{step}/check").json()
    assert checked["passed"] is True
    assert post(lab, course, lesson, step, "done").json()["steps"][f"{lesson}/{step}"]["done"] is True


def test_a_checklist_line_is_checked_by_its_index(lab):
    for course in manifest.courses():
        for lesson in course["lessons"]:
            for step in lesson["steps"]:
                if step.get("checklist"):
                    url = f"/api/courses/{course['id']}/{lesson['id']}/{step['id']}/check"
                    first = lab.client.post(url + "?item=0").json()
                    assert first["passed"] is False and first["says"]
                    assert lab.client.post(url + f"?item={len(step['checklist'])}").status_code == 422
                    assert lab.client.post(url).status_code == 422
                    return
    raise AssertionError("no checklist step")


def test_a_damaged_progress_file_is_reported_not_overwritten(lab):
    course, lesson, step = _first("choose")
    (lab.data_dir / FOLDER).mkdir(parents=True)
    (lab.data_dir / FOLDER / f"{course}.json").write_text("{not json")
    # One damaged file must not hide the other courses: the list reads, with this course marked damaged.
    read = lab.client.get("/api/courses/progress")
    assert read.status_code == 200
    every = read.json()["courses"]
    assert every[course]["steps"] == {} and every[course]["damaged"]["code"] == "course_progress_damaged"
    assert every[course]["damaged"]["message"] and every[course]["damaged"]["hint"]
    others = [c["id"] for c in manifest.courses() if c["id"] != course]
    assert others and all(every[other].get("damaged") is None and every[other]["steps"] == {} for other in others)
    assert post(lab, others[0], *_first_in(others[0], "choose"), "right").status_code == 200
    refused = post(lab, course, lesson, step, "right")
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "course_progress_damaged"
    assert (lab.data_dir / FOLDER / f"{course}.json").read_text() == "{not json"


def test_course_progress_is_counted_in_storage_deleted_with_its_preview_and_cleared_by_reset(lab):
    course, lesson, step = _first("choose")
    post(lab, course, lesson, step, "right")
    size = (lab.data_dir / FOLDER / f"{course}.json").stat().st_size
    rest = [row for row in lab.client.get("/api/storage").json()["rest"] if row["id"] == FOLDER]
    assert rest == [{"type": "other", "id": FOLDER, "name": COLLECTIONS[FOLDER], "bytes": size, "archived": False}]
    rows = lab.client.get("/api/deletions/course-progress").json()
    title = next(c["title"] for c in manifest.courses() if c["id"] == course)
    assert rows == [{"id": course, "name": f"Course progress: {title}", "bytes": size, "used_by": []}]
    preview = lab.client.get(f"/api/deletions/course-progress/{course}").json()
    assert [item["path"] for item in preview["items"]] == [f"{FOLDER}/{course}.json"]
    assert lab.client.get("/api/deletions/course-progress/no-such-course").status_code == 404
    assert lab.client.post(f"/api/deletions/course-progress/{course}", json={"token": preview["token"]}).status_code == 200
    assert lab.client.get("/api/courses/progress").json()["courses"][course]["steps"] == {}

    post(lab, course, lesson, step, "right")
    reset = lab.client.get("/api/settings/reset-preview").json()
    assert FOLDER in [entry["path"] for entry in reset["entries"]]


# ---------------------------------------------------------------- the checks, one test each

def make_dataset(lab) -> str:
    dataset = lab.client.post("/api/datasets", json={"name": "Sample"}).json()
    from test_runs_api import wait_for

    wait_for(lambda: lab.client.get(f"/api/datasets/{dataset['id']}").json()["status"] == "ready", timeout=60)
    return dataset["id"]


def run_check(lab, name, params=None):
    return checks.CHECKS[name].run(lab.app.state, checks.CHECKS[name].validate(params or {}))


def test_check_dataset_ready(lab):
    assert run_check(lab, "dataset_ready")["passed"] is False
    make_dataset(lab)
    result = run_check(lab, "dataset_ready")
    assert result["passed"] is True and "Sample" in result["says"]


def test_check_tokeniser_ready(lab):
    from conftest import fit_bpe_tokeniser

    params = {"type": "bpe", "vocab_size": 300}
    assert run_check(lab, "tokeniser_ready", params)["passed"] is False
    dataset = make_dataset(lab)
    fit_bpe_tokeniser(lab, dataset, 280)
    wrong_size = run_check(lab, "tokeniser_ready", params)
    assert wrong_size["passed"] is False and "280" in wrong_size["says"] and "stops early" in wrong_size["says"]
    fit_bpe_tokeniser(lab, dataset, 300)
    assert run_check(lab, "tokeniser_ready", params)["passed"] is True
    with pytest.raises(ValueError):
        checks.CHECKS["tokeniser_ready"].validate({"type": "bpe", "vocab_size": "big"})


def test_check_run_finished(trained_run, trained_lab):
    state = trained_lab.app.state
    check = checks.CHECKS["run_finished"]
    assert check.run(state, check.validate({"min_steps": 30}))["passed"] is True
    short = check.run(state, check.validate({"min_steps": 31}))
    assert short["passed"] is False and "30" in short["says"]


def test_check_run_finished_reads_the_newest_finished_run_not_any_old_one():
    # A lab that already held a long run, then made the short one: the build's "train for
    # longer" must not pass on the old run while the lessons' widgets use the newer one.
    from types import SimpleNamespace

    runs = [SimpleNamespace(id="b" * 12, kind="gpt", status="finished", step=24, config={}, steps_available=[0, 24]),
            SimpleNamespace(id="a" * 12, kind="gpt", status="finished", step=600, config={}, steps_available=[0, 600])]
    state = SimpleNamespace(worker=SimpleNamespace(store=SimpleNamespace(list=lambda read_only=False: runs)))
    check = checks.CHECKS["run_finished"]
    refused = check.run(state, check.validate({"min_steps": 500}))
    assert refused["passed"] is False and "24" in refused["says"] and "500" in refused["says"]
    passed = check.run(state, check.validate({"min_steps": 24}))
    assert passed["passed"] is True and passed["found"]["id"] == "b" * 12
    # A newer run still training does not hide the newest finished one.
    runs.insert(0, SimpleNamespace(id="c" * 12, kind="gpt", status="running", step=3, config={}, steps_available=[0]))
    assert check.run(state, check.validate({"min_steps": 24}))["found"]["id"] == "b" * 12
    # Nor does a newer fine-tune: the step asks for a run trained from scratch (course 2 fine-tunes it).
    from modellab.fine_tuning import NATIVE_MARKER

    runs.insert(0, SimpleNamespace(id="d" * 12, kind="gpt", status="finished", step=8, config={NATIVE_MARKER: {}}, steps_available=[0, 8]))
    assert check.run(state, check.validate({"min_steps": 24}))["found"]["id"] == "b" * 12


def test_a_builds_doits_ask_for_something_made_in_the_lesson_and_their_checks_can_tell():
    # Each build's do-it (but a saved search, which the lab cannot date) is "fresh": its
    # check counts only what was made since the lesson was first opened, less an hour.
    fresh = [(course["id"], lesson["id"], step) for course in manifest.courses() for lesson in course["lessons"]
             for step in lesson["steps"] if step.get("fresh")]
    assert {lesson for _, lesson, _ in fresh} == {"build-continue", "build-fine-tune", "build-assistant"}
    for _, _, step in fresh:
        assert step["kind"] == "doit" and checks.CHECKS[step["check"]["name"]].fresh, step
    with pytest.raises(ValueError):
        checks.CHECKS["dataset_ready"].run(None, checks.NoParams(), since=datetime.now(UTC))


def test_the_first_record_of_a_lesson_keeps_when_it_was_opened(lab):
    from modellab.courses import progress

    course, lesson, step = _first("choose")
    assert progress.lesson_opened(lab.data_dir, course, lesson) is None
    post(lab, course, lesson, step, "seen")
    opened = progress.lesson_opened(lab.data_dir, course, lesson)
    assert opened is not None and abs((datetime.now(UTC) - opened).total_seconds()) < 60
    post(lab, course, lesson, step, "wrong")
    assert progress.lesson_opened(lab.data_dir, course, lesson) == opened, "later records keep the first time"
    saved = json.loads((lab.data_dir / FOLDER / f"{course}.json").read_text())
    assert set(saved["lessons"]) == {lesson}
    # The progress the browser reads is unchanged in shape.
    assert set(lab.client.get("/api/courses/progress").json()["courses"][course]) == {"course", "steps", "last", "updated_at"}


def test_a_fresh_doit_refuses_work_made_before_the_lesson_and_says_what_counts(lab, monkeypatch):
    # The build of "How a model learns" asks for a second dataset made in the lesson.
    url = "/api/courses/how-a-model-learns/build-fine-tune/new-text/check"
    make_dataset(lab)
    make_dataset(lab)
    time.sleep(1.1)  # a dataset's time is kept to the second
    # Within the hour before opening the lesson, work counts: someone who started a moment early is not turned away.
    post(lab, "how-a-model-learns", "build-fine-tune", "checklist", "done")
    assert lab.client.post(url).json()["passed"] is True
    # With no grace, the two datasets were made before the lesson was opened.
    monkeypatch.setattr(checks, "FRESH_GRACE", timedelta(0))
    refused = lab.client.post(url).json()
    assert refused["passed"] is False
    assert "all made before this lesson" in refused["says"] and "counts only what you make in this lesson" in refused["says"]
    assert post(lab, "how-a-model-learns", "build-fine-tune", "new-text", "done").status_code == 409
    make_dataset(lab)
    assert lab.client.post(url).json()["passed"] is True
    assert post(lab, "how-a-model-learns", "build-fine-tune", "new-text", "done").json()["steps"]["build-fine-tune/new-text"]["done"] is True
    # A checklist line of the same build still reads anything in the lab.
    assert lab.client.post("/api/courses/how-a-model-learns/build-fine-tune/checklist/check?item=0").json()["passed"] is True


def test_a_fresh_doit_is_not_trapped_by_a_lesson_opened_while_the_clock_was_ahead(lab):
    # The lesson was first opened while the computer's clock ran two hours fast; once the
    # clock is put right, work made now must still count.
    from modellab.courses import progress

    url = "/api/courses/how-a-model-learns/build-fine-tune/new-text/check"
    post(lab, "how-a-model-learns", "build-fine-tune", "checklist", "done")
    path = lab.data_dir / FOLDER / "how-a-model-learns.json"
    saved = json.loads(path.read_text())
    saved["lessons"]["build-fine-tune"]["opened"] = (datetime.now(UTC) + timedelta(hours=2)).isoformat(timespec="milliseconds")
    path.write_text(json.dumps(saved))
    assert progress.lesson_opened(lab.data_dir, "how-a-model-learns", "build-fine-tune") > datetime.now(UTC)
    make_dataset(lab)
    make_dataset(lab)
    assert lab.client.post(url).json()["passed"] is True


def test_check_run_finished_since_counts_only_runs_started_since():
    from types import SimpleNamespace

    old = SimpleNamespace(id="a" * 12, kind="gpt", status="finished", step=600, config={}, created_at="2026-12-01T10:00:00+00:00", steps_available=[0, 600])
    state = SimpleNamespace(worker=SimpleNamespace(store=SimpleNamespace(list=lambda read_only=False: runs)))
    runs = [old]
    check = checks.CHECKS["run_finished"]
    since = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
    refused = check.run(state, check.validate({"min_steps": 500}), since)
    # The time is written as this computer's clock shows it (the lab runs on the person's own computer).
    local = since.astimezone()
    assert refused["passed"] is False and "started before this lesson" in refused["says"]
    assert f"{local:%H:%M} on {local.day} {local:%B %Y} (this computer's time" in refused["says"], refused["says"]
    assert "check again" in refused["says"], "the refusal says what to do"
    runs = [SimpleNamespace(id="b" * 12, kind="gpt", status="finished", step=500, config={}, created_at="2026-12-06T09:30:00+00:00", steps_available=[0, 500]), old]
    assert check.run(state, check.validate({"min_steps": 500}), since)["found"]["id"] == "b" * 12
    assert check.run(state, check.validate({"min_steps": 500}))["passed"] is True


def test_check_run_finished_reads_the_run_the_web_reads():
    # The same labs as web/src/features/courses/learns.test.tsx: the check and the web's
    # pickLab must pick the same run, or a lesson could read one run while its do-it passed another.
    from types import SimpleNamespace

    from modellab.fine_tuning import NATIVE_MARKER

    cases = json.loads((Path(__file__).parent / "fixtures" / "course_run_choice.json").read_text())["cases"]
    check = checks.CHECKS["run_finished"]
    for case in cases:
        runs = [SimpleNamespace(id=run["id"], kind="gpt", status=run["status"], step=24, steps_available=run["saved"],
                                created_at=f"2026-12-06T10:{run['minute']:02d}:00+00:00",
                                config={NATIVE_MARKER: {}} if run.get("fine_tune") else {}) for run in case["runs"]]
        state = SimpleNamespace(worker=SimpleNamespace(store=SimpleNamespace(list=lambda read_only=False, runs=runs: runs)))
        result = check.run(state, check.validate({"min_steps": 1}))
        assert (result["found"] or {}).get("id") == case["finished"], case["name"]
    lost = check.run(SimpleNamespace(worker=SimpleNamespace(store=SimpleNamespace(list=lambda read_only=False: [
        SimpleNamespace(id="b" * 12, kind="gpt", status="finished", step=24, steps_available=[], created_at="", config={})]))),
        check.validate({"min_steps": 1}))
    assert lost == {"passed": False, "found": None,
                    "says": "Your finished runs have no saved step left to read: their saved steps were deleted. Train a new run."}


TESTED_CHECKS = {"dataset_ready", "tokeniser_ready", "run_finished"}


def test_ln_v_is_the_natural_log_of_the_vocabulary():
    # The courses compute ln V in the browser with Math.log; the server's loss uses the same base.
    assert math.isclose(math.log(300), 5.703782474656201)


def test_a_passed_doit_records_what_its_check_found_so_later_steps_read_that_one(lab):
    # The lessons after "Make a tokeniser" read the tokeniser this step passed on, not
    # whichever the lab made last (a character tokeniser from the Train tab, say).
    from conftest import fit_bpe_tokeniser

    course, lesson, step = _first("doit", check="tokeniser_ready")
    dataset = make_dataset(lab)
    fit_bpe_tokeniser(lab, dataset, 300)
    found = lab.client.post(f"/api/courses/{course}/{lesson}/{step}/check").json()["found"]
    saved = post(lab, course, lesson, step, "done").json()["steps"][f"{lesson}/{step}"]
    assert saved["done"] is True and saved["found"] == {"kind": "tokeniser", "id": found["id"]}
    # A visit later keeps it, and so does the progress the browser reads.
    post(lab, course, lesson, step, "seen")
    assert lab.client.get("/api/courses/progress").json()["courses"][course]["steps"][f"{lesson}/{step}"]["found"] == saved["found"]
    # An answered step has nothing found.
    course, lesson, step = _first("choose")
    assert "found" not in post(lab, course, lesson, step, "right").json()["steps"][f"{lesson}/{step}"]
