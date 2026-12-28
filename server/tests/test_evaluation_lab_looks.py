"""The lab-wide count of looks through the routes (lab-asr.1 phase 5): it follows each
held-out case's question and expected answer across every set, survives deleting a set (and
every set), and goes only with the data reset. Against the scripted fake Ollama only.

The planted ways round it, each tried here: the set copied, a case renamed and respaced in
another set, a case moved from one set to another, every set deleted and the garden set made
again, and a held-out case that is a tuning case of another set.
"""

import json

from test_evaluation_routes import PAGE, SMALL, lab, local_only, scored, setting_of, wait_for  # noqa: F401

from modellab.evaluation.looks import earlier_identity, identity

LOOKED_NOWHERE = {"cases": 100, "looked": 0, "least": 0, "most": 0, "tuning_elsewhere": 0}


def summary_of(lab, set_id):
    return next(s for s in lab.client.get("/api/evaluation").json()["sets"] if s["id"] == set_id)["lab_looks"]


def look(lab, set_id):
    """Score the set's tuning cases (answered from the saved replies after the first set), run
    its held-out cases for the steps prompt, then look once."""
    report = lab.client.get(f"/api/evaluation/sets/{set_id}/report").json()
    if not report["settings"]:
        started = lab.client.post("/api/evaluation/runs", json={"set_id": set_id, "spec": SMALL}, headers=PAGE)
        assert started.status_code == 202, started.json()
        wait_for(lab, started.json()["id"])
        report = lab.client.get(f"/api/evaluation/sets/{set_id}/report").json()
    steps = setting_of(report, "steps")
    first = lab.client.post(f"/api/evaluation/sets/{set_id}/held-out", json={"setting": steps}, headers=PAGE)
    if first.status_code == 202:
        wait_for(lab, first.json()["run"]["id"])
        first = lab.client.post(f"/api/evaluation/sets/{set_id}/held-out", json={"setting": steps}, headers=PAGE)
    assert first.status_code == 200, first.json()
    return first.json()


def test_a_look_counts_for_the_same_cases_in_every_set_and_the_page_is_told(lab):
    scored(lab)
    copy = lab.client.post("/api/evaluation/sets", json={"from": "garden"}).json()  # garden-2
    assert summary_of(lab, "garden") == LOOKED_NOWHERE == summary_of(lab, copy["id"])
    answer = look(lab, "garden")
    assert answer["looks"] == 1  # the set's own count, as before
    assert answer["lab_looks"] == {**LOOKED_NOWHERE, "looked": 100, "least": 1, "most": 1}
    assert answer["covered"] == {"cases": 100, "looked": 100, "least": 1, "most": 1}
    # The copy has never been looked at itself, and its cases have been, once.
    assert summary_of(lab, copy["id"])["most"] == 1
    assert lab.client.get(f"/api/evaluation/sets/{copy['id']}").json()["held_out_looks"] == 0
    report = lab.client.get(f"/api/evaluation/sets/{copy['id']}/report").json()
    assert report["lab_looks"]["least"] == 1 and "held_out" not in report
    # Looking through the copy is a second look at the same cases.
    again = look(lab, copy["id"])
    assert again["looks"] == 1 and again["lab_looks"]["least"] == again["lab_looks"]["most"] == 2
    assert summary_of(lab, "garden")["most"] == 2
    kept = json.loads((lab.data_dir / "evaluation" / "looks.json").read_text())
    assert len(kept["cases"]) == 100 and set(kept["cases"].values()) == {2}


def test_a_case_renamed_respaced_and_moved_to_another_set_keeps_its_count(lab):
    scored(lab)
    look(lab, "garden")
    garden = lab.client.get("/api/evaluation/sets/garden").json()
    held = [c for c in garden["cases"] if c["part"] == "held-out"][:3]
    tuning = [c for c in garden["cases"] if c["part"] == "tuning"][:5]
    moved = [{"id": f"x{i}", "question": "  " + c["question"].upper().replace(" ", "  ") + "\n",
              "expected": float(c["expected"]), "kind": "number", "part": "held-out"} for i, c in enumerate(held)]
    fresh = {"id": "y1", "question": "A question no set has asked before?", "expected": 7, "kind": "number",
             "part": "held-out"}
    # One of the garden's tuning cases, put in the held-out part of another set.
    from_tuning = {**{k: tuning[0][k] for k in ("question", "expected", "kind")}, "id": "z1", "part": "held-out"}
    made = lab.client.post("/api/evaluation/sets", json={
        "name": "Moved", "prompts": garden["prompts"],
        "cases": [*moved, fresh, from_tuning, *({**c, "id": f"t{i}"} for i, c in enumerate(tuning[1:]))]})
    assert made.status_code == 201, made.json()
    summary = summary_of(lab, made.json()["id"])
    assert summary == {"cases": 5, "looked": 3, "least": 0, "most": 1, "tuning_elsewhere": 1}
    assert [identity(c) for c in moved] == [identity(c) for c in held]


def test_a_corrected_expected_answer_keeps_the_count_and_a_reworded_question_does_not(lab):
    """The coordinator's choice after the phase 5 review: a case is its question alone, so
    correcting its expected answer does not make the problem unseen again."""
    scored(lab)
    look(lab, "garden")
    garden = lab.client.get("/api/evaluation/sets/garden").json()
    held = [i for i, c in enumerate(garden["cases"]) if c["part"] == "held-out"]
    cases = [dict(c) for c in garden["cases"]]
    cases[held[0]]["expected"] = cases[held[0]]["expected"] + 1  # corrected
    cases[held[1]]["question"] = "A question reworded so that it is another problem?"
    edited = lab.client.put("/api/evaluation/sets/garden", json={**garden, "cases": cases})
    assert edited.status_code == 200, edited.json()
    assert summary_of(lab, "garden") == {**LOOKED_NOWHERE, "looked": 99, "least": 0, "most": 1}


def _version_1(lab, held, tuned):
    """A count written before a case was its question alone: 3 looks at each case of `held`,
    and a tuning record of each of `tuned`, by the question and expected answer together."""
    (lab.data_dir / "evaluation").mkdir(exist_ok=True)
    (lab.data_dir / "evaluation" / "looks.json").write_text(json.dumps(
        {"v": 1, "cases": {earlier_identity(c): 3 for c in held}, "tuned": [earlier_identity(c) for c in tuned]}))


def test_an_answer_corrected_after_a_version_1_count_keeps_the_count_and_the_tuning_mark(lab):
    """Review of the change to the question alone: a version 1 entry is found through the
    answer the case has now, so an answer corrected before the case's next look would lose
    it (3 to 0) unless the edit carries it to the question's entry first."""
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    garden = lab.client.get("/api/evaluation/sets/garden").json()
    held = [c for c in garden["cases"] if c["part"] == "held-out"]
    tuning = [c for c in garden["cases"] if c["part"] == "tuning"]
    _version_1(lab, held, tuning[:1])
    assert summary_of(lab, "garden") == {**LOOKED_NOWHERE, "looked": 100, "least": 3, "most": 3}
    cases = [{**c, "expected": c["expected"] + 1} if c["id"] in (held[0]["id"], tuning[0]["id"]) else c
             for c in garden["cases"]]
    edited = lab.client.put("/api/evaluation/sets/garden", json={**garden, "cases": cases})
    assert edited.status_code == 200, edited.json()
    assert summary_of(lab, "garden") == {**LOOKED_NOWHERE, "looked": 100, "least": 3, "most": 3}
    # The tuning case's mark stays after the set is gone, for its question with any answer.
    preview = lab.client.get("/api/deletions/evaluation/set.garden").json()
    assert lab.client.post("/api/deletions/evaluation/set.garden", json={"token": preview["token"]}).status_code == 200
    made = lab.client.post("/api/evaluation/sets", json={"name": "Again", "prompts": garden["prompts"], "cases": [
        {"id": "a1", "question": tuning[0]["question"], "expected": tuning[0]["expected"] + 2, "kind": "number",
         "part": "held-out"}]})
    assert made.status_code == 201, made.json()
    assert summary_of(lab, made.json()["id"])["tuning_elsewhere"] == 1


def test_a_set_deleted_over_a_version_1_count_keeps_it_for_its_questions_with_any_answer(lab):
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    garden = lab.client.get("/api/evaluation/sets/garden").json()
    held = [c for c in garden["cases"] if c["part"] == "held-out"]
    _version_1(lab, held, [])
    preview = lab.client.get("/api/deletions/evaluation/set.garden").json()
    assert lab.client.post("/api/deletions/evaluation/set.garden", json={"token": preview["token"]}).status_code == 200
    made = lab.client.post("/api/evaluation/sets", json={"name": "Again", "prompts": garden["prompts"], "cases": [
        {"id": "a1", "question": held[0]["question"], "expected": held[0]["expected"] + 1, "kind": "number",
         "part": "held-out"}]})
    assert made.status_code == 201, made.json()
    assert summary_of(lab, made.json()["id"]) == {"cases": 1, "looked": 1, "least": 3, "most": 3,
                                                  "tuning_elsewhere": 0}


def test_deleting_a_set_or_every_set_keeps_the_count_and_the_preview_says_so(lab):
    scored(lab)
    copy = lab.client.post("/api/evaluation/sets", json={"from": "garden"}).json()
    look(lab, "garden")
    preview = lab.client.get("/api/deletions/evaluation/set.garden").json()
    named = preview["items"][-1]["name"]
    assert "kept" in named and "reset" in named and "starts that count at 0" not in named
    lab.client.post("/api/deletions/evaluation/set.garden", json={"token": preview["token"]})
    # The copy still holds the cases, and their count is untouched.
    assert summary_of(lab, copy["id"])["most"] == 1
    preview = lab.client.get(f"/api/deletions/evaluation/set.{copy['id']}").json()
    lab.client.post(f"/api/deletions/evaluation/set.{copy['id']}", json={"token": preview["token"]})
    assert lab.client.get("/api/evaluation").json()["sets"] == []
    # Every set deleted: the garden set made again carries its cases' count.
    again = lab.client.post("/api/evaluation/sets", json={"from": "garden"}).json()
    assert again["held_out_looks"] == 0 and summary_of(lab, again["id"])["least"] == 1
    # The whole reply store deleted: the count stays as well.
    preview = lab.client.get("/api/deletions/evaluation/replies").json()
    lab.client.post("/api/deletions/evaluation/replies", json={"token": preview["token"]})
    assert summary_of(lab, again["id"])["most"] == 1
    assert "looks" not in {row["id"] for row in lab.client.get("/api/deletions/evaluation").json()}


def test_only_the_data_reset_removes_the_count(lab):
    from test_reset_data import PHRASE

    scored(lab)
    look(lab, "garden")
    plan = lab.client.get("/api/settings/reset-preview").json()
    done = lab.client.post("/api/settings/reset", json={"confirmation": PHRASE, "token": plan["token"]})
    assert done.status_code == 200, done.text
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    assert summary_of(lab, "garden") == LOOKED_NOWHERE


def test_a_count_that_cannot_be_read_refuses_the_look_and_shows_no_figure(lab):
    scored(lab)
    steps = setting_of(lab.client.get("/api/evaluation/sets/garden/report").json(), "steps")
    started = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps}, headers=PAGE)
    wait_for(lab, started.json()["run"]["id"])
    (lab.data_dir / "evaluation" / "looks.json").write_text("not the lab's")
    refused = lab.client.post("/api/evaluation/sets/garden/held-out", json={"setting": steps}, headers=PAGE)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "evaluation_looks_damaged"
    assert "held_out" not in refused.json()
    assert lab.client.get("/api/evaluation/sets/garden").json()["held_out_looks"] == 0
    summary = summary_of(lab, "garden")
    assert summary["error"]["code"] == "evaluation_looks_damaged" and "most" not in summary


def test_held_out_cases_scored_as_tuning_cases_elsewhere_are_said_after_that_set_is_deleted(lab):
    """Review of phase 5: copy held-out cases into another set as tuning cases, score them
    there (their outcomes are in that set's report, no look counted), then delete that set.
    The garden's held-out cases must still be said not to be unseen: the lab remembers, by
    identity only, every case a tuning run has scored, and only the data reset forgets it."""
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    garden = lab.client.get("/api/evaluation/sets/garden").json()
    held = [c for c in garden["cases"] if c["part"] == "held-out"][:5]
    peek = lab.client.post("/api/evaluation/sets", json={
        "name": "Peek", "prompts": garden["prompts"],
        "cases": [{**{k: c[k] for k in ("question", "expected", "kind")}, "id": f"p{i}", "part": "tuning"}
                  for i, c in enumerate(held)]})
    assert peek.status_code == 201, peek.json()
    peek_id = peek.json()["id"]
    assert summary_of(lab, "garden")["tuning_elsewhere"] == 5
    assert lab.client.post("/api/evaluation/connect", headers=PAGE).status_code == 200
    started = lab.client.post("/api/evaluation/runs", json={"set_id": peek_id, "spec": SMALL}, headers=PAGE)
    assert started.status_code == 202, started.json()
    wait_for(lab, started.json()["id"])
    preview = lab.client.get(f"/api/deletions/evaluation/set.{peek_id}").json()
    assert lab.client.post(f"/api/deletions/evaluation/set.{peek_id}", json={"token": preview["token"]}).status_code == 200
    assert summary_of(lab, "garden") == {**LOOKED_NOWHERE, "tuning_elsewhere": 5}
    kept = json.loads((lab.data_dir / "evaluation" / "looks.json").read_text())
    assert sorted(kept["tuned"]) == sorted(identity(c) for c in held)  # hashes only, no case text
    assert all(c["question"] not in json.dumps(kept) for c in held)


def test_a_tuning_run_refuses_to_start_when_the_count_cannot_be_written(lab):
    """What a tuning run scores is remembered before it starts; a count that cannot be read
    refuses the start in the server's words rather than forgetting it."""
    lab.client.post("/api/evaluation/sets", json={"from": "garden"})
    assert lab.client.post("/api/evaluation/connect", headers=PAGE).status_code == 200
    (lab.data_dir / "evaluation").mkdir(exist_ok=True)
    (lab.data_dir / "evaluation" / "looks.json").write_text("not the lab's")
    refused = lab.client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": SMALL}, headers=PAGE)
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "evaluation_looks_damaged"
    assert lab.client.get("/api/evaluation").json()["runs"] == []
