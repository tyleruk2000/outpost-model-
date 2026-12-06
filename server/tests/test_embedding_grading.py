"""Grading in the browser: drafts, readiness from `_eligible`, and new label versions."""

import pytest

from test_embedding_corpus import API, body, prepare_local, write_splits

TEXTS = [
    ("train", "pumps", "prime.md", "# Priming\n\nOpen the bleed valve, fill the brass pump housing with water and close it again.\n"),
    ("train", "pumps", "seals.md", "# Seals\n\nReplace the rubber pump seal every spring before the first long shift.\n"),
    ("train", "lamps", "lamp.md", "# Lamps\n\nThe red lantern on the mast is lit at dusk by the duty keeper.\n"),
    ("train", "radio", "radio.md", "# Radio\n\nCall the harbour office on channel sixteen when the fog bell sounds.\n"),
    ("validation", "valves", "valve.md", "# Valves\n\nA stuck gate valve is freed with penetrating oil and patience.\n"),
]


# A corpus made from local files is private: its full text is shown only after the
# person confirms, so every read of the grading view says it was confirmed.
CONFIRMED = "?confirm_private=true"


@pytest.fixture
def corpus(lab, tmp_path):
    root = tmp_path / "notes"
    write_splits(root, TEXTS)
    _, saved = prepare_local(lab.client, root)
    work = body(lab.client.get(f"{API}/{saved['bundle_id']}/grading{CONFIRMED}"))
    by_path = {p["source_path"].split("/")[-1]: p["id"] for p in work["passages"]}
    return saved["bundle_id"], by_path


def question(id="draft-one", text="How do I prime the pump?", family="pumps", grades=None):
    return {"id": id, "text": text, "family_id": family, "grades": grades or {}}


def put(lab, bundle_id, questions, status=200, revision=None):
    if revision is None:  # The revision a freshly opened tab would hold.
        revision = body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))["revision"]
    return body(lab.client.put(f"{API}/{bundle_id}/grading/draft",
                               json={"draft": {"version": 1, "questions": questions}, "revision": revision}), status)


def save(lab, bundle_id, questions, status=200):
    return body(lab.client.post(f"{API}/{bundle_id}/grading/save", json={"draft": {"version": 1, "questions": questions}}), status)


def test_workspace_shows_full_text_and_no_draft(lab, corpus):
    bundle_id, ids = corpus
    work = body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))
    assert work["has_draft"] is False and work["draft"]["questions"] == []
    assert {p["text"] for p in work["passages"]} >= {
        "The red lantern on the mast is lit at dusk by the duty keeper."}
    assert {f["id"]: f["split"] for f in work["families"]}["valves"] == "validation"
    assert work["readiness"]["trainer"]["ready_questions"] == 0


def test_draft_is_kept_and_readiness_comes_from_eligible(lab, corpus):
    bundle_id, ids = corpus
    grades = {ids["prime.md"]: 3, ids["lamp.md"]: 0}
    reply = put(lab, bundle_id, [question(grades=grades)])
    assert reply["saved_at"] and reply["problem"] is None
    row = reply["readiness"]["questions"][0]
    assert row["status"] == "ready"
    assert row["positive_ids"] == [ids["prime.md"]] and row["negative_ids"] == [ids["lamp.md"]]
    assert reply["readiness"]["trainer"] == {"training_questions": 1, "ready_questions": 1,
                                             "positives": 1, "negatives": 1, "pairs": 2}
    assert reply["summary"]["splits"]["train"]["3"] == 1 and reply["summary"]["splits"]["train"]["ungraded"] == 2
    work = body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))
    assert work["has_draft"] is True and work["draft"]["questions"][0]["grades"] == grades
    # The saved version did not change while the draft was written.
    assert body(lab.client.get(f"{API}/{bundle_id}"))["counts"]["queries"] == 0


def test_zero_in_the_family_of_any_positive_is_not_usable(lab, corpus):
    bundle_id, ids = corpus
    # The lamp passage is graded 2, so the lamps family holds an answer: a grade 0 from
    # that family cannot be a negative even though it is a different family from the question.
    grades = {ids["prime.md"]: 3, ids["lamp.md"]: 2, ids["radio.md"]: 1}
    row = put(lab, bundle_id, [question(grades=grades)])["readiness"]["questions"][0]
    assert row["status"] == "needs_unrelated" and row["negative_ids"] == []
    refused = save(lab, bundle_id, [question(grades=grades)], 409)["error"]
    assert refused["code"] == "embedding_training_ineligible"
    assert body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))["has_draft"] is True


def test_save_makes_a_new_version_and_keeps_the_old_one(lab, corpus):
    from modellab.embeddings.store import bundles_dir

    bundle_id, ids = corpus
    with bundles_dir(lab.data_dir) as folder:
        before = folder.read(f"{bundle_id}.jsonl")
    first = [question(grades={ids["prime.md"]: 3, ids["lamp.md"]: 0})]
    put(lab, bundle_id, first)
    saved = save(lab, bundle_id, first)
    new_id = saved["saved"]["bundle_id"]
    assert new_id != bundle_id and saved["previous_bundle_id"] == bundle_id
    assert saved["saved"]["private"] is True and saved["saved"]["counts"]["eligible_training_queries"] == 1
    assert saved["changes"]["added"][0]["added"] == sorted([ids["prime.md"], ids["lamp.md"]])
    with bundles_dir(lab.data_dir) as folder:
        assert folder.read(f"{bundle_id}.jsonl") == before
    assert body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))["has_draft"] is False

    work = body(lab.client.get(f"{API}/{new_id}/grading{CONFIRMED}"))
    saved_question = work["draft"]["questions"][0]
    assert saved_question["id"].startswith("q-")
    detail = body(lab.client.get(f"{API}/{new_id}/queries/{saved_question['id']}"))
    assert detail["version"] == 1 and detail["judgements"][0]["source"]["kind"] == "reviewed"

    regraded = [{**saved_question, "grades": {**saved_question["grades"], ids["seals.md"]: 2}}]
    second = save(lab, new_id, regraded)
    assert second["changes"]["changed"][0]["version_from"] == 1
    assert second["changes"]["changed"][0]["version_to"] == 2
    assert second["changes"]["changed"][0]["added"] == [ids["seals.md"]]
    # The first version still holds version 1 with its own two grades, as a run trained on it expects.
    old = body(lab.client.get(f"{API}/{new_id}/queries/{saved_question['id']}"))
    assert old["version"] == 1 and old["judged_count"] == 2


def test_unchanged_draft_cannot_be_saved(lab, corpus):
    bundle_id, ids = corpus
    first = save(lab, bundle_id, [question(grades={ids["prime.md"]: 3, ids["lamp.md"]: 0})])["saved"]["bundle_id"]
    work = body(lab.client.get(f"{API}/{first}/grading{CONFIRMED}"))
    assert save(lab, first, work["draft"]["questions"], 409)["error"]["code"] == "embedding_grades_unchanged"


def test_held_back_question_sees_only_its_split(lab, corpus):
    bundle_id, ids = corpus
    held = question(text="How is a stuck valve freed?", family="valves", grades={ids["prime.md"]: 0})
    assert put(lab, bundle_id, [held], 400)["error"]["code"] == "embedding_grade_outside_inventory"
    held = question(text="How is a stuck valve freed?", family="valves", grades={ids["valve.md"]: 3})
    reply = put(lab, bundle_id, [held])
    assert reply["readiness"]["questions"][0]["status"] == "held_back"
    assert reply["readiness"]["trainer"]["training_questions"] == 0
    saved = save(lab, bundle_id, [held])
    assert saved["saved"]["counts"]["eligible_training_queries"] == 0


@pytest.mark.parametrize("change,code", [
    ({"family_id": "nowhere"}, "invalid_grading_draft"),
    ({"id": "not-a-draft"}, "invalid_grading_draft"),
    ({"grades": {"pas_" + "0" * 64: 2}}, "embedding_grade_outside_inventory"),
])
def test_bad_drafts_are_refused_and_not_kept(lab, corpus, change, code):
    bundle_id, _ = corpus
    assert put(lab, bundle_id, [{**question(), **change}], 400)["error"]["code"] == code
    assert body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))["has_draft"] is False


def test_discard_removes_only_the_draft(lab, corpus):
    bundle_id, ids = corpus
    put(lab, bundle_id, [question(grades={ids["prime.md"]: 3})])
    body(lab.client.delete(f"{API}/{bundle_id}/grading/draft?revision=1"))
    assert body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))["has_draft"] is False
    assert body(lab.client.get(f"{API}/{bundle_id}"))["bundle_id"] == bundle_id


def test_existing_grades_keep_their_source_and_question_text_is_fixed(lab):
    authored = body(lab.client.post(f"{API}/authored"))
    work = body(lab.client.get(f"{API}/{authored['bundle_id']}/grading{CONFIRMED}"))
    questions = work["draft"]["questions"]
    edited = [{**questions[0], "text": questions[0]["text"] + " now"}, *questions[1:]]
    assert put(lab, authored["bundle_id"], edited, 400)["error"]["code"] == "invalid_grading_draft"
    assert put(lab, authored["bundle_id"], questions[1:], 400)["error"]["code"] == "invalid_grading_draft"
    reply = put(lab, authored["bundle_id"], questions)
    assert reply["changes"]["unchanged"] == len(questions) and reply["problem"]["code"] == "embedding_grades_unchanged"


def test_a_second_tab_cannot_write_over_newer_work(lab, corpus):
    bundle_id, ids = corpus
    first = put(lab, bundle_id, [question(grades={ids["prime.md"]: 3})], revision=0)
    assert first["revision"] == 1
    # Another tab opened before that save still holds revision 0: its draft is refused, not written.
    stale = put(lab, bundle_id, [question(grades={ids["lamp.md"]: 0})], 409, revision=0)
    assert stale["error"]["code"] == "grading_draft_changed"
    refused = body(lab.client.delete(f"{API}/{bundle_id}/grading/draft?revision=0"), 409)
    assert refused["error"]["code"] == "grading_draft_changed"
    work = body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))
    assert work["revision"] == 1 and work["draft"]["questions"][0]["grades"] == {ids["prime.md"]: 3}
    assert put(lab, bundle_id, [question(grades={ids["prime.md"]: 3, ids["lamp.md"]: 0})], revision=1)["revision"] == 2
    # Saving the whole draft as a version removes it, so the tab carries on from revision 0.
    saved = save(lab, bundle_id, [question(grades={ids["prime.md"]: 3, ids["lamp.md"]: 0})])
    assert saved["revision"] == 0 and body(lab.client.get(f"{API}/{bundle_id}/grading{CONFIRMED}"))["has_draft"] is False


def test_private_full_text_needs_the_confirmation_on_the_server(lab, corpus):
    """The browser asks first, but the server refuses on its own: a private corpus's
    full passage text is not sent without confirm_private, from either route."""
    bundle_id, ids = corpus
    assert body(lab.client.get(f"{API}/{bundle_id}"))["private"] is True
    for path in (f"{API}/{bundle_id}/grading", f"{API}/{bundle_id}/passages/{ids['prime.md']}"):
        for query in ("", "?confirm_private=false"):
            refused = lab.client.get(path + query)
            assert refused.status_code == 403, path + query
            error = refused.json()["error"]
            assert error["code"] == "embedding_private_confirmation"
            assert "brass pump" not in refused.text
        assert "brass pump housing" in lab.client.get(path + CONFIRMED).text


def test_public_corpus_needs_no_confirmation(lab):
    authored = body(lab.client.post(f"{API}/authored"))
    assert authored["private"] is False
    work = body(lab.client.get(f"{API}/{authored['bundle_id']}/grading"))
    first = work["passages"][0]["id"]
    assert body(lab.client.get(f"{API}/{authored['bundle_id']}/passages/{first}"))["text"]
