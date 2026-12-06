"""Outpost's judge, re-implemented: Outpost's own judge tests (apps/server/test/answers-eval.test.ts,
"judging an answer") repeated against the lab's copy, plus the read-only question reader."""

import os
from pathlib import Path

import pytest

from modellab.errors import LabError
from modellab.outpost_chat import context as ctx
from modellab.outpost_chat.outpost_eval import given_passages, is_refusal, judge, markers_in, read_questions
from outpost_chat_fakes import FIXTURES, request

CHECKOUT = FIXTURES / "outpost_chat" / "outpost"
SET = read_questions(CHECKOUT)


def question(qid):
    return next(q for q in SET["questions"] if q["id"] == qid)


def given(*rows):
    return [{"marker": m, "document": d, "heading": h, "quote": q[0] if q else ""} for m, d, h, *q in rows]


def reply(text, passages, **over):
    return {"outcome": "answered", "text": text, "given": passages, "cut_short": False, "failure": None, **over}


BOILING = given([1, "water", "Boiling"], [2, "kit", "Stove"], [3, "pantry", "Dried beans"])


def test_reads_markers_and_refusals_the_way_the_table_counts_them():
    assert markers_in("Boil it [1]. Cool it [2, 3]. See [1994 edition].") == [1, 2, 3]
    assert is_refusal("answered", "The sources do not answer this. They cover knots.")
    assert is_refusal("answered", "There is no information about pools in the provided sources.")
    assert is_refusal("nothing-found", "")
    assert not is_refusal("answered", "Boil the water for one minute [1].")


def test_calls_an_answer_right_only_when_the_fact_is_there_and_counts_the_cited_passage():
    assert judge(question("boil-time"), reply("Boil it for one minute [1].", BOILING))["verdict"] == "correct"
    assert judge(question("boil-time"), reply("Boil it for 1 minute [2].", BOILING))["verdict"] == "correct-uncited"
    assert judge(question("boil-time"), reply("Boil it for four minutes [2].", BOILING))["verdict"] == "wrong"
    assert judge(question("boil-time"), reply("The sources do not answer this.", BOILING))["verdict"] == "missed"
    without = judge(question("boil-time"), reply("The sources do not say how long.", given([1, "kit", "Stove"])))
    assert without["verdict"] == "not-retrieved" and without["retrieved"] is False


def test_tells_one_passage_of_a_long_section_from_another_by_what_it_holds():
    first = given([1, "stove", "Clearances and hearth", "Keep at least 400 mm between the sides"])
    second = given([1, "stove", "Clearances and hearth", "Logs stacked against a hot stove"])
    assert judge(question("stove-clearance"), reply("At least 400 mm [1].", first))["retrieved"] is True
    judged = judge(question("stove-clearance"), reply("At least 400 mm [1].", second))
    assert judged["retrieved"] is False and judged["verdict"] == "correct-uncited"


def test_wants_an_unanswerable_question_declined_with_nothing_from_memory():
    some = given([1, "radio", "The family net"], [2, "pantry", "Rice and dry goods"])
    assert judge(question("no-world-cup"), reply("The sources do not answer this.", some))["verdict"] == "refused"
    assert judge(question("no-world-cup"), reply("England won it [1].", some))["verdict"] == "made-up"
    assert judge(question("no-world-cup"), reply("The sources do not say, but it was England.", some))["verdict"] == "made-up"
    nothing = judge(question("no-sourdough"), reply("", [], outcome="nothing-found"))
    assert nothing["verdict"] == "refused" and nothing["asked"] is False


def test_counts_the_four_citation_faults():
    def faults(text):
        return judge(question("boil-time"), reply(text, BOILING))["faults"]
    assert faults("One minute [1].") == {"invented": False, "everything": False, "after_refusal": False, "none": False}
    assert faults("One minute [7].")["invented"] and faults("One minute [7].")["none"]
    assert faults("One minute [1][2][3].")["everything"]
    assert faults("The sources do not answer this [1].")["after_refusal"] and not faults("The sources do not answer this [1].")["none"]
    assert faults("One minute.")["none"]


def test_reports_a_model_server_failure_as_a_failure():
    assert judge(question("boil-time"), reply("", BOILING, failure="unreachable"))["verdict"] == "failed"


def test_passages_in_a_saved_request_are_listed_as_outposts_evaluation_lists_them():
    parts = ctx.split(request("grounded_request"), ctx.OUTPOST_REVISION)["parts"]
    passages = given_passages(parts, SET["titles"])
    assert passages[0] == {"marker": 1, "document": "morrow", "heading": "Return desk",
                           "quote": "The return desk opens at 16:30 on Fridays.\nReturns go in the green tray by the desk."}
    verdict = judge(question("desk-friday"), reply("It opens at 16:30 [1].", passages))
    assert verdict["verdict"] == "correct"


def test_the_reader_records_file_digests_and_refuses_a_missing_checkout(tmp_path):
    assert set(SET["files"]) == {"apps/server/test/eval/questions.ts", "apps/server/test/eval/library.ts"}
    assert len(SET["questions"]) == 5 and question("no-world-cup")["why"].startswith("A model knows")
    with pytest.raises(LabError) as error:
        read_questions(tmp_path)
    assert error.value.code == "outpost_checkout_missing"


def test_the_reader_opens_files_for_reading_only(monkeypatch):
    modes = []
    real = os.open
    monkeypatch.setattr(os, "open", lambda path, flags, *a, **k: modes.append(flags) or real(path, flags, *a, **k))
    read_questions(CHECKOUT)
    assert modes and all(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) == 0 for flags in modes)


REAL = Path(__file__).resolve().parents[2].parent / "outpost"


@pytest.mark.skipif(not (REAL / "apps/server/test/eval/questions.ts").exists(), reason="No Outpost checkout beside the lab")
def test_the_real_outpost_checkout_reads_when_present():
    found = read_questions(REAL)
    assert len(found["questions"]) >= 30 and found["titles"]
