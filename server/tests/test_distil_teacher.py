"""The teacher's labelling call and the read-out of its label probabilities (lab-asr.4, phase 1).

`read_labels` is checked on hand-worked positions (a token that starts two labels with an
edited label set, unmatched mass, mass beyond the top 20) and on copies of real replies
from `qwen3:1.7b`, recorded with the requests that made them during the phase 1 teacher
gate (`fixtures/distil/teacher_replies.json`). The call is checked against the scripted
fake daemon: the exact body sent, the guards, and what is kept.
"""

import json
import math
from pathlib import Path

import httpx
import pytest

from fakes.ollama import FakeOllama
from modellab.distil import task, teacher
from modellab.errors import LabError

FIXTURE = Path(__file__).parent / "fixtures" / "distil" / "teacher_replies.json"


def alt(token, logprob, raw=None):
    data = raw if raw is not None else token.encode("utf-8")
    return {"token": token, "logprob": logprob, "bytes": list(data)}


def position(*alternatives):
    first = alternatives[0]
    return {**first, "top_logprobs": list(alternatives)}


def test_a_token_counts_for_a_label_when_it_is_a_start_of_exactly_one_name():
    reading = teacher.read_labels(position(alt("water", math.log(0.6)), alt(" Wat", math.log(0.1)),
                                           alt("h", math.log(0.1)), alt("The", math.log(0.1)),
                                           alt("weather", math.log(0.05))))
    assert reading.raw["water"] == pytest.approx(0.7)  # "water" and " Wat" (spaces stripped, lower-cased)
    assert reading.raw["hazard"] == pytest.approx(0.1)  # "h" starts "hazard" only
    assert reading.listed == pytest.approx(0.95)
    # "The" and "weather" start no label ("weather" is not a start of "water"), and 0.05 is beyond the list.
    assert reading.unmatched == pytest.approx(0.2)
    assert reading.unlisted == pytest.approx(0.05)
    assert reading.top == "water"
    assert reading.distribution["water"] == pytest.approx(0.7 / 0.8)
    assert reading.top_p == pytest.approx(0.875)
    assert reading.readable


def test_leading_punctuation_is_stripped_and_an_empty_piece_starts_nothing():
    reading = teacher.read_labels(position(alt("**", math.log(0.5)), alt("**food", math.log(0.3)),
                                           alt(" ", math.log(0.2))))
    assert reading.raw["food"] == pytest.approx(0.3)
    assert reading.unmatched == pytest.approx(0.7)
    assert not reading.readable  # more than half the mass is on no label
    assert [t["label"] for t in reading.tokens] == [None, "food", None]


def test_a_token_that_starts_two_labels_goes_to_unmatched_mass():
    labels = ("shelter", "shopping", "water")
    reading = teacher.read_labels(position(alt("sh", math.log(0.45)), alt("shel", math.log(0.45)),
                                           alt("w", math.log(0.1))), labels)
    assert reading.raw == {"shelter": pytest.approx(0.45), "shopping": 0.0, "water": pytest.approx(0.1)}
    assert reading.unmatched == pytest.approx(0.45)
    assert reading.ambiguous == ["sh"]
    assert reading.readable and reading.top == "shelter"


def test_the_text_is_read_from_bytes_when_they_are_given():
    reading = teacher.read_labels(position(alt("ignored", 0.0, raw=b" Medical")))
    assert reading.top == "medical" and reading.tokens[0]["text"] == " Medical"


def test_entropy_is_of_the_renormalised_seven_label_distribution_in_nats():
    reading = teacher.read_labels(position(alt("water", math.log(0.5)), alt("food", math.log(0.5))))
    assert reading.entropy == pytest.approx(math.log(2))
    assert teacher.read_labels(position(alt("water", 0.0))).entropy == 0.0


def test_no_label_mass_at_all_is_unreadable_with_no_distribution():
    reading = teacher.read_labels(position(alt("The", math.log(0.9))))
    assert reading.distribution is None and reading.top is None and reading.top_p is None
    assert not reading.readable and reading.entropy is None


def test_a_tie_goes_to_the_first_label_in_the_tasks_order():
    reading = teacher.read_labels(position(alt("food", math.log(0.5)), alt("water", math.log(0.5))))
    assert reading.top == "water"


# ---- the call, against the fake daemon ----


SHOW = {"capabilities": ["completion", "tools", "thinking"], "license": "a long text",
        "details": {"family": "qwen3", "parameter_size": "2.0B", "quantization_level": "Q4_K_M"},
        "model_info": {"general.parameter_count": 2031739904}}


def json_positions(label, alternatives):
    """A reply held to the format, token by token as Qwen writes it: `{"`, `label`, `":`, ` "`, the value, `"}`."""
    before = [position(alt(piece, 0.0)) for piece in ('{"', "label", '":', ' "')]
    return before + [position(*alternatives), position(alt('"}', 0.0))]


def reply(label="water", alternatives=None, **extra):
    alternatives = alternatives or [alt(label, -0.01), alt("food", -5.0)]
    return {"model": "qwen3:1.7b", "message": {"role": "assistant", "content": f'{{"label": "{label}"}}'},
            "done": True, "done_reason": "stop", "total_duration": 90_000_000, "load_duration": 10_000_000,
            "prompt_eval_count": 52, "prompt_eval_duration": 50_000_000, "eval_count": 6,
            "eval_duration": 20_000_000, "logprobs": json_positions(label, alternatives), **extra}


def test_the_hard_label_is_the_parsed_replys_label():
    assert teacher.hard_label('{"label": "medical"}') == "medical"
    assert teacher.hard_label('{ "label" : "other" }') == "other"
    assert teacher.hard_label('{"label": "med') is None  # cut off at the token limit
    assert teacher.hard_label('{"label": "weather"}') is None  # not one of the seven
    assert teacher.hard_label('"water"') is None and teacher.hard_label("water") is None
    assert teacher.hard_label('{"topic": "water"}') is None


def test_the_answer_position_is_the_token_where_the_value_starts():
    positions = json_positions("water", [alt("water", 0.0)])
    assert teacher.value_position(positions, '{"label": "water"}') == 4
    # A token that holds the opening quote and the value's start is still the answer position.
    joined = [position(alt(piece, 0.0)) for piece in ('{"', "label", '":', ' "w', "ater", '"}')]
    assert teacher.value_position(joined, '{"label": "water"}') == 3
    assert teacher.value_position(positions, "water") is None  # not the object
    assert teacher.value_position(positions[:3], '{"label": "water"}') is None  # the tokens stop short


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)


def test_a_labelling_call_sends_the_tasks_request_byte_for_byte(local):
    fake = FakeOllama(models=["qwen3:1.7b"], script=lambda body: reply())
    client = teacher.Teacher(httpx.MockTransport(fake))
    call = client.label("qwen3:1.7b", "boil water notice")
    assert fake.requests == ["/api/chat"]
    expected = json.dumps(task.labelling_request("qwen3:1.7b", "boil water notice"), ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
    assert fake.sent[0][3] == expected
    assert call.request_sha256 == teacher.sha256(expected)
    assert call.content == '{"label": "water"}' and call.label == "water"
    assert call.position == 4 and call.reading.top == "water" and call.answer["token"] == "water"
    assert call.metrics["prompt_eval_duration"] == 50_000_000 and call.metrics["load_duration"] == 10_000_000
    assert call.lab_ms >= 0
    assert json.loads(json.loads(call.reply_bytes)["message"]["content"]) == {"label": "water"}


def test_generation_needs_the_operators_local_only_statement(monkeypatch):
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY", raising=False)
    fake = FakeOllama(script=lambda body: reply())
    with pytest.raises(LabError) as error:
        teacher.Teacher(httpx.MockTransport(fake)).label("qwen3:1.7b", "x y z")
    assert error.value.code == "ollama_local_only" and fake.requests == []


def test_a_reply_without_logprobs_keeps_its_label_with_no_distribution(local):
    body = reply()
    del body["logprobs"]
    call = teacher.Teacher(httpx.MockTransport(FakeOllama(script=lambda _: body))).label("qwen3:1.7b", "x y z")
    assert call.label == "water" and call.reading is None and call.position is None


def test_a_reply_cut_off_before_its_label_ends_has_no_label(local):
    body = {**reply(), "message": {"role": "assistant", "content": '{"label": "wa'}, "done_reason": "length"}
    call = teacher.Teacher(httpx.MockTransport(FakeOllama(script=lambda _: body))).label("qwen3:1.7b", "x y z")
    assert call.label is None and call.reading is None


def test_a_refusal_is_reported_with_ollamas_words(local):
    fake = FakeOllama(script=lambda body: httpx.Response(404, json={"error": "model 'qwen3:1.7b' not found"}))
    with pytest.raises(LabError) as error:
        teacher.Teacher(httpx.MockTransport(fake)).label("qwen3:1.7b", "x y z")
    assert error.value.code == "distil_teacher_refused" and "not found" in error.value.message


def test_a_daemon_that_is_not_running_is_said_so(local):
    fake = FakeOllama(running=False)
    with pytest.raises(LabError) as error:
        teacher.Teacher(httpx.MockTransport(fake)).label("qwen3:1.7b", "x y z")
    assert error.value.code == "ollama_connection"


def test_a_reply_larger_than_the_limit_is_refused(local):
    big = reply(padding="x" * (teacher.DISTIL_LABEL.max_reply_bytes + 10))
    with pytest.raises(LabError) as error:
        teacher.Teacher(httpx.MockTransport(FakeOllama(script=lambda _: big))).label("qwen3:1.7b", "x y z")
    assert error.value.code == "distil_teacher_large"


def test_describe_reads_show_tags_and_version_and_keeps_no_licence(local):
    fake = FakeOllama(models=["qwen3:1.7b"], show=SHOW)
    facts = teacher.Teacher(httpx.MockTransport(fake)).describe("qwen3:1.7b")
    assert fake.requests == ["/api/version", "/api/show", "/api/tags", "/api/ps"]
    assert facts["version"] == "0.40.16" and facts["digest"] == "d" * 64
    assert facts["parameter_count"] == 2031739904 and facts["quantization_level"] == "Q4_K_M"
    assert facts["capabilities"] == ["completion", "tools", "thinking"]
    assert "license" not in json.dumps(facts) and "a long text" not in json.dumps(facts)


def test_describe_refuses_a_cloud_model(local):
    fake = FakeOllama(models=["qwen3:1.7b"], show={**SHOW, "remote_host": "https://ollama.com:443"})
    with pytest.raises(LabError) as error:
        teacher.Teacher(httpx.MockTransport(fake)).describe("qwen3:1.7b")
    assert error.value.code == "distil_teacher_remote"


# ---- copies of real replies ----


@pytest.fixture(scope="module")
def recorded():
    if not FIXTURE.exists():
        pytest.skip("the real replies are recorded during the phase 1 teacher gate")
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_the_recorded_replies_were_made_by_the_tasks_own_request(recorded):
    assert recorded["model"] == "qwen3:1.7b"
    assert len(recorded["replies"]) >= 5
    # The kinds the real teacher gave: right and wrong labels, certain and less certain.
    assert len({entry["expected"]["label"] for entry in recorded["replies"]}) >= 3
    assert min(entry["expected"]["top_p"] for entry in recorded["replies"]) < 0.9
    dev = {item.query for item in task.load_authored().dev}
    for entry in recorded["replies"]:
        assert entry["query"] in dev  # dev queries only: the test split is never sent
        expected = task.labelling_request(recorded["model"], entry["query"], temperature=entry["temperature"])
        assert json.loads(entry["request"]) == expected
        assert teacher.sha256(entry["request"].encode("utf-8")) == entry["request_sha256"]


def test_the_label_and_its_distribution_on_the_recorded_real_replies(recorded):
    for entry in recorded["replies"]:
        body = json.loads(entry["reply"])
        content = body["message"]["content"]
        assert teacher.hard_label(content) == entry["expected"]["label"], entry["query"]
        position = teacher.value_position(body["logprobs"], content)
        assert position == entry["expected"]["position"], entry["query"]
        reading = teacher.read_labels(body["logprobs"][position])
        assert reading.top == entry["expected"]["top"] == entry["expected"]["label"], entry["query"]
        assert reading.readable == entry["expected"]["readable"], entry["query"]
        assert reading.top_p == pytest.approx(entry["expected"]["top_p"], abs=1e-9)
        assert reading.unmatched == pytest.approx(entry["expected"]["unmatched"], abs=1e-9)
        assert len(body["logprobs"][position]["top_logprobs"]) == task.TOP_LOGPROBS


def test_the_returned_log_probabilities_are_the_models_before_the_format_holds_it(recorded):
    # Measured on the real replies: the format made the teacher write "label", but the
    # log-probabilities Ollama returns put "topic" far above it. So they are the model's own
    # distribution, read before the constraint; only the answer position's is used.
    for entry in recorded["replies"]:
        second = json.loads(entry["reply"])["logprobs"][1]
        assert second["token"] == "label"
        best = max(second["top_logprobs"], key=lambda alternative: alternative["logprob"])
        assert best["token"] != "label" and second["logprob"] < best["logprob"] - 10


def test_the_fake_answers_a_call_with_a_recorded_reply(local, recorded):
    entry = recorded["replies"][0]
    fake = FakeOllama(script=lambda body: httpx.Response(200, content=entry["reply"].encode("utf-8"),
                                                         headers={"Content-Type": "application/json"}))
    call = teacher.Teacher(httpx.MockTransport(fake)).label(recorded["model"], entry["query"],
                                                            temperature=entry["temperature"])
    assert fake.sent[0][3].decode("utf-8") == entry["request"]
    assert call.label == entry["expected"]["label"] and call.reading.top == entry["expected"]["top"]


def test_the_token_view_shows_the_twenty_tokens_and_the_label_each_counted_for():
    # A real labelling reply of a generated line (phase 2's set): the teacher's least certain of the three kept.
    replies = json.loads((FIXTURE.parent / "generation_replies.json").read_text(encoding="utf-8"))["replies"]
    entry = next(reply for reply in replies if reply["kind"] == "label" and reply["expected"]["label"] == "hazard")
    call = teacher.read_reply(entry["text"], 0, entry["request"].encode("utf-8"), entry["reply"].encode("utf-8"),
                              200, 0.0)
    view = teacher.token_view(call)
    assert len(view["tokens"]) == task.TOP_LOGPROBS and view["label"] == "hazard" == view["top"]
    assert view["top_p"] == pytest.approx(entry["expected"]["top_p"], abs=1e-12)
    for label in task.LABELS:  # each label's sum is the probabilities of the tokens counted for it
        counted = sum(token["p"] for token in view["tokens"] if token["label"] == label)
        assert view["raw"][label] == pytest.approx(counted, abs=1e-12)
    unmatched_listed = sum(token["p"] for token in view["tokens"] if token["label"] is None)
    assert view["unmatched"] == pytest.approx(unmatched_listed + view["unlisted"], abs=1e-9)
    json.dumps(view)  # kept as JSON as it is


def test_the_token_view_is_none_without_a_reading():
    body = json.dumps({"message": {"content": "not json"}, "logprobs": []}).encode("utf-8")
    assert teacher.token_view(teacher.read_reply("q", 0, b"{}", body, 200, 0.0)) is None
