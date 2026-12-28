"""The evaluation runner (`evaluation/runner.py`), against the scripted fake Ollama.

Phase 2 of docs/superpowers/specs/2026-12-28-evaluation-lesson-design.md: a saved call is
never sent; stop after the call in flight; resume sends only unsaved calls; a restart reads
`interrupted`; three time-outs or refusals in a row end the run `failed`, through the real
watchdog as well; the refusals before anything is sent; machine load and other Ollama work
recorded; no Ollama contact from planning or reading.
"""

import json
import threading
import time

import httpx
import pytest

from fakes.ollama import DIGEST, FakeOllama
from modellab.agents.gateway.core import Gateway
from modellab.errors import LabError
from modellab.evaluation import request, runner
from modellab.evaluation.cases import shipped_set
from modellab.evaluation.runner import EvaluationLab, ollama_work
from ollama_loopback import serve

SET = shipped_set("2026-12-28T00:00:00Z")
EXPECTED = {c["question"]: c["expected"] for c in SET["cases"]}
SMALL = {"kind": "score", "models": ["qwen3:0.6b"], "prompts": ["template", "steps"], "seeds": [1],
         "temperature": 0.7, "cases": "tuning", "first": 5}


@pytest.fixture
def data(tmp_path):
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


@pytest.fixture(autouse=True)
def local_only(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://127.0.0.1:11434")


def reply(content, done_reason="stop"):
    return {"model": "qwen3:0.6b", "message": {"role": "assistant", "content": content}, "done": True,
            "done_reason": done_reason, "prompt_eval_count": 40, "eval_count": 12, "total_duration": 2_000_000_000,
            "load_duration": 1_000_000, "prompt_eval_duration": 10, "eval_duration": 20}


def answer(body):
    """The template prompt's replies copy the angle brackets; the steps prompt's are plain."""
    question = body["messages"][-1]["content"]
    expected = EXPECTED[question]
    if "<number>" in body["messages"][0]["content"]:
        return reply(f"The plants need water.\nAnswer: <{expected}>")
    return reply(f"Step one.\nAnswer: {expected}")


def make(data, script=answer, models=("qwen3:0.6b", "qwen3:1.7b"), **kwargs):
    fake = FakeOllama(models=list(models), script=script)
    return EvaluationLab(data, transport=httpx.MockTransport(fake), **kwargs), fake


def finished(lab, started):
    lab.wait(30)
    return lab.run(started["id"])


def test_a_run_sends_each_planned_call_once_and_scores_it(data):
    seconds = []

    def watched(body, limit, transport=None):
        seconds.append(limit)
        return runner.gateway_upstream.send(body, limit, transport)

    lab, fake = make(data, upstream=watched, load=lambda: {"load_1m": 3.5, "cores": 12})
    started = lab.start(SET, SMALL)
    assert started["state"] == "running" and started["calls"] == 10
    record = finished(lab, started)
    assert record["state"] == "complete" and record["ended"] is not None
    assert record["load_start"] == {"load_1m": 3.5, "cores": 12} == record["load_end"]
    assert record["progress"] == {"calls": 10, "held": 10, "from_store": 0, "sent": 10, "ok": 10, "not_ok": 0}
    assert len(fake.chats) == 10 and seconds == [runner.CALL_SECONDS] * 10
    lines = lab.results(started["id"])
    assert [line["n"] for line in lines] == list(range(1, 11))
    assert all(line["source"] == "sent" and line["ended"] == "ok" and line["kept"] == "kept" for line in lines)
    template = [line for line in lines if line["prompt"] == "template"]
    steps = [line for line in lines if line["prompt"] == "steps"]
    assert all(line["scores"] == {"strict": "no-answer", "tolerant": "right", "anywhere": "right",
                                  "exact-text": None} for line in template)
    assert all(line["scores"]["strict"] == "right" for line in steps)
    assert lines[0]["fields"]["eval_count"] == 12 and lines[0]["wall_ms"] is not None
    # The exact body planned is the body sent, and its reply is kept under the call's key.
    plan = lab.plan(SET, SMALL, {"qwen3:0.6b": DIGEST, "qwen3:1.7b": DIGEST})
    assert [json.loads(request.body_bytes(c.body)) for c in plan.calls] == fake.chats
    assert all(lab.replies.get(c.key) is not None for c in plan.calls)
    assert record["prompts"].keys() == {"template", "steps"} and len(record["case_ids"]) == 5


def test_a_saved_call_is_never_sent(data):
    lab, fake = make(data)
    finished(lab, lab.start(SET, SMALL))
    sent = len(fake.chats)
    again = finished(lab, lab.start(SET, SMALL))
    assert again["state"] == "complete" and len(fake.chats) == sent
    assert again["progress"]["from_store"] == 10 and again["progress"]["sent"] == 0
    lines = lab.results(again["id"])
    assert all(line["source"] == "store" and line["wall_ms"] is None and line["scores"] for line in lines)
    # A plan made now counts them as saved.
    plan = lab.plan(SET, SMALL, {"qwen3:0.6b": DIGEST})
    assert plan.saved == 10 and plan.to_send == 0


class Gate:
    """A script that holds call `at` until released, so a test can act while it is in flight."""

    def __init__(self, at):
        self.at, self.count = at, 0
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self, body):
        self.count += 1
        if self.count == self.at:
            self.entered.set()
            assert self.release.wait(10)
        return answer(body)


def test_stop_lets_the_call_in_flight_finish_and_resume_sends_only_the_rest(data):
    gate = Gate(at=3)
    lab, fake = make(data, script=gate)
    started = lab.start(SET, SMALL)
    assert gate.entered.wait(10)
    assert lab.stop(started["id"])["state"] == "stopping"
    gate.release.set()
    record = finished(lab, started)
    assert record["state"] == "stopped" and record["progress"]["held"] == 3
    assert len(fake.chats) == 3 and lab.replies.sizes()["replies"] == 3  # the call in flight was saved
    resumed = finished(lab, lab.resume(started["id"], SET))
    assert resumed["state"] == "complete" and resumed["resumed_from"] == started["id"]
    assert resumed["progress"]["from_store"] == 3 and resumed["progress"]["sent"] == 7
    assert len(fake.chats) == 10  # only the seven it lacked were sent
    assert [line["n"] for line in lab.results(resumed["id"])] == list(range(1, 11))


def test_only_an_ended_run_can_be_resumed(data):
    lab, _ = make(data)
    started = finished(lab, lab.start(SET, SMALL))
    with pytest.raises(LabError) as caught:
        lab.resume(started["id"], SET)
    assert caught.value.code == "evaluation_resume"
    with pytest.raises(LabError) as caught:
        lab.resume("r-20261228-000000000-abcdef", SET)
    assert caught.value.status == 404


def test_a_restart_reads_a_run_left_running_as_interrupted(data):
    lab, _ = make(data)
    started = finished(lab, lab.start(SET, SMALL))
    path = data / "evaluation" / "runs" / started["id"] / "plan.json"
    record = json.loads(path.read_bytes())
    record.update(state="running", ended=None)  # what a lab stopped mid-run leaves
    path.write_text(json.dumps(record))
    again, fake = make(data)
    assert again.run(started["id"])["state"] == "interrupted"
    assert fake.requests == []  # reading after a restart sends nothing
    assert finished(again, again.resume(started["id"], SET))["state"] == "complete"


def test_a_line_a_crash_cut_short_is_not_read(data):
    lab, _ = make(data)
    started = finished(lab, lab.start(SET, SMALL))
    path = data / "evaluation" / "runs" / started["id"] / "results.jsonl"
    with path.open("ab") as stream:
        stream.write(b'{"n": 11, "case": "t0')
    assert len(lab.results(started["id"])) == 10
    assert lab.run(started["id"])["progress"]["held"] == 10


def test_three_time_outs_in_a_row_end_the_run_failed(data):
    def slow(body):
        raise httpx.ReadTimeout("no answer within the call's time limit")

    lab, _ = make(data, script=slow)
    record = finished(lab, lab.start(SET, SMALL))
    assert record["state"] == "failed" and record["error"]["code"] == "evaluation_not_answering"
    lines = lab.results(record["id"])
    assert [line["ended"] for line in lines] == ["timed_out"] * 3
    assert all("scores" not in line for line in lines)
    assert lab.replies.sizes()["replies"] == 0


def test_ollama_dying_mid_run_ends_it_failed_with_the_calls_so_far_kept(data):
    fake = FakeOllama(models=["qwen3:0.6b"])

    def dies(body):
        if len(fake.chats) == 4:
            fake.running = False  # the next call finds the connection refused
        return answer(body)

    fake.script = dies
    lab = EvaluationLab(data, transport=httpx.MockTransport(fake))
    record = finished(lab, lab.start(SET, SMALL))
    assert record["state"] == "failed"
    ended = [line["ended"] for line in lab.results(record["id"])]
    assert ended == ["ok"] * 4 + ["not_answering"] * 3
    assert lab.replies.sizes()["replies"] == 4
    fake.running = True
    fake.script = answer
    resumed = finished(lab, lab.resume(record["id"], SET))
    assert resumed["state"] == "complete" and resumed["progress"]["sent"] == 6
    assert resumed["progress"]["from_store"] == 4


def test_a_slow_ollama_is_ended_by_the_real_watchdog(data, monkeypatch):
    """Through a real socket: the fake holds each chat past the call's time limit."""
    def slow(body):
        time.sleep(2)
        return answer(body)

    fake = FakeOllama(models=["qwen3:0.6b"], script=slow)
    address, stop = serve(fake)
    try:
        monkeypatch.setenv("MODELLAB_OLLAMA_URL", address)
        monkeypatch.setattr(runner, "CALL_SECONDS", 0.5)
        lab = EvaluationLab(data)
        began = time.perf_counter()
        record = finished(lab, lab.start(SET, SMALL))
        took = time.perf_counter() - began
    finally:
        stop()
    assert record["state"] == "failed"
    lines = lab.results(record["id"])
    assert [line["ended"] for line in lines] == ["timed_out"] * 3
    assert all(line["wall_ms"] < 1900 for line in lines)  # ended by the limit, not by the 2 s reply
    assert took < 20  # measured about 1.6 s; the bound allows a very busy machine


def test_start_refuses_before_sending_anything(data, monkeypatch):
    lab, fake = make(data, others=lambda: ["an agents run is going"])
    with pytest.raises(LabError) as caught:
        lab.start(SET, SMALL)
    assert caught.value.code == "evaluation_shared" and "an agents run is going" in caught.value.message
    assert fake.requests == []
    lab, fake = make(data)
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    with pytest.raises(LabError) as caught:
        lab.start(SET, SMALL)
    assert caught.value.code == "ollama_local_only" and fake.requests == []


def test_a_model_ollama_no_longer_lists_is_refused_by_name(data):
    lab, fake = make(data, models=["qwen3:1.7b"])
    with pytest.raises(LabError) as caught:
        lab.start(SET, SMALL)
    assert caught.value.code == "evaluation_plan_refused" and "qwen3:0.6b" in caught.value.message
    assert fake.chats == []


def test_one_run_at_a_time_and_at_most_the_runs_kept(data, monkeypatch):
    gate = Gate(at=1)
    lab, _ = make(data, script=gate)
    started = lab.start(SET, SMALL)
    assert gate.entered.wait(10)
    with pytest.raises(LabError) as caught:
        lab.start(SET, SMALL)
    assert caught.value.code == "evaluation_busy"
    assert lab.running()["id"] == started["id"]
    gate.release.set()
    finished(lab, started)
    assert lab.running() is None
    monkeypatch.setattr(runner, "MAX_RUNS", 1)
    with pytest.raises(LabError) as caught:
        lab.start(SET, SMALL)
    assert caught.value.code == "evaluation_runs_full"


def test_the_run_thread_is_named_for_the_lab(data):
    gate = Gate(at=1)
    lab, _ = make(data, script=gate)
    started = lab.start(SET, SMALL)
    assert gate.entered.wait(10)
    assert any(t.name == runner.THREAD for t in threading.enumerate())
    gate.release.set()
    finished(lab, started)


def test_each_call_records_the_other_ollama_work_in_flight_when_it_was_sent_or_answered(data):
    """Asked as each call is sent and again when its reply is in (review, 28 December 2026), so
    work that started while the call was in flight is marked too."""
    asked = {"n": 0}

    def others():
        asked["n"] += 1
        # The first ask is Start's. Then two per sent call: work is going at the send of call 2
        # and at the reply of call 4, and at no other moment.
        return ["the gateway is handling a request"] if asked["n"] in (4, 9) else []

    lab, _ = make(data, others=others)
    record = finished(lab, lab.start(SET, SMALL))
    marked = [line["other_ollama_work"] for line in lab.results(record["id"])]
    assert marked == [[], ["the gateway is handling a request"], [], ["the gateway is handling a request"]] + [[]] * 6
    again = finished(lab, lab.start(SET, SMALL))  # every call from the saved replies: nothing asked
    assert all(line["other_ollama_work"] == [] for line in lab.results(again["id"]))


@pytest.mark.parametrize("status", [404, 500])
def test_three_sent_calls_in_a_row_that_fail_any_way_end_the_run_failed(data, status):
    """A model removed mid-run (404) or an Ollama that fails every call (500) answers fast:
    without this the run went through every planned call and ended `complete` with nothing
    scored (review, 28 December 2026)."""
    lab, fake = make(data, script=lambda body: httpx.Response(status, json={"error": "no"}))
    record = finished(lab, lab.start(SET, SMALL))
    assert record["state"] == "failed" and record["error"]["code"] == "evaluation_calls_failing"
    assert str(status) in record["error"]["message"]
    assert len(lab.results(record["id"])) == 3 and len(fake.chats) == 3


def test_one_failed_call_between_good_ones_does_not_end_the_run(data):
    count = {"n": 0}

    def flaky(body):
        count["n"] += 1
        return httpx.Response(500, json={"error": "once"}) if count["n"] in (2, 5, 6) else answer(body)

    lab, _ = make(data, script=flaky)
    record = finished(lab, lab.start(SET, SMALL))
    assert record["state"] == "complete"
    assert [line["ended"] for line in lab.results(record["id"])].count("server_error") == 3


def test_after_shutdown_no_run_can_start(data):
    """`shutdown()` is what the lab's `stop_services` calls: it stops the run going after its
    call in flight, waits for the thread, and refuses any start that arrives afterwards."""
    gate = Gate(at=2)
    lab, fake = make(data, script=gate)
    started = lab.start(SET, SMALL)
    assert gate.entered.wait(10)
    closing = threading.Thread(target=lab.shutdown)
    closing.start()
    gate.release.set()
    closing.join(30)
    assert not closing.is_alive()
    assert not any(t.name == runner.THREAD for t in threading.enumerate())
    record = lab.run(started["id"])
    assert record["state"] == "stopped" and len(lab.results(started["id"])) == 2
    sent = len(fake.chats)
    with pytest.raises(LabError) as caught:
        lab.start(SET, SMALL)
    assert caught.value.code == "evaluation_closed" and len(fake.chats) == sent


def test_ollama_work_reads_each_features_own_accessor(data):
    class Agents:
        def __init__(self, state):
            self.state = state

        def active(self):
            return {"state": self.state} if self.state else None

    class Held:
        def held(self):
            return {"name": "gardener"}

    class Busy:
        def busy(self):
            return True

    class Experiments:
        def running(self):
            return {"id": "e-1"}

    gateway = Gateway(data)
    assert ollama_work(agents=Agents("complete"), gateway=gateway) == []
    gateway._handling = 1  # a request being handled now
    assert ollama_work(agents=Agents("running"), actors=Held(), gateway=gateway, experiments=Experiments(),
                       knowledge=Busy(), outpost_chat=Agents("stopping")) == [
        "an agents run is going", "an agent that sleeps is awake", "the gateway is handling a request",
        "a gateway experiment is running", "the knowledge-base lab is working", "a Recorder comparison is running"]
    assert ollama_work() == []


def test_planning_and_reading_contact_nothing(data):
    lab, fake = make(data)
    record = finished(lab, lab.start(SET, SMALL))
    before = list(fake.requests)
    lab.plan(SET, SMALL, {"qwen3:0.6b": DIGEST})
    lab.run(record["id"])
    lab.runs()
    lab.results(record["id"])
    lab.timings("qwen3:0.6b", "score")
    assert fake.requests == before


def test_the_estimate_uses_this_machines_last_calls(data):
    lab, _ = make(data)
    finished(lab, lab.start(SET, SMALL))
    times = lab.timings("qwen3:0.6b", "score")
    assert len(times) == 10
    spec = {**SMALL, "first": 10}
    plan = lab.plan(SET, spec, {"qwen3:0.6b": DIGEST})
    assert plan.saved == 10 and plan.to_send == 10
    assert plan.estimate["known"] is True and plan.estimate["models"]["qwen3:0.6b"]["calls"] == 10


def test_the_estimate_reads_an_ended_runs_results_once(data):
    """`timings` keeps each ended run's sent-call times, so planning again does not read every
    run's results file again (phase 2 review); a run started later is seen."""
    lab, _ = make(data)
    first = finished(lab, lab.start(SET, SMALL))
    read = []
    results = lab.results

    def counted(run_id):
        read.append(run_id)
        return results(run_id)

    lab.results = counted
    assert len(lab.timings("qwen3:0.6b", "score")) == 10 and read == [first["id"]]
    assert len(lab.timings("qwen3:0.6b", "score")) == 10 and lab.timings("qwen3:1.7b", "score") == []
    assert read == [first["id"]]
    second = finished(lab, lab.start(SET, {**SMALL, "seeds": [2]}))  # reading the run reads its results
    read.clear()
    assert len(lab.timings("qwen3:0.6b", "score")) == 20 and read == [second["id"]]
    lab.timings("qwen3:0.6b", "score")
    assert read == [second["id"]]
