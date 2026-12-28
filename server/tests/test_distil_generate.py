"""The generation job against the scripted fake Ollama (lab-asr.4, phase 2).

A small set (one repeat: 42 generation calls) is written, stopped after call 3, left
running by a lab that stopped, resumed, and finished; every call is journalled `ok` once.
A test query planted in a reply is removed by the funnel and never sent to the teacher.
The bounds (time, failures, journal bytes, sets) and the refusals are checked, and Re-run
cleaning contacts nothing. Labelling replies are copies of the real teacher's
(`fakes/distil_teacher.py`).
"""

import dataclasses
import json
import socket
import threading

import httpx
import pytest

from fakes import distil_teacher as fake
from fakes.ollama import FakeOllama, tag
from modellab.distil import funnel, generate, journal, task, teacher, topics
from modellab.errors import LabError

AUTHORED = task.load_authored()
TEST_QUERIES = {item.query for item in AUTHORED.test}
SHOW = {"capabilities": ["completion"], "details": {"parameter_size": "2.0B", "quantization_level": "Q4_K_M"},
        "model_info": {"general.parameter_count": 2031739904}}

# Three lines a label, written for these tests and checked by the funnel to be far from
# every authored query; the fake writes them in every call for that label.
POOL = {
    "water": ["jerrycan rinse with bleach", "grey water reuse in the loo", "carbon jug for the kettle"],
    "food": ["oat flapjack bake ahead", "pickled onions shelf life", "camping stove pasta trick"],
    "power": ["head torch spare cells", "solar charger on a cloudy day", "inverter for a laptop"],
    "medical": ["blister plaster on a heel", "antihistamine for a wasp sting", "eye wash for grit"],
    "hazard": ["gale warning loose bins", "ice on the doorstep salt", "hosepipe ban heatwave"],
    "contact": ["walkie talkie range estate", "street whatsapp group", "postcard to an aunt"],
    "other": ["darts league fixtures", "vintage vinyl prices", "ferry to the isle of wight"],
}
WRITTEN_FOR = {line: label for label, lines in POOL.items() for line in lines}
PLANTED_EXACT = AUTHORED.test[0].query
PLANTED_NEAR = AUTHORED.test[1].query + "s"


def label_in(prompt):
    return prompt.split("information about ", 1)[1].split(":", 1)[0]


def script_for(fake_state):
    """Answers generation calls with the pool (and the planted copies in call 1) and labelling calls by line."""
    def script(body):
        query = fake.query_of(body)
        if query is not None:
            fake_state["labelled"].append(query)
            return fake.label_reply(WRITTEN_FOR.get(query, "other"))
        fake_state["generated"].append(body["options"]["seed"])
        hook = fake_state.get("on_generate")
        if hook is not None:
            answer = hook(len(fake_state["generated"]))
            if answer is not None:
                return answer
        lines = list(POOL[label_in(body["messages"][0]["content"])])
        if body["options"]["seed"] == 1 + 1:  # call 1 with seed 1
            lines += [PLANTED_EXACT, PLANTED_NEAR]
        return fake.generation_reply(lines)
    return script


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.delenv("MODELLAB_OLLAMA_URL", raising=False)


class World:
    def __init__(self, data_dir):
        self.state = {"generated": [], "labelled": []}
        self.ollama = FakeOllama(models=["qwen3:1.7b"], show=SHOW, script=script_for(self.state))
        self.transport = httpx.MockTransport(self.ollama)
        self.data_dir = data_dir

    def jobs(self, **extra):
        describe = teacher.Teacher(self.transport).describe
        return generate.SetJobs(self.data_dir, topics.Pipeline(), describe=describe, transport=self.transport,
                                load=lambda: {"load_1m": 1.5, "cores": 12}, **extra)


@pytest.fixture
def world(tmp_path, local):
    return World(tmp_path)


def finish(jobs):
    jobs.wait(30)
    assert jobs.running() is None


def test_a_small_set_is_written_cleaned_and_kept(world):
    jobs = world.jobs()
    started = jobs.start({"repeats": 1})
    assert started["state"] == "running" and started["calls"] == 42
    finish(jobs)
    record = jobs.get(started["id"])
    assert record["state"] == "complete" and record["phase"] == "done"
    assert record["teacher"]["digest"] == "d" * 64 and record["teacher"]["version"] == "0.40.16"
    assert record["runs"][0]["load_start"] == {"load_1m": 1.5, "cores": 12}
    entries = jobs.journal(started["id"]).entries()
    assert [entry["call"] for entry in entries] == list(range(1, 43))
    first = entries[0]
    assert first["ended"] == "ok" and first["meta"] == {"label": "water", "style": task.STYLES[0], "repeat": 1}
    assert first["options"] == {"temperature": 0.9, "top_p": 0.95, "seed": 2, "num_predict": 400}
    body = generate.encode(topics.generation_body(record["settings"], topics.planned_calls(record["settings"])[0]))
    assert first["request_sha256"] == generate.sha256(body) and world.ollama.sent[4][3] == body
    assert json.loads(first["reply"])["message"]["content"].startswith("jerrycan rinse")
    assert first["metrics"]["eval_count"] == 80 and first["lab_ms"] >= 0
    # Every pool line was labelled once; the planted copies never were.
    assert sorted(world.state["labelled"]) == sorted(WRITTEN_FOR)
    funnel_record = jobs.funnel(started["id"])
    assert funnel_record["leakage"]["test"] == 2
    stages = {stage["id"]: stage for stage in funnel_record["stages"]}
    assert stages["generate"]["figures"]["ok"] == 42 and stages["parse"]["entered"] == 42 * 3 + 2
    assert stages["exact"]["removed"][0]["count"] == 42 * 3 - 21  # each pool line six times, kept once
    rows = jobs.rows(started["id"])
    assert len(rows) == 21 and {row["label"] for row in rows} == set(task.LABELS)
    assert all(row["label"] == row["written_for"] for row in rows)


def test_no_request_holds_a_test_query(world):
    jobs = world.jobs()
    jobs.start({"repeats": 1})
    finish(jobs)
    for body in world.ollama.chats:
        content = body["messages"][0]["content"]
        assert not any(content.endswith(f"Query: {query}") for query in TEST_QUERIES)
        # Generation prompts are made from the guide and the styles only.
        assert not any(query in content for query in TEST_QUERIES)
    assert PLANTED_EXACT not in world.state["labelled"] and PLANTED_NEAR not in world.state["labelled"]


def test_stop_after_call_three_then_a_restart_then_resume_journals_each_call_once(world):
    holder = {}

    def on_generate(n):
        if n == 3:
            holder["jobs"].stop(holder["id"])
        return None

    world.state["on_generate"] = on_generate
    jobs = world.jobs()
    holder["jobs"] = jobs
    started = jobs.start({"repeats": 1})
    holder["id"] = started["id"]
    finish(jobs)
    record = jobs.get(started["id"])
    assert record["state"] == "stopped"
    assert [entry["call"] for entry in jobs.journal(started["id"]).entries()] == [1, 2, 3]  # the call in flight
    assert world.state["labelled"] == []
    funnel_record = jobs.funnel(started["id"])  # the funnel of what there is
    assert {s["id"]: s for s in funnel_record["stages"]}["generate"]["figures"]["not_sent"] == 39

    # The lab stops while the set reads running (as if it stopped mid-job) and starts again.
    world.state["on_generate"] = None
    record["state"] = "running"
    record.pop("progress")
    jobs.store.write_plan(record)
    restarted = world.jobs()
    assert restarted.get(started["id"])["state"] == "left_running"
    resumed = restarted.resume(started["id"])
    assert resumed["state"] == "running"
    finish(restarted)
    final = restarted.get(started["id"])
    assert final["state"] == "complete" and len(final["runs"]) == 2
    calls = [entry["call"] for entry in restarted.journal(started["id"]).entries()]
    assert calls == list(range(1, 43))  # each once
    assert len(world.state["generated"]) == 42
    texts = [entry["text"] for entry in restarted.relabels(started["id"]).entries()]
    assert sorted(texts) == sorted(WRITTEN_FOR)


def test_resume_refuses_when_the_teacher_has_changed(world):
    world.state["on_generate"] = lambda n: httpx.Response(500, json={"error": "boom"})
    jobs = world.jobs()
    started = jobs.start({"repeats": 1})
    finish(jobs)
    assert jobs.get(started["id"])["state"] == "failed"
    world.ollama.models = [tag("qwen3:1.7b", digest="e" * 64)]
    with pytest.raises(LabError) as error:
        jobs.resume(started["id"])
    assert error.value.code == "distil_teacher_changed"


def test_three_failed_calls_in_a_row_end_the_job_failed_and_resume_sends_them_again(world):
    world.state["on_generate"] = lambda n: httpx.Response(500, json={"error": "boom"}) if n <= 3 else None
    jobs = world.jobs()
    started = jobs.start({"repeats": 1})
    finish(jobs)
    record = jobs.get(started["id"])
    assert record["state"] == "failed" and record["error"]["code"] == "distil_calls_failing"
    entries = jobs.journal(started["id"]).entries()
    assert [(entry["call"], entry["ended"], entry["status"]) for entry in entries] == [
        (1, "refused", 500), (2, "refused", 500), (3, "refused", 500)]
    jobs.resume(started["id"])
    finish(jobs)
    assert jobs.get(started["id"])["state"] == "complete"
    ok = [entry["call"] for entry in jobs.journal(started["id"]).entries() if entry["ended"] == "ok"]
    assert ok == list(range(1, 43))


def test_the_time_limit_stops_the_job_as_stop_does(world):
    ticks = iter(range(0, 10_000, 1000))
    jobs = world.jobs(clock=lambda: next(ticks), max_seconds=3500)
    started = jobs.start({"repeats": 1})
    finish(jobs)
    record = jobs.get(started["id"])
    assert record["state"] == "stopped" and record["error"]["code"] == "distil_time_limit"
    assert record["runs"][0]["reason"] == "distil_time_limit"
    assert len(jobs.journal(started["id"]).entries()) == 3


def test_a_full_journal_ends_the_job_with_the_reason(world, monkeypatch):
    monkeypatch.setattr(generate, "MAX_JOURNAL_BYTES", 3000)
    jobs = world.jobs()
    started = jobs.start({"repeats": 1})
    finish(jobs)
    record = jobs.get(started["id"])
    assert record["state"] == "failed" and record["error"]["code"] == "distil_journal_full"
    assert jobs.journal(started["id"]).size() <= 3000


def test_one_job_at_a_time(world):
    release = threading.Event()

    def hold(n):
        release.wait(10)
        return None

    world.state["on_generate"] = hold
    jobs = world.jobs()
    jobs.start({"repeats": 1})
    try:
        with pytest.raises(LabError) as error:
            jobs.start({"repeats": 1})
        assert error.value.code == "distil_busy"
    finally:
        release.set()
        finish(jobs)


def test_a_refused_plan_writes_nothing_and_contacts_nothing(world):
    jobs = world.jobs()
    with pytest.raises(LabError) as error:
        jobs.start({"repeats": 0})
    assert error.value.code == "distil_plan_refused" and error.value.status == 422
    assert world.ollama.requests == [] and jobs.sets() == []


def test_without_the_local_only_statement_nothing_is_sent(world, monkeypatch):
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    with pytest.raises(LabError) as error:
        world.jobs().start({"repeats": 1})
    assert error.value.code == "ollama_local_only" and world.ollama.requests == []


def test_other_ollama_work_refuses_a_start(world):
    jobs = world.jobs(others=lambda: ["an agents run is going"])
    with pytest.raises(LabError) as error:
        jobs.start({"repeats": 1})
    assert error.value.code == "distil_shared" and world.ollama.requests == []


def test_the_sets_kept_are_bounded(world, monkeypatch):
    monkeypatch.setattr(generate, "MAX_SETS", 1)
    jobs = world.jobs()
    jobs.start({"repeats": 1})
    finish(jobs)
    with pytest.raises(LabError) as error:
        jobs.start({"repeats": 1})
    assert error.value.code == "distil_sets_full"


def test_rerun_cleaning_contacts_nothing_and_can_keep_disagreements(world):
    jobs = world.jobs()
    started = jobs.start({"repeats": 1})
    finish(jobs)
    sent = len(world.ollama.requests)
    world.ollama.running = False  # any call would fail
    again = jobs.clean(started["id"], {"relabel_filter": False, "near_threshold": 0.9})
    assert len(world.ollama.requests) == sent
    assert again["cleaning"] == {"near_threshold": 0.9, "relabel_filter": False}
    assert jobs.funnel(started["id"])["cleaning"]["near_threshold"] == 0.9


# ---- task-free: a plan of two prompts with no labels ----


class TwoPrompts:
    """A pipeline that names no task: two prompts, no labelling, the task-free funnel steps only."""

    @staticmethod
    def settings(spec):
        return {"model": "qwen3:1.7b"}, []

    @staticmethod
    def planned_calls(settings):
        return [generate.PlannedCall(1, "Write three short lines about rain."),
                generate.PlannedCall(2, "Write three short lines about tea.")]

    @staticmethod
    def generation_body(settings, call):
        return generate.chat_body(settings["model"], call.prompt, temperature=0.9, top_p=0.95, seed=call.number,
                                  num_predict=100)

    @staticmethod
    def to_label(settings, planned, entries, cleaning):
        return [], {}

    @staticmethod
    def labelling_body(model, text):
        raise AssertionError("nothing is labelled")

    @staticmethod
    def clean(settings, planned, entries, label_entries, cleaning):
        replies = [(entry["call"], None, generate.reply_content(entry)) for entry in entries if entry["ended"] == "ok"]
        parsed = funnel.parse(replies)
        kept, step = funnel.exact_duplicates(parsed.kept)
        near, near_step = funnel.near_duplicates(kept)
        return {"stages": [parsed.step.record(), step.record(), near_step.record()]}, [{"text": line.text}
                                                                                       for line in near]

    @staticmethod
    def limits(key):
        return generate.ollama.DISTIL_GENERATE


def test_generate_journal_and_funnel_work_with_a_plan_that_has_no_labels(tmp_path, local):
    replies = {"rain": ["rain on the roof", "rain on the roof", "puddles by the gate"],
               "tea": ["tea in the pot", "a kettle that sings", "tea in the pot!"]}
    ollama = FakeOllama(models=["qwen3:1.7b"], script=lambda body: fake.generation_reply(
        replies["rain" if "rain" in body["messages"][0]["content"] else "tea"]))
    transport = httpx.MockTransport(ollama)
    jobs = generate.SetJobs(tmp_path, TwoPrompts(), describe=lambda model: {"digest": "x", "version": "1"},
                            transport=transport)
    started = jobs.start({})
    finish(jobs)
    assert jobs.get(started["id"])["state"] == "complete"
    assert [row["text"] for row in jobs.rows(started["id"])] == ["rain on the roof", "puddles by the gate",
                                                                "tea in the pot", "a kettle that sings"]
    assert isinstance(jobs.journal(started["id"]), journal.Journal)


# ---- one call against a real loopback socket that never answers ----


@pytest.fixture
def silent(monkeypatch, local):
    listener = socket.create_server(("127.0.0.1", 0))
    held = []

    def accept():
        try:
            while True:
                connection, _ = listener.accept()
                held.append(connection)  # read nothing back, send nothing
        except OSError:
            pass

    threading.Thread(target=accept, daemon=True).start()
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", f"http://127.0.0.1:{listener.getsockname()[1]}")
    yield
    listener.close()
    for connection in held:
        connection.close()


def test_a_silent_daemon_ends_a_call_as_not_answering_at_the_read_wait(silent):
    limits = dataclasses.replace(generate.ollama.DISTIL_GENERATE, read_seconds=0.5, overall_seconds=30)
    sent = generate.send(b"{}", limits)
    assert sent.ended == "not_answering" and sent.lab_ms < 10_000


def test_the_overall_limit_ends_a_call_as_timed_out(silent):
    limits = dataclasses.replace(generate.ollama.DISTIL_GENERATE, read_seconds=20, overall_seconds=0.5)
    sent = generate.send(b"{}", limits)
    assert sent.ended == "timed_out" and "within 2 minutes" in sent.error
