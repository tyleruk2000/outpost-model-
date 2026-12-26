"""An agent that sleeps, on real child processes: the worker, the host and the routes.

Every wake here is a real child process (``modellab.agents.actor_worker``) talking to
the scripted fake Ollama served on a loopback port (``ollama_loopback.serve``). A crash
is the child sending itself SIGKILL; Stop is the parent killing its process group. The
tests wait on events and on the host's own state, never on a fixed sleep, so they do not
depend on the machine's speed.
"""

import json
import os
import signal
import struct
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta

import pytest

from modellab import child_exchange
from modellab.agents import actor_state, actor_turn, actor_worker, store
from modellab.agents.actor_host import ActorHost
from modellab.agents.actor_journal import TurnJournal
from modellab.agents.service import AgentsLab
from modellab.errors import LabError
from ollama_loopback import serve
from test_agents import FakeOllama, reply
from test_agents_actor import BOARD_LINE, EXAMPLE, NAME, T0, WAKE_1, WAKE_2, queue

MODEL = {"name": "qwen3:1.7b", "digest": "d" * 64}
WAIT = 60.0  # the longest any test waits for a child: a bound for a stuck test, never a pace


@pytest.fixture
def data(tmp_path):
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


@pytest.fixture
def loopback(monkeypatch):
    """The fake behind 127.0.0.1 on an ephemeral port, with this process pointed at it."""
    fake = FakeOllama()
    url, stop = serve(fake)
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", url)
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    yield fake, url
    stop()


def child_env(url):
    return {**child_exchange.lab_environment(), "MODELLAB_OLLAMA_URL": url, "MODELLAB_OLLAMA_LOCAL_ONLY": "1"}


class Failed(Exception):
    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


def run_worker(data, url, *, crash_at=None, parent=None, on_exit=None, on_start=None):
    request = json.dumps({"version": 1, "data_dir": str(data), "actor": NAME, "crash_at": crash_at,
                          "parent": os.getpid() if parent is None else parent}).encode()
    raw = child_exchange.exchange(
        child_exchange.module_program("modellab.agents.actor_worker"), (struct.pack(">I", len(request)), request),
        check_stop=lambda: None, timeout=WAIT, max_input=actor_worker.MAX_REQUEST + 4, max_output=64 * 1024,
        errors=Failed, env=child_env(url), ready=actor_worker.READY, startup=WAIT, on_exit=on_exit, on_start=on_start)
    return json.loads(raw)


def made(data):
    return actor_state.create(data, NAME, MODEL, T0.isoformat())


# ---- task 2.2: the worker ----


def test_the_worker_runs_one_wake_against_a_loopback_fake(data, loopback):
    fake, url = loopback
    made(data)
    actor_state.post(data, NAME, {"kind": "message", "text": EXAMPLE["message"], "at": T0.isoformat()})
    fake.script = queue(*WAKE_1)
    exits, pids = [], []
    report = run_worker(data, url, on_exit=exits.append, on_start=pids.append)
    assert report["outcome"] == "slept" and report["error"] is None and exits == [0]
    assert report["pid"] == pids[0]
    [turn] = report["turns"]
    assert (turn["state"], turn["sent"], turn["replayed"]) == ("handled", 2, 0)
    measures = report["measures"]
    assert measures["first_request"] == "sent"
    numbers = {k: v for k, v in measures.items() if k != "first_request"}
    assert all(isinstance(v, (int, float)) and v >= 0 for v in numbers.values()), measures
    assert report["ready_cpu_s"] >= 0
    assert len(fake.chats) == 2 and actor_state.pending(data, NAME) == []
    assert len(actor_state.read(data, NAME, "timers.json")) == 1


def test_the_worker_touches_nothing_while_another_process_holds_the_lock(data, loopback):
    fake, url = loopback
    made(data)
    actor_state.post(data, NAME, {"kind": "message", "text": "Hello.", "at": T0.isoformat()})
    held = actor_state.take_lock(data, NAME)
    actor_state.note_holder(held, {"pid": os.getpid()})
    try:
        before = actor_state.sizes(data, NAME)
        report = run_worker(data, url)
    finally:
        held.close()
    assert report["outcome"] == "locked" and report["error"]["code"] == "actor_locked"
    assert str(os.getpid()) in report["error"]["message"]
    assert fake.requests == [] and actor_state.sizes(data, NAME) == before


def test_a_worker_whose_parent_is_not_the_one_named_ends_before_reading_or_writing(data, loopback):
    fake, url = loopback
    made(data)
    actor_state.post(data, NAME, {"kind": "message", "text": "Hello.", "at": T0.isoformat()})
    before = actor_state.sizes(data, NAME)
    exits = []
    with pytest.raises(Failed) as caught:
        run_worker(data, url, parent=os.getpid() + 100_000, on_exit=exits.append)
    assert caught.value.kind == child_exchange.EXIT and exits == [actor_worker.ORPHANED]
    assert fake.requests == [] and actor_state.sizes(data, NAME) == before
    assert actor_state.lock_holder(data, NAME) is None


# ---- task 2.3: the host ----

QUESTION = "How much water does greenhouse A need today? Post it on the board."


@pytest.fixture
def host(data, loopback):
    lab = AgentsLab(data)
    made_host = ActorHost(data, lab)
    yield made_host
    made_host.shutdown()


def finish(host):
    """Wait for the running wake's thread (the event it ends with), then check nothing is held."""
    with host.lab._lock:
        held = host._held
    if held is not None:
        held["thread"].join(WAIT)
        assert not held["thread"].is_alive(), "the wake did not end"
    assert host.held() is None
    return actor_state.read(host.data_dir, NAME, "wakes.json")[-1]


def by_request(replies, *, block_at=None, entered=None, release=None):
    """Answer from the request alone (a call sent again gets the same reply); optionally hold
    the reply to call ``block_at`` of a turn until ``release`` is set."""
    def script(body):
        messages = body["messages"]
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        k = sum(1 for m in messages[last_user:] if m["role"] == "assistant")
        if block_at is not None and k + 1 == block_at:
            entered.set()
            release.wait(WAIT)
        return replies[k]
    return script


def group_gone(pid) -> bool:
    """No process is left in the wake's process group (the worker's pid is its group's id)."""
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def test_a_wake_from_the_host_runs_in_its_own_process_and_holds_nothing_after(data, host, loopback):
    fake, _url = loopback
    made(data)
    fake.script = queue(*WAKE_1)
    sent = host.send(NAME, EXAMPLE["message"], wake=True)
    assert sent["message"] == "000001" and sent["wake"]["n"] == 1 and sent["wake"]["trigger"] == "message"
    wake = finish(host)
    assert (wake["outcome"], wake["exit_status"], wake["signal"]) == ("slept", 0, None)
    assert wake["pid"] and wake["pid"] != os.getpid() and group_gone(wake["pid"])
    assert wake["cold_start_ms"] > 0 and wake["wall_ms"] >= wake["cold_start_ms"]
    assert wake["report"]["measures"]["first_request"] == "sent"
    assert host.lab._active["state"] == "complete" and host.lab._active["kind"] == "actor"
    assert host._held is None
    view = host.state(NAME)
    assert view["state"] == "asleep" and view["held"] is None and view["pending"] == []
    assert view["totals"]["wakes"] == 1 and view["totals"]["calls_sent"] == 2 and view["totals"]["calls_replayed"] == 0


def test_asleep_holds_nothing_and_the_next_wake_reads_an_edit_made_on_disk(data, host, loopback):
    fake, _url = loopback
    made(data)
    fake.script = queue(*WAKE_1)
    host.send(NAME, EXAMPLE["message"], wake=True)
    finish(host)
    # Between wakes the host keeps no actor state: only an empty hold and its settings.
    assert host._held is None and host.held() is None
    memory = actor_state.read(data, NAME, "memory.json")
    memory["shed-key"] = {"text": "the shed key is under the blue pot", "set_by": None, "at": T0.isoformat()}
    actor_state.write(data, NAME, "memory.json", memory)
    fake.script = queue(reply("Noted."))
    host.send(NAME, "Where is the shed key?", wake=True)
    finish(host)
    assert "the shed key is under the blue pot" in fake.chats[-1]["messages"][0]["content"]


@pytest.mark.parametrize("point, sent_before", [("call:1", 1), ("call:2", 2), ("effect_key", 3), ("effect_done", 3)])
def test_a_chosen_crash_kills_the_process_and_the_next_wake_carries_on(data, host, loopback, point, sent_before):
    fake, _url = loopback
    made(data)
    fake.script = by_request(WAKE_2)
    host.send(NAME, QUESTION, wake=True, crash_at=point)
    wake = finish(host)
    assert (wake["outcome"], wake["signal"], wake["signal_name"], wake["report"]) == ("crashed", 9, "SIGKILL", None)
    assert group_gone(wake["pid"]) and len(fake.chats) == sent_before
    view = host.state(NAME)
    assert view["state"] == "crashed" and view["pending"] == ["000001"] and view["open_turn"]["attempt"] == 1
    assert any(f["file"] == "journal" for f in view["files"])
    # The agents lab's list says what is true of the turn's run: interrupted, not running.
    record = store.load_record(data, view["open_turn"]["run_id"])
    assert record["state"] == "interrupted" and "SIGKILL" in record["ended_detail"]
    second = host.wake(NAME)
    assert second["wake"]["n"] == 2
    wake = finish(host)
    assert wake["outcome"] == "slept"
    [turn] = wake["report"]["turns"]
    assert (turn["state"], turn["attempt"]) == ("handled", 2) and turn["sent"] + turn["replayed"] >= 4 - sent_before
    assert len(fake.chats) == 4
    assert actor_state.read(data, NAME, "board.txt") == [f"{BOARD_LINE}  [key {NAME}/1/t4]"]
    assert wake["report"]["measures"]["first_request"] == "replayed"


def test_stop_the_process_now_during_a_model_call_resends_that_call(data, host, loopback):
    # Review focus 1: the call Ollama was answering has no journal entry, so the next wake
    # sends it again and counts it as sent, never replayed.
    fake, _url = loopback
    made(data)
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request(WAKE_2, block_at=2, entered=entered, release=release)
    host.send(NAME, QUESTION, wake=True)
    try:
        assert entered.wait(WAIT)
        pid = host.held()["pid"]
        assert pid and host.state(NAME)["state"] == "awake"
        host.stop(NAME)
        wake = finish(host)
    finally:
        release.set()
    assert wake["outcome"] == "stopped" and wake["signal"] in (signal.SIGTERM, signal.SIGKILL) and group_gone(pid)
    assert host.lab._active["state"] == "stopped"
    view = host.state(NAME)
    assert view["state"] == "crashed" and view["open_turn"]["state"] == "open"
    fake.script = by_request(WAKE_2)
    host.wake(NAME)
    wake = finish(host)
    [turn] = wake["report"]["turns"]
    assert (turn["state"], turn["replayed"], turn["sent"]) == ("handled", 1, 3)
    assert len(fake.chats) == 5  # call 2 twice: once killed while Ollama answered, once again


def test_a_message_left_during_a_wake_after_its_last_mailbox_read_waits_for_the_next(data, host, loopback):
    # Review focus 2: a wake handles at most four messages. A fifth, left while the fourth
    # turn's call is being answered, comes after the wake's last mailbox read.
    fake, _url = loopback
    made(data)
    for k in range(1, 4):
        host.send(NAME, f"message {k}", wake=False)
    entered, release = threading.Event(), threading.Event()

    def script(body):
        if body["messages"][-1]["content"] == "message 4":
            entered.set()
            release.wait(WAIT)
        return reply(f"reply to {body['messages'][-1]['content']}")

    fake.script = script
    host.send(NAME, "message 4", wake=True)
    try:
        assert entered.wait(WAIT)
        left = host.send(NAME, "message 5", wake=False)
        assert left["wake"] is None and left["message"] == "000005"
    finally:
        release.set()
    wake = finish(host)
    assert [t["message"] for t in wake["report"]["turns"]] == ["000001", "000002", "000003", "000004"]
    assert host.state(NAME)["pending"] == ["000005"]
    host.wake(NAME)
    wake = finish(host)
    assert [t["message"] for t in wake["report"]["turns"]] == ["000005"]
    contents = [c["messages"][-1]["content"] for c in fake.chats]
    assert contents.count("message 5") == 1 and host.state(NAME)["pending"] == []


def test_timers_survive_a_new_host_and_fire_nothing(data, host, loopback):
    fake, _url = loopback
    made(data)
    fake.script = queue(*WAKE_1)
    host.send(NAME, EXAMPLE["message"], wake=True)
    finish(host)
    requests = list(fake.requests)
    later = datetime.now(UTC) + timedelta(minutes=3)
    restarted = ActorHost(data, AgentsLab(data), now=lambda: later)  # a lab started again on the same folder
    restarted.settle_left_awake()
    [timer] = restarted.state(NAME)["timers"]
    assert timer["status"] == "due" and timer["due_for_s"] > 0
    assert restarted.actors()[0]["due"] == 1
    assert fake.requests == requests  # nothing was sent by starting again or reading
    fake.script = queue(*WAKE_2)
    delivered = restarted.deliver(NAME)
    assert delivered["delivered"] == ["000002"] and delivered["wake"]["trigger"] == "timer"
    finish(restarted)
    assert actor_turn.check_example(data, NAME)["passed"]
    [timer] = restarted.state(NAME)["timers"]
    assert timer["status"] == "delivered" and timer["late_s"] > 0


def test_a_wake_left_by_a_stopped_lab_and_an_orphan_lock(data, host, loopback):
    # Review focus 3.
    fake, _url = loopback
    made(data)
    host.send(NAME, "Hello.", wake=False)
    actor_state.write(data, NAME, "wakes.json", [{"n": 1, "id": "a" * 32, "trigger": "message", "crash_at": None,
                                                  "model": MODEL, "started_at": T0.isoformat(), "ended_at": None,
                                                  "pid": None, "outcome": None}])
    view = host.state(NAME)
    assert view["wakes"][0]["outcome"] == "ended_with_lab" and view["totals"]["end_unknown"] == 1
    held = actor_state.take_lock(data, NAME)
    actor_state.note_holder(held, {"pid": 4242})
    try:
        host.settle_left_awake()  # the lock is held: left alone
        assert actor_state.read(data, NAME, "wakes.json")[0]["outcome"] is None
        view = host.state(NAME)
        assert view["state"] == "locked" and view["lock"] == {"held_by_other_process": True, "pid": 4242}
        with pytest.raises(LabError) as caught:
            host.wake(NAME)
        assert caught.value.code == "actor_locked" and "4242" in caught.value.message
        assert fake.chats == [] and host.held() is None
    finally:
        held.close()
    host.settle_left_awake()
    assert actor_state.read(data, NAME, "wakes.json")[0]["outcome"] == "ended_with_lab"
    fake.script = queue(reply("Hello to you."))
    host.wake(NAME)
    assert finish(host)["outcome"] == "slept"


ORPHAN_PARENT = """
import json, os, struct, subprocess, sys, time
env = json.loads(sys.argv[1])
child = subprocess.Popen([sys.executable, "-B", "-P", "-m", "modellab.agents.actor_worker"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, start_new_session=True)
assert child.stdout.read(len(b"actor-ready\\n")) == b"actor-ready\\n"
request = json.dumps({"version": 1, "data_dir": sys.argv[2], "actor": sys.argv[3], "crash_at": None,
                      "parent": os.getpid()}).encode()
child.stdin.write(struct.pack(">I", len(request)) + request)
child.stdin.flush()
print(child.pid, flush=True)
time.sleep(600)
"""


def test_an_orphaned_wake_ends_itself_before_it_writes_again(data, loopback):
    # The lab that started a wake is killed while Ollama answers: the wake's process sees
    # its parent gone and ends at once, so the answer is never journalled.
    fake, url = loopback
    made(data)
    actor_state.post(data, NAME, {"kind": "message", "text": "Hello.", "at": T0.isoformat()})
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request([reply("Hello to you.")], block_at=1, entered=entered, release=release)
    parent = subprocess.Popen([sys.executable, "-c", ORPHAN_PARENT, json.dumps(child_env(url)), str(data), NAME],
                              stdout=subprocess.PIPE, env=child_env(url))
    try:
        worker = int(parent.stdout.readline())
        assert entered.wait(WAIT)
        parent.kill()
        parent.wait()
        deadline = time.monotonic() + WAIT
        while not group_gone(worker):
            assert time.monotonic() < deadline, "the orphaned wake did not end"
            time.sleep(0.02)
    finally:
        release.set()
        parent.kill()
        parent.wait()
        parent.stdout.close()
    [turn] = actor_state.read(data, NAME, "turns.json")
    record = store.load_record(data, turn["run_id"])
    assert turn["state"] == "open" and record["calls"] == [] and actor_state.lock_holder(data, NAME) is None
    assert TurnJournal.load(data, turn["run_id"]).entries == []


def test_one_wake_at_a_time_across_the_lab(data, host, loopback):
    fake, _url = loopback
    made(data)
    actor_state.create(data, "seed-keeper", MODEL, T0.isoformat())
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request([reply("Hello to you.")], block_at=1, entered=entered, release=release)
    host.send(NAME, "Hello.", wake=False)
    host.send("seed-keeper", "Hello.", wake=False)
    results, barrier = [], threading.Barrier(2)

    def press():
        barrier.wait()
        try:
            results.append(host.wake(NAME)["wake"]["n"])
        except LabError as error:
            results.append(error.code)

    pressing = [threading.Thread(target=press) for _ in range(2)]
    for thread in pressing:
        thread.start()
    for thread in pressing:
        thread.join(WAIT)
    try:
        assert sorted(results, key=str) == sorted([1, "actor_awake"], key=str)
        assert entered.wait(WAIT)
        for call in (lambda: host.wake(NAME), lambda: host.send(NAME, "again", wake=True),
                     lambda: host.wake("seed-keeper"), lambda: host.lab.start(kind="pattern", task_id="plants-total",
                     pattern="tool_loop", model="qwen3:1.7b", digest="d" * 64, repeats=1, num_ctx=4096, budget=6,
                     overflow="refuse")):
            with pytest.raises(LabError) as caught:
                call()
            assert caught.value.code in ("actor_awake", "agents_busy")
        assert len(actor_state.read(data, NAME, "wakes.json")) == 1
        assert actor_state.mailbox(data, NAME)[-1]["text"] == "Hello."  # the refused Send and wake left nothing
    finally:
        release.set()
    finish(host)
    host.lab._active = {"state": "running", "kind": "pattern"}  # another agents run going
    with pytest.raises(LabError) as caught:
        host.wake("seed-keeper")
    assert caught.value.code == "agents_busy"


def test_the_wake_needs_the_attestation_the_model_and_whole_files_and_sends_nothing_otherwise(data, host, loopback,
                                                                                            monkeypatch):
    fake, url = loopback
    made(data)
    host.send(NAME, "Hello.", wake=False)
    monkeypatch.delenv("MODELLAB_OLLAMA_LOCAL_ONLY")
    with pytest.raises(LabError) as caught:
        host.wake(NAME)
    assert caught.value.code == "ollama_local_only" and fake.requests == []
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    (data / "agents" / "actors" / NAME / "memory.json").write_text("not json")
    with pytest.raises(LabError) as caught:
        host.wake(NAME)
    assert caught.value.code == "actor_state_damaged" and "memory.json" in caught.value.message and fake.requests == []
    view = host.state(NAME)
    assert view["state"] == "damaged" and [f["damaged"] for f in view["files"] if f["name"] == "memory.json"] == [True]
    (data / "agents" / "actors" / NAME / "memory.json").write_text("{}")
    fake.models = ["qwen3:0.6b"]
    with pytest.raises(LabError) as caught:
        host.wake(NAME)
    assert caught.value.code == "ollama_model_missing" and fake.chats == []
    fake.models = [{"name": "qwen3:1.7b", "model": "qwen3:1.7b", "digest": "e" * 64, "size": 1, "details": {}}]
    with pytest.raises(LabError) as caught:
        host.wake(NAME)
    assert caught.value.code == "ollama_model_changed" and fake.chats == [] and host.held() is None
    assert actor_state.read(data, NAME, "wakes.json") == []


def test_an_unfinished_turn_begun_with_another_model_is_refused_with_the_reason(data, host, loopback):
    fake, _url = loopback
    made(data)
    fake.script = by_request(WAKE_2)
    host.send(NAME, QUESTION, wake=True, crash_at="call:1")
    finish(host)
    run_id = host.state(NAME)["open_turn"]["run_id"]
    record = store.load_record(data, run_id)
    record["model"] = {**record["model"], "digest": "e" * 64}
    store.save_record(data, record)
    chats = len(fake.chats)
    with pytest.raises(LabError) as caught:
        host.wake(NAME)
    assert caught.value.code == "ollama_model_changed" and "unfinished turn" in caught.value.message
    assert len(fake.chats) == chats
    discarded = host.discard(NAME)
    assert discarded["discarded"] == "000001" and discarded["actor"]["pending"] == []
    assert discarded["actor"]["mailbox"][0]["status"] == "discarded" and store.load_record(data, run_id)["ended"] == "discarded"


def test_the_child_gets_the_minimal_environment_and_loopback_ollama_only(data, host, loopback, monkeypatch):
    _fake, url = loopback
    env = host._child_env()
    assert env == {**child_exchange.lab_environment(), "MODELLAB_OLLAMA_URL": url, "MODELLAB_OLLAMA_LOCAL_ONLY": "1"}
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", "http://example.com:11434")
    with pytest.raises(LabError):
        host._child_env()


def test_nothing_is_sent_by_create_leave_a_message_reading_or_starting_again(data, host, loopback):
    fake, _url = loopback
    host.create(NAME, "qwen3:1.7b", "d" * 64)
    host.send(NAME, "Hello.", wake=False)
    host.state(NAME)
    host.actors()
    host.file(NAME, "actor.json")
    host.file(NAME, "mailbox-000001")
    host.check(NAME)
    ActorHost(data, AgentsLab(data)).settle_left_awake()
    assert fake.requests == [] and fake.chats == []
    assert actor_state.lock_holder(data, NAME) is None and not (data / "agents" / "actors" / NAME / ".lock").exists()


def test_a_killed_turn_run_is_ignored_by_left_running_and_resume(data, host, loopback):
    fake, _url = loopback
    made(data)
    fake.script = by_request(WAKE_2)
    host.send(NAME, QUESTION, wake=True, crash_at="call:2")
    finish(host)
    run_id = host.state(NAME)["open_turn"]["run_id"]
    lab = AgentsLab(data)
    [row], total = lab.runs()
    assert (row["id"], row["kind"], row["state"], total) == (run_id, "actor", "interrupted", 1) and "left_running" not in row
    record = store.load_record(data, run_id)
    store.save_record(data, {**record, "state": "running"})  # as a killed lab would leave it
    assert "left_running" not in lab.record(run_id)
    with pytest.raises(LabError) as caught:
        lab.resume(run_id, True)
    assert caught.value.code == "agents_not_resumable" and len(fake.chats) == 2
    host.settle_left_awake()
    assert store.load_record(data, run_id)["state"] == "interrupted"
