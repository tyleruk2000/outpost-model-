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
from pathlib import Path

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


def finish(host, name=NAME):
    """Wait for the running wake's thread (the event it ends with), then check nothing is held."""
    with host.lab._lock:
        held = host._held
    if held is not None:
        held["thread"].join(WAIT)
        assert not held["thread"].is_alive(), "the wake did not end"
    assert host.held() is None
    return actor_state.read(host.data_dir, name, "wakes.json")[-1]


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


@pytest.mark.parametrize(("settled", "unknown", "asleep"), [(None, 30.0, 67.0), (40, 20.0, 77.0)])
def test_a_wake_with_no_recorded_end_is_counted_neither_awake_nor_asleep(data, settled, unknown, asleep):
    # Wake 2 was left open by a lab that stopped: from its start to when its end is next
    # bounded (the lab's start settling it, else the next wake's start) is not known.
    made(data)
    at = lambda s: (T0 + timedelta(seconds=s)).isoformat()  # noqa: E731
    open_wake = {"n": 2, "id": "b" * 32, "trigger": "message", "crash_at": None, "model": MODEL, "started_at": at(20),
                 "ended_at": None, "pid": None, "outcome": None if settled is None else "ended_with_lab",
                 **({} if settled is None else {"settled_at": at(settled)})}
    actor_state.write(data, NAME, "wakes.json", [
        {"n": 1, "id": "a" * 32, "trigger": "message", "crash_at": None, "model": MODEL, "started_at": at(10),
         "ended_at": at(12), "pid": 1, "outcome": "slept"},
        open_wake,
        {"n": 3, "id": "c" * 32, "trigger": "wake", "crash_at": None, "model": MODEL, "started_at": at(50),
         "ended_at": at(51), "pid": 3, "outcome": "slept"}])
    totals = ActorHost(data, AgentsLab(data), now=lambda: T0 + timedelta(seconds=100)).state(NAME)["totals"]
    assert (totals["end_unknown"], totals["awake_s"], totals["unknown_s"], totals["asleep_s"]) == (1, 3.0, unknown, asleep)
    # The last wake open: not known up to now.
    actor_state.write(data, NAME, "wakes.json", [{k: v for k, v in open_wake.items() if k != "settled_at"} | {"outcome": None}])
    totals = ActorHost(data, AgentsLab(data), now=lambda: T0 + timedelta(seconds=100)).state(NAME)["totals"]
    assert (totals["awake_s"], totals["unknown_s"], totals["asleep_s"]) == (0.0, 80.0, 20.0)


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


HOLDER = """
import fcntl, json, os, sys
handle = open(sys.argv[1], "ab")
fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
handle.write(json.dumps({"pid": os.getpid()}).encode())
handle.flush()
print("held", flush=True)
sys.stdin.read()
"""


def test_a_lock_left_by_a_killed_process_is_found_free_by_trying_it(data, host, loopback):
    # The operating system releases a flock when its process dies: the file stays, with the
    # dead process's id in it, and the lab finds the lock free by trying it, not by the id.
    fake, _url = loopback
    made(data)
    host.send(NAME, "Hello.", wake=False)
    lock_file = data / "agents" / "actors" / NAME / ".lock"
    holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(lock_file)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert holder.stdout.readline() == b"held\n"
        assert host.state(NAME)["lock"] == {"held_by_other_process": True, "pid": holder.pid}
        holder.kill()
        holder.wait()
    finally:
        holder.kill()
        holder.wait()
        holder.stdin.close()
        holder.stdout.close()
    assert json.loads(lock_file.read_bytes())["pid"] == holder.pid  # the stale id is still written there
    assert host.state(NAME)["lock"] == {"held_by_other_process": False, "pid": None}
    fake.script = queue(reply("Hello to you."))
    host.wake(NAME)
    wake = finish(host)
    assert wake["outcome"] == "slept" and json.loads(lock_file.read_bytes())["pid"] == wake["pid"]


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


# ---- task 2.4: the routes ----

URL = "/api/agents/actors"


@pytest.fixture
def routed(lab, loopback):
    fake, _url = loopback
    yield lab, fake
    lab.app.state.actors.shutdown()


def finish_route(lab):
    finish(lab.app.state.actors)
    return lab.client.get(f"{URL}/{NAME}").json()


def test_the_routes_states_from_no_actors_to_asleep_awake_crashed_and_damaged(routed):
    lab, fake = routed
    empty = lab.client.get(URL).json()
    assert empty["actors"] == [] and empty["held"] is None
    assert empty["crash_points"] == ["call:1", "call:2", "effect_key", "effect_done"]
    assert empty["limits"]["actors"] == 8 and empty["limits"]["timers"] == 16 and empty["limits"]["wake_seconds"] == 900
    assert empty["example"]["actor"] == NAME
    made_reply = lab.client.post(URL, json={"name": NAME, "model": "qwen3:1.7b", "digest": "d" * 64})
    assert made_reply.status_code == 201 and made_reply.json()["state"] == "asleep"
    view = lab.client.get(f"{URL}/{NAME}").json()
    assert view["held"] is None and view["files"][0] == {**view["files"][0], "name": "actor.json", "damaged": False}
    left = lab.client.post(f"{URL}/{NAME}/messages", json={"text": QUESTION, "wake": False})
    assert left.status_code == 201 and left.json()["wake"] is None and left.json()["actor"]["pending"] == ["000001"]
    assert fake.requests == []
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request(WAKE_2, block_at=2, entered=entered, release=release)
    woke = lab.client.post(f"{URL}/{NAME}/wake", json={"crash_at": None})
    try:
        assert woke.status_code == 202 and woke.json()["wake"]["trigger"] == "wake"
        assert entered.wait(WAIT)
        awake = lab.client.get(f"{URL}/{NAME}").json()
        assert awake["state"] == "awake" and awake["held"]["pid"] and awake["held"]["wake"] == 1
        assert lab.client.get(URL).json()["held"]["name"] == NAME
        busy = lab.client.post(f"{URL}/{NAME}/wake", json={})
        assert busy.status_code == 409 and busy.json()["error"]["code"] == "actor_awake"
        assert lab.client.delete(f"{URL}/{NAME}/process").status_code == 200
        stopped = finish_route(lab)  # the process is gone before the held call is answered
    finally:
        release.set()
    assert stopped["state"] == "crashed" and stopped["wakes"][-1]["outcome"] == "stopped"
    assert stopped["open_turn"]["state"] == "open" and stopped["pending"] == ["000001"]
    assert stopped["wakes"][-1]["signal_name"] in ("SIGTERM", "SIGKILL")
    assert lab.client.get(f"{URL}/{NAME}/files/journal").status_code == 200
    fake.script = by_request(WAKE_2)
    lab.client.post(f"{URL}/{NAME}/wake", json={"crash_at": "effect_done"})  # the first attempt is over: no crash
    slept = finish_route(lab)
    assert slept["state"] == "asleep" and slept["wakes"][-1]["outcome"] == "slept"
    lab.client.post(f"{URL}/{NAME}/messages", json={"text": QUESTION, "wake": True, "crash_at": "call:1"})
    crashed = finish_route(lab)
    assert crashed["state"] == "crashed"
    assert (crashed["wakes"][-1]["outcome"], crashed["wakes"][-1]["signal"], crashed["wakes"][-1]["signal_name"]) == \
        ("crashed", 9, "SIGKILL")
    (lab.app.state.agents.data_dir / "agents" / "actors" / NAME / "memory.json").write_text("not json")
    damaged = lab.client.get(f"{URL}/{NAME}").json()
    assert damaged["state"] == "damaged" and damaged["damaged"] == ["memory.json"]
    assert [f["damaged"] for f in damaged["files"] if f["name"] == "memory.json"] == [True]
    assert lab.client.get(URL).json()["actors"][0]["state"] == "damaged"
    refused = lab.client.post(f"{URL}/{NAME}/wake", json={})
    assert refused.status_code == 409 and refused.json()["error"]["code"] == "actor_state_damaged"


def test_the_routes_refuse_what_is_not_allowed_before_building_a_path(routed, tmp_path):
    lab, fake = routed
    for bad in ("Greenhouse", "a", "-x", "x" * 33, "%2e%2e", "a.b", "a_b"):
        assert lab.client.get(f"{URL}/{bad}").status_code in (404, 422), bad
        assert lab.client.post(f"{URL}/{bad}/wake", json={}).status_code in (404, 422), bad
    created = lab.client.post(URL, json={"name": "Greenhouse", "model": "qwen3:1.7b", "digest": "d" * 64})
    assert created.status_code == 422
    assert lab.client.post(URL, json={"name": NAME, "model": "qwen3:1.7b", "digest": "d" * 64, "extra": 1}).status_code == 422
    assert lab.client.get(f"{URL}/{NAME}").json()["error"]["code"] == "actor_missing"
    lab.client.post(URL, json={"name": NAME, "model": "qwen3:1.7b", "digest": "d" * 64})
    again = lab.client.post(URL, json={"name": NAME, "model": "qwen3:1.7b", "digest": "d" * 64})
    assert again.status_code == 409 and again.json()["error"]["code"] == "actor_exists"
    for k in range(7):
        lab.client.post(URL, json={"name": f"actor-{k}", "model": "qwen3:1.7b", "digest": "d" * 64})
    full = lab.client.post(URL, json={"name": "one-too-many", "model": "qwen3:1.7b", "digest": "d" * 64})
    assert full.status_code == 409 and full.json()["error"]["code"] == "actor_limit"
    too_long = lab.client.post(f"{URL}/{NAME}/messages", json={"text": "x" * 501, "wake": False})
    assert too_long.status_code == 422
    assert lab.client.post(f"{URL}/{NAME}/messages", json={"text": "hi", "wake": False, "crash_at": "later"}).status_code == 422
    for path in ("../actor.json", "mailbox-1", "mailbox-000099", "journal", ".lock", "record.json"):
        assert lab.client.get(f"{URL}/{NAME}/files/{path}").status_code in (404, 422), path
    shown = lab.client.get(f"{URL}/{NAME}/files/actor.json")
    assert shown.status_code == 200 and shown.headers["content-type"] == "text/plain; charset=utf-8"
    assert json.loads(shown.content)["name"] == NAME
    for method, path, code in (("post", "deliver", "actor_nothing_due"), ("post", "wake", "actor_nothing_waiting"),
                               ("delete", "process", "actor_asleep"), ("post", "discard", "actor_no_open_turn")):
        reply_ = getattr(lab.client, method)(f"{URL}/{NAME}/{path}", **({"json": {}} if method == "post" else {}))
        assert reply_.status_code == 409 and reply_.json()["error"]["code"] == code, (path, reply_.text)
    check = lab.client.get(f"{URL}/{NAME}/check").json()
    assert check["passed"] is False and {c["name"] for c in check["checks"]} == {"memory", "timers", "board"}
    assert fake.requests == []  # every refusal above came before Ollama was asked anything


def test_opening_every_route_with_get_sends_nothing(routed):
    lab, fake = routed
    lab.client.post(URL, json={"name": NAME, "model": "qwen3:1.7b", "digest": "d" * 64})
    lab.client.post(f"{URL}/{NAME}/messages", json={"text": "Hello.", "wake": False})
    for path in ("", f"/{NAME}", f"/{NAME}/check", f"/{NAME}/files/actor.json", f"/{NAME}/files/mailbox-000001"):
        assert lab.client.get(f"{URL}{path}").status_code == 200, path
    # A file the actor has not written yet is not there (its state row says bytes: null).
    assert lab.client.get(f"{URL}/{NAME}/files/memory.json").status_code == 404
    assert lab.client.get("/api/agents").status_code == 200
    assert fake.requests == []


def test_starting_the_lab_with_a_timer_due_and_a_wake_left_open_sends_nothing(data, loopback):
    from conftest import running_lab

    fake, _url = loopback
    made(data)
    actor_state.post(data, NAME, {"kind": "message", "text": "Hello.", "at": T0.isoformat()})
    actor_state.write(data, NAME, "timers.json", [{"id": f"{NAME}/1/t1", "minutes": "1", "note": "water",
                                                   "set_at": T0.isoformat(), "due_at": T0.isoformat()}])
    actor_state.write(data, NAME, "wakes.json", [{"n": 1, "id": "b" * 32, "trigger": "message", "crash_at": None,
                                                  "model": MODEL, "started_at": T0.isoformat(), "ended_at": None,
                                                  "pid": None, "outcome": None}])
    with running_lab(data) as lab:
        view = lab.client.get(f"{URL}/{NAME}").json()
        assert view["timers"][0]["status"] == "due" and view["pending"] == ["000001"]
        assert view["wakes"][0]["outcome"] == "ended_with_lab" and view["wakes"][0]["ended_at"] is None
        assert actor_state.read(data, NAME, "wakes.json")[0]["outcome"] == "ended_with_lab"  # recorded at the start
        assert fake.requests == []


def test_turn_runs_are_listed_by_the_agents_lab_and_refused_by_the_courses_loop_view(routed):
    lab, fake = routed
    lab.client.post(URL, json={"name": NAME, "model": "qwen3:1.7b", "digest": "d" * 64})
    fake.script = queue(reply("Hello to you."))
    lab.client.post(f"{URL}/{NAME}/messages", json={"text": "Hello.", "wake": True})
    view = finish_route(lab)
    run_id = view["turns"][0]["run_id"]
    runs = lab.client.get("/api/agents").json()["runs"]
    assert [(r["id"], r["kind"], r["pattern"], r["state"]) for r in runs] == [(run_id, "actor", "actor_turn", "complete")]
    assert lab.client.get(f"/api/agents/runs/{run_id}").json()["actor"]["name"] == NAME
    assert lab.client.post("/api/courses/agent-loop", json={"run_id": run_id}).status_code in (404, 409, 422)
    resumed = lab.client.post(f"/api/agents/runs/{run_id}/resume", json={"journal": True})
    assert resumed.status_code == 409 and resumed.json()["error"]["code"] == "agents_not_resumable"


# ---- the web test fixture (for the tab and its end-to-end spec) ----

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "agents" / "actorFixture.json"
FIXTURE_ABOUT = ("Made by the lab's own server code (server/tests/test_agents_actor_process.py, "
                 "test_the_web_fixture_is_made_by_the_server_against_the_fake) against the tests' scripted fake "
                 "Ollama on a loopback port: not a real model's output. Each wake ran as a real child process; the "
                 "crash is a real SIGKILL and the stop a real kill of the process group. Times, process ids and "
                 "durations are from the machine that made it. Remake it with MODELLAB_WRITE_ACTOR_FIXTURE=1 (it waits "
                 "about two minutes, in real time, for the timer to be due).")


def _fixture_run(lab, fake, *, wait_for_timer: bool) -> dict:
    """The worked example through the routes: wake 1, deliver the timer with a crash after the
    line is written, wake to carry on, the check; and a second actor stopped during a call."""
    get = lambda path="": lab.client.get(f"{URL}{path}").json()  # noqa: E731
    out = {"about": FIXTURE_ABOUT, "made_with": "scripted fake Ollama", "real_model": False}
    out["empty"] = get()
    lab.client.post(URL, json={"name": NAME, "model": "qwen3:1.7b", "digest": "d" * 64})
    out["created"] = get(f"/{NAME}")
    lab.client.post(f"{URL}/{NAME}/messages", json={"text": EXAMPLE["message"], "wake": False})
    out["left_in_mailbox"] = get(f"/{NAME}")
    fake.script = by_request(WAKE_1)
    lab.client.post(f"{URL}/{NAME}/wake", json={"crash_at": None})
    out["after_wake_1"] = finish_route(lab)
    if wait_for_timer:
        due = datetime.fromisoformat(out["after_wake_1"]["timers"][0]["due_at"])
        threading.Event().wait(max((due - datetime.now(UTC)).total_seconds() + 0.5, 0))
        out["timer_due"] = get(f"/{NAME}")
    fake.script = by_request(WAKE_2)
    if wait_for_timer:
        lab.client.post(f"{URL}/{NAME}/deliver", json={"crash_at": "effect_done"})
    else:  # the shape check: no timer is due yet, so the timer's message is left by hand
        lab.client.post(f"{URL}/{NAME}/messages", json={"text": QUESTION, "wake": True, "crash_at": "effect_done"})
    out["crashed"] = finish_route(lab)
    lab.client.post(f"{URL}/{NAME}/wake", json={"crash_at": None})
    out["carried_on"] = finish_route(lab)
    out["check"] = get(f"/{NAME}/check")
    out["files"] = {f["file"]: lab.client.get(f"{URL}/{NAME}/files/{f['file']}").text
                    for f in out["carried_on"]["files"] if f["bytes"] is not None}
    out["runs"] = {t["run_id"]: lab.client.get(f"/api/agents/runs/{t['run_id']}").json() for t in out["carried_on"]["turns"]}
    other = "seed-keeper"
    lab.client.post(URL, json={"name": other, "model": "qwen3:1.7b", "digest": "d" * 64})
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request(WAKE_2, block_at=2, entered=entered, release=release)
    lab.client.post(f"{URL}/{other}/messages", json={"text": QUESTION, "wake": True})
    try:
        assert entered.wait(WAIT)
        out["awake"] = get(f"/{other}")
        lab.client.delete(f"{URL}/{other}/process")
        finish(lab.app.state.actors)  # the process is gone before the held call is answered
    finally:
        release.set()
    out["stopped"] = get(f"/{other}")
    out["overview"] = get()
    return out


def test_the_web_fixture_is_made_by_the_server_against_the_fake(routed):
    lab, fake = routed
    write = os.environ.get("MODELLAB_WRITE_ACTOR_FIXTURE") == "1"
    made_now = _fixture_run(lab, fake, wait_for_timer=write)
    assert made_now["check"]["passed"] is write  # without the real wait the board line is not the timer's
    assert made_now["crashed"]["wakes"][-1]["signal_name"] == "SIGKILL"
    assert made_now["stopped"]["wakes"][-1]["outcome"] == "stopped" and made_now["stopped"]["state"] == "crashed"
    if write:
        FIXTURE.write_text(json.dumps(made_now, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == FIXTURE_ABOUT and saved["real_model"] is False and saved["check"]["passed"] is True
    assert saved["crashed"]["state"] == "crashed" and saved["stopped"]["state"] == "crashed"
    for key in ("created", "after_wake_1", "crashed", "carried_on", "stopped", "awake"):
        assert set(saved[key]) == set(made_now[key]), key
        assert set(saved[key]["totals"]) == set(made_now[key]["totals"]), key
    assert set(saved["overview"]) == set(made_now["overview"])
    assert set(saved["carried_on"]["wakes"][-1]) == set(made_now["carried_on"]["wakes"][-1])


# ---- review of phase 2: kills from outside, two processes, the lab's own stop, links ----


def _outcome_files(data, name):
    """What a wake leaves that the lesson compares: the board (keys without the actor's name),
    the conversation's words, the memory's texts, the timers' notes and the turns' states."""
    board = [line.replace(name, "<actor>") for line in actor_state.read(data, name, "board.txt")]
    conversation = [(m["role"], m["content"]) for m in actor_state.read(data, name, "conversation.json")]
    memory = sorted((k, v["text"]) for k, v in actor_state.read(data, name, "memory.json").items())
    timers = sorted(t["note"] for t in actor_state.read(data, name, "timers.json"))
    turns = [(t["message"], t["state"]) for t in actor_state.read(data, name, "turns.json")]
    return board, conversation, memory, timers, turns


@pytest.mark.parametrize("script, block_at", [(WAKE_2, 1), (WAKE_2, 2), (WAKE_2, 3), (WAKE_2, 4), (WAKE_1, 2)])
def test_a_wake_killed_from_outside_during_any_call_carries_on_to_what_an_uninterrupted_wake_leaves(
        data, host, loopback, script, block_at):
    # SIGKILL sent by pid from outside the lab while Ollama answers call `block_at`: the wake is
    # recorded as crashed with the signal named, nothing of its group survives, the host holds
    # nothing, and the next wake ends where an uninterrupted wake ends, with the one call that
    # was never journalled sent a second time and no effect applied twice.
    fake, _url = loopback
    text = QUESTION if script is WAKE_2 else EXAMPLE["message"]
    made(data)
    actor_state.create(data, "ref-keeper", MODEL, T0.isoformat())
    fake.script = by_request(script)
    host.send("ref-keeper", text, wake=True)
    finish(host, "ref-keeper")
    uninterrupted = len(fake.chats)
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request(script, block_at=block_at, entered=entered, release=release)
    host.send(NAME, text, wake=True)
    try:
        assert entered.wait(WAIT)
        pid = host.held()["pid"]
        os.kill(pid, signal.SIGKILL)
        wake = finish(host)
    finally:
        release.set()
    assert (wake["outcome"], wake["signal"], wake["signal_name"], wake["crash_at"]) == ("crashed", 9, "SIGKILL", None)
    assert group_gone(pid) and host._held is None and host.lab._active["state"] == "complete"
    view = host.state(NAME)
    assert view["state"] == "crashed" and view["pending"] == ["000001"]
    assert store.load_record(data, view["open_turn"]["run_id"])["state"] == "interrupted"
    fake.script = by_request(script)
    host.wake(NAME)
    wake = finish(host)
    [turn] = wake["report"]["turns"]
    assert (wake["outcome"], turn["state"], turn["attempt"]) == ("slept", "handled", 2)
    assert (turn["replayed"], turn["sent"]) == (block_at - 1, len(script) - block_at + 1)
    assert len(fake.chats) == 2 * uninterrupted + 1  # the reference, this turn, and the one unjournalled call
    assert _outcome_files(data, NAME) == _outcome_files(data, "ref-keeper")


def test_two_processes_for_one_actor_never_run_together(data, loopback):
    # Two wake processes started at once for one actor: one takes the lock and runs; the other
    # finds it held, reports locked and touches nothing. Only one chat is sent.
    fake, url = loopback
    made(data)
    actor_state.post(data, NAME, {"kind": "message", "text": "Hello.", "at": T0.isoformat()})
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request([reply("Hello to you.")], block_at=1, entered=entered, release=release)
    results, barrier = [], threading.Barrier(2)

    def start():
        barrier.wait()
        results.append(run_worker(data, url))

    workers = [threading.Thread(target=start) for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        deadline = time.monotonic() + WAIT
        while not results:  # the one that found the lock held ends first; the other waits on its call
            assert time.monotonic() < deadline, "neither process ended"
            time.sleep(0.02)
        assert results[0]["outcome"] == "locked", json.dumps(results)
        # The holder is still held at its call (release is not set), but it may not have got
        # there yet: the locked process can end first (seen 1 run in 17, 26 December 2026).
        assert entered.wait(WAIT), "the process holding the lock never made its call"
    finally:
        release.set()
        for worker in workers:
            worker.join(WAIT)
    assert sorted(r["outcome"] for r in results) == ["locked", "slept"]
    assert len(fake.chats) == 1 and [t["state"] for t in actor_state.read(data, NAME, "turns.json")] == ["handled"]


def _race_for_the_lock(data, barrier, answers):
    barrier.wait(WAIT)
    lock = None
    try:
        lock = actor_state.take_lock(data, NAME)
        answers.put("locked" if lock is None else "took")
    except LabError as refused:
        answers.put(refused.code)
    finally:
        barrier.wait(WAIT)  # the lock is held until both have tried
        if lock is not None:
            lock.close()


def test_two_processes_making_the_lock_file_at_once_find_one_holder_and_never_fail(data):
    # The first lock of an agent makes its .lock. On macOS, when two processes make the same
    # new name at once by its folder's descriptor (openat with O_CREAT), the kernel can answer
    # one of them "no such file" (measured 26 December 2026: about one open in three). The
    # loser must still find the lock held, not report a folder that cannot be locked.
    import multiprocessing

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs fork() to start the racing processes quickly")
    context = multiprocessing.get_context("fork")
    lock_file = data / "agents" / "actors" / NAME / ".lock"
    made(data)
    for _ in range(40):
        lock_file.unlink(missing_ok=True)
        barrier, answers = context.Barrier(2), context.Queue()
        racers = [context.Process(target=_race_for_the_lock, args=(data, barrier, answers)) for _ in range(2)]
        for racer in racers:
            racer.start()
        found = sorted(answers.get(timeout=WAIT) for _ in racers)
        for racer in racers:
            racer.join(WAIT)
        assert found == ["locked", "took"]


def test_a_lock_file_made_by_another_process_during_the_open_is_opened_again(data, monkeypatch):
    # The same answer forced on any system: the open that makes .lock is told "no such file"
    # just after another process made it. take_lock opens it again and holds the lock.
    from modellab.downloads import safefs

    made(data)
    real_open, told = os.open, []

    def open_after_another_made_it(path, flags, mode=0o777, *, dir_fd=None):
        if path == actor_state.LOCK and flags & os.O_CREAT and not told:
            told.append(path)
            os.close(real_open(path, flags, mode, dir_fd=dir_fd))  # the other process's open
            raise FileNotFoundError(2, "No such file or directory")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(safefs.os, "open", open_after_another_made_it)
    lock = actor_state.take_lock(data, NAME)
    assert told and lock is not None
    lock.close()


def test_a_lock_file_whose_folder_is_gone_is_still_refused(data, monkeypatch):
    # Opening again is bounded: an open that keeps answering "no such file" (the agent's
    # folder removed under it) is refused as before, never retried for ever.
    from modellab.downloads import safefs

    made(data)
    real_open, tries = os.open, []

    def never_there(path, flags, mode=0o777, *, dir_fd=None):
        if path == actor_state.LOCK:
            tries.append(path)
            raise FileNotFoundError(2, "No such file or directory")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(safefs.os, "open", never_there)
    with pytest.raises(LabError) as caught:
        actor_state.take_lock(data, NAME)
    assert caught.value.code == "actor_lock_unsupported" and 1 < len(tries) <= 5


def test_the_lab_stopping_ends_a_wake_records_it_and_the_next_lab_carries_on(data, host, loopback):
    # stop_services calls shutdown: the wake's process group is ended and the wake recorded as
    # ended with the lab, with its end known; a lab started again carries the turn on.
    fake, _url = loopback
    made(data)
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request(WAKE_2, block_at=2, entered=entered, release=release)
    host.send(NAME, QUESTION, wake=True)
    try:
        assert entered.wait(WAIT)
        pid = host.held()["pid"]
        host.shutdown()
    finally:
        release.set()
    assert host.held() is None and group_gone(pid)
    wake = actor_state.read(data, NAME, "wakes.json")[-1]
    assert wake["outcome"] == "ended_with_lab" and wake["ended_at"] and wake["signal_name"] in ("SIGTERM", "SIGKILL")
    assert "lab" in wake["error"]["message"]
    restarted = ActorHost(data, AgentsLab(data))
    restarted.settle_left_awake()
    view = restarted.state(NAME)
    assert view["state"] == "crashed" and view["totals"]["end_unknown"] == 0
    assert store.load_record(data, view["open_turn"]["run_id"])["state"] == "interrupted"
    fake.script = by_request(WAKE_2)
    restarted.wake(NAME)
    assert finish(restarted)["outcome"] == "slept"
    assert len(actor_state.read(data, NAME, "board.txt")) == 1


def test_the_agents_lab_stop_ends_a_wake_and_an_actor_stop_never_touches_another_run(data, host, loopback):
    fake, _url = loopback
    made(data)
    entered, release = threading.Event(), threading.Event()
    fake.script = by_request(WAKE_2, block_at=1, entered=entered, release=release)
    host.send(NAME, QUESTION, wake=True)
    try:
        assert entered.wait(WAIT)
        assert host.lab.active()["kind"] == "actor"
        host.lab.stop()  # the agents lab's own Stop
        wake = finish(host)
    finally:
        release.set()
    assert wake["outcome"] == "stopped" and host.lab._active["state"] == "stopped"
    host.lab._active = {"state": "running", "kind": "pattern", "group": "g"}  # an ordinary run going
    host.lab._stop.clear()
    with pytest.raises(LabError) as caught:
        host.stop(NAME)
    assert caught.value.code == "actor_asleep"
    assert host.lab._active["state"] == "running" and not host.lab._stop.is_set()


@pytest.mark.parametrize("where", ["board.txt", "memory.json", "mailbox/000001.json"])
def test_a_link_in_place_of_a_state_file_is_shown_damaged_never_followed(routed, tmp_path, where):
    lab, fake = routed
    lab.client.post(URL, json={"name": NAME, "model": "qwen3:1.7b", "digest": "d" * 64})
    folder = lab.app.state.agents.data_dir / "agents" / "actors" / NAME
    outside = tmp_path / "outside.txt"
    outside.write_text("not the agent's")
    (folder / where).unlink(missing_ok=True)
    os.symlink(outside, folder / where)
    view = lab.client.get(f"{URL}/{NAME}")
    assert view.status_code == 200 and view.json()["state"] == "damaged" and view.json()["damaged"] == [where]
    assert lab.client.get(URL).json()["actors"][0]["state"] == "damaged"
    file_id = where.replace("/", "-").removesuffix(".json") if where.startswith("mailbox") else where
    shown = lab.client.get(f"{URL}/{NAME}/files/{file_id}")
    assert shown.status_code in (404, 409) and "not the agent's" not in shown.text
    assert lab.client.post(f"{URL}/{NAME}/wake", json={}).json()["error"]["code"] in ("actor_state_damaged",
                                                                                      "actor_nothing_waiting")
    preview = lab.client.get(f"/api/deletions/agent-actor/{NAME}").json()
    assert preview["blocked"] is False
    assert lab.client.post(f"/api/deletions/agent-actor/{NAME}", json={"token": preview["token"]}).status_code == 200
    assert outside.read_text() == "not the agent's" and fake.requests == []


def test_a_folder_that_cannot_be_locked_is_refused_in_words_before_anything_is_sent(data, host, loopback, monkeypatch):
    # A data folder on a network or some external drives may not support flock: the lab cannot
    # then make sure one process writes an agent at a time, so it refuses to wake it.
    import errno
    import fcntl

    fake, _url = loopback
    made(data)
    host.send(NAME, "Hello.", wake=False)
    (data / "agents" / "actors" / NAME / ".lock").write_bytes(b"")

    def unsupported(*_args):
        raise OSError(errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(fcntl, "flock", unsupported)
    with pytest.raises(LabError) as caught:
        host.wake(NAME)
    assert caught.value.code == "actor_lock_unsupported" and "lock" in caught.value.message
    assert fake.chats == [] and host.held() is None
    with pytest.raises(LabError) as caught:
        actor_state.take_lock(data, NAME)
    assert caught.value.code == "actor_lock_unsupported"


def test_a_worker_that_cannot_lock_the_folder_reports_it_and_touches_nothing(data, loopback, tmp_path):
    fake, url = loopback
    made(data)
    actor_state.post(data, NAME, {"kind": "message", "text": "Hello.", "at": T0.isoformat()})
    outside = tmp_path / "elsewhere.lock"
    outside.write_bytes(b"")
    os.symlink(outside, data / "agents" / "actors" / NAME / ".lock")
    before = actor_state.sizes(data, NAME)
    report = run_worker(data, url)
    assert report["outcome"] == "failed" and report["error"]["code"] == "actor_lock_unsupported"
    assert fake.requests == [] and actor_state.sizes(data, NAME) == before and outside.read_bytes() == b""
