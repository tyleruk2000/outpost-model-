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

import pytest

from modellab import child_exchange
from modellab.agents import actor_state, actor_worker, store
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
