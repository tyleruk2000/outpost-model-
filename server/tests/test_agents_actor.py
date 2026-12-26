"""An agent that sleeps: the actor's state folder, its turn journal, and the turn and the
wake run in the lab's own process with a scripted fake Ollama (no daemon, no network).

The child process, the host and the routes are tested in ``test_agents_actor_process.py``.
"""

import json
import threading
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from modellab.agents import actor_journal, actor_state, actor_turn, durable, store, tools
from modellab.agents.actor_journal import TurnJournal
from modellab.agents.ollama_tools import AgentOllama
from modellab.errors import LabError
from test_agents import FakeOllama, reply

NAME = "greenhouse-keeper"
MODEL = {"name": "qwen3:1.7b", "digest": "d" * 64}
T0 = datetime(2026, 12, 26, 9, 0, tzinfo=UTC)


@pytest.fixture
def data(tmp_path):
    # The lab opens its data folder one component at a time and refuses links, so the
    # folder must be canonical (on the Mac the temporary folder is reached through a link).
    folder = tmp_path.resolve() / "data"
    folder.mkdir()
    return folder


def actor_folder(data):
    return data / "agents" / "actors" / NAME


def made(data, name=NAME):
    return actor_state.create(data, name, MODEL, T0.isoformat())


def raises(code, status, call, *args):
    with pytest.raises(LabError) as caught:
        call(*args)
    assert (caught.value.code, caught.value.status) == (code, status), caught.value.message
    return caught.value


# ---- the state folder ----


def test_create_makes_one_folder_and_refuses_a_bad_name_or_a_ninth_actor(data):
    made(data)
    saved = json.loads((actor_folder(data) / "actor.json").read_text())
    assert saved["name"] == NAME and saved["model"] == MODEL and saved["created_at"] == T0.isoformat()
    assert actor_state.names(data) == [NAME]
    for bad in ("Greenhouse", "a", "-x", "x" * 33, "9lives", "a_b"):
        error = raises("actor_name", 422, made, data, bad)
        assert not (data / "agents" / "actors" / bad).exists() or bad == NAME, error
    raises("actor_exists", 409, made, data)
    for k in range(7):
        made(data, f"actor-{k}")
    assert len(actor_state.names(data)) == 8
    raises("actor_limit", 409, made, data, "one-too-many")
    assert len(actor_state.names(data)) == 8


def test_mailbox_is_ordered_and_pending_ignores_handled_messages(data):
    made(data)
    ids = [actor_state.post(data, NAME, {"kind": "message", "text": f"message {k}", "at": T0.isoformat()}) for k in (1, 2, 3)]
    assert ids == ["000001", "000002", "000003"]
    assert [m["id"] for m in actor_state.pending(data, NAME)] == ids
    actor_state.write(data, NAME, "turns.json", [{"message": "000001", "run_id": "a" * 32, "turn": 1, "attempt": 1, "state": "handled"}])
    assert [m["id"] for m in actor_state.pending(data, NAME)] == ["000002", "000003"]
    assert actor_state.pending(data, NAME)[0]["text"] == "message 2"
    for k in range(29):
        actor_state.post(data, NAME, {"kind": "message", "text": "more", "at": T0.isoformat()})
    assert len(actor_state.pending(data, NAME)) == 31
    actor_state.post(data, NAME, {"kind": "message", "text": "the 32nd waiting", "at": T0.isoformat()})
    raises("actor_full", 413, actor_state.post, data, NAME, {"kind": "message", "text": "the 33rd", "at": T0.isoformat()})
    raises("actor_message", 422, actor_state.post, data, NAME, {"kind": "message", "text": "x" * 501, "at": T0.isoformat()})
    raises("actor_message", 422, actor_state.post, data, NAME, {"kind": "message", "text": "", "at": T0.isoformat()})


def entry(text="tomatoes planted", set_by=None):
    return {"text": text, "set_by": set_by, "at": T0.isoformat()}


def timer(k, due=T0):
    return {"id": f"{NAME}/1/t{k}", "minutes": "2", "note": "water", "set_at": T0.isoformat(), "due_at": due.isoformat()}


@pytest.mark.parametrize("file, value, code, status", [
    ("memory.json", {f"key-{k}": entry() for k in range(33)}, "actor_full", 413),
    ("memory.json", {"Bad Key": entry()}, "actor_value", 422),
    ("memory.json", {"good-key": entry("x" * 201)}, "actor_value", 422),
    ("timers.json", [timer(k) for k in range(17)], "actor_full", 413),
    ("board.txt", ["x" * 1000] * 17, "actor_full", 413),
    ("board.txt", ["two\nlines"], "actor_value", 422),
    ("conversation.json", [{"role": "user", "content": "x" * 70_000}], "actor_full", 413),
    ("conversation.json", [{"role": "system", "content": "x"}], "actor_value", 422),
])
def test_bounds_on_memory_timers_board_and_conversation(data, file, value, code, status):
    made(data)
    before = actor_state.read(data, NAME, file)
    raises(code, status, actor_state.write, data, NAME, file, value)
    assert actor_state.read(data, NAME, file) == before
    assert not (actor_folder(data) / file).exists()


def test_a_value_within_bounds_round_trips(data):
    made(data)
    actor_state.write(data, NAME, "memory.json", {f"key-{k}": entry() for k in range(32)})
    actor_state.write(data, NAME, "board.txt", ["Water the tomatoes.  [key greenhouse-keeper/2/t4]"])
    assert len(actor_state.read(data, NAME, "memory.json")) == 32
    assert actor_state.read(data, NAME, "board.txt") == ["Water the tomatoes.  [key greenhouse-keeper/2/t4]"]
    assert (actor_folder(data) / "board.txt").read_text() == "Water the tomatoes.  [key greenhouse-keeper/2/t4]\n"


def test_a_missing_file_reads_as_its_empty_value(data):
    made(data)
    assert actor_state.read(data, NAME, "memory.json") == {}
    for file in ("conversation.json", "timers.json", "deliveries.json", "turns.json", "wakes.json", "board.txt"):
        assert actor_state.read(data, NAME, file) == []
    raises("actor_missing", 404, actor_state.read, data, "nobody-here", "memory.json")
    raises("actor_file", 404, actor_state.read, data, NAME, "../record.json")


def test_a_turn_naming_something_other_than_a_run_is_damaged(data):
    made(data)
    for run_id in ("../../settings", "a" * 31, "A" * 32):
        (actor_folder(data) / "turns.json").write_text(json.dumps(
            [{"message": "000001", "run_id": run_id, "turn": 1, "attempt": 1, "state": "open"}]))
        assert actor_state.damaged_files(data, NAME) == ["turns.json"]


@pytest.mark.parametrize("raw", [b"not json", b"[]", b'{"Bad Key": {"text": "x", "set_by": null, "at": "t"}}', b"x" * 40_000])
def test_a_damaged_file_is_named(data, raw):
    made(data)
    (actor_folder(data) / "memory.json").write_bytes(raw)
    with pytest.raises(actor_state.StateDamaged) as caught:
        actor_state.read(data, NAME, "memory.json")
    assert caught.value.code == "actor_state_damaged" and "memory.json" in caught.value.message
    assert actor_state.damaged_files(data, NAME) == ["memory.json"]


def test_due_and_sizes(data):
    made(data)
    actor_state.write(data, NAME, "timers.json", [timer(1, T0 + timedelta(minutes=2)), timer(2, T0 + timedelta(minutes=5))])
    due_at = T0 + timedelta(minutes=2)
    assert [t["id"] for t in actor_state.due(data, NAME, due_at)] == [f"{NAME}/1/t1"]
    assert actor_state.due(data, NAME, due_at - timedelta(seconds=1)) == []
    actor_state.write(data, NAME, "deliveries.json", [{"timer": f"{NAME}/1/t1", "message": "000001", "at": due_at.isoformat()}])
    assert actor_state.due(data, NAME, due_at) == []
    assert [t["id"] for t in actor_state.due(data, NAME, T0 + timedelta(minutes=6))] == [f"{NAME}/1/t2"]
    actor_state.post(data, NAME, {"kind": "message", "text": "hello", "at": T0.isoformat()})
    (actor_folder(data) / ".lock").write_bytes(b"")
    sizes = actor_state.sizes(data, NAME)
    on_disk = {p.relative_to(actor_folder(data)).as_posix(): p.stat().st_size
               for p in actor_folder(data).rglob("*") if p.is_file() and not p.name.startswith(".")}
    assert {k: v for k, v in sizes.items() if k != "total"} == on_disk
    assert "mailbox/000001.json" in sizes and ".lock" not in sizes
    assert sizes["total"] == sum(on_disk.values())


def test_deliver_puts_one_message_per_due_timer_oldest_first_and_records_it(data):
    made(data)
    actor_state.write(data, NAME, "timers.json", [timer(2, T0 + timedelta(minutes=5)), timer(1, T0 + timedelta(minutes=2))])
    later = T0 + timedelta(minutes=6)
    assert actor_state.deliver(data, NAME, later) == ["000001", "000002"]
    [first, second] = actor_state.pending(data, NAME)
    assert (first["kind"], first["timer"], second["timer"]) == ("timer", f"{NAME}/1/t1", f"{NAME}/1/t2")
    assert first["text"] == "water"
    assert [d["timer"] for d in actor_state.read(data, NAME, "deliveries.json")] == [f"{NAME}/1/t1", f"{NAME}/1/t2"]
    assert actor_state.deliver(data, NAME, later) == []


# ---- the turn journal ----


def journal_run(data):
    run_id = "b" * 32
    store.save_record(data, {"id": run_id, "calls": [], "steps": []})
    return run_id


def call_entry(k, content="hello"):
    return {"step": f"c{k}", "kind": "call", "inputs_sha256": "0" * 64, "message": {"role": "assistant", "content": content},
            "usage": {"prompt_eval_count": 100, "eval_count": 10}, "call_n": k, "at": T0.isoformat()}


def tool_entry(k, key=None, state=None):
    return {"step": f"t{k}", "kind": "tool", "inputs_sha256": "1" * 64, "verdict": "ran", "content": '{"ok": true}',
            "key": key, "state": state, "at": T0.isoformat()}


def test_turn_journal_round_trips_and_refuses_damage(data):
    run_id = journal_run(data)
    assert TurnJournal.load(data, run_id).entries == []
    journal = TurnJournal.load(data, run_id)
    journal.put(call_entry(1))
    journal.put(tool_entry(1, f"{NAME}/1/t1", "intent"))
    journal.put(tool_entry(1, f"{NAME}/1/t1", "done"))
    again = TurnJournal.load(data, run_id)
    assert again.find("c1")["message"] == {"role": "assistant", "content": "hello"}
    assert again.find("t1")["state"] == "done" and len(again.entries) == 2 and again.find("c2") is None
    assert again.replayed == []
    path = data / "agents" / "runs" / run_id / "journal.json"
    raw = path.read_text()
    path.write_text(raw.replace("hello", "hellp"))
    raises("agents_journal_damaged", 409, TurnJournal.load, data, run_id)
    path.write_text(raw.replace(run_id, "c" * 32))
    raises("agents_journal_damaged", 409, TurnJournal.load, data, run_id)
    path.write_text(raw)
    fresh = TurnJournal.load(data, run_id)
    for k in range(2, 40):
        fresh.put(call_entry(k))
    assert len(fresh.entries) == 40
    raises("agents_journal_large", 413, fresh.put, call_entry(41))
    assert len(TurnJournal.load(data, run_id).entries) == 40
    path.write_text(raw)
    raises("agents_journal_large", 413, TurnJournal.load(data, run_id).put, call_entry(2, "x" * 140_000))
    assert len(TurnJournal.load(data, run_id).entries) == 2


@pytest.mark.parametrize("bad", [
    {"step": "c1", "kind": "tool"},
    {"step": "x1"},
    {"call_n": "1"},
    {"message": "text"},
    {"step": "t1", "kind": "tool", "verdict": "ran", "content": "x", "key": "someone-else/1/t2", "state": "done"},
    {"step": "t1", "kind": "tool", "verdict": "ran", "content": "x", "key": None, "state": "waiting"},
])
def test_a_malformed_journal_entry_is_damage(data, bad):
    run_id = journal_run(data)
    entry = durable._sealed({**call_entry(1), **bad})
    (data / "agents" / "runs" / run_id / "journal.json").write_text(json.dumps({"version": 1, "run": run_id, "entries": [entry]}))
    raises("agents_journal_damaged", 409, TurnJournal.load, data, run_id)


# ---- the turn and the wake, in process ----

EXAMPLE = json.loads((actor_turn.FIXTURES / "actor_example.json").read_text())
BOARD_LINE = "Water greenhouse A's 48 tomato plants: 24 litres today."


def queue(*replies):
    """A fake Ollama script that answers each chat with the next authored reply, in order."""
    waiting = list(replies)

    def script(body):
        assert waiting, "the fake was sent more chats than the test authored"
        return waiting.pop(0)
    return script


# One tool per reply: the actor's loop runs only the first request of a reply (design,
# "One tool per reply"), so the scripted model asks for one at a time.
WAKE_1 = (reply(calls=[("remember", {"key": "greenhouse-a", "text": "tomatoes planted 26 December"})]),
          reply(calls=[("set_timer", {"minutes": "2", "note": "water the tomatoes in greenhouse A"})]),
          reply("I will remind you in 2 minutes."))
WAKE_2 = (reply(calls=[("lookup_note", {"key": "greenhouse-a"})]),
          reply(calls=[("lookup_note", {"key": "water-per-plant"})]),
          reply(calls=[("calculate", {"expression": "48 * 0.5"})]),
          reply(calls=[("post_to_board", {"text": BOARD_LINE})]),
          reply("Posted: 24 litres today."))


@pytest.fixture
def ollama(monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    fake = FakeOllama()
    return fake, AgentOllama(transport=httpx.MockTransport(fake))


@pytest.fixture
def crashes(monkeypatch):
    """In process, a chosen crash point raises ``Crashed`` instead of killing the process."""
    seen = []

    def crash(point):
        seen.append(point)
        raise actor_turn.Crashed(point)
    monkeypatch.setattr(actor_turn, "crash", crash)
    return seen


def say(data, text, at=T0):
    return actor_state.post(data, NAME, {"kind": "message", "text": text, "at": at.isoformat()})


def wake(data, client, *, crash_at=None, at=T0):
    return actor_turn.handle_wake(data, NAME, client, crash_at=crash_at, now=lambda: at)


def test_the_worked_example_passes_its_check(data, ollama):
    fake, client = ollama
    made(data)
    say(data, EXAMPLE["message"])
    fake.script = queue(*WAKE_1)
    first = wake(data, client)
    assert first["outcome"] == "slept" and first["error"] is None
    [turn] = first["turns"]
    assert (turn["message"], turn["state"], turn["attempt"], turn["sent"], turn["replayed"]) == ("000001", "handled", 1, 3, 0)
    assert actor_state.pending(data, NAME) == []
    [timer_set] = actor_state.read(data, NAME, "timers.json")
    assert timer_set["id"] == f"{NAME}/1/t2" and timer_set["due_at"] == (T0 + timedelta(minutes=2)).isoformat(timespec="milliseconds")
    assert actor_state.due(data, NAME, T0 + timedelta(minutes=1)) == []
    later = T0 + timedelta(minutes=3)
    assert actor_state.deliver(data, NAME, later) == ["000002"]
    fake.script = queue(*WAKE_2)
    second = wake(data, client, at=later)
    assert second["outcome"] == "slept" and [t["state"] for t in second["turns"]] == ["handled"]
    assert actor_state.read(data, NAME, "board.txt") == [f"{BOARD_LINE}  [key {NAME}/2/t4]"]
    assert len(fake.chats) == 8
    result = actor_turn.check_example(data, NAME)
    assert result["passed"], result
    assert {c["name"] for c in result["checks"]} >= {"board", "memory", "timers"}
    conversation = actor_state.read(data, NAME, "conversation.json")
    assert [m["role"] for m in conversation] == ["user", "assistant"] * 2
    assert conversation[-1]["content"] == "Posted: 24 litres today."
    # Each turn is a saved agents run, so the trajectory, the context view and deletion work on it.
    record = store.load_record(data, turn["run_id"])
    assert (record["kind"], record["pattern"], record["state"], record["ended"]) == ("actor", "actor_turn", "complete", "answer")
    assert record["actor"]["name"] == NAME and record["actor"]["message"] == "000001" and record["actor"]["turn"] == 1
    assert len(record["calls"]) == 3 and record["settings"]["seed"] == 1 and record["settings"]["num_ctx"] == 4096
    assert record["settings"]["tools_per_reply"] == 1 and record["settings"]["budget"] == 8
    request = json.loads(store.load_call(data, turn["run_id"], 1, "request"))
    assert request["think"] is False and request["options"]["seed"] == 1
    assert [t["function"]["name"] for t in request["tools"]] == ["lookup_note", "calculate", "remember", "set_timer", "post_to_board"]
    assert request["messages"][-1] == {"role": "user", "content": EXAMPLE["message"]}
    assert "Only one tool runs per reply: ask for one, read its result, then ask for the next." in request["messages"][0]["content"]
    measures = second["measures"]
    assert set(measures) == {"first_request_ms", "first_request_cpu_s", "end_cpu_s", "wall_ms", "maxrss_bytes", "state_bytes_start",
                             "first_request"}
    assert measures.pop("first_request") == "sent"
    assert all(isinstance(v, (int, float)) and v >= 0 for v in measures.values())


def test_the_second_wake_sends_the_memory_and_the_last_six_messages(data, ollama):
    fake, client = ollama
    made(data)
    fake.script = queue(*(reply(f"reply {k}") for k in range(1, 6)))
    for k in range(1, 5):
        say(data, f"message {k}")
    wake(data, client)
    actor_state.write(data, NAME, "memory.json", {"shed-key": {"text": "under the blue pot", "set_by": None, "at": T0.isoformat()}})
    say(data, "message 5")
    wake(data, client)
    messages = fake.chats[-1]["messages"]
    assert messages[0]["role"] == "system" and "shed-key: under the blue pot" in messages[0]["content"]
    assert "2026-12-26" in messages[0]["content"]
    assert [m["content"] for m in messages[1:]] == ["message 2", "reply 2", "message 3", "reply 3", "message 4", "reply 4",
                                                    "message 5"]


POINTS = ("call:1", "call:2", "effect_key", "effect_done")


@pytest.mark.parametrize("point", POINTS)
def test_each_crash_point_then_a_second_wake_sends_no_finished_call_again(data, ollama, crashes, point):
    fake, client = ollama
    made(data)
    say(data, "How much water does greenhouse A need today? Post it on the board.")
    fake.script = queue(*WAKE_2)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at=point)
    assert crashes == [point]
    sent_before = {"call:1": 1, "call:2": 2, "effect_key": 4, "effect_done": 4}[point]
    assert len(fake.chats) == sent_before
    assert len(actor_state.read(data, NAME, "board.txt")) == (1 if point == "effect_done" else 0)
    [open_turn] = actor_state.read(data, NAME, "turns.json")
    assert open_turn["state"] == "open" and [m["id"] for m in actor_state.pending(data, NAME)] == ["000001"]
    report = wake(data, client, crash_at=point)  # a chosen point applies only to a turn's first attempt
    [turn] = report["turns"]
    assert report["outcome"] == "slept" and turn["state"] == "handled" and turn["attempt"] == 2
    assert len(fake.chats) == 5
    assert turn["replayed"] == sent_before and turn["sent"] == 5 - sent_before
    assert actor_state.read(data, NAME, "board.txt") == [f"{BOARD_LINE}  [key {NAME}/1/t4]"]
    journal = TurnJournal.load(data, turn["run_id"])
    assert journal.find("t4")["state"] == "done" and journal.find("t4")["key"] == f"{NAME}/1/t4"
    record = store.load_record(data, turn["run_id"])
    assert len(record["calls"]) == 5 and [a["n"] for a in record["actor"]["attempts"]] == [1, 2]
    assert actor_state.pending(data, NAME) == []


def test_a_crash_point_applies_to_the_first_board_post_in_a_wake_only(data, ollama, crashes):
    fake, client = ollama
    made(data)
    say(data, "Post it.")
    say(data, "Post it again.")
    post = (reply(calls=[("post_to_board", {"text": "First notice."})]), reply("Done."),
            reply(calls=[("post_to_board", {"text": "Second notice."})]), reply("Done again."))
    fake.script = queue(*post)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="effect_done")
    report = wake(data, client, crash_at="effect_done")
    assert [t["state"] for t in report["turns"]] == ["handled", "handled"] and crashes == ["effect_done"]
    assert actor_state.read(data, NAME, "board.txt") == [f"First notice.  [key {NAME}/1/t1]", f"Second notice.  [key {NAME}/2/t1]"]


def test_a_changed_input_refuses_replay(data, ollama, crashes):
    fake, client = ollama
    made(data)
    say(data, "How much water does greenhouse A need today? Post it on the board.")
    fake.script = queue(*WAKE_2)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:1")
    actor_state.write(data, NAME, "memory.json", {"edited-by-hand": {"text": "this changes call 1", "set_by": None, "at": T0.isoformat()}})
    report = wake(data, client)
    [turn] = report["turns"]
    assert turn["state"] == "failed" and turn["ended"] == "journal_changed"
    assert len(fake.chats) == 1 and actor_state.read(data, NAME, "board.txt") == []
    assert actor_state.pending(data, NAME) == []


def test_a_turn_replays_its_own_memory_writes_without_calling_them_changed(data, ollama, crashes):
    fake, client = ollama
    made(data)
    actor_state.write(data, NAME, "memory.json", {"greenhouse-a": {"text": "empty", "set_by": None, "at": T0.isoformat()}})
    say(data, EXAMPLE["message"])
    fake.script = queue(*WAKE_1)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:2")
    # Call 2 (asking for the timer) was journalled, then the crash: memory was written in attempt 1.
    assert actor_state.read(data, NAME, "memory.json")["greenhouse-a"]["text"] == "tomatoes planted 26 December"
    assert actor_state.read(data, NAME, "timers.json") == []
    report = wake(data, client)
    [turn] = report["turns"]
    assert turn["state"] == "handled" and turn["replayed"] == 2 and turn["sent"] == 1 and len(fake.chats) == 3
    assert len(actor_state.read(data, NAME, "timers.json")) == 1


def test_the_next_wake_reads_only_the_files(data, ollama):
    fake, client = ollama
    made(data)
    say(data, "Hello.")
    fake.script = queue(reply("Hello to you."), reply("It is under the blue pot."))
    wake(data, client)
    memory = actor_state.read(data, NAME, "memory.json")
    memory["shed-key"] = {"text": "under the blue pot", "set_by": None, "at": T0.isoformat()}
    (actor_folder(data) / "memory.json").write_text(json.dumps(memory))
    say(data, "Where is the shed key?")
    wake(data, client)
    assert "shed-key: under the blue pot" in fake.chats[-1]["messages"][0]["content"]
    assert "shed-key" not in fake.chats[0]["messages"][0]["content"]


def test_refused_tools_are_recorded(data, ollama):
    fake, client = ollama
    made(data)
    say(data, "Remind me.")
    asked = [("set_timer", {"minutes": 2, "note": "water"}), ("set_timer", {"minutes": "3", "note": "water"}),
             ("lookup_note", {"key": "staff-phone-numbers"}), ("remember", {"key": "Bad Key", "text": "x"}),
             ("post_to_board", {"text": "two\nlines"}), ("read_file", {"name": "rota.txt"})]
    fake.script = queue(*(reply(calls=[one]) for one in asked), reply("I could not."))
    report = wake(data, client)
    [turn] = report["turns"]
    record = store.load_record(data, turn["run_id"])
    verdicts = [s["verdict"] for s in record["steps"] if s["kind"] == "tool"]
    assert verdicts == ["bad_arguments", "bad_arguments", "refused", "bad_arguments", "bad_arguments", "unknown_tool"]
    assert actor_state.read(data, NAME, "timers.json") == [] and actor_state.read(data, NAME, "memory.json") == {}
    assert actor_state.read(data, NAME, "board.txt") == []
    journal = TurnJournal.load(data, turn["run_id"])
    assert [journal.find(f"t{k}")["verdict"] for k in range(1, 7)] == verdicts
    assert all(journal.find(f"t{k}")["key"] is None for k in range(1, 7))
    tool_results = [m for m in fake.chats[-1]["messages"] if m["role"] == "tool"]
    assert len(tool_results) == 6 and all(json.loads(m["content"])["ok"] is False for m in tool_results)


SEVERAL = reply(calls=[("lookup_note", {"key": "greenhouse-a"}), ("lookup_note", {"key": "water-per-plant"}),
                       ("calculate", {"expression": "(number-of-plants) * (water-per-plant)"})])


def test_a_reply_asking_for_several_tools_runs_only_the_first_and_says_the_others_were_not_run(data, ollama):
    # lab-05p: each tool result reaches the model before its next call. The reply is kept
    # whole; the first request runs, and each other one gets a plain "not run" result.
    fake, client = ollama
    made(data)
    say(data, "How much water does greenhouse A need today?")
    fake.script = queue(SEVERAL, reply(calls=[("lookup_note", {"key": "water-per-plant"})]),
                        reply(calls=[("calculate", {"expression": "48 * 0.5"})]), reply("24 litres."))
    [turn] = wake(data, client)["turns"]
    assert (turn["state"], turn["sent"]) == ("handled", 4)
    second = fake.chats[1]["messages"]
    assistant = next(m for m in second if m["role"] == "assistant")
    assert [c["function"]["name"] for c in assistant["tool_calls"]] == ["lookup_note", "lookup_note", "calculate"]
    results = [m for m in second if m["role"] == "tool"]
    assert [m["tool_name"] for m in results] == ["lookup_note", "lookup_note", "calculate"]
    assert json.loads(results[0]["content"]) == {"ok": True, "result": "Greenhouse A has 48 tomato plants."}
    for m in results[1:]:
        body = json.loads(m["content"])
        assert body["ok"] is False and body["error"].startswith("Not run: only one tool runs per reply.")
        assert "asked for 3 tools" in body["error"] and "the first, lookup_note, ran" in body["error"]
        assert "ask for it again in your next reply" in body["error"]
    # The journal records the split on the call's own entry; only the run step has a t number.
    journal = TurnJournal.load(data, turn["run_id"])
    assert journal.find("c1")["requests"] == 3
    assert journal.find("c1")["not_run"] == [
        {"index": 2, "tool": "lookup_note", "arguments": {"key": "water-per-plant"}},
        {"index": 3, "tool": "calculate", "arguments": {"expression": "(number-of-plants) * (water-per-plant)"}}]
    assert journal.find("c2")["requests"] == 1 and journal.find("c2")["not_run"] == []
    assert [e["step"] for e in journal.entries if e["kind"] == "tool"] == ["t1", "t2", "t3"]
    record = store.load_record(data, turn["run_id"])
    steps = [(s["step"], s["tool"], s["verdict"]) for s in record["steps"] if s["kind"] == "tool"]
    assert steps == [("t1", "lookup_note", "ran"), ("c1.r2", "lookup_note", "not_run"), ("c1.r3", "calculate", "not_run"),
                     ("t2", "lookup_note", "ran"), ("t3", "calculate", "ran")]
    assert record["totals"]["not_run"] == 2 and record["totals"]["refused"] == 0 and record["totals"]["tool_requests"] == 5


def test_an_effect_not_first_in_its_reply_is_not_made(data, ollama):
    fake, client = ollama
    made(data)
    say(data, EXAMPLE["message"])
    fake.script = queue(reply(calls=[("remember", {"key": "greenhouse-a", "text": "tomatoes planted"}),
                                     ("set_timer", {"minutes": "2", "note": "water them"}),
                                     ("post_to_board", {"text": "Tomatoes planted."})]),
                        reply("Done."))
    [turn] = wake(data, client)["turns"]
    assert turn["state"] == "handled"
    assert list(actor_state.read(data, NAME, "memory.json")) == ["greenhouse-a"]
    assert actor_state.read(data, NAME, "timers.json") == [] and actor_state.read(data, NAME, "board.txt") == []


def test_a_crash_after_a_several_tool_reply_replays_the_same_not_run_results(data, ollama, crashes):
    fake, client = ollama
    made(data)
    say(data, "How much water does greenhouse A need today?")
    fake.script = queue(SEVERAL)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:1")
    # The SIGKILL came between the call's journal entry and its tool step: nothing ran yet.
    [open_turn] = actor_state.read(data, NAME, "turns.json")
    assert TurnJournal.load(data, open_turn["run_id"]).find("t1") is None
    fake.script = queue(reply("24 litres."))
    [turn] = wake(data, client)["turns"]
    assert (turn["state"], turn["attempt"], turn["replayed"], turn["sent"]) == ("handled", 2, 1, 1)
    results = [m for m in fake.chats[-1]["messages"] if m["role"] == "tool"]
    assert len(results) == 3 and json.loads(results[0]["content"])["ok"] is True
    assert all(json.loads(m["content"])["error"].startswith("Not run:") for m in results[1:])
    record = store.load_record(data, turn["run_id"])
    assert [s["step"] for s in record["steps"] if s["kind"] == "tool"] == ["t1", "c1.r2", "c1.r3"]


def test_a_refused_first_request_is_not_called_run_and_no_later_request_is_made(data, ollama):
    # The first request is checked as a lone one is; when it is refused, the "not run"
    # results must not tell the model that it ran.
    fake, client = ollama
    made(data)
    say(data, "Post it and remind me.")
    fake.script = queue(reply(calls=[("read_file", {"name": "rota.txt"}), ("post_to_board", {"text": "Water greenhouse A."}),
                                     ("set_timer", {"minutes": "2", "note": "water"}), ("remember", {"key": "a", "text": "b"})]),
                        reply("I could not."))
    [turn] = wake(data, client)["turns"]
    assert turn["state"] == "handled"
    results = [json.loads(m["content"]) for m in fake.chats[1]["messages"] if m["role"] == "tool"]
    assert len(results) == 4 and "There is no tool called 'read_file'" in results[0]["error"]
    for body in results[1:]:
        assert body["ok"] is False and body["error"].startswith("Not run: only one tool runs per reply.")
        assert "the first, read_file, was refused" in body["error"] and " ran," not in body["error"]
    assert actor_state.read(data, NAME, "board.txt") == [] and actor_state.read(data, NAME, "timers.json") == []
    assert actor_state.read(data, NAME, "memory.json") == {}
    record = store.load_record(data, turn["run_id"])
    assert [(s["step"], s["verdict"]) for s in record["steps"] if s["kind"] == "tool"] == [
        ("t1", "unknown_tool"), ("c1.r2", "not_run"), ("c1.r3", "not_run"), ("c1.r4", "not_run")]
    assert record["totals"]["refused"] == 1 and record["totals"]["not_run"] == 3


def test_a_journal_written_before_one_tool_per_reply_still_loads_and_replays(data, ollama, crashes):
    # Call entries written before lab-05p have no ``requests`` or ``not_run``; a turn whose
    # replies each asked for one tool replays from such a journal as before.
    fake, client = ollama
    made(data)
    say(data, EXAMPLE["message"])
    fake.script = queue(*WAKE_1)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:2")
    [open_turn] = actor_state.read(data, NAME, "turns.json")
    journal = TurnJournal.load(data, open_turn["run_id"])
    for entry in [e for e in journal.entries if e["kind"] == "call"]:
        old = {k: v for k, v in entry.items() if k not in ("requests", "not_run", "sha256")}
        journal.put(old)
    reloaded = TurnJournal.load(data, open_turn["run_id"])
    assert all("not_run" not in e and "requests" not in e for e in reloaded.entries if e["kind"] == "call")
    [turn] = wake(data, client)["turns"]
    assert (turn["state"], turn["attempt"], turn["replayed"], turn["sent"]) == ("handled", 2, 2, 1)
    assert len(actor_state.read(data, NAME, "timers.json")) == 1 and len(fake.chats) == 3


def test_the_calculator_example_is_changed_for_this_lesson_only():
    actor_calc = next(d for d in actor_turn.TOOLS if d["function"]["name"] == "calculate")
    garden_calc = next(d for d in tools.definitions() if d["function"]["name"] == "calculate")
    assert actor_calc["function"]["parameters"]["properties"]["expression"]["description"] == "The arithmetic, for example (3 + 4) * 2"
    assert garden_calc["function"]["parameters"]["properties"]["expression"]["description"] == \
        "The arithmetic, for example (48 + 36) * 0.5"
    assert actor_calc["function"]["description"] == garden_calc["function"]["description"]


def test_a_wake_handles_at_most_four_messages_in_order(data, ollama):
    fake, client = ollama
    made(data)
    ids = [say(data, f"message {k}") for k in range(1, 7)]
    fake.script = queue(*(reply(f"reply {k}") for k in range(1, 5)))
    report = wake(data, client)
    assert [t["message"] for t in report["turns"]] == ids[:4]
    assert [c["messages"][-1]["content"] for c in fake.chats] == [f"message {k}" for k in range(1, 5)]
    assert [m["id"] for m in actor_state.pending(data, NAME)] == ids[4:]


def test_a_damaged_file_stops_the_wake_before_any_call(data, ollama):
    fake, client = ollama
    made(data)
    say(data, "Hello.")
    (actor_folder(data) / "memory.json").write_text("not json")
    report = wake(data, client)
    assert report["outcome"] == "failed" and report["error"]["code"] == "actor_state_damaged"
    assert "memory.json" in report["error"]["message"] and report["turns"] == []
    assert fake.chats == [] and fake.requests == []


def test_a_damaged_journal_leaves_the_turn_open_and_stops_the_wake(data, ollama, crashes):
    fake, client = ollama
    made(data)
    say(data, "Post it.")
    say(data, "And this.")
    fake.script = queue(*WAKE_2)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:1")
    [open_turn] = actor_state.read(data, NAME, "turns.json")
    (data / "agents" / "runs" / open_turn["run_id"] / "journal.json").write_text("not json")
    report = wake(data, client)
    assert report["outcome"] == "failed" and report["error"]["code"] == "agents_journal_damaged"
    assert [t["state"] for t in actor_state.read(data, NAME, "turns.json")] == ["open"]
    assert len(fake.chats) == 1 and len(actor_state.pending(data, NAME)) == 2


def test_a_wake_writes_only_the_files_a_wake_owns(data, ollama, monkeypatch):
    fake, client = ollama
    made(data)
    say(data, EXAMPLE["message"])
    written = []
    real = actor_state.write
    monkeypatch.setattr(actor_state, "write", lambda d, n, file, value: (written.append(file), real(d, n, file, value))[1])
    fake.script = queue(*WAKE_1)
    wake(data, client)
    assert written and set(written) <= set(actor_state.WAKE_FILES)


def test_ollama_not_answering_leaves_the_message_waiting(data, ollama):
    fake, client = ollama
    made(data)
    say(data, "Hello.")
    fake.running = False
    report = wake(data, client)
    assert report["outcome"] == "failed" and report["error"]["code"] == "ollama_connection"
    assert [t["state"] for t in actor_state.read(data, NAME, "turns.json")] == ["open"]
    fake.running = True
    fake.script = queue(reply("Hello to you."))
    report = wake(data, client)
    assert [(t["state"], t["attempt"]) for t in report["turns"]] == [("handled", 2)]


def test_a_reply_of_many_requests_adds_two_journal_entries_not_one_per_request(data, ollama):
    # One tool runs per reply, and the others are listed on the call's own entry, so a
    # turn's journal holds at most two entries per call (16 for a budget of 8, of 40).
    fake, client = ollama
    made(data)
    say(data, "Look everything up.")
    fake.script = queue(reply(calls=[("lookup_note", {"key": "greenhouse-a"})] * 41), reply("Done."))
    [turn] = wake(data, client)["turns"]
    assert (turn["state"], turn["ended"]) == ("handled", "answer")
    journal = TurnJournal.load(data, turn["run_id"])
    assert [e["step"] for e in journal.entries] == ["c1", "t1", "c2"] and len(journal.find("c1")["not_run"]) == 40


def test_a_turn_that_fills_its_journal_ends_failed_and_the_next_message_is_handled(data, ollama, monkeypatch):
    # A turn that needs more journal than the lab keeps cannot be carried on later either
    # (it would replay to the same point), so it ends instead of blocking the mailbox. With
    # one tool a reply and the budget of 8 a turn makes at most 16 entries, so the limit is
    # lowered here to reach it.
    monkeypatch.setattr(actor_journal, "MAX_ENTRIES", 3)
    fake, client = ollama
    made(data)
    say(data, "Look everything up.")
    say(data, "Hello.")
    fake.script = queue(*(reply(calls=[("lookup_note", {"key": "greenhouse-a"})]) for _ in range(2)), reply("Hello to you."))
    report = wake(data, client)
    assert report["outcome"] == "slept"
    assert [(t["state"], t["ended"]) for t in report["turns"]] == [("failed", "journal_large"), ("handled", "answer")]
    assert actor_state.pending(data, NAME) == [] and len(fake.chats) == 3


@pytest.mark.parametrize("bad", ["..", "../x", "a/b", "/tmp/x", "ab\x00c", "ab\n", "x" * 33, "a" * 10_000, "Greenhouse-keeper",
                                 "greenhouse‐keeper", "gréenhouse", "éclair", "ｇreenhouse", "Kkelvin", None, 7])
def test_a_name_cannot_leave_the_actors_folder(data, bad):
    made(data)
    before = sorted(p.relative_to(data).as_posix() for p in data.rglob("*"))
    raises("actor_name", 422, actor_state.create, data, bad, MODEL, T0.isoformat())
    for call in (actor_state.read, actor_state.write):
        args = (data, bad, "memory.json") + (({},) if call is actor_state.write else ())
        raises("actor_name", 422, call, *args)
    raises("actor_name", 422, actor_state.post, data, bad, {"text": "hello"})
    assert sorted(p.relative_to(data).as_posix() for p in data.rglob("*")) == before


def test_a_board_cut_short_is_damaged(data):
    made(data)
    actor_state.write(data, NAME, "board.txt", ["First notice.  [key a/1/t1]", "Second notice.  [key a/2/t1]"])
    path = actor_folder(data) / "board.txt"
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(actor_state.StateDamaged):
        actor_state.read(data, NAME, "board.txt")


def test_a_timer_message_already_in_the_mailbox_is_recorded_not_posted_again(data):
    # The lab stopped after the timer's message was written and before its delivery was recorded.
    made(data)
    actor_state.write(data, NAME, "timers.json", [timer(1, T0)])
    actor_state.post(data, NAME, {"kind": "timer", "text": "water", "timer": f"{NAME}/1/t1", "due_at": T0.isoformat(),
                                  "at": T0.isoformat()})
    assert actor_state.deliver(data, NAME, T0) == ["000001"]
    assert [m["id"] for m in actor_state.mailbox(data, NAME)] == ["000001"]
    assert actor_state.read(data, NAME, "deliveries.json")[0]["message"] == "000001"
    assert actor_state.due(data, NAME, T0) == [] and actor_state.deliver(data, NAME, T0) == []


def test_a_message_left_during_a_wake_is_handled_once_in_it_or_the_next(data, ollama):
    fake, client = ollama
    made(data)
    for k in range(1, 4):
        say(data, f"message {k}")
    posted = []

    def script(body):
        last = body["messages"][-1]["content"]
        if last == "message 1":
            posted.append(say(data, "arrived during message 1"))  # room in this wake: handled in it
        if last == "message 3":
            posted.append(say(data, "arrived during message 3"))  # the wake's fourth and last
        if last == "arrived during message 1":
            posted.append(say(data, "arrived during the fourth"))  # no room: waits for the next wake
        return reply(f"reply to {last}")
    fake.script = script
    report = wake(data, client)
    handled = [t["message"] for t in report["turns"]]
    assert handled == ["000001", "000002", "000003", "000004"] and posted == ["000004", "000005", "000006"]
    assert [m["id"] for m in actor_state.pending(data, NAME)] == ["000005", "000006"]
    report = wake(data, client)
    assert [t["message"] for t in report["turns"]] == ["000005", "000006"]
    asked = [c["messages"][-1]["content"] for c in fake.chats]
    assert len(asked) == len(set(asked)) == 6 and actor_state.pending(data, NAME) == []


def test_a_replaced_memory_entry_keeps_one_earlier_value_and_later_turns_see_only_the_new(data, ollama):
    fake, client = ollama
    made(data)
    actor_state.write(data, NAME, "memory.json", {"greenhouse-a": entry("empty")})
    say(data, "Plant tomatoes.")
    say(data, "Now beans.")
    fake.script = queue(
        reply(calls=[("remember", {"key": "greenhouse-a", "text": "tomatoes"})]),
        reply(calls=[("remember", {"key": "greenhouse-a", "text": "tomatoes, staked"})]),
        reply("Noted."),
        reply(calls=[("remember", {"key": "greenhouse-a", "text": "beans"})]),
        reply("Noted."))
    wake(data, client)
    saved = actor_state.read(data, NAME, "memory.json")["greenhouse-a"]
    assert saved["text"] == "beans" and saved["set_by"] == f"{NAME}/2/t1"
    # One earlier value only: turn 1's last, not the chain back to "empty".
    assert saved["replaced"] == {"text": "tomatoes, staked", "set_by": f"{NAME}/1/t2", "at": T0.isoformat(timespec="milliseconds")}
    systems = [c["messages"][0]["content"] for c in fake.chats]
    assert all("greenhouse-a: empty" in s for s in systems[:3])  # turn 1 began with "empty"
    assert "greenhouse-a: tomatoes, staked" in systems[3] and "replaced" not in systems[3]
    say(data, "What is in greenhouse A?")
    fake.script = queue(reply("Beans."))
    wake(data, client)
    assert "greenhouse-a: beans" in fake.chats[-1]["messages"][0]["content"]
    assert "staked" not in fake.chats[-1]["messages"][0]["content"]


def test_a_board_line_with_another_line_separator_reads_back_as_one_line(data, ollama):
    fake, client = ollama
    made(data)
    say(data, "Post it.")
    line = "Water first then weed."
    fake.script = queue(reply(calls=[("post_to_board", {"text": line})]), reply("Done."))
    wake(data, client)
    assert actor_state.read(data, NAME, "board.txt") == [f"{line}  [key {NAME}/1/t1]"]


def test_a_turn_record_with_another_model_digest_refuses_replay(data, ollama, crashes):
    # The digest is part of every call's inputs: a turn begun on other weights is not replayed.
    fake, client = ollama
    made(data)
    say(data, "How much water does greenhouse A need today? Post it on the board.")
    fake.script = queue(*WAKE_2)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:2")
    [open_turn] = actor_state.read(data, NAME, "turns.json")
    record = store.load_record(data, open_turn["run_id"])
    assert record["actor"]["attempts"][0]["sent"] == 2  # counted although the process died before reporting
    record["model"]["digest"] = "e" * 64
    store.save_record(data, record)
    [turn] = wake(data, client)["turns"]
    assert (turn["state"], turn["ended"], turn["sent"]) == ("failed", "journal_changed", 0) and len(fake.chats) == 2


# ---- what phase 2 needs of the turn (the review of phase 1) ----


def test_a_stop_leaves_the_turn_open_and_the_next_wake_carries_it_on(data, ollama):
    # Stop is the parent ending the wake; in process it is the wake's stop event. The turn
    # was not finished, so it stays open (never failed) and the next wake resumes it.
    fake, client = ollama
    made(data)
    say(data, "How much water does greenhouse A need today? Post it on the board.")
    stop = threading.Event()
    replies = list(WAKE_2)

    def script(body):
        stop.set()  # pressed while call 1 was being answered
        return replies.pop(0)

    fake.script = script
    report = actor_turn.handle_wake(data, NAME, client, crash_at=None, now=lambda: T0, stop=stop)
    assert report["outcome"] == "stopped" and report["error"] is None
    [turn] = report["turns"]
    assert (turn["state"], turn["ended"], turn["sent"]) == ("open", "stopped", 1)
    [saved] = actor_state.read(data, NAME, "turns.json")
    assert saved["state"] == "open" and [m["id"] for m in actor_state.pending(data, NAME)] == ["000001"]
    assert store.load_record(data, saved["run_id"])["state"] == "stopped"
    fake.script = queue(*WAKE_2[1:])
    [turn] = wake(data, client)["turns"]
    assert (turn["state"], turn["attempt"], turn["replayed"], turn["sent"]) == ("handled", 2, 1, 4)
    assert len(fake.chats) == 5


def test_calls_sent_by_attempts_that_died_do_not_use_up_a_later_attempts_budget(data, ollama, crashes):
    # Calls that earlier attempts sent but never journalled (the process died between the
    # record's save and the journal's) are in the record; the budget counts this turn's
    # calls, replayed or sent in this attempt, so a turn after several deaths can finish.
    fake, client = ollama
    made(data)
    say(data, "How much water does greenhouse A need today? Post it on the board.")
    fake.script = queue(*WAKE_2)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:1")
    [open_turn] = actor_state.read(data, NAME, "turns.json")
    record = store.load_record(data, open_turn["run_id"])
    lost = dict(record["calls"][0])
    record["calls"] += [{**lost, "n": n} for n in range(2, 2 + actor_turn.BUDGET)]
    store.save_record(data, record)
    [turn] = wake(data, client)["turns"]
    assert (turn["state"], turn["ended"], turn["replayed"], turn["sent"]) == ("handled", "answer", 1, 4)


def test_the_report_says_whether_the_first_request_was_sent_or_replayed(data, ollama, crashes):
    fake, client = ollama
    made(data)
    say(data, "How much water does greenhouse A need today? Post it on the board.")
    fake.script = queue(*WAKE_2)
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:2")
    report = wake(data, client)
    assert report["measures"]["first_request"] == "replayed" and report["measures"]["first_request_ms"] is not None
    say(data, "Hello.")
    fake.script = queue(reply("Hello to you."))
    assert wake(data, client)["measures"]["first_request"] == "sent"
    assert wake(data, client)["measures"]["first_request"] is None  # nothing waiting: no request built


def set_timer_turn(data, client, fake, note="water again"):
    say(data, "Remind me.")
    fake.script = queue(reply(calls=[("set_timer", {"minutes": "1", "note": note})]), reply("Done."))
    [turn] = wake(data, client)["turns"]
    return next(s for s in store.load_record(data, turn["run_id"])["steps"] if s["kind"] == "tool")


def test_the_timer_limit_counts_waiting_timers_only(data, ollama):
    # (call, for the owner) A long-lived agent does not run out of timers: delivered ones are
    # dropped from timers.json when room is needed, and only waiting ones count.
    fake, client = ollama
    made(data)
    actor_state.write(data, NAME, "timers.json", [{**timer(k), "id": f"{NAME}/99/t{k}"} for k in range(1, 17)])
    assert set_timer_turn(data, client, fake)["verdict"] == "refused"
    # Delivered (recorded as the server's deliver does; their mailbox messages left out, so
    # the next wake has only the new message to handle).
    actor_state.write(data, NAME, "deliveries.json",
                      [{"timer": t["id"], "message": "000001", "at": T0.isoformat()} for t in actor_state.due(data, NAME, T0)])
    assert set_timer_turn(data, client, fake)["verdict"] == "ran"
    timers = actor_state.read(data, NAME, "timers.json")
    delivered = {d["timer"] for d in actor_state.read(data, NAME, "deliveries.json")}
    assert len([t for t in timers if t["id"] not in delivered]) == 1 and len(timers) <= actor_state.MAX_TIMERS


def test_a_timer_dropped_after_delivery_is_not_set_again_by_a_replay(data, ollama, crashes):
    fake, client = ollama
    made(data)
    say(data, "Remind me.")
    arguments = {"minutes": "1", "note": "water"}
    fake.script = queue(reply(calls=[("set_timer", arguments)]), reply("Done."))
    with pytest.raises(actor_turn.Crashed):
        wake(data, client, crash_at="call:1")
    # By hand: the timer the turn's effect would have written, delivered and then dropped,
    # with the journal holding only its intent (the process died before "done").
    key = f"{NAME}/1/t1"
    actor_state.write(data, NAME, "timers.json", [{**timer(1), "id": key}])
    actor_state.deliver(data, NAME, T0 + timedelta(minutes=5))
    actor_state.write(data, NAME, "timers.json", [])
    [open_turn] = actor_state.read(data, NAME, "turns.json")
    TurnJournal.load(data, open_turn["run_id"]).put(
        {"step": "t1", "kind": "tool", "inputs_sha256": actor_turn.sha({"step": "t1", "tool": "set_timer", "arguments": arguments}),
         "verdict": "ran", "content": "", "key": key, "state": "intent", "at": T0.isoformat()})
    fake.script = queue(reply("Done."), reply("Watered."))  # the open turn, then the timer's own message
    report = wake(data, client)
    assert [t["state"] for t in report["turns"]] == ["handled", "handled"]
    assert actor_state.read(data, NAME, "timers.json") == []


def test_a_failed_message_keeps_its_reason_in_turns(data, ollama):
    # (call, for the owner) A failed message is not retried; the person sends it again. Its
    # reason is kept with its turn so the page can show it.
    fake, client = ollama
    made(data)
    say(data, "Loop.")
    fake.script = lambda body: reply(calls=[("lookup_note", {"key": "greenhouse-a"})])
    [turn] = wake(data, client)["turns"]
    assert (turn["state"], turn["ended"]) == ("failed", "call_budget")
    [saved] = actor_state.read(data, NAME, "turns.json")
    assert saved["state"] == "failed" and saved["ended"] == "call_budget" and "8 model calls" in saved["detail"]
    assert actor_state.pending(data, NAME) == []
