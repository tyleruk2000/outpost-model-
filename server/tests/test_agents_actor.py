"""An agent that sleeps: the actor's state folder, its turn journal, and the turn and the
wake run in the lab's own process with a scripted fake Ollama (no daemon, no network).

The child process, the host and the routes are tested in ``test_agents_actor_process.py``.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest

from modellab.agents import actor_state, durable, store
from modellab.agents.actor_journal import TurnJournal
from modellab.errors import LabError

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
