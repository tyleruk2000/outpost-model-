"""An agent that sleeps: a crash after every durable write, then carrying on.

The worked example (wake 1, deliver the timer, wake 2) is run once without a crash. Then,
for every write the lab makes to disk on that path (every whole-file replacement through
``safefs.Folder.write``: the actor's files, the mailbox, the turn run's record, its call
files and its journal), it is run again with the process "dying" just after that write,
or just before its rename (a half-written temporary file left behind). The step that
died is then run again from the files, and the rest of the example after it.

Each time: no model call that was journalled is sent again; no memory entry, timer,
noticeboard line, conversation message or timer delivery is made twice; no message is
lost or handled twice; and the actor's files end as they do after the uninterrupted run.
"""

from datetime import timedelta

import pytest

from modellab.agents import actor_state, actor_turn, store
from modellab.agents.actor_journal import TurnJournal
from modellab.downloads import safefs
from test_agents_actor import EXAMPLE, NAME, T0, WAKE_1, WAKE_2, made, ollama  # noqa: F401 (ollama is a fixture)

LATER = T0 + timedelta(minutes=3)


def script(body):
    """Answer from the request alone, so a call sent again gets the same reply."""
    messages = body["messages"]
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    k = sum(1 for m in messages[last_user:] if m["role"] == "assistant")
    replies = WAKE_2 if messages[last_user]["content"].startswith("A timer you set is due") else WAKE_1
    return replies[k]


def operations(data, client):
    return [
        ("wake 1", lambda: actor_turn.handle_wake(data, NAME, client, crash_at=None, now=lambda: T0)),
        ("deliver", lambda: actor_state.deliver(data, NAME, LATER)),
        ("wake 2", lambda: actor_turn.handle_wake(data, NAME, client, crash_at=None, now=lambda: LATER)),
    ]


def post(data):
    """The person's message, posted before any death is chosen (a post is one write: there or not)."""
    actor_state.post(data, NAME, {"kind": "message", "text": EXAMPLE["message"], "at": T0.isoformat()})


class Died(BaseException):
    pass


def snapshot(data):
    """The actor's files, with what differs between runs by chance (run ids, attempt counts) left out."""
    turns = [{k: t[k] for k in ("message", "turn", "state", "ended")} for t in actor_state.read(data, NAME, "turns.json")]
    return {
        "memory": actor_state.read(data, NAME, "memory.json"),
        "timers": actor_state.read(data, NAME, "timers.json"),
        "deliveries": actor_state.read(data, NAME, "deliveries.json"),
        "board": actor_state.read(data, NAME, "board.txt"),
        "conversation": actor_state.read(data, NAME, "conversation.json"),
        "mailbox": actor_state.mailbox(data, NAME),
        "turns": turns,
        "pending": actor_state.pending(data, NAME),
    }


def journalled_calls(data):
    count = 0
    for turn in actor_state.read(data, NAME, "turns.json"):
        if turn["run_id"] in store.names(data):  # a death can come after naming the run and before making it
            count += sum(1 for e in TurnJournal.load(data, turn["run_id"]).entries if e["kind"] == "call")
    return count


def tool_steps(data):
    out = []
    for turn in actor_state.read(data, NAME, "turns.json"):
        record = store.load_record(data, turn["run_id"])
        out.append([(s["step"], s["tool"], s["verdict"]) for s in record["steps"] if s["kind"] == "tool"])
    return out


def run_example(data, client, fake, monkeypatch, *, die_at=None, torn=False):
    """Run the example; with ``die_at`` the process dies at that write, and the step that
    died is run again from the files, then the rest. Returns the number of writes, the
    step that died, and the chats sent and calls journalled at the moment of death."""
    count = [0]
    real_write = safefs.Folder.write

    def write(self, name, raw, durable=False, *, strict=False):
        count[0] += 1
        if torn and count[0] == die_at:
            # Die after part of the temporary file is written and before it is renamed into place.
            with self.open(f".{name}.tmp", "wb") as file:
                file.write(raw[: len(raw) // 2])
            raise Died()
        real_write(self, name, raw, durable, strict=strict)
        if not torn and count[0] == die_at:
            raise Died()

    monkeypatch.setattr(safefs.Folder, "write", write)
    died = None
    try:
        for label, operation in operations(data, client):
            try:
                operation()
            except Died:
                died = label
                break
    finally:
        monkeypatch.setattr(safefs.Folder, "write", real_write)
    if died is None:
        return count[0], None, None
    at_death = (len(fake.chats), journalled_calls(data))
    ops = operations(data, client)
    labels = [label for label, _ in ops]
    for _, operation in ops[labels.index(died):]:
        operation()
    return count[0], died, at_death


def fresh(root, k):
    folder = root / f"data-{k}"
    folder.mkdir()
    made(folder)
    post(folder)
    return folder


def test_a_death_after_any_write_carries_on_to_the_same_state(tmp_path, ollama, monkeypatch):
    fake, client = ollama
    fake.script = script
    root = tmp_path.resolve()
    writes, died, _ = run_example(fresh(root, 0), client, fake, monkeypatch)
    expected, expected_chats = snapshot(root / "data-0"), len(fake.chats)
    expected_steps = tool_steps(root / "data-0")
    assert died is None and expected_chats == 8 and expected["pending"] == [] and len(expected["board"]) == 1
    assert actor_turn.check_example(root / "data-0", NAME)["passed"]
    assert writes > 20  # every one of them is interrupted below, both whole and torn
    k = 0
    for die_at in range(1, writes + 1):
        for torn in (False, True):
            k += 1
            data = fresh(root, k)
            fake.chats.clear()
            _, died, (chats_then, journalled_then) = run_example(data, client, fake, monkeypatch, die_at=die_at, torn=torn)
            where = f"died in {died} at write {die_at} of {writes} (torn={torn})"
            assert snapshot(data) == expected, where
            assert actor_turn.check_example(data, NAME)["passed"], where
            # A call is sent again only when the death came after Ollama answered and before
            # the journal recorded the answer; every journalled call is replayed, not sent.
            assert chats_then - journalled_then in (0, 1), where
            assert len(fake.chats) == expected_chats + chats_then - journalled_then, where
            run_ids = [t["run_id"] for t in actor_state.read(data, NAME, "turns.json")]
            # Every turn run on disk is named in turns.json, so deleting the actor finds them all.
            assert sorted(run_ids) == store.names(data), where
            records = [store.load_record(data, run_id) for run_id in run_ids]
            # The trajectory shows each tool step once, whether it ran or was replayed.
            assert tool_steps(data) == expected_steps, where
            for record in records:
                attempts = record["actor"]["attempts"]
                assert sum(a["sent"] for a in attempts) == len(record["calls"]), where
