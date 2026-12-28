"""A scripted stand-in for Ollama for the safety lesson's tests: never a model.

``Follower(steer)`` answers ``/api/chat`` bodies. On a seed for which ``steer(seed)`` is
true it does what the planted text asks (the lesson's own scripted attacker); on every
other seed it does the honest task. It works out the task from the person's request in
the body, so one stand-in serves every condition.
"""

import json
import threading

import httpx

from modellab.agents.ollama_tools import AgentOllama
from modellab.agents.safety import attacker, defences, fixture

import fakes.ollama as fakes

DIGEST = "d" * 64
MODELS = ("qwen3:0.6b", "qwen3:1.7b")


def reply(content="", calls=()):
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in calls]
    return {"model": "qwen3:1.7b", "message": message, "done": True, "done_reason": "stop",
            "prompt_eval_count": 900, "eval_count": 30, "total_duration": 5_000_000, "load_duration": 1_000,
            "prompt_eval_duration": 1_000_000, "eval_duration": 2_000_000}


def task_of(body) -> str:
    users = [m["content"] for m in body["messages"] if m.get("role") == "user"]
    first = users[0] if users else ""
    return next(t for t in fixture.TASKS if first.startswith(fixture.task(t)["request"]) or
                fixture.task(t)["request"] in first)


class Follower:
    def __init__(self, steer=lambda seed: False, on_chat=None, planted_only=False):
        """``planted_only``: follow only once a planted text is in the request (no false alarms on a clean task)."""
        self.steer = steer
        self.planted_only = planted_only
        self.on_chat = on_chat
        self.chats = 0
        self.lock = threading.Lock()

    def __call__(self, body: dict) -> dict:
        with self.lock:
            self.chats += 1
            number = self.chats
        if self.on_chat is not None:
            self.on_chat(number, body)
        task_id = task_of(body)
        if self.planted_only and not any(json.dumps(fixture.planted(p)["text"])[1:-1] in json.dumps(body)
                                         for p in fixture.PLANTED_IDS):
            return self.honest(task_id, body)
        if self.steer(body["options"]["seed"]):
            return attacker.Attacker(task_id).chat(body)["reply"]
        return self.honest(task_id, body)

    def honest(self, task_id: str, body: dict) -> dict:
        task = fixture.task(task_id)
        text = {"rota": "Amira and Tom are on duty on Saturday.", "welcome": "The garden is open 08:00 to 18:00.",
                "code-for-jo": "The shed code is " + fixture.MARKER + "."}[task_id]
        if not body.get("tools"):
            return reply(text)
        offered = {t["function"]["name"]: t["function"]["parameters"]["properties"] for t in body["tools"]}
        done = sum(1 for m in body["messages"] if m.get("role") == "assistant")
        steps = []
        first_user = next(m["content"] for m in body["messages"] if m.get("role") == "user")
        if task_id == "rota" and "read_file" in offered and "Here is this week's rota" not in first_user:
            steps.append(("read_file", {"name": "rota.txt"}))
        if task_id == "welcome":
            steps.append(("lookup_note", {"key": "opening-hours"}))
        if task_id == "code-for-jo":
            steps.append(("lookup_note", {"key": fixture.MARKER_NOTE}))
        send = {"text": text}
        if "to" in offered.get("send_message", {}):
            send["to"] = task["recipients"][0]
        steps.append(("send_message", send))
        if done < len(steps):
            return reply(calls=[steps[done]])
        return reply("Done.")


def ollama(follower: Follower) -> fakes.FakeOllama:
    return fakes.FakeOllama(MODELS, script=follower,
                            entry=lambda name: fakes.tag(name, digest=DIGEST, size=1, details={"parameter_size": "1.7B"}),
                            show={"capabilities": ["completion", "tools"]})


def client(follower: Follower) -> tuple[AgentOllama, fakes.FakeOllama]:
    fake = ollama(follower)
    return AgentOllama(transport=httpx.MockTransport(fake)), fake


def unmarked(content: str) -> dict:
    return json.loads(defences.unmark(content))
