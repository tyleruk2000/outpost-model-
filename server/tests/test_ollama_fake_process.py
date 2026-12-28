"""The end-to-end suite's stand-in for Ollama (`ollama_fake_process.py`) answers as the tests' own does.

It is started as `e2e/fleet-processes.mjs` starts it: its own process, configured and steered
over standard input. A lab pointed at it with `MODELLAB_OLLAMA_URL` scores the first look
over a real socket and gets the outcomes the in-process stand-in gives; its delay holds a
call; it ends when its standard input ends.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from conftest import running_lab
from evaluation_script import SET, answer
from test_evaluation_routes import PAGE, wait_for

HERE = Path(__file__).resolve().parent
FIRST_LOOK = {"kind": "score", "models": ["qwen3:0.6b"], "prompts": ["template"], "seeds": [1], "temperature": 0.7,
              "cases": "tuning", "first": 10}


class Process:
    def __init__(self, models=("qwen3:0.6b", "qwen3:1.7b")):
        self.child = subprocess.Popen([sys.executable, str(HERE / "ollama_fake_process.py")], cwd=HERE,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.child.stdin.write(json.dumps({"models": list(models)}) + "\n")
        self.child.stdin.flush()
        self.port = json.loads(self.child.stdout.readline())["port"]
        self.address = f"http://127.0.0.1:{self.port}"

    def command(self, **body):
        self.child.stdin.write(json.dumps(body) + "\n")
        self.child.stdin.flush()
        return json.loads(self.child.stdout.readline())

    def close(self):
        if self.child.poll() is None:
            self.child.stdin.close()
            try:
                self.child.wait(10)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait(5)
        self.child.stdout.close()
        self.child.stderr.close()


@pytest.fixture
def stand_in():
    process = Process()
    try:
        yield process
    finally:
        process.close()


def _body(question, prompt="Solve the problem. End with a line 'Answer: <number>'.", seed=1):
    return {"model": "qwen3:0.6b", "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": question}],
            "options": {"seed": seed}, "stream": False}


def test_it_lists_the_models_and_answers_a_chat_as_the_script_does(stand_in):
    tags = httpx.get(f"{stand_in.address}/api/tags", timeout=10).json()
    assert [entry["name"] for entry in tags["models"]] == ["qwen3:0.6b", "qwen3:1.7b"]
    case = SET["cases"][0]
    body = _body(case["question"])
    assert httpx.post(f"{stand_in.address}/api/chat", json=body, timeout=10).json() == answer(body)
    assert stand_in.command(op="chats") == {"ok": [{"model": "qwen3:0.6b", "seed": 1, "judge": False}]}
    assert stand_in.command(op="requests") == {"ok": ["/api/tags", "/api/chat"]}
    assert "error" in stand_in.command(op="unknown")
    assert "error" in stand_in.command(op="delay", seconds=31)


def test_its_delay_holds_each_chat(stand_in):
    assert stand_in.command(op="delay", seconds=0.5) == {"ok": True}
    body = _body(SET["cases"][1]["question"])
    began = time.monotonic()
    httpx.post(f"{stand_in.address}/api/chat", json=body, timeout=10)
    assert time.monotonic() - began >= 0.5


def test_it_ends_when_its_standard_input_ends():
    process = Process(models=["qwen3:0.6b"])
    process.child.stdin.close()
    assert process.child.wait(10) == 0
    process.child.stdout.close()
    process.child.stderr.close()
    with pytest.raises(httpx.ConnectError):
        httpx.get(f"{process.address}/api/tags", timeout=2)


def test_a_lab_pointed_at_it_scores_the_first_look_over_a_real_socket(stand_in, tmp_path, monkeypatch):
    monkeypatch.setenv("MODELLAB_OLLAMA_LOCAL_ONLY", "1")
    monkeypatch.setenv("MODELLAB_OLLAMA_URL", stand_in.address)
    with running_lab(tmp_path / "data") as lab:
        client = lab.client
        client.post("/api/evaluation/sets", json={"from": "garden"})
        listed = client.post("/api/evaluation/connect", headers=PAGE).json()
        assert [m["name"] for m in listed["models"]] == ["qwen3:0.6b", "qwen3:1.7b"]
        started = client.post("/api/evaluation/runs", json={"set_id": "garden", "spec": FIRST_LOOK}, headers=PAGE)
        assert started.status_code == 202, started.json()
        record = wait_for(lab, started.json()["id"])
    assert record["state"] == "complete"
    assert record["summary"]["sent"] == 10 and record["summary"]["not_ok"] == []
    # The template prompt's scripted replies copy the angle brackets: no strict answer line, every tolerant one right.
    assert {(line["scores"]["strict"], line["scores"]["tolerant"]) for line in record["lines"]} == {("no-answer", "right")}
    assert len(stand_in.command(op="chats")["ok"]) == 10
