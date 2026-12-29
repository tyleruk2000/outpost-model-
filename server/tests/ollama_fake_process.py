"""The tests' scripted stand-in for Ollama as a process of its own, for the end-to-end specs.

A helper, not a test file. `e2e/fleet-processes.mjs` `startFakeOllama()` starts it, and a lab
started beside it with `MODELLAB_OLLAMA_URL` at its address sends it every model call. It is
the server tests' `FakeOllama` (`fakes/ollama.py`) behind their loopback server
(`ollama_loopback.serve`, 127.0.0.1, a port the system chooses), answering chats with the
evaluation tests' script (`evaluation_script.answer`), or the narrow lesson's correction
requests with its script (`narrow_script.answer`), so no reply it gives is a real model's.

It is steered over its standard input: one JSON object a line, one JSON answer a line on its
standard output. The first line configures it, `{"models": ["qwen3:0.6b", ...]}`, and it
answers `{"port": N}`. Every later line is a command (`op`):

- `delay` (`seconds`, 0 to 30): wait this long before answering each chat from now on, so a
  spec can see a run going and stop it.
- `chats`: the chat bodies it has answered, each as `{model, seed, judge}`.
- `requests`: the paths it was asked, in order (`/api/tags`, `/api/chat`, ...).

When its standard input ends (the spec's process stopped, however it stopped) it closes its
server and exits, so it cannot outlive the spec that started it.
"""

import json
import signal
import sys
import threading
import time

import narrow_script
from evaluation_script import answer
from fakes.ollama import FakeOllama
from ollama_loopback import serve


class Steered:
    """The script with a delay a spec can change between calls."""

    def __init__(self):
        self.seconds = 0.0
        self._lock = threading.Lock()

    def __call__(self, body):
        with self._lock:
            seconds = self.seconds
        if seconds:
            time.sleep(seconds)
        return narrow_script.answer(body) if narrow_script.handles(body) else answer(body)

    def set(self, seconds):
        seconds = float(seconds)
        if not 0 <= seconds <= 30:
            raise ValueError("delay must be 0 to 30 seconds")
        with self._lock:
            self.seconds = seconds


def _command(fake: FakeOllama, script: Steered, command: dict):
    op = command.get("op")
    if op == "delay":
        script.set(command["seconds"])
        return True
    if op == "chats":
        return [{"model": body.get("model"), "seed": (body.get("options") or {}).get("seed"),
                 "judge": body["messages"][0]["role"] == "user"} for body in list(fake.chats)]
    if op == "requests":
        return list(fake.requests)
    raise ValueError(f"unknown command {op!r}")


def main() -> None:
    # A stop by signal still closes the server (the finally below).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    config = json.loads(sys.stdin.readline())
    models = config.get("models") or ["qwen3:0.6b", "qwen3:1.7b"]
    if not isinstance(models, list) or not all(isinstance(name, str) for name in models):
        raise SystemExit("models must be a list of model names.")
    script = Steered()
    fake = FakeOllama(models=models, script=script)
    address, stop = serve(fake)
    try:
        print(json.dumps({"port": int(address.rsplit(":", 1)[1])}), flush=True)
        for line in sys.stdin:
            try:
                reply = {"ok": _command(fake, script, json.loads(line))}
            except Exception as error:  # noqa: BLE001 - reported to the spec, which fails
                reply = {"error": f"{type(error).__name__}: {error}"}
            print(json.dumps(reply), flush=True)
    finally:
        stop()


if __name__ == "__main__":
    main()
