"""The fake machine (`fleet_fake_peer.FakeMachine`) as a process of its own, for the
end-to-end specs (`e2e/fleet-processes.mjs` starts it). A helper, not a test file.

It listens on 127.0.0.1 on a port the system chooses, with the key and identity it is
given, and is steered over its standard input: one JSON object a line, one JSON answer
a line on its standard output. The first line configures it:

    {"key": "<64 hex>", "machine": "<32 hex>", "folder": "<its temporary folder>"}

and it answers `{"port": N}`. Every later line is a command (`op`):

- `mode` (`mode`): one of the fake's modes (`good`, `key_rejected`, `clock_ahead_400`, ...).
- `hello` (`patch`): fields of hello's answer replaced (a hostile name, a small
  `max_dataset_bytes`); `{}` puts it back.
- `report` (`patch`): fields of every run's report replaced (`status`, `step`, ...).
- `rows` (`rows`): the metric rows every run's pages give, as given.
- `refuse` (`method`, `path`, `status`, `error`): answer that operation with this signed
  refusal until `refuse` with `path` null; `path` is the part after `/api/fleet/peer/v1/`.
- `machine` (`machine`): answer with another identity from now on.
- `runs`: the runs it holds, `{id: {"status", "controller"}}`; `run` (`id`, `patch`)
  changes one (`controller` to make it another lab's).
- `requests`: what it received, `["POST hello", "PUT datasets/<upload>", ...]`;
  `clear` forgets that list.

When its standard input ends (the spec's process stopped, however it stopped) it closes
its server, removes its folder and exits, so it cannot outlive the spec that started it.
"""

import json
import re
import shutil
import signal
import sys
from pathlib import Path

from fleet_fake_peer import FakeMachine
from modellab.fleet import protocol


class SteeredMachine(FakeMachine):
    """The fake machine, with answers a spec can change between exchanges."""

    def __init__(self, **options):
        self.hello_patch: dict = {}
        self.report_patch: dict = {}
        self.refusals: dict[tuple[str, str], tuple[int, dict]] = {}
        super().__init__(**options)

    def _hello(self) -> dict:
        return {**super()._hello(), **self.hello_patch}

    def _report(self, run_id: str, run: dict) -> dict:
        return {**super()._report(run_id, run), **self.report_patch}

    def route(self, method, path, query, body, controller):
        operation = path[len(protocol.PEER_PREFIX):]
        for (refused_method, pattern), (status, answer) in self.refusals.items():
            if refused_method == method and re.fullmatch(pattern, operation):
                return status, answer
        return super().route(method, path, query, body, controller)


def _command(fake: SteeredMachine, command: dict):
    op = command.get("op")
    if op == "mode":
        fake.mode = command["mode"]
    elif op == "hello":
        fake.hello_patch = dict(command["patch"])
    elif op == "report":
        fake.report_patch = dict(command["patch"])
    elif op == "rows":
        fake.metric_rows = list(command["rows"])
    elif op == "refuse":
        key = (command["method"], command["path"] or "")
        if command["path"] is None:
            fake.refusals.clear()
        else:
            fake.refusals[key] = (int(command["status"]), {"error": command["error"]})
    elif op == "machine":
        fake.machine = command["machine"]
    elif op == "runs":
        return {run_id: {"status": run["status"], "controller": run["controller"]} for run_id, run in fake.runs.items()}
    elif op == "run":
        fake.runs[command["id"]].update(command["patch"])
    elif op == "requests":
        with fake._lock:
            return [f"{item['method']} {item['path'][len(protocol.PEER_PREFIX):]}" for item in fake.requests]
    elif op == "clear":
        with fake._lock:
            fake.requests.clear()
    else:
        raise ValueError(f"unknown command {op!r}")
    return True


def main() -> None:
    # A stop by signal still closes the server and removes the folder (the finally below).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    config = json.loads(sys.stdin.readline())
    folder = Path(config["folder"])
    if not folder.name.startswith("modellab-e2e-fake-") or folder.resolve() != folder:
        raise SystemExit("The fake machine's folder must be the temporary folder the spec made for it.")
    fake = None
    try:
        fake = SteeredMachine(key=config["key"], machine=config["machine"], metric_rows=0)
        print(json.dumps({"port": fake.port}), flush=True)
        for line in sys.stdin:
            try:
                answer = {"ok": _command(fake, json.loads(line))}
            except Exception as error:  # noqa: BLE001 - reported to the spec, which fails
                answer = {"error": f"{type(error).__name__}: {error}"}
            print(json.dumps(answer), flush=True)
    finally:
        if fake is not None:
            fake.close()
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
