"""The web fixture for the dataset build's flow (lab-e5i phase 5), made by the lab's own server code.

`web/src/features/datasets/buildFlowFixture.json` holds datasets as `GET /api/datasets/{id}`
returns them, each built by the real build code in the background (as a folder, a web page
or a Hub source is), with its reader in a child process as in the running lab:

- `live`: one build read back through the route each time it recorded the start of a stage
  (`builds._record_stage` writes the report into the dataset's record then), then `ready`.
- `failed`: a build whose reader refused its input, during the read stage.
- `cancelled`: a build cancelled while its reader was working.

The text is made up for the fixture. Times, CPU and memory are from the machine that made it.

Without `MODELLAB_WRITE_BUILD_FLOW_FIXTURE=1` the builds are made again and their shape is
compared with the saved file. With it the file is written again:

    cd server && MODELLAB_WRITE_BUILD_FLOW_FIXTURE=1 uv run --offline pytest tests/test_dataset_build_flow_fixture.py -q
"""

import json
import os
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "web" / "src" / "features" / "datasets" / "buildFlowFixture.json"
ABOUT = ("Made by the lab's own server code (server/tests/test_dataset_build_flow_fixture.py): datasets built in the "
         "background by the real build code, with the reader in a child process, read back through GET /api/datasets/{id}. "
         "The text is made up. Times, CPU and memory are from the machine that made it. "
         "Remake it with MODELLAB_WRITE_BUILD_FLOW_FIXTURE=1.")
TEXT = "The station log records the reading before the valve is opened.\n" * 40


def _post(lab, name):
    reply = lab.client.post("/api/datasets", json={"name": name, "private": False, "sources": [
        {"type": "text", "title": "Station log", "text": TEXT}]})
    assert reply.status_code == 200, reply.text
    return reply.json()


def _wait(lab, dataset_id, status):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        saved = lab.client.get(f"/api/datasets/{dataset_id}").json()
        if saved["status"] == status:
            return saved
        time.sleep(0.02)
    raise AssertionError(f"The dataset did not become {status}.")


def _refuse(*args, **kwargs):
    from modellab.errors import LabError

    raise LabError("fixture_reader_failed", "The fixture's reader refused the input.")


def _make(lab, monkeypatch) -> dict:
    from modellab.datasets import builds

    out = {"about": ABOUT}
    monkeypatch.setattr(builds, "needs_background", lambda *_: True)
    monkeypatch.setattr(builds, "READ_IN_CHILD", True)

    # Read back each time the build records a stage's start, as the page does when the build's progress moves on.
    live: list[dict] = []
    original = builds._record_stage

    def recorded(data_dir, info, build, stage):
        original(data_dir, info, build, stage)
        live.append(lab.client.get(f"/api/datasets/{info.id}").json())
    monkeypatch.setattr(builds, "_record_stage", recorded)
    dataset = _post(lab, "Station log")
    live.append(_wait(lab, dataset["id"], "ready"))
    out["live"] = live
    monkeypatch.setattr(builds, "_record_stage", original)

    monkeypatch.setattr(builds, "READ_IN_CHILD", False)
    monkeypatch.setattr(builds, "READ", _refuse)
    out["failed"] = _wait(lab, _post(lab, "Station log, refused")["id"], "failed")

    held, released = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        held.set()
        released.wait(10)
        raise RuntimeError("cancelled")
    monkeypatch.setattr(builds, "READ", slow)
    dataset = _post(lab, "Station log, cancelled")
    assert held.wait(10)
    out["cancelled"] = lab.client.post(f"/api/datasets/{dataset['id']}/cancel").json()
    released.set()
    with builds.builds_lock:
        build = builds._builds.get(dataset["id"])
    if build is not None and build.thread is not None:
        build.thread.join(5)
    return out


def _shape(dataset: dict) -> dict:
    """What the drift check compares: what the flow draws, without times."""
    report = dataset["build_report"]
    return {"status": dataset["status"], "error": (dataset.get("error") or {}).get("code"),
            "outcome": report["outcome"], "processor": report["processor"],
            "stages": [[s["stage"], s["end_ms"] is None] for s in report["stages"]], "output": report["output"] is not None}


def test_the_build_flow_fixture_is_made_by_the_server(lab, monkeypatch):
    made = _make(lab, monkeypatch)
    text = json.dumps(made)
    assert str(lab.data_dir) not in text and "/private/" not in text and "/Users/" not in text
    live = made["live"]
    # One read at each stage's start: the stage just begun has no end, every earlier one has.
    assert [_shape(d)["stages"] for d in live] == [
        [["sources", True]], [["sources", False], ["read", True]], [["sources", False], ["read", False], ["publish", True]],
        [["sources", False], ["read", False], ["publish", False]]]
    assert [d["status"] for d in live] == ["building"] * 3 + ["ready"]
    assert [d["build_report"]["outcome"] for d in live] == ["building"] * 3 + ["ready"]
    assert _shape(made["failed"]) == {"status": "failed", "error": "fixture_reader_failed", "outcome": "failed", "processor": "python",
                                      "stages": [["sources", False], ["read", False]], "output": False}
    assert _shape(made["cancelled"])["outcome"] == "cancelled"
    assert _shape(made["cancelled"])["stages"] == [["sources", False], ["read", True]]
    if os.environ.get("MODELLAB_WRITE_BUILD_FLOW_FIXTURE") == "1":
        FIXTURE.write_text(json.dumps(made, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    saved = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert saved["about"] == ABOUT and set(saved) == set(made)
    assert [_shape(d) for d in saved["live"]] == [_shape(d) for d in made["live"]]
    for name in ("failed", "cancelled"):
        assert _shape(saved[name]) == _shape(made[name]), name
        assert set(saved[name]) == set(made[name]), name
