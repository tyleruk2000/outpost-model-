"""Shared pieces of the distillation lesson's route, job and fixture tests (phase 3b, lab-asr.4).

- `recorded_rows()`: the recorded set's kept lines, cleaned again from its committed
  record (`fixtures/distil/recorded_set/`) with no model call, as phase 3 trained on.
- `write_set`: a set written straight into a data folder (its plan, funnel and kept
  lines), for tests that train a student without writing a set first.
- `STAND_IN`: fourteen queries written for these tests, two a label, that stand in for
  the authored test split. **No test reads the real test split**: the lesson's one read of
  it is phase 3's committed record, and a student scored here is scored on these.
- `Teacher`: a scripted teacher for the fake Ollama. Generation calls are answered with
  the recorded set's real replies, call by call; labelling calls with copies of the real
  teacher's replies (`fakes/distil_teacher.py`) carrying the label the recorded
  labelling pass gave the line (or, for a stand-in query, the label written beside it),
  and a reply cut short for each line whose recorded reply could not be read.
"""

import json
import threading
from functools import cache
from pathlib import Path

import httpx

from fakes import distil_teacher as fake
from fakes.ollama import FakeOllama
from modellab.distil import experiment, store, task, topics

HERE = Path(__file__).parent / "fixtures" / "distil"
RECORD = HERE / "recorded_set"
PAGE = {"x-modellab-page": "1"}
SHOW = {"capabilities": ["completion"], "details": {"parameter_size": "2.0B", "quantization_level": "Q4_K_M"},
        "model_info": {"general.parameter_count": 2031739904}}
TEACHER_FACTS = {"model": "qwen3:1.7b", "version": "0.40.16", "digest": "d" * 64}

# Written for these tests, not taken from the authored sets: (id, query, label, what the
# scripted teacher answers). The teacher is wrong on four, so copied mistakes have rows.
STAND_IN_ROWS = [
    ("x01", "rain barrel for drinking", "water", "water"),
    ("x02", "bleach drops per litre", "water", "medical"),
    ("x03", "tinned soup shelf life", "food", "food"),
    ("x04", "camping stove meals", "food", "food"),
    ("x05", "spare batteries for a lamp", "power", "power"),
    ("x06", "car charger for a phone", "power", "contact"),
    ("x07", "plaster for a cut knee", "medical", "medical"),
    ("x08", "fever in a toddler", "medical", "medical"),
    ("x09", "sandbags by the door", "hazard", "hazard"),
    ("x10", "ice on the path", "hazard", "other"),
    ("x11", "street group chat", "contact", "contact"),
    ("x12", "wind up radio stations", "contact", "power"),
    ("x13", "darts league results", "other", "other"),
    ("x14", "cheap train tickets", "other", "other"),
]
STAND_IN = tuple(task.Item(id=row[0], query=row[1], label=row[2], tags=("plain",)) for row in STAND_IN_ROWS)
STAND_IN_TEACHER = {row[1]: row[3] for row in STAND_IN_ROWS}


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


@cache
def summary() -> dict:
    return json.loads((RECORD / "summary.json").read_text(encoding="utf-8"))


@cache
def _recorded_rows() -> str:
    settings = summary()["settings"]
    _, rows = topics.clean(settings, topics.planned_calls(settings), read_lines(RECORD / "generation.jsonl"), [], {},
                           calls=experiment.readings_of(read_lines(RECORD / "labels.jsonl")))
    return json.dumps(rows)


def recorded_rows() -> list[dict]:
    return json.loads(_recorded_rows())


def small_rows(per_label: int = 22, held_per_label: int = 3) -> list[dict]:
    """A few of the recorded lines a label: enough to pass the 20-a-label check, quick to train on."""
    rows, counted = [], {}
    for row in recorded_rows():
        key = (row["label"], row["split"])
        limit = per_label if row["split"] == "train" else held_per_label
        if counted.get(key, 0) < limit:
            counted[key] = counted.get(key, 0) + 1
            rows.append(row)
    return rows


def write_set(data_dir, rows: list[dict], *, state: str = "complete") -> str:
    """A set in the data folder as a finished job leaves one, with these kept lines."""
    kept = store.SetStore(data_dir)
    set_id = store.new_id()
    settings, _ = topics.settings({"repeats": 1})
    kept.write_plan({"v": 1, "id": set_id, "settings": settings, "calls": 42, "teacher": dict(TEACHER_FACTS),
                     "state": state, "phase": "done", "created": "2026-12-28T10:00:00.000+00:00", "runs": [],
                     "error": None})
    kept.write_json(set_id, "funnel.json", {"counts": {"train": sum(r["split"] == "train" for r in rows),
                                                       "held": sum(r["split"] == "held" for r in rows)}},
                    limit=store.MAX_FUNNEL_BYTES)
    kept.write_rows(set_id, "set.jsonl", rows)
    return set_id


@cache
def _recorded_replies() -> dict:
    """Call number to the recorded reply's text, and line to the recorded teacher's label."""
    calls = {entry["call"]: generate_content(entry) for entry in read_lines(RECORD / "generation.jsonl")
             if entry.get("ended") == "ok"}
    labels = {entry["text"]: entry["label"] for entry in read_lines(RECORD / "labels.jsonl")
              if entry.get("ended") == "ok" and entry.get("label")}
    unreadable = {entry["text"] for entry in read_lines(RECORD / "labels.jsonl")
                  if not (entry.get("reading") or {}).get("readable")}
    return {"calls": calls, "labels": labels, "unreadable": unreadable}


def generate_content(entry: dict) -> str:
    return json.loads(entry["reply"])["message"]["content"]


class Teacher:
    """The scripted teacher: `script(body)` for `FakeOllama`.

    Generation call number `hold_at` (counted from 1 as they arrive), or labelling call
    `hold_label_at`, waits for `release` after setting `entered`; from generation call
    `fail_from` on, every generation call is refused."""

    def __init__(self, *, hold_at: int | None = None, hold_label_at: int | None = None,
                 fail_from: int | None = None):
        self.generated = 0
        self.hold_label_at = hold_label_at
        self.labelled: list[str] = []
        self.general: list[str] = []
        self.hold_at = hold_at
        self.fail_from = fail_from
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, body: dict):
        query = fake.query_of(body)
        if query is not None:
            self.labelled.append(query)
            if self.hold_label_at is not None and len(self.labelled) == self.hold_label_at:
                self.entered.set()
                self.release.wait(30)
            if query in _recorded_replies()["unreadable"]:
                return fake.unreadable_reply()
            said = STAND_IN_TEACHER.get(query) or _recorded_replies()["labels"].get(query) or "other"
            return fake.label_reply(said)
        if "format" not in body and "seed" not in body.get("options", {}):
            question = body["messages"][0]["content"]
            self.general.append(question)
            return fake.generation_reply([f"The answer to {question} is 84."], eval_count=12)
        self.generated += 1
        call = body["options"]["seed"] - summary()["settings"]["seed"]
        if self.hold_at is not None and self.generated == self.hold_at:
            self.entered.set()
            self.release.wait(30)
        if self.fail_from is not None and self.generated >= self.fail_from:
            return httpx.Response(500, json={"error": "the stand-in refuses"})
        content = _recorded_replies()["calls"].get(call, "")
        return fake.generation_reply(content.splitlines())


def ollama(script, *, models=("qwen3:1.7b", "qwen3:0.6b")) -> FakeOllama:
    return FakeOllama(models=list(models), show=SHOW, script=script)


def connect(lab, fake_ollama: FakeOllama) -> None:
    """Send the lesson's Ollama calls to the stand-in, in process."""
    lab.app.state.distil.transport = httpx.MockTransport(fake_ollama)
    lab.app.state.distil.students.test_items = lambda: STAND_IN


def wait_for(predicate, seconds: float = 60.0):
    import time
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("timed out waiting")

