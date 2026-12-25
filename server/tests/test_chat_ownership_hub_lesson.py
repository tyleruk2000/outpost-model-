"""The prior-job guard settles the Hub lesson's run folders (owner's approval of
21 December 2026), and nothing else it does changed.

`chat_ownership.assert_jobs_settled` is source-locked (`runtime/gpt2_product`). The line
it gained calls `hub_lesson.jobs.inspect_jobs`: a Hub lesson folder whose child was
started (`launched`) and has no confirmed receipt refuses native work with
`chat_ownership_unresolved`, as an unsettled chat job does. `hub_lesson/jobs.py` joined
the same lock with the owner's approval of 22 December 2026 (locked batch 3).
"""
import json
import os

import pytest

from modellab.errors import LabError
from modellab.events import EventBus
from modellab.hub_lesson import jobs as hub_jobs
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.tuning.chat_ownership import assert_jobs_settled

CONFIRMED = {"child_exit_confirmed": True, "return_code": 0}
RUN = "a" * 32


def _outcome(root) -> str:
    try:
        assert_jobs_settled(root)
    except LabError as error:
        return f"{error.code} {error.status}"
    return "settled"


def _hub_job(root, name=RUN, *, launched=True, receipt=CONFIRMED):
    job = hub_jobs.make_job(root, name)
    if launched:
        (job / hub_jobs.LAUNCHED).write_bytes(b"")
    if receipt is not None:
        (job / hub_jobs.RECEIPT).write_text(json.dumps(receipt))
    return job


def _write(path, value=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(CONFIRMED if value is None else value))


def _dir(path):
    path.mkdir(parents=True, exist_ok=True)


# Every layout the guard read before the Hub lesson line, and what it answered then
# (recorded from the guard as it was at main 6fd97314, before the line was added).
LAYOUTS = {
    "nothing": (lambda root: None, "settled"),
    "empty chat root": (lambda root: _dir(root / "chat-tuning-jobs"), "settled"),
    "chat job confirmed": (lambda root: _write(root / "chat-tuning-jobs" / "worker-one" / "supervisor.json"), "settled"),
    "chat job without receipt": (lambda root: _dir(root / "chat-tuning-jobs" / "probe-one"),
                                 "chat_ownership_unresolved 409"),
    "chat job unconfirmed": (lambda root: _write(root / "chat-tuning-jobs" / "tuned-one" / "supervisor.json",
                                                 {"child_exit_confirmed": False, "return_code": 0}),
                             "chat_ownership_unresolved 409"),
    "chat sentinel": (lambda root: _write(root / "chat-tuning-jobs" / "outside-sentinel"), "settled"),
    "chat unexpected": (lambda root: _dir(root / "chat-tuning-jobs" / "other"), "chat_ownership_unresolved 409"),
    "chat root a file": (lambda root: _write(root / "chat-tuning-jobs"), "chat_ownership_unresolved 409"),
    "empty gpt2 root": (lambda root: _dir(root / "gpt2-work"), "settled"),
    "gpt2 unexpected": (lambda root: _dir(root / "gpt2-work" / "not-a-uuid"), "chat_ownership_unresolved 409"),
    "empty export root": (lambda root: _dir(root / "chat-export-jobs"), "settled"),
    "export confirmed": (lambda root: _write(root / "chat-export-jobs" / ("export-" + "0" * 32) / "supervisor.json"),
                         "settled"),
    "export without receipt": (lambda root: _dir(root / "chat-export-jobs" / ("export-" + "1" * 32)),
                               "chat_ownership_unresolved 409"),
    "export unexpected": (lambda root: _dir(root / "chat-export-jobs" / "export-x"), "chat_ownership_unresolved 409"),
    "unrelated folder": (lambda root: _dir(root / "datasets" / "anything"), "settled"),
}


@pytest.mark.parametrize("name", sorted(LAYOUTS))
@pytest.mark.parametrize("hub", ["absent", "empty", "settled", "never started"])
def test_every_earlier_answer_is_unchanged_beside_a_settled_or_absent_hub_lesson(tmp_path, name, hub):
    make, expected = LAYOUTS[name]
    make(tmp_path)
    if hub == "empty":
        _dir(hub_jobs.jobs_dir(tmp_path))
    elif hub == "settled":
        _hub_job(tmp_path)
    elif hub == "never started":
        _hub_job(tmp_path, launched=False, receipt=None)
    assert _outcome(tmp_path) == expected


@pytest.mark.parametrize("receipt", [None, {"child_exit_confirmed": False, "return_code": None},
                                     {"child_exit_confirmed": True, "return_code": None}, []])
def test_a_started_hub_lesson_child_without_a_confirmed_end_is_unsettled(tmp_path, receipt):
    job = _hub_job(tmp_path, receipt=None)
    if receipt is not None:
        (job / hub_jobs.RECEIPT).write_text(json.dumps(receipt))
    assert _outcome(tmp_path) == "chat_ownership_unresolved 409"
    (job / hub_jobs.RECEIPT).write_text(json.dumps(CONFIRMED))
    assert _outcome(tmp_path) == "settled"


def test_an_unexpected_entry_in_the_hub_lesson_jobs_folder_is_unsettled(tmp_path):
    _hub_job(tmp_path)
    (hub_jobs.jobs_dir(tmp_path) / ".DS_Store").write_bytes(b"\0")  # Finder's: passed over
    assert _outcome(tmp_path) == "settled"
    (hub_jobs.jobs_dir(tmp_path) / "notes").mkdir()
    assert _outcome(tmp_path) == "chat_ownership_unresolved 409"


def test_a_linked_hub_lesson_folder_is_unsettled(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    _hub_job(elsewhere)
    data = tmp_path / "data"
    data.mkdir()
    os.symlink(elsewhere / hub_jobs.COLLECTION, data / hub_jobs.COLLECTION)
    assert _outcome(data) == "chat_ownership_unresolved 409"


def test_an_unsettled_hub_lesson_child_blocks_native_chat_work(tmp_path):
    """Native chat work (own-examples training, the chat export, GPT-2 jobs) takes the
    shared heavy slot through `auxiliary_operation`, which asks the guard first."""
    worker = TrainingWorker(tmp_path, EventBus(), RunStore(tmp_path))
    job = _hub_job(tmp_path, receipt=None)
    with pytest.raises(LabError) as refused:
        with worker.auxiliary_operation("export", lambda: False):
            pytest.fail("native work started beside an unsettled Hub lesson child")
    assert refused.value.code == "chat_ownership_unresolved" and refused.value.status == 409
    assert refused.value.message == "A managed model job has no verified record that its child process ended."
    assert worker.work_status() == (None, 0, False)  # the slot was given back
    (job / hub_jobs.RECEIPT).write_text(json.dumps(CONFIRMED))
    with worker.auxiliary_operation("export", lambda: False) as lease:
        lease.confirm_teardown()
    hub_jobs.remove(job)
    with worker.auxiliary_operation("export", lambda: False) as lease:
        lease.confirm_teardown()
