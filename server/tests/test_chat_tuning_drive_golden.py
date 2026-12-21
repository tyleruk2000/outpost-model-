"""A chat lesson run that is not stopped between saves leaves exactly what it left before
saving on Stop was added: the same child commands, events, saved files and comparison call.

The expected record (fixtures/chat_tuning_drive_golden.json) was written from the run loop
as it was before that change (commit 658a1609) and must not be regenerated to make this
pass. The stand-in child is in chat_drive_harness.py; the checkpoint bytes are laid out
by the stand-in, so this covers the parent, not the native child's own file bytes.
"""
import json
from pathlib import Path

import pytest

from chat_drive_harness import Lesson

GOLDEN = Path(__file__).parent / 'fixtures' / 'chat_tuning_drive_golden.json'


def scenarios(tmp_path, monkeypatch):
    """Each scenario's record. Run ids differ per store, so they are replaced by 'RUN'."""
    out = {}

    full = Lesson(tmp_path / 'full', monkeypatch)
    full.drive()
    out['twelve_updates_without_stop'] = full.record()

    # Stop pressed during update 4, a scheduled save: the save at step 4 is the last.
    at_save = Lesson(tmp_path / 'at_save', monkeypatch)
    at_save.drive(hooks={('update', 4): lambda stop, forced: stop.set()})
    out['stopped_on_a_scheduled_save'] = at_save.record()
    # Continue from that save to the end.
    at_save.drive(resume_step=4)
    out['continued_from_a_scheduled_save'] = at_save.record()

    # Stop before the run opened anything.
    early = Lesson(tmp_path / 'early', monkeypatch)
    early.drive(stop_at_start=True)
    out['stopped_before_opening'] = early.record()

    text = json.dumps(out, sort_keys=True, indent=1)
    for lesson in (full, at_save, early):
        text = text.replace(lesson.run.id, 'RUN')
    return json.loads(text)


def test_runs_not_stopped_between_saves_are_unchanged(tmp_path, monkeypatch):
    assert scenarios(tmp_path, monkeypatch) == json.loads(GOLDEN.read_text())
