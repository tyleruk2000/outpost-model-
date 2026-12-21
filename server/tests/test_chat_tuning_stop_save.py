"""Stop in the chat lesson keeps the completed updates: the run saves the step it stopped at.

The lesson saves on a fixed schedule (steps 0, 1, 4, 8 and 12). Stop takes effect once
the update in progress has finished; if that step has no save, the run saves it before it
ends, complete and checked like any other save, or not at all.
"""
import pytest

from chat_drive_harness import Lesson
from modellab.errors import LabError

STOP = {'stop': True}


def press(stop, forced):
    stop.set()


def saves(lesson):
    root = lesson.store.root / lesson.run.id / 'checkpoints'
    return sorted(int(p.name[5:-3]) for p in root.iterdir() if p.name.startswith('step_')) if root.is_dir() else []


def events(lesson, kind):
    return [row['step'] for row in lesson.store.read_metrics(lesson.run.id) if row.get('type') == kind]


def save_commands(lesson):
    return [payload for native in lesson.natives for command, payload in native.log if command == 'save']


@pytest.mark.parametrize('step', [2, 3, 5, 6, 7, 9, 10, 11])
def test_stop_between_scheduled_saves_saves_that_step(tmp_path, monkeypatch, step):
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={('update', step): press})
    scheduled = [s for s in (0, 1, 4, 8) if s < step]
    assert saves(lesson) == scheduled + [step]
    assert save_commands(lesson) == [{}] * len(scheduled) + [STOP]
    assert events(lesson, 'run.checkpoint') == scheduled + [step]
    # The step's own row comes before its save: the update finished, then Stop saved it.
    rows = [(row['type'], row['step']) for row in lesson.store.read_metrics(lesson.run.id)]
    assert rows[-2:] == [('run.step', step), ('run.checkpoint', step)]
    assert lesson.compared == []


@pytest.mark.parametrize('hook', [('save', 0), ('update', 1), ('update', 4), ('save', 8), ('update', 8)])
def test_stop_on_a_scheduled_save_adds_nothing(tmp_path, monkeypatch, hook):
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={hook: press})
    assert STOP not in save_commands(lesson)
    assert saves(lesson) == [s for s in (0, 1, 4, 8) if s <= hook[1]]


def test_stop_before_the_model_opens_saves_nothing(tmp_path, monkeypatch):
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(stop_at_start=True)
    assert lesson.natives == [] and saves(lesson) == []


def test_stop_racing_the_last_update_finishes_with_the_scheduled_save(tmp_path, monkeypatch):
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={('update', 12): press})
    assert saves(lesson) == [0, 1, 4, 8, 12]
    assert STOP not in save_commands(lesson)


def test_pressing_stop_again_during_the_save_saves_once(tmp_path, monkeypatch):
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={('update', 6): press, ('save', 6): press})
    assert save_commands(lesson).count(STOP) == 1
    assert saves(lesson) == [0, 1, 4, 6]


@pytest.mark.parametrize('moment', ['while_the_child_saves', 'while_the_lab_copies_the_save'])
def test_lab_forcing_the_child_during_the_stop_save_publishes_nothing(tmp_path, monkeypatch, moment):
    """Stop, then the lab shuts down (which forces the child to end) part way through saving."""
    def stop_and_force(stop, forced):
        stop.set()
        forced.set()

    def force(stop, forced):
        forced.set()
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={('update', 6): stop_and_force} if moment == 'while_the_child_saves'
                 else {('update', 6): press, ('save', 6): force})
    assert saves(lesson) == [0, 1, 4]
    assert events(lesson, 'run.checkpoint') == [0, 1, 4]
    assert not list((lesson.store.root / lesson.run.id / 'checkpoints').glob('.*'))


def test_a_child_that_fails_the_stop_save_fails_the_run_and_keeps_earlier_saves(tmp_path, monkeypatch):
    """A child that does not answer in time is ended by its watchdog: the command raises."""
    def stuck(stop, forced):
        raise RuntimeError('native training deadline exceeded')
    lesson = Lesson(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError):
        lesson.drive(hooks={('update', 6): press, ('save', 6): stuck})
    assert saves(lesson) == [0, 1, 4]
    assert events(lesson, 'run.checkpoint') == [0, 1, 4]


def test_continue_carries_on_from_the_stop_save(tmp_path, monkeypatch):
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={('update', 6): press})
    lesson.drive(resume_step=6, hooks={('update', 10): press})
    restored = lesson.natives[-1].log
    assert ['restore', {'step': 6, 'sha256': restored[3][1]['sha256']}] == restored[3]
    assert saves(lesson) == [0, 1, 4, 6, 8, 10]
    lesson.drive(resume_step=10)
    assert saves(lesson) == [0, 1, 4, 6, 8, 10, 12]
    assert [step for step, _ in lesson.compared] == [12]
    # After each rewind the history has each step once, in order.
    assert events(lesson, 'run.step') == list(range(1, 13))


def test_a_run_with_stop_saves_reads_back(tmp_path, monkeypatch):
    from modellab.tuning.chat_saved import run_evidence, evidence, latest
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={('update', 6): press}, measured=True)
    run = lesson.store.get(lesson.run.id, measure=False)
    summary, revisions = run_evidence(lesson.store, run)
    assert summary.saved_steps == (0, 1, 4, 6)
    assert latest(lesson.store, run) == 6
    step = evidence(lesson.store, run, 6, revisions[6])
    assert step.checkpoint.step == 6 and step.checkpoint.optimiser == 'adamw'
    assert step.row.id == lesson.inputs.preparation.rows[1].id
    assert step.checkpoint.file_bytes == (lesson.store.root / run.id / 'checkpoints' / 'step_6.pt').stat().st_size


def test_every_stop_save_fits_the_saved_catalogue(tmp_path, monkeypatch):
    """Stopped after every possible update and continued: thirteen saves, all readable."""
    from modellab.tuning.chat_saved import run_evidence
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={('update', 2): press})
    for previous, nxt in [(2, 3), (3, 5), (5, 6), (6, 7), (7, 9), (9, 10), (10, 11)]:
        lesson.drive(resume_step=previous, hooks={('update', nxt): press})
    lesson.drive(resume_step=11)
    summary, _ = run_evidence(lesson.store, lesson.store.get(lesson.run.id, measure=False))
    assert summary.saved_steps == tuple(range(13))


def test_contract_admits_every_completed_step_and_no_other():
    from modellab.tuning import chat_lesson_contract as c
    assert c.STOP_SAVE_STEPS == (2, 3, 5, 6, 7, 9, 10, 11)
    assert c.disk_budget()['checkpoint_slots_bytes'] == 14 * c.STAGE_LIMITS['checkpoint_bytes']


def test_a_stop_save_is_counted_and_deleted_with_its_run(tmp_path, monkeypatch):
    """Storage measures the run folder and deleting the run removes it whole; no special case."""
    lesson = Lesson(tmp_path, monkeypatch)
    lesson.drive(hooks={('update', 6): press})
    run = lesson.store.get(lesson.run.id)
    folder = lesson.store.root / run.id
    assert run.checkpoints == [0, 1, 4, 6]
    assert run.disk_bytes >= sum(p.stat().st_size for p in (folder / 'checkpoints').iterdir())
    lesson.store.delete(run.id)
    assert not folder.exists()


def test_export_refuses_a_stop_save(tmp_path):
    from modellab.tuning.chat_export import folder
    with pytest.raises(LabError) as caught:
        folder(tmp_path, 'abc123abc123', 6)
    assert caught.value.code == 'chat_export_step'
