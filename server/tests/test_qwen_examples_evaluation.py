"""Own-example held-back comparison without a model or a process: the parent's command
sequence with a fake child, Stop, the time budget, a changed output, the side-by-side
rows, provenance on deletion and the switch-off routes. The real arms run in
test_qwen_examples_train_real.py when MODELLAB_TEST_QWEN_TRAIN=1."""
import hashlib
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from modellab.fine_tuning import qwen_evaluation, qwen_evaluation_routes
from modellab.fine_tuning.qwen_contracts import canonical
from modellab.fine_tuning.qwen_process import NativeOwner

OP = '12345678-1234-4234-8234-123456789abc'
IDS = ['tea-steep', 'kettle-fill', 'cup-warm']


class FakeFiles:
    def __init__(self):
        rows = canonical([{'id': i} for i in IDS])
        receipt = dict(group='heldout', input_sha256=hashlib.sha256(rows).hexdigest(),
                       rows=[dict(id=i, split='validation', source_sha256='a' * 64) for i in IDS])
        self.inputs = {'identity.json': canonical(dict(preparation_revision='c' * 64)),
                       'receipt.json': canonical(receipt), 'rows.json': rows}
        self.outputs = {}

    def read_input(self, name, limit):
        return self.inputs[name]

    def read_output(self, name, limit):
        return self.outputs[name]


class FakeArm:
    def __init__(self, files, role, *, corrupt=None, reply=(20, 21, 151645)):
        self.files, self.role, self.corrupt, self.reply = files, role, corrupt, list(reply)
        self.commands = []

    def _reply(self, name, value, **extra):
        raw = canonical(value)
        self.files.outputs[name] = raw
        sha = 'f' * 64 if name == self.corrupt else hashlib.sha256(raw).hexdigest()
        return dict(sha256=sha, bytes=len(raw), **extra)

    def command(self, name, payload):
        self.commands.append((name, payload))
        if name == 'open':
            return self._reply('open.json', dict(role=self.role, frozen_parameters_digest='a' * 64, rows=len(IDS),
                                                 decoding={'max_new_tokens': 64}, adapter=None))
        if name == 'generate':
            index = payload['index']
            return self._reply(f'case-{index}.json', dict(
                index=index, id=IDS[index], output_ids=self.reply, literal_match=index == 0, finish='end_of_turn',
                seconds=0.5, reference_mean_nll=1.5), index=index)
        if name == 'close':
            return self._reply('close.json', dict(status='closed', frozen_parameters_digest='a' * 64))
        raise AssertionError(name)


def owner(role='evaluate-base', **kwargs):
    files = FakeFiles()
    native = NativeOwner.__new__(NativeOwner)
    native.child = SimpleNamespace(role=role, parent=SimpleNamespace(operation=dict(operation_id=OP)))
    native.files, native.backend = files, FakeArm(files, role, **kwargs)
    native.initialised, native.commands_completed, native.closed = True, False, False
    native.cleanup_failed = native.failed = False
    native.observe, native.budget, native.check = None, 600.0, lambda: None
    return native


def test_each_row_is_asked_once_in_order_then_the_arm_closes():
    native = owner()
    seen = []
    native.observe = lambda case: seen.append(case) and False
    result = native.run()
    assert native.backend.commands[0][0] == 'open'
    assert [p for c, p in native.backend.commands if c == 'generate'] == [{'index': 0}, {'index': 1}, {'index': 2}]
    assert native.backend.commands[-1][0] == 'close' and native.commands_completed
    assert [c['id'] for c in result['cases']] == IDS and result['ended'] is None and result['expected'] == IDS
    assert [c['index'] for c in seen if c is not None] == [0, 1, 2]


def test_stop_leaves_the_rest_unasked_and_closes_normally():
    native = owner()
    asked = [0]

    def observe(case):
        if case is not None:
            asked[0] += 1
        return asked[0] >= 1
    native.observe = observe
    result = native.run()
    assert result['ended'] == 'stopped' and [c['id'] for c in result['cases']] == IDS[:1]
    assert native.backend.commands[-1][0] == 'close'


def test_the_arms_time_budget_leaves_rows_not_attempted():
    native = owner()
    native.budget = -1.0
    result = native.run()
    assert result['ended'] == 'time_budget' and result['cases'] == []


@pytest.mark.parametrize('corrupt', ['open.json', 'case-1.json', 'close.json'])
def test_an_output_whose_digest_differs_fails_the_arm(corrupt):
    native = owner(corrupt=corrupt)
    with pytest.raises(ValueError):
        native.run()
    assert native.failed and not native.commands_completed


def _record():
    case = lambda arm, i, ids: dict(id=IDS[i], index=i, output_ids=ids, literal_match=ids == [20, 151645],
                                    reference_mean_nll=2.0 if arm == 'base' else 1.0, prompt_ids=[1, 2],
                                    reference_text='an answer', reference_ids=[20], finish='end_of_turn')
    arms = {'base': dict(ended=None, open={'decoding': {}}, close={}, answered=3,
                         cases=[case('base', i, [30, 151645]) for i in range(3)]),
            'tuned': dict(ended=None, open={}, close={}, answered=3,
                          cases=[case('tuned', 0, [20, 151645]), case('tuned', 1, [30, 151645]),
                                 case('tuned', 2, [31, 151645])])}
    return dict(operation_id=OP, training_run_id=OP, adapter={'step': 12, 'sha256': 'b' * 64}, stopped=False,
                base={}, not_attempted=[], omitted=[], arms=arms,
                rows=[dict(id=i, split='final') for i in IDS])


def test_the_summary_counts_changed_rows_and_literal_matches_without_grading():
    summary = qwen_evaluation.summary(_record())
    assert summary['changed'] == 2 and summary['compared'] == 3 and summary['complete'] is True
    assert summary['literal_matches'] == {'base': 0, 'tuned': 1} and summary['lower_reference_nll'] == 3
    rows = qwen_evaluation_routes._rows(_record())
    assert [r['changed'] for r in rows] == [True, False, True]
    assert rows[0]['base']['output_ids'] == [30, 151645] and rows[0]['tuned']['output_ids'] == [20, 151645]


def test_a_stopped_comparison_shows_unanswered_rows_as_missing_not_unchanged():
    record = _record()
    record['arms']['tuned']['cases'] = record['arms']['tuned']['cases'][:1]
    summary = qwen_evaluation.summary(record)
    assert summary['compared'] == 1 and summary['complete'] is False
    assert [r['changed'] for r in qwen_evaluation_routes._rows(record)] == [True, None, None]


def test_comparison_routes_are_unavailable_with_the_switch_off(tmp_path, monkeypatch):
    from modellab.app import create_app
    monkeypatch.delenv('MODELLAB_QWEN_PREPARATION', raising=False)
    app = create_app(tmp_path, allowed_hosts=('testserver',))
    with TestClient(app) as client:
        status = client.get('/api/fine-tuning/qwen/evaluations').json()
        assert status['available'] is False and status['evaluations'] == []
        started = client.post('/api/fine-tuning/qwen/evaluations', json=dict(
            training_run_id=OP, examples_id='examples_' + 'e' * 32, examples_revision='a' * 64,
            confirm_private=True, operation_id='12345678-1234-4234-8234-123456789abd'))
        assert started.status_code == 409 and started.json()['error']['code'] == 'qwen_evaluation_unavailable'
        assert client.get(f'/api/fine-tuning/qwen/evaluations/{OP}').status_code == 404
        assert client.post(f'/api/fine-tuning/qwen/evaluations/{OP}/stop').status_code == 404
        export = client.get(f'/api/fine-tuning/qwen/training/{OP}/steps/12/export')
        assert export.status_code == 409 and export.json()['error']['code'] == 'qwen_training_unavailable'


def test_a_training_run_a_comparison_names_is_kept(tmp_path):
    from modellab import deletion_model_kinds as kinds
    run, evaluation = OP, '12345678-1234-4234-8234-123456789abd'
    for root, name, record in (('qwen-training-runs', run, {'identity': {}}),
                               ('qwen-evaluations', evaluation, {'training_run_id': run, 'preparation_id': 'p'})):
        folder = tmp_path / root / name
        folder.mkdir(parents=True)
        (folder / 'preparation.json').write_text(json.dumps(record))
    state = SimpleNamespace(data_dir=tmp_path)
    [item] = kinds._qwen_training_listing(state, run)
    assert item.used_by == (f'own-examples comparison {evaluation[:8]}',)
    [listed] = kinds._qwen_evaluation_listing(state, evaluation)
    assert listed.used_by == () and tuple(listed.path) == ('qwen-evaluations', evaluation)
