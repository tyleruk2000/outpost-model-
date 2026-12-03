"""Exercise actual command dispatch with a non-numerical backend test double."""
import importlib
import pytest
from test_qwen_examples_identity import identity
from qwen_examples.common import digest
from qwen_examples.protocol import encode_request, decode_reply

OP = '12345678-1234-4234-8234-123456789abc'
D = 'a'*64


def api():
    try: return importlib.import_module('qwen_examples.worker')
    except ModuleNotFoundError: pytest.fail('custom worker dispatch missing')


def receipt(group='train'):
    return dict(version=1, operation_id=OP, group=group, examples_revision=D,
                permission_revision=D, effective_private=True, input_sha256=D,
                input_bytes=200, rows=[dict(id='one', split='train' if group == 'train' else 'final', source_sha256=D)])


def ident():
    value = identity()
    value['schedule_revision'] = digest(dict(train_order=['one'], planned_row_ids=['one']*12))
    return value


class Backend:
    """No fake numerical claims: outputs are only inert file receipts."""
    def __init__(self): self.used = []; self.step = 0
    def probe(self): return dict(network_errno=1, outside_read_errno=13, outside_write_errno=1)
    def prepare(self, group): return dict(sha256=D, bytes=20, row_count=1)
    def open(self, identity): return dict(sha256=D, bytes=20)
    def update(self, row_id):
        self.used.append(row_id); self.step += 1
        return dict(sha256=D, bytes=20, step=self.step)
    def save(self): return dict(sha256=D, bytes=200, step=self.step)
    def restore(self, step, sha256):
        self.step = step
        return dict(sha256=sha256, bytes=200, step=step)
    def close(self): return dict(sha256=D, bytes=20)


def create(*, role='train', latest=None, backend=None, check_stop=lambda: None):
    b = backend or Backend()
    w = api().Worker(role, b, receipt('heldout' if role == 'prepare-heldout' else 'train'),
                     identity=ident() if role == 'train' else None,
                     latest_restore=latest, check_stop=check_stop)
    return w, b


def send(w, command, payload=None):
    return decode_reply(w.dispatch(encode_request(command, payload or {}, w.sequence+1)))['payload']


def opened(**kwargs):
    w, b = create(**kwargs)
    send(w, 'probe')
    send(w, 'open', dict(operation_id=OP, input_sha256=D,
                         preparation_revision=ident()['preparation_revision'], identity_sha256=digest(ident())))
    return w, b


def test_every_update_obeys_schedule_and_required_saved_steps():
    w, b = opened()
    assert send(w, 'save')['step'] == 0
    for step in range(1, 13):
        assert send(w, 'update')['step'] == step
        if step in (1, 4, 8, 12): assert send(w, 'save')['step'] == step
    assert b.used == ['one']*12
    with pytest.raises(ValueError): send(w, 'update')
    assert w.failed


def test_missing_step_zero_save_cannot_train_and_failure_is_terminal():
    w, b = opened()
    with pytest.raises(ValueError): send(w, 'update')
    assert b.used == [] and w.failed
    with pytest.raises(ValueError): send(w, 'save')


def test_prepare_process_cannot_open_model_or_switch_splits():
    for role in ('prepare-train', 'prepare-heldout'):
        w, _ = create(role=role); send(w, 'probe')
        group = 'train' if role == 'prepare-train' else 'heldout'
        assert send(w, 'prepare', dict(operation_id=OP, input_sha256=D, group=group))['row_count'] == 1
        with pytest.raises(ValueError): send(w, 'open', dict(operation_id=OP, input_sha256=D, preparation_revision=D, identity_sha256=D))
    w, _ = create(role='prepare-heldout'); send(w, 'probe')
    with pytest.raises(ValueError): send(w, 'prepare', dict(operation_id=OP, input_sha256=D, group='train'))


def test_restore_requires_latest_receipt_and_happens_before_save_or_update():
    latest = dict(step=4, sha256='b'*64, bytes=200)
    w, b = opened(latest=latest)
    with pytest.raises(ValueError): send(w, 'restore', dict(step=1, sha256='b'*64))
    assert b.step == 0
    w, b = opened(latest=latest)
    assert send(w, 'restore', dict(step=4, sha256='b'*64))['step'] == 4
    assert send(w, 'update')['step'] == 5
    with pytest.raises(ValueError): send(w, 'restore', dict(step=4, sha256='b'*64))
    w, b = opened(latest=latest)
    with pytest.raises(ValueError): send(w, 'save')
    with pytest.raises(ValueError): create(latest=dict(step=12, sha256=D, bytes=200))


def test_mismatched_identity_never_opens_and_malformed_sequence_is_terminal():
    w, b = create(); send(w, 'probe')
    with pytest.raises(ValueError): send(w, 'open', dict(operation_id=OP, input_sha256='b'*64,
                                                         preparation_revision=D, identity_sha256=digest(ident())))
    assert w.failed
    w, _ = create()
    with pytest.raises(ValueError): w.dispatch(encode_request('probe', {}, 2))
    assert w.failed


def test_buffered_success_after_cancellation_is_not_accepted():
    stopped = False
    def check():
        if stopped: raise RuntimeError('stop')
    class Cancels(Backend):
        def save(self):
            nonlocal stopped
            stopped = True
            return super().save()
    w, _ = opened(backend=Cancels(), check_stop=check)
    with pytest.raises(RuntimeError): send(w, 'save')
    assert w.failed and w.saved_steps == set()


def test_wrong_backend_step_and_private_error_receipt_are_terminal():
    class WrongStep(Backend):
        def update(self, row_id): return dict(sha256=D, bytes=20, step=12)
    w, _ = opened(backend=WrongStep()); send(w, 'save')
    with pytest.raises(ValueError): send(w, 'update')
    assert w.failed and w.step == 0
    class Error(Backend):
        def save(self): return {'error': 'worker_failed'}
    w, _ = opened(backend=Error())
    with pytest.raises(ValueError): send(w, 'save')
    assert w.failed and not w.saved_steps


def prepared_row():
    return dict(id='one', split='train', source_sha256=D, input_ids=[3, 4, 151645, 5],
                labels=[-100, 4, 151645, -100], assistant_start=1, assistant_end=3,
                generation_prefix_ids=[3], generation_prefix_sha256=D,
                pieces=['x', 'y', '<|im_end|>', '\n'], token_bytes=['78','79','3c7c696d5f656e647c3e','0a'],
                spans=[{}, {}, {}, {}])


def test_numerical_backend_refuses_heldout_or_changed_masks_before_runtime_import():
    m = api()
    class NoIO:
        pass
    row = prepared_row()
    for change in ({'split':'final'}, {'labels':[3,4,151645,-100]}, {'input_ids':[3]*129},
                   {'source_sha256':'b'*64}, {'generation_prefix_ids':[999]}):
        with pytest.raises(ValueError):
            m.RecipeBackend(NoIO(), receipt(), ident(), [{**row, **change}])


def test_numerical_backend_does_not_open_or_import_model_on_construction():
    m = api()
    class NoIO:
        def __getattr__(self, name): raise AssertionError('I/O before open')
    backend = m.RecipeBackend(NoIO(), receipt(), ident(), [prepared_row()])
    assert backend.model is None
    # The accepted fixed recipe module imports torch/PEFT when loaded. Lazy
    # construction must work with no numerical dependency in this test process.
    import sys
    assert 'chat_tuning.recipe' not in sys.modules


@pytest.mark.parametrize('count', [1, 4, 12])
def test_all_training_rows_used_in_input_order(count):
    m = api(); b = Backend(); r = receipt(); value = ident()
    ids = [f'case-{i}' for i in range(count)]
    r['rows'] = [dict(id=i, split='train', source_sha256=D) for i in ids]
    planned = [ids[i % count] for i in range(12)]
    value['schedule_revision'] = digest(dict(train_order=ids, planned_row_ids=planned))
    w = m.Worker('train', b, r, identity=value)
    send(w, 'probe')
    send(w, 'open', dict(operation_id=OP, input_sha256=D, preparation_revision=value['preparation_revision'], identity_sha256=digest(value)))
    send(w, 'save')
    for step in range(1, 13):
        send(w, 'update')
        if step in (1,4,8,12): send(w, 'save')
    assert b.used == planned and set(b.used) == set(ids)


def test_skipping_required_intermediate_checkpoint_poisoned_before_another_update():
    w, b = opened(); send(w, 'save'); send(w, 'update')
    with pytest.raises(ValueError): send(w, 'update')
    assert w.failed and b.used == ['one'] and w.step == 1


def test_close_is_terminal_and_restore_is_not_available_on_a_fresh_child():
    w, _ = opened(); send(w, 'close')
    with pytest.raises(ValueError): send(w, 'save')
    w, _ = opened()
    with pytest.raises(ValueError): send(w, 'restore', dict(step=0, sha256=D))
