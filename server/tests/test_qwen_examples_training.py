"""Own-example training without a model or a process: held files for the
training role, the parent's command sequence with a fake child, Stop, the
saved-file reader, and the switch-off routes. The real run is
test_qwen_examples_train_real.py (opt-in)."""
import hashlib
import json
import struct
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from modellab.fine_tuning import qwen_files, qwen_saved, qwen_training
from modellab.fine_tuning.qwen_contracts import canonical, digest
from modellab.fine_tuning.qwen_process import NativeOwner
from test_qwen_examples_owned_io import layout  # noqa: F401  (fixture)

OP = '12345678-1234-4234-8234-123456789abc'


def test_parent_and_child_agree_on_each_roles_files():
    from qwen_examples import owned_io
    for role in ('prepare-train', 'prepare-heldout', 'train', 'evaluate-base', 'evaluate-tuned'):
        assert qwen_files.role_files(role) == owned_io.role_files(role)
        assert qwen_files.output_limits(role) == owned_io.output_limits(role)
    for module in (qwen_files, owned_io):
        with pytest.raises(ValueError):
            module.role_files('evaluate-other')
    # Only the tuned arm of the held-back comparison receives a save.
    assert 'adapter.safetensors' in qwen_files.role_files('evaluate-tuned')[0]
    assert 'adapter.safetensors' not in qwen_files.role_files('evaluate-base')[0]
    # Preparation never receives the weights; training does.
    assert 'model.safetensors' not in qwen_files.role_files('prepare-train')[1]
    assert 'model.safetensors' in qwen_files.role_files('train')[1]
    assert 'step-12.safetensors' not in qwen_files.output_limits('prepare-train')[0]


def _training_layout(root):
    (root / 'input' / 'identity.json').write_bytes(b'{}')
    (root / 'input' / 'identity.json').chmod(0o400)
    (root / 'model' / 'model.safetensors').write_bytes(b'weights')
    (root / 'model' / 'model.safetensors').chmod(0o400)


def test_training_files_pin_identity_and_weights_and_admit_only_training_outputs(layout):
    root, _ = layout
    with pytest.raises(ValueError):
        qwen_files.PreparationFiles(root, 'train', OP, lambda: None)
    _training_layout(root)
    from qwen_examples.entrypoint import read_startup
    from qwen_examples.owned_io import OwnedIO
    with qwen_files.PreparationFiles(root, 'train', OP, lambda: None) as files:
        assert files.read_input('identity.json', 64) == b'{}'
        manifest = read_startup(files.startup_fd)
        assert set(manifest['files']['model']) == qwen_files.role_files('train')[1]
        with OwnedIO(manifest, root) as child:
            child.write_output('update-1.json', b'{"step":1}')
            child.write_output('step-0.safetensors', b'0' * 32)
            with pytest.raises(ValueError):
                child.write_output('preparation.json', b'[]')
            with pytest.raises(ValueError):
                child.write_output('step-2.safetensors', b'0' * 32)
        assert files.read_output('update-1.json', 1024) == b'{"step":1}'
        with pytest.raises(ValueError):
            files.read_output('preparation.json', 1024)
    # A preparation role refuses a folder that holds the weights.
    (root / 'startup.json').unlink()
    with pytest.raises(ValueError):
        qwen_files.PreparationFiles(root, 'prepare-train', OP, lambda: None)


class FakeFiles:
    def __init__(self, identity, rows):
        self.inputs = {'identity.json': canonical(identity), 'rows.json': rows}
        self.outputs = {}

    def read_input(self, name, limit):
        return self.inputs[name]

    def read_output(self, name, limit):
        raw = self.outputs[name]
        assert len(raw) <= limit
        return raw


class FakeChild:
    """Writes what the real child would publish and replies with its digest."""
    def __init__(self, files, *, corrupt=None):
        self.files = files
        self.commands = []
        self.step = 0
        self.corrupt = corrupt

    def _reply(self, name, raw, **extra):
        self.files.outputs[name] = raw
        sha = hashlib.sha256(raw).hexdigest()
        if name == self.corrupt:
            sha = 'f' * 64
        return dict(sha256=sha, bytes=len(raw), **extra)

    def command(self, name, payload):
        self.commands.append((name, self.step))
        if name == 'open':
            return self._reply('open.json', canonical(dict(frozen_parameters_digest='a' * 64, inventory={},
                                                           adapter_inventory={})))
        if name == 'save':
            return self._reply(f'step-{self.step}.safetensors', b'save' * 4, step=self.step)
        if name == 'update':
            self.step += 1
            return self._reply(f'update-{self.step}.json', canonical(dict(
                step=self.step, example_id='tea-steep', loss=1.0 / self.step, gradient_norm_before_clip=0.5,
                target_tokens=6, input_tokens=40, forward_through_optimizer_seconds=0.5)), step=self.step)
        if name == 'close':
            return self._reply('close.json', canonical(dict(frozen_parameters_digest='a' * 64,
                                                            adapter_digest='b' * 64)))
        raise AssertionError(name)


def owner(corrupt=None):
    identity = dict(preparation_revision='c' * 64)
    files = FakeFiles(identity, b'[]')
    native = NativeOwner.__new__(NativeOwner)
    native.child = SimpleNamespace(role='train', parent=SimpleNamespace(operation=dict(operation_id=OP)))
    native.files = files
    native.backend = FakeChild(files, corrupt=corrupt)
    native.initialised = True
    native.commands_completed = False
    native.closed = False
    native.cleanup_failed = False
    native.failed = False
    native.observe = None
    native.check = lambda: None
    return native


def test_training_sequence_saves_at_0_1_4_8_12_and_reports_each_update():
    native = owner()
    seen = []
    native.observe = lambda summary: seen.append(summary) and False
    result = native.run()
    names = [name for name, _ in native.backend.commands]
    assert names == ['open', 'save'] + ['update'] * 1 + ['save'] + ['update'] * 3 + ['save'] + ['update'] * 4 + \
        ['save'] + ['update'] * 4 + ['save', 'close']
    assert sorted(result['saves']) == [0, 1, 4, 8, 12] and result['stopped'] is False
    assert [u['step'] for u in result['updates']] == list(range(1, 13))
    assert [s['step'] for s in seen if s is not None] == list(range(1, 13))
    assert native.commands_completed is True


def test_stop_ends_after_the_current_update_keeping_the_saves_made():
    native = owner()
    count = [0]

    def observe(summary):
        if summary is not None:
            count[0] += 1
        return count[0] >= 5
    native.observe = observe
    result = native.run()
    assert result['stopped'] is True and [u['step'] for u in result['updates']] == [1, 2, 3, 4, 5]
    assert sorted(result['saves']) == [0, 1, 4]
    assert native.backend.commands[-1][0] == 'close' and native.commands_completed is True


@pytest.mark.parametrize('corrupt', ['open.json', 'update-3.json', 'step-4.safetensors', 'close.json'])
def test_an_output_whose_digest_differs_fails_the_run(corrupt):
    native = owner(corrupt)
    with pytest.raises(ValueError):
        native.run()
    assert native.failed is True and native.commands_completed is False


def _save_bytes(step, identity):
    shapes = {}
    for layer in range(28):
        for projection, width in (('q_proj', 2048), ('v_proj', 1024)):
            base = f'base_model.model.model.layers.{layer}.self_attn.{projection}'
            shapes[f'{base}.lora_A.default.weight'] = [8, 1024]
            shapes[f'{base}.lora_B.default.weight'] = [width, 8]
    tensors = {'rng.cpu': ('U8', [16])}
    for name, shape in shapes.items():
        tensors['adapter.' + name] = ('F32', shape)
        if step:
            tensors['adam.step.' + name] = ('F32', [])
            tensors['adam.exp_avg.' + name] = ('F32', shape)
            tensors['adam.exp_avg_sq.' + name] = ('F32', shape)
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = (1 if dtype == 'U8' else 4) * (1 if not shape else shape[0] * (shape[1] if len(shape) > 1 else 1))
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
        offset += size
    manifest = dict(version=1, kind='qwen_examples', step=step, next_cursor=step, identity=identity,
                    named_shapes=shapes, evidence=None)
    header['__metadata__'] = dict(manifest=canonical(manifest).decode())
    raw = json.dumps(header).encode()
    return struct.pack('<Q', len(raw)) + raw + bytes(offset)


def test_a_save_is_read_again_from_its_bytes_alone():
    identity = dict(kind='qwen_examples', preparation_revision='c' * 64)
    record = dict(identity=identity)
    for step in ('0', '12'):
        raw = _save_bytes(int(step), identity)
        result = qwen_saved.reopen(raw, record, step)
        assert result['adapter_tensors'] == 112 and result['adapter_elements'] == 1146880
        assert result['optimiser_tensors'] == (0 if step == '0' else 336)
        assert result['sha256'] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError):
        qwen_saved.reopen(_save_bytes(12, identity), dict(identity={**identity, 'kind': 'other'}), '12')
    with pytest.raises(ValueError):
        qwen_saved.reopen(_save_bytes(12, identity), record, '8')
    with pytest.raises(ValueError):
        qwen_saved.reopen(_save_bytes(12, identity)[:-1], record, '12')


def test_child_identity_is_what_the_child_accepts():
    from qwen_examples.identity import validate_identity
    from modellab.fine_tuning.qwen_preparation import FIXED_IDENTITY
    preparation = dict(identity=dict(FIXED_IDENTITY, split_revision='d' * 64, order_revision='e' * 64),
                       revision='c' * 64, train_order=['tea-steep', 'cafe-name'],
                       planned_row_ids=['tea-steep', 'cafe-name'] * 6)
    info = SimpleNamespace(effective_private=True, revision='1' * 64, permission_revision='2' * 64)
    identity = qwen_training.child_identity(preparation, info, dict(guard_revision='3' * 64,
                                                                    source_revision='4' * 64))
    assert validate_identity(identity) == identity
    assert identity['schedule_revision'] == digest(dict(train_order=preparation['train_order'],
                                                        planned_row_ids=preparation['planned_row_ids']))


def test_training_routes_are_unavailable_with_the_switch_off(tmp_path, monkeypatch):
    from modellab.app import create_app
    monkeypatch.delenv('MODELLAB_QWEN_PREPARATION', raising=False)
    app = create_app(tmp_path, allowed_hosts=('testserver',))
    with TestClient(app) as client:
        status = client.get('/api/fine-tuning/qwen/training').json()
        assert status['available'] is False and status['switch'] is False and status['runs'] == []
        assert [r['code'] for r in status['reasons']] == ['switch_off']
        started = client.post('/api/fine-tuning/qwen/training', json=dict(
            preparation_id=OP, examples_id='examples_' + 'e' * 32, examples_revision='a' * 64,
            confirm_private=True, operation_id='12345678-1234-4234-8234-123456789abd'))
        assert started.status_code == 409 and started.json()['error']['code'] == 'qwen_training_unavailable'
        assert client.get(f'/api/fine-tuning/qwen/training/{OP}').status_code == 404
        assert client.post(f'/api/fine-tuning/qwen/training/{OP}/stop').status_code == 404
