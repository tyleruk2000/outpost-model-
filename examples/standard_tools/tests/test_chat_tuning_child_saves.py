"""The fixed chat lesson child's save and restore commands, run in this process.

The model, tokeniser and asset checks are replaced by a two-by-three parameter and its
real AdamW state, so the real command loop (chat_tuning/worker.py) and the real
checkpoint writer (chat_tuning/checkpoint.py) run without the Qwen files. Numbers here
are not the lesson's numbers.
"""
import hashlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TEMPLATE = 'stand-in template'
SOURCE = '7' * 64  # stands in for the chat_tuning lock identity written into each save


class Model:
    def __init__(self):
        import torch
        torch.manual_seed(0)
        self.p = torch.nn.Parameter(torch.ones(2, 3))
        self.named = {'x': self.p}
        self.optimizer = torch.optim.AdamW([self.p], lr=.0002, foreach=False, fused=False)
        self.step = 0
        self.last = None
        self.device = 'cpu'
        self.inventory = {}
        self.base_digest = '0' * 64
        self.samples = SimpleNamespace(read=lambda _: None, samples=[])

    def update(self, row):
        self.optimizer.zero_grad()
        (self.p * self.p * (1 + row['n'])).sum().backward()
        self.optimizer.step()
        self.step += 1
        self.last = {'step': self.step, 'loss': float(self.p.detach().sum())}
        return self.last

    def close(self):
        return {'closed': True}


@pytest.fixture
def child(tmp_path, monkeypatch):
    """Run the child's command loop on a list of (command, payload); returns its replies."""
    pytest.importorskip('torch')
    pytest.importorskip('transformers')
    import types
    from chat_tuning import worker, checkpoint, common
    from chat_tuning.protocol import encode, decode
    frozen = {**common.policy(), 'template_revision': hashlib.sha256(TEMPLATE.encode()).hexdigest()}
    monkeypatch.setattr(worker, 'policy', lambda: frozen)
    monkeypatch.setattr(worker, 'check_runtime', lambda: None)
    monkeypatch.setattr(worker, 'check_snapshot', lambda *_, **__: None)
    stand_in = types.ModuleType('transformers')  # the child imports AutoTokenizer inside 'prepare'
    stand_in.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *_, **__: SimpleNamespace(eos_token_id=151645, pad_token_id=151643))
    monkeypatch.setitem(sys.modules, 'transformers', stand_in)
    # The child imports these inside its commands; stand-ins keep the real modules (and the
    # model libraries they load) out of this test process.
    prepare = types.ModuleType('chat_tuning.prepare')
    prepare.prepare_rows = lambda tok, rows: [{'n': n, 'input_ids': [n], 'labels': [n]} for n in range(4)]
    recipe = types.ModuleType('chat_tuning.recipe')
    recipe.open_recipe = lambda *_: Model()
    monkeypatch.setitem(sys.modules, 'chat_tuning.prepare', prepare)
    monkeypatch.setitem(sys.modules, 'chat_tuning.recipe', recipe)
    monkeypatch.setattr(checkpoint, 'source_revision', lambda: SOURCE)
    def new_job(name):
        """A fresh owned job folder, as each new child process gets."""
        job = tmp_path / name
        (job / 'model').mkdir(parents=True)
        (job / 'output').mkdir()
        (job / 'model' / 'tokenizer_config.json').write_text(json.dumps({'chat_template': TEMPLATE}))
        return job

    first = new_job('job')

    def run(commands, job=first):
        frames = b''.join(encode(command, payload, n) for n, (command, payload) in enumerate(commands, 1))
        out = io.BytesIO()
        monkeypatch.setattr(sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(frames)))
        monkeypatch.setattr(sys, 'stdout', SimpleNamespace(buffer=out))
        monkeypatch.setattr(sys, 'argv', ['worker.py', str(job)])
        replies = []
        try:
            worker.main()
        finally:
            replies.extend(decode(line)['payload'] for line in out.getvalue().splitlines(keepends=True))
        return replies

    def identity(preparation_revision):
        return dict(asset_revision=frozen['asset_revision'], fixture_revision=frozen['fixture_revision'],
                    tokeniser_revision=frozen['tokeniser_revision'], template_revision=frozen['template_revision'],
                    recipe_revision=common.digest(frozen['recipe']), runtime_revision=common.digest(frozen['runtime']),
                    preparation_revision=preparation_revision, generation_revision=common.digest(frozen['decoding']),
                    train_order_revision=frozen['train_order_revision'], split_revision=frozen['split_revision'],
                    rubric_revision=frozen['rubric_revision'], guard_revision=frozen['guard_policy_revision'],
                    objective='answer-only-unshifted-labels-v1', device='cpu')

    def opened():
        """The commands that open a fresh child: prepare, then open with its identity."""
        prepared = run([('prepare', {})])[0]
        return [('prepare', {}), ('open', {'identity': identity(prepared['preparation_revision'])})]

    return SimpleNamespace(run=run, opened=opened, job=first, new_job=new_job)


def outputs(job):
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((job / 'output').iterdir())}


def scheduled(opened):
    commands = opened + [('save', {})]
    for step in range(1, 13):
        commands.append(('update', {}))
        if step in (1, 4, 8, 12):
            commands.append(('save', {}))
    return commands + [('close', {})]


# Written from the child as it was before saving on Stop was added (commit 658a1609).
# A scheduled save's bytes and reply must stay exactly these.
GOLDEN_FILES = {
    'step-0.safetensors': '6a8ca8e265e30a07882336680e577dbde434f2a4cd8cf3e8203b4439153c6152',
    'step-1.safetensors': '476c54db837326af5dc917093dae8cf82181e343e653c8da2a0adb722dcd806c',
    'step-12.safetensors': '85a961bbacff8761626fc8bde40fe6c667c784ff6fd9d969455a7d4f20674605',
    'step-4.safetensors': 'e50eb09c9ee0688bf67936e25edae6362018ae178c70bb48e7255a756a74f600',
    'step-8.safetensors': '9c425d4cea94538be16b642398df816275a4bc0a373756eba002f286d26e373a',
}


def test_scheduled_saves_are_unchanged(child):
    replies = child.run(scheduled(child.opened()))
    saves = [reply for reply in replies if 'sha256' in reply]
    assert [reply['manifest']['step'] for reply in saves] == [0, 1, 4, 8, 12]
    assert outputs(child.job) == GOLDEN_FILES
    assert {f"step-{reply['manifest']['step']}.safetensors": reply['sha256'] for reply in saves} == GOLDEN_FILES


def updates(n):
    return [('update', {})] * n


def scheduled_up_to(opened, last):
    """Open, save step 0 and train to `last`, saving on the schedule as the parent asks."""
    commands = opened + [('save', {})]
    for step in range(1, last + 1):
        commands.append(('update', {}))
        if step in (1, 4, 8, 12):
            commands.append(('save', {}))
    return commands


@pytest.mark.parametrize('step', [2, 3, 5, 6, 7, 9, 10, 11])
def test_stop_saves_a_completed_update_between_scheduled_saves(child, step):
    replies = child.run(scheduled_up_to(child.opened(), step) + [('save', {'stop': True}), ('close', {})])
    saved = replies[-2]
    assert saved['manifest']['step'] == saved['manifest']['next_cursor'] == step
    assert saved['manifest']['evidence']['step'] == step
    assert outputs(child.job)[f'step-{step}.safetensors'] == saved['sha256']
    # Only complete files: no temporary name is left beside the saves.
    assert all(not p.name.startswith('.') for p in (child.job / 'output').iterdir())


@pytest.mark.parametrize('step,payload', [
    (6, {}),                        # a step with no scheduled save needs Stop
    (4, {'stop': True}),            # a scheduled step is saved by the schedule, not by Stop
    (1, {'stop': True}),
    (6, {'stop': False}),
    (6, {'stop': True, 'step': 6}),
    (6, {'stop': 1}),               # JSON 1 equals True in Python; only the boolean is Stop
    (6, {'stop': 1.0}),
])
def test_save_outside_the_rule_is_refused(child, step, payload):
    with pytest.raises(ValueError, match='save cadence or state'):
        child.run(scheduled_up_to(child.opened(), step) + [('save', payload)])
    assert sorted(outputs(child.job)) == sorted(f'step-{s}.safetensors' for s in (0, 1, 4, 8) if s <= step)


def test_stop_at_step_zero_or_twelve_is_not_a_stop_save(child):
    with pytest.raises(ValueError, match='save cadence or state'):
        child.run(child.opened() + [('save', {'stop': True})])
    with pytest.raises(ValueError, match='save cadence or state'):
        child.run(scheduled_up_to(child.opened(), 12) + [('save', {'stop': True})], child.new_job('twelve'))


def test_continue_from_a_stop_save_matches_the_run_that_never_stopped(child):
    """Restore step 6 in a fresh child, carry on to 12: the same saves as without stopping."""
    straight = child.new_job('straight')
    child.run(scheduled(child.opened()), straight)
    child.run(scheduled_up_to(child.opened(), 6) + [('save', {'stop': True}), ('close', {})])
    resumed = child.new_job('resumed')
    (resumed / 'restore.safetensors').write_bytes((child.job / 'output' / 'step-6.safetensors').read_bytes())
    digest = outputs(child.job)['step-6.safetensors']
    replies = child.run(child.opened() + [('restore', {'step': 6, 'sha256': digest})] + updates(2) + [('save', {})]
                        + updates(4) + [('save', {}), ('close', {})], resumed)
    assert replies[2]['sha256'] == digest
    after = outputs(resumed)
    assert set(after) == {'step-8.safetensors', 'step-12.safetensors'}
    assert after == {name: sha for name, sha in outputs(straight).items() if name in after}


def test_restore_refuses_a_step_past_the_goal(child):
    job = child.new_job('past')
    (job / 'restore.safetensors').write_bytes(b'x' * 64)
    with pytest.raises(ValueError, match='restore state'):
        child.run(child.opened() + [('restore', {'step': 13, 'sha256': '0' * 64})], job)
