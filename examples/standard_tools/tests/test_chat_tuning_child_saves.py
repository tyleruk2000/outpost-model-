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
    from chat_tuning import worker, prepare, recipe, checkpoint, common
    from chat_tuning.protocol import encode, decode
    frozen = {**common.policy(), 'template_revision': hashlib.sha256(TEMPLATE.encode()).hexdigest()}
    monkeypatch.setattr(worker, 'policy', lambda: frozen)
    monkeypatch.setattr(worker, 'check_runtime', lambda: None)
    monkeypatch.setattr(worker, 'check_snapshot', lambda *_, **__: None)
    stand_in = types.ModuleType('transformers')  # the child imports AutoTokenizer inside 'prepare'
    stand_in.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *_, **__: SimpleNamespace(eos_token_id=151645, pad_token_id=151643))
    monkeypatch.setitem(sys.modules, 'transformers', stand_in)
    monkeypatch.setattr(prepare, 'prepare_rows', lambda tok, rows: [{'n': n, 'input_ids': [n], 'labels': [n]} for n in range(4)])
    monkeypatch.setattr(recipe, 'open_recipe', lambda *_: Model())
    monkeypatch.setattr(checkpoint, 'source_revision', lambda: SOURCE)
    job = tmp_path / 'job'
    (job / 'model').mkdir(parents=True)
    (job / 'output').mkdir()
    (job / 'model' / 'tokenizer_config.json').write_text(json.dumps({'chat_template': TEMPLATE}))

    def run(commands):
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

    return SimpleNamespace(run=run, opened=opened, job=job)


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
