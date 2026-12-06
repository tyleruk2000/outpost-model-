"""Own-Qwen preparation with the real approved tokeniser, end to end (macOS only).

Runs the production path on a small authored examples file in a temporary data
folder: job service admission, the shared guard, a real acceptance intent and
checked execution over the verified local bundle, staging that copies the eight
tokeniser files (never the weights), and both sandboxed tokeniser-only children.
Then it checks exact input/label parity and the single causal shift, and
re-tokenises every admitted row in a separate unsandboxed process as an
independent comparison. The bundle named by MODELLAB_TEST_QWEN_BUNDLE is only
read. Skipped, with the reason, where the sandbox, runtime or bundle is missing.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

import pytest

from modellab.events import EventBus
from modellab.fine_tuning.qwen_constructor import ROLES
from modellab.fine_tuning.qwen_contracts import ImportRequest, canonical, digest
from modellab.fine_tuning.qwen_data import ExamplesService
from modellab.fine_tuning.qwen_ledger_io import read_ledger
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker
from modellab.tuning.chat_ownership import assert_jobs_settled
from prerequisites import needs_macos_sandbox, needs_qwen_tokeniser, OPTIONAL_RUNTIME, QWEN_BUNDLE_VARIABLE

ROOT = Path(__file__).resolve().parents[2]
EOS = 151645
IGNORED = -100

ROWS = [
    dict(id='tea-steep', family='tea', split='train', system='Answer from the passage only.',
         passages=[dict(marker='1', text='Green tea is steeped for two to three minutes.')],
         question='How long is green tea steeped?', reference='Two to three minutes.'),
    dict(id='cafe-name', family='cafe', split='train', system='Answer from the passage only.',
         passages=[dict(marker='1', text='The café on the corner is called Café 世界.'),
                   dict(marker='2', text='It opens at eight.')],
         question='What is the café called?', reference='Café 世界.'),
    dict(id='river-length', family='river', split='validation', system='Answer from the passage only.',
         passages=[dict(marker='1', text='The river is forty kilometres long.')],
         question='How long is the river?', reference='Forty kilometres.'),
    dict(id='bridge-year', family='bridge', split='validation', system='Answer from the passage only.',
         passages=[dict(marker='1', text='The bridge opened in 1894.')],
         question='When did the bridge open?', reference='In 1894.'),
    dict(id='bell-count', family='bell', split='final', system='Answer from the passage only.',
         passages=[dict(marker='1', text='The tower holds eight bells.')],
         question='How many bells are in the tower?', reference='Eight.'),
]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_inventory():
    from modellab.fine_tuning.qwen_execution import RuntimeInventory
    venv = ROOT / 'examples/standard_tools/.venv'
    python = (venv / 'bin/python').resolve(strict=True)
    frozen = json.loads((ROOT / 'runtime/chat_tuning/policy.json').read_bytes())['runtime']
    paths = [python, venv / 'pyvenv.cfg'] + [
        venv / 'lib' / ('python' + frozen['python']) / 'site-packages' / f'{name}-{version}.dist-info' / 'METADATA'
        for name, version in frozen.items() if name != 'python']
    files = tuple((str(p), _sha(p), p.stat().st_size) for p in paths)
    return RuntimeInventory(python, files, digest([dict(path=p, sha256=s, bytes=n) for p, s, n in files]))


def execution_identity(runtime):
    from modellab.fine_tuning.qwen_execution import ASSET, source_paths
    inventory = {rel: _sha(ROOT / rel) for rel in source_paths()}
    guard = ('runtime/qwen_examples/policy.json', 'examples/standard_tools/qwen_examples/execution.py',
             'examples/standard_tools/qwen_examples/supervision.py')
    return dict(source_revision=digest(inventory), runtime_revision=runtime.revision,
                guard_revision=digest({p: inventory[p] for p in guard}), asset_revision=ASSET)


def asset_receipt():
    from modellab.tuning.chat_assets import read_receipt
    bundle = Path(os.environ[QWEN_BUNDLE_VARIABLE])
    try:
        return read_receipt(bundle.parents[1])
    except Exception:
        pytest.skip('MODELLAB_TEST_QWEN_BUNDLE must name a verified bundle folder with its receipt '
                    '(data/chat-tuning-assets/<revision>)')


def independent_ids(rows):
    """Tokenise each row's chat template outside the sandbox, read-only."""
    script = '''
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True, trust_remote_code=False)
result = {}
for row in json.load(sys.stdin):
    user = '\\n'.join('[' + p['marker'] + '] ' + p['text'] for p in row['passages']) + '\\n' + row['question']
    messages = [dict(role='system', content=row['system']), dict(role='user', content=user),
                dict(role='assistant', content=row['reference'])]
    full = tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    result[row['id']] = dict(ids=tok(full, add_special_tokens=False)['input_ids'],
                             prompt=tok(prompt, add_special_tokens=False)['input_ids'])
print(json.dumps(result))
'''
    completed = subprocess.run([str(OPTIONAL_RUNTIME), '-I', '-c', script, os.environ[QWEN_BUNDLE_VARIABLE]],
                               input=json.dumps(rows).encode(), capture_output=True, timeout=300,
                               env={'PATH': '/usr/bin:/bin', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                                    'TOKENIZERS_PARALLELISM': 'false'})
    assert completed.returncode == 0, 'independent tokenisation failed'
    return json.loads(completed.stdout)


@needs_macos_sandbox
@needs_qwen_tokeniser
def test_real_tokeniser_preparation_parity_and_one_causal_shift(tmp_path, monkeypatch):
    from modellab.downloads.safefs import CompletedFile
    from modellab.fine_tuning.qwen_coordinator import preparation_record, run_role
    hashed = []
    real_sha256 = CompletedFile.sha256
    def recorded(self, block_size, on_block):
        hashed.append(self.name)
        return real_sha256(self, block_size, on_block)
    monkeypatch.setattr(CompletedFile, 'sha256', recorded)
    from modellab.fine_tuning.qwen_execution import checked_execution, issue_acceptance
    from modellab.fine_tuning.qwen_jobs import PreparationJobs
    asset = asset_receipt()
    runtime = runtime_inventory()
    identity = execution_identity(runtime)
    acceptance = issue_acceptance(tmp_path, identity, root_opt_in=True)
    worker = TrainingWorker(acceptance.data_root, EventBus(), RunStore(acceptance.data_root))
    try:
        examples = ExamplesService(worker)
        info = examples.import_bytes(b'\n'.join(canonical(r) for r in ROWS),
            ImportRequest(display_name='Authored', reviewed=True, private=True, confirm_private=True,
                          operation_id=str(uuid4())))
        seen = {}

        def body(job, composite):
            try:
                return prepare(job, composite)
            except BaseException as error:
                import traceback
                seen['error'] = ''.join(traceback.format_exception(error)) + repr([
                    (n.backend.failure, n.backend.stderr_bytes, n.backend.process.returncode if n.backend.process else None)
                    for c in composite.children for n in c.native_owners if n.backend is not None])
                raise

        def prepare(job, composite):
            def factory(binding):
                checked = checked_execution(acceptance, binding, asset, runtime)
                # Tokeniser-only mode is recorded, and the supervisor accepts it
                # only because the pinned policy says the child reads no weights.
                assert checked.weights_verified is False
                return checked
            outcomes = []
            for role in ROLES:
                outcomes += run_role(composite, role, composite.binding.examples, asset, factory)
            record = preparation_record(composite.binding.examples, composite.operation, outcomes)
            seen['record'] = record
            # Test only: completes the custody ledger with the in-memory record's
            # revision. Production completion waits for the staged store (3b5).
            return 'completed', record['revision']

        service = PreparationJobs(worker, examples, identity={k: identity[k] for k in identity}, body=body)
        job = service.submit(examples_id=info.examples_id, examples_revision=info.revision,
                             confirm_private=True, operation_id=str(uuid4()))
        assert job.done.wait(600)
        assert job.status()['state'] == 'completed', seen.get('error', job.status())
        # Review S6: the tokeniser-only child never receives the weights, so
        # checked execution binds them by the manifest digest and size only.
        assert hashed and 'model.safetensors' not in hashed
        # Settled, so archived outside the guard's walk with the staged copies removed.
        assert not (acceptance.data_root / 'qwen-prepare-work' / job.operation_id).exists()
        path = acceptance.data_root / 'qwen-prepare-archive' / job.operation_id
        ledger = read_ledger(path, job.operation, require_admission=True)
        assert ledger['outcome'] == 'completed' and ledger['roles_settled'] == 2
        assert ledger['preparation_revision'] == seen['record']['revision']
        assert_jobs_settled(acceptance.data_root)
        # Each child was staged with its own split only and no weights; the
        # startup manifest keeps the digest of every staged file.
        for child in path.glob('qwen-worker-*'):
            for name in ('input', 'model', 'cache'):
                assert list((child / name).iterdir()) == []
            startup = json.loads((child / 'startup.json').read_bytes())
            assert sorted(startup['files']['model']) == sorted(
                ['LICENSE', 'README.md', 'config.json', 'generation_config.json', 'merges.txt',
                 'tokenizer.json', 'tokenizer_config.json', 'vocab.json'])
            outcomes = json.loads((child / 'output' / 'preparation.json').read_bytes())
            splits = {o['split'] for o in outcomes}
            assert splits == ({'train'} if startup['role'] == 'prepare-train' else {'validation', 'final'})
    finally:
        try:
            worker.shutdown(timeout=5)
        finally:
            acceptance.close()

    record = seen['record']
    assert record['data_eligible'] and [o['id'] for o in record['outcomes']] == [r['id'] for r in ROWS]
    expected = independent_ids(ROWS)
    for outcome in record['outcomes']:
        row = outcome['row']
        assert outcome['reason'] is None and row is not None
        ids, labels = row['input_ids'], row['labels']
        start, end = row['assistant_start'], row['assistant_end']
        # Exact parity with the tokeniser's own encoding of the chat template.
        assert ids == expected[outcome['id']]['ids']
        assert ids[:start] == row['generation_prefix_ids'] == expected[outcome['id']]['prompt']
        # Unshifted labels: the answer tokens and its end marker, nothing else.
        assert len(labels) == len(ids)
        assert labels[start:end] == ids[start:end] and ids[end - 1] == EOS
        assert all(value == IGNORED for value in labels[:start] + labels[end:])
        # The single causal shift: position t predicts labels[t + 1]. The first
        # supervised prediction is made from the last prompt token and the last
        # one predicts the end marker; no prompt token is ever a target.
        pairs = [(t, labels[t + 1]) for t in range(len(ids) - 1) if labels[t + 1] != IGNORED]
        assert [t for t, _ in pairs] == list(range(start - 1, end - 1))
        assert [target for _, target in pairs] == ids[start:end]
        assert pairs[-1][1] == EOS and len(pairs) == end - start
        # The bytes of the answer span are exactly the authored reference.
        source = next(r for r in ROWS if r['id'] == outcome['id'])
        answer = b''.join(bytes.fromhex(h) for h in row['token_bytes'][start:end - 1])
        assert answer == source['reference'].encode('utf-8')
