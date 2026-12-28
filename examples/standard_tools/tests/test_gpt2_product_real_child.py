"""The real GPT-2 product child under its real sandbox profile, end to end.

The real ProductWorker launches the real worker.py with the pinned optional
interpreter under sandbox-exec, on a tiny locally authored random base (the
``bundle`` fixture: one layer, eight dimensions; no pretrained weights) and
authored documents. It runs every child command the product uses: probe,
inspect, preflight, prepare, open, save, update, restore and compare. Only
the parent-side facts that are not about the child are stood in for: the
scheduler lease, the whole-attempt storage account and the parent's memory
and disk floors. Nothing is downloaded.
"""
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
from test_gpt2_tuning_inputs import bundle  # noqa: F401
from test_gpt2_product_preparation import receipt as document_receipt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _measured():
    from gpt2_product.supervision import POLICY
    want = POLICY['platform']
    if (platform.system(), platform.machine(), platform.mac_ver()[0]) != (want['system'], want['machine'], want['mac_version']):
        return False
    try:
        found = subprocess.check_output(['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string'], text=True, timeout=2).strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return found == want['hardware'] and Path('/usr/bin/sandbox-exec').is_file()


needs_measured_guard = pytest.mark.skipif(
    not _measured(), reason='needs the measured Mac the GPT-2 product guard accepts '
    '(runtime/gpt2_product/policy.json platform) and /usr/bin/sandbox-exec')


class Receipt:
    """The checked base receipt, as copied into job/model."""
    def __init__(self, folder):
        self.folder = Path(folder)
        self.records = [SimpleNamespace(bytes=p.stat().st_size) for p in sorted(self.folder.iterdir())]

    def recheck(self, check):
        check()

    def copy_to(self, destination, check):
        for path in sorted(self.folder.iterdir()):
            check()
            (destination / path.name).write_bytes(path.read_bytes())


class AttemptStorage:
    def __init__(self, lease, path):
        self.lease = lease
        self.operation = SimpleNamespace(path=Path(path))
        self.peak_job_bytes = self.peak_temporary_bytes = 0

    def check(self, extra_work=0):
        pass


@pytest.fixture
def product(monkeypatch, tmp_path):
    from gpt2_product import supervision
    # The parent's 8 GiB memory floor is about the machine, not the child.
    monkeypatch.setattr(supervision.psutil, 'virtual_memory', lambda: SimpleNamespace(available=64 * 1024**3))
    storage = ModuleType('modellab.fine_tuning.gpt2_attempt_storage')
    storage.AttemptStorage = AttemptStorage
    for name, module in (('modellab', ModuleType('modellab')), ('modellab.fine_tuning', ModuleType('modellab.fine_tuning')),
                         ('modellab.fine_tuning.gpt2_attempt_storage', storage)):
        monkeypatch.setitem(sys.modules, name, module)
    parent = Path(os.path.realpath(tmp_path)) / 'jobs'
    parent.mkdir()
    # The parent's 6 GiB disk floor is about the machine too (lab-trd): state it for the
    # job folder. The child checks the real disk itself before each write (worker.py,
    # 6 GiB less the 2 GiB job allowance), which cannot be stood in for from here; with
    # less than that floor and 256 MiB for this test's own writes, it skips.
    real_usage = shutil.disk_usage
    child_floor = supervision.POLICY['minimum_disk_free_bytes'] - supervision.POLICY['job_bytes']
    if real_usage(parent).free < child_floor + 256 * 1024**2:
        pytest.skip(f'needs {(child_floor >> 20) + 256:,} MiB free on the disk, for the real child\'s own floor')

    def usage(path):
        if isinstance(path, (str, os.PathLike)) and Path(os.path.realpath(path)).is_relative_to(parent):
            return SimpleNamespace(total=128 * 1024**3, used=64 * 1024**3, free=64 * 1024**3)
        return real_usage(path)
    monkeypatch.setattr(shutil, 'disk_usage', usage)
    return supervision, parent


def run_job(supervision, parent, base, commands, **operation):
    lease = SimpleNamespace(assert_active=lambda: None)
    if operation.get('operation', {}).get('mode') == 'train':
        operation['attempt_storage'] = AttemptStorage(lease, parent)
    worker = supervision.ProductWorker(Receipt(base), job_parent=parent, lease=lease, check_stop=lambda: None, **operation)
    try:
        # The child runs under the strengthened profile, passed inline.
        assert '(deny process-exec)' in worker.profile and '(allow signal (target self))' in worker.profile
        assert (worker.job / 'profile.sb').read_text() == worker.profile
        assert worker.probe['guard'] == {'outside_read_refused': True, 'outside_write_refused': True,
                                         'network_refused': True}
        results = [worker.command(name, payload) for name, payload in commands]
        worker.close()
    except BaseException as error:
        worker.abort()
        raise AssertionError((worker.job / 'stderr.log').read_bytes()[-3000:].decode(errors='replace')) from error
    finally:
        worker.abort()
    saved = json.loads((worker.job / 'supervisor.json').read_bytes())
    assert saved['child_exit_confirmed'] and saved['return_code'] == 0 and saved['stop_reason'] is None, \
        (saved['stop_reason'], (worker.job / 'stderr.log').read_bytes()[-2000:])
    return worker, results


@needs_measured_guard
def test_real_product_child_runs_every_command_under_its_profile(product, bundle, tmp_path):  # noqa: F811
    from gpt2_product.execution import InputFile, SessionBudget, canonical, digest, MAX_JSON, MAX_CHECKPOINT
    from gpt2_product.training import execution_identity
    supervision, parent = product

    def budget():
        now = time.monotonic()
        return SessionBudget(uuid4().hex, now, now + 900)

    # Admission: inspect and a finite forward on the exact base.
    worker, (inspected, preflight) = run_job(supervision, parent, bundle, [('inspect', {}), ('preflight', {})])
    assert 'error' not in inspected and preflight['finite_loss'] is True
    asset = dict(asset_id='asset1', asset_revision='a' * 64, base_digest=inspected['base_digest'])

    # Preparation: whole-document tokenisation into output/preparation.json.
    document = document_receipt(['Rain fills the stone basin.', 'A silver cloud crosses the moon.',
                                 'The old clock ticks softly.'])
    documents = tmp_path / 'documents.json'
    documents.write_bytes(canonical(document))
    owned = InputFile.capture(documents, limit=MAX_JSON)
    operation = dict(version=1, mode='prepare', **asset, files={'documents': owned.record('documents.json')},
                     training=None, restore_step=None)
    worker, _ = run_job(supervision, parent, bundle, [('inspect', {}), ('prepare', {})], operation=operation,
                        inputs={'documents': owned}, session_budget=budget())
    prepared = json.loads((worker.job / 'output' / 'preparation.json').read_bytes())

    # Training: open, save step 0, one update, save step 1.
    body = dict(version=1, asset=dict(asset_id='asset1', revision='a' * 64, tokeniser_revision=inspected['tokeniser_revision']),
                document=document, preparation=prepared, consent=False)
    body = {**body, 'revision': digest(body)}
    preparation = tmp_path / 'preparation.json'
    preparation.write_bytes(canonical(body))
    identity = dict(run_id='abc012345678', lineage_revision='d' * 64, asset_id='asset1', asset_revision='a' * 64,
                    base_digest=inspected['base_digest'], preparation_revision=body['revision'],
                    product_preparation_revision=prepared['revision'], goal=2, seed=71, learning_rate=.005,
                    **execution_identity(supervision.checked_sources()))
    owned = InputFile.capture(preparation, limit=MAX_JSON)
    operation = dict(version=1, mode='train', **asset, files={'preparation': owned.record('preparation.json')},
                     training=identity, restore_step=None)
    worker, results = run_job(supervision, parent, bundle, [
        ('inspect', {}), ('open', {}), ('save', {'name': 'step-0.safetensors'}), ('update', {}),
        ('save', {'name': 'step-1.safetensors'})], operation=operation, inputs={'preparation': owned},
        session_budget=budget())
    opened, one = results[1], results[4]
    assert opened['step'] == 0 and one['step'] == 1
    step_one = tmp_path / 'step-1.safetensors'
    step_one.write_bytes((worker.job / 'output' / 'step-1.safetensors').read_bytes())

    # Continue: restore step 1, one more update, save step 2.
    restored = InputFile.capture(step_one, limit=MAX_CHECKPOINT)
    operation = dict(operation, restore_step=1, files={'preparation': owned.record('preparation.json'),
                                                        'restore': restored.record('restore.safetensors')})
    worker, results = run_job(supervision, parent, bundle, [
        ('inspect', {}), ('restore', {}), ('update', {}), ('save', {'name': 'step-2.safetensors'})],
        operation=operation, inputs={'preparation': owned, 'restore': restored}, session_budget=budget())
    assert results[1]['step'] == 1 and results[3]['step'] == 2

    # Observation of the saved step 1.
    operation = dict(operation, mode='compare', observation={'prompt': 'rain', 'prompt_ids': None})
    worker, results = run_job(supervision, parent, bundle, [('inspect', {}), ('compare', {})],
                              operation=operation, inputs={'preparation': owned, 'restore': restored},
                              session_budget=budget())
    assert results[1]['probability_vector']['length'] > 0
