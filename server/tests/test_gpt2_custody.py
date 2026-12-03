"""Actual harmless children/locks prove retained ownership, not native model readiness."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from modellab.fine_tuning import gpt2_assets as a
from modellab.fine_tuning import gpt2_contracts as c
from modellab.fine_tuning.gpt2_jobs import JobService
from test_gpt2_assets import service, request, admit_request, Lease


@pytest.mark.parametrize('failure', ['constructor', 'abort', 'closed_watchdog'])
def test_job_retains_actual_worker_and_lease_until_confirmed_settlement(tmp_path, monkeypatch, failure):
    assets, _, _, _ = service(tmp_path)
    policy_file = Path(a.__file__).resolve().parents[3] / 'runtime/gpt2_product/policy.json'
    policy = json.loads(policy_file.read_text())
    source_revision = '9' * 64
    policy_revision = hashlib.sha256(policy_file.read_bytes()).hexdigest()
    runtime_revision = a.digest(policy['runtime'])
    guard_revision = a.digest(dict(platform=policy['platform'], source_revision=source_revision,
                                   policy_revision=policy_revision))
    approval = c.ApprovalReceipt.model_validate({**c.contract_examples()['ApprovalReceipt'],
        'policy_sha256':policy_revision, 'worker_source_revision':source_revision,
        'runtime_revision':runtime_revision, 'guard_policy_revision':guard_revision})
    assets.policy_revision = policy_revision
    settle = threading.Event()
    created = threading.Event()
    watched = threading.Event()
    held = []
    workers = []
    slot = tmp_path / 'isolated-inherited-slot'

    class InjectedWorker:
        def __init__(self, receipt, **kwargs):
            recorded = json.loads((Path(kwargs['job_parent'])/'job.json').read_text())
            assert recorded['info']['status'] == 'running' and held
            assert len(held[0].owners) == 1 and held[0].owners[0][0] is self
            assert held[0].owners[0][1]() is False
            workers.append(self)
            self.closed = False
            self._failure = None
            self._watchdog_thread = None
            self._job_anchor = SimpleNamespace(close=lambda: None)
            self.lock_fd = os.open(slot, os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                pass_fds=(self.lock_fd,), start_new_session=True)
            self.receipt = receipt
            self.probe = {'guard':{'outside_read_refused':True, 'outside_write_refused':True, 'network_refused':True}}
            created.set()
            if failure == 'constructor':
                raise RuntimeError('original constructor probe failure')

        def command(self, command, payload):
            if failure == 'abort':
                raise RuntimeError('original command failure')
            if command == 'inspect':
                return dict(shape_class='development', parameter_count=8, base_digest='c'*64,
                            tokeniser_revision='d'*64, context_limit=8)
            return dict(base_digest='c'*64,
                loaded_weights_sha256=next(f.sha256 for f in self.receipt.records if f.name=='model.safetensors'),
                parameter_count=8, dtype='float32', device='cpu', updates=0, finite_logits=True, finite_loss=True)

        def close(self):
            self.process.terminate(); self.process.wait(timeout=3)
            os.close(self.lock_fd); self.lock_fd = None
            self.closed = True
            self._watchdog_thread = threading.Thread(target=settle.wait, daemon=True)
            self._watchdog_thread.start(); watched.set()
            raise RuntimeError('original watchdog exit unconfirmed')

        def abort(self):
            if not settle.is_set():
                raise RuntimeError('owned child cleanup unconfirmed')
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=3)
            if self.lock_fd is not None:
                os.close(self.lock_fd); self.lock_fd = None
            if self._watchdog_thread is not None:
                self._watchdog_thread.join(timeout=3)
            self.closed = True

    supervisor = SimpleNamespace(POLICY_PATH=policy_file, POLICY=policy,
                                 checked_sources=lambda:source_revision, ProductWorker=InjectedWorker)
    from modellab.fine_tuning import gpt2_runtime
    checked = SimpleNamespace(ProductWorker=InjectedWorker,
        execution_identity={'source_revision':source_revision,'policy_revision':policy_revision,
                            'runtime_revision':runtime_revision,'guard_revision':guard_revision},
        approval_revision=hashlib.sha256(approval.model_dump_json().encode()).hexdigest(),
        approves_shape=lambda shape:shape=='development', recheck=lambda:None)
    from test_gpt2_segments import structural_constructor
    structural_constructor(monkeypatch,a,[checked])
    monkeypatch.setattr(gpt2_runtime, 'checked_admission_runtime', lambda *args, **kwargs:checked)
    executor = a.GuardedExecutor(production_lease_verifier=lambda lease: lease in held)
    monkeypatch.setattr(executor, '_approval', lambda:(approval.model_dump_json().encode(), approval))
    assets.executor = executor
    scan = assets.scan_source(request(assets), assets.access('local','scan'), lambda:None)
    @contextmanager
    def leases(*, operation_id, kind, check_stop):
        lease = Lease(); held.append(lease)
        try: yield lease
        finally: held.remove(lease)
    jobs = JobService(assets, lease_factory=leases)
    try:
        job = jobs.submit('admit', admit_request(scan))
        assert created.wait(3)
        if failure == 'closed_watchdog':
            assert watched.wait(3)
        deadline = time.monotonic() + 3
        while jobs.get(job.job_id).status in ('queued','running') and time.monotonic() < deadline:
            time.sleep(.01)
        info = jobs.get(job.job_id)
        assert info.status == 'interrupted'
        assert info.error.code == 'cleanup_unconfirmed'
        assert held and jobs.active(), 'Unsettled worker released its queue owner'
        owner = workers[0]
        assert len(held[0].owners) == 1
        assert held[0].owners[0][0] is owner
        assert held[0].owners[0][1]() is False
        chain = []; current = jobs._jobs[job.job_id].cleanup_error; seen = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current)); chain.append(str(current)); current = current.__cause__ or current.__context__
        assert any('original' in item for item in chain), chain
        assert owner.process.poll() is None or owner._watchdog_thread.is_alive()
        if failure != 'closed_watchdog':
            second = os.open(slot, os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally: os.close(second)
        jobs.stop(job.job_id)
        with pytest.raises(RuntimeError, match='unconfirmed'):
            jobs.close()
        assert held and jobs.active()
        assert not list((tmp_path/'data').rglob('receipt.json'))
        settle.set()
        deadline = time.monotonic() + 5
        while jobs.active() and time.monotonic() < deadline:
            time.sleep(.01)
        assert not jobs.active() and not held
        assert owner.process.poll() is not None and owner.lock_fd is None
        assert owner._watchdog_thread is None or not owner._watchdog_thread.is_alive()
        jobs.close()
    finally:
        settle.set()
        for worker in workers:
            worker.abort()
        jobs.close()
        assets.close()
