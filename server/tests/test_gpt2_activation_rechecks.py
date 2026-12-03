"""Controlled orchestration receipts test passive/current readiness, never native readiness."""
import json
import time
from pathlib import Path

import pytest

from modellab.fine_tuning import gpt2_assets as a
from modellab.fine_tuning.gpt2_jobs import JobService
from test_gpt2_assets import service, request, admit_request, InertExecutor, Lease
from test_gpt2_jobs import lease_factory, wait


class StructuralExecutor(a.GuardedExecutor):
    def __init__(self, ready, policy='b'*64):
        super().__init__(production_lease_verifier=lambda _: True)
        self.ready, self.policy = ready, policy

    def trusted_policy_revision(self):
        return 'b'*64

    def catalogue_ready(self, execution):
        return self.ready[0]

    def __call__(self, *args, **kwargs):
        return {**InertExecutor()(*args, **kwargs), 'available':True, 'policy_revision':self.policy}


def test_revoked_activation_is_passive_on_get_retry_and_restart(tmp_path):
    assets, _, config, permission = service(tmp_path)
    ready = [True]
    assets.executor = StructuralExecutor(ready)
    scan = assets.scan_source(request(assets), assets.access('local','scan'), lambda:None)
    req = admit_request(scan)
    jobs = JobService(assets, lease_factory=lease_factory)
    result = wait(jobs, jobs.submit('admit', req).job_id)
    assert result.status == 'complete' and result.result.available
    info = result.result
    receipt = tmp_path/'data'/'gpt2-assets'/info.asset_id/'receipt.json'
    original = receipt.read_bytes()
    ready[0] = False
    assert assets.sources()[0].status == 'unavailable'
    assert jobs.get(result.job_id).result.available is False
    assert jobs.submit('admit', req).result.available is False
    assert assets.admit_asset(req, lease=Lease(), check_stop=lambda:None).available is False
    jobs.close(); assets.close()
    reopened = a.AssetService(tmp_path/'data', config_file=config, permission=lambda _:permission[0],
                             policy_revision='b'*64, executor=StructuralExecutor(ready))
    restored = JobService(reopened, lease_factory=lease_factory)
    assert restored.get(result.job_id).result.available is False
    assert restored.submit('admit', req).result.available is False
    assert reopened.admit_asset(req, lease=Lease(), check_stop=lambda:None).available is False
    assert receipt.read_bytes() == original, 'Historical immutable lineage was rewritten'
    restored.close(); reopened.close()


def test_revocation_after_metadata_write_refuses_final_rename(tmp_path, monkeypatch):
    assets, _, _, _ = service(tmp_path)
    ready = [True]
    assets.executor = StructuralExecutor(ready)
    scan = assets.scan_source(request(assets), assets.access('local','scan'), lambda:None)
    write = a.write_metadata
    def revoke_after_receipt(folder, name, value):
        write(folder, name, value)
        if name == 'receipt.json':
            ready[0] = False
    monkeypatch.setattr(a, 'write_metadata', revoke_after_receipt)
    with pytest.raises(ValueError, match='approval|activation'):
        assets.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda:None)
    assert not list((tmp_path/'data').rglob('receipt.json'))


def test_changed_current_policy_refuses_before_copy_or_executor(tmp_path):
    assets, _, _, _ = service(tmp_path)
    scan = assets.scan_source(request(assets), assets.access('local','scan'), lambda:None)
    assets.policy_revision = 'c'*64
    def forbidden(*args, **kwargs):
        raise AssertionError('obsolete scan reached executor')
    assets.executor = forbidden
    with pytest.raises(ValueError, match='policy'):
        assets.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda:None)
    assert not list((tmp_path/'data').rglob('model.safetensors'))


def test_executor_policy_mismatch_refuses_publication(tmp_path):
    assets, _, _, _ = service(tmp_path)
    assets.executor = StructuralExecutor([True], policy='c'*64)
    scan = assets.scan_source(request(assets), assets.access('local','scan'), lambda:None)
    with pytest.raises(ValueError, match='policy'):
        assets.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda:None)
    assert not list((tmp_path/'data').rglob('receipt.json'))


def test_cancel_before_final_rename_cannot_publish_available_result(tmp_path, monkeypatch):
    assets, _, _, _ = service(tmp_path)
    assets.executor = StructuralExecutor([True])
    scan = assets.scan_source(request(assets), assets.access('local','scan'), lambda:None)
    jobs = JobService(assets, lease_factory=lease_factory)
    original = a.write_metadata
    def cancel_at_publication(folder, name, value):
        original(folder, name, value)
        if name == 'receipt.json':
            next(iter(jobs._jobs.values())).stop.set()
    monkeypatch.setattr(a, 'write_metadata', cancel_at_publication)
    result = wait(jobs, jobs.submit('admit', admit_request(scan)).job_id)
    assert result.status == 'cancelled' and result.result is None
    assert not list((tmp_path/'data').rglob('receipt.json'))
    jobs.close()
