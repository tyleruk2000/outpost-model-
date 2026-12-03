"""Source access and custody regressions, using inert disposable bytes only."""
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from modellab.fine_tuning import gpt2_contracts as c


def service(tmp_path, private=False):
    from modellab.fine_tuning.gpt2_assets import AssetService, Permission
    source = tmp_path / 'source'
    source.mkdir()
    for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json'):
        (source / name).write_bytes(b'authored inert bytes')
    config = tmp_path / 'sources.json'
    config.write_text(json.dumps([dict(id='local', label='Local', path=str(source), private=private,
                                     licence='', provenance='')]))
    config.chmod(0o600)
    permission = [Permission(True, 'a' * 64, False)]
    instance = AssetService(tmp_path / 'data', config_file=config,
                            permission=lambda _: permission[0], policy_revision='b' * 64)
    return instance, source, config, permission


def request(svc, **changes):
    return c.ScanRequest(source_id='local', expected_config_revision=svc.sources()[0].config_revision,
                         operation_id=str(uuid4()), **changes)


def test_catalogue_never_opens_source_files(tmp_path, monkeypatch):
    svc, source, _, _ = service(tmp_path, True)
    original = os.open
    def guarded(path, *args, **kwargs):
        if str(source) in str(path) or path in c.ALLOWLIST:
            raise AssertionError('passive catalogue opened source')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(os, 'open', guarded)
    info = svc.sources()[0]
    assert info.effective_private and info.status == 'not_admitted'
    assert str(source) not in info.model_dump_json()


def test_private_consent_before_any_source_open(tmp_path, monkeypatch):
    svc, source, _, _ = service(tmp_path, True)
    req = request(svc)
    original = os.open
    def guarded(path, *args, **kwargs):
        if str(source) in str(path) or path in c.ALLOWLIST:
            raise AssertionError('private source opened before consent')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(os, 'open', guarded)
    with pytest.raises(PermissionError, match='acknowledgement'):
        svc.scan_source(req, svc.access('local', 'scan'), lambda: None)


def test_scan_is_bound_to_current_server_access_and_config(tmp_path):
    from modellab.fine_tuning.gpt2_assets import Permission
    svc, source, config, permission = service(tmp_path)
    req = request(svc)
    access = svc.access('local', 'scan')
    permission[0] = Permission(False, 'c' * 64, False)
    with pytest.raises(PermissionError):
        svc.scan_source(req, access, lambda: None)
    permission[0] = Permission(True, 'a' * 64, False)
    config.write_text('[]')
    with pytest.raises(ValueError):
        svc.scan_source(req, access, lambda: None)


def test_scan_hashes_all_files_and_rejects_changed_retry(tmp_path):
    svc, source, _, _ = service(tmp_path)
    req = request(svc)
    result = svc.scan_source(req, svc.access('local', 'scan'), lambda: None)
    assert result.bundle_bytes == 4 * len(b'authored inert bytes')
    assert {f.sha256 for f in result.files} == {hashlib.sha256(b'authored inert bytes').hexdigest()}
    assert svc.scan_source(req, svc.access('local', 'scan'), lambda: None) == result
    with pytest.raises(ValueError, match='operation'):
        svc.scan_source(req.model_copy(update={'confirm_private': True}), svc.access('local', 'scan'), lambda: None)


@pytest.mark.parametrize('mutation', ['symlink', 'hardlink', 'unknown', 'oversize'])
def test_scan_refuses_unsafe_inventory(tmp_path, mutation):
    svc, source, _, _ = service(tmp_path)
    req = request(svc)
    target = source / 'config.json'
    if mutation == 'symlink':
        target.unlink(); target.symlink_to(source / 'tokenizer.json')
    elif mutation == 'hardlink':
        os.link(target, tmp_path / 'alias')
    elif mutation == 'unknown':
        (source / 'code.py').write_text('')
    else:
        target.write_bytes(b'x' * 65537)
    with pytest.raises((ValueError, OSError)):
        svc.scan_source(req, svc.access('local', 'scan'), lambda: None)


def test_scan_detects_ancestor_swap(tmp_path):
    svc, source, _, _ = service(tmp_path)
    req = request(svc)
    count = 0
    def swap():
        nonlocal count
        count += 1
        if count == 4:
            source.rename(tmp_path / 'old')
            source.mkdir()
    with pytest.raises(ValueError, match='changed'):
        svc.scan_source(req, svc.access('local', 'scan'), swap)


def test_admission_requires_real_lease_before_copy(tmp_path):
    svc, source, _, _ = service(tmp_path)
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    req = c.AdmissionRequest(source_id='local', scan_id=scan.scan_id,
        expected_source_revision=scan.source_revision, operation_id=str(uuid4()))
    with pytest.raises(ValueError, match='lease'):
        svc.admit_asset(req, lease=None, check_stop=lambda: None)
    assert not list((tmp_path / 'data').rglob('model.safetensors'))


class Lease:
    def __init__(self):
        self.owners = []
        self.confirmed = False

    def assert_active(self):
        return None

    def register_owner(self, worker, settled_callback):
        self.owners.append((worker, settled_callback))

    def confirm_teardown(self):
        if any(not settled() for _, settled in self.owners):
            raise RuntimeError('unconfirmed owner')
        self.confirmed = True


class InertExecutor:
    """Tiny custody test seam only; production supplies GuardedExecutor."""
    def __call__(self, receipt, *, job_parent, lease, check_stop):
        lease.assert_active(); receipt.recheck(check_stop)
        return dict(shape_class='development', parameter_count=8, tokeniser_revision='c'*64,
                    context_limit=8, runtime_revision='d'*64, guard_revision='e'*64,
                    worker_source_revision='f'*64, approval_revision='1'*64,
                    preflight={'finite_logits':True, 'finite_loss':True, 'updates':0, 'base_digest':'8'*64},
                    activation_mode='test_only', policy_revision='b'*64, available=False)


def admit_request(scan, **changes):
    return c.AdmissionRequest(source_id=scan.source_id, scan_id=scan.scan_id,
        expected_source_revision=scan.source_revision, operation_id=str(uuid4()), **changes)


def test_admission_copies_owned_bytes_and_reopens_without_original(tmp_path):
    svc, source, _, _ = service(tmp_path)
    svc.executor = InertExecutor()
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    req = admit_request(scan)
    asset = svc.admit_asset(req, lease=Lease(), check_stop=lambda: None)
    assert asset.available is False
    assert svc.admit_asset(req, lease=Lease(), check_stop=lambda: None) == asset
    source.rename(tmp_path / 'original-gone')
    with svc.open_asset(asset.asset_id, asset.revision, False) as owned:
        assert owned.records == scan.files
    assert svc.sources()[0].asset_id == asset.asset_id


def test_admission_rechecks_source_after_executor(tmp_path):
    svc, source, _, _ = service(tmp_path)
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    def executor(*args, **kwargs):
        result = InertExecutor()(*args, **kwargs)
        (source / 'config.json').write_bytes(b'changed')
        return result
    svc.executor = executor
    with pytest.raises(ValueError, match='changed'):
        svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda: None)
    assert not list((tmp_path / 'data').rglob('receipt.json'))


def test_private_owned_access_stays_private_after_config_downgrade_and_restart(tmp_path):
    from modellab.fine_tuning.gpt2_assets import AssetService
    svc, source, config, permission = service(tmp_path, True)
    svc.executor = InertExecutor()
    scan = svc.scan_source(request(svc, confirm_private=True), svc.access('local', 'scan'), lambda: None)
    asset = svc.admit_asset(admit_request(scan, confirm_private=True), lease=Lease(), check_stop=lambda: None)
    values = json.loads(config.read_text()); values[0]['private'] = False; config.write_text(json.dumps(values))
    reopened = AssetService(tmp_path / 'data', config_file=config,
        permission=lambda _: permission[0], policy_revision='b'*64)
    assert reopened.sources()[0].effective_private is True
    with pytest.raises(PermissionError):
        with reopened.open_asset(asset.asset_id, asset.revision, False):
            pass


def test_forged_receipt_and_cancelled_copy_do_not_publish(tmp_path):
    svc, _, _, _ = service(tmp_path)
    svc.executor = InertExecutor()
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    with pytest.raises(ValueError):
        svc.admit_asset(admit_request(scan.model_copy(update={'scan_id':'forged'})), lease=Lease(), check_stop=lambda: None)
    def cancel():
        raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError):
        svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=cancel)
    assert not list((tmp_path / 'data').rglob('receipt.json'))


def test_guarded_executor_refuses_missing_approval_without_optional_import(tmp_path):
    from modellab.fine_tuning.gpt2_assets import GuardedExecutor
    executor = GuardedExecutor(approval_file=None)
    with pytest.raises(ValueError, match='approval'):
        executor(None, job_parent=tmp_path, lease=Lease(), check_stop=lambda: None)


def test_owned_copy_detects_mutation_and_revoked_access(tmp_path):
    from modellab.fine_tuning.gpt2_assets import Permission
    svc, _, _, permission = service(tmp_path)
    svc.executor = InertExecutor()
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    asset = svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda: None)
    permission[0] = Permission(False, 'c'*64, False)
    with pytest.raises(PermissionError):
        with svc.open_asset(asset.asset_id, asset.revision, False): pass
    permission[0] = Permission(True, 'a'*64, False)
    target = tmp_path / 'data' / 'gpt2-assets' / asset.asset_id / 'base' / 'config.json'
    target.chmod(0o600); target.write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        with svc.open_asset(asset.asset_id, asset.revision, False): pass


def test_older_admission_operation_remains_idempotent_after_another_asset(tmp_path):
    svc, _, _, _ = service(tmp_path)
    svc.executor = InertExecutor()
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    first_request = admit_request(scan)
    first = svc.admit_asset(first_request, lease=Lease(), check_stop=lambda: None)
    second = svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda: None)
    assert second.asset_id != first.asset_id
    assert svc.admit_asset(first_request, lease=Lease(), check_stop=lambda: None) == first


def test_parent_import_boundary_in_fresh_interpreter():
    import subprocess
    import sys
    code = '''
import importlib.abc,sys
class Fence(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch','transformers','tokenizers','peft','safetensors','numpy'}:
            raise AssertionError('optional import: '+fullname)
sys.meta_path.insert(0,Fence())
from modellab.fine_tuning import gpt2_assets,gpt2_jobs,gpt2_routes
assert not {'torch','transformers','tokenizers','peft','safetensors','numpy'} & set(sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_test_executor_cannot_publish_public_readiness(tmp_path):
    svc, _, _, _ = service(tmp_path)
    def fabricated(*args, **kwargs):
        return {**InertExecutor()(*args, **kwargs), 'available':True}
    svc.executor = fabricated
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    asset = svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda: None)
    assert asset.available is False
    assert svc.sources()[0].status == 'unavailable'


def test_current_source_privacy_upgrade_applies_to_owned_evidence(tmp_path):
    svc, _, config, _ = service(tmp_path)
    svc.executor = InertExecutor()
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    asset = svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda: None)
    values = json.loads(config.read_text()); values[0]['private'] = True; config.write_text(json.dumps(values))
    with pytest.raises(PermissionError):
        with svc.open_asset(asset.asset_id, asset.revision, False): pass


def test_passive_catalogue_rechecks_activation_for_previously_ready_asset(tmp_path):
    from modellab.fine_tuning.gpt2_assets import GuardedExecutor
    svc, _, _, _ = service(tmp_path)
    svc.executor = InertExecutor()
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    asset = svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda: None)
    _, manifest = svc._assets['local']
    svc._assets['local'] = (asset.model_copy(update={'available':True}), manifest)
    svc.executor = GuardedExecutor(approval_file=None)
    assert svc.sources()[0].status == 'unavailable'


def test_revoked_production_lease_refuses_publication(tmp_path):
    from modellab.fine_tuning.gpt2_assets import GuardedExecutor
    active = [True]
    class RevokingExecutor(GuardedExecutor):
        def trusted_policy_revision(self):
            return 'b'*64
        def __call__(self, *args, **kwargs):
            result = InertExecutor()(*args, **kwargs)
            active[0] = False
            return result
    svc, _, _, _ = service(tmp_path)
    svc.executor = RevokingExecutor(production_lease_verifier=lambda _: active[0])
    scan = svc.scan_source(request(svc), svc.access('local', 'scan'), lambda: None)
    with pytest.raises(ValueError, match='lease'):
        svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda: None)
    assert not list((tmp_path / 'data').rglob('receipt.json'))


def test_streaming_copy_has_its_own_time_bound(tmp_path, monkeypatch):
    from modellab.fine_tuning import gpt2_assets as a
    _, source, _, _ = service(tmp_path)
    destination = tmp_path / 'copy'; destination.mkdir()
    with a.ProductAssetReceipt(source, lambda: None) as receipt:
        clock = iter([0., 91., 92., 93.])
        monkeypatch.setattr(a.time, 'monotonic', lambda: next(clock))
        with pytest.raises(TimeoutError, match='copy'):
            receipt.copy_to(destination, lambda: None)


def test_held_asset_exposes_frozen_revision_bound_preparation_authority(tmp_path):
    from dataclasses import FrozenInstanceError
    svc, _, _, _ = service(tmp_path)
    svc.executor = InertExecutor()
    scan = svc.scan_source(request(svc), svc.access('local','scan'), lambda:None)
    info = svc.admit_asset(admit_request(scan), lease=Lease(), check_stop=lambda:None)
    with svc.open_asset(info.asset_id, info.revision, False) as held:
        identity = held.authority
        assert identity.asset_id == info.asset_id
        assert identity.asset_revision == info.revision
        assert identity.base_digest == '8'*64 and identity.base_digest != info.revision
        held.recheck(lambda:None)
        with pytest.raises(FrozenInstanceError):
            identity.base_digest = '9'*64
