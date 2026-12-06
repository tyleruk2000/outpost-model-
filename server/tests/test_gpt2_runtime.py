"""Owned runtime admission verifies installation identity without model execution."""
import hashlib
import json
from pathlib import Path

import pytest

from modellab.fine_tuning import gpt2_contracts as c
from modellab.fine_tuning.gpt2_assets import GuardedExecutor, digest

ROOT=Path(__file__).resolve().parents[2]


def installation(tmp_path):
    policy_raw=(ROOT/'runtime/gpt2_product/policy.json').read_bytes()
    policy=json.loads(policy_raw)
    source=digest(json.loads((ROOT/'runtime/gpt2_product/source-hashes.json').read_bytes()))
    identity={'source_revision':source,'runtime_revision':digest(policy['runtime']),
              'policy_revision':hashlib.sha256(policy_raw).hexdigest()}
    identity['guard_revision']=digest({'platform':policy['platform'],'source_revision':source,
                                      'policy_revision':identity['policy_revision']})
    approval={**c.contract_examples()['ApprovalReceipt'], 'policy_sha256':identity['policy_revision'],
              'worker_source_revision':source,'runtime_revision':identity['runtime_revision'],
              'guard_policy_revision':identity['guard_revision']}
    path=tmp_path/'approval.json';path.write_text(json.dumps(approval));path.chmod(0o600)
    asset=c.AssetInfo.model_validate({**c.contract_examples()['AssetInfo'], 'available':True,
                                    'runtime_revision':identity['runtime_revision'],'guard_revision':identity['guard_revision']})
    return GuardedExecutor(approval_file=path),asset,identity,path


class Lease:
    def __init__(self):self.active=True
    def assert_active(self):
        if not self.active:raise RuntimeError('lease ended')


def test_runtime_requires_exact_active_verifier_before_installation_read(tmp_path,monkeypatch):
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,_=installation(tmp_path);lease=Lease()
    monkeypatch.setattr(executor,'_approval',lambda:pytest.fail('read approval before lease verification'))
    for verifier in (None,lambda _:False,lambda _:1):
        with pytest.raises((ValueError,RuntimeError)):
            checked_runtime(executor,asset,lease,lease_verifier=verifier,check_stop=lambda:None)
    lease.active=False
    with pytest.raises(RuntimeError):
        checked_runtime(executor,asset,lease,lease_verifier=lambda _:True,check_stop=lambda:None)


def test_checked_runtime_loads_only_parent_helpers_and_rechecks_revocation(tmp_path,monkeypatch):
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,identity,path=installation(tmp_path);lease=Lease()
    monkeypatch.setattr('subprocess.Popen',lambda *a,**k:pytest.fail('runtime check spawned a child'))
    runtime=checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    assert runtime.execution_identity==identity
    assert runtime.ProductWorker and runtime.InputFile and runtime.SessionBudget
    runtime.recheck()
    path.write_text('{}')
    with pytest.raises(ValueError):runtime.recheck()


@pytest.mark.parametrize('change',['runtime','guard','unavailable','approval_shape','approval_digest'])
def test_runtime_refuses_stale_asset_or_approval(tmp_path,change):
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,path=installation(tmp_path);lease=Lease()
    if change in ('runtime','guard'):asset=asset.model_copy(update={change+'_revision':'f'*64})
    elif change=='unavailable':asset=asset.model_copy(update={'available':False})
    else:
        value=json.loads(path.read_text())
        if change=='approval_shape':value['accepted_shape_classes']=['standard124m']
        else:value['worker_source_revision']='f'*64
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)


def test_runtime_recheck_observes_lease_revocation_and_cancellation(tmp_path):
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,_=installation(tmp_path);lease=Lease();cancelled=[False]
    def stop():
        if cancelled[0]:raise InterruptedError('cancelled')
    runtime=checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=stop)
    cancelled[0]=True
    with pytest.raises(InterruptedError):runtime.recheck()
    cancelled[0]=False;lease.active=False
    with pytest.raises(RuntimeError):runtime.recheck()


def copied_executor(executor,tmp_path):
    import shutil
    target=tmp_path/'installation';lock=json.loads((ROOT/'runtime/gpt2_product/source-hashes.json').read_bytes())
    for name in [*lock,'runtime/gpt2_product/source-hashes.json']:
        path=target/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)
    executor.root=target
    return target


def test_same_revision_in_another_installation_does_not_reuse_old_root(tmp_path):
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,_=installation(tmp_path);lease=Lease();verify=lambda value:value is lease
    first=checked_runtime(executor,asset,lease,lease_verifier=verify,check_stop=lambda:None)
    second_executor=GuardedExecutor(approval_file=executor.approval_file)
    target=copied_executor(second_executor,tmp_path)
    second=checked_runtime(second_executor,asset,lease,lease_verifier=verify,check_stop=lambda:None)
    assert first.ProductWorker is not second.ProductWorker
    assert second.ProductWorker.__init__.__globals__['ROOT']==target
    path=target/'server/modellab/fine_tuning/gpt2_contracts.py'
    path.write_bytes(path.read_bytes()+b'\n# changed after runtime admission\n')
    with pytest.raises(ValueError,match='source changed'):second.recheck()
    first.recheck()


def test_runtime_does_not_import_model_libraries_in_fresh_parent(tmp_path):
    import subprocess,sys
    executor,asset,_,path=installation(tmp_path)
    code='''
import sys,importlib.abc
sys.path.insert(0,sys.argv[1])
class Forbid(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'torch','numpy','transformers','tokenizers','peft','safetensors'}:raise AssertionError(fullname)
sys.meta_path.insert(0,Forbid())
from modellab.fine_tuning.gpt2_runtime import checked_runtime
from modellab.fine_tuning.gpt2_assets import GuardedExecutor
from modellab.fine_tuning.gpt2_contracts import AssetInfo
class Lease:
 def assert_active(self):pass
lease=Lease()
runtime=checked_runtime(GuardedExecutor(approval_file=sys.argv[2]),AssetInfo.model_validate_json(sys.argv[3]),lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
runtime.recheck()
assert not {'torch','numpy','transformers','tokenizers','peft','safetensors'} & sys.modules.keys()
'''
    result=subprocess.run([sys.executable,'-I','-c',code,str(ROOT/'server'),str(path),asset.model_dump_json()],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_import_policy_swap_is_refused_and_not_cached(tmp_path,monkeypatch):
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,_=installation(tmp_path);lease=Lease()
    target=copied_executor(executor,tmp_path);policy_path=target/'runtime/gpt2_product/policy.json'
    original=Path.read_bytes;changed=[False]
    def swap(path):
        raw=original(path)
        if path==policy_path:
            value=json.loads(raw);value['lifetime_seconds']=123456;changed[0]=True
            return json.dumps(value).encode()
        return raw
    with monkeypatch.context() as patch:
        patch.setattr(Path,'read_bytes',swap)
        with pytest.raises(ValueError,match='policy'):
            checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    assert changed[0]
    runtime=checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    assert runtime.ProductWorker.__init__.__globals__['POLICY']['lifetime_seconds']==900
    runtime.recheck()


def test_checked_runtime_refuses_executor_root_rebinding(tmp_path):
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,_=installation(tmp_path);lease=Lease()
    runtime=checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    copied_executor(executor,tmp_path)
    with pytest.raises(ValueError,match='installation'):runtime.recheck()


def test_admission_uses_same_checked_loader_without_a_preadmitted_asset(tmp_path):
    from modellab.fine_tuning.gpt2_runtime import checked_admission_runtime
    executor,_,identity,path=installation(tmp_path);lease=Lease()
    executor.production_lease_verifier=lambda value:value is lease
    value=json.loads(path.read_text());value['accepted_shape_classes']=['development'];path.write_text(json.dumps(value))
    runtime=checked_admission_runtime(executor,lease,check_stop=lambda:None)
    assert runtime.execution_identity==identity
    assert runtime.approval_revision==hashlib.sha256(path.read_bytes()).hexdigest()
    assert runtime.approves_shape('development')
    assert not runtime.approves_shape('standard124m')
    path.write_text('{}')
    with pytest.raises(ValueError):runtime.approves_shape('development')


def test_actual_admission_executor_enters_shared_checked_loader(tmp_path,monkeypatch):
    from modellab.fine_tuning import gpt2_runtime
    executor,_,_,_=installation(tmp_path);lease=Lease()
    executor.production_lease_verifier=lambda value:value is lease
    class Reached(RuntimeError):pass
    def checked(actual,held,*,check_stop):
        assert actual is executor and held is lease
        check_stop()
        raise Reached('shared checked loader')
    monkeypatch.setattr(gpt2_runtime,'checked_admission_runtime',checked)
    with pytest.raises(Reached):executor(None,job_parent=tmp_path,lease=lease,check_stop=lambda:None)


def test_polling_checks_pinned_sources_without_rehashing(tmp_path,monkeypatch):
    from modellab.fine_tuning import gpt2_runtime as module
    executor,asset,_,_=installation(tmp_path);lease=Lease()
    runtime=module.checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    with runtime.polling() as check:
        with monkeypatch.context() as patch:
            patch.setattr(module,'_snapshot',lambda *a:pytest.fail('poll rehashes source inventory'))
            for _ in range(20):check()
    with pytest.raises(ValueError):check()


@pytest.mark.parametrize('change',['member','lock','policy','replace','directory','approval','lease','cancel'])
def test_polling_refuses_source_or_authority_change(tmp_path,change):
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,approval=installation(tmp_path);root=copied_executor(executor,tmp_path)
    lease=Lease();cancelled=[False]
    def stop():
        if cancelled[0]:raise InterruptedError('cancelled')
    runtime=checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=stop)
    with runtime.polling() as check:
        path=root/'server/modellab/fine_tuning/gpt2_contracts.py'
        if change in ('member','lock','policy'):
            if change=='lock':path=root/'runtime/gpt2_product/source-hashes.json'
            if change=='policy':path=root/'runtime/gpt2_product/policy.json'
            raw=path.read_bytes();path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        elif change=='replace':
            raw=path.read_bytes();path.unlink();path.write_bytes(raw)
        elif change=='directory':path.parent.rename(path.parent.with_name('moved'))
        elif change=='approval':approval.write_text('{}')
        elif change=='lease':lease.active=False
        else:cancelled[0]=True
        with pytest.raises((ValueError,OSError,RuntimeError)):check()


def test_polling_capture_race_closes_all_source_descriptors(tmp_path,monkeypatch):
    import os
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,_=installation(tmp_path);root=copied_executor(executor,tmp_path);lease=Lease()
    runtime=checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    target=root/'server/modellab/fine_tuning/gpt2_contracts.py';inode=target.stat().st_ino
    original=os.pread;fds=[]
    def replaced(fd,n,offset):
        fds.append(fd);raw=original(fd,n,offset)
        if os.fstat(fd).st_ino==inode:
            target.write_bytes(target.read_bytes()+b'\n# mutation during capture\n')
        return raw
    with monkeypatch.context() as patch:
        patch.setattr(os,'pread',replaced)
        with pytest.raises(ValueError,match='while pinning'):
            with runtime.polling():pytest.fail('Changed capture entered')
    assert fds
    for fd in set(fds):
        with pytest.raises(OSError):os.fstat(fd)


def test_polling_context_closes_held_descriptors(tmp_path):
    import os
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    executor,asset,_,_=installation(tmp_path);lease=Lease()
    runtime=checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    pins=runtime.polling()
    with pins as check:
        check();fds=[fd for _,_,fd,_ in pins.files]
    for fd in fds:
        with pytest.raises(OSError):os.fstat(fd)


from test_gpt2_activation import root as isolated_root  # noqa: E402,F401


def test_polling_isolation_rechecks_marker_without_rescanning_sources(tmp_path,isolated_root,monkeypatch):
    from types import SimpleNamespace
    from modellab.fine_tuning import gpt2_runtime as module
    from modellab.fine_tuning.gpt2_activation import open_isolated_acceptance
    executor,asset,_,_=installation(tmp_path);lease=Lease()
    executor.acceptance=open_isolated_acceptance(isolated_root,SimpleNamespace(enabled=False,bind='localhost'),flag='1')
    lease.worker=SimpleNamespace(data_dir=isolated_root)
    runtime=module.checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    with runtime.polling() as check:
        with monkeypatch.context() as patch:
            patch.setattr(module,'_snapshot',lambda *a:pytest.fail('isolated poll rehashes sources'))
            check()
            marker=isolated_root.parent/'acceptance.json'
            raw=marker.read_bytes();marker.unlink();marker.write_bytes(raw)
            with pytest.raises((ValueError,OSError)):check()


# The activation steps tell the owner these rules; they are enforced, not just written down.

def test_approval_receipt_with_a_second_hard_link_is_refused(tmp_path):
    import os
    executor,_,_,path=installation(tmp_path)
    raw,_=executor._approval()
    assert raw==path.read_bytes()
    os.link(path,tmp_path/'second-name.json')
    with pytest.raises(ValueError,match='bound'):executor._approval()


def test_approval_receipt_with_a_duplicate_key_is_refused(tmp_path):
    executor,_,_,path=installation(tmp_path)
    text=path.read_text()
    path.write_text(text[:-1]+',"policy_sha256":"'+'0'*64+'"}')
    with pytest.raises(ValueError,match='Duplicate'):executor._approval()


@pytest.mark.parametrize('mode',[0o620,0o602])
def test_approval_receipt_writable_by_others_is_refused(tmp_path,mode):
    executor,_,_,path=installation(tmp_path)
    path.chmod(mode)
    with pytest.raises(ValueError,match='Untrusted'):executor._approval()


def test_approval_receipt_digests_must_be_integers_one_and_forty(tmp_path):
    executor,_,_,path=installation(tmp_path)
    value=json.loads(path.read_text())
    numbers={key:item for key,item in value.items() if type(item) is int}
    assert numbers, 'the example receipt carries integer fields'
    for key in numbers:
        changed=dict(value);changed[key]=str(value[key])
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError):executor._approval()
