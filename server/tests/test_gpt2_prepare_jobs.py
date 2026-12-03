"""Preparation publication needs current consent and a clean, settled child."""
from contextlib import contextmanager
from types import SimpleNamespace
import threading
from uuid import uuid4
import hashlib
import json

import pytest

from modellab.fine_tuning import gpt2_contracts as c
from modellab.fine_tuning.gpt2_assets import AssetPreparationAuthority
from test_gpt2_preparation import dataset,inline,worker_result,ID
from test_gpt2_runtime import installation,Lease


class Assets:
    def __init__(self,data,executor,asset):self.data_dir,self.executor,self.asset=data,executor,asset;self.opened=False
    def _asset_metadata(self,identifier):
        assert identifier==self.asset.asset_id
        return self.asset,{}
    def access(self,source,kind):return SimpleNamespace(effective_private=self.asset.effective_private)
    def _authorise(self,access,consent,kind):
        if access.effective_private and not consent:raise PermissionError('private model')
    def asset_view(self,info,consent):return info
    @contextmanager
    def open_asset(self,identifier,revision,consent):
        assert revision==self.asset.revision
        self.opened=True
        try:yield SimpleNamespace(authority=AssetPreparationAuthority(identifier,revision,'c'*64),recheck=lambda stop:stop())
        finally:self.opened=False


def setup(tmp_path,monkeypatch,mode='success',private=False,duration=.1):
    from modellab.fine_tuning import gpt2_prepare_jobs as module
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    info,_=dataset(tmp_path,private=private)
    executor,asset,_,_=installation(tmp_path)
    assets=Assets(tmp_path,executor,asset);lease=Lease();lease.owners=[]
    lease.register_owner=lambda owner,settled:lease.owners.append((owner,settled))
    service=module.PreparationJobs(assets,lease_verifier=lambda value:value is lease)
    request=c.PrepareRequest(asset_id=asset.asset_id,asset_revision=asset.revision,dataset_id=ID,
        expected_dataset_revision=info.fingerprint,operation_id=str(uuid4()),confirm_private=private)
    workers=[];release=threading.Event();waiting=threading.Event()
    service._test_release=release;service._test_waiting=waiting
    class Worker:
        def __init__(self,receipt,**kwargs):
            assert assets.opened
            assert lease.owners and lease.owners[-1][0] is self and lease.owners[-1][1]() is False
            self.process=SimpleNamespace(returncode=None,poll=lambda:self.process.returncode)
            self.lock_fd=None;self._watchdog_thread=None;self.closed=False;self._failure=None
            self.job=kwargs['job_parent']/('gpt2-worker-'+uuid4().hex);(self.job/'output').mkdir(parents=True)
            self.probe={'guard':{'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}}
            self.document=json.loads(kwargs['inputs']['documents'].read())
            self.operation=kwargs['operation'];self.budget=kwargs['session_budget'];workers.append(self)
            if mode=='constructor_hold':
                self.lock_fd=object();self.process.returncode=0;waiting.set()
                raise RuntimeError('Constructor cleanup unconfirmed')
        def command(self,name,payload):
            if name=='inspect':return {'base_digest':'c'*64,'shape_class':'development'}
            assert name=='prepare'
            result=worker_result(self.document,asset);raw=json.dumps(result).encode()
            (self.job/'output/preparation.json').write_bytes(raw)
            return {'name':'preparation.json','length':len(raw),'sha256':('f'*64 if mode=='hash' else hashlib.sha256(raw).hexdigest()),
                    'preparation_revision':result['revision'],'base_digest':'c'*64,'train_targets':1,'validation_targets':1,'available':False,
                    'operation_cpu_seconds':duration,'operation_wall_seconds':.2}
        def close(self):
            assert not list((tmp_path/'gpt2-preparations').glob('*/info.json'))
            self.closed=True;self.process.returncode=1 if mode=='exit' else 0
            if mode=='revoke':assets.asset=asset.model_copy(update={'revision':'f'*64})
            if mode=='close_hold':self.lock_fd=object();waiting.set()
        def abort(self):
            if mode in {'constructor_hold','close_hold'} and not release.is_set():raise RuntimeError('Lock still owned')
            self.closed=True;self.process.returncode=0;self.lock_fd=None
    from test_gpt2_segments import structural_constructor
    runtimes=[]
    structural_constructor(monkeypatch,module,runtimes)
    def runtime_factory(*args,**kwargs):
        runtime=checked_runtime(*args,**kwargs);runtime.ProductWorker=Worker
        runtimes.append(runtime)
        return runtime
    monkeypatch.setattr(module,'checked_runtime',runtime_factory)
    return module,service,request,lease,assets,workers


def test_prepare_publishes_only_after_exit_with_exact_documents(tmp_path,monkeypatch,inline):
    _,service,request,lease,assets,workers=setup(tmp_path,monkeypatch)
    result=service.execute(request,lease=lease,check_stop=lambda:None)
    assert result.available and result.train_documents==result.validation_documents==1
    assert result.dataset_revision==request.expected_dataset_revision
    assert len(workers)==1 and workers[0].closed and not assets.opened
    assert workers[0].operation['mode']=='prepare'
    assert not list((tmp_path/'gpt2-preparations').glob('.prepare_*'))


@pytest.mark.parametrize('mode',['exit','hash','revoke'])
def test_unconfirmed_or_changed_preparation_never_becomes_ready(tmp_path,monkeypatch,inline,mode):
    _,service,request,lease,_,_=setup(tmp_path,monkeypatch,mode)
    with pytest.raises((ValueError,PermissionError)):
        service.execute(request,lease=lease,check_stop=lambda:None)
    assert not list((tmp_path/'gpt2-preparations').glob('*/info.json'))


def test_prepare_private_dataset_refuses_before_content_or_worker(tmp_path,monkeypatch,inline):
    module,service,request,lease,_,workers=setup(tmp_path,monkeypatch,private=True)
    monkeypatch.setattr(module,'stage_documents',lambda *args,**kwargs:pytest.fail('read private text'))
    with pytest.raises(Exception,match='private'):
        service.execute(request.model_copy(update={'confirm_private':False}),lease=lease,check_stop=lambda:None)
    assert not workers


def test_prepare_cancel_after_child_close_suppresses_publication(tmp_path,monkeypatch,inline):
    _,service,request,lease,_,workers=setup(tmp_path,monkeypatch)
    def stop():
        if workers and workers[0].closed:raise InterruptedError('cancelled after close')
    with pytest.raises(InterruptedError):service.execute(request,lease=lease,check_stop=stop)
    assert not list((tmp_path/'gpt2-preparations').glob('*/info.json'))


@pytest.mark.parametrize('mode',['constructor_hold','close_hold'])
def test_prepare_retains_inputs_until_native_cleanup_settles(tmp_path,monkeypatch,inline,mode):
    _,service,request,lease,assets,workers=setup(tmp_path,monkeypatch,mode)
    failures=[]
    def execute():
        try:service.execute(request,lease=lease,check_stop=lambda:None)
        except BaseException as error:failures.append(error)
    owner=threading.Thread(target=execute)
    owner.start()
    try:
        assert service._test_waiting.wait(3)
        assert owner.is_alive() and assets.opened
        assert list((tmp_path/'gpt2-preparations').glob('.prepare_*/documents.json'))
        assert lease.owners and lease.owners[0][1]() is False
        assert not list((tmp_path/'gpt2-preparations').glob('*/info.json'))
    finally:
        service._test_release.set();owner.join(4)
    assert not owner.is_alive() and failures and not assets.opened
    assert all(check() for _,check in lease.owners)
    assert not list((tmp_path/'gpt2-preparations').glob('.prepare_*'))


def test_preparation_result_rechecks_current_private_model_access(tmp_path,monkeypatch,inline):
    module,service,request,lease,assets,_=setup(tmp_path,monkeypatch)
    result=service.execute(request,lease=lease,check_stop=lambda:None)
    assets.asset=assets.asset.model_copy(update={'effective_private':True})
    original=module.read_preparation_info
    monkeypatch.setattr(module,'read_preparation_info',lambda *a,**k:pytest.fail('Opened private preparation'))
    with pytest.raises(PermissionError):service.view(request,result,False)
    monkeypatch.setattr(module,'read_preparation_info',original)
    assert service.view(request,result,True).effective_private


def test_saved_preparation_result_read_never_starts_a_dataset_child(tmp_path,monkeypatch,inline):
    from modellab.datasets import builds
    _,service,request,lease,_,_=setup(tmp_path,monkeypatch)
    result=service.execute(request,lease=lease,check_stop=lambda:None)
    monkeypatch.setattr(builds,'read_split_in_child',lambda *a,**k:pytest.fail('GET result started a dataset child'))
    assert service.view(request,result,False)==result


def test_dataset_privacy_change_during_final_saved_hash_refuses(tmp_path,monkeypatch,inline):
    from modellab.downloads.safefs import CompletedFile
    _,service,request,lease,_,_=setup(tmp_path,monkeypatch)
    result=service.execute(request,lease=lease,check_stop=lambda:None)
    original=CompletedFile.sha256
    changed=[]
    def hashing(handle,*args,**kwargs):
        value=original(handle,*args,**kwargs)
        if handle.name=='prepared.json':
            path=tmp_path/'datasets'/ID/'info.json'
            metadata=json.loads(path.read_text());metadata['private']=True;path.write_text(json.dumps(metadata));changed.append(True)
        return value
    monkeypatch.setattr(CompletedFile,'sha256',hashing)
    with pytest.raises(Exception,match='private|authority|metadata|changed'):
        service.view(request,result,False)
    assert changed


@pytest.mark.parametrize('filename',['info.json','prepared.json'])
def test_saved_preparation_null_containers_refuse_boundedly(tmp_path,monkeypatch,inline,filename):
    _,service,request,lease,_,_=setup(tmp_path,monkeypatch)
    result=service.execute(request,lease=lease,check_stop=lambda:None)
    (tmp_path/'gpt2-preparations'/result.preparation_id/filename).write_text('null')
    with pytest.raises(ValueError):service.view(request,result,False)


def test_private_change_during_result_readiness_check_refuses(tmp_path,monkeypatch,inline):
    _,service,request,lease,assets,_=setup(tmp_path,monkeypatch)
    result=service.execute(request,lease=lease,check_stop=lambda:None)
    original=assets.asset_view
    def readiness(*args):
        value=original(*args)
        path=tmp_path/'datasets'/ID/'info.json'
        metadata=json.loads(path.read_text());metadata['private']=True;path.write_text(json.dumps(metadata))
        return value
    monkeypatch.setattr(assets,'asset_view',readiness)
    with pytest.raises(Exception,match='private'):service.view(request,result,False)


@pytest.mark.parametrize('duration',[True,-1,901,float('nan'),float('inf'),'0.1'])
def test_preparation_refuses_invalid_native_duration(tmp_path,monkeypatch,inline,duration):
    _,service,request,lease,_,workers=setup(tmp_path,monkeypatch,duration=duration)
    with pytest.raises(ValueError,match='duration'):
        service.execute(request,lease=lease,check_stop=lambda:None)
    assert workers[0].closed
    assert not list((tmp_path/'gpt2-preparations').glob('*/info.json'))
