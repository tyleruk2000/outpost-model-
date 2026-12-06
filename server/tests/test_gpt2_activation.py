"""Operator-only disposable acceptance roots, never normal app data."""
import importlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import pytest

@pytest.fixture
def root():
    parent=Path(tempfile.mkdtemp(prefix='modellab-gpt2-acceptance-')).resolve()
    data=parent/'data';data.mkdir(mode=0o700)
    try:yield data
    finally:shutil.rmtree(parent)

def api():return importlib.import_module('modellab.fine_tuning.gpt2_activation')

def network(**kw):return SimpleNamespace(enabled=False,bind='127.0.0.1',**kw)

def test_disabled_does_not_touch_normal_data(tmp_path):
    assert api().open_isolated_acceptance(tmp_path/'absent',network(),flag='0') is None
    assert not (tmp_path/'absent').exists()

def test_only_empty_disposable_root_can_begin_then_same_root_can_restart(root):
    session=api().open_isolated_acceptance(root,network(),flag='1')
    session.recheck()
    (root/'authored-evidence').write_text('retained')
    resumed=api().open_isolated_acceptance(root,network(),flag='1')
    assert session.identity==resumed.identity
    assert session.activation_mode=='isolated_acceptance'

@pytest.mark.parametrize('fault',['normal_path','nonempty','network','wildcard','directory_mode','marker'])
def test_unsafe_start_refuses_before_writing(root,tmp_path,fault):
    selected=root;net=network()
    if fault=='normal_path':selected=tmp_path
    elif fault=='nonempty':(root/'owner.txt').write_text('preserve')
    elif fault=='network':net.enabled=True
    elif fault=='wildcard':net.bind='0.0.0.0'
    elif fault=='directory_mode':root.chmod(0o777)
    elif fault=='marker':(root.parent/'acceptance.json').write_text('{}')
    with pytest.raises((ValueError,OSError)):api().open_isolated_acceptance(selected,net,flag='1')
    if fault=='nonempty':assert (root/'owner.txt').read_text()=='preserve'

@pytest.mark.parametrize('fault',['data_replacement','marker_replacement','marker_mode'])
def test_active_authority_rechecks_held_identity(root,fault):
    session=api().open_isolated_acceptance(root,network(),flag='1')
    if fault=='data_replacement':root.rename(root.with_name('old-data'));root.mkdir(mode=0o700)
    elif fault=='marker_replacement':
        path=root.parent/'acceptance.json';raw=path.read_bytes();path.unlink();path.write_bytes(raw)
    else:(root.parent/'acceptance.json').chmod(0o666)
    with pytest.raises((ValueError,OSError)):session.recheck()

@pytest.mark.parametrize('flag',['true','2','yes'])
def test_invalid_mode_does_not_silently_activate(root,flag):
    with pytest.raises(ValueError):api().open_isolated_acceptance(root,network(),flag=flag)

def test_isolated_mode_uses_identical_checked_helpers_without_fabricating_review(root,tmp_path,monkeypatch):
    from test_gpt2_runtime import installation,Lease
    from modellab.fine_tuning.gpt2_assets import GuardedExecutor
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    from modellab.fine_tuning import gpt2_contracts as c
    approved,asset,identity,_=installation(tmp_path);lease=Lease();lease.worker=SimpleNamespace(data_dir=root)
    session=api().open_isolated_acceptance(root,network(),flag='1')
    isolated=GuardedExecutor(acceptance=session)
    monkeypatch.setattr('subprocess.Popen',lambda *a,**k:pytest.fail('Activation launched a child'))
    kwargs=dict(lease_verifier=lambda value:value is lease,check_stop=lambda:None)
    a=checked_runtime(approved,asset,lease,**kwargs);b=checked_runtime(isolated,asset,lease,**kwargs)
    assert a.execution_identity==b.execution_identity==identity
    assert a.ProductWorker is b.ProductWorker
    assert isolated.activation_mode=='isolated_acceptance'
    raw,_=isolated._approval()
    with pytest.raises(ValueError):c.ApprovalReceipt.model_validate_json(raw)
    assert b.approves_shape('development') and b.approves_shape('standard124m')
    (root.parent/'acceptance.json').chmod(0o600)
    (root.parent/'acceptance.json').write_text('{}')
    with pytest.raises(ValueError):b.recheck()

def test_isolated_authority_cannot_mix_review_receipt_or_duck_type(root,tmp_path):
    from modellab.fine_tuning.gpt2_assets import GuardedExecutor
    session=api().open_isolated_acceptance(root,network(),flag='1')
    with pytest.raises(ValueError):GuardedExecutor(acceptance=session,approval_file=tmp_path/'approval.json')
    with pytest.raises(ValueError):GuardedExecutor(acceptance=SimpleNamespace(recheck=lambda:None))

def test_app_checks_operator_mode_before_mutating_normal_root(tmp_path,monkeypatch):
    from modellab.app import create_app
    monkeypatch.setenv('MODELLAB_GPT2_ACCEPTANCE','1')
    path=tmp_path/'owner-data'
    with pytest.raises(ValueError):create_app(path)
    assert not path.exists()

def test_app_installs_isolated_authority_and_only_explicit_routes(root,monkeypatch):
    from modellab.app import create_app
    monkeypatch.setenv('MODELLAB_GPT2_ACCEPTANCE','1')
    app=create_app(root)
    try:
        executor=app.state.gpt2_assets.executor
        assert executor.activation_mode=='isolated_acceptance'
        assert executor.acceptance.data_dir==root
        assert app.state.gpt2_runs is app.state.worker.gpt2_runs
        paths=set(app.openapi()['paths'])
        assert '/api/fine-tuning/gpt2/runs' in paths
        assert '/api/fine-tuning/gpt2/runs/{run_id}/saved' in paths
        assert '/api/fine-tuning/gpt2/runs/{run_id}/publication' in paths
        assert '/api/fine-tuning/gpt2/runs/{run_id}/publication/finish' in paths
    finally:
        app.state.gpt2_jobs.close();app.state.gpt2_assets.close();app.state.worker.shutdown()


def test_marker_stat_cannot_authorise_different_replacement_read(root,monkeypatch):
    m=api();session=m.open_isolated_acceptance(root,network(),flag='1')
    original=m.read_metadata;changed=[]
    def replace(folder,name,limit):
        if name=='acceptance.json' and not changed:
            path=root.parent/name;raw=path.read_bytes();path.unlink();path.write_bytes(raw);path.chmod(0o600);changed.append(True)
        return original(folder,name,limit)
    monkeypatch.setattr(m,'read_metadata',replace)
    with pytest.raises((ValueError,OSError)):session.recheck()
    assert changed


def test_marker_permissions_checked_on_actual_read_file(root,monkeypatch):
    m=api();session=m.open_isolated_acceptance(root,network(),flag='1')
    original=m.read_metadata;changed=[]
    def change_mode(folder,name,limit):
        if name=='acceptance.json' and not changed:
            (root.parent/name).chmod(0o666);changed.append(True)
        return original(folder,name,limit)
    monkeypatch.setattr(m,'read_metadata',change_mode)
    with pytest.raises((ValueError,OSError)):session.recheck()
    assert changed

@pytest.mark.parametrize('client,allowed',[(('127.0.0.1',123),True),(('::1',123),True),(('192.168.1.2',123),False),(None,False)])
def test_acceptance_http_is_confined_to_actual_loopback_clients(root,client,allowed):
    import asyncio
    session=api().open_isolated_acceptance(root,network(),flag='1');called=[];sent=[]
    async def downstream(scope,receive,send):called.append(True)
    async def send(message):sent.append(message)
    async def receive():return {'type':'http.request','body':b''}
    middleware=api().AcceptanceLoopbackMiddleware(downstream,authority=session)
    asyncio.run(middleware({'type':'http','client':client},receive,send))
    assert bool(called)==allowed
    if not allowed:assert sent[0]['status']==403

def test_acceptance_cannot_bind_services_to_another_data_root(root,tmp_path):
    from modellab.fine_tuning.gpt2_services import open_services
    session=api().open_isolated_acceptance(root,network(),flag='1')
    with pytest.raises(ValueError):open_services(tmp_path,SimpleNamespace(data_dir=tmp_path),None,acceptance=session)


def test_isolated_runtime_refuses_a_lease_from_another_root(root,tmp_path):
    from test_gpt2_runtime import installation,Lease
    from modellab.fine_tuning.gpt2_assets import GuardedExecutor
    from modellab.fine_tuning.gpt2_runtime import checked_runtime
    _,asset,_,_=installation(tmp_path);lease=Lease();lease.worker=SimpleNamespace(data_dir=tmp_path)
    executor=GuardedExecutor(acceptance=api().open_isolated_acceptance(root,network(),flag='1'))
    with pytest.raises(ValueError):checked_runtime(executor,asset,lease,lease_verifier=lambda value:value is lease,check_stop=lambda:None)


from test_reset_data import reset
from types import SimpleNamespace
from starlette.testclient import TestClient
from modellab.app import create_app

def test_reset_keeps_startup_isolated_authority(root,monkeypatch):
    monkeypatch.setenv('MODELLAB_GPT2_ACCEPTANCE','1')
    app=create_app(root)
    with TestClient(app,base_url='http://127.0.0.1',client=('127.0.0.1',123)) as client:
        old=app.state.gpt2_assets.executor.acceptance
        result=reset(SimpleNamespace(app=app,client=client,data_dir=root))
        assert result.status_code==200,result.text
        assert app.state.gpt2_assets.executor.acceptance is old
        assert app.state.gpt2_assets.executor.activation_mode=='isolated_acceptance'
