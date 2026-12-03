"""Disposable fault harness tests; no native fault-proof claim."""
import importlib.util
import json
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]

def module():
    sys.path.insert(0,str(ROOT))
    try:
        import gpt2_product.acceptance_faults as value
        return value
    finally:sys.path.remove(str(ROOT))


def test_journal_append_preserves_existing_bytes_and_rejects_tampering(tmp_path):
    a=module();folder=tmp_path/'case';folder.mkdir();checks=[]
    journal=a.Journal(folder,{'run':'a'*12},lambda:checks.append('checked'))
    journal.append('before',{'step':1});first=(folder/'000001.json').read_bytes()
    journal.append('after',{'step':1});assert (folder/'000001.json').read_bytes()==first
    assert len(checks)>=2
    (folder/'000001.json').write_bytes(first+b' ')
    with pytest.raises(ValueError):a.Journal(folder,{'run':'a'*12},lambda:None)


def test_journal_refuses_foreign_binding_without_write(tmp_path):
    a=module();folder=tmp_path/'case';folder.mkdir()
    a.Journal(folder,{'run':'a'*12},lambda:None).append('start',{})
    with pytest.raises(ValueError):a.Journal(folder,{'run':'b'*12},lambda:None)
    assert len(list(folder.glob('*.json')))==1


def test_resumed_evidence_numbering_never_overwrites(tmp_path):
    a=module();root=tmp_path/'root';root.mkdir(mode=0o700);(root/'data').mkdir(mode=0o700);(root/'evidence').mkdir()
    (root/'evidence/server-7.log').write_bytes(b'original');(root/'evidence/server-7-exit.json').write_text('{"returncode":0}');(root/'evidence/http-000019.json').write_bytes(b'original')
    server=a.ResumedServer(tmp_path,Path('/python'),root,8397)
    client=a.ResumedAPI(8397,root/'evidence',server=server)
    assert server.starts==7 and client.sequence==19
    assert (root/'evidence/server-7.log').read_bytes()==b'original'


def test_sparse_pad_is_logically_large_without_large_allocation(tmp_path):
    a=module();checks=[]
    with a.SparsePad(tmp_path,lambda:checks.append(1),size=1024**3+1) as pad:
        assert pad.record['size']==1024**3+1
        assert pad.record['allocated_bytes']<1024**2
        path=tmp_path/pad.name;assert path.stat().st_size==1024**3+1
    assert not path.exists() and checks


def test_sparse_pad_replacement_is_not_removed(tmp_path):
    a=module();pad=a.SparsePad(tmp_path,lambda:None,size=100);pad.__enter__()
    path=tmp_path/pad.name;path.unlink();path.write_text('foreign')
    with pytest.raises(ValueError):pad.__exit__(None,None,None)
    assert path.read_text()=='foreign'


def test_corruption_restores_only_exact_owned_file(tmp_path):
    import struct
    a=module();base=tmp_path/'base';base.mkdir();archive=tmp_path/'archive';archive.mkdir()
    target=base/'model.safetensors';raw=struct.pack('<Q',2)+b'{}'+b'123456';target.write_bytes(raw)
    with pytest.raises(RuntimeError):
        with a.CorruptOwnedBase(base,archive,lambda:None) as fault:
            assert target.read_bytes()!=raw
            assert target.stat().st_size==len(raw)
            raise RuntimeError('deliberate refusal')
    assert target.read_bytes()==raw


def test_corruption_refuses_to_overwrite_foreign_replacement(tmp_path):
    import struct
    a=module();base=tmp_path/'base';base.mkdir();archive=tmp_path/'archive';archive.mkdir()
    target=base/'model.safetensors';target.write_bytes(struct.pack('<Q',2)+b'{}'+b'123456')
    fault=a.CorruptOwnedBase(base,archive,lambda:None);fault.__enter__()
    target.unlink();target.write_bytes(b'foreign')
    with pytest.raises(ValueError):fault.__exit__(None,None,None)
    assert target.read_bytes()==b'foreign'


def test_prefix_comparison_refuses_missing_or_changed_committed_bytes():
    a=module();before={'0':{'sha':'a'},'1':{'sha':'b'}}
    a.require_prefix(before,{**before,'2':{'sha':'c'}})
    with pytest.raises(ValueError):a.require_prefix(before,{'0':{'sha':'a'}})
    with pytest.raises(ValueError):a.require_prefix(before,{'0':{'sha':'a'},'1':{'sha':'changed'}})


def test_run_binding_rejects_goal_or_lineage_change():
    a=module();run={'id':'a'*12,'kind':'gpt2_lora','config':{'steps':40,'gpt2_product':{'identity':{'run_id':'a'*12,'lineage_revision':'b'*64,'goal':40}}}}
    identity=a.run_binding(run)
    assert identity['goal']==40
    run['config']['gpt2_product']['identity']['goal']=3
    with pytest.raises(ValueError):a.run_binding(run)


def test_launch_budget_is_actual_unchanged_900_seconds(tmp_path):
    a=module();run='a'*12;operation='b'*32
    job=tmp_path/'gpt2-work'/operation/'gpt2-worker-one';job.mkdir(parents=True)
    launch={'operation':{'mode':'train','training':{'run_id':run},'restore_step':0},'session_budget':{'session_id':operation,'started_monotonic':10.,'deadline_monotonic':910.}}
    (job/'launch.json').write_text(json.dumps(launch));(job/'supervisor.json').write_text(json.dumps({'child_exit_confirmed':True,'return_code':0,'stop_reason':None}))
    result=a.closed_attempt(tmp_path,run)
    assert result['budget']['deadline_monotonic']==910.
    launch['session_budget']['deadline_monotonic']=11.;(job/'launch.json').write_text(json.dumps(launch))
    with pytest.raises(ValueError):a.closed_attempt(tmp_path,run)


def test_sparse_pad_is_retained_when_cleanup_authority_refuses(tmp_path):
    a=module();allowed=[True]
    def check():
        if not allowed[0]:raise ValueError('terminal ownership unconfirmed')
    pad=a.SparsePad(tmp_path,check,size=100);pad.__enter__();allowed[0]=False
    with pytest.raises(ValueError):pad.__exit__(None,None,None)
    assert (tmp_path/pad.name).stat().st_size==100


def test_unknown_prior_server_exit_refuses_restart(tmp_path):
    a=module();root=tmp_path/'root';root.mkdir(mode=0o700);(root/'data').mkdir(mode=0o700);(root/'evidence').mkdir()
    (root/'evidence/server-2.log').write_text('unconfirmed')
    with pytest.raises(ValueError,match='unconfirmed'):a.ResumedServer(tmp_path,Path('/python'),root,8397)


def test_directory_replacement_refuses_before_pad_creation(tmp_path):
    a=module();parent=tmp_path/'owned';parent.mkdir();held=a.Directory(parent)
    parent.rename(tmp_path/'old');parent.mkdir()
    try:
        with pytest.raises(ValueError):held.recheck()
    finally:held.close()


def test_process_sampler_uses_exclusive_evidence_and_joins(tmp_path):
    from types import SimpleNamespace
    a=module();data=tmp_path/'data';data.mkdir();(data/'x').write_bytes(b'abc')
    with a.EvidenceSampler(tmp_path,data,SimpleNamespace(process=None),lambda:None) as sampler:
        sampler.sample_once()
    records=[json.loads(line) for line in sampler.path.read_bytes().splitlines()]
    assert records and records[0]['total_bytes']==3
    assert not sampler.thread.is_alive()
    with a.EvidenceSampler(tmp_path,data,SimpleNamespace(process=None),lambda:None) as other:other.sample_once()
    assert other.path!=sampler.path and sampler.path.exists()


def test_native_lock_probe_refuses_live_holder_and_never_replaces_file(tmp_path):
    import fcntl
    import os
    a=module();path=tmp_path/'native.lock';path.write_bytes(b'preserve');before=path.stat().st_ino
    fd=os.open(path,os.O_RDWR);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        with pytest.raises(BlockingIOError):a.probe_native_lock(path)
    finally:os.close(fd)
    proof=a.probe_native_lock(path)
    assert proof['acquired_nonblocking'] is True
    assert path.stat().st_ino==before and path.read_bytes()==b'preserve'


def test_workspace_reopens_exact_case_and_refuses_changed_marker(tmp_path):
    import hashlib
    import os
    import shutil
    from types import SimpleNamespace
    a=module();root=a.base.new_workspace();install=tmp_path/'installation'
    try:
        for relative in ['runtime/gpt2_product','runtime/gpt2_tuning','server/modellab','examples/standard_tools/gpt2_tuning']:(install/relative).mkdir(parents=True)
        for relative in ['runtime/gpt2_product/policy.json','runtime/gpt2_tuning/policy.json']:(install/relative).write_text('{}')
        (install/'runtime/gpt2_product/source-hashes.json').write_text(json.dumps({'runtime/gpt2_product/policy.json':hashlib.sha256(b'{}').hexdigest()}))
        marker={'version':1,'mode':'isolated_acceptance','session':'a'*32,'data_dir':str(root/'data'),
                'parent_identity':[root.stat().st_dev,root.stat().st_ino],'data_identity':[(root/'data').stat().st_dev,(root/'data').stat().st_ino],'uid':os.getuid()}
        a.base.write(root/'acceptance.json',marker);a.base.write(root/'evidence/frozen-before.json',a.base.frozen_sources(install))
        for name in ('standard','development'):(root/'sources'/name).mkdir()
        a.base.write(root/'sources.json',[{'id':name,'path':str(root/'sources'/name)} for name in ('standard','development')])
        a.base.write(root/'evidence/originals-before.json',{'standard':{},'development':{}})
        args=SimpleNamespace(workspace=str(root),installation=str(install),case='case-one',control_run='a'*12,python='/python',port=8397,
            standard_original=str(root/'sources/standard'),development_original=str(root/'sources/development'))
        work=a.Workspace(args);work.journal.append('bound',{});work.finish()
        resumed=a.Workspace(args);assert resumed.journal.latest('bound')=={}
        marker['session']='b'*32;a.base.write(root/'acceptance.json',marker)
        try:
            with pytest.raises(ValueError):resumed.journal.append('must-not-write',{})
        finally:resumed._release()
        assert len(list((root/'evidence/faults/case-one').glob('[0-9]*.json')))==1
    finally:shutil.rmtree(root)


@pytest.mark.parametrize('bad', ['boolean_version','extra','foreign_inode'])
def test_marker_schema_rejects_nonliteral_or_foreign_identity(tmp_path,bad):
    import os
    a=module();(tmp_path/'data').mkdir()
    value={'version':1,'mode':'isolated_acceptance','session':'a'*32,'data_dir':str(tmp_path/'data'),
        'parent_identity':[tmp_path.stat().st_dev,tmp_path.stat().st_ino],
        'data_identity':[(tmp_path/'data').stat().st_dev,(tmp_path/'data').stat().st_ino],'uid':os.getuid()}
    if bad=='boolean_version':value['version']=True
    if bad=='extra':value['extra']='ignored'
    if bad=='foreign_inode':value['data_identity'][1]+=1
    with pytest.raises(ValueError):a.validate_marker(value,tmp_path)


def test_terminal_status_does_not_override_busy_cleanup_authority():
    a=module()
    with pytest.raises(ValueError):a.require_idle({'activity':{'busy':True}})
    with pytest.raises(ValueError):a.require_idle({'activity':{'busy':0}})
    a.require_idle({'activity':{'busy':False}})


def test_unresolved_finish_request_refuses_new_continue(tmp_path):
    from types import SimpleNamespace
    a=module();journal=a.Journal(tmp_path,{},lambda:None)
    journal.append('fault-run',{'run_id':'a'*12});journal.append('corrupt-restored',{'ok':True});journal.append('deadline-observed',{'prefix':{}})
    journal.append('stage-start',{'stage':'finish'});journal.append('continue-intent',{'run_id':'a'*12,'request':{'operation_id':'00000000-0000-4000-8000-000000000001'}})
    journal.append('stage-refused',{'stage':'finish'})
    calls=[]
    def continuation(value):calls.append(value);raise ValueError('new Continue attempted')
    with pytest.raises(ValueError):a.finish_case(SimpleNamespace(journal=journal,continue_run=continuation))
    assert calls==[]


def test_unresolved_corruption_refuses_even_before_reading_current_base(tmp_path):
    from types import SimpleNamespace
    a=module();journal=a.Journal(tmp_path,{},lambda:None)
    journal.append('fault-run',{'run_id':'a'*12});journal.append('resource-observed',{'ok':True})
    journal.append('corrupt-intent',{'backup':'original-exact-inode','changed':'corrupt-exact-inode'})
    calls=[]
    def run(value):calls.append(value);raise ValueError('entered fault stage')
    with pytest.raises(ValueError):a.corrupt_case(SimpleNamespace(journal=journal,run=run))
    assert calls==[]


def test_cli_replay_refuses_before_starting_server(tmp_path,monkeypatch):
    from types import SimpleNamespace
    a=module();journal=a.Journal(tmp_path,{},lambda:None)
    journal.append('stage-start',{'stage':'finish'});journal.append('stage-refused',{'stage':'finish'})
    opened=[];finished=[]
    work=SimpleNamespace(journal=journal,open=lambda:opened.append(True),finish=lambda:finished.append(True))
    monkeypatch.setattr(a,'Workspace',lambda args:work)
    with pytest.raises(ValueError):a.main(['finish','--execute','--workspace',str(tmp_path),'--installation',str(tmp_path),
        '--python','/python','--case','same-case','--control-run','a'*12])
    assert opened==[] and finished==[True]


def test_changed_base_continue_is_journalled_before_post(tmp_path):
    from types import SimpleNamespace
    import struct
    a=module();data=tmp_path/'data';case=tmp_path/'case';case.mkdir();base=data/'gpt2-assets/asset/base';base.mkdir(parents=True)
    original=struct.pack('<Q',2)+b'{}'+b'123456';(base/'model.safetensors').write_bytes(original)
    journal=a.Journal(case,{},lambda:None);binding={'run_id':'a'*12,'lineage_revision':'b'*64,'config':{'gpt2_product':{'identity':{'asset_id':'asset'}}}}
    journal.append('fault-run',binding);journal.append('resource-observed',{'prefix':{}})
    run={'id':'a'*12,'status':'failed'};seen=[]
    class StopAfterCheck(RuntimeError):pass
    def call(method,path,request):
        intent=journal.latest('corrupt-continue-intent')
        assert intent=={'run_id':'a'*12,'request':request}, 'Full exact UUID request must be durable before POST'
        seen.append(request);raise StopAfterCheck
    work=SimpleNamespace(journal=journal,data=data,case_folder=case,server=SimpleNamespace(process=None),server_settled=True,
        check=lambda:None,run=lambda run_id:run,check_run=lambda *args:None,prefix=lambda run:{},inventories=lambda run_id:{},
        close_server=lambda:None,open=lambda:None,api=SimpleNamespace(sequence=0,call=call))
    with pytest.raises(StopAfterCheck):a.corrupt_case(work)
    assert len(seen)==1 and (base/'model.safetensors').read_bytes()==original


def test_current_stage_token_allows_one_attempt_but_never_existing_intent(tmp_path):
    a=module();journal=a.Journal(tmp_path,{},lambda:None)
    journal.append('stage-start',{'stage':'resource','attempt_id':'old'})
    journal.append('resource-continue-intent',{'request':{'operation_id':'old-request'}})
    journal.append('stage-finished',{'stage':'resource'})
    a.require_fresh_stage(journal,'finish')
    journal.append('stage-start',{'stage':'finish','attempt_id':'current'})
    a.require_fresh_stage(journal,'finish','current')
    with pytest.raises(ValueError):a.require_fresh_stage(journal,'finish','different')
    journal.append('finish-continue-intent',{'request':{'operation_id':'exact-request'}})
    with pytest.raises(ValueError):a.require_fresh_stage(journal,'finish','current')


def test_stage_specific_continue_request_is_durable_before_http(tmp_path):
    from types import SimpleNamespace
    a=module();journal=a.Journal(tmp_path,{},lambda:None);seen=[]
    def call(method,path,request):
        assert journal.latest('finish-continue-intent')=={'run_id':'a'*12,'request':request}
        assert journal.latest('resource-continue-intent') is None
        seen.append(request)
    work=SimpleNamespace(journal=journal,api=SimpleNamespace(call=call))
    binding={'run_id':'a'*12,'lineage_revision':'b'*64}
    operation=a.Workspace.continue_run(work,binding,stage='finish')
    assert seen[0]['operation_id']==operation
    with pytest.raises(ValueError):a.Workspace.continue_run(work,binding,stage='finish')
    assert len(seen)==1


def test_fault_sampler_waits_for_delayed_harmless_exit(tmp_path):
    from types import SimpleNamespace
    import subprocess,sys,threading,psutil
    a=module();process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(.2)'])
    sampler=a.EvidenceSampler(tmp_path,tmp_path,SimpleNamespace(process=None),lambda:None)
    sampler.identities[(process.pid,psutil.Process(process.pid).create_time())]=False
    reaper=threading.Thread(target=process.wait);reaper.start()
    try:
        result=sampler.require_recorded_exits(timeout=1.)
        assert result['settlement']['remaining_identities']==[]
        assert result['settlement']['elapsed_seconds']>.05
    finally:
        reaper.join(2)
        if process.poll() is None:process.terminate();process.wait(5)
    assert not reaper.is_alive()


def test_fault_sampler_bounds_live_child_without_signalling(tmp_path):
    from types import SimpleNamespace
    import subprocess,sys,time,psutil
    a=module();process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']);created=psutil.Process(process.pid).create_time()
    sampler=a.EvidenceSampler(tmp_path,tmp_path,SimpleNamespace(process=None),lambda:None);sampler.identities[(process.pid,created)]=False
    started=time.monotonic()
    try:
        with pytest.raises(ValueError,match='timeout'):sampler.require_recorded_exits(timeout=.1)
        assert .08<=time.monotonic()-started<1. and process.poll() is None
        assert sampler.settlement_evidence['remaining_identities']==[{'pid':process.pid,'created_at':created,'server':False}]
    finally:process.terminate();process.wait(5)


def test_fault_sampler_unknown_identity_refuses_and_preserves_details(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import psutil
    a=module();sampler=a.EvidenceSampler(tmp_path,tmp_path,SimpleNamespace(process=None),lambda:None);sampler.identities[(123,1.)]=False
    def denied(pid):raise psutil.AccessDenied(pid)
    monkeypatch.setattr(psutil,'Process',denied)
    with pytest.raises(ValueError,match='inspect'):sampler.require_recorded_exits(timeout=1.)
    assert sampler.settlement_evidence['unknown_identities']==[{'pid':123,'created_at':1.,'server':False}]


def test_fault_cleanup_failure_journals_exact_unresolved_identities(tmp_path):
    from types import SimpleNamespace
    a=module();journal=a.Journal(tmp_path,{},lambda:None)
    details={'remaining_identities':[{'pid':123,'created_at':1.,'server':False}],'unknown_identities':[],'timeout_seconds':5.,'elapsed_seconds':5.}
    def refused():raise ValueError('settlement timeout')
    sampler=SimpleNamespace(__exit__=lambda *args:None,require_recorded_exits=refused,settlement_evidence=details)
    server=SimpleNamespace(process=object(),starts=2)
    server.close=lambda:setattr(server,'process',None)
    work=SimpleNamespace(server=server,sampler=sampler,server_settled=False,journal=journal)
    with pytest.raises(ValueError,match='timeout'):a.Workspace.close_server(work)
    assert journal.latest('server-cleanup-unconfirmed')['settlement']==details
    assert work.server_settled is False


@pytest.mark.parametrize('timeout',[-1,5.01,float('nan'),True])
def test_fault_sampler_refuses_unbounded_settlement(tmp_path,timeout):
    from types import SimpleNamespace
    a=module();sampler=a.EvidenceSampler(tmp_path,tmp_path,SimpleNamespace(process=None),lambda:None)
    with pytest.raises(ValueError,match='bounded'):sampler.require_recorded_exits(timeout=timeout)


def test_fault_sampler_distinguishes_reused_pid(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import psutil
    a=module();sampler=a.EvidenceSampler(tmp_path,tmp_path,SimpleNamespace(process=None),lambda:None);sampler.identities[(123,1.)]=False
    monkeypatch.setattr(psutil,'Process',lambda pid:SimpleNamespace(create_time=lambda:2.,is_running=lambda:True))
    assert sampler.require_recorded_exits()['settlement']['remaining_identities']==[]


def test_fault_sampler_does_not_claim_empty_sample_as_exit_proof(tmp_path):
    from types import SimpleNamespace
    a=module();sampler=a.EvidenceSampler(tmp_path,tmp_path,SimpleNamespace(process=None),lambda:None)
    with pytest.raises(ValueError,match='No sampled'):sampler.require_recorded_exits()
