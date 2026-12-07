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


# Storage stage: "no launch" comes from constructor terminals, receipts and samples.

def owner_files(folder,owner,*,outcome='registered_without_launch',launched=False,return_code=None,child=None,terminal=True):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/f'constructor-{owner}.json').write_text(json.dumps({'owner_id':owner}))
    if terminal:
        (folder/f'constructor-{owner}-terminal.json').write_text(json.dumps({'outcome':outcome,'launch_attempted':launched,
            'return_code':return_code,'constructor_finished':True,'child':None if child is None else {'name':child}}))


def samples(path,rows):
    path.write_text(''.join(json.dumps({'monotonic':when,'processes':[{'pid':pid,'created_at':created,'server':server}
        for pid,created,server in procs]})+'\n' for when,procs in rows))


def test_no_launch_proof_accepts_a_never_launched_owner_with_its_receipt(tmp_path):
    a=module();operation=tmp_path/'op';owner_files(operation,'1'*32,return_code=0,outcome='child_exited',launched=True,child='gpt2-worker-old')
    (operation/'gpt2-worker-old').mkdir();(operation/'gpt2-worker-old/supervisor.json').write_text('{}')
    before=a.operation_state(operation);assert a.state_settled(before)
    owner_files(operation,'2'*32,child='gpt2-worker-new');(operation/'gpt2-worker-new').mkdir()
    (operation/'gpt2-worker-new/launch.json').write_text('{}')  # written before the last storage check, by design
    (operation/'gpt2-worker-new/supervisor.json').write_text(json.dumps({'return_code':None,'child_exit_confirmed':False,'signal_outcome':None}))
    samples(tmp_path/'s.jsonl',[(1.,[(10,1.,True),(20,.5,False)]),(3.,[(10,1.,True)]),(4.,[(10,1.,True)])])
    proof=a.require_no_launch_after(operation,before,tmp_path/'s.jsonl',2.)
    assert [item['owner_id'] for item in proof['new_owners']]==['2'*32] and proof['new_jobs']==['gpt2-worker-new']
    assert proof['samples_after']==2


def test_no_launch_proof_accepts_a_refusal_before_any_constructor(tmp_path):
    a=module();operation=tmp_path/'op';operation.mkdir()
    before=a.operation_state(operation)
    samples(tmp_path/'s.jsonl',[(1.,[(10,1.,True)]),(3.,[(10,1.,True)])])
    assert a.require_no_launch_after(operation,before,tmp_path/'s.jsonl',2.)['new_owners']==[]


@pytest.mark.parametrize('fault',['launched','unsettled','orphan_job','new_process','no_samples','receipt_child'])
def test_no_launch_proof_refuses_any_sign_of_a_launch(tmp_path,fault):
    a=module();operation=tmp_path/'op';operation.mkdir();before=a.operation_state(operation)
    rows=[(1.,[(10,1.,True)]),(3.,[(10,1.,True)])]
    if fault=='launched':owner_files(operation,'3'*32,outcome='child_exited',launched=True,return_code=0)
    if fault=='unsettled':owner_files(operation,'3'*32,terminal=False)
    if fault=='orphan_job':(operation/'gpt2-worker-x').mkdir()
    if fault=='new_process':rows.append((4.,[(10,1.,True),(30,3.5,False)]))
    if fault=='no_samples':rows=rows[:1]
    if fault=='receipt_child':
        owner_files(operation,'3'*32,child='gpt2-worker-y');(operation/'gpt2-worker-y').mkdir()
        (operation/'gpt2-worker-y/supervisor.json').write_text(json.dumps({'return_code':0,'child_exit_confirmed':True,'signal_outcome':None}))
    samples(tmp_path/'s.jsonl',rows)
    with pytest.raises(ValueError):a.require_no_launch_after(operation,before,tmp_path/'s.jsonl',2.)


def test_quiet_pause_waits_until_owners_settle_and_nothing_changes(tmp_path,monkeypatch):
    from types import SimpleNamespace
    a=module();data=tmp_path/'data';operation=data/'gpt2-work'/'op';operation.mkdir(parents=True)
    owner_files(operation,'4'*32,terminal=False)
    (tmp_path/'case').mkdir();journal=a.Journal(tmp_path/'case',{},lambda:None)
    polls=[0]
    def run(run_id):
        polls[0]+=1
        if polls[0]==3:owner_files(operation,'4'*32)  # the in-flight segment settles
        return {'id':'a'*12,'status':'paused','checkpoints':[0]}
    work=SimpleNamespace(data=data,journal=journal,run=run,check_run=lambda *args:None,prefix=lambda run:{'0':{}})
    monkeypatch.setattr(a,'closed_attempt',lambda *args:{'jobs':[]})
    run_value,prefix,attempt,state=a._quiet_pause(work,{'run_id':'a'*12},'op',quiet=.3,timeout=5)
    assert polls[0]>=5 and state=={'owners':{'4'*32:True},'jobs':{}}
    assert journal.latest('paused-quiet')['operation_state']==state


def test_quiet_pause_refuses_a_run_that_left_the_pause(tmp_path):
    from types import SimpleNamespace
    a=module();data=tmp_path/'data';(data/'gpt2-work'/'op').mkdir(parents=True)
    work=SimpleNamespace(data=data,journal=None,run=lambda run_id:{'status':'running','checkpoints':[0]},check_run=lambda *args:None)
    with pytest.raises(ValueError):a._quiet_pause(work,{'run_id':'a'*12},'op',quiet=.1,timeout=2)


def resource_work(tmp_path,monkeypatch,*,error_code='gpt2_storage_stopped',launched=False):
    from types import SimpleNamespace
    a=module();data=tmp_path/'data';operation=data/'gpt2-work'/'op';job=operation/'gpt2-worker-old';(job/'output').mkdir(parents=True)
    case=tmp_path/'case';case.mkdir();journal=a.Journal(case,{},lambda:None)
    binding={'run_id':'a'*12,'lineage_revision':'b'*64};prefix={'0':{'revision':'c'}}
    journal.append('fault-run',binding);journal.append('deadline-observed',{'prefix':prefix})
    state=a.operation_state(operation)
    monkeypatch.setattr(a,'_settled_pause',lambda *args:None)
    monkeypatch.setattr(a,'_quiet_pause',lambda *args:({'id':'a'*12},prefix,{'jobs':[{'job':'gpt2-work/op/gpt2-worker-old'}]},state))
    sampler=SimpleNamespace(path=tmp_path/'s.jsonl')
    def call(method,path,body=None):
        if path.endswith('/resume'):
            pads=list((job/'output').glob('acceptance-resource-pad-*'))
            assert len(pads)==1 and pads[0].stat().st_size==1024**3+1
            if launched:owner_files(operation,'5'*32,outcome='child_exited',launched=True,return_code=0)
            import time
            samples(sampler.path,[(time.monotonic()-100,[(1,1.,True)]),(time.monotonic()+1,[(1,1.,True)])])
        if path=='/api/system':return {'activity':{'busy':False}}
    terminal={'status':'failed','error':{'code':error_code,'message':'m','hint':'h'}}
    monkeypatch.setattr(a,'_terminal',lambda work,binding,before:(terminal,before))
    work=SimpleNamespace(journal=journal,data=data,sampler=sampler,check=lambda:None,api=SimpleNamespace(call=call),
        run=lambda run_id:{'status':'failed'},continue_run=lambda binding,stage:'op')
    return a,work,job


def test_resource_stage_records_no_launch_from_terminals_receipts_and_samples(tmp_path,monkeypatch):
    a,work,job=resource_work(tmp_path,monkeypatch)
    a.resource_case(work)
    observed=work.journal.latest('resource-observed')
    assert observed['error']['code']=='gpt2_storage_stopped' and observed['no_launch']['new_owners']==[]
    assert work.journal.latest('pad-removed') and not list((job/'output').iterdir())


@pytest.mark.parametrize('fault',['launched','other_error'])
def test_resource_stage_fails_on_a_launch_or_a_different_cause(tmp_path,monkeypatch,fault):
    a,work,job=resource_work(tmp_path,monkeypatch,launched=fault=='launched',
                             error_code='gpt2_training_failed' if fault=='other_error' else 'gpt2_storage_stopped')
    with pytest.raises(ValueError):a.resource_case(work)
    assert work.journal.latest('resource-observed') is None


def test_corrupt_stage_accepts_the_resource_record_the_runner_now_writes(tmp_path,monkeypatch):
    a,work,job=resource_work(tmp_path,monkeypatch)
    a.resource_case(work)
    from types import SimpleNamespace
    class Entered(RuntimeError):pass
    def run(run_id):raise Entered
    with pytest.raises(Entered):a.corrupt_case(SimpleNamespace(journal=work.journal,run=run))


def test_forced_stage_helpers_see_a_killed_group_as_gone(tmp_path):
    import os,signal,subprocess,sys,psutil
    a=module()
    child=subprocess.Popen([sys.executable,'-c','import subprocess,sys,time;subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"]);time.sleep(30)'],start_new_session=True)
    try:
        import time
        deadline=time.monotonic()+5
        while not psutil.Process(child.pid).children() and time.monotonic()<deadline:time.sleep(.02)
        created=psutil.Process(child.pid).create_time();grand=psutil.Process(child.pid).children()[0]
        grand_identity=(grand.pid,grand.create_time())
        assert a.identity_alive(child.pid,created) and not a.group_gone(child.pid)
        os.killpg(child.pid,signal.SIGKILL);child.wait(5)
        deadline=time.monotonic()+5
        while a.identity_alive(*grand_identity) and time.monotonic()<deadline:time.sleep(.02)
        assert not a.identity_alive(child.pid,created) and not a.identity_alive(*grand_identity) and a.group_gone(child.pid)
    finally:
        if child.poll() is None:child.kill();child.wait()


def test_forced_stage_is_a_fresh_stage_and_needs_a_preparation(tmp_path):
    a=module();journal=a.Journal(tmp_path,{},lambda:None)
    a.require_fresh_stage(journal,'forced')
    journal.append('forced-start-intent',{'operation_id':'x'})
    with pytest.raises(ValueError):a.require_fresh_stage(journal,'forced')
    with pytest.raises(SystemExit):a.main(['forced','--execute','--workspace',str(tmp_path),'--installation',str(tmp_path),
        '--python','/python','--case','c','--control-run','a'*12])


def forced_work(tmp_path,monkeypatch,*,kill=True,return_code=-9):
    import os,signal,subprocess,sys,time
    from types import SimpleNamespace
    a=module();data=tmp_path/'data';operation=data/'gpt2-work'/'00000000-0000-4000-8000-000000000001'
    job=operation/'gpt2-worker-live';(job/'output').mkdir(parents=True)
    case=tmp_path/'case';case.mkdir();journal=a.Journal(case,{},lambda:None)
    identity={'run_id':'b'*12,'lineage_revision':'c'*64,'goal':40,'preparation_revision':'d'*64}
    config={'steps':40,'seed':42,'learning_rate':.005,'gpt2_product':{'identity':identity,'start_operation_id':operation.name}}
    run={'id':'b'*12,'kind':'gpt2_lora','status':'running','config':config}
    control={**run,'id':'e'*12,'status':'finished','step':40,'total_steps':40,'checkpoints':list(range(41)),
             'config':{**config,'gpt2_product':{**config['gpt2_product'],'identity':{**identity,'run_id':'e'*12}}}}
    child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)
    import psutil
    handle=psutil.Process(child.pid)
    monkeypatch.setattr(a,'_live_segment_child',lambda work,run_id,op,step:(handle,job))
    monkeypatch.setattr(a,'FORCED_CHILD_AGE',0.)
    monkeypatch.setattr(a,'probe_native_lock',lambda path:{'acquired_nonblocking':True})
    state={'status':'running'}
    def terminal(work,binding,before):
        pads=list((job/'output').glob('acceptance-resource-pad-*'))
        assert len(pads)==1
        if kill:os.killpg(child.pid,signal.SIGKILL);child.wait(5)
        (job/'supervisor.json').write_text(json.dumps({'signal_outcome':'delivered','return_code':return_code,'child_exit_confirmed':True,
            'stop_reason':'ValueError','stage_observations':[{'command':'probe'},{'command':'inspect'}]}))
        owner_files(operation,'6'*32,outcome='child_exited',launched=True,return_code=return_code,child=job.name)
        state['status']='failed'
        return {'id':'b'*12,'status':'failed','config':config},before
    monkeypatch.setattr(a,'_terminal',terminal)
    def call(method,path,body=None):
        if method=='POST' and path.endswith('/runs'):
            assert journal.latest('forced-start-intent')==body
            return run
        if path=='/api/system':return {'activity':{'busy':False}}
    def get(run_id):
        return control if run_id=='e'*12 else {**run,'status':state['status']}
    work=SimpleNamespace(journal=journal,data=data,check=lambda:None,api=SimpleNamespace(call=call),run=get,check_run=lambda *args:None,
        prefix=lambda run:{'0':{'revision':'r'}},args=SimpleNamespace(control_run='e'*12,preparation_id='p'))
    return a,work,job,child


def test_forced_stage_records_a_delivered_sigkill_with_the_server_up(tmp_path,monkeypatch):
    a,work,job,child=forced_work(tmp_path,monkeypatch)
    try:
        a.forced_case(work)
        observed=work.journal.latest('forced-observed')
        assert observed['interrupted_command']=='restore' and observed['process_group_gone'] is True
        assert observed['supervisor']['signal_outcome']=='delivered' and work.journal.latest('forced-pad-removed')
        assert not list((job/'output').iterdir())
    finally:
        if child.poll() is None:child.kill();child.wait()


@pytest.mark.parametrize('fault',['alive','graceful'])
def test_forced_stage_refuses_a_live_child_or_a_graceful_exit(tmp_path,monkeypatch,fault):
    a,work,job,child=forced_work(tmp_path,monkeypatch,kill=fault!='alive',return_code=0 if fault=='graceful' else -9)
    try:
        with pytest.raises(ValueError):a.forced_case(work)
        assert work.journal.latest('forced-observed') is None
    finally:
        if child.poll() is None:child.kill();child.wait()


def test_live_segment_child_finds_only_the_live_worker_of_the_named_segment(tmp_path):
    """Exercised against real processes: harmless sleeping children of this test, whose command
    lines name their job folder and gpt2_product/worker.py as the guarded worker's does."""
    import os,subprocess,time
    from types import SimpleNamespace
    a=module();operation='op';work=SimpleNamespace(data=tmp_path,server=SimpleNamespace(process=SimpleNamespace(pid=os.getpid())))
    def job(name,*,restore_step,run_id='run_a',mode='train',settled=False):
        folder=tmp_path/'gpt2-work'/operation/name;folder.mkdir(parents=True)
        (folder/'launch.json').write_text(json.dumps({'operation':{'mode':mode,'restore_step':restore_step,'training':{'run_id':run_id}}}))
        if settled:(folder/'supervisor.json').write_text('{}')
        return folder
    jobs=[job('gpt2-worker-settled',restore_step=1,settled=True),job('gpt2-worker-other-step',restore_step=2),
          job('gpt2-worker-other-run',restore_step=1,run_id='run_b'),job('gpt2-worker-compare',restore_step=1,mode='compare'),
          job('gpt2-worker-live',restore_step=1)]
    # The live job's command line spells its parent differently (as /tmp is /private/tmp):
    # it must still be found, by the job folder's name.
    spelled=[str(folder) for folder in jobs[:-1]]+['/elsewhere/spelling/'+jobs[-1].name]
    children=[subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)',path,'gpt2_product/worker.py'])
              for path in spelled]
    try:
        time.sleep(.2)
        child,found=a._live_segment_child(work,'run_a',operation,1)
        assert found==jobs[-1] and child.pid==children[-1].pid
        assert a._live_segment_child(work,'run_a',operation,3)==(None,None)
        children[-1].kill();children[-1].wait()
        assert a._live_segment_child(work,'run_a',operation,1)==(None,None)
    finally:
        for process in children:
            process.kill();process.wait()


def test_the_deadline_stage_expects_the_reason_and_the_kept_step_the_screen_shows():
    a=module();prefix={'0':{},'1':{},'2':{},'3':{},'4':{},'5':{}}
    budget={'session_id':'a'*32,'started_monotonic':100.,'deadline_monotonic':1000.}
    assert a.expected_deadline_error(prefix,budget)=={'code':'gpt2_deadline',
        'message':'Stopped: this attempt reached its 15-minute time limit. Saved states up to step 5 are kept.',
        'hint':'Continue starts a new attempt with a new time limit.'}
    with pytest.raises(ValueError):a.expected_deadline_error({},budget)
    with pytest.raises(ValueError):a.expected_deadline_error(prefix,{**budget,'deadline_monotonic':100.})



def deadline_work(tmp_path,monkeypatch):
    """A deadline stage whose settled pause snapshots one step fewer than the quiet pause."""
    from types import SimpleNamespace
    import time
    a=module();case=tmp_path/'case';case.mkdir();journal=a.Journal(case,{},lambda:None)
    identity={'run_id':'b'*12,'lineage_revision':'c'*64,'goal':40,'preparation_revision':'d'*64}
    config={'steps':40,'seed':42,'learning_rate':.005,'gpt2_product':{'identity':identity,'start_operation_id':'op'}}
    run={'id':'b'*12,'kind':'gpt2_lora','status':'running','config':config}
    control={**run,'id':'e'*12,'status':'finished','step':40,'total_steps':40,'checkpoints':list(range(41)),
             'config':{**config,'gpt2_product':{**config['gpt2_product'],'identity':{**identity,'run_id':'e'*12}}}}
    early={'0':{'revision':'r0'}};quiet={'0':{'revision':'r0'},'1':{'revision':'r1'}}
    ended=float(int(time.monotonic())-1);budget={'session_id':'a'*32,'started_monotonic':ended-900.,'deadline_monotonic':ended}
    calls=[]
    monkeypatch.setattr(a,'_settled_pause',lambda *args:(calls.append('settled'),(run,early,{'budget':budget}))[1])
    monkeypatch.setattr(a,'_quiet_pause',lambda *args:(calls.append('quiet'),(run,quiet,{'budget':budget},{}))[1])
    def terminal(work,binding,before):
        calls.append(('terminal',before))
        return {**run,'status':'failed','error':a.expected_deadline_error(quiet,budget)},quiet
    monkeypatch.setattr(a,'_terminal',terminal)
    work=SimpleNamespace(journal=journal,check=lambda:None,run=lambda run_id:control if run_id=='e'*12 else run,
        api=SimpleNamespace(call=lambda method,path,body=None:run),args=SimpleNamespace(control_run='e'*12,preparation_id='p'))
    return a,work,calls,quiet


def test_deadline_stage_snapshots_after_the_pause_is_quiet(tmp_path,monkeypatch):
    a,work,calls,quiet=deadline_work(tmp_path,monkeypatch)
    a.deadline_case(work)
    assert calls[:2]==['settled','quiet'] and calls[2]==('terminal',quiet)
    assert work.journal.latest('deadline-wait')['prefix']==quiet
    assert work.journal.latest('deadline-observed')['prefix']==quiet


def finish_work(tmp_path,monkeypatch,outcomes):
    """A finish stage whose Continues end with the given (status, code, committed) outcomes."""
    from functools import partial
    from types import SimpleNamespace
    a=module();case=tmp_path/'case';case.mkdir();journal=a.Journal(case,{},lambda:None)
    binding={'run_id':'b'*12,'lineage_revision':'c'*64}
    journal.append('fault-run',binding);journal.append('deadline-observed',{'prefix':{'0':{'revision':'r0'}}})
    journal.append('resource-observed',{});journal.append('corrupt-restored',{'original':{}})
    journal.append('publication-recovered',{'index_restored_exactly':True})
    posted=[];seen=[]
    def call(method,path,body=None):
        intents=[r['value'] for r in journal.records if r['event']=='finish-continue-intent']
        assert intents[-1]['request']==body, 'each request is durable before it is sent'
        posted.append(body)
    remaining=list(outcomes)
    def terminal(work,binding,before):
        seen.append(before);status,code,committed=remaining.pop(0)
        after={str(step):{'revision':'r'+str(step)} for step in range(committed)}
        run={'id':'b'*12,'status':status,'step':committed-1,'total_steps':40,'checkpoints':list(range(committed)),
             'error':None if code is None else {'code':code,'message':'m','hint':'h'}}
        return run,after
    monkeypatch.setattr(a,'_terminal',terminal)
    monkeypatch.setattr(a.base,'named_tensors',lambda path:{'t':path.name})
    monkeypatch.setattr(a.base,'checkpoint_parts',lambda path:({'__metadata__':{}},b''))
    monkeypatch.setattr(a.base,'comparable_metadata',lambda metadata:{})
    control={'id':'e'*12,'status':'finished','step':40,'total_steps':40,'checkpoints':list(range(41))}
    work=SimpleNamespace(journal=journal,data=tmp_path,api=SimpleNamespace(call=call),run=lambda run_id:control,
        args=SimpleNamespace(control_run='e'*12))
    work.continue_run=partial(a.Workspace.continue_run,work)
    return a,work,posted,seen


def test_finish_continues_again_after_a_memory_stop_or_deadline_that_made_progress(tmp_path,monkeypatch):
    a,work,posted,seen=finish_work(tmp_path,monkeypatch,[('failed','gpt2_memory_stopped',22),('failed','gpt2_deadline',35),('finished',None,41)])
    a.finish_case(work)
    assert len(posted)==3 and len({body['operation_id'] for body in posted})==3
    assert [len(before) for before in seen]==[1,22,35]
    outcomes=[r['value'] for r in work.journal.records if r['event']=='finish-continue-outcome']
    assert [o['retryable'] for o in outcomes]==[True,True,False] and outcomes[-1]['status']=='finished'
    assert work.journal.latest('goal40-observed')['operations']==[body['operation_id'] for body in posted]


@pytest.mark.parametrize('outcomes',[
    [('failed','gpt2_memory_stopped',1)],                     # no progress
    [('failed','gpt2_storage_stopped',20)],                   # another cause
    [('stopped',None,20)],                                    # not a failure
    [('failed','gpt2_deadline',10),('failed','gpt2_deadline',20),('failed','gpt2_deadline',30)],  # bound reached
])
def test_finish_refuses_another_continue_without_progress_for_another_cause_or_past_the_bound(tmp_path,monkeypatch,outcomes):
    a,work,posted,seen=finish_work(tmp_path,monkeypatch,outcomes)
    with pytest.raises(ValueError):a.finish_case(work)
    assert len(posted)==len(outcomes)<=a.FINISH_CONTINUES and work.journal.latest('goal40-observed') is None


def test_a_further_continue_needs_the_previous_outcome_recorded_as_retryable(tmp_path):
    from types import SimpleNamespace
    a=module();journal=a.Journal(tmp_path,{},lambda:None);posted=[]
    work=SimpleNamespace(journal=journal,api=SimpleNamespace(call=lambda method,path,body:posted.append(body)))
    binding={'run_id':'a'*12,'lineage_revision':'b'*64}
    with pytest.raises(ValueError):a.Workspace.continue_run(work,binding,stage='finish',again=True)
    first=a.Workspace.continue_run(work,binding,stage='finish')
    with pytest.raises(ValueError):a.Workspace.continue_run(work,binding,stage='finish',again=True)
    journal.append('finish-continue-outcome',{'operation_id':first,'retryable':False})
    with pytest.raises(ValueError):a.Workspace.continue_run(work,binding,stage='finish',again=True)
    journal.append('finish-continue-outcome',{'operation_id':'another','retryable':True})
    with pytest.raises(ValueError):a.Workspace.continue_run(work,binding,stage='finish',again=True)
    journal.append('finish-continue-outcome',{'operation_id':first,'retryable':True})
    second=a.Workspace.continue_run(work,binding,stage='finish',again=True)
    assert second!=first and len(posted)==2
    with pytest.raises(ValueError):a.Workspace.continue_run(work,binding,stage='resource',again=True)
    with pytest.raises(ValueError):a.Workspace.continue_run(work,binding,stage='finish',again=True)
