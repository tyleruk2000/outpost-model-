"""Publication faults with authored containers; no native/model execution.

The checkpoint parser and concrete lease/settlement are real parent components.
Only process polling in the fixture is a structural stand-in for an exited child.
"""
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import struct
import threading
from types import SimpleNamespace
from uuid import uuid4
import pytest


def api():return importlib.import_module('modellab.fine_tuning.gpt2_publication')


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def identity(goal=3):
    from test_gpt2_checkpoint import identity as sample
    from modellab.fine_tuning import gpt2_checkpoint as cp
    result=sample();policy,revision=cp.installed_policy()
    result.update(goal=goal,policy_revision=revision,runtime_revision=cp.digest(policy['runtime']))
    return result


@pytest.fixture
def env(tmp_path):
    from modellab.training.gpt2_ownership import Gpt2RunLease
    value=identity();root=tmp_path/'runs';directory=root/value['run_id'];(directory/'gpt2').mkdir(parents=True)
    run=SimpleNamespace(id=value['run_id'],kind='gpt2_lora')
    store=SimpleNamespace(root=root,require_local=lambda _:None)
    config={'id':run.id,'kind':'gpt2_lora','config':{'steps':value['goal'],'gpt2_product':{
        'version':1,'identity':value,'effective_private':False,'start_operation_id':str(uuid4())}}}
    run.config=json.loads(canonical(config['config']))
    (directory/'config.json').write_bytes(canonical(config))
    token=object();worker=SimpleNamespace(_changed=threading.Condition(threading.RLock()),_starting=run.id,
        _starting_token=token,_run_id=None,_closing=False,_gpt2_lease=None,
        data_dir=tmp_path,store=store)
    lease=Gpt2RunLease.claim(worker,run.id,token)
    with ExitStack() as held:
        from modellab.fine_tuning.gpt2_attempt_storage import AttemptStorage
        work=tmp_path/'gpt2-work'/str(uuid4());work.mkdir(parents=True)
        lease.execution=object();lease.bind_operation(lease.execution,dict(run_id=run.id,phase='queued',operation_id=work.name))
        lease.attempt_storage=held.enter_context(AttemptStorage(lease,work,directory/'gpt2'))
        yield SimpleNamespace(root=tmp_path,directory=directory,store=store,run=run,identity=value,
                              config=config,lease=lease,worker=worker,held=held)


def staged(env,step=0,operation_id=None):
    from modellab.fine_tuning import gpt2_checkpoint as cp
    operation_id=operation_id or str(uuid4());job=env.lease.attempt_storage.operation.path/operation_id;job.mkdir();(job/'output').mkdir()
    numerical='5'*64
    manifest=dict(base=env.identity['base_digest'],preparation=numerical,runtime=cp.frozen_runtime(),recipe=cp.RECIPE_JSON,
                  execution=cp.EXECUTION,seed=env.identity['seed'],learning_rate=env.identity['learning_rate'],step=step,samples_seen=step*4)
    header={'__metadata__':{'manifest':canonical(manifest).decode(),
        'product':canonical({'version':1,'identity':env.identity,'numerical_preparation_revision':numerical}).decode()}}
    tensors={f'adapter/{n}':(shape,'F32',4) for n,shape in cp.adapter_shapes({'n_layer':1,'n_embd':8}).items()}
    tensors.update({'rng/cpu':((5056,),'U8',1),'rng/sampler':((5056,),'U8',1)})
    if step:
        for name,shape in cp.adapter_shapes({'n_layer':1,'n_embd':8}).items():
            tensors.update({f'optim/{name}/step':((),'F32',4),f'optim/{name}/exp_avg':(shape,'F32',4),f'optim/{name}/exp_avg_sq':(shape,'F32',4)})
    cursor=0;payload=[]
    import math
    for name,(shape,dtype,width) in tensors.items():
        length=math.prod(shape)*width
        header[name]={'shape':list(shape),'dtype':dtype,'data_offsets':[cursor,cursor+length]};cursor+=length
        payload.append(struct.pack('<f',step) if name.endswith('/step') else b'\0'*length)
    raw=canonical(header);data=struct.pack('<Q',len(raw))+raw+b''.join(payload)
    path=job/'output'/f'step-{step}.safetensors';path.write_bytes(data)
    saved=dict(name=path.name,length=len(data),sha256=hashlib.sha256(data).hexdigest(),step=step,
        base_digest=env.identity['base_digest'],product_preparation_revision=env.identity['product_preparation_revision'],
        numerical_preparation_revision=numerical,available=False)
    source=env.held.enter_context(cp.CheckpointFile(path))
    checked=cp.inspect_staged_checkpoint(source,saved,env.identity,shape={'n_layer':1,'n_embd':8})
    budget=dict(session_id='d'*32,started_monotonic=1.,deadline_monotonic=901.)
    terminal=dict(child_exit_confirmed=True,return_code=0,stop_reason=None,source_revision=env.identity['source_revision'],
                  profile_revision='e'*64,session_budget=budget)
    (job/'supervisor.json').write_bytes(canonical(terminal))
    process=SimpleNamespace(poll=lambda:0,pid=123)
    owner=SimpleNamespace(job=job,process=process,stop_reason=None,source_revision=env.identity['source_revision'],
        profile_revision='e'*64,creation_time=1.,operation={'training':env.identity},
        session_budget=SimpleNamespace(as_dict=lambda:budget),lock_fd=None,
        probe={'guard':{'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}})
    env.lease.register_owner(owner,lambda:True)
    settlement=env.lease.settle_segment(owner,operation_id,env.identity)
    return dict(operation_id=operation_id,source_file=checked,saved_receipt=saved,exit_receipt=settlement,identity=env.identity,check_stop=lambda:None)


def test_zero_publication_exact_open_and_identical_retry(env):
    m=api();args=staged(env)
    result=m.publish_checkpoint(env.store,env.run,**args)
    body=asdict(result);revision=body.pop('revision')
    assert hashlib.sha256(canonical(body)).hexdigest()==revision
    assert m.committed_steps(env.store,env.run)==(result,)
    assert not m.pending_publication(env.store,env.run)
    assert m.publish_checkpoint(env.store,env.run,**args)==result
    with m.open_checkpoint(env.store,env.run,0,result.revision,identity=env.identity) as opened:
        assert opened.record==result
        with opened.open() as stream:assert hashlib.sha256(stream.read()).hexdigest()==result.sha256
        opened.recheck()
    with pytest.raises(ValueError):opened.recheck()


@pytest.mark.parametrize('change',['dict_exit','revoked','live','watchdog','source','identity','gap','extra_receipt'])
def test_unconfirmed_or_mismatched_inputs_never_begin(env,change):
    m=api();args=staged(env,1 if change=='gap' else 0)
    if change=='dict_exit':args['exit_receipt']={'child_exit_confirmed':True,'return_code':0}
    elif change=='revoked':env.lease.revoke()
    elif change=='live':args['exit_receipt'].owner.process.poll=lambda:None
    elif change=='watchdog':args['exit_receipt'].owner._watchdog_thread=SimpleNamespace(is_alive=lambda:True)
    elif change=='source':args['source_file'].source.path.write_bytes(b'changed')
    elif change=='identity':args['identity']={**env.identity,'goal':2}
    elif change=='extra_receipt':args['saved_receipt']={**args['saved_receipt'],'extra':True}
    with pytest.raises((ValueError,RuntimeError,OSError)):m.publish_checkpoint(env.store,env.run,**args)
    assert m.committed_steps(env.store,env.run)==()
    assert not (env.directory/'gpt2'/'checkpoints'/'step_0').exists()


def test_complete_journal_recovers_only_exact_unindexed_state(env,monkeypatch):
    m=api();args=staged(env);original=m._write_index
    def fail_commit(folder,value,*a,**k):
        if value['committed']:raise OSError('injected index failure')
        return original(folder,value,*a,**k)
    monkeypatch.setattr(m,'_write_index',fail_commit)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    assert m.pending_publication(env.store,env.run)
    assert m.committed_steps(env.store,env.run)==()
    monkeypatch.setattr(m,'_write_index',original)
    recovered=m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)
    assert recovered.step==0 and m.committed_steps(env.store,env.run)==(recovered,)
    assert m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)==recovered


def test_failed_completion_is_unavailable_and_never_overwritten(env,monkeypatch):
    m=api();args=staged(env);original=m._exclusive_record
    def fail(folder,name,value):
        if name=='.complete.json':raise OSError('injected completion failure')
        return original(folder,name,value)
    monkeypatch.setattr(m,'_exclusive_record',fail)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    assert m.pending_publication(env.store,env.run)
    with pytest.raises(ValueError):m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)
    monkeypatch.setattr(m,'_exclusive_record',original)
    with pytest.raises(ValueError):m.publish_checkpoint(env.store,env.run,**args)
    assert m.committed_steps(env.store,env.run)==()


def test_missing_latest_committed_file_never_falls_back(env):
    m=api();zero=m.publish_checkpoint(env.store,env.run,**staged(env));one=m.publish_checkpoint(env.store,env.run,**staged(env,1))
    path=env.directory/'gpt2'/'checkpoints'/'step_1'/'step-1.safetensors';path.unlink()
    with pytest.raises((ValueError,OSError)):m.committed_steps(env.store,env.run)
    with pytest.raises((ValueError,OSError)):m.open_checkpoint(env.store,env.run,1,one.revision,identity=env.identity)
    assert json.loads((env.directory/'gpt2'/'checkpoints'/'index.json').read_bytes())['committed'][-1]['step']==1


def test_normal_runstore_formatted_config_is_accepted(env):
    # RunStore writes indented JSON (safefs.write_json_atomic), not publication canonical JSON.
    (env.directory/'config.json').write_text(json.dumps(env.config,indent=2))
    m=api();saved=m.publish_checkpoint(env.store,env.run,**staged(env))
    assert m.committed_steps(env.store,env.run)==(saved,)


def test_changed_privacy_config_refuses_even_with_same_native_identity(env):
    m=api();args=staged(env)
    env.config['config']['gpt2_product']['effective_private']=True
    (env.directory/'config.json').write_bytes(canonical(env.config))
    with pytest.raises(ValueError):m.publish_checkpoint(env.store,env.run,**args)
    assert not (env.directory/'gpt2'/'checkpoints').exists()


def test_cannot_append_after_prior_committed_bytes_disappear(env):
    m=api();m.publish_checkpoint(env.store,env.run,**staged(env))
    (env.directory/'gpt2'/'checkpoints'/'step_0'/'step-0.safetensors').unlink()
    with pytest.raises((ValueError,OSError)):m.publish_checkpoint(env.store,env.run,**staged(env,1))
    assert not (env.directory/'gpt2'/'checkpoints'/'step_1').exists()


def test_all_41_states_remain_exact_and_goal_cannot_extend(env):
    m=api();env.identity['goal']=40;env.config['config']['steps']=40
    env.run.config=json.loads(canonical(env.config['config']))
    (env.directory/'config.json').write_bytes(canonical(env.config))
    saved=[m.publish_checkpoint(env.store,env.run,**staged(env,i)) for i in range(41)]
    assert m.committed_steps(env.store,env.run)==tuple(saved)
    assert [r.step for r in saved]==list(range(41))
    with pytest.raises(ValueError):staged(env,41)


@pytest.mark.parametrize('point',['before_copy','after_link','source_mutation','directory_swap','preexisting_target','fsync'])
def test_faults_leave_no_visible_state_and_never_reuse_pending_step(env,monkeypatch,point):
    m=api();args=staged(env);stopped=[False]
    original_copy=m._copy;original_link=m.os.link
    def stop():
        if stopped[0]:raise InterruptedError('cancel publication')
    args['check_stop']=stop
    if point=='before_copy':
        def fail(*a,**k):raise InterruptedError('cancel before copy')
        monkeypatch.setattr(m,'_copy',fail)
    elif point=='after_link':
        def link(*a,**k):
            value=original_link(*a,**k);stopped[0]=True;return value
        monkeypatch.setattr(m.os,'link',link)
    elif point in {'source_mutation','preexisting_target'}:
        def change(source,folder,name,*a,**k):
            if point=='source_mutation':source.source.path.write_bytes(source.source.path.read_bytes()[:-1]+b'x')
            else:
                with folder.open(name,'xb') as stream:stream.write(b'keep')
            return original_copy(source,folder,name,*a,**k)
        monkeypatch.setattr(m,'_copy',change)
    elif point=='directory_swap':
        def change(source,folder,name,*a,**k):
            folder.path.rename(folder.path.with_name('moved-step'));folder.path.mkdir()
            return original_copy(source,folder,name,*a,**k)
        monkeypatch.setattr(m,'_copy',change)
    else:
        def fail(folder,name,value):
            if name=='.complete.json':raise OSError('completion fsync failed')
            return original_record(folder,name,value)
        original_record=m._exclusive_record;monkeypatch.setattr(m,'_exclusive_record',fail)
    with pytest.raises((ValueError,RuntimeError,OSError)):m.publish_checkpoint(env.store,env.run,**args)
    index=json.loads((env.directory/'gpt2'/'checkpoints'/'index.json').read_bytes())
    assert index['committed']==[] and index['pending'] is not None
    assert m.pending_publication(env.store,env.run)
    with pytest.raises((ValueError,OSError)):m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)


@pytest.mark.parametrize('change',['checkpoint','evidence','begin','same_bytes_config'])
def test_recovery_refuses_changed_completed_evidence(env,monkeypatch,change):
    m=api();args=staged(env);original=m._write_index
    def fail(folder,value,*a,**k):
        if value['committed']:raise OSError('index commit interrupted')
        return original(folder,value,*a,**k)
    monkeypatch.setattr(m,'_write_index',fail)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    monkeypatch.setattr(m,'_write_index',original)
    step=env.directory/'gpt2'/'checkpoints'/'step_0'
    if change=='checkpoint':
        path=step/'step-0.safetensors';path.write_bytes(path.read_bytes()[:-1]+b'x')
    elif change=='same_bytes_config':
        path=env.directory/'config.json';raw=path.read_bytes();path.unlink();path.write_bytes(raw)
    else:
        path=step/('.complete.json' if change=='evidence' else '.operation.json');value=json.loads(path.read_bytes())
        if change=='evidence':value['exit']['return_code']=True
        else:value['directory'][0]=float(value['directory'][0])
        path.write_bytes(canonical(value))
    with pytest.raises((ValueError,OSError)):m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)
    assert json.loads((step.parent/'index.json').read_bytes())['committed']==[]


def test_parent_publisher_imports_no_optional_packages():
    import subprocess,sys
    code='''
import sys,importlib.abc
sys.path.insert(0,sys.argv[1])
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'torch','numpy','transformers','tokenizers','peft','safetensors','pyarrow'}:raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
from modellab.fine_tuning import gpt2_publication
'''
    result=subprocess.run([sys.executable,'-I','-c',code,str(Path(__file__).resolve().parents[1])],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_failed_open_releases_checked_descriptor_and_success_exposes_owned_path(env,monkeypatch):
    from modellab.fine_tuning import gpt2_checkpoint as cp
    m=api();saved=m.publish_checkpoint(env.store,env.run,**staged(env))
    path=env.directory/'gpt2'/'checkpoints'/'step_0'/'step-0.safetensors'
    with m.open_checkpoint(env.store,env.run,0,saved.revision,identity=env.identity) as opened:
        assert opened.path==path
    closed=[];original=cp.CheckpointFile.close
    def close(value):
        if value.path==path and value.fd is not None:closed.append(value.fd)
        return original(value)
    monkeypatch.setattr(cp.CheckpointFile,'close',close)
    path.write_bytes(path.read_bytes()[:-1]+b'x')
    with pytest.raises(ValueError):m.open_checkpoint(env.store,env.run,0,saved.revision,identity=env.identity)
    assert len(closed)==1


@pytest.mark.parametrize('target',['checkpoint_link','directory_link','orphan_step'])
def test_existing_links_and_orphan_steps_are_never_adopted(env,target):
    m=api();args=staged(env);outside=env.root/'outside';outside.mkdir();keep=outside/'keep';keep.write_bytes(b'untouched')
    if target=='checkpoint_link':
        path=args['source_file'].source.path;other=outside/'alias';other.hardlink_to(path)
    elif target=='directory_link':(env.directory/'gpt2'/'checkpoints').symlink_to(outside,target_is_directory=True)
    else:(env.directory/'gpt2'/'checkpoints'/'step_0').mkdir(parents=True)
    with pytest.raises((ValueError,OSError)):m.publish_checkpoint(env.store,env.run,**args)
    assert keep.read_bytes()==b'untouched'
    assert not (outside/'index.json').exists()


@pytest.mark.parametrize('target',['config','index','complete'])
def test_growth_after_parent_metadata_stat_is_bounded(env,monkeypatch,target):
    from contextlib import contextmanager
    m=api();saved=m.publish_checkpoint(env.store,env.run,**staged(env))
    path=(env.directory/'config.json' if target=='config' else env.directory/'gpt2'/'checkpoints'/'index.json' if target=='index'
          else env.directory/'gpt2'/'checkpoints'/'step_0'/'.complete.json')
    limit=65536 if target=='complete' else path.stat().st_size
    if target=='config':monkeypatch.setattr(m,'MAX_CONFIG',limit)
    elif target=='index':monkeypatch.setattr(m,'MAX_INDEX',limit)
    original=m.CompletedFile.open;requests=[];grown=[False]
    class Observed:
        def __init__(self,stream):self.stream=stream
        def read(self,size=-1):requests.append(size);return self.stream.read(size)
        def __getattr__(self,name):return getattr(self.stream,name)
    @contextmanager
    def open_file(pin):
        with original(pin) as stream:
            if pin.directory/pin.name==path and not grown[0]:
                grown[0]=True
                with path.open('ab') as output:output.write(b' '*(limit-path.stat().st_size+128))
                yield Observed(stream)
            else:yield stream
    monkeypatch.setattr(m.CompletedFile,'open',open_file)
    with pytest.raises(ValueError,match='byte bound'):m.open_checkpoint(env.store,env.run,0,saved.revision,identity=env.identity)
    assert grown[0] and requests==[limit+1]


def test_reader_pins_index_replacement_and_caller_revocation(env):
    m=api();saved=m.publish_checkpoint(env.store,env.run,**staged(env));revoked=[False]
    def check():
        if revoked[0]:raise PermissionError('current permission revoked')
    with m.open_checkpoint(env.store,env.run,0,saved.revision,identity=env.identity,check_stop=check) as exact:
        revoked[0]=True
        with pytest.raises(PermissionError):exact.recheck()
        revoked[0]=False
        path=env.directory/'gpt2'/'checkpoints'/'index.json';raw=path.read_bytes();path.unlink();path.write_bytes(raw)
        with pytest.raises((ValueError,OSError)):exact.recheck()


def test_transfer_lock_blocks_deletion_while_publication_copies(env,monkeypatch):
    m=api();args=staged(env);entered=threading.Event();finish=threading.Event();deleted=threading.Event();errors=[]
    original=m._copy
    def copy(*a,**k):
        entered.set()
        assert finish.wait(2)
        assert not deleted.is_set()
        return original(*a,**k)
    monkeypatch.setattr(m,'_copy',copy)
    def publish():
        try:m.publish_checkpoint(env.store,env.run,**args)
        except BaseException as error:errors.append(error)
    def delete():
        # Same exclusion used by RunStore.delete/reset/retention mutations.
        from modellab import storage
        with storage.transfer_lock:deleted.set()
    publisher=threading.Thread(target=publish);publisher.start();assert entered.wait(2)
    remover=threading.Thread(target=delete);remover.start()
    assert not deleted.wait(.05)
    finish.set();publisher.join(3);remover.join(3)
    assert not errors and deleted.is_set() and not publisher.is_alive() and not remover.is_alive()


@pytest.mark.parametrize('phase',['copy_file','linked_directory'])
def test_real_fsync_failure_before_completion_remains_unavailable(env,monkeypatch,phase):
    m=api();args=staged(env);original=m.os.fsync;hit=[]
    step=env.directory/'gpt2'/'checkpoints'/'step_0'
    def fsync(fd):
        node=m.os.fstat(fd)
        pending=step/'.pending-checkpoint';final=step/'step-0.safetensors'
        if phase=='copy_file' and pending.exists() and node.st_ino==pending.stat().st_ino:
            hit.append(phase);raise OSError('copy fsync failed')
        if phase=='linked_directory' and final.exists() and not pending.exists() and node.st_ino==step.stat().st_ino:
            hit.append(phase);raise OSError('directory fsync failed')
        return original(fd)
    monkeypatch.setattr(m.os,'fsync',fsync)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    assert hit and not (step/'.complete.json').exists()
    assert m.pending_publication(env.store,env.run)
    with pytest.raises(ValueError):m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)

def test_recovery_refuses_missing_prior_committed_state(env,monkeypatch):
    m=api()
    m.publish_checkpoint(env.store,env.run,**staged(env))
    args=staged(env,1);original=m._write_index
    def fail(folder,value,*a,**k):
        if len(value['committed'])==2:raise OSError('index interrupted')
        return original(folder,value,*a,**k)
    monkeypatch.setattr(m,'_write_index',fail)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    monkeypatch.setattr(m,'_write_index',original)
    (env.directory/'gpt2'/'checkpoints'/'step_0'/'step-0.safetensors').unlink()
    with pytest.raises((ValueError,OSError)):
        m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)

def test_settlement_must_match_full_checkpoint_lineage(env):
    m=api();args=staged(env)
    settlement=args['exit_receipt']
    # The real segment's recorded training identity differs from the checked
    # output's identity, despite sharing source, guard, run and operation.
    settlement.identity['seed']+=1
    settlement.owner.operation={'training':dict(settlement.identity)}
    with pytest.raises((ValueError,RuntimeError)):
        m.publish_checkpoint(env.store,env.run,**args)

def test_destination_mutation_during_completion_cannot_commit(env,monkeypatch):
    m=api();args=staged(env);original=m._exclusive_record
    def mutate(folder,name,value):
        result=original(folder,name,value)
        if name=='.complete.json':
            path=folder.path/args['saved_receipt']['name']
            raw=path.read_bytes();path.write_bytes(raw[:-1]+b'x')
        return result
    monkeypatch.setattr(m,'_exclusive_record',mutate)
    with pytest.raises((ValueError,OSError)):
        m.publish_checkpoint(env.store,env.run,**args)

@pytest.mark.parametrize('fault',['bytes','revoked','identity','cancelled'])
def test_last_index_fsync_rechecks_publication_authority(env,monkeypatch,fault):
    m=api();args=staged(env);original=m.os.fsync;hit=[];cancelled=[False]
    folder=env.directory/'gpt2'/'checkpoints';step=folder/'step_0'
    def stop():
        if cancelled[0]:raise PermissionError('cancelled before index commit')
    args['check_stop']=stop
    def fsync(fd):
        result=original(fd)
        if (step/'.complete.json').exists() and not hit:
            inode=m.os.fstat(fd).st_ino
            if any(p.stat().st_ino==inode for p in folder.glob('.index-*.tmp')):
                hit.append(fault)
                if fault=='bytes':
                    path=step/'step-0.safetensors';raw=path.read_bytes();path.write_bytes(raw[:-1]+b'x')
                elif fault=='revoked':env.lease.revoke()
                elif fault=='identity':
                    args['exit_receipt'].identity['seed']+=1
                    args['exit_receipt'].owner.operation={'training':dict(args['exit_receipt'].identity)}
                else:cancelled[0]=True
        return result
    monkeypatch.setattr(m.os,'fsync',fsync)
    with pytest.raises((ValueError,RuntimeError,OSError)):m.publish_checkpoint(env.store,env.run,**args)
    assert hit
    assert json.loads((folder/'index.json').read_bytes())['committed']==[]


def test_recovery_rechecks_prefix_at_last_index_fsync(env,monkeypatch):
    m=api();m.publish_checkpoint(env.store,env.run,**staged(env));args=staged(env,1)
    original=m._write_index
    def interrupt(folder,value,*a,**kw):
        if len(value['committed'])==2:raise OSError('interrupted')
        return original(folder,value,*a,**kw)
    monkeypatch.setattr(m,'_write_index',interrupt)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    monkeypatch.setattr(m,'_write_index',original)
    folder=env.directory/'gpt2'/'checkpoints';sync=m.os.fsync;hit=[]
    def fsync(fd):
        result=sync(fd)
        if not hit and any(p.stat().st_ino==m.os.fstat(fd).st_ino for p in folder.glob('.index-*.tmp')):
            hit.append(True);(folder/'step_0'/'step-0.safetensors').unlink()
        return result
    monkeypatch.setattr(m.os,'fsync',fsync)
    with pytest.raises((ValueError,OSError)):m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)
    assert hit and len(json.loads((folder/'index.json').read_bytes())['committed'])==1


def test_normal_publication_keeps_prior_prefix_pinned_until_index_commit(env,monkeypatch):
    m=api();m.publish_checkpoint(env.store,env.run,**staged(env));args=staged(env,1)
    sync=m.os.fsync;hit=[];folder=env.directory/'gpt2'/'checkpoints'
    def fsync(fd):
        result=sync(fd)
        if (folder/'step_1'/'.complete.json').exists() and not hit:
            inode=m.os.fstat(fd).st_ino
            if any(p.stat().st_ino==inode for p in folder.glob('.index-*.tmp')):
                hit.append(True);(folder/'step_0'/'step-0.safetensors').unlink()
        return result
    monkeypatch.setattr(m.os,'fsync',fsync)
    with pytest.raises((ValueError,OSError)):
        m.publish_checkpoint(env.store,env.run,**args)
    assert hit and len(json.loads((folder/'index.json').read_bytes())['committed'])==1


def test_recorded_steps_for_private_run_never_reads_checkpoint_or_journal(env,monkeypatch):
    m=api()
    env.config['config']['gpt2_product']['effective_private']=True
    env.run.config=json.loads(canonical(env.config['config']))
    (env.directory/'config.json').write_bytes(canonical(env.config))
    saved=m.publish_checkpoint(env.store,env.run,**staged(env))
    def denied(*args,**kwargs):raise AssertionError('Private checkpoint bytes accessed by metadata listing')
    monkeypatch.setattr(m.checkpoint,'CheckpointFile',denied)
    monkeypatch.setattr(m.checkpoint,'inspect_staged_checkpoint',denied)
    original_open=m.Folder.open
    def open_metadata(folder,name,*args,**kwargs):
        assert name in {'config.json','index.json'},name
        return original_open(folder,name,*args,**kwargs)
    monkeypatch.setattr(m.Folder,'open',open_metadata)
    original_hash=m.CompletedFile.sha256
    def hash_metadata(pin,*args,**kwargs):
        assert pin.name in {'config.json','index.json'},pin.name
        return original_hash(pin,*args,**kwargs)
    monkeypatch.setattr(m.CompletedFile,'sha256',hash_metadata)
    original=m._read_record
    def metadata_only(folder,name,*args,**kwargs):
        assert name in {'config.json','index.json'},name
        return original(folder,name,*args,**kwargs)
    monkeypatch.setattr(m,'_read_record',metadata_only)
    # Corrupt/missing bytes are deliberately not an availability assertion.
    (env.directory/'gpt2'/'checkpoints'/'step_0'/'step-0.safetensors').unlink()
    assert m.recorded_steps(env.store,env.run)==(saved,)


def test_recorded_steps_reports_only_committed_metadata_while_pending(env,monkeypatch):
    m=api();saved=m.publish_checkpoint(env.store,env.run,**staged(env));args=staged(env,1)
    original=m._write_index
    def fail(folder,value,*a,**kw):
        if len(value['committed'])==2:raise OSError('index interrupted')
        return original(folder,value,*a,**kw)
    monkeypatch.setattr(m,'_write_index',fail)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    assert m.recorded_steps(env.store,env.run)==(saved,)
    assert m.pending_publication(env.store,env.run)


def test_recorded_steps_rejects_malformed_index(env):
    m=api();m.publish_checkpoint(env.store,env.run,**staged(env))
    path=env.directory/'gpt2'/'checkpoints'/'index.json'
    index=json.loads(path.read_bytes());index['committed'][0]['step']=1
    path.write_bytes(canonical(index))
    with pytest.raises(ValueError):m.recorded_steps(env.store,env.run)


@pytest.mark.parametrize('step',[0,1])
@pytest.mark.parametrize('journal',['.operation.json','.complete.json'])
def test_normal_publication_keeps_journals_pinned_until_index_commit(env,monkeypatch,step,journal):
    m=api();m.publish_checkpoint(env.store,env.run,**staged(env));args=staged(env,1)
    sync=m.os.fsync;hit=[];folder=env.directory/'gpt2'/'checkpoints'
    def fsync(fd):
        result=sync(fd)
        if (folder/'step_1'/'.complete.json').exists() and not hit:
            inode=m.os.fstat(fd).st_ino
            if any(p.stat().st_ino==inode for p in folder.glob('.index-*.tmp')):
                hit.append(True);(folder/f'step_{step}'/journal).write_bytes(b'{}')
        return result
    monkeypatch.setattr(m.os,'fsync',fsync)
    with pytest.raises((ValueError,OSError)):
        m.publish_checkpoint(env.store,env.run,**args)
    assert hit and len(json.loads((folder/'index.json').read_bytes())['committed'])==1


@pytest.mark.parametrize('step',[0,1])
@pytest.mark.parametrize('journal',['.operation.json','.complete.json'])
def test_recovery_keeps_journal_pins_until_final_index(env,monkeypatch,step,journal):
    m=api();m.publish_checkpoint(env.store,env.run,**staged(env));args=staged(env,1)
    original=m._write_index
    def interrupt(folder,value,*a,**kw):
        if len(value['committed'])==2:raise OSError('interrupted')
        return original(folder,value,*a,**kw)
    monkeypatch.setattr(m,'_write_index',interrupt)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    monkeypatch.setattr(m,'_write_index',original)
    folder=env.directory/'gpt2'/'checkpoints';sync=m.os.fsync;hit=[]
    def fsync(fd):
        result=sync(fd)
        if not hit and any(p.stat().st_ino==m.os.fstat(fd).st_ino for p in folder.glob('.index-*.tmp')):
            hit.append(True);(folder/f'step_{step}'/journal).write_bytes(b'{}')
        return result
    monkeypatch.setattr(m.os,'fsync',fsync)
    with pytest.raises((ValueError,OSError)):m.recover_operation(env.store,env.run,operation_id=args['operation_id'],identity=env.identity)
    assert hit and len(json.loads((folder/'index.json').read_bytes())['committed'])==1


@pytest.mark.parametrize('journal',['.operation.json','.complete.json'])
def test_written_journal_is_checked_against_expected_bytes(env,monkeypatch,journal):
    m=api();args=staged(env);write=m._exclusive_record;hit=[]
    def mutate(folder,name,value):
        result=write(folder,name,value)
        if name==journal:
            hit.append(True);(folder.path/name).write_bytes(b'{}')
        return result
    monkeypatch.setattr(m,'_exclusive_record',mutate)
    with pytest.raises((ValueError,OSError)):m.publish_checkpoint(env.store,env.run,**args)
    assert hit
    path=env.directory/'gpt2'/'checkpoints'/'index.json'
    assert not path.exists() or json.loads(path.read_bytes())['committed']==[]


def test_aggregate_attempt_overflow_refuses_before_publication(env):
    m=api();args=staged(env)
    path=env.lease.attempt_storage.operation.path/'prior-output'
    with path.open('wb') as stream:stream.truncate(1024**3)
    with pytest.raises(ValueError,match='attempt'):m.publish_checkpoint(env.store,env.run,**args)
    assert m.recorded_steps(env.store,env.run)==()
    assert not (env.directory/'gpt2'/'checkpoints').exists()


def test_settlement_evidence_records_the_sandbox_check_and_old_records_still_read():
    """New segment evidence (version 2) must carry the child's confirmed sandbox
    check; version 1 records written before it was recorded are still read back."""
    import pytest
    from modellab.fine_tuning.gpt2_publication import _evidence
    identity=dict(run_id='a'*12,source_revision='b'*64,guard_revision='c'*64)
    budget=dict(session_id='d'*32,started_monotonic=1.,deadline_monotonic=901.)
    guard={'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}
    base=dict(version=1,run_id='a'*12,operation_id='op',source_revision='b'*64,guard_revision='c'*64,profile_revision='e'*64,
        pid=5,process_created_at=1.,child_exit_confirmed=True,return_code=0,lock_released=True,watchdog_joined=True,
        constructor_complete=True,stop_reason=None,session_budget=budget,supervisor_revision='f'*64)
    assert _evidence(dict(base),identity,'op')
    assert _evidence({**base,'version':2,'guard':guard},identity,'op')['guard']==guard
    with pytest.raises(ValueError):_evidence(dict(base),identity,'op',fresh=True)
    for bad in ({**guard,'network_refused':False},{**guard,'network_refused':1},{'outside_read_refused':True}):
        with pytest.raises(ValueError):_evidence({**base,'version':2,'guard':bad},identity,'op')
    with pytest.raises(ValueError):_evidence({**base,'version':2},identity,'op')


def _tree(path):
    return {str(p.relative_to(path)):(p.stat().st_size,p.stat().st_mtime_ns,p.read_bytes() if p.is_file() else None)
            for p in sorted(path.rglob('*'))}


def test_publication_state_previews_a_durable_interrupted_publication_without_writing(env,monkeypatch):
    """The preview reads only: a complete journal whose index commit was interrupted
    is 'recoverable' (with its step and operation); recovery then completes exactly it."""
    m=api();args=staged(env);original=m._write_index
    assert m.publication_state(env.store,env.run,identity=env.identity)=={'state':'none','step':None,'operation_id':None}
    def fail_commit(folder,value,*a,**k):
        if value['committed']:raise OSError('injected index failure')
        return original(folder,value,*a,**k)
    monkeypatch.setattr(m,'_write_index',fail_commit)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    monkeypatch.setattr(m,'_write_index',original)
    before=_tree(env.directory)
    state=m.publication_state(env.store,env.run,identity=env.identity)
    assert state=={'state':'recoverable','step':0,'operation_id':args['operation_id']}
    assert _tree(env.directory)==before and m.committed_steps(env.store,env.run)==()
    recovered=m.recover_operation(env.store,env.run,operation_id=state['operation_id'],identity=env.identity)
    assert recovered.step==0
    assert m.publication_state(env.store,env.run,identity=env.identity)['state']=='none'


def test_publication_state_reports_an_incomplete_journal_as_not_recoverable(env,monkeypatch):
    m=api();args=staged(env);original=m._exclusive_record
    def fail(folder,name,value):
        if name=='.complete.json':raise OSError('injected completion failure')
        return original(folder,name,value)
    monkeypatch.setattr(m,'_exclusive_record',fail)
    with pytest.raises(OSError):m.publish_checkpoint(env.store,env.run,**args)
    monkeypatch.setattr(m,'_exclusive_record',original)
    before=_tree(env.directory)
    state=m.publication_state(env.store,env.run,identity=env.identity)
    assert state=={'state':'incomplete','step':0,'operation_id':args['operation_id']}
    assert _tree(env.directory)==before
