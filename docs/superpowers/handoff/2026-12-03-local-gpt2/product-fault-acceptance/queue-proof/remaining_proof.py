"""Private opt-in queue proof; plan mode performs no application I/O or launch."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time
from uuid import uuid4

SOURCE='3907d24ab05d413f03f5da2b7345852051413b02dcc7f963cc160ad3a75259f1'

def pin(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        n=os.fstat(fd)
        if not stat.S_ISREG(n.st_mode) or n.st_nlink!=1 or n.st_size>128*1024**2:raise ValueError('Bounded plain proof input required')
        stamp=lambda v:(v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns,v.st_ctime_ns,v.st_nlink)
        sha=hashlib.sha256();length=0
        while block:=os.read(fd,1024**2):
            length+=len(block)
            if length>n.st_size:raise ValueError('Proof input grew')
            sha.update(block)
        if length!=n.st_size or stamp(n)!=stamp(os.fstat(fd)) or stamp(n)!=stamp(path.lstat()):raise ValueError('Proof input changed')
        return (*stamp(n)[:5],sha.hexdigest())
    finally:os.close(fd)

@contextmanager
def changed_child_input(path,authority):
    """Preserve exact disposable original inode; never overwrite a foreign file."""
    authority();original=pin(path);backup=path.with_name('.proof-original-'+uuid4().hex)
    os.rename(path,backup)
    try:
        with path.open('xb') as f:f.write(json.dumps({'revision':'0'*64}).encode());f.flush();os.fsync(f.fileno())
        changed=pin(path);archived=pin(backup)
        if archived[:3]!=original[:3] or archived[-1]!=original[-1]:raise ValueError('Archived original differs')
        yield {'original_inode':original[1],'original_sha256':original[-1],'changed_sha256':changed[-1],'backup':backup.name}
    finally:
        authority()
        if 'changed' not in locals() or pin(path)!=changed or pin(backup)!=archived:
            raise ValueError('Fault identity differs; retained original requires reviewed recovery')
        os.replace(backup,path)
        restored=pin(path)
        if restored[:3]!=original[:3] or restored[-1]!=original[-1]:raise ValueError('Original restoration differs')


def require_validation(observations,run_id,path,expected):
    if not any(item['run_id']==run_id and item['path']==path
               and item['type']=='LabError' and item['message']=='Pinned preparation differs.'
               and expected in item['read_sha256'] for item in observations):
        raise ValueError('Actual changed-child validator refusal was not observed')


def load_checked(path,expected):
    """Execute only exact bounded verified helper bytes, never a path reload."""
    from types import ModuleType
    before=pin(path)
    if before[2]>1024**2 or before[-1]!=expected:raise ValueError('Custody helper changed')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:raw=os.read(fd,1024**2+1)
    finally:os.close(fd)
    if len(raw)>1024**2 or hashlib.sha256(raw).hexdigest()!=expected or pin(path)!=before:raise ValueError('Custody helper changed')
    module=ModuleType('reviewed_browser_custody');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),module.__dict__)
    if pin(path)!=before:raise ValueError('Custody helper changed during verified load')
    return module


def fault_prior_custody(root,sequence,freeze,marker,base,faults,read_bytes):
    """Accept only exact completed fault journal cleanup, without adding records."""
    import math,re
    successor=root/'evidence/faults/standard-40-resource-recovery-v1'
    if successor.exists():
        recovery=load_checked(Path('/private/tmp/gpt2-resource-recovery/recovery.py'),'a3c3d7a86750d77279a5f76266e08a7ff1ac69a3571408bd8a8b2a450837be95')
        return recovery.verify_completed(root,sequence,freeze,marker)
    e=root/'evidence'
    latest=max((int(m[1]) for p in e.iterdir() if (m:=re.fullmatch(r'server-(\d+)(?:-exit\.json|\.log)',p.name))),default=0)
    if latest!=sequence:raise ValueError('Server sequence changed')
    ended=json.loads(read_bytes(e/f'server-{sequence}-exit.json'))
    if type(ended.get('pid')) is not int or ended['pid']<=0 or type(ended.get('returncode')) is not int or ended['returncode']!=0:raise ValueError('Server exit differs')
    matches=[]
    for folder in sorted((e/'faults').glob('*')):
        if folder.is_symlink() or not folder.is_dir():raise ValueError('Unsafe fault directory')
        paths=sorted(folder.glob('[0-9]*.json'))
        if not paths:continue
        if len(paths)>4096:raise ValueError('Journal count bound')
        raw=[read_bytes(p,4*1024*1024) for p in paths]
        if sum(map(len,raw))>128*1024**2:raise ValueError('Journal byte bound')
        binding=json.loads(raw[0])['binding']
        expected={'version':1,'workspace':str(root),'root_identity':list((root.stat().st_dev,root.stat().st_ino)),
            'data_identity':list(((root/'data').stat().st_dev,(root/'data').stat().st_ino)),
            'marker':marker,'source_revision':freeze['source_revision'],'freeze_sha256':faults._sha(freeze),
            'runner':base.digest_file(Path(faults.__file__)),'base_runner':base.digest_file(Path(base.__file__)),
            'control_run':binding.get('control_run'),'case':folder.name}
        if binding!=expected or not re.fullmatch('[0-9a-f]{12}',binding['control_run']):raise ValueError('Fault runner binding differs')
        records=[];previous=None
        for number,(path,body) in enumerate(zip(paths,raw),1):
            value=json.loads(body)
            if (path.name!=f'{number:06}.json' or base.canonical(value)!=body
                    or set(value)!={'sequence','binding','previous','event','value','monotonic'}
                    or type(value['sequence']) is not int or value['sequence']!=number
                    or value['binding']!=expected or value['previous']!=previous):raise ValueError('Journal identity differs')
            records.append(value);previous=hashlib.sha256(body).hexdigest()
        if paths!=sorted(folder.glob('[0-9]*.json')) or raw!=[read_bytes(p,4*1024*1024) for p in paths]:raise ValueError('Journal changed')
        stages=('deadline','resource','corrupt','finish');completed=[];active=None;tokens=set()
        for record in records:
            if record['event']=='stage-refused':raise ValueError('Fault stage refused')
            if record['event']=='stage-start':
                value=record['value'];token=value.get('attempt_id')
                if (active is not None or len(completed)>=4 or value.get('stage')!=stages[len(completed)]
                        or not isinstance(token,str) or not re.fullmatch('[0-9a-f]{32}',token) or token in tokens):raise ValueError('Fault stage replay or unresolved stage')
                active=value['stage'];tokens.add(token)
            elif record['event']=='stage-finished':
                if active is None or record['value']!={'stage':active}:raise ValueError('Unmatched fault stage completion')
                completed.append(active);active=None
        if active is not None or tuple(completed)!=stages:raise ValueError('Fault stages not completed')
        starts=[r for r in records if r['event']=='server-started' and r['value'].get('sequence')==sequence]
        exits=[r for r in records if r['event']=='server-exited' and r['value'].get('sequence')==sequence]
        if not starts and not exits:continue
        if len(starts)!=1 or len(exits)!=1 or starts[0]['sequence']>=exits[0]['sequence']:raise ValueError('Ambiguous fault server cleanup')
        if any(r['event']=='server-cleanup-unconfirmed' and r['value'].get('sequence')==sequence for r in records):raise ValueError('Fault cleanup unconfirmed')
        if not any(r['event']=='goal40-observed' for r in records) or {r['value'].get('stage') for r in records if r['event']=='stage-finished'}!={'deadline','resource','corrupt','finish'}:raise ValueError('Fault stages not completed')
        start=starts[0]['value'];exit_value=exits[0]['value'];sample=exit_value['sampled_process_exits']
        if start['pid']!=ended['pid'] or exit_value['native_lock'].get('acquired_nonblocking') is not True:raise ValueError('Fault server ownership differs')
        if sample['settlement']['remaining_identities']!=[] or sample['settlement']['unknown_identities']!=[]:raise ValueError('Fault identities unsettled')
        def identity(x):
            if type(x.get('pid')) is not int or x['pid']<=0 or type(x.get('created_at')) not in (int,float) or not math.isfinite(x['created_at']) or x['created_at']<=0 or type(x.get('server')) is not bool:raise ValueError('Invalid fault identity')
            return (x['pid'],x['created_at'],x['server'])
        identities=sample['identities'];recorded={identity(x) for x in identities}
        servers=[x for x in identities if x['server']]
        if len(recorded)!=len(identities) or len(servers)!=1 or servers[0]['pid']!=ended['pid']:raise ValueError('Fault server identity differs')
        if not re.fullmatch(r'process-resources-[0-9a-f]{32}\.jsonl',start['samples']):raise ValueError('Invalid sample reference')
        observed=set()
        for line in read_bytes(folder/start['samples'],16*1024**2).splitlines():
            observed.update(identity(x) for x in json.loads(line)['processes'])
        if observed!=recorded:raise ValueError('Fault sample coverage differs')
        matches.append({'kind':'fault','journal':str(folder),'sequence':sequence,'identities':identities})
    if len(matches)!=1:raise ValueError('Unique completed fault cleanup required')
    return matches[0]


def plan():
    return {'source_revision':SOURCE,'queue':'real TrainingWorker + real dedicated Start; owned child preparation replacement under real auxiliary blocker; no model constructor',
        'execution':'Only after root lane authorisation and prior server/fault settlement; uses existing isolated workspace to preserve preparation physical identities',
        'memory':'unchanged injected psutil open/restore and running-pressure tests; no real host pressure',
        'custody':'separate harmless-child pytest selection; no model/native runtime allocation',
        'acceptance_complete':False}


def constructor_target():
    """Observe the actual module used by Gpt2Training._segment local import."""
    from modellab.fine_tuning import gpt2_assets
    if not callable(gpt2_assets.construct_owned):raise ValueError("Actual constructor boundary unavailable")
    return gpt2_assets


def execute(args):
    import fcntl
    installation=args.installation.absolute();root=args.workspace.absolute()
    sys.path.insert(0,str(installation/'server'));sys.path.insert(0,str(installation/'examples/standard_tools'))
    from gpt2_product import acceptance as base,acceptance_faults as faults
    from modellab.fine_tuning.gpt2_activation import open_isolated_acceptance
    from modellab.fine_tuning.gpt2_services import open_services,close_services
    from modellab.fine_tuning.gpt2_contracts import StartRequest
    constructor_module=constructor_target()
    from modellab.training.worker import TrainingWorker
    from modellab.training.runs import RunStore
    from modellab.events import EventBus
    from modellab.kinds import registry
    from types import SimpleNamespace
    # Existing marker only: no creation or forged readiness.
    if not (root/'acceptance.json').is_file():raise ValueError('Existing isolated workspace required')
    faults.validate_marker(json.loads((root/'acceptance.json').read_bytes()),root)
    frozen=json.loads((root/'evidence/frozen-before.json').read_bytes())
    if frozen['source_revision']!=SOURCE or base.frozen_sources(installation)!=frozen:raise ValueError('Frozen source differs')
    source_pin=base.digest_file(root/'sources.json');marker_pin=base.digest_file(root/'acceptance.json')
    # Validate actual prior custody using the separately reviewed proof helper.
    custody=load_checked(args.custody_helper,'5b637e4f0a481c983b522b70650a9aef8de14db7f48397c7157d2b612b02052e')
    sequence=faults.ResumedServer(installation,args.python.absolute(),root,8397).starts
    with faults.Directory(root) as directory:
        fd=os.open('.fault-runner.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600,dir_fd=directory.fd)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fault_prior_custody(root,sequence,frozen,marker_pin,base,faults,custody._read_evidence)
            def check():
                directory.recheck()
                faults.validate_marker(json.loads((root/'acceptance.json').read_bytes()),root)
                if base.digest_file(root/'acceptance.json')!=marker_pin or base.digest_file(root/'sources.json')!=source_pin:raise ValueError('Operation authority changed')
            check()
            original_inventories=json.loads((root/'evidence/originals-before.json').read_bytes())
            def inventories():
                for key,path in [('development',args.development_original),('standard',args.standard_original)]:
                    if base.inventory(path)!=original_inventories[key] or base.inventory(root/'sources'/key)!=original_inventories[key]:raise ValueError('Original/source inventory changed')
            inventories()
            folder=root/'evidence'/('queue-fault-'+uuid4().hex);folder.mkdir(mode=0o700)
            record={'version':1,**plan(),'status':'started','workspace':str(root),'helper_sha256':base.digest_file(Path(__file__))['sha256']}
            base.write(folder/'intent.json',record)
            old_env=os.environ.get('MODELLAB_GPT2_SOURCES_FILE');os.environ['MODELLAB_GPT2_SOURCES_FILE']=str(root/'sources.json')
            worker=None;assets=jobs=None;calls=[];observations=[];old_owned=None;old_read=None;old_construct=constructor_module.construct_owned
            def forbidden(*a,**k):
                calls.append(True)
                raise AssertionError('Queue replacement reached forbidden model constructor')
            constructor_module.construct_owned=forbidden
            try:
                registry.register_builtin();bus=EventBus();worker=TrainingWorker(root/'data',bus,RunStore(root/'data'))
                if any(r.status in ('queued','running','paused') for r in worker.store.list()):raise ValueError('Existing active/queued run forbids proof')
                isolation=open_isolated_acceptance(root/'data',SimpleNamespace(enabled=False,bind='127.0.0.1'),flag='1')
                assets,jobs=open_services(root/'data',worker,bus,acceptance=isolation)
                if jobs.active():raise ValueError('Existing product jobs forbid proof')
                request=StartRequest(preparation_id=args.preparation_id,preparation_revision=args.preparation_revision,
                                     steps=3,confirm_private=True,operation_id=str(uuid4()))
                mutation=None
                blocker=worker.auxiliary_operation('queue-proof-'+uuid4().hex,lambda:False)
                with blocker as lease:
                    try:
                        run=worker.gpt2_runs.start(request)
                        assert run.status=='queued' and not calls and worker._starting is None
                        path=root/'data/runs'/run.id/'gpt2/preparation.json'
                        if not path.is_file():raise ValueError('New child has no owned preparation; no shared mutation allowed')
                        original_config=run.config
                        target_identity=(path.parent.stat().st_dev,path.parent.stat().st_ino)
                        from modellab.fine_tuning import gpt2_assets
                        old_read=gpt2_assets.read_metadata;old_owned=worker.gpt2_runs.open_owned
                        reads=[]
                        def observed_read(folder,name,limit):
                            raw=old_read(folder,name,limit)
                            node=os.fstat(folder.fd)
                            if name=='preparation.json' and (node.st_dev,node.st_ino)==target_identity:
                                reads.append(hashlib.sha256(raw).hexdigest())
                            return raw
                        @contextmanager
                        def observed_owned(selected,**kwargs):
                            try:
                                with old_owned(selected,**kwargs) as value:yield value
                            except BaseException as error:
                                if selected.id==run.id:
                                    observations.append({'run_id':selected.id,'path':str(path.relative_to(root)),
                                        'type':type(error).__name__,'message':str(error),'read_sha256':list(reads)})
                                raise
                        gpt2_assets.read_metadata=observed_read;worker.gpt2_runs.open_owned=observed_owned
                        def mutation_authority():
                            check()
                            if lease.registered():lease.assert_active()
                            elif worker.work_status()!=(None,0,False):raise ValueError('Unsettled queue forbids original restoration')
                        mutation=changed_child_input(path,mutation_authority);changed=mutation.__enter__()
                        record.update(run_id=run.id,operation_id=request.operation_id,replacement=changed)
                        base.write(folder/'replacement.json',record)
                    except BaseException:
                        if mutation is not None:mutation.__exit__(None,None,None);mutation=None
                        raise
                    finally:lease.confirm_teardown()
                try:
                    deadline=time.monotonic()+30
                    while time.monotonic()<deadline:
                        final=worker.store.get(run.id,measure=False)
                        if final.status=='failed' and worker.work_status()==(None,0,False):break
                        time.sleep(.01)
                    else:raise ValueError('Queue refusal/settlement deadline')
                    assert final.config==original_config and not calls
                    expected=changed['changed_sha256']
                    require_validation(observations,run.id,str(path.relative_to(root)),expected)
                    record['validation_observations']=observations
                    operation=root/'data/gpt2-work'/request.operation_id
                    assert not list(operation.glob('gpt2-worker-*')) and not list(operation.glob('constructor-*-launch.json'))
                    with worker.auxiliary_operation('queue-after-'+uuid4().hex,lambda:False) as after:after.confirm_teardown()
                    record.update(status='refused_before_constructor',constructor_calls=len(calls),run_status=final.status,worker_status=list(worker.work_status()))
                finally:mutation.__exit__(None,None,None)
            finally:
                if jobs is not None:close_services(assets,jobs)
                if worker is not None:worker.shutdown(5)
                constructor_module.construct_owned=old_construct
                if old_read is not None:gpt2_assets.read_metadata=old_read
                if old_owned is not None:worker.gpt2_runs.open_owned=old_owned
                if old_env is None:os.environ.pop('MODELLAB_GPT2_SOURCES_FILE',None)
                else:os.environ['MODELLAB_GPT2_SOURCES_FILE']=old_env
            check();inventories()
            if base.frozen_sources(installation)!=frozen:raise ValueError('Source changed')
            record['source_and_originals_unchanged']=True;base.write(folder/'result.json',record)
            print(json.dumps({'evidence':str(folder),'acceptance_complete':False}))
        finally:fcntl.flock(fd,fcntl.LOCK_UN);os.close(fd)
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan',action='store_true');mode.add_argument('--execute-queue',action='store_true')
    p.add_argument('--installation',type=Path,default=Path('/Users/tylerallen/Documents/projects/outpost-model-'))
    p.add_argument('--workspace',type=Path);p.add_argument('--preparation-id');p.add_argument('--preparation-revision')
    p.add_argument('--python',type=Path,default=Path('/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python'))
    p.add_argument('--custody-helper',type=Path,default=Path('/private/tmp/gpt2_browser_orchestrator.py'))
    p.add_argument('--development-original',type=Path,default=Path('/private/tmp/gpt2-product-development-authored/base'))
    p.add_argument('--standard-original',type=Path,default=Path('/private/tmp/gpt2-fullsize-authored-v3/base'))
    args=p.parse_args(argv)
    if args.plan:print(json.dumps(plan(),indent=2));return 0
    if args.workspace is None or not args.preparation_id or not args.preparation_revision:p.error('Queue execution requires workspace and exact preparation identity')
    return execute(args)

if __name__=='__main__':raise SystemExit(main())
