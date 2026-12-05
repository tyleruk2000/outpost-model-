"""Explicit versioned recovery of one audited resource-proof refusal. Never approval."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib,json,os,re,stat,sys,time
from pathlib import Path
from uuid import uuid4
REF_SHA='d181c5f0451cb7db835e93167ed68a6a746f576c377d67ad2aac9e0a7256c835'
CASE='standard-40-resource-recovery-v1'
SOURCE='3907d24ab05d413f03f5da2b7345852051413b02dcc7f963cc160ad3a75259f1'

def canonical(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def sha(raw):return hashlib.sha256(raw).hexdigest()
def read(path,limit=4*1024**2):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        n=os.fstat(fd);stamp=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns,x.st_nlink)
        if not stat.S_ISREG(n.st_mode) or n.st_nlink!=1 or n.st_size>limit:raise ValueError('Evidence bound')
        raw=b''
        while len(raw)<=limit:
            b=os.read(fd,min(1024**2,limit+1-len(raw)))
            if not b:break
            raw+=b
        if len(raw)!=n.st_size or stamp(n)!=stamp(os.fstat(fd)) or stamp(n)!=stamp(path.lstat()):raise ValueError('Evidence changed')
        return raw
    finally:os.close(fd)
def pin(path,limit=4*1024**2):
    raw=read(path,limit);return {'length':len(raw),'sha256':sha(raw)}
def load_reference():
    raw=read(Path(__file__).with_name('reference.json'))
    if sha(raw)!=REF_SHA:raise ValueError('Reviewed reference changed')
    return json.loads(raw)

def chain(folder,binding=None):
    paths=sorted(folder.glob('[0-9]*.json'))
    if len(paths)>4096:raise ValueError('Journal count bound')
    records=[];previous=None;size=0;pins=[]
    identity=lambda n:(n.st_dev,n.st_ino,n.st_size,n.st_mtime_ns,n.st_ctime_ns,n.st_nlink)
    for index,path in enumerate(paths,1):
        before=identity(path.lstat());raw=read(path);size+=len(raw)
        if identity(path.lstat())!=before:raise ValueError('Journal changed after captured read')
        if size>128*1024**2:raise ValueError('Journal total bound')
        value=json.loads(raw)
        if (path.name!=f'{index:06}.json' or canonical(value)!=raw or set(value)!={'sequence','binding','previous','event','value','monotonic'}
            or type(value['sequence']) is not int or value['sequence']!=index or value['previous']!=previous
            or (binding is not None and value['binding']!=binding)):raise ValueError('Journal chain differs')
        if binding is None:binding=value['binding']
        records.append(value);previous=sha(raw);pins.append(({'length':len(raw),'sha256':previous},before))
    if paths!=sorted(folder.glob('[0-9]*.json')):raise ValueError('Journal changed during read')
    for path,(captured,before) in zip(paths,pins):
        if identity(path.lstat())!=before or pin(path)!=captured or identity(path.lstat())!=before:
            raise ValueError('Journal changed during read')
    return records,previous

def require_no_launch(terminal,supervisor):
    if (terminal.get('outcome')!='registered_without_launch' or terminal.get('launch_attempted') is not False
        or terminal.get('constructor_finished') is not True or terminal.get('return_code') is not None
        or terminal.get('native_lock_released') is not True or terminal.get('watchdog_joined') is not True
        or supervisor.get('child_exit_confirmed') is not False or supervisor.get('return_code') is not None
        or supervisor.get('pid') is not None or supervisor.get('rss_sample_count')!=0
        or supervisor.get('peak_sampled_child_rss_bytes')!=0 or supervisor.get('stage_observations')!=[]):raise ValueError('Never-launched evidence contradicts audit')

def verify_original(root,reference):
    if str(root)!=reference['workspace']:raise ValueError('Recovery workspace differs')
    records,head=chain(root/reference['original_journal'],reference['original_binding'])
    if len(records)!=23 or head!=reference['original_head']:raise ValueError('Original refused journal changed')
    if records[9]['event']!='stage-finished' or records[9]['value']!={'stage':'deadline'} or records[20]['event']!='stage-refused' or records[20]['value']['stage']!='resource':raise ValueError('Original history differs')
    for name,expected in reference['reports'].items():
        if pin(Path(name),16*1024**2)!=expected:raise ValueError('Independent report changed')
    for name,expected in reference['pins'].items():
        if pin(root/name,16*1024**2)!=expected:raise ValueError('Audited prefix/owner/cleanup changed')
    if (root/reference['pad_relative']).exists() or (root/reference['pad_relative']).is_symlink():raise ValueError('Audited pad is present')
    op=root/'data/gpt2-work'/reference['resource_operation'];owner=reference['owners'][1]
    terminal=json.loads(read(op/f'constructor-{owner}-terminal.json'))
    supervisor=json.loads(read(op/terminal['child']['name']/'supervisor.json'))
    require_no_launch(terminal,supervisor)
    if records[14]['value']['request']['operation_id']!=reference['resource_operation'] or records[19]['value']['prefix']!=reference['prefix']:raise ValueError('Resource lineage/prefix differs')
    return records

def next_stage(records,*,allow_active=None):
    if not records:return 'reconcile'
    reconciliations=[r for r in records if r['event']=='reviewed-resource-reconciliation']
    if len(reconciliations)!=1 or records[0] is not reconciliations[0]:raise ValueError('Exactly one initial reconciliation required')
    stages=('corrupt','finish');done=[];active=None;tokens=set()
    for r in records[1:]:
        event=r['event'];v=r['value']
        if event in ('stage-refused','resource-observed','deadline-observed'):raise ValueError('Unsupported successor history')
        if event=='stage-start':
            token=v.get('attempt_id')
            if active is not None or len(done)>=2 or v.get('stage')!=stages[len(done)] or not isinstance(token,str) or not re.fullmatch('[0-9a-f]{32}',token) or token in tokens:raise ValueError('Successor stage replay')
            active=(v['stage'],token);tokens.add(token)
        elif event=='stage-finished':
            if active is None or v!={'stage':active[0]}:raise ValueError('Unmatched successor finish')
            done.append(active[0]);active=None
    if active is not None:
        if active==allow_active:return active[0]
        raise ValueError('Unresolved successor stage')
    return stages[len(done)] if len(done)<2 else None

def cleanup(root,folder,records,sequence,*,latest=True):
    import math
    if latest:
        seen=max((int(m[1]) for p in (root/'evidence').iterdir() if (m:=re.fullmatch(r'server-(\d+)(?:-exit\.json|\.log)',p.name))),default=0)
        if seen!=sequence:raise ValueError('Latest server differs')
    starts=[r for r in records if r['event']=='server-started' and r['value'].get('sequence')==sequence]
    exits=[r for r in records if r['event']=='server-exited' and r['value'].get('sequence')==sequence]
    if len(starts)!=1 or len(exits)!=1 or starts[0]['sequence']>=exits[0]['sequence'] or any(r['event']=='server-cleanup-unconfirmed' and r['value'].get('sequence')==sequence for r in records):raise ValueError('Server cleanup history differs')
    start=starts[0]['value'];end=exits[0]['value'];receipt=json.loads(read(root/'evidence'/f'server-{sequence}-exit.json'))
    if type(receipt.get('returncode')) is not int or receipt['returncode']!=0 or receipt.get('pid')!=start['pid']:raise ValueError('Server exit differs')
    sample=end['sampled_process_exits']
    if end['native_lock'].get('acquired_nonblocking') is not True or sample['settlement']['remaining_identities']!=[] or sample['settlement']['unknown_identities']!=[]:raise ValueError('Custody not settled')
    def identity(x):
        if type(x.get('pid')) is not int or x['pid']<=0 or type(x.get('created_at')) not in (int,float) or not math.isfinite(x['created_at']) or x['created_at']<=0 or type(x.get('server')) is not bool:raise ValueError('Invalid sampled identity')
        return (x['pid'],x['created_at'],x['server'])
    identities=sample['identities'];expected={identity(x) for x in identities};servers=[x for x in identities if x['server']]
    if len(expected)!=len(identities) or len(servers)!=1 or servers[0]['pid']!=start['pid'] or not re.fullmatch('process-resources-[0-9a-f]{32}\\.jsonl',start['samples']):raise ValueError('Sample server binding differs')
    observed=set()
    for line in read(folder/start['samples'],16*1024**2).splitlines():observed.update(identity(x) for x in json.loads(line)['processes'])
    if expected!=observed:raise ValueError('Sample identity coverage differs')
    return end

def binding_for(root,reference,freeze,base,faults):
    return {'version':1,'kind':'resource-refusal-successor-v1','workspace':str(root),
        'root_identity':[root.stat().st_dev,root.stat().st_ino],'data_identity':[(root/'data').stat().st_dev,(root/'data').stat().st_ino],
        'marker':pin(root/'acceptance.json'),'sources':pin(root/'sources.json'),'source_revision':SOURCE,'freeze_sha256':sha(canonical(freeze)),
        'reference_sha256':REF_SHA,'original_head':reference['original_head'],'original_count':23,'original_binding':reference['original_binding'],
        'reports':reference['reports'],'helper':pin(Path(__file__)),'mechanics':base.digest_file(Path(faults.__file__)),
        'base_runner':base.digest_file(Path(base.__file__)),'run_binding':reference['run_binding'],'resource_operation':reference['resource_operation'],
        'owners':reference['owners'],'prefix':reference['prefix'],'pad_relative':reference['pad_relative'],'pad_record':reference['pad_record']}

@dataclass(frozen=True)
class Reconciliation:
    reference_sha256:str
    original_head:str
    run_binding:dict
    prefix:dict
    event_sha256:str

def reconciliation(records,reference):
    if not records or records[0]['event']!='reviewed-resource-reconciliation':raise ValueError('Reconciliation missing')
    expected={'version':1,'reference_sha256':REF_SHA,'original_head':reference['original_head'],
        'historical_resource_stage':'refused','reviewed_outcome':'registered_constructor_settled_without_launch',
        'pad_absent_now':True,'storage_cause':'inference_from_frozen_path_and_recorded_over_cap_bytes',
        'run_binding':reference['run_binding'],'prefix':reference['prefix'],'acceptance_complete':False}
    if records[0]['value']!=expected:raise ValueError('Reconciliation finding differs')
    return Reconciliation(REF_SHA,reference['original_head'],reference['run_binding'],reference['prefix'],sha(canonical(records[0])))

def verify_completed(root,sequence,freeze,marker):
    """Narrow alternative for remaining-proof checker; never waive old refusals."""
    base,faults=modules();reference=load_reference();original=verify_original(root,reference)
    if freeze['source_revision']!=SOURCE or base.frozen_sources(Path(base.__file__).parents[3])!=freeze or pin(root/'acceptance.json')!=marker:raise ValueError('Source/marker differs')
    folder=root/'evidence/faults'/CASE;records,_=chain(folder,binding_for(root,reference,freeze,base,faults))
    reconciliation(records,reference)
    if next_stage(records) is not None or not any(r['event']=='goal40-observed' for r in records):raise ValueError('Recovery incomplete')
    cleanup(root,root/reference['original_journal'],original,8,latest=False)
    settled=cleanup(root,folder,records,sequence)
    return {'kind':'reviewed-resource-successor','journal':str(folder),'sequence':sequence,'cleanup':settled}

def modules():
    from gpt2_product import acceptance as base,acceptance_faults as faults
    return base,faults

def work_type(base,faults):
    class RecoveryWork(faults.Workspace):
        def _initialise(self,args):
            import fcntl
            self.args=args;self.root=args.workspace.absolute();self.installation=args.installation.absolute()
            self.reference=load_reference()
            if str(self.root)!=self.reference['workspace']:raise ValueError('Only exact reviewed workspace')
            self.anchor=faults.Directory(self.root);self.data=self.root/'data';self.marker_path=self.root/'acceptance.json'
            self.marker=base.digest_file(self.marker_path);self.marker_value=json.loads(read(self.marker_path));faults.validate_marker(self.marker_value,self.root)
            self.data_identity=faults._stamp(self.data.stat())[:2];self.freeze=json.loads(read(self.root/'evidence/frozen-before.json'))
            if self.freeze['source_revision']!=SOURCE or base.frozen_sources(self.installation)!=self.freeze:raise ValueError('Source changed')
            self.lock=os.open('.fault-runner.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600,dir_fd=self.anchor.fd);fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.original=verify_original(self.root,self.reference)
            self.case_folder=self.root/'evidence/faults'/CASE;self.check();self.case_folder.mkdir(mode=0o700,exist_ok=True)
            binding=binding_for(self.root,self.reference,self.freeze,base,faults)
            chain(self.case_folder,binding)
            self.journal=faults.Journal(self.case_folder,binding,self.check)
            self.server=faults.ResumedServer(self.installation,args.python.absolute(),self.root,args.port)
            if self.server.starts==8:cleanup(self.root,self.root/self.reference['original_journal'],self.original,8)
            else:cleanup(self.root,self.case_folder,self.journal.records,self.server.starts)
            self.api=faults.ResumedAPI(args.port,self.root/'evidence',server=self.server)
            self.check_sources()
            from modellab.tuning.chat_ownership import assert_jobs_settled
            assert_jobs_settled(self.data)
        def check(self):
            super().check()
            if hasattr(self,'reference'):verify_original(self.root,self.reference)
        def authority(self):
            self.check();self.journal.reload();return reconciliation(self.journal.records,self.reference)
    return RecoveryWork

def corrupt(work,base,faults):
    auth=work.authority();binding=auth.run_binding
    run=work.run(binding['run_id']);work.check_run(run,binding)
    if run['status'] not in base.TERMINAL:raise ValueError('Terminal run required')
    prefix=work.prefix(run);faults.require_prefix(auth.prefix,prefix);before=work.inventories(run['id']);work.close_server()
    asset=binding['config']['gpt2_product']['identity']['asset_id'];folder=work.data/'gpt2-assets'/asset/'base'
    def check():
        work.check()
        if work.server.process is not None or not work.server_settled:raise ValueError('Settled server required')
    fault=faults.CorruptOwnedBase(folder,work.case_folder,check)
    work.journal.append('corrupt-intent',{'asset_id':asset,'backup':fault.backup,'changed':fault.changed,'reconciliation':auth.event_sha256})
    with fault:
        work.journal.append('corrupt-created',fault.record)
        try:
            work.open();request={'expected_revision':binding['lineage_revision'],'confirm_private':True,'operation_id':str(uuid4())}
            work.journal.append('corrupt-continue-intent',{'run_id':run['id'],'request':request});sequence=work.api.sequence
            try:work.api.call('POST','/api/runs/'+run['id']+'/continue',request)
            except ValueError:
                transcript=json.loads(read(work.root/'evidence'/f'http-{sequence+1:06}.json'))
                if transcript['status'] not in (403,409):raise
            else:raise ValueError('Corrupt base admitted')
            work.check_run(work.run(run['id']),binding)
            if work.inventories(run['id'])!=before:raise ValueError('Refusal changed native work/intent inventory')
            for step,record in prefix.items():
                if base.inventory(work.data/'runs'/run['id']/'gpt2/checkpoints'/f'step_{step}')!=record['files']:raise ValueError('Prefix changed')
            work.journal.append('corrupt-observed',{'request':request,'corrupt':fault.record,'prefix':prefix,'inventory':before})
        finally:work.close_server()
    work.journal.append('corrupt-restored',{'original':fault.original});work.open()

def finish(work,base,faults):
    auth=work.authority();binding=auth.run_binding
    if work.journal.latest('corrupt-restored') is None:raise ValueError('Restored corruption stage required')
    operation=work.continue_run(binding,stage='finish');run,after=faults._terminal(work,binding,auth.prefix);base.require_goal(run,40)
    control=work.run(work.args.control_run);base.require_goal(control,40);equality=[]
    for step in range(41):
        relative=Path('gpt2/checkpoints')/f'step_{step}'/f'step-{step}.safetensors'
        left=work.data/'runs'/run['id']/relative;right=work.data/'runs'/control['id']/relative;tensors=base.named_tensors(left)
        if tensors!=base.named_tensors(right) or base.comparable_metadata(base.checkpoint_parts(left)[0]['__metadata__'])!=base.comparable_metadata(base.checkpoint_parts(right)[0]['__metadata__']):raise ValueError('Continuation parity differs')
        equality.append({'step':step,'named_tensors':tensors})
    work.journal.append('goal40-observed',{'run':run,'prefix':after,'operation_id':operation,'equality':equality,'reconciliation':auth.event_sha256,'acceptance_complete':False})

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['plan','reconcile','corrupt','finish'])
    p.add_argument('--execute',action='store_true');p.add_argument('--workspace',type=Path);p.add_argument('--installation',type=Path,default=Path('/Users/tylerallen/Documents/projects/outpost-model-'))
    p.add_argument('--python',type=Path,default=Path('/Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python'))
    p.add_argument('--port',type=int,default=8397);p.add_argument('--standard-original',default='/private/tmp/gpt2-fullsize-authored-v3/base');p.add_argument('--development-original',default='/private/tmp/gpt2-product-development-authored/base')
    args=p.parse_args(argv)
    if args.stage=='plan':print(json.dumps({'kind':'resource-refusal-successor-v1','stages':['reconcile','corrupt','finish'],'preserves_old_refusal':True,'acceptance_complete':False}));return 0
    if not args.execute or args.workspace is None:p.error('Explicit execution/workspace required')
    sys.path.insert(0,str(args.installation/'examples/standard_tools'));sys.path.insert(0,str(args.installation/'server'))
    base,faults=modules();ref=load_reference();args.control_run=ref['original_binding']['control_run'];args.case=CASE
    work=work_type(base,faults)(args)
    try:
        records,_=chain(work.case_folder,work.journal.binding)
        if next_stage(records)!=args.stage:raise ValueError('Successor stage already attempted or out of order')
        if args.stage=='reconcile':
            work.journal.append('reviewed-resource-reconciliation',{'version':1,'reference_sha256':REF_SHA,'original_head':ref['original_head'],'historical_resource_stage':'refused','reviewed_outcome':'registered_constructor_settled_without_launch','pad_absent_now':True,'storage_cause':'inference_from_frozen_path_and_recorded_over_cap_bytes','run_binding':ref['run_binding'],'prefix':ref['prefix'],'acceptance_complete':False})
        else:
            work.stage_token=uuid4().hex;work.journal.append('stage-start',{'stage':args.stage,'attempt_id':work.stage_token});work.open()
            {'corrupt':corrupt,'finish':finish}[args.stage](work,base,faults)
            work.journal.append('stage-finished',{'stage':args.stage})
    except BaseException as error:
        work.journal.append('stage-refused',{'stage':args.stage,'exception_type':type(error).__name__});raise
    finally:work.finish()
    return 0

if __name__=='__main__':raise SystemExit(main())
