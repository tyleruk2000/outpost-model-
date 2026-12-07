"""Explicit disposable real-app acceptance orchestration, never an approval receipt.

`plan` performs no work. `run --execute` is expensive and requires a separately
reviewed, frozen installation and operator authorisation. Unit tests of this
runner are orchestration evidence only, not model/guard/resource acceptance.
"""
from contextlib import contextmanager
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

PREFIX='/api/fine-tuning/gpt2'
TERMINAL={'finished','stopped','failed','interrupted'}
REQUIRED_FOLLOWUP=[
    'Independent native manifest, optimiser-zero and scalar AdamW reconstruction',
    'Independent next-update receipts and ByteLevel Unicode/whitespace/EOS parity',
    'Changed-owned-base refusal before allocation, queue/resource/deadline/cancel fault matrix',
    'Guard denied network/read/write evidence and process-group/lock/watchdog audit',
    'Actual browser review and independent evidence review; no approval generated here',
]


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def write(path,value):
    path.write_bytes(canonical(value))


def digest_file(path):
    """Stream a plain single-link file and reject replacement during reading."""
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        before=os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1:raise ValueError('Plain owned file required')
        digest=hashlib.sha256()
        while chunk:=os.read(fd,1024*1024):digest.update(chunk)
        after=os.fstat(fd)
        stamp=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if stamp(before)!=stamp(after) or stamp(after)!=stamp(Path(path).lstat()):raise ValueError('File changed')
        return {'length':before.st_size,'sha256':digest.hexdigest()}
    finally:os.close(fd)


def inventory(folder):
    result={}
    for path in sorted(folder.rglob('*')):
        if path.is_symlink():raise ValueError('Inventory link refused')
        if path.is_file():result[str(path.relative_to(folder))]=digest_file(path)
        elif not path.is_dir():raise ValueError('Inventory special file refused')
    return result


def frozen_sources(root):
    """Verify the existing lock; never amend a source digest to make it pass."""
    lock=root/'runtime/gpt2_product/source-hashes.json'
    entries=json.loads(lock.read_bytes())
    for name,expected in entries.items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Unsafe source entry')
        if digest_file(root/path)['sha256']!=expected:raise ValueError('Frozen source differs: '+name)
    return {'source_revision':hashlib.sha256(canonical(entries)).hexdigest(),'entries':entries,
            'lock':digest_file(lock),'policy':digest_file(root/'runtime/gpt2_product/policy.json'),
            'immutable_proof_policy':digest_file(root/'runtime/gpt2_tuning/policy.json'),
            'immutable_proof_runtime':inventory(root/'runtime/gpt2_tuning'),
            'immutable_proof_python':{str(path.relative_to(root)):digest_file(path) for path in sorted((root/'examples/standard_tools/gpt2_tuning').glob('*.py'))},
            'application_python':{str(path.relative_to(root)):digest_file(path) for path in sorted((root/'server/modellab').rglob('*.py'))}}


def new_workspace(parent=None):
    root=Path(tempfile.mkdtemp(prefix='modellab-gpt2-acceptance-',dir=parent)).resolve()
    root.chmod(0o700)
    for name in ('data','sources','evidence'):(root/name).mkdir(mode=0o700)
    return root


@contextmanager
def original_absent(root,source_id):
    """Move only this runner's disposable copy; restore even on refusal."""
    if source_id not in ('standard','development'):raise ValueError('Unknown authored source')
    original=root/'sources'/source_id;hidden=root/'sources'/('.absent-'+source_id)
    if hidden.exists():raise ValueError('Absent-source recovery required')
    original.rename(hidden)
    try:yield
    finally:hidden.rename(original)


def storage_sample(data):
    totals={'total_bytes':0,'gpt2_work_bytes':0,'checkpoint_bytes':0,'asset_bytes':0}
    for path in data.rglob('*'):
        try:node=path.lstat()
        except FileNotFoundError:continue  # concurrent temporary removal
        if not stat.S_ISREG(node.st_mode):continue
        relative=path.relative_to(data).parts;totals['total_bytes']+=node.st_size
        if relative[0]=='gpt2-work':totals['gpt2_work_bytes']+=node.st_size
        if 'checkpoints' in relative:totals['checkpoint_bytes']+=node.st_size
        if relative[0]=='gpt2-assets':totals['asset_bytes']+=node.st_size
    return totals



def collect_receipts(data,evidence):
    """Archive exact supervisor inputs/results; a JSON exit claim is not a lock audit."""
    records=[];supervisors=[];constructor_records=0
    allowed={'supervisor.json','launch.json','profile.sb','stderr.log','run.json','job.json','no-native-owner.json'}
    for path in sorted((data/'gpt2-work').rglob('*')):
        constructor=bool(re.fullmatch(r'constructor-[0-9a-f]{32}(?:-child|-terminal)?\.json',path.name))
        if (path.name not in allowed and not constructor) or not path.is_file():continue
        before=digest_file(path)
        if before['length']>(8192 if constructor else 16*1024*1024):raise ValueError('Evidence receipt bound')
        if constructor:constructor_records+=1
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=before['sha256'] or digest_file(path)!=before:raise ValueError('Evidence changed')
        relative=path.relative_to(data);copy=evidence/'receipts'/relative;copy.parent.mkdir(parents=True,exist_ok=True)
        copy.write_bytes(raw);records.append({'path':str(relative),**before})
        if path.name=='supervisor.json':supervisors.append(json.loads(raw))
    summary={'files':records,'supervisor_receipts':len(supervisors),'registered_owner_record_files':constructor_records,
        'all_recorded_children_exited_cleanly':bool(supervisors) and all(
            value.get('child_exit_confirmed') is True and type(value.get('return_code')) is int and value['return_code']==0
            and value.get('stop_reason') is None for value in supervisors),
        'scope':'Recorded supervisor exit evidence only; independent live process-group, lock and watchdog checks still required'}
    write(evidence/'receipt-index.json',summary);return summary


def segment_started(data,run_id,restore_step):
    """Read launch metadata, never use absence to declare process settlement."""
    for path in (data/'gpt2-work').glob('*/gpt2-worker-*/launch.json'):
        try:
            if path.with_name('supervisor.json').exists():continue
            op=json.loads(path.read_bytes()).get('operation',{})
            if op.get('mode')=='train' and op.get('training',{}).get('run_id')==run_id and op.get('restore_step')==restore_step:return True
        except (OSError,ValueError):continue
    return False


def require_goal(run,goal):
    if run['status']!='finished' or run['step']!=goal or run['total_steps']!=goal or run['checkpoints']!=list(range(goal+1)):
        raise ValueError('Original goal and every committed state are required')


def require_stopped(run,step):
    if run['status']!='stopped' or run['step']!=step or run['checkpoints']!=list(range(step+1)):
        raise ValueError('Stop did not retain the requested exact committed step')


def named_tensors(path):
    """Compare every named raw tensor, including moments/counters/RNG, without model imports."""
    with path.open('rb') as stream:
        size=struct.unpack('<Q',stream.read(8))[0]
        if not 2<=size<=1024*1024:raise ValueError('Checkpoint header bound')
        header=json.loads(stream.read(size));body=stream.read(16*1024*1024+1)
    if len(body)>16*1024*1024:raise ValueError('Checkpoint bound')
    result={}
    for name,record in header.items():
        if name=='__metadata__':continue
        left,right=record['data_offsets']
        if type(left)is not int or type(right)is not int or not 0<=left<=right<=len(body):raise ValueError('Tensor offsets')
        result[name]={'dtype':record['dtype'],'shape':record['shape'],'sha256':hashlib.sha256(body[left:right]).hexdigest()}
    return result



def checkpoint_parts(path):
    with path.open('rb') as stream:
        size=struct.unpack('<Q',stream.read(8))[0]
        if not 2<=size<=1024*1024:raise ValueError('Checkpoint header bound')
        header=json.loads(stream.read(size));body=stream.read(16*1024*1024+1)
    if len(body)>16*1024*1024:raise ValueError('Checkpoint body bound')
    return header,body


def comparable_metadata(metadata):
    value={key:json.loads(raw) for key,raw in metadata.items()}
    # Independent children necessarily have distinct product lineage/run IDs.
    # No numerical manifest field, recipe, cursor, base or preparation is omitted.
    for key in ('run_id','lineage_revision'):value['product']['identity'].pop(key)
    return value


def scalar_adamw(parameter,first_moment,second_moment,step,learning_rate):
    return parameter*(1-learning_rate*.01)-learning_rate*(first_moment/(1-.9**step))/(math.sqrt(second_moment/(1-.999**step))+1e-8)


def reconstruct_first_update(zero,one):
    """Reconstruct from saved moments; this is NOT an independently measured gradient."""
    h0,b0=checkpoint_parts(zero);h1,b1=checkpoint_parts(one)
    m0=json.loads(h0['__metadata__']['manifest']);m1=json.loads(h1['__metadata__']['manifest'])
    if m0['step']!=0 or m1['step']!=1 or any(key.startswith('optim/') for key in h0):raise ValueError('Empty optimiser zero required')
    def values(header,body,name):
        value=header[name];left,right=value['data_offsets']
        if value['dtype']!='F32' or not 0<=left<=right<=len(body) or (right-left)%4:raise ValueError('Scalar reconstruction tensor format')
        return [item[0] for item in struct.iter_unpack('<f',body[left:right])]
    count=0;maximum=0.;changed=False
    for name in sorted(key for key in h0 if key.startswith('adapter/')):
        stem=name.removeprefix('adapter/');old=values(h0,b0,name);new=values(h1,b1,name)
        first=values(h1,b1,'optim/'+stem+'/exp_avg');second=values(h1,b1,'optim/'+stem+'/exp_avg_sq')
        if values(h1,b1,'optim/'+stem+'/step')!=[1.]:raise ValueError('AdamW scalar counter differs')
        if not len(old)==len(new)==len(first)==len(second):raise ValueError('AdamW shape differs')
        for p0,p1,m,v in zip(old,new,first,second,strict=True):
            expected=scalar_adamw(p0,m,v,1,m1['learning_rate']);error=abs(p1-expected)
            if not math.isfinite(expected) or not math.isfinite(p1) or not math.isclose(p1,expected,rel_tol=1e-5,abs_tol=2e-7):raise ValueError('Saved AdamW update differs')
            maximum=max(maximum,error);count+=1;changed|=p0!=p1
    if not count or not changed:raise ValueError('No changed adapter scalars')
    return {'scalar_count':count,'maximum_absolute_error':maximum,'relative_tolerance':1e-5,'absolute_tolerance':2e-7,
        'betas':[.9,.999],'epsilon':1e-8,'weight_decay':.01,'source':'Saved first/second moments, not an independently measured gradient',
        'empty_optimiser_zero':True,'adapter_changed':True}


RECIPE_V2={'version':'gpt2-prose-cpu-v2','gradient_clip_norm':1.0,'learning_rate_schedule':'constant'}
CLIP_TOLERANCE=1e-3
GUARD={'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}


def saved_recipe(path):
    """The recipe a saved state names: v2, clipping at 1.0 before each AdamW step, constant rate."""
    header,_=checkpoint_parts(path)
    recipe=json.loads(json.loads(header['__metadata__']['manifest'])['recipe'])
    found={key:recipe.get(key) for key in RECIPE_V2}
    if found!=RECIPE_V2:raise ValueError('Saved state is not recipe v2: '+json.dumps(found))
    return found


def _f32(header,body,name):
    value=header[name];left,right=value['data_offsets']
    if value['dtype']!='F32' or not 0<=left<=right<=len(body) or (right-left)%4:raise ValueError('F32 tensor format')
    return struct.unpack(f'<{(right-left)//4}f',body[left:right])


def clipped_gradient_norms(folder,last_step):
    """The gradient each update gave AdamW, recovered from consecutive saved first moments:
    g_t=(m_t-0.9*m_(t-1))/0.1 with m_0=0, and its L2 norm over every adapter tensor.

    Recipe v2 clips before AdamW, so no update may exceed 1.0 (beyond float32 rounding of
    the saved moments). These are norms after clipping; the norm before clipping is not
    saved anywhere and comes only from `replay`."""
    previous=None;result=[]
    for step in range(1,last_step+1):
        header,body=checkpoint_parts(Path(folder)/f'step_{step}'/f'step-{step}.safetensors')
        names=sorted(key for key in header if key.startswith('optim/') and key.endswith('/exp_avg'))
        if not names:raise ValueError('Saved update has no first moments')
        current={name:_f32(header,body,name) for name in names}
        if previous is not None and set(previous)!=set(current):raise ValueError('Moment names differ between steps')
        total=0.
        for name,moments in current.items():
            before=previous[name] if previous is not None else (0.,)*len(moments)
            if len(before)!=len(moments):raise ValueError('Moment shape differs between steps')
            total+=math.fsum(((m-.9*p)/.1)**2 for m,p in zip(moments,before))
        norm=math.sqrt(total)
        if not math.isfinite(norm) or norm>RECIPE_V2['gradient_clip_norm']*(1+CLIP_TOLERANCE):
            raise ValueError(f'Recovered gradient norm {norm} at update {step} is above the clip')
        result.append({'step':step,'clipped_gradient_norm':norm})
        previous=current
    return result


def segment_guards(run_folder,goal=None):
    """Every committed step's publication record holds segment evidence version 2, with the
    child's own sandbox check (outside read, outside write and network all refused). With a
    goal, the index must commit exactly the steps 0 to goal, so no step escapes the check."""
    folder=Path(run_folder)/'gpt2/checkpoints'
    index=json.loads((folder/'index.json').read_bytes());count=0
    if goal is not None and [record.get('step') for record in index['committed']]!=list(range(goal+1)):
        raise ValueError(f'The index does not name every step from 0 to {goal} as committed')
    for record in index['committed']:
        done=json.loads((folder/f'step_{record["step"]}'/'.complete.json').read_bytes())
        exit=done['exit']
        if exit.get('version')!=2 or exit.get('guard')!=GUARD:
            raise ValueError(f'Step {record["step"]} has no confirmed sandbox check in segment evidence v2')
        count+=1
    if not count:raise ValueError('No committed step')
    return {'committed':count,'version_2':count,'guard':GUARD}


_EXEC=re.compile(r'\(deny process-exec\)\n\(allow process-exec ((?:\(literal "[^"]+"\) ?)+)\)\n')
# In a sandbox profile a later rule overrides an earlier one, so the rules for these
# operations must be exactly these, once each: no later rule may widen them again.
_RULE=re.compile(r'\(\s*(allow|deny)\s+([^\s()]+)')
_GUARDED_RULES=sorted([('allow','default'),('deny','network*'),('deny','process-exec'),('allow','process-exec'),
                       ('deny','signal'),('allow','signal')])


def profile_rules(data):
    """Every GPT-2 child's recorded profile: exec only of the interpreter's own files,
    signals only to itself, no network."""
    found=set();count=0
    for path in sorted((Path(data)/'gpt2-work').rglob('profile.sb')):
        text=path.read_text();match=_EXEC.search(text)
        if (match is None or '(deny signal)\n(allow signal (target self))\n' not in text or '(deny network*)\n' not in text):
            raise ValueError('Sandbox profile lacks the exec, signal or network rule: '+str(path))
        rules=sorted(rule for rule in _RULE.findall(text) if rule[1].startswith(('default','network','process','signal')))
        if rules!=_GUARDED_RULES:
            raise ValueError('Sandbox profile has another network, exec, process or signal rule: '+str(path))
        executables=tuple(sorted(re.findall(r'\(literal "([^"]+)"\)',match[1])))
        if not executables or any(not re.fullmatch(r'[Pp]ython(?:3(?:\.\d+)?)?',Path(item).name) for item in executables):
            raise ValueError('Sandbox profile allows exec of a file that is not the interpreter: '+str(path))
        found.add(executables);count+=1
    if not count:raise ValueError('No sandbox profile recorded')
    return {'profiles':count,'executables':[list(item) for item in sorted(found)]}


def update_losses(run_folder):
    """The training loss of each update, in order, as the run recorded it."""
    rows=[json.loads(line) for line in (Path(run_folder)/'metrics.jsonl').read_bytes().splitlines() if line.strip()]
    losses=[{'step':row['step'],'loss':row['loss']} for row in rows if row.get('type')=='run.step']
    if [row['step'] for row in losses]!=list(range(1,len(losses)+1)) or not all(math.isfinite(row['loss']) for row in losses):
        raise ValueError('Recorded update losses are not one finite loss per update in order')
    return losses


def deletion_refused(api,kind,item_id,*,reason,code):
    """Preview a deletion the product must block, then confirm with the preview's own
    token and require the exact refusal. `reason` is 'used_by' or 'working'."""
    path=f'/api/deletions/{kind}/{item_id}';preview=api.call('GET',path)
    if preview.get('blocked') is not True:raise ValueError('Deletion preview is not blocked')
    if reason=='used_by' and not preview.get('used_by'):raise ValueError('Blocked preview names no saved record using it')
    if reason=='working' and not preview.get('working'):raise ValueError('Blocked preview names no working job')
    refusal=api.refused('POST',path,{'token':preview['token']},status=409)
    if (refusal or {}).get('error',{}).get('code')!=code:raise ValueError(f'Deletion refusal code differs from {code}')
    return {'preview':{key:value for key,value in preview.items() if key!='token'},'refusal':refusal['error']}


def deletion_succeeds(api,data,kind,item_id,place):
    """Preview an unblocked deletion, confirm it, and require exactly that folder to be gone."""
    path=f'/api/deletions/{kind}/{item_id}';preview=api.call('GET',path)
    if preview.get('blocked') or preview.get('used_by') or preview.get('working'):raise ValueError('Deletion preview is blocked')
    if [item.get('path') for item in preview.get('items',[])]!=['/'.join(place)]:raise ValueError('Deletion preview lists other places')
    confirmed=api.call('POST',path,{'token':preview['token']})
    if Path(data,*place).exists():raise ValueError('Deleted folder still exists')
    return {'preview':{key:value for key,value in preview.items() if key!='token'},'confirmed':confirmed}


def older_copy_reason(source,asset_id):
    """The source must list the seeded copy and give the older_copy reason for it."""
    if source.get('asset_id')!=asset_id:raise ValueError('Source does not list the seeded older copy')
    reasons=[reason for reason in source.get('reasons',[]) if reason.get('code')=='older_copy']
    if len(reasons)!=1:raise ValueError('Source gives no older_copy reason')
    return reasons[0]


def seed_older_copy(old,data,*,current_revision):
    """Copy one GPT-2 copy made by other GPT-2 code into a stopped acceptance lab, exactly."""
    old=Path(old);name=old.name
    if not re.fullmatch('asset_[0-9a-f]{32}',name):raise ValueError('Older copy folder name differs')
    receipt=json.loads((old/'receipt.json').read_bytes());made_by=receipt['execution']['worker_source_revision']
    if made_by==current_revision:raise ValueError('The copy was made by the current code')
    root=Path(data)/'gpt2-assets'
    if (root/name).exists():raise ValueError('The copy is already present')
    root.mkdir(mode=0o700,exist_ok=True)
    before=inventory(old);shutil.copytree(old,root/name,symlinks=False)
    for path in [root/name,*(root/name).rglob('*')]:path.chmod(0o700 if path.is_dir() else 0o600)
    if inventory(root/name)!=before or inventory(old)!=before:raise ValueError('Seeded older copy differs')
    return {'asset_id':name,'made_by':made_by,'source_id':receipt['info']['source_id'],'inventory':before}


class API:
    """Loopback HTTP with a bounded raw transcript; never follows remote redirects."""
    def __init__(self,port,evidence,server=None):
        self.server=server
        self.base=f'http://127.0.0.1:{port}';self.evidence=evidence;self.sequence=0
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,*args):raise ValueError('Acceptance redirects refused')
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())

    def call(self,method,path,body=None):
        status,value=self.attempt(method,path,body)
        if status!=200:raise ValueError(f'API refused {method} {path}: {status}')
        return value

    def refused(self,method,path,body=None,*,status):
        """A request the product must refuse with exactly `status`; its reason is returned."""
        actual,value=self.attempt(method,path,body)
        if actual!=status:raise ValueError(f'Expected {status} from {method} {path}, got {actual}')
        return value

    def attempt(self,method,path,body=None):
        """One recorded request: (status, parsed body). The transcript is kept whatever the status."""
        if not path.startswith('/api/') or '://' in path:raise ValueError('Local API path required')
        if self.server is not None:self.server.check_identity()
        request=urllib.request.Request(self.base+path,data=None if body is None else canonical(body),method=method,
            headers={'Content-Type':'application/json','Origin':self.base})
        started=time.monotonic()
        try:response=self.opener.open(request,timeout=120)
        except urllib.error.HTTPError as error:response=error
        with response:
            raw=response.read(2*1024*1024+1)
            if len(raw)>2*1024*1024:raise ValueError('Response bound')
            self.sequence+=1
            write(self.evidence/f'http-{self.sequence:06}.json',{'method':method,'path':path,'body':body,
                'status':response.status,'headers':dict(response.headers),'response':raw.decode(),
                'wall_seconds':time.monotonic()-started})
            if response.status==200 and path.startswith(PREFIX) and response.headers.get('Cache-Control')!='no-store':raise ValueError('Missing no-store')
            try:value=json.loads(raw)
            except ValueError:
                if response.status==200:raise
                value=None
            return response.status,value

    def job(self,kind,body):
        body={**body,'operation_id':str(uuid.uuid4()),'confirm_private':True}
        job=self.call('POST',PREFIX+'/'+kind,body)
        deadline=time.monotonic()+1100
        while job['status'] in ('queued','running'):
            if time.monotonic()>deadline:raise TimeoutError('Product job did not settle')
            time.sleep(.25);job=self.call('GET',PREFIX+'/jobs/'+job['job_id']+'?confirm_private=true')
        if job['status']!='complete':raise ValueError('Product job refused: '+json.dumps(job))
        result=job['result']
        if kind!='scan' and result.get('activation_mode')!='isolated_acceptance':raise ValueError('Acceptance label absent')
        if 'available' in result and result['available'] is not True:raise ValueError('Product unavailable')
        return result


class Server:
    """A fresh real application process, with inherited operator settings removed."""
    def __init__(self,installation,python,root,port):
        self.installation,self.python,self.root,self.port=installation,python,root,port
        self.process=None;self.starts=0;self._custody_unconfirmed=False
        self.root_identity=self._root_identity();self.marker=None

    def _root_identity(self):
        result=[]
        for path in (self.root,self.root/'data'):
            node=path.lstat()
            if not stat.S_ISDIR(node.st_mode) or node.st_uid!=os.getuid() or node.st_mode&0o077:raise ValueError('Disposable root identity refused')
            result.append((node.st_dev,node.st_ino,node.st_uid,stat.S_IMODE(node.st_mode)))
        return result

    def _check_root(self):
        if self._root_identity()!=self.root_identity:raise ValueError('Disposable root identity changed')

    def check_identity(self):
        """Bind every API operation to the exact isolated root and still-live child."""
        self._check_root()
        if self.process is None or self.process.poll() is not None:raise ValueError('Server process identity is no longer live')
        opener=API(self.port,self.root/'evidence').opener
        with opener.open(f'http://127.0.0.1:{self.port}/api/system',timeout=2) as response:
            raw=response.read(65537)
            if response.status!=200 or len(raw)>65536:raise ValueError('Server identity response refused')
        value=json.loads(raw)
        if (not isinstance(value,dict) or value.get('network') is not False
                or not isinstance(value.get('data_dir'),str)
                or Path(value['data_dir']).resolve()!=self.root/'data'):
            raise ValueError('Listener identity does not match the disposable isolated app')
        marker_path=self.root/'acceptance.json'
        marker=digest_file(marker_path)
        if self.marker is not None and marker!=self.marker:raise ValueError('Acceptance marker identity changed')
        self._check_root()
        if self.process.poll() is not None:raise ValueError('Server process identity exited during readiness')
        self.marker=marker

    def start(self):
        if self._custody_unconfirmed:raise ValueError('Recorded process or native lock custody is unresolved')
        if self.process is not None:raise ValueError('Server already held')
        self._check_root()
        self.starts+=1
        env={k:v for k,v in os.environ.items() if not k.startswith(('MODELLAB_','HF_','TRANSFORMERS_','PYTHON'))}
        env.update(MODELLAB_GPT2_ACCEPTANCE='1',MODELLAB_DATA=str(self.root/'data'),MODELLAB_NETWORK='0',
            MODELLAB_BIND='127.0.0.1',MODELLAB_THREADS='1',MODELLAB_GPT2_SOURCES_FILE=str(self.root/'sources.json'),
            PYTHONPATH=str(self.installation/'server'),PYTHONDONTWRITEBYTECODE='1')
        code='from modellab.app import create_app; from modellab.__main__ import LabServer; import uvicorn; from pathlib import Path; import sys, signal; signal.signal(signal.SIGTERM, lambda signum, frame: None); LabServer(uvicorn.Config(create_app(Path(sys.argv[1])),host="127.0.0.1",port=int(sys.argv[2]),proxy_headers=False,timeout_graceful_shutdown=3)).run()'
        log=(self.root/'evidence'/f'server-{self.starts}.log').open('xb')
        try:self.process=subprocess.Popen([str(self.python),'-c',code,str(self.root/'data'),str(self.port)],
            cwd=self.installation/'server',env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        finally:log.close()
        deadline=time.monotonic()+90
        while time.monotonic()<deadline:
            if self.process.poll() is not None:raise ValueError('Real app startup failed; inspect server log')
            try:
                self.check_identity()
                return
            except (OSError,urllib.error.URLError):time.sleep(.2)
        raise TimeoutError('Real app startup timeout')

    def close(self):
        if self._custody_unconfirmed:raise ValueError('Recorded process or native lock custody is unresolved')
        if self.process is None:return
        process=self.process
        if process.poll() is None:process.send_signal(signal.SIGTERM)
        try:code=process.wait(timeout=90)
        except subprocess.TimeoutExpired:
            # Retain PID/group and evidence: do not infer child settlement or restart.
            write(self.root/'evidence'/'shutdown-unconfirmed.json',{'pid':process.pid,'confirmed':False})
            raise RuntimeError('Server cleanup unconfirmed; retained ownership needs review')
        if code!=0:self._custody_unconfirmed=True
        write(self.root/'evidence'/f'server-{self.starts}-exit.json',{'pid':process.pid,'returncode':code})
        self.process=None
        if code!=0:raise RuntimeError('Server exited abnormally; do not restart blindly')
        sampler=getattr(self,'_proof_sampler',None)
        if sampler is not None:
            try:sampler.confirm_server_exit(self.starts)
            except BaseException as error:
                self._custody_unconfirmed=True
                write(self.root/'evidence'/f'server-{self.starts}-custody-unconfirmed.json',{'exception_type':type(error).__name__,'confirmed':False,'settlement':sampler.settlement_evidence})
                raise


def probe_native_lock(path=None):
    """Probe only the existing inherited-flock inode, without creating or replacing it."""
    if path is None:path=Path(tempfile.gettempdir())/f'modellab-chat-native-{os.getuid()}.lock'
    fd=os.open(path,os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        node=os.fstat(fd)
        if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1 or node.st_uid!=os.getuid():raise ValueError('Native lock identity differs')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        current=Path(path).lstat()
        if (current.st_dev,current.st_ino)!=(node.st_dev,node.st_ino):raise ValueError('Native lock was replaced')
        value={'device':node.st_dev,'inode':node.st_ino,'acquired_nonblocking':True}
        fcntl.flock(fd,fcntl.LOCK_UN);return value
    finally:os.close(fd)


class Sampler:
    """Sample aggregate bytes/RSS and exact process identities, never watchdog joins."""
    def __init__(self,root,server):
        self.root,self.server=root,server;self.stop=threading.Event();self.error=None
        self.lock=threading.RLock();self.identities={};self.cleanup_error=None;self.settlement_evidence=None
    def sample_once(self):
        import psutil
        with self.lock:
            record={'monotonic':time.monotonic(),'requested_sample_interval_ms':250,**storage_sample(self.root/'data'),
                    'process_identities':[]}
            process=self.server.process
            if process is not None:
                try:
                    parent=psutil.Process(process.pid);children=parent.children(recursive=True)
                    record['parent_rss_bytes']=0;record['children_rss_bytes']=0;record['child_pids']=[]
                    for item,role in [(parent,'server'),*((child,'child') for child in children)]:
                        try:
                            created=item.create_time();rss=item.memory_info().rss
                            identity={'pid':item.pid,'created_at':created,'role':role}
                            self.identities[(item.pid,created)]=role;record['process_identities'].append(identity)
                            record['parent_rss_bytes' if role=='server' else 'children_rss_bytes']+=rss
                            if role=='child':record['child_pids'].append(item.pid)
                        except (psutil.NoSuchProcess,psutil.AccessDenied):record['process_sample_unavailable']=True
                except (psutil.NoSuchProcess,psutil.AccessDenied):record['process_sample_unavailable']=True
            record['available_memory_bytes']=psutil.virtual_memory().available
            self.output.write(canonical(record)+b'\n');self.output.flush()
    def require_sampled_exits(self,timeout=5.):
        import psutil
        if type(timeout) not in (int,float) or not math.isfinite(timeout) or not 0<=timeout<=5:raise ValueError('Settlement wait must be bounded to five seconds')
        with self.lock:
            if not self.identities:raise ValueError('No sampled process identities to confirm')
            identities=[{'pid':pid,'created_at':created,'role':role} for (pid,created),role in self.identities.items()]
            started=time.monotonic();deadline=started+timeout
            while True:
                remaining=[]
                self.settlement_evidence={'timeout_seconds':timeout,'elapsed_seconds':time.monotonic()-started,
                                          'remaining_identities':remaining,'unknown_identities':[]}
                for identity in identities:
                    try:
                        process=psutil.Process(identity['pid'])
                        if process.create_time()==identity['created_at'] and process.is_running():remaining.append(identity)
                    except psutil.ZombieProcess:remaining.append(identity)
                    except psutil.NoSuchProcess:pass
                    except (psutil.AccessDenied,OSError) as error:
                        self.settlement_evidence['unknown_identities'].append(identity)
                        self.settlement_evidence['elapsed_seconds']=time.monotonic()-started
                        raise ValueError('Cannot inspect sampled process identity during settlement') from error
                now=time.monotonic();self.settlement_evidence['elapsed_seconds']=now-started
                if not remaining and (timeout==0 or now<=deadline):
                    return {'sampled_process_identities_exited':True,'identities':identities,
                            'settlement':self.settlement_evidence,
                            'scope':'Only sampled PID/creation identities; unobserved short-lived processes and Python watchdog joins are not established.'}
                if now>=deadline:
                    raise ValueError('Sampled process identity is still live or unconfirmed at settlement timeout')
                time.sleep(min(.05,deadline-now))
    def confirm_server_exit(self,sequence):
        with self.lock:
            if self.server.process is not None:raise ValueError('Server must be reaped before custody evidence')
            if self.error is not None:raise RuntimeError('Evidence sampling failed') from self.error
            if self.cleanup_error is not None:raise RuntimeError('Evidence sampler cleanup failed') from self.cleanup_error
            value=self.require_sampled_exits();value['native_lock']=probe_native_lock();value['server_sequence']=sequence
            with (self.root/'evidence'/f'server-{sequence}-custody.json').open('xb') as output:
                output.write(canonical(value));output.flush();os.fsync(output.fileno())
            return value
    def __enter__(self):
        self.output=(self.root/'evidence'/'resources.jsonl').open('xb');self.server._proof_sampler=self
        def sample():
            try:
                while not self.stop.is_set():self.sample_once();self.stop.wait(.25)
            except BaseException as error:self.error=error
        self.thread=threading.Thread(target=sample,name='acceptance-evidence',daemon=False);self.thread.start();return self
    def __exit__(self,exc_type,exc,traceback):
        try:
            self.stop.set();self.thread.join(5)
            if self.thread.is_alive():raise RuntimeError('Evidence sampler did not settle')
            self.output.close()
            if self.error is not None:raise RuntimeError('Evidence sampling failed') from self.error
        except BaseException as cleanup:
            self.cleanup_error=cleanup.__cause__ or cleanup
            if exc is None:raise
            # Preserve the body's original failure; execute records cleanup separately.
        return False


def wait_run(api,run_id,timeout=1100):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        run=api.call('GET','/api/runs/'+run_id)
        if run['status'] in TERMINAL:return run
        time.sleep(.1)
    raise TimeoutError('Run did not settle')


def saved(api,run):
    lineage=run['config']['gpt2_product']['identity']['lineage_revision']
    return api.call('POST',PREFIX+'/runs/'+run['id']+'/saved',{'expected_revision':lineage,'confirm_private':True})


def start_run(api,prepared,goal):
    return api.call('POST',PREFIX+'/runs',{'preparation_id':prepared['preparation_id'],
        'preparation_revision':prepared['revision'],'steps':goal,'learning_rate':.005,'seed':42,
        'confirm_private':True,'operation_id':str(uuid.uuid4())})


def compare(api,run):
    states=saved(api,run)['states']
    return api.job('compare',{'run_id':run['id'],'zero_revision':states[0]['revision'],'step':states[-1]['step'],
        'expected_revision':states[-1]['revision'],'prompt':'A quiet harbour café\n'})


def scenario(api,server,prepared,source_id,goal):
    uninterrupted=start_run(api,prepared,3);uninterrupted=wait_run(api,uninterrupted['id']);require_goal(uninterrupted,3)
    resumed=start_run(api,prepared,3);deadline=time.monotonic()+900
    while not segment_started(server.root/'data',resumed['id'],0):
        state=api.call('GET','/api/runs/'+resumed['id'])
        if state['status'] in TERMINAL or time.monotonic()>deadline:raise ValueError('Could not observe first update segment')
        time.sleep(.02)
    api.call('POST','/api/runs/'+resumed['id']+'/stop')
    stopped=wait_run(api,resumed['id']);require_stopped(stopped,1)
    original_config=stopped['config'];server.close();server.start()
    with original_absent(server.root,source_id):
        saved(api,stopped)
        api.call('POST','/api/runs/'+stopped['id']+'/continue',{'expected_revision':original_config['gpt2_product']['identity']['lineage_revision'],
            'confirm_private':True,'operation_id':str(uuid.uuid4())})
        resumed=wait_run(api,stopped['id']);require_goal(resumed,3)
        if resumed['config']!=original_config:raise ValueError('Continue changed immutable config')
        comparison=compare(api,resumed)
    equality=[]
    for step in range(4):
        relative=Path('gpt2/checkpoints')/f'step_{step}'/f'step-{step}.safetensors'
        left=named_tensors(server.root/'data/runs'/uninterrupted['id']/relative)
        right=named_tensors(server.root/'data/runs'/resumed['id']/relative)
        if left!=right:raise ValueError('Fresh-process continuation named tensors differ')
        lm=comparable_metadata(checkpoint_parts(server.root/'data/runs'/uninterrupted['id']/relative)[0]['__metadata__'])
        rm=comparable_metadata(checkpoint_parts(server.root/'data/runs'/resumed['id']/relative)[0]['__metadata__'])
        if lm!=rm:raise ValueError('Fresh-process continuation numerical/product metadata differ')
        equality.append({'step':step,'named_tensors':left,'metadata':lm})
    checkpoint_root=server.root/'data/runs'/uninterrupted['id']/'gpt2/checkpoints'
    adamw=reconstruct_first_update(checkpoint_root/'step_0/step-0.safetensors',checkpoint_root/'step_1/step-1.safetensors')
    result={'adamw_reconstruction':adamw,'uninterrupted':uninterrupted,'resumed':resumed,'comparison':comparison,'named_tensor_equality':equality}
    runs=[('uninterrupted',uninterrupted,3),('resumed',resumed,3)]
    if goal==40:
        maximum=start_run(api,prepared,40);maximum=wait_run(api,maximum['id']);require_goal(maximum,40)
        states=saved(api,maximum)
        if len(states['states'])!=41:raise ValueError('Maximum run did not retain all 41 states')
        result.update(maximum=maximum,maximum_saved=states,maximum_comparison=compare(api,maximum))
        runs.append(('maximum',maximum,40))
    result['recipe_v2']=recipe_evidence(server.root/'data',runs)
    return result


def recipe_evidence(data,runs):
    """For each run: every saved state names recipe v2; the gradient norm after clipping
    of every update (from saved moments); each update's recorded loss; segment evidence v2
    with a confirmed sandbox check for every committed step."""
    evidence={}
    for label,run,goal in runs:
        folder=Path(data)/'runs'/run['id']
        recipes={saved_recipe(folder/'gpt2/checkpoints'/f'step_{step}'/f'step-{step}.safetensors')['version'] for step in range(goal+1)}
        losses=update_losses(folder)
        if len(losses)!=goal and label!='resumed':raise ValueError('A loss is missing for an update')
        evidence[label]={'run_id':run['id'],'recipe':RECIPE_V2,'states_checked':goal+1,'recipe_versions':sorted(recipes),
            'clipped_gradient_norms':clipped_gradient_norms(folder/'gpt2/checkpoints',goal),
            'losses':losses,'segment_guards':segment_guards(folder,goal)}
    return evidence


def authored_dataset(api,name='Authored GPT-2 acceptance',line='A different tale of bright boats and calm water. '):
    """Authored independent documents, with Unicode, whitespace and literal EOS."""
    dataset=api.call('POST','/api/datasets',{'name':name,'private':True,'sources':[
        {'type':'text','title':f'Authored document {n}','text':f'Harbour note {n}. A quiet café holds blue lanterns.\n  Boats cross still water. <|endoftext|>\n'+(line*4)} for n in range(12)]})
    dataset_deadline=time.monotonic()+120
    while dataset['status']=='building':
        if time.monotonic()>dataset_deadline:raise TimeoutError('Authored dataset build timeout')
        time.sleep(.2);dataset=api.call('GET','/api/datasets/'+dataset['id'])
    if dataset['status']!='ready':raise ValueError('Authored dataset unavailable')
    return dataset


def execute(args):
    installation=Path(args.installation).resolve();freeze=frozen_sources(installation)
    root=new_workspace();write(root/'evidence'/'frozen-before.json',freeze)
    originals={};configured=[]
    for source_id,path in [('development',args.development),('standard',args.standard)]:
        source=Path(path).resolve();originals[source_id]=(source,inventory(source))
        shutil.copytree(source,root/'sources'/source_id,symlinks=False)
        if inventory(root/'sources'/source_id)!=originals[source_id][1]:raise ValueError('Disposable source copy differs')
        configured.append(dict(id=source_id,label='Authored '+source_id,path=str(root/'sources'/source_id),private=True,
            licence='Locally authored acceptance fixture',provenance='Authored random fixture; not pretrained; no quality claim'))
    write(root/'sources.json',configured);(root/'sources.json').chmod(0o600)
    write(root/'evidence'/'originals-before.json',{key:value[1] for key,value in originals.items()})
    server=Server(installation,Path(args.python).absolute(),root,args.port);api=API(args.port,root/'evidence',server=server)
    result={'activation_mode':'isolated_acceptance','acceptance_complete':False,'outstanding':REQUIRED_FOLLOWUP,'workspace':str(root)}
    print(str(root),flush=True)
    sampler=None
    try:
        server.start()
        with Sampler(root,server) as sampler:
            dataset=authored_dataset(api)
            for source in api.call('GET',PREFIX+'/sources'):
                scan=api.job('scan',{'source_id':source['source_id'],'expected_config_revision':source['config_revision']})
                asset=api.job('admit',{'source_id':source['source_id'],'scan_id':scan['scan_id'],'expected_source_revision':scan['source_revision']})
                owned_base=inventory(root/'data/gpt2-assets'/asset['asset_id']/'base')
                prepared=api.job('prepare',{'asset_id':asset['asset_id'],'asset_revision':asset['revision'],
                    'dataset_id':dataset['id'],'expected_dataset_revision':dataset['fingerprint']})
                result[source['source_id']]=scenario(api,server,prepared,source['source_id'],40 if source['source_id']=='standard' else 3)
                if inventory(root/'data/gpt2-assets'/asset['asset_id']/'base')!=owned_base:raise ValueError('Owned frozen base changed')
                result[source['source_id']]['owned_base_before_after']=owned_base
    except BaseException as error:
        result['execution_error']={'type':type(error).__name__,'message':str(error)[:1024]}
        raise
    finally:
        cleanup=getattr(sampler,'cleanup_error',None)
        if cleanup is not None:result['sampler_cleanup_error']={'type':type(cleanup).__name__,'message':str(cleanup)[:1024]}
        try:server.close()
        except BaseException as error:
            result['custody_error']={'type':type(error).__name__,'message':str(error)[:1024]}
            raise
        finally:
            after=frozen_sources(installation);write(root/'evidence'/'frozen-after.json',after)
            result['recorded_receipts']=collect_receipts(root/'data',root/'evidence')
            current={key:inventory(value[0]) for key,value in originals.items()}
            write(root/'evidence'/'originals-after.json',current);write(root/'evidence'/'result.json',result)
            if after!=freeze or current!={key:value[1] for key,value in originals.items()}:raise ValueError('Frozen sources or original fixture changed')
    result['profile_rules']=profile_rules(root/'data')
    result['api_scenarios_complete']=True
    result['browser_handoff']={'data_root':str(root/'data'),'sources_file':str(root/'sources.json'),'port':args.port,
        'activation_mode':'isolated_acceptance','note':'Server has exited. Restart exact frozen installation and marker; retain private consent. Independent browser review remains outstanding.'}
    write(root/'evidence'/'result.json',result)
    return 0


def _source(api,source_id):
    found=[item for item in api.call('GET',PREFIX+'/sources') if item['source_id']==source_id]
    if len(found)!=1:raise ValueError('Configured source missing')
    return found[0]


def _run_slot_held(api,run_id):
    run=api.call('GET','/api/runs/'+run_id)
    if run['status'] in TERMINAL:raise ValueError('The run ended before the refusal was observed')
    return run['status']


def execute_upgrade(args):
    """An older copy, then deletion, in a lab of its own (development model only).

    A GPT-2 copy made by other GPT-2 code is placed in the stopped lab; the lab must list it
    with the older_copy reason. It is deleted through the shared preview and confirmation,
    and the model is admitted again, prepared twice and trained to 3. While that run holds
    the model slot, deleting the unused preparation and the copy is refused as busy; once
    it has finished, deleting the copy and the run's preparation is refused because saved
    records name them, and deleting the unused preparation succeeds."""
    installation=Path(args.installation).resolve();freeze=frozen_sources(installation)
    root=new_workspace();write(root/'evidence'/'frozen-before.json',freeze)
    source=Path(args.development).resolve();original=inventory(source)
    shutil.copytree(source,root/'sources'/'development',symlinks=False)
    if inventory(root/'sources'/'development')!=original:raise ValueError('Disposable source copy differs')
    write(root/'sources.json',[dict(id='development',label='Authored development',path=str(root/'sources'/'development'),private=True,
        licence='Locally authored acceptance fixture',provenance='Authored random fixture; not pretrained; no quality claim')])
    (root/'sources.json').chmod(0o600)
    write(root/'evidence'/'originals-before.json',{'development':original})
    server=Server(installation,Path(args.python).absolute(),root,args.port);api=API(args.port,root/'evidence',server=server)
    result={'activation_mode':'isolated_acceptance','scenario':'older copy and deletion','acceptance_complete':False,'workspace':str(root)}
    print(str(root),flush=True);sampler=None
    try:
        server.start()  # the acceptance marker needs an empty data folder at the first start
        with Sampler(root,server) as sampler:
            server.close()
            seeded=seed_older_copy(args.older_copy,root/'data',current_revision=freeze['source_revision'])
            write(root/'evidence'/'older-copy-seeded.json',seeded);result['seeded']={k:v for k,v in seeded.items() if k!='inventory'}
            server.start()
            listed=_source(api,'development')
            result['older_copy']={'source':listed,'reason':older_copy_reason(listed,seeded['asset_id']),
                                  'catalogue':api.call('GET','/api/deletions/gpt2-copy')}
            result['older_copy_deleted']=deletion_succeeds(api,root/'data','gpt2-copy',seeded['asset_id'],('gpt2-assets',seeded['asset_id']))
            listed=_source(api,'development')
            if listed.get('asset_id') is not None or listed.get('status')!='not_admitted' or listed.get('reasons'):
                raise ValueError('The source still lists the deleted copy')
            result['after_older_copy']=listed
            dataset=authored_dataset(api);spare_dataset=authored_dataset(api,'Authored GPT-2 spare','Gulls circle the old pier at dawn. ')
            scan=api.job('scan',{'source_id':'development','expected_config_revision':listed['config_revision']})
            asset=api.job('admit',{'source_id':'development','scan_id':scan['scan_id'],'expected_source_revision':scan['source_revision']})
            owned_base=inventory(root/'data/gpt2-assets'/asset['asset_id']/'base')
            prepared=api.job('prepare',{'asset_id':asset['asset_id'],'asset_revision':asset['revision'],
                'dataset_id':dataset['id'],'expected_dataset_revision':dataset['fingerprint']})
            spare=api.job('prepare',{'asset_id':asset['asset_id'],'asset_revision':asset['revision'],
                'dataset_id':spare_dataset['id'],'expected_dataset_revision':spare_dataset['fingerprint']})
            run=start_run(api,prepared,3)
            busy={'status_before':_run_slot_held(api,run['id'])}
            # Confirm first takes the heavy model slot (deletion_model_kinds._custody); while the
            # run holds it the slot's own refusal comes back (training/auxiliary.py: training_busy).
            busy['preparation']=deletion_refused(api,'gpt2-preparation',spare['preparation_id'],reason='working',code='training_busy')
            busy['copy']=deletion_refused(api,'gpt2-copy',asset['asset_id'],reason='working',code='training_busy')
            busy['status_after']=_run_slot_held(api,run['id']);result['refused_while_in_use']=busy
            finished=wait_run(api,run['id']);require_goal(finished,3)
            result['refused_while_named']={
                'copy':deletion_refused(api,'gpt2-copy',asset['asset_id'],reason='used_by',code='deletion_in_use'),
                'preparation':deletion_refused(api,'gpt2-preparation',prepared['preparation_id'],reason='used_by',code='deletion_in_use')}
            result['spare_preparation_deleted']=deletion_succeeds(api,root/'data','gpt2-preparation',spare['preparation_id'],
                                                                  ('gpt2-preparations',spare['preparation_id']))
            if len(saved(api,finished)['states'])!=4:raise ValueError('The run lost a saved state')
            result['run']=finished;result['recipe_v2']=recipe_evidence(root/'data',[('upgrade',finished,3)])
            if inventory(root/'data/gpt2-assets'/asset['asset_id']/'base')!=owned_base:raise ValueError('Owned frozen base changed')
            result['owned_base_before_after']=owned_base
    except BaseException as error:
        result['execution_error']={'type':type(error).__name__,'message':str(error)[:1024]};raise
    finally:
        try:server.close()
        except BaseException as error:
            result['custody_error']={'type':type(error).__name__,'message':str(error)[:1024]};raise
        finally:
            after=frozen_sources(installation);write(root/'evidence'/'frozen-after.json',after)
            result['recorded_receipts']=collect_receipts(root/'data',root/'evidence')
            current=inventory(source);write(root/'evidence'/'originals-after.json',{'development':current})
            write(root/'evidence'/'result.json',result)
            if after!=freeze or current!=original:raise ValueError('Frozen sources or original fixture changed')
    result['profile_rules']=profile_rules(root/'data');result['upgrade_scenario_complete']=True
    write(root/'evidence'/'result.json',result)
    return 0


def replay_updates(installation,workspace,run_id,output):
    """Replay a run's updates outside the sandbox with the product's own recipe code, from
    its saved step 0, saving each state and requiring it to equal the run's saved state at
    that step tensor for tensor (moments, counters and RNG included) with the same metadata.
    This gives what no saved record holds: each update's gradient norm before clipping.
    It is the product's code run again, not an independent implementation."""
    root=Path(workspace).resolve();run=root/'data/runs'/run_id;checkpoints=run/'gpt2/checkpoints'
    identity=json.loads((run/'config.json').read_bytes())['config']['gpt2_product']['identity']
    sys.path.insert(0,str(Path(installation).resolve()/'examples/standard_tools'))
    from gpt2_product.supervision import POLICY
    from gpt2_product.admission import inspect_product_base
    from gpt2_product.training import Training
    from gpt2_product.execution import strict_json
    from gpt2_tuning.checkpoint import CheckpointReceipt
    base_folder=root/'data/gpt2-assets'/identity['asset_id']/'base';before=inventory(base_folder)
    started=time.monotonic();base=inspect_product_base(base_folder,policy=POLICY)
    body=strict_json((run/'gpt2/preparation.json').read_bytes())
    zero=checkpoints/'step_0/step-0.safetensors';record=digest_file(zero)
    training=Training.restore(base,body,identity,CheckpointReceipt(zero,record['sha256'],record['length'],0),source_revision=identity['source_revision'])
    output=Path(output);output.mkdir(mode=0o700);rows=[]
    for step in range(1,identity['goal']+1):
        update=training.update();written=training.save(output/f'step-{step}.safetensors')
        expected=checkpoints/f'step_{step}'/f'step-{step}.safetensors'
        if (named_tensors(written.path)!=named_tensors(expected)
                or checkpoint_parts(written.path)[0]['__metadata__']!=checkpoint_parts(expected)[0]['__metadata__']):
            raise ValueError(f'Replayed state {step} differs from the saved state')
        rows.append({'step':step,'loss':update.loss,'gradient_norm_before_clip':update.math['gradient_norm'],
                     'clipped':update.math['clipped'],'windows':list(update.windows),'targets':update.targets,
                     'file_sha256_equal':written.sha256==digest_file(expected)['sha256']})
    if inventory(base_folder)!=before:raise ValueError('Owned base changed during replay')
    value={'run_id':run_id,'goal':identity['goal'],'updates':rows,'clip_norm':RECIPE_V2['gradient_clip_norm'],
           'clipped_updates':sum(row['clipped'] for row in rows),'wall_seconds':time.monotonic()-started,
           'scope':'Product recipe code replayed outside the sandbox from saved step 0; every state equal to the saved one'}
    write(output/'replay.json',value);return value


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('plan');run=sub.add_parser('run')
    run.add_argument('--execute',action='store_true');run.add_argument('--installation',required=True)
    run.add_argument('--python',required=True);run.add_argument('--standard',required=True);run.add_argument('--development',required=True)
    run.add_argument('--port',type=int,default=8397)
    upgrade=sub.add_parser('upgrade')
    upgrade.add_argument('--execute',action='store_true');upgrade.add_argument('--installation',required=True)
    upgrade.add_argument('--python',required=True);upgrade.add_argument('--development',required=True)
    upgrade.add_argument('--older-copy',required=True,help='An asset_<hex> folder made by other GPT-2 code (read only)')
    upgrade.add_argument('--port',type=int,default=8397)
    replay=sub.add_parser('replay')
    for name in ('installation','workspace','run','output'):replay.add_argument('--'+name,required=True)
    args=parser.parse_args(argv)
    if args.command=='plan':
        print(json.dumps({'launches_models':False,'execution':'Explicit run --execute after root freezes and authorises native lane',
            'scenarios':['private source scan/admit/prepare','goal3 uninterrupted','goal3 Stop1, fresh server Continue','goal40/all41 standard','saved comparison/original copy absent'],
            'outstanding':REQUIRED_FOLLOWUP},indent=2));return 0
    if args.command=='replay':
        print(json.dumps(replay_updates(args.installation,args.workspace,args.run,args.output),indent=1));return 0
    if not args.execute:parser.error(args.command+' requires explicit --execute after native lane authorisation')
    if not 1024<=args.port<=65535:parser.error('Use a dedicated unprivileged loopback port')
    return execute(args) if args.command=='run' else execute_upgrade(args)


if __name__=='__main__':raise SystemExit(main())
