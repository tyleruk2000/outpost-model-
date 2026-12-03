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


class API:
    """Loopback HTTP with a bounded raw transcript; never follows remote redirects."""
    def __init__(self,port,evidence,server=None):
        self.server=server
        self.base=f'http://127.0.0.1:{port}';self.evidence=evidence;self.sequence=0
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,*args):raise ValueError('Acceptance redirects refused')
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())

    def call(self,method,path,body=None):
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
            if response.status!=200:raise ValueError(f'API refused {method} {path}: {response.status}')
            if path.startswith(PREFIX) and response.headers.get('Cache-Control')!='no-store':raise ValueError('Missing no-store')
            return json.loads(raw)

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
    if goal==40:
        maximum=start_run(api,prepared,40);maximum=wait_run(api,maximum['id']);require_goal(maximum,40)
        states=saved(api,maximum)
        if len(states['states'])!=41:raise ValueError('Maximum run did not retain all 41 states')
        result.update(maximum=maximum,maximum_saved=states,maximum_comparison=compare(api,maximum))
    return result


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
            # Authored independent documents, with Unicode, whitespace and literal EOS.
            dataset=api.call('POST','/api/datasets',{'name':'Authored GPT-2 acceptance','private':True,'sources':[
                {'type':'text','title':f'Authored document {n}','text':f'Harbour note {n}. A quiet café holds blue lanterns.\n  Boats cross still water. <|endoftext|>\n'+('A different tale of bright boats and calm water. '*4)} for n in range(12)]})
            dataset_deadline=time.monotonic()+120
            while dataset['status']=='building':
                if time.monotonic()>dataset_deadline:raise TimeoutError('Authored dataset build timeout')
                time.sleep(.2);dataset=api.call('GET','/api/datasets/'+dataset['id'])
            if dataset['status']!='ready':raise ValueError('Authored dataset unavailable')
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
    result['api_scenarios_complete']=True
    result['browser_handoff']={'data_root':str(root/'data'),'sources_file':str(root/'sources.json'),'port':args.port,
        'activation_mode':'isolated_acceptance','note':'Server has exited. Restart exact frozen installation and marker; retain private consent. Independent browser review remains outstanding.'}
    write(root/'evidence'/'result.json',result)
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('plan');run=sub.add_parser('run')
    run.add_argument('--execute',action='store_true');run.add_argument('--installation',required=True)
    run.add_argument('--python',required=True);run.add_argument('--standard',required=True);run.add_argument('--development',required=True)
    run.add_argument('--port',type=int,default=8397)
    args=parser.parse_args(argv)
    if args.command=='plan':
        print(json.dumps({'launches_models':False,'execution':'Explicit run --execute after root freezes and authorises native lane',
            'scenarios':['private source scan/admit/prepare','goal3 uninterrupted','goal3 Stop1, fresh server Continue','goal40/all41 standard','saved comparison/original copy absent'],
            'outstanding':REQUIRED_FOLLOWUP},indent=2));return 0
    if not args.execute:parser.error('run requires explicit --execute after native lane authorisation')
    if not 1024<=args.port<=65535:parser.error('Use a dedicated unprivileged loopback port')
    return execute(args)


if __name__=='__main__':raise SystemExit(main())
