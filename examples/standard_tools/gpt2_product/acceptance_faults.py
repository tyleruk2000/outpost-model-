"""Resumable disposable Task9 fault proof, never product activation or approval.

All actions require an existing isolated acceptance workspace and frozen source
identity. Filesystem faults are explicit, narrow and journalled. No clocks,
policy, memory-pressure readings or production methods are replaced.

Stages, in order: deadline, resource, corrupt, publication, finish; forced is
independent (it starts its own run). Each runs once per case; finish may send up to
FINISH_CONTINUES Continues, each journalled, while the previous one ended for its
time limit or a memory stop having committed more steps.

Why the storage stage waits for a quiet pause (6 December 2026). A pause takes
effect at the next segment boundary, but the run reads "paused" at once. A
segment already past that boundary writes no launch.json until it has copied
its ~500 MB of inputs, so "paused, and every launched child has exited" did not
mean "no segment in flight". In both earlier runs the pad was made while the
next segment was copying: its early reservation checks (server check_storage,
supervision.py ProductWorker.__init__) had already passed without the pad, and
the last check before launch refused after the copy. The product was right;
the runner placed the pad too early. resource_case now waits until every
constructor owner of the attempt is terminal, every job has its receipt and
nothing changes for QUIET_SECONDS, then places the pad, so the refusal comes
from the first check after Resume, before any copy. It proves "no launch" from
the constructor terminals (registered_without_launch, launch_attempted false),
the supervisor receipts (return_code null) and the sampled process table, not
from launch.json files, which the product writes before its last storage check.
"""
from contextlib import contextmanager
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import threading
import time
import uuid

from . import acceptance as base


def _sha(value):return hashlib.sha256(base.canonical(value)).hexdigest()
def _stamp(node):return (node.st_dev,node.st_ino,node.st_size,node.st_mtime_ns,node.st_ctime_ns)


class Directory:
    """Hold every no-follow ancestor and refuse a path replacement before writes."""
    def __init__(self,path):
        self.path=Path(path).absolute();self.fds=[]
        fd=os.open('/',os.O_RDONLY|os.O_DIRECTORY);self.fds.append(('/',fd,os.fstat(fd)))
        try:
            for part in self.path.parts[1:]:
                fd=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
                self.fds.append((part,fd,os.fstat(fd)))
            self.fd=fd
            if os.fstat(fd).st_uid!=os.getuid():raise ValueError('Foreign disposable directory')
        except BaseException:self.close();raise
    def recheck(self):
        for index,(name,fd,before) in enumerate(self.fds):
            current=os.stat('/',follow_symlinks=False) if index==0 else os.stat(name,dir_fd=self.fds[index-1][1],follow_symlinks=False)
            if not stat.S_ISDIR(current.st_mode) or (current.st_dev,current.st_ino)!=(before.st_dev,before.st_ino):raise ValueError('Directory identity changed')
    def close(self):
        for _,fd,_ in reversed(self.fds):os.close(fd)
        self.fds=[]
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


class Journal:
    """Exclusive immutable records form a canonical hash chain bound to one case."""
    def __init__(self,folder,binding,check):
        self.folder=folder;self.binding=binding;self.check=check;self.records=[];self.reload()
    def reload(self):
        previous=None;records=[]
        for index,path in enumerate(sorted(self.folder.glob('[0-9]*.json')),1):
            if path.name!=f'{index:06}.json':raise ValueError('Journal sequence differs')
            raw=path.read_bytes();value=json.loads(raw)
            if (raw!=base.canonical(value) or set(value)!={'sequence','binding','previous','event','value','monotonic'}
                    or value['sequence']!=index or value['binding']!=self.binding or value['previous']!=previous):raise ValueError('Journal identity differs')
            previous=hashlib.sha256(raw).hexdigest();records.append(value)
        self.records=records;self.previous=previous
    def append(self,event,value):
        self.check();self.reload()
        record={'sequence':len(self.records)+1,'binding':self.binding,'previous':self.previous,
                'event':event,'value':value,'monotonic':time.monotonic()}
        raw=base.canonical(record)
        if len(raw)>4*1024*1024:raise ValueError('Journal record bound')
        with Directory(self.folder) as folder:
            self.check();folder.recheck()
            fd=os.open(f'{record["sequence"]:06}.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=folder.fd)
            with os.fdopen(fd,'wb') as output:output.write(raw);output.flush();os.fsync(output.fileno())
            os.fsync(folder.fd)
        self.reload();return record
    def latest(self,event):
        return next((record['value'] for record in reversed(self.records) if record['event']==event),None)


class ResumedServer(base.Server):
    """Continue unique server evidence numbers rather than overwriting prior exits."""
    def __init__(self,*args):
        super().__init__(*args)
        self.starts=max((int(match[1]) for path in (self.root/'evidence').iterdir()
                        if (match:=re.fullmatch(r'server-(\d+)(?:-exit\.json|\.log)',path.name))),default=0)
        if self.starts:
            path=self.root/'evidence'/f'server-{self.starts}-exit.json'
            if not path.is_file() or json.loads(path.read_bytes()).get('returncode')!=0:raise ValueError('Prior server exit is unconfirmed')
        self.marker=base.digest_file(self.root/'acceptance.json') if (self.root/'acceptance.json').exists() else None


class ResumedAPI(base.API):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.sequence=max((int(match[1]) for path in self.evidence.iterdir()
                          if (match:=re.fullmatch(r'http-(\d+)\.json',path.name))),default=0)



class EvidenceSampler:
    """Sample real PID/creation identities and aggregate bytes; never infer watchdog joins."""
    def __init__(self,folder,data,server,check):
        self.path=folder/('process-resources-'+uuid.uuid4().hex+'.jsonl');self.data=data;self.server=server;self.check=check
        self.stop=threading.Event();self.lock=threading.Lock();self.identities={};self.error=None;self.settlement_evidence=None
    def sample_once(self):
        import psutil
        self.check();value={'monotonic':time.monotonic(),'requested_interval_ms':250,**base.storage_sample(self.data),'processes':[]}
        parent=self.server.process
        if parent is not None:
            try:
                process=psutil.Process(parent.pid)
                for item in [process,*process.children(recursive=True)]:
                    try:
                        created=item.create_time();memory=item.memory_info().rss
                        value['processes'].append({'pid':item.pid,'created_at':created,'rss_bytes':memory,'server':item.pid==parent.pid})
                        self.identities[(item.pid,created)]=item.pid==parent.pid
                    except psutil.NoSuchProcess:continue
            except psutil.NoSuchProcess:pass
        value['available_memory_bytes']=psutil.virtual_memory().available
        value['simultaneous_sampled_rss_bytes']=sum(item['rss_bytes'] for item in value['processes'])
        with self.lock:self.output.write(base.canonical(value)+b'\n');self.output.flush()
    def __enter__(self):
        self.check();self.output=self.path.open('xb')
        def loop():
            try:
                while not self.stop.is_set():self.sample_once();self.stop.wait(.25)
            except BaseException as error:self.error=error
        self.thread=threading.Thread(target=loop,name='fault-proof-sampler',daemon=False);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join(5)
        if self.thread.is_alive():raise RuntimeError('Fault evidence sampler did not settle')
        self.output.close()
        if self.error is not None:raise RuntimeError('Fault evidence sampling failed') from self.error
    def require_recorded_exits(self,timeout=5.):
        import psutil
        if type(timeout) not in (int,float) or not math.isfinite(timeout) or not 0<=timeout<=5:raise ValueError('Settlement wait must be bounded to five seconds')
        if not self.identities:raise ValueError('No sampled process identities to confirm')
        identities=[{'pid':pid,'created_at':created,'server':server} for (pid,created),server in self.identities.items()]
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
                return {'identities':identities,'settlement':self.settlement_evidence,
                        'scope':'All sampled exact process identities exited; no inference about unobserved children or watchdog threads'}
            if now>=deadline:raise ValueError('Recorded process identity remains live or unconfirmed at settlement timeout')
            time.sleep(min(.05,deadline-now))


class SparsePad:
    """One exact sparse logical-byte fault, removed only if its identity still matches."""
    def __init__(self,output,check,*,size=1024**3+1):
        if type(size)is not int or not 1<=size<=1024**3+1:raise ValueError('Sparse fault bound')
        self.output,self.check,self.size=output,check,size;self.name='acceptance-resource-pad-'+uuid.uuid4().hex+'.bin'
        self.folder=None;self.fd=None
    def __enter__(self):
        self.check();self.folder=Directory(self.output);self.folder.recheck()
        self.fd=os.open(self.name,os.O_RDWR|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.folder.fd)
        try:
            self.check();os.ftruncate(self.fd,self.size);os.fsync(self.fd);node=os.fstat(self.fd);self.identity=_stamp(node)
            self.record={'name':self.name,'identity':list(self.identity),'size':node.st_size,'allocated_bytes':node.st_blocks*512}
            return self
        except BaseException:self._close();raise
    def _close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None
        if self.folder is not None:self.folder.close();self.folder=None
    def __exit__(self,*args):
        try:
            self.check();self.folder.recheck();node=os.stat(self.name,dir_fd=self.folder.fd,follow_symlinks=False)
            if _stamp(node)!=self.identity or _stamp(os.fstat(self.fd))!=self.identity:raise ValueError('Sparse fault identity changed; retained')
            os.unlink(self.name,dir_fd=self.folder.fd);os.fsync(self.folder.fd)
        finally:self._close()


class CorruptOwnedBase:
    """Swap only a disposable owned weights file; preserve the original inode for restoration."""
    def __init__(self,folder,archive,check):
        self.folder_path,self.archive_path,self.check=folder,archive,check
        self.name='model.safetensors';self.token=uuid.uuid4().hex;self.backup='original-'+self.token;self.changed='corrupt-'+self.token
        self.folder=self.archive=None
    def __enter__(self):
        self.check();self.folder=Directory(self.folder_path);self.archive=Directory(self.archive_path)
        try:
            self.original=base.digest_file(self.folder_path/self.name)
            src=os.open(self.name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=self.folder.fd)
            self.original_identity=_stamp(os.fstat(src))
            dst=os.open(self.changed,os.O_RDWR|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.archive.fd)
            with os.fdopen(src,'rb') as source,os.fdopen(dst,'w+b') as output:
                length=struct.unpack('<Q',source.read(8))[0]
                if not 2<=length<=1024*1024 or length+8>=self.original['length']:raise ValueError('Known weights payload required')
                source.seek(0)
                while chunk:=source.read(1024*1024):output.write(chunk)
                output.seek(8+length);value=output.read(1);output.seek(8+length);output.write(bytes([value[0]^1]));output.flush();os.fsync(output.fileno())
            self.corrupt=base.digest_file(self.archive_path/self.changed)
            self.check();self.folder.recheck();self.archive.recheck()
            if (base.digest_file(self.folder_path/self.name)!=self.original or _stamp(os.stat(self.name,dir_fd=self.folder.fd,follow_symlinks=False))!=self.original_identity):raise ValueError('Original weights changed before fault')
            os.rename(self.name,self.backup,src_dir_fd=self.folder.fd,dst_dir_fd=self.archive.fd)
            os.rename(self.changed,self.name,src_dir_fd=self.archive.fd,dst_dir_fd=self.folder.fd)
            self.corrupt_identity=_stamp(os.stat(self.name,dir_fd=self.folder.fd,follow_symlinks=False))
            self.backup_identity=_stamp(os.stat(self.backup,dir_fd=self.archive.fd,follow_symlinks=False))
            self.record={'file':self.name,'backup':self.backup,'original':self.original,'corrupt':self.corrupt,
                         'corrupt_identity':list(self.corrupt_identity),'payload_offset':8+length}
            os.fsync(self.folder.fd);os.fsync(self.archive.fd);return self
        except BaseException:self._close();raise
    def _close(self):
        if self.folder:self.folder.close();self.folder=None
        if self.archive:self.archive.close();self.archive=None
    def __exit__(self,*args):
        try:
            self.check();self.folder.recheck();self.archive.recheck()
            if (_stamp(os.stat(self.name,dir_fd=self.folder.fd,follow_symlinks=False))!=self.corrupt_identity
                    or base.digest_file(self.folder_path/self.name)!=self.corrupt
                    or base.digest_file(self.archive_path/self.backup)!=self.original
                    or _stamp(os.stat(self.backup,dir_fd=self.archive.fd,follow_symlinks=False))!=self.backup_identity):raise ValueError('Fault identity changed; original retained for reviewed recovery')
            os.rename(self.name,self.changed,src_dir_fd=self.folder.fd,dst_dir_fd=self.archive.fd)
            os.rename(self.backup,self.name,src_dir_fd=self.archive.fd,dst_dir_fd=self.folder.fd)
            os.fsync(self.folder.fd);os.fsync(self.archive.fd)
            if base.digest_file(self.folder_path/self.name)!=self.original:raise ValueError('Original restoration differs')
        finally:self._close()


QUIET_SECONDS=5.


def constructor_records(operation_dir):
    """Owner ID to its claim, child binding and terminal record (None when absent)."""
    result={}
    for path in Path(operation_dir).glob('constructor-*.json'):
        match=re.fullmatch(r'constructor-([0-9a-f]{32})(-child|-terminal)?\.json',path.name)
        if match is None:continue
        entry=result.setdefault(match[1],{'claim':None,'child':None,'terminal':None})
        entry[{None:'claim','-child':'child','-terminal':'terminal'}[match[2]]]=json.loads(path.read_bytes())
    return result


def operation_state(operation_dir):
    """Which constructor owners are terminal and which jobs have a supervisor receipt."""
    owners=constructor_records(operation_dir)
    jobs={path.name:(path/'supervisor.json').is_file() for path in Path(operation_dir).glob('gpt2-worker-*') if path.is_dir()}
    return {'owners':{owner:record['terminal'] is not None for owner,record in sorted(owners.items())},'jobs':dict(sorted(jobs.items()))}


def state_settled(state):
    return all(state['owners'].values()) and all(state['jobs'].values())


def sampled_identities(samples_path):
    """(monotonic, set of non-server (pid, creation time)) per sample."""
    rows=[]
    for line in Path(samples_path).read_bytes().splitlines():
        value=json.loads(line)
        rows.append((value['monotonic'],{(item['pid'],item['created_at']) for item in value['processes'] if not item['server']}))
    return rows


def require_no_launch_after(operation_dir,before,samples_path,after_monotonic):
    """Prove that nothing was launched in this operation after `after_monotonic`.

    Every constructor owner registered since `before` (an operation_state) must
    be terminal as registered_without_launch, launch_attempted false and return
    code null, and its job's supervisor receipt (if a job was made) must record
    no child; every new job must belong to such an owner; and no process identity
    other than the server may appear in the samples after the moment that was not
    already there before it (samples are 250 ms apart, so a child that lived for
    less than that could be missed; a product child lives for seconds).
    """
    owners=constructor_records(operation_dir);new={owner:record for owner,record in owners.items() if owner not in before['owners']}
    children=set();evidence=[]
    for owner,record in sorted(new.items()):
        terminal=record['terminal']
        if terminal is None:raise ValueError('A constructor owner registered after the fault is not terminal')
        if (terminal.get('outcome')!='registered_without_launch' or terminal.get('launch_attempted') is not False
                or terminal.get('return_code') is not None or terminal.get('constructor_finished') is not True):
            raise ValueError('A constructor owner registered after the fault launched or is unsettled')
        child=terminal.get('child');supervisor=None
        if child is not None:
            children.add(child['name'])
            supervisor=json.loads((Path(operation_dir)/child['name']/'supervisor.json').read_bytes())
            if (supervisor.get('return_code') is not None or supervisor.get('child_exit_confirmed') is not False
                    or supervisor.get('signal_outcome') is not None):raise ValueError('Never-launched supervisor receipt records a child')
        evidence.append({'owner_id':owner,'outcome':terminal['outcome'],'launch_attempted':False,'return_code':None,
                         'child':child,'supervisor_return_code':None if supervisor is None else supervisor.get('return_code')})
    jobs={path.name for path in Path(operation_dir).glob('gpt2-worker-*') if path.is_dir()}
    if jobs-set(before['jobs'])-children:raise ValueError('A job made after the fault has no never-launched owner')
    rows=sampled_identities(samples_path)
    earlier=set().union(*(ids for when,ids in rows if when<after_monotonic))
    later=[(when,ids) for when,ids in rows if when>=after_monotonic]
    if not later:raise ValueError('No process sample covers the period after the fault')
    appeared=set().union(*(ids for _,ids in later))-earlier
    if appeared:raise ValueError('A new process identity was sampled after the fault')
    return {'new_owners':evidence,'new_jobs':sorted(jobs-set(before['jobs'])),'samples_after':len(later),
            'first_sample_after':later[0][0],'last_sample_after':later[-1][0]}


def _quiet_pause(work,binding,operation,*,quiet=None,timeout=180.):
    """Wait until the paused attempt has no segment in flight, then snapshot it."""
    quiet=QUIET_SECONDS if quiet is None else quiet
    folder=work.data/'gpt2-work'/operation;deadline=time.monotonic()+timeout;last=None;since=None
    while time.monotonic()<deadline:
        run=work.run(binding['run_id']);work.check_run(run,binding)
        if run['status']!='paused':raise ValueError('Run left the pause before the fault')
        state=operation_state(folder);current=(state,run['checkpoints'])
        now=time.monotonic()
        if not state_settled(state) or current!=last:last=current;since=now if state_settled(state) else None
        elif since is not None and now-since>=quiet:
            prefix=work.prefix(run);attempt=closed_attempt(work.data,run['id'],operation)
            work.journal.append('paused-quiet',{'run':run,'prefix':prefix,'operation_state':state,'quiet_seconds':now-since})
            return run,prefix,attempt,state
        time.sleep(.25)
    raise TimeoutError('The paused attempt did not become quiet')


def require_idle(system):
    if system.get('activity',{}).get('busy') is not False:raise ValueError('Actual shared cleanup is not idle')


def require_prefix(before,after):
    if any(after.get(key)!=value for key,value in before.items()):raise ValueError('Committed prefix changed')


def run_binding(run):
    identity=run['config']['gpt2_product']['identity']
    if (run['kind']!='gpt2_lora' or not re.fullmatch('[0-9a-f]{12}',run['id']) or identity['run_id']!=run['id']
            or not re.fullmatch('[0-9a-f]{64}',identity['lineage_revision']) or type(identity['goal'])is not int
            or identity['goal']!=40 or run['config']['steps']!=40):raise ValueError('Exact original goal40 lineage required')
    return {'run_id':run['id'],'lineage_revision':identity['lineage_revision'],'goal':40,'config':run['config']}


def closed_attempt(data,run_id,operation_id=None):
    groups={}
    for path in (data/'gpt2-work').glob('*/gpt2-worker-*/launch.json'):
        launch=json.loads(path.read_bytes());op=launch.get('operation',{})
        if op.get('mode')!='train' or op.get('training',{}).get('run_id')!=run_id:continue
        budget=launch['session_budget'];session=budget['session_id']
        if operation_id is not None and session!=operation_id.replace('-',''):continue
        if budget['deadline_monotonic']-budget['started_monotonic']!=900:raise ValueError('Genuine unchanged900s session required')
        group=groups.setdefault(session,{'budget':budget,'jobs':[]})
        if group['budget']!=budget:raise ValueError('Attempt budget reset inside segments')
        receipt=path.with_name('supervisor.json')
        if not receipt.is_file():raise ValueError('Native child terminal receipt is not yet present')
        value=json.loads(receipt.read_bytes())
        if value.get('child_exit_confirmed') is not True or type(value.get('return_code'))is not int or value['return_code']!=0 or value.get('stop_reason')is not None:raise ValueError('Clean native exit receipt required')
        group['jobs'].append({'job':str(path.parent.relative_to(data)),'launch':base.digest_file(path),'supervisor':base.digest_file(receipt)})
    if not groups:raise ValueError('No actual closed native attempt')
    return max(groups.values(),key=lambda value:value['budget']['started_monotonic'])



def probe_native_lock(path):
    """Acquire/release only the existing inherited-flock inode; never create or replace it."""
    fd=os.open(path,os.O_RDWR|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        node=os.fstat(fd)
        if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1 or node.st_uid!=os.getuid():raise ValueError('Native lock identity differs')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if _stamp(Path(path).lstat())!=_stamp(node):raise ValueError('Native lock replaced')
        result={'device':node.st_dev,'inode':node.st_ino,'acquired_nonblocking':True}
        fcntl.flock(fd,fcntl.LOCK_UN);return result
    finally:os.close(fd)



def validate_marker(value,root):
    expected={'version','mode','session','data_dir','parent_identity','data_identity','uid'}
    if (not isinstance(value,dict) or set(value)!=expected or type(value['version'])is not int or value['version']!=1
            or value['mode']!='isolated_acceptance' or value['data_dir']!=str(root/'data')
            or not isinstance(value['session'],str) or not re.fullmatch('[0-9a-f]{32}',value['session'])
            or type(value['uid'])is not int or value['uid']!=os.getuid()):raise ValueError('Acceptance marker schema differs')
    for key,path in [('parent_identity',root),('data_identity',root/'data')]:
        identity=value[key]
        if (type(identity)is not list or len(identity)!=2 or any(type(item)is not int for item in identity)
                or identity!=list(_stamp(path.lstat())[:2]) or not path.is_dir() or path.is_symlink()):raise ValueError('Acceptance marker identity differs')


class Workspace:
    """One locked disposable workspace, immutable proof identity and append-only case."""
    def __init__(self,args):
        self.anchor=None;self.lock=None;self.started_any=False;self.sampler=None;self.server_settled=True
        try:self._initialise(args)
        except BaseException:self._release();raise
    def _release(self):
        if self.lock is not None:
            fcntl.flock(self.lock,fcntl.LOCK_UN);os.close(self.lock);self.lock=None
        if self.anchor is not None:self.anchor.close();self.anchor=None
    def _initialise(self,args):
        self.args=args;self.root=Path(args.workspace).resolve();self.installation=Path(args.installation).resolve()
        if not re.fullmatch('modellab-gpt2-acceptance-[A-Za-z0-9_-]{8,64}',self.root.name):raise ValueError('Disposable acceptance root required')
        import tempfile
        if self.root.parent not in (Path('/private/tmp'),Path(tempfile.gettempdir()).resolve()):raise ValueError('Disposable temp root required')
        if not re.fullmatch('[a-z0-9_-]{1,64}',args.case):raise ValueError('Bounded case name required')
        self.anchor=Directory(self.root);self.data=self.root/'data';self.marker_path=self.root/'acceptance.json'
        self.marker=base.digest_file(self.marker_path)
        if self.marker['length']>4096:raise ValueError('Acceptance marker bound')
        self.marker_value=json.loads(self.marker_path.read_bytes())
        value=self.marker_value
        validate_marker(value,self.root)
        self.data_identity=_stamp(self.data.stat())[:2]
        self.freeze=json.loads((self.root/'evidence/frozen-before.json').read_bytes())
        if base.frozen_sources(self.installation)!=self.freeze:raise ValueError('Execution source freeze changed')
        self.check()
        self.lock=os.open('.fault-runner.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600,dir_fd=self.anchor.fd)
        try:fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:raise ValueError('Another proof action owns this workspace') from None
        self.case_folder=self.root/'evidence'/'faults'/args.case
        self.check();self.case_folder.mkdir(parents=True,exist_ok=True)
        binding={'version':1,'workspace':str(self.root),'root_identity':value['parent_identity'],'data_identity':value['data_identity'],
                 'marker':self.marker,'source_revision':self.freeze['source_revision'],'freeze_sha256':_sha(self.freeze),
                 'runner':base.digest_file(Path(__file__)),'base_runner':base.digest_file(Path(base.__file__)),
                 'control_run':args.control_run,'case':args.case}
        self.journal=Journal(self.case_folder,binding,self.check)
        self.server=ResumedServer(self.installation,Path(args.python).absolute(),self.root,args.port)
        self.api=ResumedAPI(args.port,self.root/'evidence',server=self.server)
        self.check_sources()
    def check(self):
        self.anchor.recheck()
        if self.root.stat().st_mode&0o077 or self.data.stat().st_mode&0o077 or _stamp(self.data.lstat())[:2]!=self.data_identity:raise ValueError('Disposable root ownership changed')
        if base.digest_file(self.marker_path)!=self.marker:raise ValueError('Acceptance marker changed')
    def check_sources(self):
        self.check()
        if base.frozen_sources(self.installation)!=self.freeze:raise ValueError('Execution source freeze changed')
        inventories=json.loads((self.root/'evidence/originals-before.json').read_bytes())
        configured=json.loads((self.root/'sources.json').read_bytes())
        for source in configured:
            path=self.root/'sources'/source['id']
            if source['id'] not in ('standard','development') or source['path']!=str(path) or base.inventory(path)!=inventories[source['id']]:raise ValueError('Authored source copy differs')
        for key,name in [('standard',self.args.standard_original),('development',self.args.development_original)]:
            if base.inventory(Path(name))!=inventories[key]:raise ValueError('Original authored source differs')
    def open(self):
        self.check_sources();self.started_any=True;self.server_settled=False;self.server.start()
        self.sampler=EvidenceSampler(self.case_folder,self.data,self.server,self.check);self.sampler.__enter__()
        self.journal.append('server-started',{'pid':self.server.process.pid,'sequence':self.server.starts,'samples':self.sampler.path.name})
    def close_server(self):
        if self.server.process is None:
            if not self.server_settled:raise ValueError('Prior server cleanup remains unconfirmed')
            return
        try:
            try:self.server.close()
            finally:
                if self.sampler is not None:self.sampler.__exit__(None,None,None)
            evidence=self.sampler.require_recorded_exits() if self.sampler is not None else None
            import tempfile
            lock=probe_native_lock(Path(tempfile.gettempdir())/f'modellab-chat-native-{os.getuid()}.lock')
        except BaseException as error:
            self.server_settled=False
            self.journal.append('server-cleanup-unconfirmed',{'sequence':self.server.starts,
                'exception_type':type(error).__name__,'settlement':getattr(self.sampler,'settlement_evidence',None)})
            raise
        self.sampler=None;self.server_settled=True
        self.journal.append('server-exited',{'sequence':self.server.starts,'sampled_process_exits':evidence,'native_lock':lock})
    def run(self,run_id):return self.api.call('GET','/api/runs/'+run_id)
    def check_run(self,run,binding):
        if run_binding(run)!=binding:raise ValueError('Immutable run identity changed')
    def prefix(self,run):
        states=base.saved(self.api,run)['states'];result={}
        for saved in states:
            step=saved['step'];folder=self.data/'runs'/run['id']/'gpt2/checkpoints'/f'step_{step}'
            result[str(step)]={'revision':saved['revision'],'files':base.inventory(folder)}
        if [int(key) for key in result]!=list(range(len(result))):raise ValueError('Nonconsecutive committed prefix')
        return result
    def inventories(self,run_id):
        intent=self.data/'runs'/run_id/'gpt2/intents.json'
        return {'intent':base.digest_file(intent),'work':base.inventory(self.data/'gpt2-work')}
    def continue_run(self,binding,*,stage,again=False):
        """Journal one Continue request before sending it. A later Continue in the same
        stage (again=True, finish only) needs the previous request's outcome journalled
        as retryable for that exact operation; otherwise any earlier intent blocks it."""
        if stage not in ('resource','finish'):raise ValueError('Unknown Continue stage')
        previous=self.journal.latest(stage+'-continue-intent')
        if again:
            outcome=self.journal.latest(stage+'-continue-outcome')
            if (stage!='finish' or previous is None or outcome is None or outcome.get('retryable') is not True
                    or outcome.get('operation_id')!=previous['request']['operation_id']):raise ValueError('A further Continue needs the previous one recorded as retryable')
        elif previous is not None:raise ValueError('Prior stage Continue intent requires reviewed recovery')
        operation=str(uuid.uuid4());request={'expected_revision':binding['lineage_revision'],'confirm_private':True,'operation_id':operation}
        self.journal.append(stage+'-continue-intent',{'run_id':binding['run_id'],'request':request})
        self.api.call('POST','/api/runs/'+binding['run_id']+'/continue',request)
        return operation
    def snapshot(self,event,run,binding):
        self.check_run(run,binding);prefix=self.prefix(run)
        self.journal.append(event,{'run':run,'prefix':prefix});return prefix
    def finish(self):
        try:
            self.close_server();self.check_sources()
            if not self.started_any:return
            path=self.case_folder/('receipts-'+uuid.uuid4().hex);self.check();path.mkdir()
            self.journal.append('receipt-snapshot',base.collect_receipts(self.data,path))
        finally:
            self._release()


def _settled_pause(work,binding,operation):
    """Pause an observed active attempt, then wait for publication and clean receipts."""
    deadline=time.monotonic()+900;requested=False
    while time.monotonic()<deadline:
        run=work.run(binding['run_id']);work.check_run(run,binding)
        if run['status'] in base.TERMINAL:raise ValueError('Run ended before a settled pause')
        launches=list((work.data/'gpt2-work'/operation).glob('gpt2-worker-*/launch.json'))
        if not requested and run['status']=='running' and launches:
            work.journal.append('pause-intent',{'run_id':run['id'],'operation_id':operation})
            work.api.call('POST','/api/runs/'+run['id']+'/pause');requested=True
        if requested and run['status']=='paused' and run['checkpoints']:
            try:attempt=closed_attempt(work.data,run['id'],operation)
            except ValueError:time.sleep(.125);continue
            prefix=work.prefix(run)
            if len(prefix)>=41:raise ValueError('Pause missed incomplete prefix')
            work.journal.append('paused-settled',{'run':run,'prefix':prefix,'attempt':attempt,'operation_id':operation})
            return run,prefix,attempt
        time.sleep(.125)
    raise TimeoutError('Could not observe settled pause')


def _terminal(work,binding,before):
    run=base.wait_run(work.api,binding['run_id'],timeout=1100);work.check_run(run,binding)
    idle_deadline=time.monotonic()+30
    while True:
        try:require_idle(work.api.call('GET','/api/system'));break
        except ValueError:
            if time.monotonic()>=idle_deadline:raise
            time.sleep(.125)
    after=work.prefix(run);require_prefix(before,after)
    work.journal.append('terminal-observed',{'run':run,'prefix':after})
    return run,after



def require_fresh_stage(journal,stage,active_token=None):
    """No retry may recapture a fault or mint a new request for an unresolved stage."""
    blocked={
        'deadline':('start-intent','fault-run'),
        'resource':('resource-continue-intent','continue-intent','pad-intent','resource-observed'),
        'corrupt':('corrupt-intent','corrupt-created','corrupt-continue-intent','corrupt-observed','corrupt-restored'),
        'publication':('publication-intent','publication-pending-created','publication-continue-intent','publication-finish-intent','publication-recovered'),
        'finish':('finish-continue-intent','goal40-observed'),
        'forced':('forced-start-intent','forced-run','forced-pad-intent','forced-observed'),
    }
    if stage not in blocked:raise ValueError('Unknown fault stage')
    if any(journal.latest(event) is not None for event in blocked[stage]):raise ValueError('Stage intent/outcome already exists; reviewed recovery required')
    records=getattr(journal,'records',None)
    if records is None:
        records=[{'event':event,'value':value} for event in ('stage-start','stage-refused','stage-finished')
                 if (value:=journal.latest(event)) is not None]
    starts=[]
    for record in records:
        value=record['value']
        if record['event'] not in ('stage-start','stage-refused','stage-finished') or value.get('stage')!=stage:continue
        if record['event']!='stage-start':raise ValueError('Stage already attempted; reviewed recovery required')
        starts.append(value)
    if starts and (active_token is None or len(starts)!=1 or starts[0].get('attempt_id')!=active_token):
        raise ValueError('Prior stage admission is unresolved; do not replay')


def expected_deadline_error(prefix,budget):
    """The error the run must report when the attempt's budget ends while paused after
    saving `prefix`: the deadline, its length, and the last saved step that is kept."""
    if not prefix:raise ValueError('A paused deadline proof needs a saved state')
    seconds=budget['deadline_monotonic']-budget['started_monotonic']
    if type(seconds) not in (int,float) or seconds<=0 or seconds!=int(seconds):raise ValueError('Attempt budget length differs')
    seconds=int(seconds);length=f'{seconds//60}-minute' if not seconds%60 else f'{seconds}-second'
    step=max(int(key) for key in prefix)
    return {'code':'gpt2_deadline',
            'message':f'Stopped: this attempt reached its {length} time limit. Saved states up to step {step} are kept.',
            'hint':'Continue starts a new attempt with a new time limit.'}


def deadline_case(work):
    require_fresh_stage(work.journal,'deadline',getattr(work,'stage_token',None))
    if work.journal.latest('fault-run') is not None or work.journal.latest('start-intent') is not None:raise ValueError('Deadline Start already recorded; never replay a new child')
    control=work.run(work.args.control_run);control_binding=run_binding(control);base.require_goal(control,40)
    prepared={'preparation_id':work.args.preparation_id,'revision':control_binding['config']['gpt2_product']['identity']['preparation_revision']}
    request={'preparation_id':prepared['preparation_id'],'preparation_revision':prepared['revision'],'steps':40,
             'seed':control['config']['seed'],'learning_rate':control['config']['learning_rate'],
             'confirm_private':True,'operation_id':str(uuid.uuid4())}
    work.journal.append('start-intent',request)
    run=work.api.call('POST',base.PREFIX+'/runs',request);binding=run_binding(run)
    left=dict(binding['config']['gpt2_product']['identity']);right=dict(control_binding['config']['gpt2_product']['identity'])
    for key in ('run_id','lineage_revision'):left.pop(key);right.pop(key)
    if left!=right:raise ValueError('Fault run does not match control recipe')
    operation=run['config']['gpt2_product']['start_operation_id'];work.journal.append('fault-run',binding)
    _settled_pause(work,binding,operation)
    # _settled_pause can see the child's receipt before its step is published; wait
    # until the pause is quiet so the snapshot holds every step the attempt will keep.
    run,prefix,attempt,_=_quiet_pause(work,binding,operation)
    end=attempt['budget']['deadline_monotonic'];work.journal.append('deadline-wait',{'actual_budget':attempt['budget'],'prefix':prefix})
    while time.monotonic()<=end:
        work.check();state=work.run(run['id'])
        if state['status'] in base.TERMINAL:
            if time.monotonic()<end:raise ValueError('Run failed before actual deadline; not a deadline proof')
            break
        print(json.dumps({'case':'deadline','remaining_seconds':max(0,end-time.monotonic()),'run_id':run['id']}),flush=True)
        time.sleep(min(5,max(.125,end-time.monotonic())))
    terminal,after=_terminal(work,binding,prefix)
    if terminal['status']!='failed' or after!=prefix:raise ValueError('Deadline did not preserve exact paused prefix')
    expected=expected_deadline_error(prefix,attempt['budget'])
    if terminal.get('error')!=expected:raise ValueError('The run did not report the deadline and the kept saved step')
    work.journal.append('deadline-observed',{'run':terminal,'prefix':after,'budget':attempt['budget'],'error':terminal['error'],
        'scope':'Observed unchanged deadline elapsed, terminal failure, preserved prefix, and the product\'s deadline reason naming '
                'the attempt\'s time limit and the last kept step, as the screen shows it.'})


def resource_case(work):
    require_fresh_stage(work.journal,'resource',getattr(work,'stage_token',None))
    binding=work.journal.latest('fault-run');previous=work.journal.latest('deadline-observed')
    if binding is None or previous is None or work.journal.latest('resource-observed') is not None:raise ValueError('Resource stage prerequisites differ')
    if work.journal.latest('continue-intent') is not None:raise ValueError('Prior Continue already journalled; inspect outcome rather than issuing another')
    operation=work.continue_run(binding,stage='resource');_settled_pause(work,binding,operation)
    run,prefix,attempt,state=_quiet_pause(work,binding,operation)
    require_prefix(previous['prefix'],prefix)
    output=work.data/attempt['jobs'][-1]['job']/'output'
    created=[False]
    def authority():
        work.check()
        if created[0]:
            state=work.run(binding['run_id'])
            if state['status'] not in base.TERMINAL:raise ValueError('Fault cleanup before terminal state refused')
            require_idle(work.api.call('GET','/api/system'))
    pad=SparsePad(output,authority);work.journal.append('pad-intent',{'name':pad.name,'output':str(output.relative_to(work.data)),'attempt':attempt})
    with pad:
        created[0]=True
        record=work.journal.append('pad-created',pad.record)
        work.api.call('POST','/api/runs/'+run['id']+'/resume');terminal,after=_terminal(work,binding,prefix)
        if terminal['status']!='failed' or after!=prefix:raise ValueError('Storage refusal boundary differs')
        if (terminal.get('error') or {}).get('code')!='gpt2_storage_stopped':raise ValueError('The run did not report the storage limit')
        proof=require_no_launch_after(work.data/'gpt2-work'/operation,state,work.sampler.path,record['monotonic'])
        work.journal.append('resource-observed',{'run':terminal,'prefix':after,'pad':pad.record,'error':terminal['error'],'no_launch':proof,
            'scope':'Observed sparse logical bytes above the unchanged 1 GiB temporary cap, the product\'s storage reason, an unchanged prefix, '
                    'and no launch after the pad: every constructor owner since then is registered_without_launch with a null return code, and '
                    'no new process identity was sampled. Not physical disk-full pressure.'})
    work.journal.append('pad-removed',pad.record)


FORCED_RESTORE_STEP=1
FORCED_CHILD_AGE=4.


def _live_segment_child(work,run_id,operation,restore_step):
    """The live worker of this run's segment restoring `restore_step`, with its job."""
    import psutil
    for path in (work.data/'gpt2-work'/operation).glob('gpt2-worker-*/launch.json'):
        if path.with_name('supervisor.json').exists():continue
        op=json.loads(path.read_bytes()).get('operation',{})
        if op.get('mode')!='train' or op.get('training',{}).get('run_id')!=run_id or op.get('restore_step')!=restore_step:continue
        for child in psutil.Process(work.server.process.pid).children(recursive=True):
            try:
                # Match the job folder by name: the command line may spell its parent
                # differently (/tmp against /private/tmp, /var against /private/var).
                command=child.cmdline()
                if (any(Path(arg).name==path.parent.name for arg in command)
                        and 'gpt2_product/worker.py' in ' '.join(command)):return child,path.parent
            except (psutil.NoSuchProcess,psutil.ZombieProcess):continue
    return None,None


def identity_alive(pid,created):
    import psutil
    try:
        process=psutil.Process(pid)
        return process.create_time()==created and process.status()!=psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:return False


def group_gone(pgid):
    try:os.killpg(pgid,0)
    except ProcessLookupError:return True
    except PermissionError:raise ValueError('Process group ownership is unknown') from None
    return False


def forced_case(work):
    """Force-stop a run part-way through an update segment and prove the teardown.

    The lab has no forced Stop button: a Stop waits for the segment to finish
    (the 6 December run saw only that). Every forced end goes through one path,
    the supervisor's _finish(force=True): SIGKILL to the child's process group
    and every recorded descendant, then a wait until none is alive. A watchdog
    limit triggers it. Here the limit is the whole-attempt storage cap, reached
    by a sparse pad placed in the live job's own output folder while the child of
    the segment restoring step FORCED_RESTORE_STEP is working (at least
    FORCED_CHILD_AGE seconds old: past probe and inspect, inside restore for the
    124M model). With the server still up, the stage then checks the child, its
    group and the descendants seen before the fault are gone, the model slot is
    free, the receipts record the delivered SIGKILL, and nothing was published.
    """
    require_fresh_stage(work.journal,'forced',getattr(work,'stage_token',None))
    control=work.run(work.args.control_run);control_binding=run_binding(control);base.require_goal(control,40)
    request={'preparation_id':work.args.preparation_id,'preparation_revision':control_binding['config']['gpt2_product']['identity']['preparation_revision'],
             'steps':40,'seed':control['config']['seed'],'learning_rate':control['config']['learning_rate'],
             'confirm_private':True,'operation_id':str(uuid.uuid4())}
    work.journal.append('forced-start-intent',request)
    run=work.api.call('POST',base.PREFIX+'/runs',request);binding=run_binding(run)
    work.journal.append('forced-run',binding)
    operation=run['config']['gpt2_product']['start_operation_id']
    deadline=time.monotonic()+600;child=job=None
    while time.monotonic()<deadline:
        current=work.run(binding['run_id']);work.check_run(current,binding)
        if current['status'] in base.TERMINAL:raise ValueError('Run ended before the forced stop')
        child,job=_live_segment_child(work,binding['run_id'],operation,FORCED_RESTORE_STEP)
        if child is not None and time.time()-child.create_time()>=FORCED_CHILD_AGE:break
        time.sleep(.1)
    else:raise TimeoutError('No live update segment to stop')
    import psutil
    created_at=child.create_time();pgid=os.getpgid(child.pid)
    descendants=sorted({(item.pid,item.create_time()) for item in child.children(recursive=True)})
    prefix=work.prefix(work.run(binding['run_id']))
    before={'pid':child.pid,'created_at':created_at,'pgid':pgid,'descendants':descendants,'job':job.name,'prefix':prefix,
            'child_age_seconds':time.time()-created_at}
    created=[False]
    def authority():
        work.check()
        if created[0]:
            state=work.run(binding['run_id'])
            if state['status'] not in base.TERMINAL:raise ValueError('Fault cleanup before terminal state refused')
            require_idle(work.api.call('GET','/api/system'))
    pad=SparsePad(job/'output',authority)
    work.journal.append('forced-pad-intent',{**before,'name':pad.name})
    with pad:
        created[0]=True
        work.journal.append('forced-pad-created',pad.record)
        terminal,after=_terminal(work,binding,prefix)
        # The server is still up: nothing below relies on its exit.
        if identity_alive(child.pid,created_at):raise ValueError('Forced child is still alive')
        if not group_gone(pgid):raise ValueError('Forced child process group is still alive')
        alive=[list(item) for item in descendants if identity_alive(*item)]
        if alive:raise ValueError('A recorded descendant is still alive')
        lock=probe_native_lock(Path(__import__('tempfile').gettempdir())/f'modellab-chat-native-{os.getuid()}.lock')
        supervisor=json.loads((job/'supervisor.json').read_bytes())
        if (supervisor.get('signal_outcome')!='delivered' or supervisor.get('child_exit_confirmed') is not True
                or supervisor.get('return_code')!=-9 or supervisor.get('stop_reason') is None):
            raise ValueError('The supervisor receipt does not record a delivered SIGKILL')
        owners=[record['terminal'] for record in constructor_records(work.data/'gpt2-work'/operation).values()
                if record['terminal'] is not None and (record['terminal'].get('child') or {}).get('name')==job.name]
        if len(owners)!=1 or owners[0].get('outcome')!='child_exited' or owners[0].get('return_code')!=-9:
            raise ValueError('The constructor terminal does not record the forced exit')
        if terminal['status']!='failed' or after!=prefix:raise ValueError('The forced stop changed the committed prefix')
        done=[item['command'] for item in supervisor.get('stage_observations') or []]
        interrupted=next((name for name in ('restore','update','save','close') if name not in done),None)
        work.journal.append('forced-observed',{'run':terminal,'prefix':after,'before':before,'supervisor':{key:supervisor.get(key) for key in
            ('signal_outcome','return_code','child_exit_confirmed','stop_reason','stage_observations')},'constructor_terminal':owners[0],
            'interrupted_command':interrupted,'native_lock':lock,'process_group_gone':True,'descendants_checked':len(descendants),
            'scope':'Server still running. The supervisor\'s forced path (SIGKILL to the group and recorded descendants), triggered by its '
                    'storage watchdog; descendants are those sampled before the fault. Not the shutdown trigger of the same path.'})
    work.journal.append('forced-pad-removed',pad.record)


def corrupt_case(work):
    require_fresh_stage(work.journal,'corrupt',getattr(work,'stage_token',None))
    binding=work.journal.latest('fault-run');previous=work.journal.latest('resource-observed')
    if binding is None or previous is None or work.journal.latest('corrupt-observed') is not None:raise ValueError('Changed-base stage prerequisites differ')
    run=work.run(binding['run_id']);work.check_run(run,binding)
    if run['status'] not in base.TERMINAL:raise ValueError('Stopped/failed run required')
    prefix=work.prefix(run);before=work.inventories(run['id']);work.close_server()
    asset=binding['config']['gpt2_product']['identity']['asset_id']
    if not isinstance(asset,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,127}',asset):raise ValueError('Owned asset ID differs')
    folder=work.data/'gpt2-assets'/asset/'base'
    def authority():
        work.check()
        if work.server.process is not None or not work.server_settled:raise ValueError('Server and sampled native custody must be closed for owned-base mutation')
    fault=CorruptOwnedBase(folder,work.case_folder,authority)
    work.journal.append('corrupt-intent',{'asset_id':asset,'backup':fault.backup,'changed':fault.changed})
    with fault:
        work.journal.append('corrupt-created',fault.record)
        try:
            work.open();request={'expected_revision':binding['lineage_revision'],'confirm_private':True,'operation_id':str(uuid.uuid4())}
            work.journal.append('corrupt-continue-intent',{'run_id':run['id'],'request':request})
            sequence=work.api.sequence
            try:work.api.call('POST','/api/runs/'+run['id']+'/continue',request)
            except ValueError:
                transcript=json.loads((work.root/'evidence'/f'http-{sequence+1:06}.json').read_bytes())
                if transcript['status'] not in (403,409):raise
            else:raise ValueError('Changed owned weights were admitted')
            current=work.run(run['id']);work.check_run(current,binding)
            # Saved read also needs asset authority; compare exact previously checked bytes directly while corrupt.
            if work.inventories(run['id'])!=before:raise ValueError('Synchronous refusal changed intent/work inventory')
            for step,record in prefix.items():
                if base.inventory(work.data/'runs'/run['id']/'gpt2/checkpoints'/f'step_{step}')!=record['files']:raise ValueError('Saved prefix changed during refusal')
            work.journal.append('corrupt-observed',{'request':request,'corrupt':fault.record,'prefix':prefix,'inventory':before})
        finally:work.close_server()
    work.journal.append('corrupt-restored',{'original':fault.original});work.open()


def pending_index(index,operation_raw):
    """The index the product writes before it copies a step (gpt2_publication.publish_checkpoint):
    the earlier steps committed, the last step pending with its begin record's digest."""
    committed=index['committed']
    if index.get('pending') is not None or len(committed)<2:raise ValueError('A rollback needs a saved update and no pending step')
    last=committed[-1];begin=json.loads(operation_raw)
    if begin.get('operation_id')!=last['operation_id'] or begin.get('step')!=last['step']:raise ValueError('Begin record differs from the last step')
    body={'version':index['version'] if 'version' in index else 1,'run_id':index['run_id'],'identity_revision':index['identity_revision'],
          'committed':committed[:-1],'pending':{'operation_id':last['operation_id'],'step':last['step'],'begin_revision':_sha(begin)}}
    return {**body,'revision':_sha(body)}


class IndexRollback:
    """With the server stopped, put back the pending index the product wrote before the copy
    of the last saved step, leaving that step's folder (begin record, checkpoint and complete
    record) as it is: the files a stop between the complete record and the final index leave.
    complete_aside() also moves the complete record out: what a stop before it leaves.
    On exit the original index is restored, unless the product itself wrote it back."""
    def __init__(self,folder,archive,check):
        self.folder_path,self.archive_path,self.check=Path(folder),Path(archive),check
        self.token=uuid.uuid4().hex;self.folder=self.archive=None;self.outcome=None
    def _write(self,raw):
        name='.acceptance-index-'+self.token+'.tmp'
        fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.folder.fd)
        with os.fdopen(fd,'wb') as output:output.write(raw);output.flush();os.fsync(output.fileno())
        os.replace(name,'index.json',src_dir_fd=self.folder.fd,dst_dir_fd=self.folder.fd);os.fsync(self.folder.fd)
        return _stamp(os.stat('index.json',dir_fd=self.folder.fd,follow_symlinks=False))
    def __enter__(self):
        self.check();self.folder=Directory(self.folder_path);self.archive=Directory(self.archive_path)
        try:
            self.original=(self.folder_path/'index.json').read_bytes();index=json.loads(self.original)
            if index.get('pending') is not None or len(index.get('committed',[]))<2:raise ValueError('A rollback needs a saved update and no pending step')
            self.step=index['committed'][-1]['step']
            operation=(self.folder_path/f'step_{self.step}'/'.operation.json').read_bytes()
            self.pending=base.canonical(pending_index(index,operation))
            fd=os.open('original-index-'+self.token+'.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.archive.fd)
            with os.fdopen(fd,'wb') as output:output.write(self.original);output.flush();os.fsync(output.fileno())
            self.check();self.folder.recheck();self.archive.recheck()
            self.written=self._write(self.pending)
            self.record={'step':self.step,'pending':json.loads(self.pending)['pending'],
                         'original_index_sha256':hashlib.sha256(self.original).hexdigest(),
                         'pending_index_sha256':hashlib.sha256(self.pending).hexdigest(),'archive':'original-index-'+self.token+'.json'}
            return self
        except BaseException:self._close();raise
    @contextmanager
    def complete_aside(self):
        self.check();name='complete-'+self.token+'.json'
        with Directory(self.folder_path/f'step_{self.step}') as step:
            raw=(self.folder_path/f'step_{self.step}'/'.complete.json').read_bytes()
            os.rename('.complete.json',name,src_dir_fd=step.fd,dst_dir_fd=self.archive.fd);os.fsync(step.fd);os.fsync(self.archive.fd)
            try:yield
            finally:
                self.check();step.recheck();self.archive.recheck()
                if (self.archive_path/name).read_bytes()!=raw:raise ValueError('Moved complete record changed; retained for review')
                os.rename(name,'.complete.json',src_dir_fd=self.archive.fd,dst_dir_fd=step.fd);os.fsync(step.fd);os.fsync(self.archive.fd)
    def _close(self):
        if self.folder is not None:self.folder.close();self.folder=None
        if self.archive is not None:self.archive.close();self.archive=None
    def __exit__(self,*args):
        try:
            self.check();self.folder.recheck()
            current=(self.folder_path/'index.json').read_bytes()
            node=_stamp(os.stat('index.json',dir_fd=self.folder.fd,follow_symlinks=False))
            if current==self.original:self.outcome='rewritten_by_product'
            elif current==self.pending and node==self.written:self._write(self.original);self.outcome='restored'
            else:raise ValueError('Checkpoint index changed by something else; retained for review')
            if (self.folder_path/'index.json').read_bytes()!=self.original:raise ValueError('Original index restoration differs')
        finally:self._close()


def refused_continue_ledger(before,after,operation_id):
    """Continue records its request in the run's intent ledger before it asks the worker to
    start (gpt2_training.continue_run: "Record before launch"), so a Continue the worker then
    refuses leaves exactly one new record: its own, as a Continue, and the current one.
    Anything else in the ledger must be unchanged."""
    operations=after.get('operations',[])
    if (set(after)!=set(before) or after.get('version')!=before.get('version') or operations[:-1]!=before.get('operations')
            or len(operations)!=len(before.get('operations',[]))+1 or after.get('current')!=operation_id):
        raise ValueError('The refused Continue changed the intent ledger beyond its own record')
    record=operations[-1]
    if record.get('kind')!='continue' or record.get('operation_id')!=operation_id:raise ValueError('The new intent record is not this Continue')
    return record


def _publication_continue_refused(work,binding,label):
    """A Continue the product must refuse while a save is pending: 409, no new work folder,
    and only its own intent record added."""
    request={'expected_revision':binding['lineage_revision'],'confirm_private':True,'operation_id':str(uuid.uuid4())}
    ledger=work.data/'runs'/binding['run_id']/'gpt2/intents.json'
    before=json.loads(ledger.read_bytes());work_files=work.inventories(binding['run_id'])['work']
    work.journal.append('publication-continue-intent',{'run_id':binding['run_id'],'request':request,'case':label})
    refusal=work.api.refused('POST','/api/runs/'+binding['run_id']+'/continue',request,status=409)
    record=refused_continue_ledger(before,json.loads(ledger.read_bytes()),request['operation_id'])
    if work.inventories(binding['run_id'])['work']!=work_files:raise ValueError('The refused Continue changed work files')
    return {'request':request,'refusal':(refusal or {}).get('error'),'intent_record_added':record}


def publication_case(work):
    """A save interrupted at each of the two points that leave something to look at.

    Incomplete: the run's index names the step pending and its complete record is missing.
    The preview must say 'incomplete', Finish and Continue must be refused, and nothing may
    be removed. Recoverable: the complete record is there; the preview must say
    'recoverable', Continue is still refused, Finish must complete exactly that step, and the
    index the product writes must be byte-for-byte the one it wrote at the real end of that
    save. The interruption is placed on disk with the server stopped (a kill cannot be timed
    between two writes); the files are the product's own, only the index is rolled back."""
    require_fresh_stage(work.journal,'publication',getattr(work,'stage_token',None))
    binding=work.journal.latest('fault-run');previous=work.journal.latest('corrupt-restored')
    if binding is None or previous is None or work.journal.latest('publication-recovered') is not None:raise ValueError('Publication stage prerequisites differ')
    run=work.run(binding['run_id']);work.check_run(run,binding)
    if run['status'] not in base.TERMINAL:raise ValueError('Stopped/failed run required')
    prefix=work.prefix(run);step=max(int(key) for key in prefix)
    folder=work.data/'runs'/run['id']/'gpt2/checkpoints'
    def files():return {path.name:base.inventory(path) for path in sorted(folder.glob('step_*'))}
    work.close_server();before=files()
    def authority():
        work.check()
        if work.server.process is not None or not work.server_settled:raise ValueError('Server and native custody must be closed for an index fault')
    path=base.PREFIX+'/runs/'+run['id']+'/publication';request={'expected_revision':binding['lineage_revision'],'confirm_private':True}
    fault=IndexRollback(folder,work.case_folder,authority)
    work.journal.append('publication-intent',{'run_id':run['id'],'step':step,'prefix':prefix,'archive':str(work.case_folder)})
    observed={}
    with fault:
        work.journal.append('publication-pending-created',fault.record)
        expected={'step':step,'operation_id':fault.record['pending']['operation_id']};finish={**request,**expected}
        def classified(state):
            value=work.api.call('POST',path,request)
            if value.get('state')!=state or (state!='none' and {key:value.get(key) for key in expected}!=expected):
                raise ValueError(f'The interrupted save was not reported as {state}: {value.get("state")}')
            return value
        with fault.complete_aside():
            try:
                work.open();inventory=work.inventories(run['id'])
                preview=classified('incomplete')
                refusal=work.api.refused('POST',path+'/finish',finish,status=409)
                saved=work.api.attempt('POST',base.PREFIX+'/runs/'+run['id']+'/saved',{'expected_revision':binding['lineage_revision'],'confirm_private':True})
                if work.inventories(run['id'])!=inventory:raise ValueError('A preview, read or refused Finish changed intent or work files')
                continued=_publication_continue_refused(work,binding,'incomplete')
                observed['incomplete']={'preview':preview,'finish_refusal':(refusal or {}).get('error'),'continue':continued,
                                        'saved_read':{'status':saved[0],'body':saved[1]}}
            finally:work.close_server()
        if files()!=before:raise ValueError('The incomplete save lost or changed a file')
        work.journal.append('publication-incomplete-observed',observed['incomplete'])
        try:
            work.open();inventory=work.inventories(run['id'])
            preview=classified('recoverable')
            if work.inventories(run['id'])!=inventory:raise ValueError('A preview changed intent or work files')
            continued=_publication_continue_refused(work,binding,'recoverable')
            work.journal.append('publication-finish-intent',finish)
            finished=work.api.call('POST',path+'/finish',finish)
            if finished.get('state')!='none':raise ValueError('Finishing the save left something pending')
            after=classified('none');current=work.prefix(work.run(run['id']))
            require_prefix(prefix,current)
            if set(current)!=set(prefix):raise ValueError('Recovered prefix differs')
            observed['recoverable']={'preview':preview,'continue':continued,'finished':finished,'after':after,'prefix':current}
        finally:work.close_server()
    if fault.outcome!='rewritten_by_product':raise ValueError('Finishing did not write the original index back')
    if files()!=before:raise ValueError('Recovery changed a saved step')
    work.journal.append('publication-recovered',{**observed,'fault':fault.record,'index_restored_exactly':True,
        'scope':'Interruption placed on disk with the server stopped by rolling the index back to the pending index the product '
                'writes before a copy; the step folder is the product\'s own. Not a kill timed between two writes.'})


FINISH_CONTINUES=3
FINISH_RETRYABLE=('gpt2_deadline','gpt2_memory_stopped')


def finish_case(work):
    """Continue the fault run to its goal of 40. From step 0, 40 updates take about as
    long as one attempt's 900 s budget, so a Continue that ends failed for its time
    limit or a memory stop, having committed more steps, is followed by another, up to
    FINISH_CONTINUES in all. Each request and its outcome is journalled before the next."""
    require_fresh_stage(work.journal,'finish',getattr(work,'stage_token',None))
    binding=work.journal.latest('fault-run');previous=work.journal.latest('corrupt-restored')
    if binding is None or previous is None or work.journal.latest('goal40-observed') is not None:raise ValueError('Restored-base prerequisite or unfinished goal required')
    if work.journal.latest('publication-recovered') is None:raise ValueError('The publication stage must finish before finish')
    initial=work.journal.latest('deadline-observed')['prefix'];prefix=initial;operations=[]
    for index in range(FINISH_CONTINUES):
        operation=work.continue_run(binding,stage='finish',again=index>0);operations.append(operation)
        run,after=_terminal(work,binding,prefix)
        code=(run.get('error') or {}).get('code')
        retryable=(run['status']=='failed' and code in FINISH_RETRYABLE and len(after)>len(prefix))
        work.journal.append('finish-continue-outcome',{'operation_id':operation,'attempt':index+1,'status':run['status'],
            'error':run.get('error'),'committed_before':len(prefix),'committed_after':len(after),'retryable':retryable})
        if run['status']=='finished':break
        if not retryable:raise ValueError('Continue ended without reaching the goal, for another cause or without progress')
        prefix=after
    base.require_goal(run,40);operation=operations[-1]
    control=work.run(work.args.control_run);base.require_goal(control,40);equality=[]
    for step in range(41):
        relative=Path('gpt2/checkpoints')/f'step_{step}'/f'step-{step}.safetensors'
        left=work.data/'runs'/run['id']/relative;right=work.data/'runs'/control['id']/relative
        tensors=base.named_tensors(left)
        if tensors!=base.named_tensors(right) or base.comparable_metadata(base.checkpoint_parts(left)[0]['__metadata__'])!=base.comparable_metadata(base.checkpoint_parts(right)[0]['__metadata__']):raise ValueError('Fault continuation differs from control')
        equality.append({'step':step,'named_tensors':tensors})
    work.journal.append('goal40-observed',{'run':run,'prefix':after,'operation_id':operation,'operations':operations,'equality':equality,
        'acceptance_complete':False,'remaining':['independent raw numerical/resource/guard/custody review','browser acceptance'],
        'memory_refusal_scope':'Injected psutil branch tests only; no real host-pressure allocation or claim'})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['deadline','resource','corrupt','publication','finish','forced','status'])
    for name in ('workspace','installation','python','case','control-run'):parser.add_argument('--'+name,required=True)
    parser.add_argument('--preparation-id');parser.add_argument('--port',type=int,default=8397)
    parser.add_argument('--standard-original',default='/private/tmp/gpt2-fullsize-authored-v3/base')
    parser.add_argument('--development-original',default='/private/tmp/gpt2-product-development-authored/base')
    parser.add_argument('--execute',action='store_true');args=parser.parse_args(argv)
    if args.stage!='status' and not args.execute:parser.error('Fault execution requires explicit --execute and root native-lane authorisation')
    if args.stage in ('deadline','forced') and not args.preparation_id:parser.error('Deadline and forced Start require existing preparation ID')
    if not re.fullmatch('[0-9a-f]{12}',args.control_run) or not 1024<=args.port<=65535:parser.error('Exact control run and dedicated loopback port required')
    work=Workspace(args)
    try:
        if args.stage=='status':print(json.dumps(work.journal.records,indent=2));return 0
        require_fresh_stage(work.journal,args.stage)
        work.stage_token=uuid.uuid4().hex
        work.journal.append('stage-start',{'stage':args.stage,'attempt_id':work.stage_token});work.open()
        {'deadline':deadline_case,'resource':resource_case,'corrupt':corrupt_case,'publication':publication_case,
         'finish':finish_case,'forced':forced_case}[args.stage](work)
        work.journal.append('stage-finished',{'stage':args.stage})
    except BaseException as error:
        work.journal.append('stage-refused',{'stage':args.stage,'exception_type':type(error).__name__});raise
    finally:work.finish()
    return 0


if __name__=='__main__':raise SystemExit(main())
