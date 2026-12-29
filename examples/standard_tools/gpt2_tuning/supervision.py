"""Supervise fixed authored GPT-2 proof code behind the pilot-proven macOS Seatbelt fence.

Only owned process groups are reaped. Sampling is a backstop, not an allocator
quota. No environment is inherited and no worker code or paths come from HTTP.
"""
from __future__ import annotations
import hashlib
import fcntl
import stat
import json
import os
from pathlib import Path
import platform
import select
import shutil
import signal
import subprocess
import tempfile
import time
import threading
import unicodedata
import psutil
from .protocol import encode,decode,MAX_FRAME
ROOT=Path(__file__).resolve().parents[3]
POLICY_PATH=ROOT/'runtime/gpt2_tuning/policy.json'
POLICY=json.loads(POLICY_PATH.read_bytes())
FIXTURE=json.loads((ROOT/'runtime/gpt2_tuning/fixture-manifest.json').read_bytes())
OPTIONAL_PYTHON=ROOT/'examples/standard_tools/.venv/bin/python'
class contract:
    STAGE_LIMITS={'training_seconds':POLICY['lifetime_seconds'],'sample_interval_ms':POLICY['sample_interval_ms'],
                  'sampled_child_rss_bytes':POLICY['child_rss_bytes']}
    RESOURCE_POLICY={k:POLICY[k] for k in ('minimum_parent_available_bytes_before_open','parent_available_stop_below_bytes')}



def runtime_environment(job):
    cache=job/'cache';cache.mkdir(exist_ok=True)
    return {'PATH':'/usr/bin:/bin:/usr/sbin:/sbin','TMPDIR':str(cache),'XDG_CACHE_HOME':str(cache),
        'HF_HOME':str(cache/'hub'),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
        'TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'1',
        'VECLIB_MAXIMUM_THREADS':'1','PYTORCH_ENABLE_MPS_FALLBACK':'0','PYTHONHASHSEED':'0',
        'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1'}


def profile_string(path):
    """One path as a profile string literal, written as UTF-8.

    Never ``json.dumps`` with its default ``\\uXXXX``: the profile language
    reads ``\\u`` as a plain ``u``, so a rule for ``.../café`` became a rule for
    ``.../cafu00e9``. Only the double quote and the backslash are escaped. NUL,
    control characters and undecodable bytes are refused before any launch.
    """
    text=str(path)
    if any(unicodedata.category(ch) in ('Cc','Cs') for ch in text):
        raise ValueError('Sandbox profile path contains a control character or undecodable byte')
    return json.dumps(text,ensure_ascii=False)


def seatbelt_profile(read_roots,job,*,executables=None):
    """The pilot fence: no network; no reads under the protected roots except
    the read roots; writes only to job/output, job/cache and /dev/null.

    With ``executables`` (the launch always passes the interpreter's files,
    ``interpreter_executables``): exec only of those files, and signals only to
    the child itself, as for the GPT-2 product and own-Qwen children.
    """
    quote=profile_string
    protected=' '.join(f'(subpath {quote(p)})' for p in
        ('/Users','/Volumes','/private/var/root','/private/var/folders','/private/tmp'))
    reads=' '.join(f'(subpath {quote(str(p))}) (literal {quote(str(p.parent))})' for p in read_roots)
    limits=''
    if executables is not None:
        runnable=' '.join(f'(literal {quote(str(p))})' for p in sorted(executables))
        if not runnable:raise ValueError('Sandbox profile needs the interpreter it runs')
        limits=(f'(deny process-exec)\n(allow process-exec {runnable})\n'
                '(deny signal)\n(allow signal (target self))\n')
    return ('(version 1)\n(allow default)\n(deny network*)\n'+limits+
        f'(deny file-read-data {protected})\n(allow file-read-data {reads})\n'
        '(deny file-write*)\n'+f'(allow file-write* (subpath {quote(str(job/"output"))}) '
        f'(subpath {quote(str(job/"cache"))}) (literal "/dev/null"))\n')


def interpreter_executables(python):
    """The venv link, the binary it resolves to, and a framework build's app
    binary, which that binary re-executes (without it the child cannot start)."""
    python=Path(python);resolved=python.resolve(strict=True)
    found=[python,resolved]
    app=resolved.parent.parent/'Resources/Python.app/Contents/MacOS/Python'
    if app.is_file():found.append(app)
    return found


SLOT_BUSY_MESSAGE=('Another local model job, or a process left running by an earlier one, still holds the '
                   'model slot, so this job could not start. Wait for it to finish, or restart the lab, then try again.')
SLOT_BUSY_HINT=('If the slot is still held after a restart, a process left by an earlier job holds it; '
                'restarting the lab does not end that process, and restarting the computer does.')


class ModelSlotBusy(RuntimeError):
    """The shared native model slot (an inherited flock) is held: by another
    native job, or by a process an earlier one left running with the lock."""
    code='model_slot_busy'
    message=SLOT_BUSY_MESSAGE
    hint=SLOT_BUSY_HINT

    def __init__(self):
        super().__init__(self.message)


REAP_SECONDS=2.
MAX_DESCENDANTS=256


def child_exited(process):
    """Whether our own child has exited, without collecting it (WNOWAIT).

    While it stays uncollected its PID and process-group ID cannot be reused,
    so its group can still be signalled after it exits. A child collected by
    anyone else is unknown: fail closed rather than signal a reusable number.
    """
    if process.returncode is not None:return True
    try:result=os.waitid(os.P_PID,process.pid,os.WEXITED|os.WNOHANG|os.WNOWAIT)
    except ChildProcessError:raise RuntimeError('owned child collected elsewhere') from None
    return result is not None


def wait_exited(process,seconds=REAP_SECONDS,refresh=lambda:None):
    """Wait for our child's exit without collecting it; call refresh on each pass."""
    deadline=time.monotonic()+seconds
    while True:
        refresh()
        if child_exited(process):return True
        if time.monotonic()>=deadline:return False
        time.sleep(.02)


def kill_descendants(descendants):
    """SIGKILL every recorded (pid, creation time) still alive, even outside the group."""
    for pid,created in sorted(descendants):
        try:
            found=psutil.Process(pid)
            if found.create_time()==created and found.status()!=psutil.STATUS_ZOMBIE:found.kill()
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass


def signal_owned_group(process,creation_time,descendants=()):
    """SIGKILL our own uncollected child's process group and recorded descendants.

    The child leads its own session (start_new_session), so its group ID is its
    PID and it cannot change group; while it is uncollected neither number can
    be reused, even after it exits, and a zombie leader still lets the signal
    reach the rest of its group. A collected child is never signalled.
    """
    if process.returncode is not None:return 'already_collected'
    # Before any signal, establish that the PID is still our uncollected child
    # (live, or a zombie only we can collect). One collected by another waiter
    # raises here, so its reusable number is never signalled (fail closed).
    child_exited(process)
    try:
        if creation_time is not None and psutil.Process(process.pid).create_time()!=creation_time:return 'ownership_unverified'
    except psutil.NoSuchProcess:pass
    except psutil.AccessDenied:return 'ownership_unverified'
    try:os.killpg(process.pid,signal.SIGKILL);outcome='delivered'
    except (ProcessLookupError,PermissionError):outcome='no_longer_observed'
    kill_descendants(descendants)
    return outcome


def group_alive(leader,descendants=()):
    """Any live process in the leader's group, or any recorded descendant alive."""
    for pid in psutil.pids():
        if pid==leader:continue
        try:
            if os.getpgid(pid)==leader and psutil.Process(pid).status()!=psutil.STATUS_ZOMBIE:return True
        except (ProcessLookupError,PermissionError,psutil.NoSuchProcess,psutil.AccessDenied):continue
    for pid,created in descendants:
        try:
            found=psutil.Process(pid)
            if found.create_time()==created and found.status()!=psutil.STATUS_ZOMBIE:return True
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    return False


def reap_owned_group(process,creation_time,descendants,seconds=REAP_SECONDS):
    """After an uncollected exit: signal the group and descendants until none is alive.

    descendants is a set of (pid, creation time) or a callable that records and
    returns them again on each pass."""
    deadline=time.monotonic()+seconds
    while True:
        current=descendants() if callable(descendants) else descendants
        signal_owned_group(process,creation_time,current)
        if not group_alive(process.pid,current):return True
        if time.monotonic()>=deadline:return False
        time.sleep(.02)


def checked_sources():
    manifest=json.loads((ROOT/'runtime/gpt2_tuning/source-hashes.json').read_bytes())
    if not manifest:raise ValueError('empty trusted source inventory')
    for relative,sha in manifest.items():
        if relative not in SOURCE_FILES:raise ValueError('unexpected source inventory path')
        path=ROOT/relative
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('trusted GPT2 source changed')
    if set(manifest)!=set(SOURCE_FILES):raise ValueError('incomplete trusted source inventory')
    return hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()

SOURCE_FILES=tuple('examples/standard_tools/gpt2_tuning/'+name+'.py' for name in
    ('__init__','inputs','recipe','checkpoint','probe','fullsize','protocol','worker','supervision','publication'))+(
    'examples/standard_tools/train.py','runtime/gpt2_tuning/policy.json','runtime/gpt2_tuning/fixture-manifest.json')


def stamp(value):return (value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns)


class AssetReceipt:
    """Parent retains bounded metadata and open handles, never a weights blob."""
    def __init__(self,directory):
        self.directory=Path(directory);self.files={};self.stamps={};started=time.monotonic()
        if self.directory.is_symlink():raise ValueError('asset directory link')
        expected={r['name']:r for r in FIXTURE['files']}
        if set(p.name for p in self.directory.iterdir())!=set(expected):raise ValueError('asset inventory differs')
        try:
            for name,record in expected.items():
                fd=os.open(self.directory/name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
                self.files[name]=fd;info=os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size!=record['bytes']:raise ValueError('asset file bound')
                self.stamps[name]=stamp(info)
                digest=hashlib.sha256();os.lseek(fd,0,0)
                while block:=os.read(fd,2**20):
                    if time.monotonic()-started>POLICY['stages']['verify']:raise TimeoutError('asset verification deadline')
                    digest.update(block)
                if digest.hexdigest()!=record['sha256']:raise ValueError('authored asset identity differs')
            self.recheck(lambda:None)
        except BaseException:self.close();raise
    def recheck(self,check_stop):
        for name,fd in self.files.items():
            check_stop()
            if stamp(os.fstat(fd))!=self.stamps[name] or stamp((self.directory/name).lstat())!=self.stamps[name]:raise ValueError('asset source changed')
    def close(self):
        for fd in self.files.values():os.close(fd)
        self.files={}
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def copy_receipt(receipt,destination,check_stop,*,weights=True):
    receipt.recheck(check_stop);destination.mkdir();written=0
    for name,fd in receipt.files.items():
        if name=='model.safetensors' and not weights:continue
        os.lseek(fd,0,0)
        with (destination/name).open('xb') as target:
            while block:=os.read(fd,2**20):
                check_stop();written+=len(block)
                if written>POLICY['temporary_bytes']:raise ValueError('copy temporary byte cap')
                if shutil.disk_usage(destination).free< MIN_WRITE_FREE:raise ValueError('write disk safety bound')
                target.write(block)
            target.flush();os.fsync(target.fileno())
        (destination/name).chmod(0o400)
    receipt.recheck(check_stop)
    return written

MIN_WRITE_FREE=POLICY['minimum_disk_free_bytes']-POLICY['job_bytes']


class NativeWorker:
    """One serial trusted job; queue owner must hold its shared training slot."""
    def __init__(self,receipt,check_stop=lambda:None,*,job_parent,restore_file=None):
        self.process=None;self.creation_time=None;self.lock_fd=None;self.sequence=0;self.buffer=b'';self.stderr=b''
        self.samples=[];self.checkpoint_observations=[];self._caller_check_stop=check_stop;self.receipt=receipt;self.closed=False
        self.started=time.monotonic();self.signal_outcome=None;self.stop_reason=None;self.profile_revision=None
        self.stage_deadline=self.started+POLICY['stages']['verify'];self._ensure_lifetime()
        self._job_peak=0;self._temporary_peak=0;self._child_cpu_peak=0.;self.stage_observations=[]
        expected=POLICY['platform']
        if (platform.system(),platform.machine(),platform.mac_ver()[0])!=(expected['system'],expected['machine'],expected['mac_version']):raise ValueError('GPT2 guard platform unavailable')
        self.hardware=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],env={'PATH':'/usr/bin:/bin:/usr/sbin:/sbin'},timeout=2,text=True).strip()
        if self.hardware!=expected['hardware']:raise ValueError('GPT2 guard hardware unavailable')
        self.source_revision=checked_sources();self.python=OPTIONAL_PYTHON
        if not self.python.is_file():raise ValueError('fixed optional interpreter unavailable')
        if psutil.virtual_memory().available<POLICY['minimum_parent_available_bytes_before_open']:raise ValueError('insufficient available memory')
        parent=Path(job_parent);parent.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(parent).free<POLICY['minimum_disk_free_bytes']:raise ValueError('insufficient volume space')
        self.job=Path(tempfile.mkdtemp(prefix='gpt2-worker-',dir=parent)).resolve()
        (self.job/'output').mkdir();(parent/'outside-sentinel').write_bytes(b'authored GPT2 boundary sentinel')
        self.output_identity=stamp((self.job/'output').stat())[:2]
        try:
            self._acquire_model_slot()
            self.input_bytes=copy_receipt(receipt,self.job/'model',self.check_stop)
            if restore_file is not None:
                source=Path(restore_file)
                if source.is_symlink() or source.stat().st_size>POLICY['checkpoint_bytes']:raise ValueError('restore size bound')
                with source.open('rb') as inp,(self.job/'restore.safetensors').open('xb') as out:
                    data=inp.read(POLICY['checkpoint_bytes']+1)
                    if len(data)>POLICY['checkpoint_bytes']:raise ValueError('restore size bound')
                    out.write(data)
                self.input_bytes+=len(data)
            reads=[self.job,ROOT/'examples/standard_tools/gpt2_tuning',ROOT/'examples/standard_tools/train.py',ROOT/'runtime/gpt2_tuning',self.python.parent.parent.resolve(),self.python.resolve().parent.parent]
            self.profile=seatbelt_profile(reads,self.job,executables=interpreter_executables(self.python));self.profile_revision=hashlib.sha256(self.profile.encode()).hexdigest()
            # profile.sb is the record; the profile itself goes inline (-p), so
            # nothing is read from disk after it was built.
            (self.job/'profile.sb').write_text(self.profile)
            (self.job/'launch.json').write_text(json.dumps({'source_revision':self.source_revision,'profile_revision':self.profile_revision,'policy':POLICY,'input_bytes':self.input_bytes}))
            env=runtime_environment(self.job)
            self.process=subprocess.Popen(['/usr/bin/sandbox-exec','-p',self.profile,str(self.python),'-I',str(ROOT/'examples/standard_tools/gpt2_tuning/worker.py'),str(self.job)],cwd=self.job,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0,pass_fds=(self.lock_fd,))
            self.creation_time=psutil.Process(self.process.pid).create_time();self._start_watchdog()
            self.probe=self.command('probe',{})
        except BaseException:self.abort();raise

    def _acquire_model_slot(self):
        # Retain the pilot's inherited flock: a surviving child holds it even if
        # the app exits before it can reap. This is independent of the app queue.
        path=Path(tempfile.gettempdir())/f'modellab-chat-native-{os.getuid()}.lock'
        fd=os.open(path,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW|os.O_NONBLOCK,0o600)
        try:
            node=os.fstat(fd)
            if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1 or node.st_uid!=os.getuid():
                raise ValueError('native ownership lock is not a private regular file')
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise ModelSlotBusy() from None
            self.lock_fd=fd
        except BaseException:
            os.close(fd);raise

    def _release_model_slot(self):
        fd=getattr(self,'lock_fd',None)
        if fd is not None:
            os.close(fd);self.lock_fd=None

    def _ensure_lifetime(self):
        if hasattr(self,'_state_lock'):return
        self._state_lock=threading.RLock()
        self._lifecycle_lock=threading.RLock()
        self._io_lock=threading.RLock()
        self._command_lock=threading.RLock()
        self._watchdog_stop=threading.Event()
        self._watchdog_thread=None
        self._failure=None
        self._active_deadline=None
        self._closing=False
        self._close_result=None
        self._rss_peak=0
        self._rss_sample_count=0
        # (pid, creation time) of every descendant the watchdog has seen, so one
        # that left the process group can still be signalled at teardown.
        self._descendants=set()

    def _raise_failure(self):
        self._ensure_lifetime()
        with self._state_lock:error=self._failure
        if error is not None:raise error

    def _record_failure(self,error,*,after_close=False):
        self._ensure_lifetime()
        with self._state_lock:
            if self.closed and not after_close:return
            if self._failure is None:
                self._failure=error
                self.stop_reason=type(error).__name__
            if self.closed and after_close:self.write_receipt()
        self._watchdog_stop.set()

    def check_stop(self):
        self._raise_failure()
        self._caller_check_stop()
        if time.monotonic()>=self.stage_deadline:raise TimeoutError('native stage deadline')

    def _check_health(self):
        self.check_stop()
        now=time.monotonic()
        with self._state_lock:
            deadline=self._active_deadline
        if now>=self.started+contract.STAGE_LIMITS['training_seconds']:
            raise TimeoutError('native lifetime deadline')
        if deadline is not None and now>=deadline:raise TimeoutError('native stage deadline')
        if psutil.virtual_memory().available<contract.RESOURCE_POLICY['parent_available_stop_below_bytes']:
            raise RuntimeError('parent memory pressure')
        # All poll/wait/signal operations share this lock: PID ownership cannot
        # be invalidated by another waiter between the checks and killpg.
        with self._lifecycle_lock:
            if self.process.returncode is not None:return
            # Observe exit without collecting: the group stays ours to signal.
            exited=child_exited(self.process)
            self._record_descendants()
            with self._state_lock:closing=self._closing
            if exited:
                if not closing:raise RuntimeError('native worker exited unexpectedly')
                return
            try:rss=psutil.Process(self.process.pid).memory_info().rss
            except psutil.NoSuchProcess:return  # Recheck exit on the next cycle.
        if rss>contract.STAGE_LIMITS['sampled_child_rss_bytes']:
            raise RuntimeError('native child RSS limit')
        with self._state_lock:
            self._rss_peak=max(self._rss_peak,rss)
            self._rss_sample_count+=1
            self.samples.append({'seconds':now-self.started,'rss_bytes':rss})
            if len(self.samples)>15000:del self.samples[0]
        self._check_disk()

    def _descendants_now(self):
        """At teardown, under the lifecycle lock: record descendants again and
        return them. The child must still be ours and uncollected (or this
        raises), and the watchdog's descendant limit does not stop teardown."""
        child_exited(self.process)
        try:self._record_descendants()
        except RuntimeError as error:
            if str(error)!='native descendant limit':raise
        return frozenset(self._descendants)

    def _record_descendants(self):
        try:children=psutil.Process(self.process.pid).children(recursive=True)
        except psutil.NoSuchProcess:children=[]
        for descendant in children:
            try:self._descendants.add((descendant.pid,descendant.create_time()))
            except psutil.NoSuchProcess:pass
        if len(self._descendants)>MAX_DESCENDANTS:raise RuntimeError('native descendant limit')

    def _check_disk(self):
        total=0;temporary=0;entries=0
        for parent,dirs,files in os.walk(self.job,followlinks=False):
            for name in dirs+files:
                entries+=1
                if entries>1024:raise ValueError('job entry cap')
                p=Path(parent)/name
                try:node=p.lstat()
                except FileNotFoundError:continue
                if stat.S_ISLNK(node.st_mode):raise ValueError('job link refused')
                if stat.S_ISREG(node.st_mode):
                    total+=node.st_size
                    if name.startswith('.') or 'cache' in p.relative_to(self.job).parts:temporary+=node.st_size
        self._job_peak=max(self._job_peak,total);self._temporary_peak=max(self._temporary_peak,temporary)
        if total>POLICY['job_bytes'] or temporary>POLICY['temporary_bytes']:raise ValueError('job write budget')
        if shutil.disk_usage(self.job).free<MIN_WRITE_FREE:raise ValueError('disk pressure')
        if stamp((self.job/'output').lstat())[:2]!=self.output_identity:raise ValueError('output directory replaced')
        try:
            cpu=psutil.Process(self.process.pid).cpu_times();self._child_cpu_peak=max(self._child_cpu_peak,cpu.user+cpu.system)
        except psutil.NoSuchProcess:pass

    def _start_watchdog(self):
        self._ensure_lifetime()
        with self._state_lock:
            if self._watchdog_thread is not None or self.closed:return
            self._watchdog_thread=threading.Thread(target=self._watch_lifetime,
                name='gpt2-proof-watchdog',daemon=True)
            self._watchdog_thread.start()

    def _watch_lifetime(self):
        try:
            while not self._watchdog_stop.is_set():
                self._check_health()
                with self._state_lock:
                    deadline=self.started+contract.STAGE_LIMITS['training_seconds']
                    if self._active_deadline is not None:deadline=min(deadline,self._active_deadline)
                self._watchdog_stop.wait(max(0,min(contract.STAGE_LIMITS['sample_interval_ms']/1000,
                                                  deadline-time.monotonic())))
        except BaseException as error:
            self._record_failure(error)
            try:self._finish(force=True)
            except BaseException as cleanup_error:
                # Preserve the original refusal; a failed reap remains visible.
                with self._state_lock:self._cleanup_error=type(cleanup_error).__name__

    def _join_watchdog(self):
        thread=self._watchdog_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3)
            if thread.is_alive():raise RuntimeError('native watchdog exit unconfirmed')

    def _take_reply(self,command,sequence):
        if b'\n' not in self.buffer:return None
        line,self.buffer=self.buffer.split(b'\n',1)
        reply=decode(line)
        if (reply['sequence'],reply['command'])!=(sequence,command):raise ValueError('worker reply identity')
        return reply['payload']

    def command(self,command,payload):
        self._ensure_lifetime()
        with self._command_lock:
            with self._state_lock:failed=self._failure is not None
            if failed:self.abort()
            self._raise_failure()
            if self.closed:raise ValueError('worker closed')
            limits=contract.STAGE_LIMITS
            duration=POLICY['stages'][command]
            command_started=time.monotonic()
            deadline=min(self.started+limits['training_seconds'],time.monotonic()+duration)
            with self._state_lock:
                self.stage_deadline=deadline
                self._active_deadline=deadline
                self._closing=command=='close'
            self.sequence+=1
            self._start_watchdog()
            try:
                self._check_health()
                if command in ('prepare','open','restore'):self.receipt.recheck(self.check_stop)
                if command in ('open','restore') and psutil.virtual_memory().available<contract.RESOURCE_POLICY['minimum_parent_available_bytes_before_open']:
                    raise RuntimeError('insufficient parent available memory before model open')
                frame=encode(command,payload,self.sequence)
                if len(frame)>8192:raise ValueError('request bound')
                with self._io_lock:
                    self._raise_failure()
                    self.process.stdin.write(frame)
                exited=False
                while True:
                    self._raise_failure()
                    self.check_stop()
                    with self._io_lock:
                        self._raise_failure()
                        reply=self._take_reply(command,self.sequence)
                        if reply is None:
                            # poll, not select: the lab process can hold more
                            # than FD_SETSIZE (1024) descriptors.
                            streams={s.fileno():s for s in (self.process.stdout,self.process.stderr)}
                            poller=select.poll()
                            for fd in streams:poller.register(fd,select.POLLIN)
                            read=0
                            for fd,_ in poller.poll(0 if exited else 125):
                                stream=streams[fd]
                                block=os.read(fd,65536)
                                if stream is self.process.stdout:
                                    self.buffer+=block;read+=len(block)
                                    if len(self.buffer)>MAX_FRAME:raise ValueError('native reply bound')
                                else:
                                    self.stderr+=block
                                    if len(self.stderr)>65536:raise ValueError('native stderr bound')
                    if reply is not None:
                        with self._state_lock:
                            self._raise_failure()
                            self.stage_observations.append({'command':command,'wall_seconds':time.monotonic()-command_started,'result_cpu_seconds':reply.get('operation_cpu_seconds')})
                            return reply
                    # Once the child has exited, all it wrote is in the pipe, but it can have
                    # written its reply after the read wait came back empty (lab-cug), and a
                    # descendant can hold the pipe open, so no end of file need come: read
                    # without waiting until a pass brings nothing more, and only then judge.
                    if exited:
                        if not read and b'\n' not in self.buffer:raise RuntimeError('native incomplete reply at exit')
                    else:
                        with self._lifecycle_lock:exited=child_exited(self.process)
            except BaseException as error:
                self._record_failure(error,after_close=True)
                self._finish(force=True)
                self._join_watchdog()
                self._raise_failure()
            finally:
                with self._state_lock:
                    self._active_deadline=None
                    self.stage_deadline=self.started+limits['training_seconds']

    def _finish(self,*,force):
        self._ensure_lifetime()
        self._watchdog_stop.set()
        with self._lifecycle_lock:
            if self.closed:return
            if self.process is not None and self.process.returncode is None:
                # Record descendants again just before signalling and on each
                # pass of the waits: a grandchild that left the group with
                # setsid() between two watchdog samples is still the worker's
                # child while the worker lives.
                descendants=self._descendants_now
                if force:self.signal_outcome=signal_owned_group(self.process,self.creation_time,descendants())
                if not wait_exited(self.process,refresh=descendants):
                    self.write_receipt()
                    raise RuntimeError('owned child exit unconfirmed')
                # The child has exited but is not collected, so its group is
                # still ours: on every path, SIGKILL the group and each recorded
                # descendant, and collect only once none is alive.
                if not reap_owned_group(self.process,self.creation_time,descendants):
                    self.write_receipt()
                    raise RuntimeError('owned process group exit unconfirmed')
                self.process.wait(timeout=REAP_SECONDS)
            if self.process is not None:
                if not force and self.process.returncode:
                    self._record_failure(RuntimeError('worker close failed'))
                with self._io_lock:
                    for stream in (self.process.stdin,self.process.stdout,self.process.stderr):
                        try:
                            if not stream.closed:stream.close()
                        except BrokenPipeError:pass
            self._release_model_slot()
            self._remove_model_snapshot()
            # Receipt and closed flag share the failure lock: a watchdog failure
            # before finalisation is recorded; a later callback cannot rewrite success.
            with self._state_lock:
                self.write_receipt()
                self.closed=True

    def abort(self):
        self._ensure_lifetime()
        if not self.closed:self._record_failure(InterruptedError('native worker aborted'))
        self._finish(force=True)
        self._join_watchdog()

    def write_receipt(self):
        if not hasattr(self,'job'):return
        with self._state_lock:
            samples=list(self.samples)
            value=dict(return_code=self.process.returncode if self.process else None,
                child_exit_confirmed=self.process is not None and self.process.returncode is not None,
                signal_outcome=self.signal_outcome,stop_reason=self.stop_reason,profile_revision=self.profile_revision,
                source_revision=self.source_revision,hardware=getattr(self,'hardware',None),wall_seconds=time.monotonic()-self.started,
                peak_sampled_child_rss_bytes=max(self._rss_peak,max((s['rss_bytes'] for s in samples),default=0)),
                rss_sample_count=self._rss_sample_count,sample_interval_ms=125,samples=samples,
                checkpoint_observations=getattr(self,'checkpoint_observations',[]),
                policy=POLICY,stage_observations=getattr(self,'stage_observations',[]),input_bytes=getattr(self,'input_bytes',0),
                sampled_peak_job_bytes=getattr(self,'_job_peak',0),sampled_peak_temporary_bytes=getattr(self,'_temporary_peak',0),
                observed_child_cpu_seconds=getattr(self,'_child_cpu_peak',0),parent_loaded_model_bytes=False)
        (self.job/'supervisor.json').write_text(json.dumps(value,allow_nan=False))
        (self.job/'stderr.log').write_bytes(self.stderr)

    def close(self):
        self._ensure_lifetime()
        with self._command_lock:
            try:
                self._raise_failure()
                if self.closed:return self._close_result
                result=self.command('close',{})
                self.receipt.recheck(self.check_stop)
                with self._state_lock:
                    self._raise_failure()
                    self._close_result=result
                self._finish(force=False)
                self._join_watchdog()
                self._raise_failure()
                if self.process.returncode:raise RuntimeError('worker close failed')
                return result
            except BaseException as error:
                self._record_failure(error,after_close=True)
                self._finish(force=True)
                self._join_watchdog()
                self._raise_failure()

    def _remove_model_snapshot(self):
        # The snapshot is job-owned and the child has exited before cleanup.
        model=self.job/'model'
        if model.is_dir() and not model.is_symlink():shutil.rmtree(model)

    def __enter__(self):return self
    def __exit__(self,*error):
        self.abort()

