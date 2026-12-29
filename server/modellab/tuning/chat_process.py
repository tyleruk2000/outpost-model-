"""Supervise fixed native Qwen code behind the pilot-proven macOS Seatbelt fence.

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
from . import chat_lesson_contract as contract
from .chat_protocol import encode,decode,MAX_FRAME
from ..errors import LabError
ROOT=Path(__file__).resolve().parents[3]


def runtime_environment(job):
    cache=job/'cache';cache.mkdir(exist_ok=True)
    return {'PATH':'/usr/bin:/bin:/usr/sbin:/sbin','TMPDIR':str(cache),'XDG_CACHE_HOME':str(cache),
        'HF_HOME':str(cache/'hub'),'HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1',
        'TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'4',
        'VECLIB_MAXIMUM_THREADS':'4','PYTORCH_ENABLE_MPS_FALLBACK':'0','PYTHONHASHSEED':'0',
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

    With ``executables`` (every launch passes them; a real child of each was
    shown to run under them): exec only of those files, and signals only to
    the child itself.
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


class ModelSlotBusy(LabError):
    """The shared native model slot (an inherited flock) is held: by another
    native job, or by a process an earlier one left running with the lock."""
    def __init__(self):
        super().__init__('model_slot_busy',SLOT_BUSY_MESSAGE,SLOT_BUSY_HINT,status=409)


REAP_SECONDS=2.
MAX_DESCENDANTS=256
# stderr.log keeps this much of the child's error output; the receipt counts the bytes
# read after it (stderr_discarded_bytes). Passing it no longer ends the child.
STDERR_KEPT_BYTES=65536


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
    directory=ROOT/'runtime/chat_tuning'
    manifest=json.loads((directory/'source-hashes.json').read_bytes())
    for relative,sha in manifest.items():
        if not relative.startswith(('examples/standard_tools/chat_tuning/','runtime/chat_tuning/')) or '..' in Path(relative).parts:
            raise ValueError('invalid fixed source inventory')
        path=ROOT/relative
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('trusted runtime source changed')
    frozen=json.loads((directory/'policy.json').read_bytes())
    for key,value in [('recipe',contract.RECIPE),('runtime',contract.RUNTIME),('limits',contract.STAGE_LIMITS),
                      ('resource_policy',contract.RESOURCE_POLICY),('asset_revision',contract.ASSET_REVISION),
                      ('fixture_revision',contract.FIXTURE_SHA256),('decoding',contract.DECODING)]:
        if frozen[key]!=value:raise ValueError('runtime policy differs from frozen contract')
    return contract.digest(manifest)


# The learn-or-look-up lesson's Qwen arms run a second fixed child in the same fence.
# Its lock names its own files and the chat-tuning files it imports; nothing else.
NOTES_LOCK='runtime/chat_notes/source-hashes.json'
NOTES_IMPORTS=frozenset(('examples/standard_tools/chat_tuning/__init__.py','examples/standard_tools/chat_tuning/common.py',
                         'runtime/chat_tuning/policy.json'))


def checked_notes_sources():
    """Check the notes child's lock (and, through checked_sources, the policy it reads)."""
    checked_sources()
    manifest=json.loads((ROOT/NOTES_LOCK).read_bytes())
    for relative,sha in manifest.items():
        if (not (relative.startswith('examples/standard_tools/chat_notes/') or relative in NOTES_IMPORTS)
                or '..' in Path(relative).parts):
            raise ValueError('invalid fixed source inventory')
        path=ROOT/relative
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('trusted runtime source changed')
    if not NOTES_IMPORTS<=set(manifest) or 'examples/standard_tools/chat_notes/worker.py' not in manifest:
        raise ValueError('invalid fixed source inventory')
    return contract.digest(manifest)


# role -> (entry script, the fixed folders it reads besides the job and the interpreter)
ROLES={'lesson':('examples/standard_tools/chat_tuning/worker.py',('examples/standard_tools/chat_tuning','runtime/chat_tuning')),
       'notes':('examples/standard_tools/chat_notes/worker.py',('examples/standard_tools/chat_notes',
                'examples/standard_tools/chat_tuning','runtime/chat_tuning'))}


# The commands each child understands; the parent refuses any other before writing it.
ROLE_COMMANDS={'lesson':frozenset(('prepare','open','update','save','restore','evaluate','close','probe')),
               'notes':frozenset(('probe','open','answer','learn','close'))}


def stage_seconds(command):
    """How long one command may take: the frozen stage limits, by kind of work."""
    limits=contract.STAGE_LIMITS
    if command in ('prepare','probe'):return limits['prepare_seconds']
    if command in ('open','restore'):return limits['load_restore_seconds']
    if command in ('evaluate','answer'):return limits['inference_seconds']
    return limits['training_seconds']


def copy_receipt(receipt,destination,check_stop,*,weights):
    """Copy from the checked open descriptor, never reopen its source pathname."""
    receipt.recheck(check_stop)
    destination.mkdir()
    for name,handle in receipt.files.items():
        if name=='model.safetensors' and not weights:continue
        check_stop()
        with handle.open() as source,(destination/name).open('xb') as target:
            while block:=source.read(2**20):
                check_stop();target.write(block)
            target.flush();os.fsync(target.fileno())
        (destination/name).chmod(0o400)
    receipt.recheck(check_stop)


class NativeWorker:
    """One serial trusted job; queue owner must hold its shared training slot."""
    def __init__(self,receipt,check_stop=lambda:None,*,weights=True,job_parent=None,restore_file=None,role='lesson'):
        # The role is checked before anything else: the notes child always reads the
        # weights and never restores a checkpoint.
        if role not in ROLES or (role=='notes' and (not weights or restore_file is not None)):
            raise ValueError('unknown native role or options')
        self.role=role
        self.process=None;self.creation_time=None;self.lock_fd=None;self.sequence=0;self.buffer=b'';self.stderr=b''
        self.samples=[];self.checkpoint_observations=[];self._caller_check_stop=check_stop;self.receipt=receipt;self.closed=False
        self.started=time.monotonic();self.signal_outcome=None;self.stop_reason=None;self.profile_revision=None
        self.stage_deadline=self.started+contract.STAGE_LIMITS['verify_seconds']
        self._ensure_lifetime()
        if platform.system()!='Darwin' or platform.machine()!='arm64' or platform.mac_ver()[0]!='15.6.1':
            raise ValueError('native guard is unavailable on this unmeasured platform')
        self.hardware=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],
            env={'PATH':'/usr/bin:/bin:/usr/sbin:/sbin'},timeout=2,text=True).strip()
        if self.hardware!='Apple M2 Max':raise ValueError('native device evidence is unavailable for this hardware')
        self.source_revision=checked_sources() if role=='lesson' else checked_notes_sources()
        frozen=json.loads((ROOT/'runtime/chat_tuning/policy.json').read_bytes())
        if receipt.asset_revision!=contract.ASSET_REVISION or set(receipt.files)!=set(frozen['asset_files']):
            raise ValueError('sole admitted asset receipt required')
        self.python=ROOT/'examples/standard_tools/.venv/bin/python'
        if not self.python.is_file():raise ValueError('optional native tools unavailable')
        if psutil.virtual_memory().available<contract.RESOURCE_POLICY['minimum_parent_available_bytes_before_open']:
            raise ValueError('insufficient parent available memory')
        parent=Path(job_parent) if job_parent else Path(tempfile.mkdtemp(prefix='modellab-chat-'))
        parent.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(parent).free<contract.disk_budget()['admission_required_bytes']:
            raise ValueError('insufficient job volume space')
        self.job=Path(tempfile.mkdtemp(prefix='worker-',dir=parent)).resolve()
        (self.job/'output').mkdir();(parent/'outside-sentinel').write_bytes(b'authored disposable boundary sentinel')
        try:
            if weights:self._acquire_model_slot()
            copy_receipt(receipt,self.job/'model',self.check_stop,weights=weights)
            if restore_file is not None:
                with restore_file.open() as source,(self.job/'restore.safetensors').open('xb') as out:
                    data=source.read(contract.STAGE_LIMITS['checkpoint_bytes']+1)
                    if len(data)>contract.STAGE_LIMITS['checkpoint_bytes']:raise ValueError('restore size bound')
                    out.write(data)
            entry,folders=ROLES[role]
            reads=[self.job,*(ROOT/folder for folder in folders),
                   self.python.parent.parent.resolve(),self.python.resolve().parent.parent]
            self.profile=seatbelt_profile(reads,self.job,executables=interpreter_executables(self.python));self.profile_revision=hashlib.sha256(self.profile.encode()).hexdigest()
            # profile.sb is the record; the profile itself goes inline (-p), so
            # nothing is read from disk after it was built.
            (self.job/'profile.sb').write_text(self.profile)
            env=runtime_environment(self.job)
            self.process=subprocess.Popen(['/usr/bin/sandbox-exec','-p',self.profile,str(self.python),'-I',
                str(ROOT/entry),str(self.job)],cwd=self.job,env=env,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0,pass_fds=(() if self.lock_fd is None else (self.lock_fd,)))
            self.creation_time=psutil.Process(self.process.pid).create_time()
            self._start_watchdog()
            self.probe=self.command('probe',{})
        except BaseException:
            self.abort();raise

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
        self._stderr_discarded=0  # error output read past STDERR_KEPT_BYTES and not kept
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

    def _start_watchdog(self):
        self._ensure_lifetime()
        with self._state_lock:
            if self._watchdog_thread is not None or self.closed:return
            self._watchdog_thread=threading.Thread(target=self._watch_lifetime,
                name='chat-native-watchdog',daemon=True)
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
            if command not in ROLE_COMMANDS[getattr(self,'role','lesson')]:raise ValueError('command not admitted for this child')
            limits=contract.STAGE_LIMITS
            duration=stage_seconds(command)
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
                if command=='open' and psutil.virtual_memory().available<contract.RESOURCE_POLICY['minimum_parent_available_bytes_before_open']:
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
                                    # Keep the first 64 KiB of error output and count the rest:
                                    # on MPS the child's graph-cache warnings alone can pass it.
                                    room=max(0,STDERR_KEPT_BYTES-len(self.stderr))
                                    self.stderr+=block[:room]
                                    with self._state_lock:self._stderr_discarded+=len(block)-min(room,len(block))
                    if reply is not None:
                        with self._state_lock:
                            self._raise_failure()
                            if command=='save':
                                mps=reply['mps_observation']
                                observation=contract.ResourceObservation(
                                    child_rss_bytes=self.samples[-1]['rss_bytes'],
                                    mps_driver_bytes=mps['driver_bytes'] if mps else None,
                                    mps_active_bytes=mps['allocated_bytes'] if mps else None,
                                    elapsed_seconds=time.monotonic()-self.started,sample_interval_ms=125,
                                    device=reply['manifest']['identity']['device'])
                                reply['resources']=observation.model_dump(mode='json')
                                self.checkpoint_observations.append({'step':reply['manifest']['step'],
                                    'checkpoint_revision':reply['sha256'],'resources':reply['resources']})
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
                stderr_discarded_bytes=self._stderr_discarded,
                checkpoint_observations=getattr(self,'checkpoint_observations',[]))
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


def prepare_authored(receipt,check_stop):
    """Tokeniser-only explicit operation; return the canonical validated DTO."""
    with NativeWorker(receipt,check_stop,weights=False) as worker:
        raw=worker.command('prepare',{})
        # Canonical identity is based on validated model JSON (including defaults).
        result=contract.Preparation.model_validate(raw)
        body=result.model_dump(mode='json');body.pop('preparation_revision')
        revision=contract.digest(body)
        result=contract.Preparation.model_validate({**body,'preparation_revision':revision})
        contract.training_inbox(result)
        worker.close()
        return result


def step_evidence(run_id,identity,preparation,saved,update,resources):
    """Validate native operands into the frozen reader contract, without a forward pass."""
    identity=contract.RunIdentity.model_validate(identity)
    preparation=contract.Preparation.model_validate(preparation)
    step=saved['manifest']['step']
    if saved['manifest']['identity']!=identity.model_dump(mode='json'):raise ValueError('saved identity mismatch')
    capture=None
    if step==1 and update is not None:
        raw=update['capture']
        capture=dict(parameter=raw['parameter'],shape=raw['shape'],indices=[raw['row'],raw['column']],
            target_position=raw['target_position'],target_token_id=raw['target_token_id'],before=raw['before'],
            raw_gradient=raw['gradient'],clip_scale=raw['clip_scale'],effective_gradient=raw['gradient_after_clip'],
            first_moment=raw['first_moment'],second_moment=raw['second_moment'],optimiser_step=raw['optimiser_step'],
            after=raw['after'],probability_before=raw['probability_before'],probability_after=raw['probability_after'])
    checkpoint=dict(run_id=run_id,step=step,next_cursor=step,identity=identity.model_dump(mode='json'),
        checkpoint_revision=saved['sha256'],format='safetensors',optimiser='adamw' if step else 'empty',
        capture=capture,capture_unavailable_reason=None if capture else 'The selected step has no nominated coordinate capture.')
    if step and (update is None or update['step']!=step):raise ValueError('saved update evidence missing or wrong step')
    return contract.StepEvidence.model_validate(dict(checkpoint=checkpoint,
        row=preparation.rows[(step-1)%4].model_dump(mode='json') if step else None,
        targets=update['targets'] if step else [],native_loss=update['loss'] if step else None,
        unavailable_reason=None if step else 'No update has occurred.',resources=resources))
