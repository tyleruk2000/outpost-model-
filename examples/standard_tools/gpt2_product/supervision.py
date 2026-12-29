"""Supervise configured GPT-2 product code behind the pilot-proven macOS Seatbelt fence.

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
from uuid import uuid4
import psutil
from .protocol import encode,decode,MAX_FRAME
from .execution import SessionBudget, validate_operation, stage_operation, canonical, MAX_LAUNCH
ROOT=Path(__file__).resolve().parents[3]
POLICY_PATH=ROOT/'runtime/gpt2_product/policy.json'
POLICY=json.loads(POLICY_PATH.read_bytes())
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


def seatbelt_profile(read_roots,job,*,executables):
    """The pilot fence plus two rules (each kept only after a real child ran under it).

    No network; no reads under the protected roots except the read roots;
    writes only to job/output, job/cache and /dev/null; exec only of the
    pinned interpreter's files (``interpreter_executables``); signals only to
    the child itself.
    """
    quote=profile_string
    protected=' '.join(f'(subpath {quote(p)})' for p in
        ('/Users','/Volumes','/private/var/root','/private/var/folders','/private/tmp'))
    reads=' '.join(f'(subpath {quote(str(p))}) (literal {quote(str(p.parent))})' for p in read_roots)
    runnable=' '.join(f'(literal {quote(str(p))})' for p in sorted(executables))
    if not runnable:raise ValueError('Sandbox profile needs the interpreter it runs')
    return ('(version 1)\n(allow default)\n(deny network*)\n'
        f'(deny process-exec)\n(allow process-exec {runnable})\n'
        '(deny signal)\n(allow signal (target self))\n'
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


def _memory_refused(base):
    class Refused(base):
        """Too little free memory to open or continue a run: nothing new was started."""
        def __init__(self,text,*,needed,available):
            super().__init__(text)
            self.gpt2_reason={'cause':'memory_not_started','needed_bytes':int(needed),'available_bytes':int(available)}
    return Refused


def _memory_stopped(base):
    class Stopped(base):
        """Free memory fell below the running limit while a run was working."""
        def __init__(self,*,limit,available,text='parent memory pressure'):
            super().__init__(text)
            self.gpt2_reason={'cause':'memory_stopped','limit_bytes':int(limit),'available_bytes':int(available)}
    return Stopped


# Commands and the watchdog have always raised RuntimeError for memory, and the
# constructor ValueError; each keeps its type.
MemoryRefused=_memory_refused(RuntimeError);MemoryRefused.__name__=MemoryRefused.__qualname__='MemoryRefused'
MemoryStopped=_memory_stopped(RuntimeError);MemoryStopped.__name__=MemoryStopped.__qualname__='MemoryStopped'
LaunchMemoryRefused=_memory_refused(ValueError);LaunchMemoryRefused.__name__=LaunchMemoryRefused.__qualname__='LaunchMemoryRefused'
LaunchMemoryStopped=_memory_stopped(ValueError);LaunchMemoryStopped.__name__=LaunchMemoryStopped.__qualname__='LaunchMemoryStopped'


class StorageStopped(ValueError):
    """A disk or job-size limit was reached; measure is disk_free, job_bytes or temporary_bytes."""
    def __init__(self,text,*,measure,limit,observed):
        super().__init__(text)
        self.gpt2_reason={'cause':'storage','measure':measure,'limit_bytes':int(limit),'observed_bytes':int(observed)}


class DeadlineStopped(TimeoutError):
    """The attempt's time budget, or one step's own limit (scope names the step), ran out."""
    def __init__(self,text,*,scope,seconds):
        super().__init__(text)
        self.gpt2_reason={'cause':'deadline','scope':scope,'seconds':int(seconds)}


def require_free(path,minimum,text,*,extra=0):
    free=shutil.disk_usage(path).free
    if free<minimum+extra:raise StorageStopped(text,measure='disk_free',limit=minimum+extra,observed=free)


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


# The child's exit after close took up to 3.5 s on 26 December 2026 on a Mac at a
# one-minute load of about 48, longer than the earlier 2 s; 5 s leaves room.
REAP_SECONDS=5.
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
    manifest=json.loads((ROOT/'runtime/gpt2_product/source-hashes.json').read_bytes())
    if not manifest:raise ValueError('empty trusted source inventory')
    for relative,sha in manifest.items():
        if relative not in SOURCE_FILES:raise ValueError('unexpected source inventory path')
        path=ROOT/relative
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('trusted GPT2 source changed')
    if set(manifest)!=set(SOURCE_FILES):raise ValueError('incomplete trusted source inventory')
    return hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()

SOURCE_FILES=(
    'server/modellab/fine_tuning/gpt2_comparison_authority.py',
    'server/modellab/fine_tuning/gpt2_constructor.py',
    'examples/standard_tools/gpt2_product/__init__.py',
    'examples/standard_tools/gpt2_product/admission.py',
    'examples/standard_tools/gpt2_product/preparation.py',
    'examples/standard_tools/gpt2_product/execution.py',
    'examples/standard_tools/gpt2_product/training.py',
    'examples/standard_tools/gpt2_product/comparison.py',
    'examples/standard_tools/gpt2_product/protocol.py',
    'examples/standard_tools/gpt2_product/supervision.py',
    'examples/standard_tools/gpt2_product/worker.py',
    'examples/standard_tools/gpt2_tuning/__init__.py',
    'examples/standard_tools/gpt2_tuning/inputs.py',
    'examples/standard_tools/gpt2_tuning/recipe.py',
    'examples/standard_tools/gpt2_tuning/checkpoint.py',
    'examples/standard_tools/gpt2_tuning/probe.py',
    'examples/standard_tools/train.py',
    'runtime/gpt2_product/policy.json',
    'server/modellab/fine_tuning/gpt2_contracts.py',
    'server/modellab/fine_tuning/gpt2_assets.py',
    'server/modellab/fine_tuning/gpt2_activation.py',
    'server/modellab/fine_tuning/gpt2_checkpoint.py',
    'server/modellab/fine_tuning/gpt2_comparison.py',
    'server/modellab/fine_tuning/gpt2_publication.py',
    'server/modellab/fine_tuning/gpt2_training.py',
    'server/modellab/kinds/gpt2_kind.py',
    'server/modellab/training/gpt2_ownership.py',
    'server/modellab/fine_tuning/gpt2_preparation.py',
    'server/modellab/fine_tuning/gpt2_jobs.py',
    'server/modellab/fine_tuning/gpt2_routes.py',
    'server/modellab/fine_tuning/gpt2_services.py',
    'server/modellab/fine_tuning/gpt2_runtime.py',
    'server/modellab/fine_tuning/gpt2_prepare_jobs.py',
    'server/modellab/fine_tuning/gpt2_no_native.py',
    'server/modellab/fine_tuning/gpt2_run_no_native.py',
    'server/modellab/fine_tuning/gpt2_attempt_storage.py',
    'server/modellab/training/custody.py',
    'server/modellab/training/auxiliary.py',
    'server/modellab/training/worker.py',
    'server/modellab/tuning/chat_ownership.py',
    # The Hub half of that guard: chat_ownership.assert_jobs_settled imports it.
    'server/modellab/hub_lesson/jobs.py',
    # The shared prior-job guard reads own-Qwen preparation ledgers through these.
    'server/modellab/fine_tuning/qwen_admission.py',
    'server/modellab/fine_tuning/qwen_constructor.py',
    'server/modellab/fine_tuning/qwen_contracts.py',
    'server/modellab/fine_tuning/qwen_launch.py',
    'server/modellab/fine_tuning/qwen_ledger_io.py',
    # TrainingWorker.start decides private GPT-2 Continue consent through this.
    'server/modellab/training/continue_confirmation.py',
)


def stamp(value):return (value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns)


def copy_receipt(receipt,destination,check_stop,*,weights=True):
    if not weights:raise ValueError('Partial product bundles are unsupported')
    require_free(destination.parent,MIN_WRITE_FREE,'write disk safety bound')
    receipt.copy_to(destination,check_stop)
    return sum(record.bytes for record in receipt.records)


MIN_WRITE_FREE=POLICY['minimum_disk_free_bytes']-POLICY['job_bytes']


class ProductWorker:
    """One serial trusted job; queue owner must hold its shared training slot."""
    def __init__(self,receipt,*,job_parent,lease,check_stop,operation=None,inputs=None,session_budget=None,attempt_storage=None,
                 within_running_attempt=False):
        if lease is None:raise ValueError('shared scheduler lease required')
        lease.assert_active()
        self.lease=lease
        if type(within_running_attempt) is not bool:raise ValueError('running attempt flag must be a bool')
        if within_running_attempt and (operation is None or operation.get('mode')!='train'):
            raise ValueError('Only a training segment can belong to a running attempt')
        # Memory (owner's decision, 6 December 2026). Opening or continuing a run
        # needs minimum_parent_available_bytes_before_open (8 GiB) free: checked
        # here, before the child is launched, and again before the inspect and
        # open/restore commands of the attempt's first segment. While the
        # attempt runs, every later segment of it, and every update and save,
        # is held only to parent_available_stop_below_bytes (4 GiB), checked
        # before each command and by the watchdog every sample interval.
        self._admission_floor=POLICY['parent_available_stop_below_bytes' if within_running_attempt else 'minimum_parent_available_bytes_before_open']
        self._within_running_attempt=within_running_attempt
        self.operation=validate_operation(operation) if operation is not None else None
        if self.operation is not None:
            if not isinstance(session_budget,SessionBudget):raise ValueError('An unchanged parent session budget is required')
            session_budget.check()
            if not isinstance(inputs,dict) or set(inputs)!=set(self.operation['files']):raise ValueError('Owned operation inputs required')
        elif inputs is not None or session_budget is not None:raise ValueError('Operation required for supplied inputs')
        self.session_budget=session_budget
        self._attempt_storage=attempt_storage
        if self.operation is not None and self.operation['mode']=='train':
            from modellab.fine_tuning.gpt2_attempt_storage import AttemptStorage
            if type(attempt_storage) is not AttemptStorage or attempt_storage.lease is not lease or attempt_storage.operation.path!=Path(job_parent):
                raise ValueError('Concrete whole-attempt storage required')
            incoming=sum(item.bytes for item in receipt.records)+sum(item['length'] for item in self.operation['files'].values())
            attempt_storage.check(extra_work=incoming)
        elif attempt_storage is not None:raise ValueError('Training storage supplied to another operation')
        self._operation_inputs=dict(inputs or {})
        self.process=None;self.creation_time=None;self.lock_fd=None;self.sequence=0;self.buffer=b'';self.stderr=b''
        self.samples=[];self.checkpoint_observations=[];self._caller_check_stop=check_stop;self.receipt=receipt;self.closed=False
        self.started=time.monotonic();self.signal_outcome=None;self.stop_reason=None;self.profile_revision=None
        self.stage_deadline=min(self._session_deadline(),self.started+POLICY['stages']['verify']);self._ensure_lifetime()
        self._job_peak=0;self._temporary_peak=0;self._child_cpu_peak=0.;self.stage_observations=[]
        expected=POLICY['platform']
        if (platform.system(),platform.machine(),platform.mac_ver()[0])!=(expected['system'],expected['machine'],expected['mac_version']):raise ValueError('GPT2 guard platform unavailable')
        self.hardware=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],env={'PATH':'/usr/bin:/bin:/usr/sbin:/sbin'},timeout=2,text=True).strip()
        if self.hardware!=expected['hardware']:raise ValueError('GPT2 guard hardware unavailable')
        self.source_revision=checked_sources();self.python=OPTIONAL_PYTHON
        if not self.python.is_file():raise ValueError('fixed optional interpreter unavailable')
        free_memory=psutil.virtual_memory().available
        if free_memory<self._admission_floor:
            if within_running_attempt:raise LaunchMemoryStopped(limit=self._admission_floor,available=free_memory,text='insufficient available memory')
            raise LaunchMemoryRefused('insufficient available memory',needed=self._admission_floor,available=free_memory)
        # The job manager creates this operation directory through held descriptors.
        # Refuse a missing parent instead of creating through unchecked ancestors.
        parent=Path(job_parent)
        require_free(parent,POLICY['minimum_disk_free_bytes'],'insufficient volume space')
        state=getattr(self,'_constructor_custody',None)
        self._job_anchor=JobDirectory(parent,constructor_state=state)
        self.job=self._job_anchor.path
        self._job_anchor.mkdir('output')
        self._job_anchor.mkdir('model')
        self.model_identity=stamp((self.job/'model').lstat())[:2]
        self.output_identity=stamp((self.job/'output').stat())[:2]
        try:
            self._acquire_model_slot()
            self.input_bytes=copy_receipt(receipt,self.job/'model',self.check_stop)
            if self.operation is not None:
                expected_extra=sum(record['length'] for record in self.operation['files'].values())
                if self.input_bytes+expected_extra>POLICY['job_bytes']:
                    raise StorageStopped('Input job bound',measure='job_bytes',limit=POLICY['job_bytes'],observed=self.input_bytes+expected_extra)
                require_free(self.job,MIN_WRITE_FREE,'Input disk bound',extra=expected_extra)
                self.input_bytes+=stage_operation(self._job_anchor,self.operation,self._operation_inputs,self.check_stop)
            reads=[self.job,*(ROOT/name for name in SOURCE_FILES),ROOT/'runtime/gpt2_product/source-hashes.json',
                   self.python.parent.parent.resolve(),self.python.resolve().parent.parent]
            self.profile=seatbelt_profile(reads,self.job,executables=interpreter_executables(self.python));self.profile_revision=hashlib.sha256(self.profile.encode()).hexdigest()
            self._job_anchor.write('profile.sb',self.profile.encode())
            launch={'source_revision':self.source_revision,'profile_revision':self.profile_revision,'policy':POLICY,'input_bytes':self.input_bytes}
            if self.operation is not None:launch.update(operation=self.operation,session_budget=self.session_budget.as_dict())
            raw=canonical(launch)
            if len(raw)>MAX_LAUNCH:raise ValueError('Launch manifest bound')
            self._job_anchor.write('launch.json',raw)
            env=runtime_environment(self.job)
            self._capture_staged_inputs()
            if checked_sources()!=self.source_revision:raise ValueError('Trusted GPT2 source changed before launch')
            self.check_stop()
            # Last, after the slow source hashing: a file placed meanwhile is counted
            # before the child exists. Every fallible check precedes the launch marker.
            if self._attempt_storage is not None:self._attempt_storage.check()
            if state is not None:state.mark_launch_attempted()
            # Inline (-p), not by path (-f): nothing is read from disk between
            # building the profile and sandbox-exec applying it. profile.sb is
            # the record whose digest the launch manifest names.
            self.process=subprocess.Popen(['/usr/bin/sandbox-exec','-p',self.profile,str(self.python),'-I','-B',str(ROOT/'examples/standard_tools/gpt2_product/worker.py'),str(self.job)],cwd=self.job,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0,pass_fds=(self.lock_fd,))
            self.creation_time=psutil.Process(self.process.pid).create_time();self._start_watchdog()
            self.probe=self.command('probe',{})
        except BaseException:self.abort();raise

    def _session_deadline(self):
        budget=getattr(self,'session_budget',None)
        return budget.deadline_monotonic if budget is not None else self.started+contract.STAGE_LIMITS['training_seconds']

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
        self.lease.assert_active()
        if hasattr(self,'_job_anchor'):self._job_anchor.recheck()
        self._caller_check_stop()
        budget=getattr(self,'session_budget',None)
        if budget is not None:budget.check()
        for owned in getattr(self,'_operation_inputs',{}).values():owned.recheck()
        if time.monotonic()>=self.stage_deadline:raise self._deadline_error('native stage deadline')

    def _deadline_error(self,text):
        """Name what ran out: the attempt's whole budget, or the current step's limit."""
        budget=getattr(self,'session_budget',None)
        if time.monotonic()>=self._session_deadline():
            seconds=(budget.deadline_monotonic-budget.started_monotonic) if budget is not None else contract.STAGE_LIMITS['training_seconds']
            return DeadlineStopped('native lifetime deadline',scope='attempt',seconds=seconds)
        command=getattr(self,'_active_command',None)
        stage={'inspect':'verify','preflight':'open'}.get(command,command) or 'verify'
        return DeadlineStopped(text,scope=stage,seconds=POLICY['stages'][stage])

    def _check_health(self):
        self.check_stop()
        now=time.monotonic()
        with self._state_lock:
            deadline=self._active_deadline
        if now>=self._session_deadline():
            raise self._deadline_error('native lifetime deadline')
        if deadline is not None and now>=deadline:raise self._deadline_error('native stage deadline')
        free_memory=psutil.virtual_memory().available
        if free_memory<contract.RESOURCE_POLICY['parent_available_stop_below_bytes']:
            raise MemoryStopped(limit=contract.RESOURCE_POLICY['parent_available_stop_below_bytes'],available=free_memory)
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
        attempt=getattr(self,'_attempt_storage',None)
        if attempt is not None:attempt.check()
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
        if total>POLICY['job_bytes']:raise StorageStopped('job write budget',measure='job_bytes',limit=POLICY['job_bytes'],observed=total)
        if temporary>POLICY['temporary_bytes']:
            raise StorageStopped('job write budget',measure='temporary_bytes',limit=POLICY['temporary_bytes'],observed=temporary)
        require_free(self.job,MIN_WRITE_FREE,'disk pressure')
        if stamp((self.job/'output').lstat())[:2]!=self.output_identity:raise ValueError('output directory replaced')
        try:
            cpu=psutil.Process(self.process.pid).cpu_times();self._child_cpu_peak=max(self._child_cpu_peak,cpu.user+cpu.system)
        except psutil.NoSuchProcess:pass

    def _start_watchdog(self):
        self._ensure_lifetime()
        with self._state_lock:
            if self._watchdog_thread is not None or self.closed:return
            self._watchdog_thread=threading.Thread(target=self._watch_lifetime,
                name='gpt2-product-watchdog',daemon=True)
            self._watchdog_thread.start()

    def _watch_lifetime(self):
        try:
            while not self._watchdog_stop.is_set():
                self._check_health()
                with self._state_lock:
                    deadline=self._session_deadline()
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
            duration=POLICY['stages'][{'inspect':'verify','preflight':'open'}.get(command,command)]
            command_started=time.monotonic()
            deadline=min(self._session_deadline(),time.monotonic()+duration)
            with self._state_lock:
                self.stage_deadline=deadline
                self._active_deadline=deadline
                self._active_command=command
                self._closing=command=='close'
            self.sequence+=1
            self._start_watchdog()
            try:
                self._check_health()
                if command in ('inspect','preflight','prepare','open','restore','compare'):self.receipt.recheck(self.check_stop)
                # update and save are held only to the running limit, which
                # _check_health has just applied; see __init__ for the rule.
                if command in ('inspect','preflight','prepare','open','restore','compare'):
                    floor=getattr(self,'_admission_floor',contract.RESOURCE_POLICY['minimum_parent_available_bytes_before_open'])
                    free_memory=psutil.virtual_memory().available
                    if free_memory<floor:
                        # A running attempt's floor is the running limit: falling below
                        # it after the health check is a stop, as it would be a moment later.
                        if getattr(self,'_within_running_attempt',False):raise MemoryStopped(limit=floor,available=free_memory)
                        raise MemoryRefused('insufficient parent available memory before model open',needed=floor,available=free_memory)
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
                self._remove_staged_inputs()
                self._raise_failure()
            finally:
                with self._state_lock:
                    self._active_deadline=None
                    self.stage_deadline=self._session_deadline()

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
        self._remove_staged_inputs()
        state=getattr(self,'_constructor_custody',None)
        if state is not None:state.publish_terminal()
        if hasattr(self,'_job_anchor'):self._job_anchor.close()

    def write_receipt(self):
        if not hasattr(self,'job'):return
        with self._state_lock:
            samples=list(self.samples)
            value=dict(return_code=self.process.returncode if self.process else None,
                child_exit_confirmed=self.process is not None and self.process.returncode is not None,
                signal_outcome=self.signal_outcome,stop_reason=self.stop_reason,profile_revision=self.profile_revision,
                session_budget=self.session_budget.as_dict() if getattr(self,'session_budget',None) is not None else None,
                source_revision=self.source_revision,hardware=getattr(self,'hardware',None),wall_seconds=time.monotonic()-self.started,
                peak_sampled_child_rss_bytes=max(self._rss_peak,max((s['rss_bytes'] for s in samples),default=0)),
                rss_sample_count=self._rss_sample_count,sample_interval_ms=125,samples=samples,
                checkpoint_observations=getattr(self,'checkpoint_observations',[]),
                policy=POLICY,stage_observations=getattr(self,'stage_observations',[]),input_bytes=getattr(self,'input_bytes',0),
                sampled_peak_job_bytes=getattr(self,'_job_peak',0),sampled_peak_temporary_bytes=getattr(self,'_temporary_peak',0),
                observed_child_cpu_seconds=getattr(self,'_child_cpu_peak',0),parent_loaded_model_bytes=False,
                whole_attempt_peak_job_bytes=getattr(getattr(self,'_attempt_storage',None),'peak_job_bytes',None),
                whole_attempt_peak_temporary_bytes=getattr(getattr(self,'_attempt_storage',None),'peak_temporary_bytes',None))
        with self._job_anchor._handle_lock:
            if self._job_anchor.handles:
                self._job_anchor.write('supervisor.json',json.dumps(value,allow_nan=False).encode(),replace=True)
                self._job_anchor.write('stderr.log',self.stderr,replace=True)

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
                self._remove_staged_inputs()
                self._raise_failure()
                if self.process.returncode:raise RuntimeError('worker close failed')
                state=getattr(self,'_constructor_custody',None)
                if state is not None:state.publish_terminal()
                self._job_anchor.close()
                return result
            except BaseException as error:
                self._record_failure(error,after_close=True)
                self._finish(force=True)
                self._join_watchdog()
                self._remove_staged_inputs()
                self._raise_failure()

    def _capture_staged_inputs(self):
        self._staged_input_stamps={}
        operation=getattr(self,'operation',None)
        if operation is not None:
            for record in operation['files'].values():
                name=record['name']
                self._staged_input_stamps[name]=stamp(os.stat(name,dir_fd=self._job_anchor.fd,follow_symlinks=False))
        self._cache_identity=stamp(os.stat('cache',dir_fd=self._job_anchor.fd,follow_symlinks=False))[:2]

    def _remove_staged_inputs(self):
        # These copies are disposable only after all execution custody settles.
        watchdog=getattr(self,'_watchdog_thread',None)
        if watchdog is threading.current_thread():return
        if (self.process is not None and self.process.returncode is None) or self.lock_fd is not None or (watchdog is not None and watchdog.is_alive()):

            raise RuntimeError('Native staged-input cleanup is not settled')
        if not hasattr(self,'_staged_input_stamps'):return
        with self._lifecycle_lock:
            self._job_anchor.recheck()
            for name,before in list(self._staged_input_stamps.items()):
                current=os.stat(name,dir_fd=self._job_anchor.fd,follow_symlinks=False)
                if not stat.S_ISREG(current.st_mode) or stamp(current)!=before:raise ValueError('Staged input changed')
                os.unlink(name,dir_fd=self._job_anchor.fd);del self._staged_input_stamps[name]
            if self._cache_identity is not None:
                node=os.stat('cache',dir_fd=self._job_anchor.fd,follow_symlinks=False)
                if not stat.S_ISDIR(node.st_mode) or stamp(node)[:2]!=self._cache_identity:raise ValueError('Owned cache changed')
                shutil.rmtree('cache',dir_fd=self._job_anchor.fd);self._cache_identity=None
            self._job_anchor.recheck()

    def _remove_model_snapshot(self):
        # The snapshot is job-owned and the child has exited before cleanup.
        model=self.job/'model'
        node=os.stat('model',dir_fd=self._job_anchor.fd,follow_symlinks=False)
        if stamp(node)[:2]!=self.model_identity or not stat.S_ISDIR(node.st_mode):raise ValueError('model snapshot changed')
        shutil.rmtree('model',dir_fd=self._job_anchor.fd)

    def __enter__(self):return self
    def __exit__(self,*error):
        self.abort()



class JobDirectory:
    """Owned temporary directory created through held, non-link ancestors."""
    def __init__(self,parent,*,constructor_state=None):
        self._handle_lock=threading.RLock()
        self.handles=[]
        self.path=None
        try:
            parent=Path(os.path.abspath(parent))
            fd=os.open('/',os.O_RDONLY|os.O_DIRECTORY)
            self.handles.append((fd,None,'/',os.fstat(fd)))
            for component in parent.parts[1:]:
                previous=fd
                fd=os.open(component,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=previous)
                self.handles.append((fd,previous,component,os.fstat(fd)))
            self.parent_fd=fd
            name='gpt2-worker-'+uuid4().hex
            if constructor_state is not None:constructor_state.begin_allocation()
            os.mkdir(name,0o700,dir_fd=fd)
            previous=fd
            fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=previous)
            self.handles.append((fd,previous,name,os.fstat(fd)))
            self.fd=fd;self.path=parent/name
            if constructor_state is not None:constructor_state.bind_child(self)
            self.sentinel='outside-sentinel-'+name
            sentinel=os.open(self.sentinel,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.parent_fd)
            try:
                os.write(sentinel,b'authored GPT2 boundary sentinel')
                self.sentinel_identity=stamp(os.fstat(sentinel))[:2]
            finally:os.close(sentinel)
            self.recheck()
        except BaseException:
            self.close();raise

    def recheck(self):
        with self._handle_lock:
            for fd,parent,name,before in self.handles:
                current=os.fstat(fd);linked=os.stat(name,dir_fd=parent,follow_symlinks=False)
                identity=lambda node:(node.st_dev,node.st_ino,node.st_mode,node.st_uid,node.st_gid)
                if identity(current)!=identity(before) or identity(linked)!=identity(before):
                    raise ValueError('Owned job directory changed')

    def mkdir(self,name):
        with self._handle_lock:
            self.recheck();os.mkdir(name,0o700,dir_fd=self.fd);self.recheck()

    def write(self,name,data,*,replace=False):
        with self._handle_lock:
            # A held descriptor still permits a final failure receipt after a path
            # replacement; it never redirects writes into the replacement directory.
            temporary='.'+uuid4().hex if replace else name
            fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.fd)
            try:
                view=memoryview(data)
                while view:view=view[os.write(fd,view):]
                os.fsync(fd)
            finally:os.close(fd)
            if replace:os.replace(temporary,name,src_dir_fd=self.fd,dst_dir_fd=self.fd)

    def close(self):
        with self._handle_lock:
            if hasattr(self,'sentinel_identity'):
                try:
                    node=os.stat(self.sentinel,dir_fd=self.parent_fd,follow_symlinks=False)
                    if stamp(node)[:2]==self.sentinel_identity:os.unlink(self.sentinel,dir_fd=self.parent_fd)
                except FileNotFoundError:pass
                del self.sentinel_identity
            for fd,_,_,_ in reversed(self.handles):os.close(fd)
            self.handles=[]

