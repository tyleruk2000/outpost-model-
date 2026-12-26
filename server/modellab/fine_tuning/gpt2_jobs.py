"""Bounded explicit jobs; the app injects its one shared scheduler lease.

No independent model queue is created here. Threads wait inside the supplied
scheduler and retain that lease until the guarded child has been reaped.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import re
import threading
from uuid import uuid4

from . import gpt2_contracts as c
from .gpt2_assets import HeldDirectory, bounded_names, digest, read_metadata, strict_json, write_metadata, CleanupUnconfirmed, cleanup_owned, worker_unsettled, refusal_reason


def _refuse_run_operation(folder):
    try:
        os.stat('run.json', dir_fd=folder.fd, follow_symlinks=False)
    except FileNotFoundError:
        folder.recheck()
        return
    raise ValueError('Conflicting run operation record')


def comparison_reason(error):
    """The public reason for a comparison the supervisor stopped on a bounded limit
    (its `gpt2_reason`: memory, disk or time), or None for the general refusal.
    Only the reason's checked numbers are used; the exception text never is."""
    from .gpt2_training import _gib, _STAGES
    reason=getattr(error,'gpt2_reason',None)
    if not isinstance(reason,dict):return None
    def count(name):
        value=reason.get(name)
        if type(value) is not int or value<0:raise ValueError(name)
        return value
    again='Close other apps, then use Compare saved states again.'
    try:
        cause=reason.get('cause')
        if cause=='memory_not_started' and set(reason)=={'cause','needed_bytes','available_bytes'}:
            return c.Reason(code='gpt2_memory_not_started',message=f'Not started: this comparison needs '
                f'{_gib(count("needed_bytes"))} of free memory and {_gib(count("available_bytes"))} is free now. {again}')
        if cause=='memory_stopped' and set(reason)=={'cause','limit_bytes','available_bytes'}:
            count('available_bytes')
            return c.Reason(code='gpt2_memory_stopped',message=f'Stopped: free memory fell below {_gib(count("limit_bytes"))}. {again}')
        if cause=='storage' and set(reason)=={'cause','measure','limit_bytes','observed_bytes'} and reason['measure']=='disk_free':
            return c.Reason(code='gpt2_storage_stopped',message=f'Stopped: free disk space fell below '
                f'{_gib(count("limit_bytes"))} ({_gib(count("observed_bytes"))} free). Free some space, then use Compare saved states again.')
        if cause=='deadline' and set(reason)=={'cause','scope','seconds'}:
            seconds=count('seconds');scope=reason['scope']
            if scope=='attempt':
                length=f'{seconds//60}-minute' if seconds and not seconds%60 else f'{seconds}-second'
                return c.Reason(code='gpt2_deadline',message=f'Stopped: this comparison reached its {length} time limit. {again}')
            if scope in _STAGES:
                step='the comparison' if scope=='compare' else 'the '+_STAGES[scope]
                return c.Reason(code='gpt2_deadline',message=f'Stopped: {step} took longer than its {seconds}-second limit. '
                    f'A busy computer can slow a step. {again}')
    except (ValueError,TypeError,KeyError):return None
    return None


@dataclass
class Job:
    info: c.JobInfo
    request: c.ScanRequest | c.AdmissionRequest | c.PrepareRequest | c.CompareRequest
    source_id: str
    effective_private: bool
    stop: threading.Event
    thread: threading.Thread | None = None
    custody: object | None = None
    lease_context: object | None = None
    cleanup_error: BaseException | None = None
    pending_custody: object | None = None


class JobService:
    def __init__(self, assets, *, lease_factory=None, ownership_reconciled=None, notify=None, start_thread=None, preparations=None, custody_factory=None, comparisons=None):
        self.assets = assets
        self.preparations = preparations
        self.comparisons = comparisons
        self.custody_factory = custody_factory
        self.root = assets.data_dir / 'gpt2-work'
        self.lease_factory = lease_factory
        self.notify = notify or (lambda _: None)
        self.start_thread = start_thread or (lambda thread: thread.start())
        self._lock = threading.RLock()
        self._jobs = {}
        self._operations = {}
        self._run_operations = set()
        self._closed = False
        self._unreconciled = False
        if self.root.exists():
            with HeldDirectory(self.root) as folder:
                names = bounded_names(folder.fd, 2048)
                for name in names:
                    if not re.fullmatch(r'[0-9a-f-]{36}', name):
                        continue
                    with HeldDirectory(self.root / name) as owned:
                        entries = bounded_names(owned.fd, 4096)
                        if 'run.json' in entries:
                            if 'job.json' in entries:
                                raise ValueError('Ambiguous product operation records')
                            from modellab.tuning.chat_ownership import validate_gpt2_run_record
                            value = strict_json(read_metadata(owned, 'run.json', 65536))
                            validate_gpt2_run_record(value, name)
                            owned.recheck()
                            if bounded_names(owned.fd, 4096) != entries:
                                raise ValueError('Operation entries changed during recovery')
                            # Classification is not child reconciliation. Every launch
                            # and reset still uses the shared nested ownership guard.
                            self._run_operations.add(name)
                            continue
                        value = strict_json(read_metadata(owned, 'job.json', 65536))
                    if set(value) != {'info','request','source_id','effective_private'}:
                        raise ValueError('Job record differs')
                    info = c.JobInfo.model_validate(value['info'])
                    kind = {'scan':c.ScanRequest, 'admit':c.AdmissionRequest, 'prepare':c.PrepareRequest,'compare':c.CompareRequest}.get(info.kind)
                    if kind is None or info.operation_id != name:
                        raise ValueError('Unsupported job recovery')
                    request = kind.model_validate(value['request'])
                    if (request.operation_id != name or type(value['effective_private']) is not bool
                            or not isinstance(value['source_id'],str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}',value['source_id'])
                            or (info.kind in {'scan','admit'} and value['source_id']!=request.source_id)):
                        raise ValueError('Job request identity differs')
                    if info.status in ('queued','running') or (info.status == 'interrupted' and info.error and info.error.code == 'cleanup_unconfirmed'):
                        if ownership_reconciled is None or not ownership_reconciled(info):
                            self._unreconciled = True
                        info = info.model_copy(update={'status':'interrupted','result':None,
                            'error':c.Reason(code='interrupted',message='Previous work requires ownership reconciliation before retrying.')})
                    elif info.kind == 'scan' and info.status == 'complete':
                        info = info.model_copy(update={'status':'interrupted','result':None,
                            'error':c.Reason(code='scan_expired',message='Scan handles expired on restart. Scan again explicitly.')})
                    job = Job(info, request, value['source_id'], value['effective_private'], threading.Event())
                    self._jobs[info.job_id] = job
                    self._operations[name] = info.job_id

    def _save(self, job):
        self.assets.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        with HeldDirectory(self.assets.data_dir) as data:
            try:
                os.mkdir('gpt2-work', 0o700, dir_fd=data.fd)
            except FileExistsError:
                pass
            data.recheck()
        with HeldDirectory(self.root) as root:
            try:
                os.mkdir(job.info.operation_id, 0o700, dir_fd=root.fd)
            except FileExistsError:
                pass
            root.recheck()
        with HeldDirectory(self.root / job.info.operation_id) as folder:
            _refuse_run_operation(folder)
            name = '.job_' + uuid4().hex
            write_metadata(folder, name, dict(info=job.info.model_dump(), request=job.request.model_dump(),
                           source_id=job.source_id, effective_private=job.effective_private))
            folder.recheck()
            _refuse_run_operation(folder)
            os.replace(name, 'job.json', src_dir_fd=folder.fd, dst_dir_fd=folder.fd)
            os.fsync(folder.fd)
        self.notify({'type':'gpt2.job', 'job_id':job.info.job_id, 'status':job.info.status})

    def _request_source(self,kind,request):
        if kind in {'prepare','compare'}:
            provider=self.preparations if kind=='prepare' else self.comparisons
            if provider is None:raise ValueError('Requested execution is unavailable')
            source_id,private=provider.metadata(request)
            if type(private) is not bool:raise ValueError('Invalid preparation privacy')
        else:
            source_id,private=request.source_id,False
        if not isinstance(source_id,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,127}',source_id):
            raise ValueError('Invalid job source')
        access=self.assets.access(source_id,kind)
        self.assets._authorise(access,request.confirm_private,kind)
        return source_id,private or access.effective_private

    def submit(self, kind, request):
        kinds={'scan':c.ScanRequest,'admit':c.AdmissionRequest,'prepare':c.PrepareRequest,'compare':c.CompareRequest}
        if kind not in kinds or not isinstance(request,kinds[kind]):
            raise ValueError('Unsupported product job')
        source_id,private=self._request_source(kind,request)
        with self._lock:
            if self._closed or self._unreconciled or self.lease_factory is None or any(j.custody is not None for j in self._jobs.values()):
                raise ValueError('Shared scheduler ownership is unavailable')
            if request.operation_id in self._run_operations:
                raise ValueError('Conflicting run operation retry')
            try:
                with HeldDirectory(self.root / request.operation_id) as folder:
                    _refuse_run_operation(folder)
            except FileNotFoundError:
                pass
            previous = self._operations.get(request.operation_id)
            if previous:
                job = self._jobs[previous]
                if job.request != request or job.info.kind != kind:
                    raise ValueError('Conflicting operation retry')
            else:
                if len(self._jobs) >= 1024:
                    raise ValueError('Job count bound')
                info = c.JobInfo(job_id='job_'+uuid4().hex, operation_id=request.operation_id,
                                kind=kind, status='queued', result=None, error=None)
                job = Job(info, request, source_id, private, threading.Event())
                if self.custody_factory is not None:
                    from .gpt2_no_native import job_identity
                    from modellab.training.custody import PendingCustody
                    ticket=self.custody_factory(operation_id=info.operation_id,kind=kind,job_id=info.job_id,
                        request_digest=job_identity(self._record(job)))
                    if type(ticket) is not PendingCustody:raise ValueError("Concrete pending custody required")
                    job.pending_custody=ticket
                self._jobs[info.job_id] = job
                self._operations[request.operation_id] = info.job_id
                try:
                    self._save(job)
                    job.thread = threading.Thread(target=self._run, args=(job,), name='gpt2-'+info.job_id, daemon=True)
                    self.start_thread(job.thread)
                except BaseException:
                    if job.thread is None or job.thread.ident is None:
                        job.thread = None
                        if job.pending_custody is not None:job.pending_custody.seal_no_native()
                        job.info = job.info.model_copy(update={'status':'failed', 'result':None,
                            'error':c.Reason(code='work_refused', message='Background ownership could not be registered. Retry after the lab is idle.')})
                        try:
                            self._save(job)
                            self._finish_custody(job)
                        except BaseException as error:
                            job.cleanup_error=error;self._unreconciled=True
                    raise
                return info
        return self.get(previous, request.confirm_private)

    def _run(self, job):
        def check_cancel():
            if job.stop.is_set() or (job.pending_custody is not None and job.pending_custody.cancelled.is_set()):
                raise InterruptedError('Explicit cancellation')
        def check_stop():
            check_cancel()
            source,private=self._request_source(job.info.kind,job.request)
            if source!=job.source_id or (job.info.kind in {'prepare','compare'} and private!=job.effective_private):
                raise PermissionError('Job source or privacy changed')
        entered = False
        try:
            check_stop()
            context = self.lease_factory(operation_id=job.info.operation_id, kind=job.info.kind, check_stop=check_stop)
            lease = context.__enter__()
            entered = True
            with self._lock:
                job.lease_context = context
            if job.pending_custody is not None and not job.pending_custody.matches_lease(lease):
                job.pending_custody.refuse_foreign_lease()
                raise ValueError('Scheduler lease does not match pending custody')
            check_stop(); lease.assert_active()
            with self._lock:
                job.info = job.info.model_copy(update={'status':'running'})
                self._save(job)
            if job.info.kind == 'scan':
                result = self.assets.scan_source(job.request, self.assets.access(job.source_id,'scan'), check_stop)
            elif job.info.kind=='admit':
                result = self.assets.admit_asset(job.request, lease=lease, check_stop=check_stop)
            elif job.info.kind=='prepare':
                result = self.preparations.execute(job.request,lease=lease,check_stop=check_stop)
            else:
                invoked=False
                def publish(result,recheck):
                    nonlocal invoked
                    if invoked:raise ValueError('Comparison can publish only once')
                    invoked=True
                    return self._publish_comparison(job,result,recheck,lease,check_stop)
                result=self.comparisons.execute(job.request,lease=lease,check_stop=check_stop,check_cancel=check_cancel,publish=publish)
                if not invoked or job.info.status!='complete' or job.info.result is not result:
                    raise ValueError('Comparison did not publish while inputs were held')
                return
            check_stop(); lease.assert_active()
            with self._lock:
                job.info = job.info.model_copy(update={'status':'complete','result':result})
                self._save(job)
        except BaseException as error:
            if isinstance(error, CleanupUnconfirmed):
                self._retain_until_settled(job, error)
            with self._lock:
                if isinstance(error, InterruptedError) or job.stop.is_set():
                    update = dict(status='cancelled', result=None, error=None)
                else:
                    update = dict(status='failed', result=None,
                        error=(job.info.kind=='compare' and comparison_reason(error)) or refusal_reason(error))
                job.info = job.info.model_copy(update=update)
                self._save(job)
        finally:
            try:
                self._finish_custody(job,lease if entered else None,context if entered else None)
            except BaseException as error:
                with self._lock:
                    job.cleanup_error=error
                    job.info=job.info.model_copy(update={'status':'interrupted','result':None,
                        'error':c.Reason(code='cleanup_unconfirmed',message='Scheduler release is unconfirmed. Keep the lab open until ownership is reconciled.')})
                    self._unreconciled=True
                    self._save(job)

    def _publish_comparison(self,job,result,recheck,lease,check_stop):
        # The provider retains its asset, preparation, states and outputs until
        # this callback returns. Keep long validation outside the status lock.
        if not isinstance(result,c.ComparisonInfo) or not callable(recheck):
            raise ValueError('Checked comparison result required')
        request=job.request
        if (result.run_id!=request.run_id or result.step!=request.step
                or result.zero_revision!=request.zero_revision or result.revision!=request.expected_revision
                or result.effective_private!=job.effective_private):
            raise ValueError('Comparison request identity differs')
        c.ComparisonInfo.model_validate(result.model_dump())
        complete=job.info.model_copy(update={'status':'complete','result':result,'error':None})
        record={**self._record(job),'info':complete.model_dump()}
        with HeldDirectory(self.root/job.info.operation_id) as folder:
            name='.job_'+uuid4().hex
            write_metadata(folder,name,record)
            while True:
                recheck();check_stop()
                # Do not wait behind another operation after validating inputs.
                if self._lock.acquire(blocking=False):break
                job.stop.wait(.01)
            try:
                if (job.info.status!='running' or self._closed or job.stop.is_set()
                        or (job.pending_custody is not None and job.pending_custody.cancelled.is_set())):
                    raise InterruptedError('Comparison no longer active')
                lease.assert_active();folder.recheck()
                os.replace(name,'job.json',src_dir_fd=folder.fd,dst_dir_fd=folder.fd)
                os.fsync(folder.fd)
                job.info=complete
            finally:self._lock.release()
        self.notify({'type':'gpt2.job','job_id':job.info.job_id,'status':'complete'})
        return result

    @staticmethod
    def _record(job):
        return dict(info=job.info.model_dump(),request=job.request.model_dump(),
                    source_id=job.source_id,effective_private=job.effective_private)

    def _finish_custody(self,job,lease=None,context=None):
        # Durable zero-owner proof precedes releasing the actual reservation.
        ticket=job.pending_custody
        if ticket is not None:
            from .gpt2_no_native import publish_no_native,TERMINAL
            witness=ticket.seal_no_native()
            if witness is not None and job.info.status in TERMINAL:
                publish_no_native(self.assets.data_dir,self._record(job),witness)
        if lease is not None:
            lease.confirm_teardown();context.__exit__(None,None,None)
            with self._lock:job.lease_context=None
        if ticket is not None:ticket.finish()

    def _retain_until_settled(self, job, error):
        """The owner thread and entered scheduler context outlive cleanup failure."""
        with self._lock:
            job.custody = error.worker
            job.cleanup_error = error
            job.info = job.info.model_copy(update={'status':'interrupted','result':None,
                'error':c.Reason(code='cleanup_unconfirmed', message='Worker cleanup is unconfirmed. The shared training slot remains held until cleanup finishes.')})
            try:
                self._save(job)
            except BaseException:
                # A failed record write cannot authorise releasing the native
                # owner. The previous running record still requires reconciliation.
                pass
        pause = threading.Event()
        while True:
            try:
                cleanup_owned(error.worker)
            except BaseException as cleanup_error:
                if worker_unsettled(error.worker):
                    job.cleanup_error = cleanup_error
                    pause.wait(.25)
                    continue
            if not worker_unsettled(error.worker):
                break
            pause.wait(.25)
        with self._lock:
            job.custody = None

    def get(self, job_id, confirm_private=False):
        with self._lock:
            job=self._jobs.get(job_id)
            if job is None:raise ValueError('Unknown product job')
            info,request,source_id,private=job.info,job.request,job.source_id,job.effective_private
        # Content checks can read held preparation files; never do this while
        # holding the job lock needed by cancellation, shutdown or completion.
        source,current_private=self._request_source(info.kind,request.model_copy(update={'confirm_private':confirm_private}))
        if source!=source_id:raise ValueError('Job result source differs')
        if (private or current_private) and not confirm_private:
            raise PermissionError('Private job results need current access and acknowledgement')
        if info.kind=='admit' and isinstance(info.result,c.AssetInfo):
            if info.result.source_id!=source_id:raise ValueError('Job result source differs')
            return info.model_copy(update={'result':self.assets.asset_view(info.result,confirm_private)})
        if info.kind=='prepare' and isinstance(info.result,c.PreparationInfo):
            return info.model_copy(update={'result':self.preparations.view(request,info.result,confirm_private)})
        if info.kind=='compare' and isinstance(info.result,c.ComparisonInfo):
            return info.model_copy(update={'result':self.comparisons.view(request,info.result,confirm_private)})
        return info

    def stop(self, job_id, confirm_private=False):
        info=self.get(job_id,confirm_private)
        with self._lock:
            self._jobs[job_id].stop.set()
        return info

    def active(self):
        with self._lock:
            return [job.info for job in self._jobs.values() if job.custody is not None or job.lease_context is not None or (job.pending_custody is not None and not job.pending_custody.finished.is_set()) or (job.thread and job.thread.is_alive())]

    def close(self):
        with self._lock:
            self._closed = True
            jobs = list(self._jobs.values())
            for job in jobs:
                job.stop.set()
        for job in jobs:
            if job.thread:
                # 15 s: the GPT-2 product supervisor's three 5 s exit waits
                # (REAP_SECONDS, since 26 December 2026), so a clean exit is not
                # reported unconfirmed.
                job.thread.join(timeout=15)
                if job.thread.is_alive() or job.custody is not None or job.lease_context is not None:
                    raise RuntimeError('GPT-2 job exit is unconfirmed')
            if job.pending_custody is not None and not job.pending_custody.finished.is_set():
                raise RuntimeError('GPT-2 pending custody exit is unconfirmed')
