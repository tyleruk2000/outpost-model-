"""Parent-owned descendant identity and guarded one-update segments.

No optional model package is imported by catalogue, queue or configuration reads.
"""
from dataclasses import dataclass
import json

from modellab.errors import LabError
from .gpt2_preparation import digest
from .gpt2_checkpoint import validate_identity

MARKER = 'gpt2_product'


def unavailable(message='Local GPT-2 training requires checked product admission.'):
    return LabError('gpt2_unavailable',message,'Use the dedicated local GPT-2 flow.',status=409)


def _gib(value,*,exact=False):
    """Bytes as GiB: a limit exactly, a measurement rounded down to one decimal place."""
    whole,rest=divmod(value,1024**3)
    if not rest:return f'{whole} GiB'
    tenths=(value*10)//1024**3
    return f'{value/1024**3:.1f} GiB' if exact else f'{tenths//10}.{tenths%10} GiB'


_STAGES={'verify':'check of the model files','probe':'sandbox check','prepare':'preparation','open':'opening of the model',
         'restore':'restore of the saved state','update':'update','compare':'comparison','save':'save','close':'closing step'}


def _reason_text(reason,saved_step,started):
    """The public sentence for a bounded supervisor reason, or None if anything is unexpected."""
    def count(name):
        value=reason.get(name)
        if type(value) is not int or value<0:raise ValueError(name)
        return value
    kept=(f'Saved states up to step {saved_step} are kept.' if type(saved_step) is int and saved_step>=0
          else 'No state has been saved yet.')
    cause=reason.get('cause');begun='Stopped' if started else 'Not started'
    if cause=='memory_not_started' and set(reason)=={'cause','needed_bytes','available_bytes'}:
        return ('gpt2_memory_not_started',
                f'Not started: this needs {_gib(count("needed_bytes"))} of free memory and {_gib(count("available_bytes"))} is free now.',
                f'{kept} Close other apps, then Continue.')
    if cause=='memory_stopped' and set(reason)=={'cause','limit_bytes','available_bytes'}:
        count('available_bytes')
        return ('gpt2_memory_stopped',f'Stopped: free memory fell below {_gib(count("limit_bytes"))}. {kept}',
                'Close other apps, then Continue.')
    if cause=='storage' and set(reason)=={'cause','measure','limit_bytes','observed_bytes'}:
        limit,observed=_gib(count('limit_bytes')),_gib(count('observed_bytes'))
        measure=reason['measure']
        if measure=='disk_free':
            text=(f'Stopped: free disk space fell below {limit} ({observed} free).' if started
                  else f'Not started: this needs {limit} of free disk space and {observed} is free now.')
            return 'gpt2_storage_stopped',text,f'{kept} Free some space, then Continue.'
        files={'temporary_bytes':'working files','job_bytes':'files'}.get(measure)
        if files is None:return None
        return ('gpt2_storage_stopped',f'{begun}: this attempt’s {files} would take {observed}, over their {limit} limit.',
                f'{kept} Continue starts a new attempt with its own working files.')
    if cause=='deadline' and set(reason)=={'cause','scope','seconds'}:
        seconds=count('seconds');scope=reason['scope']
        if scope=='attempt':
            length=f'{seconds//60}-minute' if seconds and not seconds%60 else f'{seconds}-second'
            return ('gpt2_deadline',f'{begun}: this attempt reached its {length} time limit. {kept}',
                    'Continue starts a new attempt with a new time limit.')
        if scope not in _STAGES:return None
        step='one update' if scope=='update' else 'the '+_STAGES[scope]
        return ('gpt2_deadline',f'{begun}: {step} took longer than its {seconds}-second limit. {kept}',
                'A busy computer can slow a step. Close other apps, then Continue.')
    return None


def failure_info(error=None):
    """Bound public failure details; private child diagnostics stay in server logs.
    A held model slot (the supervisor's ModelSlotBusy) says so, with its fixed text.
    Memory, storage and time limits say which limit, with its numbers, from the
    supervisor's bounded `gpt2_reason` and the attempt's `gpt2_progress` (the last
    committed step and whether this attempt had completed a segment). Anything
    unexpected in either falls back to the general message."""
    if getattr(error,'code',None)=='model_slot_busy':
        return dict(code='model_slot_busy',message=error.message,hint=error.hint)
    reason=getattr(error,'gpt2_reason',None);progress=getattr(error,'gpt2_progress',None)
    # Without the attempt's progress nothing is known about what was saved, so the
    # general message, never "No state has been saved yet".
    if isinstance(reason,dict) and isinstance(progress,dict):
        try:found=_reason_text(reason,progress.get('saved_step'),progress.get('started') is True)
        except (ValueError,TypeError,KeyError):found=None
        if found is not None:
            code,message,hint=found
            return dict(code=code,message=message,hint=hint)
    return dict(code='gpt2_training_failed',message='The checked GPT-2 attempt could not finish.',
                hint='Keep the last committed state. Check current source permission, approval and available space before a new Continue attempt.')


def _note_progress(error,saved_step,started):
    """Record, on the way out, what this attempt had committed (for failure_info).
    Progress already recorded nearer the failure (by a segment) is kept."""
    if isinstance(getattr(error,'gpt2_progress',None),dict):return
    try:error.gpt2_progress={'saved_step':saved_step,'started':started}
    except (AttributeError,TypeError):pass


@dataclass(frozen=True)
class Gpt2Inputs:
    """Recorded immutable identities, never a permission or scheduler grant."""
    identity: dict
    effective_private: bool
    start_operation_id: str

    def close(self):
        pass


def recorded_inputs(config):
    from uuid import UUID
    if not isinstance(config,dict) or set(config) != {'steps','seed','learning_rate','device',MARKER}:
        raise unavailable('The immutable descendant config differs.')
    record=config[MARKER]
    if not isinstance(record,dict) or set(record)!={'version','identity','effective_private','start_operation_id'} or type(record['version']) is not int or record['version']!=1:
        raise unavailable('The immutable lineage record differs.')
    identity=record['identity'];validate_identity(identity)
    if (type(record['effective_private']) is not bool or str(UUID(record['start_operation_id'])) != record['start_operation_id']
            or config['device']!='cpu' or type(config['steps']) is not int or type(config['seed']) is not int
            or type(config['learning_rate']) not in (int,float) or config['steps']!=identity['goal']
            or config['seed']!=identity['seed'] or config['learning_rate']!=identity['learning_rate']):
        raise unavailable('The descendant controls differ from its lineage.')
    lineage_body={k:v for k,v in identity.items() if k!='lineage_revision'}
    if identity['lineage_revision']!=digest(dict(version=1,identity=lineage_body,effective_private=record['effective_private'],start_operation_id=record['start_operation_id'])):
        raise unavailable('The lineage digest differs from its immutable controls.')
    return Gpt2Inputs(json.loads(json.dumps(identity)),record['effective_private'],record['start_operation_id'])


def drive_gpt2(ctx, execution):
    """Report only committed saves, stopping at the next safe segment boundary.
    An error raised outside a segment (a deadline while paused or between segments)
    leaves carrying the last committed step and whether this attempt had begun."""
    try:_drive_gpt2(ctx,execution)
    except BaseException as error:
        _note_progress(error,execution.step,getattr(execution,'_admitted',False) is True)
        raise


def _drive_gpt2(ctx, execution):
    ctx.pause_health = execution.pause_health
    while execution.step is None or execution.step < execution.identity['goal']:
        if ctx.should_stop():return
        ctx.wait_if_paused()
        execution.pause_health()
        if ctx.should_stop():return
        saved, update = execution.advance()
        ctx.report({'type':'run.checkpoint','run_id':ctx.run.id,'step':saved.step,'revision':saved.revision})
        if update is not None:
            ctx.report({'type':'run.step','run_id':ctx.run.id,'step':saved.step,'loss':update['loss']})


class Gpt2Training:
    """One attempt budget and held inputs across clean, fresh native segments."""
    def __init__(self, service, run, lease, resume_step, check_stop=None):
        import time
        from contextlib import ExitStack
        from . import gpt2_runtime
        self.service,self.run,self.lease = service,run,lease
        self.resume_step=self.step=resume_step
        self.identity=recorded_inputs(run.config).identity
        self._stack=ExitStack();self._worker=None;self._closed=False;self.budget=None
        # Set once a segment of this attempt has finished: later segments are
        # "while running" and need only the running memory limit (supervision).
        self._admitted=False
        lease.execution=self  # Retain all descriptors even if initial restore fails.
        self._preparing_stop=check_stop
        self.operation_id=service.operation_for(run.id)
        self._started=time.monotonic()
        try:
            self.asset,self.asset_receipt,self.preparation_path,self.shape = self._stack.enter_context(service.open_owned(run))
            self.runtime=gpt2_runtime.checked_runtime(service.assets.executor,self.asset,lease,
                lease_verifier=service.worker.verifies_gpt2_run_lease,check_stop=self.pause_health)
            if any(self.identity[k]!=v for k,v in self.runtime.execution_identity.items()):
                raise unavailable('The execution revision differs from this descendant.')
            self.budget=self.runtime.SessionBudget(self.operation_id.replace('-',''),self._started,self._started+900)
            self._open_operation()
            from .gpt2_attempt_storage import AttemptStorage
            self.attempt_storage=self._stack.enter_context(AttemptStorage(lease,self.operation_path,
                service.worker.store.root/run.id/'gpt2'))
            lease.attempt_storage=self.attempt_storage
            if resume_step is not None:
                self._segment(validate_only=True)
            self._preparing_stop=None
        except BaseException as error:
            # Caller retains lease.execution and closes only after actual settlement.
            # Nothing of this attempt has run: what is kept is the step it resumes from.
            _note_progress(error,resume_step,False)
            raise

    def check_storage(self, *, extra_work=0, extra_saved=0):
        """Check whole-attempt bytes outside pause/worker-condition callbacks."""
        from .gpt2_attempt_storage import AttemptStorage
        if type(self.attempt_storage) is not AttemptStorage or self.attempt_storage.lease is not self.lease:
            raise ValueError('Concrete attempt storage ownership required')
        return self.attempt_storage.check(extra_work=extra_work,extra_saved=extra_saved)

    def pause_health(self):
        """Deadline/forced cancellation only; safe while the pause condition is held."""
        self.lease.assert_active()
        if self.service.worker._gpt2_force_stop.is_set():raise InterruptedError('Forced GPT-2 stop')
        if self.budget is not None:self.budget.check()
        if self._preparing_stop is not None and self._preparing_stop():raise InterruptedError('GPT-2 preparation stopped')

    def recheck(self):
        """Recheck pinned source and current authority before publication or rewind."""
        self.pause_health()
        self.service.recheck_run(self.run)
        self.asset_receipt.recheck(self.pause_health)
        self.runtime.recheck()

    def _open_operation(self):
        import os
        from pathlib import Path
        from .gpt2_assets import HeldDirectory,write_metadata,strict_json,read_metadata
        from modellab.tuning.chat_ownership import assert_jobs_settled
        self.lease.bind_operation(self, self._record('queued'))
        data=Path(self.service.data_dir)
        with HeldDirectory(data) as folder:
            try:os.mkdir('gpt2-work',0o700,dir_fd=folder.fd)
            except FileExistsError:pass
        with HeldDirectory(data/'gpt2-work') as folder:
            os.mkdir(self.operation_id,0o700,dir_fd=folder.fd)
        self.operation_path=data/'gpt2-work'/self.operation_id
        with HeldDirectory(self.operation_path) as folder:
            write_metadata(folder,'run.json',self._record('queued'))
        assert_jobs_settled(data)

    def _record(self,phase):
        return dict(version=1,kind='train',run_id=self.run.id,lineage_revision=self.identity['lineage_revision'],
                    operation_id=self.operation_id,phase=phase)

    def _phase(self,phase):
        import os
        from uuid import uuid4
        from .gpt2_assets import HeldDirectory,write_metadata
        with HeldDirectory(self.operation_path) as folder:
            name='.run_'+uuid4().hex
            write_metadata(folder,name,self._record(phase));folder.recheck()
            os.replace(name,'run.json',src_dir_fd=folder.fd,dst_dir_fd=folder.fd);os.fsync(folder.fd)

    def _segment(self, *, validate_only=False):
        try:result=self._segment_body(validate_only=validate_only)
        except BaseException as error:
            _note_progress(error,self.step,getattr(self,'_admitted',False))
            raise
        self._admitted=True
        return result

    def _segment_body(self, *, validate_only=False):
        import shutil
        import math
        import re
        from uuid import UUID, uuid5
        from contextlib import ExitStack
        from .gpt2_assets import construct_owned,cleanup_owned
        from .gpt2_checkpoint import CheckpointFile,inspect_staged_checkpoint,checkpoint_budget
        from . import gpt2_publication as publication
        from modellab.tuning.chat_ownership import assert_jobs_settled
        self.recheck();assert_jobs_settled(self.service.data_dir)
        segment_step = (0 if self.step is None else self.step + 1)
        segment_id = str(uuid5(UUID(self.operation_id), f'validate-{self.step}' if validate_only else f'save-{segment_step}'))
        reserve=checkpoint_budget(self.shape,self.identity['goal'])
        free=shutil.disk_usage(self.operation_path).free
        if free < 6*1024**3+reserve['temporary_bytes']:
            error=unavailable('There is not enough free space for the checked segment.')
            error.gpt2_reason={'cause':'storage','measure':'disk_free','limit_bytes':6*1024**3+reserve['temporary_bytes'],'observed_bytes':free}
            raise error
        with ExitStack() as readers:
            preparation=self.runtime.InputFile.capture(self.preparation_path,limit=128*1024*1024)
            inputs={'preparation':preparation};files={'preparation':preparation.record('preparation.json')}
            if self.step is not None:
                saved=self.service.saved_step(self.run,self.step)
                exact=readers.enter_context(publication.open_checkpoint(self.service.worker.store,self.run,self.step,saved.revision,
                    identity=self.identity,check_stop=self.recheck))
                # Parent schema validation is additional to the publisher's byte authority.
                restore=self.runtime.InputFile.capture(exact.path,limit=16*1024*1024)
                inputs['restore']=restore;files['restore']=restore.record('restore.safetensors')
                exact.recheck()
            operation=dict(version=1,mode='train',asset_id=self.identity['asset_id'],asset_revision=self.identity['asset_revision'],
                           base_digest=self.identity['base_digest'],files=files,training=self.identity,restore_step=self.step)
            incoming=sum(item.bytes for item in self.asset_receipt.records)+sum(item['length'] for item in files.values())
            from .gpt2_constructor import MAX_BYTES as CONSTRUCTOR_METADATA_BYTES
            self.check_storage(extra_work=incoming+2*reserve['checkpoint_bytes']+4*1024**2+3*CONSTRUCTOR_METADATA_BYTES)
            self._phase('running')
            worker=None;update=None
            try:
                worker=construct_owned(self.runtime.ProductWorker,self.asset_receipt,runtime_authority=self.runtime,job_parent=self.operation_path,
                    lease=self.lease,check_stop=self.pause_health,operation=operation,inputs=inputs,session_budget=self.budget,attempt_storage=self.attempt_storage,
                    within_running_attempt=getattr(self,'_admitted',False))
                self._worker=worker
                guard=worker.probe.get('guard') if isinstance(getattr(worker,'probe',None),dict) else None
                if (not isinstance(guard,dict) or set(guard)!={'outside_read_refused','outside_write_refused','network_refused'}
                        or any(value is not True for value in guard.values())):
                    raise unavailable('Training sandbox check was not confirmed.')
                worker.command('inspect',{})
                opened=worker.command('open' if self.step is None else 'restore',{})
                expected_step=0 if self.step is None else self.step
                if (type(opened.get('step')) is not int or opened['step']!=expected_step
                        or type(opened.get('goal')) is not int or opened['goal']!=self.identity['goal']
                        or opened.get('base_digest')!=self.identity['base_digest']
                        or opened.get('product_preparation_revision')!=self.identity['product_preparation_revision']
                        or not isinstance(opened.get('numerical_preparation_revision'),str)
                        or not re.fullmatch('[0-9a-f]{64}',opened['numerical_preparation_revision'])
                        or digest(opened.get('checkpoint_budget'))!=digest(reserve)
                        or opened.get('device')!='cpu' or opened.get('dtype')!='float32'
                        or type(opened.get('cpu_threads')) is not int or opened['cpu_threads']!=1
                        or opened.get('available') is not False):
                    raise unavailable('Native restore identity differs.')
                if not validate_only:
                    if self.step is not None:
                        update=worker.command('update',{})
                        expected_step+=1
                        if (type(update.get('step')) is not int or update['step']!=expected_step
                                or type(update.get('loss')) not in (int,float) or not math.isfinite(update['loss'])):
                            raise unavailable('Native update result differs.')
                    result=worker.command('save',{'name':f'step-{expected_step}.safetensors'})
                    if result.get('numerical_preparation_revision')!=opened['numerical_preparation_revision']:
                        raise unavailable('Saved numerical preparation differs.')
                worker.close()
            finally:
                if worker is not None:
                    cleanup_owned(worker)
            self._worker=None
            settlement=self.lease.settle_segment(worker,segment_id,self.identity)
            self.recheck()
            if validate_only:return None,None
            with CheckpointFile(worker.job/'output'/f'step-{expected_step}.safetensors') as source:
                staged=inspect_staged_checkpoint(source,result,self.identity,shape=self.shape,check_stop=self.recheck)
                saved=publication.publish_checkpoint(self.service.worker.store,self.run,operation_id=segment_id,
                    source_file=staged,saved_receipt=staged.saved_receipt,exit_receipt=settlement,
                    identity=self.identity,check_stop=self.recheck)
            self.step=saved.step
            self._phase('settled')
            return saved,update

    def advance(self):
        """Commit actual zero, or one update from the exact last committed state."""
        if self.step is not None and self.step>=self.identity['goal']:raise unavailable('Original goal is complete.')
        return self._segment()

    def close(self):
        """Keep every input alive until all actual process owners have settled."""
        from .gpt2_assets import cleanup_owned
        if self._closed:return
        if self._worker is not None:
            cleanup_owned(self._worker)
        witness = self.lease.seal_no_native()
        if witness is not None and hasattr(self, 'operation_path'):
            from .gpt2_run_no_native import publish_no_native_run
            witness.record(self._record('interrupted'))
            self._phase('interrupted')
            publish_no_native_run(self.operation_path, self._record('interrupted'), witness)
        self.lease.confirm_teardown()
        self._stack.close();self._closed=True


class Gpt2Admission:
    """Server-only authority to publish one fully pinned descendant before queueing."""
    def __init__(self, service, request, run_id, config, payload, shape, recheck):
        self.service,self.request,self.run_id=service,request,run_id
        self.config,self.payload,self.shape=config,payload,shape
        self._check=recheck;self._authority=service._authority

    def recheck(self):
        if self._authority is not self.service._authority:raise unavailable()
        self._check()

    def publish(self, store, config):
        import os
        from .gpt2_assets import HeldDirectory,write_metadata
        from modellab.training.runs import RunStore
        from modellab.downloads.safefs import Folder
        if config!=self.config:raise unavailable('Admission config changed.')
        self.recheck()
        store.root.mkdir(parents=True,exist_ok=True)
        with HeldDirectory(store.root) as runs:
            try:os.mkdir('.gpt2-admissions',0o700,dir_fd=runs.fd)
            except FileExistsError:pass
        parent=store.root/'.gpt2-admissions'
        with HeldDirectory(parent) as folder:os.mkdir(self.request.operation_id,0o700,dir_fd=folder.fd)
        stage=parent/self.request.operation_id
        staged=RunStore(stage)
        staged.create('gpt2_lora',config,run_id=self.run_id)
        with HeldDirectory(staged.root/self.run_id) as child:os.mkdir('gpt2',0o700,dir_fd=child.fd)
        with HeldDirectory(staged.root/self.run_id/'gpt2') as child:
            write_metadata(child,'preparation.json',self.payload)
            write_metadata(child,'lineage.json',{'version':1,'config_revision':digest(config),'shape':self.shape})
            write_metadata(child,'intents.json',dict(version=1,current=self.request.operation_id,operations=[dict(operation_id=self.request.operation_id,kind='start',request_revision=digest(self.request.model_dump(mode='json')))]))
        with Folder.anchored(staged.root) as pending,Folder.anchored(store.root) as runs:
            self.recheck()
            pending.rename_exclusive(self.run_id,runs,self.run_id)
            runs.fsync(strict=True)
        return store.get(self.run_id,measure=False)


class Gpt2RunService:
    """Dedicated run admission and current permission, with no separate run queue."""
    def __init__(self,data_dir,assets,worker):
        from pathlib import Path
        import threading
        self.data_dir=Path(data_dir);self.assets=assets;self.worker=worker
        self._authority=object();self._lock=threading.RLock();self._grants={}

    def _intents(self,run_id):
        from uuid import UUID
        import re
        from .gpt2_assets import HeldDirectory,read_metadata,strict_json
        with HeldDirectory(self.worker.store.root/run_id/'gpt2') as folder:
            value=strict_json(read_metadata(folder,'intents.json',65536))
        if (not isinstance(value,dict) or set(value)!={'version','current','operations'}
                or type(value['version']) is not int or value['version']!=1
                or not isinstance(value['operations'],list) or not 1<=len(value['operations'])<=256):
            raise unavailable('The operation ledger differs.')
        ids=set()
        for item in value['operations']:
            if (not isinstance(item,dict) or set(item)!={'operation_id','kind','request_revision'}
                    or item['kind'] not in {'start','continue'} or str(UUID(item['operation_id']))!=item['operation_id']
                    or not isinstance(item['request_revision'],str) or not re.fullmatch('[0-9a-f]{64}',item['request_revision'])
                    or item['operation_id'] in ids):raise unavailable('The operation ledger differs.')
            ids.add(item['operation_id'])
        if value['current'] not in ids:raise unavailable('The current operation is missing.')
        return value

    def _save_intent(self,run_id,kind,request):
        import os
        from uuid import uuid4
        from .gpt2_assets import HeldDirectory,write_metadata
        value=self._intents(run_id)
        if len(value['operations'])>=256:raise unavailable('The bounded operation ledger is full.')
        value['current']=request.operation_id
        value['operations'].append(dict(operation_id=request.operation_id,kind=kind,request_revision=digest(request.model_dump(mode='json'))))
        with HeldDirectory(self.worker.store.root/run_id/'gpt2') as folder:
            name='.intent_'+uuid4().hex
            write_metadata(folder,name,value);folder.recheck()
            os.replace(name,'intents.json',src_dir_fd=folder.fd,dst_dir_fd=folder.fd);os.fsync(folder.fd)

    def _intent(self,run_id,operation_id):
        return next((item for item in self._intents(run_id)['operations'] if item['operation_id']==operation_id),None)

    def operation_for(self,run_id):
        # Durable identity is not privacy consent or a scheduler lease.
        return self._intents(run_id)['current']

    def require_consent(self,run,confirm_private):
        inputs=recorded_inputs(run.config)
        if inputs.effective_private and not confirm_private:
            raise PermissionError('Private descendant requires explicit acknowledgement')
        self.operation_for(run.id)

    def _existing(self,operation_id):
        import re
        from .gpt2_assets import HeldDirectory,bounded_names
        if not self.worker.store.root.exists():return None
        with HeldDirectory(self.worker.store.root) as folder:names=bounded_names(folder.fd,2048)
        for name in names:
            if not re.fullmatch('[0-9a-f]{12}',name):continue
            run=self.worker.store.get(name,measure=False)
            if run.kind=='gpt2_lora' and self._intent(run.id,operation_id) is not None:return run
        return None

    def start(self,request):
        from contextlib import ExitStack
        import os
        import shutil
        from .gpt2_preparation import open_preparation
        from .gpt2_assets import strict_json
        from .gpt2_checkpoint import checkpoint_budget
        from modellab.training.worker import NewRun,TrainInputs
        # A real publisher is a mandatory dependency, not a successful placeholder.
        from . import gpt2_publication
        with self._lock,ExitStack() as held:
            previous=self._existing(request.operation_id)
            if previous is not None:
                intent=self._intent(previous.id,request.operation_id)
                if intent is None or intent['kind']!='start' or intent['request_revision']!=digest(request.model_dump(mode='json')):
                    raise unavailable('Conflicting Start operation retry.')
                with self.open_owned(previous,confirm_private=request.confirm_private):pass
                return previous
            receipts={};accesses={}
            def authorise(asset):
                access=self.assets.access(asset.source_id,'admit')
                self.assets._authorise(access,request.confirm_private,'admit')
                if asset.source_id not in accesses:accesses[asset.source_id]=access
                self.assets._authorise(accesses[asset.source_id],request.confirm_private,'admit')
                current=self.assets.asset_view(asset,request.confirm_private)
                if not current.available:raise unavailable('The base needs current production approval.')
                if asset.asset_id not in receipts:
                    receipts[asset.asset_id]=held.enter_context(self.assets.open_asset(asset.asset_id,asset.revision,request.confirm_private))
                receipt=receipts[asset.asset_id];receipt.recheck(lambda:None)
                return receipt.authority
            prepared=held.enter_context(open_preparation(self.data_dir,request.preparation_id,request.preparation_revision,
                                                         request.confirm_private,authorize_asset=authorise))
            info=prepared.info;payload=prepared.payload()
            receipt=receipts[info.asset_id]
            raw=os.pread(receipt.files['config.json'],65537,0)
            if len(raw)>65536:raise unavailable('Base config exceeds bound.')
            config_body=strict_json(raw);shape={'n_layer':config_body['n_layer'],'n_embd':config_body['n_embd']}
            budget=checkpoint_budget(shape,request.steps)
            from .gpt2_attempt_storage import require_plan_budget
            from .gpt2_preparation import canonical
            require_plan_budget(bundle_bytes=sum(item.bytes for item in receipt.records),preparation_bytes=len(canonical(payload)),
                                checkpoint_bytes=budget['checkpoint_bytes'],goal=request.steps)
            if shutil.disk_usage(self.data_dir).free < 6*1024**3+budget['retained_bytes']+budget['temporary_bytes']+128*1024**2:
                raise unavailable('There is not enough space for the bounded descendant.')
            asset,manifest=self.assets._asset_metadata(info.asset_id)
            execution=manifest['execution']
            run_id=self.worker.store.new_id()
            identity=dict(run_id=run_id,asset_id=info.asset_id,asset_revision=info.asset_revision,
                base_digest=receipt.authority.base_digest,preparation_revision=info.revision,
                product_preparation_revision=payload['preparation']['revision'],goal=request.steps,seed=request.seed,
                learning_rate=request.learning_rate,runtime_revision=asset.runtime_revision,source_revision=execution['worker_source_revision'],
                guard_revision=asset.guard_revision,policy_revision=execution['policy_revision'])
            private=info.effective_private or accesses[asset.source_id].effective_private
            identity['lineage_revision']=digest({'version':1,'identity':identity,'effective_private':private,'start_operation_id':request.operation_id})
            config=dict(steps=request.steps,seed=request.seed,learning_rate=request.learning_rate,device='cpu',
                        gpt2_product=dict(version=1,identity=identity,effective_private=private,start_operation_id=request.operation_id))
            def checked():
                self.assets._authorise(accesses[asset.source_id],request.confirm_private,'admit')
                prepared.recheck()
                if not self.assets.asset_view(asset,request.confirm_private).available:raise unavailable('Base approval changed.')
            admission=Gpt2Admission(self,request,run_id,config,payload,shape,checked)
            inputs=TrainInputs(None,None,None,gpt2=recorded_inputs(config))
            self._grants[run_id]=(request.confirm_private,request.operation_id)
            return self.worker.create_runs([NewRun('gpt2_lora',config,inputs,gpt2=admission,run_id=run_id)])[0]

    def continue_run(self,run_id,request):
        with self._lock:
            run=self.worker.store.get(run_id,measure=False)
            inputs=recorded_inputs(run.config)
            if inputs.identity['lineage_revision']!=request.expected_revision:raise unavailable('Lineage changed.')
            owner=self._existing(request.operation_id)
            if owner is not None and owner.id!=run_id:raise unavailable('Operation belongs to another descendant.')
            previous=self._intent(run_id,request.operation_id)
            if previous is not None and (previous['kind']!='continue' or previous['request_revision']!=digest(request.model_dump(mode='json'))):
                raise unavailable('Conflicting Continue operation retry.')
            with self.open_owned(run,confirm_private=request.confirm_private):pass
            if previous is not None:return self.worker.store.get(run_id,measure=False)
            with self.worker._changed:
                if self.worker._run_id==run_id or self.worker._starting==run_id:
                    raise unavailable('This descendant already owns a run attempt.')
            # Record before launch. A failed or uncertain attempt is never retried
            # as a new child merely because the caller repeats its request.
            self._save_intent(run_id,'continue',request)
            self._grants[run_id]=(request.confirm_private,request.operation_id)
            self.worker.start(run_id,resume=True,confirm_private=request.confirm_private)
            return self.worker.store.get(run_id,measure=False)

    def recheck_run(self,run):
        from .gpt2_assets import HeldDirectory,read_metadata,strict_json
        with HeldDirectory(self.worker.store.root/run.id) as folder:
            current=strict_json(read_metadata(folder,'config.json',262144))
        if current.get('kind')!='gpt2_lora' or current.get('id')!=run.id or digest(current.get('config'))!=digest(run.config):
            raise unavailable('Immutable descendant changed.')

    def _saved_permission(self,run):
        inputs=recorded_inputs(run.config)
        consent=self._grants.get(run.id,(False,None))[0]
        if inputs.effective_private and not consent:
            raise PermissionError('Private saved states need acknowledgement')
        asset,_=self.assets._asset_metadata(inputs.identity['asset_id'])
        access=self.assets.access(asset.source_id,'admit')
        def check():
            self.assets._authorise(access,consent,'admit');self.recheck_run(run)
        check()
        return check

    def saved_step(self,run,step):
        from .gpt2_publication import committed_steps
        check=self._saved_permission(run)
        values=committed_steps(self.worker.store,run);check()
        found=next((value for value in values if value.step==step),None)
        if found is None:raise unavailable('The exact committed state is missing.')
        return found

    def latest(self,run):
        from .gpt2_publication import committed_steps,pending_publication
        check=self._saved_permission(run)
        if pending_publication(self.worker.store,run):raise unavailable('Checkpoint publication needs exact recovery.')
        values=committed_steps(self.worker.store,run);check()
        if values:return values[-1].step
        if run.step or any(row.get('type') in {'run.step','run.checkpoint'} for row in self.worker.store.read_metrics(run.id)):
            raise unavailable('Committed checkpoint history is missing; fresh fallback is refused.')
        return None

    def open_training(self,run,lease,resume_step,check_stop=None):
        self.require_consent(run,self._grants.get(run.id,(False,None))[0])
        return Gpt2Training(self,run,lease,resume_step,check_stop)

    def open_owned(self,run,*,confirm_private=None):
        from contextlib import contextmanager,ExitStack
        import os
        from .gpt2_assets import HeldDirectory,read_metadata,strict_json,stamp
        @contextmanager
        def owned():
            inputs=recorded_inputs(run.config)
            consent=self._grants.get(run.id,(False,None))[0] if confirm_private is None else confirm_private
            if inputs.effective_private and not consent:raise PermissionError('Private descendant needs acknowledgement')
            self.recheck_run(run)
            identity=inputs.identity
            asset,_=self.assets._asset_metadata(identity['asset_id'])
            current=self.assets.asset_view(asset,consent)
            if not current.available:raise unavailable('Current base approval is unavailable.')
            with self.assets.open_asset(identity['asset_id'],identity['asset_revision'],consent) as receipt:
                folder_path=self.worker.store.root/run.id/'gpt2'
                with HeldDirectory(folder_path) as folder,ExitStack() as pins:
                    lineage=strict_json(read_metadata(folder,'lineage.json',65536))
                    if (not isinstance(lineage,dict) or set(lineage)!={'version','config_revision','shape'}
                            or type(lineage['version']) is not int or lineage['version']!=1
                            or lineage['config_revision']!=digest(run.config)):
                        raise unavailable('Pinned lineage metadata differs.')
                    raw_base=os.pread(receipt.files['config.json'],65537,0)
                    if len(raw_base)>65536:raise unavailable('Base config exceeds bound.')
                    base=strict_json(raw_base)
                    expected_shape={key:base[key] for key in ('n_layer','n_embd')}
                    if digest(lineage['shape'])!=digest(expected_shape):
                        raise unavailable('Pinned adapter shape differs from the owned base.')
                    fd=os.open('preparation.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=folder.fd)
                    pins.callback(os.close,fd)
                    pinned=stamp(os.fstat(fd))
                    raw=read_metadata(folder,'preparation.json',128*1024*1024)
                    def check_preparation():
                        if stamp(os.fstat(fd))!=pinned or stamp(os.stat('preparation.json',dir_fd=folder.fd,follow_symlinks=False))!=pinned:
                            raise ValueError('Pinned preparation changed')
                    check_preparation()
                    original=receipt.recheck
                    def recheck(stop):
                        check_preparation();original(stop);check_preparation()
                    receipt.recheck=recheck
                    body=strict_json(raw)
                    if body['revision']!=identity['preparation_revision'] or digest({k:v for k,v in body.items() if k!='revision'})!=body['revision']:
                        raise unavailable('Pinned preparation differs.')
                    receipt.recheck(lambda:None);folder.recheck()
                    try:
                        yield current,receipt,folder_path/'preparation.json',lineage['shape']
                        receipt.recheck(lambda:None);folder.recheck();self.recheck_run(run)
                    finally:
                        receipt.recheck=original
        return owned()

    def _publication_run(self,run_id,request):
        """The run, its recorded inputs and a current-permission check, as for saved reads."""
        run=self.worker.store.get(run_id,measure=False);inputs=recorded_inputs(run.config)
        if inputs.identity['lineage_revision']!=request.expected_revision:raise unavailable('Lineage changed.')
        if inputs.effective_private and not request.confirm_private:
            raise PermissionError('Private saved states need acknowledgement')
        asset,_=self.assets._asset_metadata(inputs.identity['asset_id'])
        access=self.assets.access(asset.source_id,'admit')
        def check():
            self.assets._authorise(access,request.confirm_private,'admit');self.recheck_run(run)
        check()
        return run,inputs,check

    def _publication_state(self,run,inputs):
        from . import gpt2_publication, gpt2_contracts as c
        with self.worker._changed:
            if self.worker._run_id==run.id or self.worker._starting==run.id:
                value=dict(state='running',step=None,operation_id=None)
            else:value=gpt2_publication.publication_state(self.worker.store,run,identity=inputs.identity)
        step=value['step']
        message={
            'none':'No save was interrupted. Every finished save is in the run’s saved states.',
            'recoverable':(f'Saving step {step} was interrupted after its file and its record were written in full; '
                           f'both check. Finishing adds step {step} to the run’s saved states. It removes nothing.'),
            'incomplete':(f'Saving step {step} was interrupted before its record was complete, so the lab cannot finish it. '
                          'It removes nothing; Continue stays unavailable for this run.'),
            'review':'The run’s checkpoint folder holds entries the lab did not write, so it does not change it.',
            'busy':'A save is being written now. Check again when it has finished.',
            'running':'This run is training now. Check again after it stops.',
        }[value['state']]
        return c.PublicationState(run_id=run.id,message=message,**value)

    def publication_preview(self,run_id,request):
        """Read only: what an interrupted save left. Never calls the recovery path."""
        run,inputs,check=self._publication_run(run_id,request)
        value=self._publication_state(run,inputs);check()
        return value

    def recover_publication(self,run_id,request):
        """Finish only the save the preview found complete; refused if anything changed."""
        from . import gpt2_publication
        with self._lock:
            run,inputs,check=self._publication_run(run_id,request)
            with self.worker._changed:
                if self.worker._run_id==run.id or self.worker._starting==run.id:
                    raise unavailable('This run is training now. Check again after it stops.')
                found=gpt2_publication.publication_state(self.worker.store,run,identity=inputs.identity)
                if found!=dict(state='recoverable',step=request.step,operation_id=request.operation_id):
                    raise unavailable('The interrupted save changed since the preview. Check again.')
                check()
                gpt2_publication.recover_operation(self.worker.store,run,operation_id=request.operation_id,
                                                   identity=inputs.identity,check_stop=check)
            return self._publication_state(run,inputs)

    def read_saved(self,run_id,lineage_revision,confirm_private):
        from .gpt2_publication import committed_steps
        run=self.worker.store.get(run_id,measure=False);inputs=recorded_inputs(run.config)
        if inputs.identity['lineage_revision']!=lineage_revision:raise unavailable('Lineage changed.')
        # A read acknowledgement never installs execution/session authority.
        if inputs.effective_private and not confirm_private:
            raise PermissionError('Private saved states need acknowledgement')
        asset,_=self.assets._asset_metadata(inputs.identity['asset_id'])
        access=self.assets.access(asset.source_id,'admit')
        self.assets._authorise(access,confirm_private,'admit')
        values=committed_steps(self.worker.store,run)
        self.assets._authorise(access,confirm_private,'admit');self.recheck_run(run)
        return dict(run_id=run_id,lineage_revision=lineage_revision,
                    effective_private=inputs.effective_private or access.effective_private,
                    states=[{'step':s.step,'revision':s.revision} for s in values])
