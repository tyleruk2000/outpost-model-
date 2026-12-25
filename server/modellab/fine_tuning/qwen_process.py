"""Concrete custom preparation process custody; no public registration.

The dedicated root admission hook is intentionally absent until separately
reviewed integration. No fixed supervisor constructor or globals are reused.
"""
import hashlib
import json
import sys
import threading
import types
from .qwen_contracts import canonical,digest,ExampleRow
from .qwen_constructor import OperationBinding
from .qwen_custody import ChildOwner,CleanupUnconfirmed
from .qwen_execution import CheckedExecution,CHECKED_LOADED,ROOT
from .qwen_files import PreparationFiles
from .qwen_ledger_io import require
from .qwen_preparation import partition_inputs,validate_prepared_row,OMISSIONS,MAX_ROW_BYTES

_LOAD_LOCK=threading.Lock()


def _supervisor(execution):
    """Load only source bytes verified against this exact execution inventory."""
    execution.recheck();inventory=dict(execution.source_inventory)
    prefix='_checked_qwen_prepare_'+execution.binding.operation['source_revision']
    loaded=[]
    with _LOAD_LOCK:
        # No cached ambient package can substitute for the held source bytes.
        require(prefix not in sys.modules)
        package=types.ModuleType(prefix);package.__path__=[];sys.modules[prefix]=package;loaded.append(prefix)
        try:
            for relative in CHECKED_LOADED:
                name=relative.rsplit('/',1)[1][:-3]
                raw=execution.pins.add(ROOT/relative,2*1024*1024)
                require(hashlib.sha256(raw).hexdigest()==inventory[relative])
                module=types.ModuleType(prefix+'.'+name);module.__package__=prefix
                module.__file__=str(ROOT/relative);sys.modules[module.__name__]=module;loaded.append(module.__name__)
                exec(compile(raw,module.__file__,'exec'),module.__dict__)
            execution.recheck();result=module.NativeSupervisor
            return result
        finally:
            # Existing class/function globals retain their exact module objects;
            # remove temporary import aliases, not their retained code objects.
            for name in reversed(loaded):sys.modules.pop(name,None)


class NativeOwner:
    def __init__(self,child,execution,files):
        self.child=child;self.constructing=True;self.initialised=False;self.cleanup_failed=False
        self.execution=None;self.files=None;self.backend=None;self.backend_type=None
        self.closed=False;self.failed=False;self.output_sha256=None;self.commands_completed=False
        self.observe=None
        self.budget=600.0
        try:
            require(type(child) is ChildOwner and type(execution) is CheckedExecution and type(files) is PreparationFiles)
            require(child.native_owners==(self,) and child.files==(files,) and execution.binding is child.parent.binding)
            self.execution=execution;self.files=files
            child.parent.check_active();execution.recheck();files.recheck()
            # No placeholder issuer, caller Boolean or fixed-family readiness can
            # bypass the separate root aggregate-guard/thread admission contract.
            from .qwen_admission import check_registered_preparation
            check_registered_preparation(child.parent.binding,child.parent,self)
            self.backend_type=_supervisor(execution)
            self.backend=self.backend_type.__new__(self.backend_type)
            # Retain the actual backend before its first constructor instruction.
            self.backend_type.__init__(self.backend,self)
            self.initialised=True
        finally:self.constructing=False

    def check(self):
        require(not self.cleanup_failed and not self.closed and not self.failed)
        self.child.parent.check_active();self.execution.recheck();self.files.recheck()
        self.child.parent.check_active()

    def close_without_launch(self):
        require(not self.constructing and not self.child.launch_attempted)
        if self.cleanup_failed:raise CleanupUnconfirmed(self.child.parent)
        if self.closed:return
        try:
            if self.backend is not None:
                require(type(self.backend) is self.backend_type)
                self.backend.close_without_launch()
                require(self.backend.settled_without_launch())
            if self.files is not None:self.files.close()
            if self.execution is not None:self.execution.close()
            self.closed=True
        except BaseException:
            self.cleanup_failed=True;raise

    def finish_after_launch(self):
        """Confirm a launched child's teardown, then close its work resources.

        Retryable (CleanupUnconfirmed, not sticky) while the supervisor still
        waits for exit, watchdog or inherited-lock confirmation. Any other
        failure is sticky. A launch whose process handle was never returned can
        never be finished here; it stays retained until outside reconciliation.
        """
        require(not getattr(self,'constructing',True) and self.child.launch_attempted)
        if self.cleanup_failed:raise CleanupUnconfirmed(self.child.parent)
        if self.closed:return
        backend=self.backend
        if backend is None or type(backend) is not self.backend_type:raise CleanupUnconfirmed(self.child.parent)
        try:
            confirmed=backend.finish(commands_completed=self.commands_completed,output_sha256=self.output_sha256)
        except BaseException:
            self.cleanup_failed=True;raise
        if confirmed is not True:raise CleanupUnconfirmed(self.child.parent)
        try:
            # The work resources close first, so a receipt that cannot be read leaves
            # no descriptor of theirs open behind the sticky failure.
            self.files.close();self.execution.close()
            # The supervisor's receipt is the record of the attempt. The close reply
            # alone set commands_completed; the receipt also needs a zero exit and no
            # supervisor failure. A completion the receipt does not confirm (a child
            # that replied and then exited non-zero, was killed or hung) is withdrawn
            # here, so the two records agree and custody settles as not successful.
            # Never the other way: a receipt claiming more than the parent saw is
            # refused when the role's terminal is written.
            receipt=backend.receipt()
            if self.commands_completed and receipt['commands_completed'] is False:
                self.commands_completed=False;self.output_sha256=None
            self.closed=True
        except BaseException:
            self.cleanup_failed=True;raise

    def settled_without_launch(self):
        return (not getattr(self,'constructing',True) and getattr(self,'closed',False)
            and not getattr(self,'cleanup_failed',True) and not self.child.launch_attempted
            and (self.backend is None or (type(self.backend) is self.backend_type and self.backend.settled_without_launch()))
            and (self.files is None or (self.files.closed and not self.files.cleanup_failed))
            and (self.execution is None or (self.execution.pins.closed and not self.execution.pins.failed)))

    def settled(self):
        if self.settled_without_launch():return True
        return (not getattr(self,'constructing',True) and self.closed and not self.cleanup_failed
            and self.backend is not None and type(self.backend) is self.backend_type and self.backend.settled()
            and self.files.closed and not self.files.cleanup_failed
            and self.execution.pins.closed and not self.execution.pins.failed)

    def run(self):
        try:return self._run()
        except BaseException:
            self.failed=True
            raise ValueError('worker_failed') from None

    def _run(self):
        if self.child.role=='train':return self._train()
        if self.child.role in ('evaluate-base','evaluate-tuned'):return self._evaluate()
        require(self.initialised and not self.commands_completed and not self.closed)
        self.check();group='train' if self.child.role=='prepare-train' else 'heldout'
        rows=partition_inputs(self.child.parent.binding.examples.document.rows)[group]
        reply=self.backend.command('prepare',dict(operation_id=self.child.parent.operation['operation_id'],
            input_sha256=digest(rows),group=group))
        raw=self.files.read_output('preparation.json',8*1024*1024)
        require(len(raw)==reply['bytes'] and hashlib.sha256(raw).hexdigest()==reply['sha256'])
        outcomes=json.loads(raw)
        # The child writes canonical(outcomes); any other encoding of the same
        # values (a repeated key, spacing, escapes, key order) is refused.
        require(canonical(outcomes)==raw)
        require(type(outcomes) is list and len(outcomes)==len(rows)==reply['row_count'])
        for outcome,row in zip(outcomes,rows):
            self.check()
            require(type(outcome) is dict and set(outcome)=={'id','split','row','reason'}
                and outcome['id']==row['id'] and outcome['split']==row['split'] and len(canonical(outcome))<=MAX_ROW_BYTES)
            if outcome['row'] is None:require(type(outcome['reason']) is str and outcome['reason'] in OMISSIONS)
            else:
                require(outcome['reason'] is None);validate_prepared_row(outcome['row'],ExampleRow.model_validate(row))
        close=self.backend.command('close',{})
        closed=self.files.read_output('close.json',262144)
        require(closed==canonical({'status':'closed'}) and len(closed)==close['bytes']
                and hashlib.sha256(closed).hexdigest()==close['sha256'])
        self.check();self.commands_completed=True;self.output_sha256=hashlib.sha256(raw).hexdigest()
        return outcomes


    def _checked_output(self,name,reply,limit):
        raw=self.files.read_output(name,limit)
        require(len(raw)==reply['bytes'] and hashlib.sha256(raw).hexdigest()==reply['sha256'])
        return raw

    def _train(self):
        """Open, save step 0, then 12 updates with saves at 1, 4, 8 and 12, then close.

        ``observe(evidence)`` gets each update's published evidence (loss,
        gradient norm, row ID) and returns True when the person asked to stop:
        no further update is sent, the saves already made stay, and the child
        is closed normally. Nothing here reads the person's row text.
        """
        require(self.initialised and not self.commands_completed and not self.closed)
        self.check()
        identity_raw=self.files.read_input('identity.json',65536)
        identity=json.loads(identity_raw);require(canonical(identity)==identity_raw)
        rows_digest=hashlib.sha256(self.files.read_input('rows.json',16*1024*1024)).hexdigest()
        op=self.child.parent.operation
        opened=self.backend.command('open',dict(operation_id=op['operation_id'],input_sha256=rows_digest,
            preparation_revision=identity['preparation_revision'],identity_sha256=digest(identity)))
        open_record=json.loads(self._checked_output('open.json',opened,262144))
        saves={};updates=[];stopped=False
        def save(step):
            reply=self.backend.command('save',{})
            require(reply['step']==step)
            self._checked_output(f'step-{step}.safetensors',reply,16*1024*1024)
            saves[step]=dict(sha256=reply['sha256'],bytes=reply['bytes'])
        save(0)
        for step in range(1,13):
            self.check()
            if self.observe is not None and self.observe(None) is True:
                stopped=True;break
            reply=self.backend.command('update',{})
            require(reply['step']==step)
            evidence=json.loads(self._checked_output(f'update-{step}.json',reply,262144))
            require(type(evidence) is dict and evidence.get('step')==step)
            summary=dict(step=step,row_id=evidence['example_id'],loss=evidence['loss'],
                         gradient_norm_before_clip=evidence['gradient_norm_before_clip'],
                         target_tokens=evidence['target_tokens'],input_tokens=evidence['input_tokens'],
                         seconds=evidence['forward_through_optimizer_seconds'],sha256=reply['sha256'])
            updates.append(summary)
            if self.observe is not None:self.observe(summary)
            if step in (1,4,8,12):save(step)
        closed=self.backend.command('close',{})
        close_raw=self._checked_output('close.json',closed,262144)
        close_record=json.loads(close_raw)
        self.check();self.commands_completed=True;self.output_sha256=hashlib.sha256(close_raw).hexdigest()
        return dict(stopped=stopped,updates=updates,saves=saves,open=open_record,close=close_record,
                    identity=identity)


    def _evaluate(self):
        """Open, then one ``generate`` per held-back row in order, then close.

        ``observe(case)`` gets each row's published record and returns True to
        stop asking: the remaining rows are left unattempted, the replies made
        so far stay, and the child is closed normally. ``budget`` (seconds,
        counted from open) does the same when the arm's time is used up.
        """
        import time
        require(self.initialised and not self.commands_completed and not self.closed)
        self.check()
        identity_raw=self.files.read_input('identity.json',65536)
        identity=json.loads(identity_raw);require(canonical(identity)==identity_raw)
        receipt=json.loads(self.files.read_input('receipt.json',262144))
        rows_digest=hashlib.sha256(self.files.read_input('rows.json',16*1024*1024)).hexdigest()
        require(receipt['input_sha256']==rows_digest and receipt['group']=='heldout')
        ids=[row['id'] for row in receipt['rows']]
        require(0<len(ids)<=125)
        op=self.child.parent.operation
        opened=self.backend.command('open',dict(operation_id=op['operation_id'],input_sha256=rows_digest,
            preparation_revision=identity['preparation_revision'],identity_sha256=digest(identity)))
        open_record=json.loads(self._checked_output('open.json',opened,262144))
        require(open_record.get('role')==self.child.role and open_record.get('rows')==len(ids))
        started=time.monotonic();cases=[];ended=None
        for index,row_id in enumerate(ids):
            self.check()
            if self.observe is not None and self.observe(None) is True:
                ended='stopped';break
            if time.monotonic()-started>self.budget:
                ended='time_budget';break
            reply=self.backend.command('generate',{'index':index})
            require(reply['index']==index)
            case=json.loads(self._checked_output(f'case-{index}.json',reply,262144))
            require(type(case) is dict and case.get('index')==index and case.get('id')==row_id)
            cases.append(dict(case,sha256=reply['sha256']))
            if self.observe is not None:self.observe(case)
        closed=self.backend.command('close',{})
        close_raw=self._checked_output('close.json',closed,262144)
        close_record=json.loads(close_raw)
        require(close_record.get('status')=='closed'
                and close_record.get('frozen_parameters_digest')==open_record['frozen_parameters_digest'])
        self.check();self.commands_completed=True;self.output_sha256=hashlib.sha256(close_raw).hexdigest()
        return dict(open=open_record,cases=cases,close=close_record,ended=ended,expected=ids)


def open_preparation(child,execution,files):
    require(type(child) is ChildOwner)
    owner=NativeOwner.__new__(NativeOwner);child.retain_native(owner)
    try:
        NativeOwner.__init__(owner,child,execution,files)
        return owner
    except BaseException:
        # Only a definitively finished prelaunch constructor may close cleanly.
        # A marker/Popen-unknown path remains retained and unsettled.
        if not getattr(owner,'constructing',True) and not child.launch_attempted:
            try:owner.close_without_launch()
            except BaseException:raise CleanupUnconfirmed(child.parent) from None
        raise
