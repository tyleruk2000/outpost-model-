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
from .qwen_execution import CheckedExecution,ROOT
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
            for name in ('common','protocol','execution','supervision'):
                relative='examples/standard_tools/qwen_examples/'+name+'.py'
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
            self.files.close();self.execution.close();self.closed=True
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
