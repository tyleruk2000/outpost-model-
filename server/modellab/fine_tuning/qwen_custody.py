"""Registered custom preparation custody and durable no-launch failure paths.

No native process is launched here. A future independently checked supervisor
must attach before its constructor and provide real exit evidence. A launch mark
without that implementation remains unsettled; it can never become no-launch.
"""
from dataclasses import dataclass,field
import os
from pathlib import Path
import stat
import time
from uuid import uuid4
from .gpt2_assets import HeldDirectory,stamp
from .qwen_contracts import digest
from .qwen_constructor import OperationBinding,ROLES,KIND,spec,validate_ledger
from .qwen_ledger_io import LedgerFiles,read_ledger,decode,require


ADMITTED=frozenset(('operation.json','queued.json','admission-closed.json'))


@dataclass(frozen=True)
class PreparationClock:
    """Coordinator creates this before preparation validation, never per child."""
    started:float=field(default_factory=time.monotonic,init=False)
    # Whole-attempt budget: 600 s for preparation, 1,800 s for training.
    seconds:int=600
    @property
    def deadline(self):return self.started+self.seconds
    def check(self):
        if time.monotonic()>=self.deadline:raise TimeoutError('Preparation attempt exceeded its shared deadline')


class CleanupUnconfirmed(RuntimeError):
    def __init__(self,owner):
        super().__init__('Qwen preparation custody remains unconfirmed');self.owner=owner


class OwnerRegistry:
    """Service-owned strong references; no registration creates a native slot."""
    def __init__(self):self.owners={}
    def retain(self,operation_id,owner):
        require(operation_id not in self.owners and len(self.owners)<1024);self.owners[operation_id]=owner
    def get(self,operation_id):return self.owners.get(operation_id)
    def retire(self,owner):
        require(owner.settled() and self.get(owner.operation['operation_id']) is owner)
        del self.owners[owner.operation['operation_id']]


def _owned(binding):
    """Callback-free ownership check usable for cleanup after cancellation."""
    lease=binding.lease;ticket=binding.ticket;op=binding.operation
    require(lease.worker is binding.worker and lease.custody is ticket and ticket.worker is binding.worker
            and ticket.matches_lease(lease) and lease.heavy is True and ticket.kind==spec(op)['ticket']
            and ticket.generation==op['generation'] and ticket.request_digest==op['request_revision']
            and ticket.operation_id==op['operation_id']==lease.operation_id and ticket.job_id==op['job_id'])


class FinalAuthority:
    """Independent duplicate permission pins survive closure of the row reader.

    Current access is still checked on every use, not inferred from a historical
    permission digest. Only metadata pins are duplicated; no private row payload.
    """
    def __init__(self,binding):
        self.folder=None;self.pins={};self.closed=False;self.cleanup_failed=False
        self.binding=binding;self.operation=binding.operation;self.stop=binding.reader_scope.stop
        try:
            binding.recheck();access=binding.examples.access
            self.folder=HeldDirectory(access.folder.path)
            for pin in (access.manifest_pin,access.permission_pin):
                fd=os.dup(pin.fd);self.pins[pin.name]=(fd,pin.stamp)
            self.recheck()
        except BaseException:
            self.close();raise

    def recheck(self):
        require(not self.closed and not self.cleanup_failed)
        self.stop();_owned(self.binding);self.binding.lease.assert_active()
        try:
            self.folder.recheck();values={}
            for name,(fd,before) in self.pins.items():
                require(stamp(os.fstat(fd))==before
                        and stamp(os.stat(name,dir_fd=self.folder.fd,follow_symlinks=False))==before)
                raw=os.pread(fd,16385 if name=='manifest.json' else 4097,0)
                require(len(raw)==before[6]);values[name]=decode(raw)
                require(stamp(os.fstat(fd))==before)
            manifest=values['manifest.json'];permission=values['permission.json'];op=self.operation
            require(manifest['examples_id']==op['examples_id'] and manifest['revision']==op['examples_revision']
                    and manifest['effective_private']==op['effective_private']
                    and permission['authorised'] is True and permission['examples_id']==op['examples_id']
                    and permission['revision']==op['examples_revision'] and digest(permission)==op['permission_revision'])
            self.folder.recheck()
            for name,(fd,before) in self.pins.items():
                require(stamp(os.fstat(fd))==before
                        and stamp(os.stat(name,dir_fd=self.folder.fd,follow_symlinks=False))==before)
        except (ValueError,OSError,KeyError):raise PermissionError('Current examples permission changed') from None
        # No external callback after the final permission-pin validation.
        _owned(self.binding);self.binding.lease.assert_active()

    def close(self):
        if self.cleanup_failed:raise RuntimeError('Final authority cleanup remains unconfirmed')
        if self.closed:return
        error=None
        for name,(fd,_) in list(self.pins.items()):
            del self.pins[name]
            try:os.close(fd)
            except BaseException as found:
                self.cleanup_failed=True
                if error is None:error=found
        if self.folder is not None:
            try:self.folder.close();self.folder=None
            except BaseException as found:
                self.cleanup_failed=True
                if error is None:error=found
        if error is not None:raise error
        self.closed=True


class ChildOwner:
    """Actual retained role construction state, even before a native handle exists."""
    def __init__(self,parent,role,ordinal):
        self.parent=parent;self.role=role;self.ordinal=ordinal;self.child_id=uuid4().hex
        self.store=None;self.folder=None;self.native=None;self._native_owners=[];self._files=[]
        self.initialised=False;self.intent_durable=False;self.binding_durable=False
        self.constructing=True;self.launch_attempted=False;self.launch_durable=False
        self.binding=None;self.terminal=None;self.cleanup_failed=False;self.ledger_closed=False;self.launch_record=None
        try:
            self.store=LedgerFiles.__new__(LedgerFiles)
            LedgerFiles.__init__(self.store,parent.path,parent.operation)
            require(self.store.read('composite.json')==parent.claim)
            self.intent=dict(version=1,owner_id=parent.owner_id,claim_sha256=digest(parent.claim),role=role,
                             ordinal=ordinal,child_id=self.child_id)
            self.store.write(role+'-intent.json',self.intent,check=parent.check_active)
            self.intent_durable=True
            name='qwen-worker-'+self.child_id
            os.mkdir(name,0o700,dir_fd=self.store.folder.fd);os.fsync(self.store.folder.fd)
            self.folder=HeldDirectory(parent.path/name)
            node=os.fstat(self.folder.fd)
            self.child=dict(name=name,device=node.st_dev,inode=node.st_ino)
            self.binding=dict(version=1,owner_id=parent.owner_id,claim_sha256=digest(parent.claim),
                              intent_sha256=digest(self.intent),role=role,child=self.child)
            self.store.write(role+'-binding.json',self.binding,check=parent.check_active)
            self.binding_durable=True;self.initialised=True
        finally:self.constructing=False

    def settled(self):
        return (getattr(self,'initialised',False) and not getattr(self,'constructing',True)
                and self._natives_settled() and not getattr(self,'cleanup_failed',True)
                and getattr(self,'terminal',None) is not None and getattr(self,'ledger_closed',False)
                and getattr(self,'folder',None) is None and getattr(self,'native',None) is None
                and all(f.closed and not f.cleanup_failed for f in getattr(self,'files',())))

    def _natives_settled(self,without_launch=False):
        if not self.native_owners:return True
        from .qwen_process import NativeOwner
        return all(type(n) is NativeOwner and getattr(n,'child',None) is self
                   and (n.settled_without_launch() if without_launch else n.settled()) for n in self.native_owners)

    @property
    def successful(self):
        return (self.settled() and self.terminal['outcome']=='child_exited' and self.terminal['return_code']==0
                and len(self.native_owners)==1 and self.native_owners[0].commands_completed
                and self.native_owners[0].output_sha256 is not None)

    @property
    def native_owners(self):return tuple(getattr(self,'_native_owners',()))

    @property
    def files(self):return tuple(getattr(self,'_files',()))

    def retain_native(self,instance):
        # The future checked native constructor attaches its actual object here
        # before __init__. Until its independent exit integration exists, every
        # such object remains unsettled, even if the convenience pointer is lost.
        self.parent.check_active()
        require(self.initialised and not self.native_owners and instance is not None)
        self._native_owners.append(instance);self.native=instance

    def prepare_files(self):
        """Keep the real file custodian before its constructor can fail."""
        from .qwen_files import PreparationFiles
        self.parent.check_active();require(self.initialised and self.binding_durable and not self.files and not self.launch_attempted)
        files=PreparationFiles.__new__(PreparationFiles);self._files.append(files)
        PreparationFiles.__init__(files,self.folder.path,self.role,self.parent.operation['operation_id'],self.parent.check_active)
        return files

    def mark_launch_attempted(self,plan_revision,profile_revision,weights_verified):
        """Durable pre-Popen marker naming the persisted launch plan and profile,
        and whether the execution verified the weights (the plan records it too)."""
        self.parent.check_active()
        require(self.initialised and self.binding_durable and not self.constructing
                and self.binding is not None and not self.launch_attempted and not self.cleanup_failed)
        require(all(type(v) is str and len(v)==64 and set(v)<=set('0123456789abcdef') for v in (plan_revision,profile_revision)))
        require(type(weights_verified) is bool)
        # Set before durable write: any partial marker outcome is conservative.
        # No authority or deadline check runs inside or after the write (they
        # all ran above, before the flag): after a durable marker the only
        # possible outcomes are Popen called, or a recorded marked_without_popen.
        self.launch_attempted=True
        record=dict(version=1,owner_id=self.parent.owner_id,claim_sha256=digest(self.parent.claim),
                    binding_sha256=digest(self.binding),role=self.role,launch_attempted=True,
                    plan_revision=plan_revision,profile_revision=profile_revision,weights_verified=weights_verified)

        self.store.write(self.role+'-launch.json',record)
        self.launch_record=record;self.launch_durable=True

    def finish_after_exit(self):
        """Role terminal for a launched child, after confirmed process settlement.

        The one concrete native owner must have closed its work resources and its
        supervisor must hold the durable exit receipt through its own ledger
        handle. The terminal is written before those last handles close.
        """
        from .qwen_process import NativeOwner
        if self.cleanup_failed:raise CleanupUnconfirmed(self.parent)
        if self.settled():return
        natives=self.native_owners
        if (not self.initialised or not self.binding_durable or self.constructing or not self.launch_attempted
                or not self.launch_durable or len(natives)!=1 or type(natives[0]) is not NativeOwner
                or natives[0].child is not self or not natives[0].closed or natives[0].cleanup_failed):
            raise CleanupUnconfirmed(self.parent)
        native=natives[0];backend=native.backend
        if backend is None or type(backend) is not native.backend_type or not backend.process_settled():
            raise CleanupUnconfirmed(self.parent)
        try:
            _owned(self.parent.binding);self.store.recheck();self.folder.recheck()
            receipt=backend.receipt()
            require(receipt['role']==self.role and receipt['plan_revision']==self.launch_record['plan_revision']
                    and receipt['profile_revision']==self.launch_record['profile_revision']
                    and receipt['commands_completed'] is native.commands_completed
                    and receipt['output_sha256']==native.output_sha256 and type(receipt['popen_called']) is bool)
            if receipt['popen_called']:
                outcome='child_exited';require(type(receipt['return_code']) is int and receipt['child_exit_confirmed'] is True)
            else:
                # The durable marker was written and Popen was never called.
                outcome='marked_without_popen'
                require(receipt['return_code'] is None and receipt['child_exit_confirmed'] is False
                        and receipt['commands_completed'] is False)
            for files in self.files:files.close()
            self.folder.close();self.folder=None
            terminal=dict(version=1,owner_id=self.parent.owner_id,claim_sha256=digest(self.parent.claim),
                intent_sha256=digest(self.intent),binding_sha256=digest(self.binding),role=self.role,
                outcome=outcome,constructor_finished=True,launch_attempted=True,
                return_code=receipt['return_code'],supervisor_sha256=digest(receipt),native_lock_released=True,
                watchdog_joined=True,work_descriptors_closed=True,ledger_handles_pending=True)
            self.native=None
            self.store.write(self.role+'-terminal.json',terminal)
            backend.close_ledger()
            self.store.close();self.ledger_closed=True;self.terminal=terminal
        except BaseException:
            self.cleanup_failed=True;raise

    def finish_without_launch(self):
        if self.cleanup_failed:raise CleanupUnconfirmed(self.parent)
        if self.settled():return
        if (not self.initialised or not self.binding_durable or self.constructing
                or self.launch_attempted or not self._natives_settled(without_launch=True) or self.binding is None):
            raise CleanupUnconfirmed(self.parent)
        try:
            _owned(self.parent.binding);self.store.recheck();self.folder.recheck()
            for files in self.files:files.close()
            self.folder.close();self.folder=None
            terminal=dict(version=1,owner_id=self.parent.owner_id,claim_sha256=digest(self.parent.claim),
                intent_sha256=digest(self.intent),binding_sha256=digest(self.binding),role=self.role,
                outcome='registered_without_launch',constructor_finished=True,launch_attempted=False,
                return_code=None,supervisor_sha256=None,native_lock_released=True,watchdog_joined=True,
                work_descriptors_closed=True,ledger_handles_pending=True)
            # Any ever-attached concrete owner proved its constructor finished
            # without a launch marker and confirmed every actual resource closed.
            self.native=None
            self.store.write(self.role+'-terminal.json',terminal)
            self.store.close();self.ledger_closed=True;self.terminal=terminal
        except BaseException:
            self.cleanup_failed=True;raise


class CompositeOwner:
    def __init__(self,binding,registry,clock):
        self.binding=binding;self.registry=registry;self.clock=clock;self.operation=binding.operation
        self.owner_id=uuid4().hex;self._children=[];self.store=None;self.authority=None;self.claim=None
        self.constructing=True;self.sealed=False;self.terminal_durable=False;self.cleanup_failed=False
        self.roles=spec(self.operation)['roles']
        self.path=Path(binding.worker.data_dir)/spec(self.operation)['root']/self.operation['operation_id']
        try:
            self.check_active()
            self.store=LedgerFiles.__new__(LedgerFiles);LedgerFiles.__init__(self.store,self.path,self.operation)
            # Only the job service's queued and closed admission records may
            # precede the claim (qwen_admission); the admission is closed.
            require(self.store.names()==ADMITTED)
            self.authority=FinalAuthority.__new__(FinalAuthority);FinalAuthority.__init__(self.authority,binding)
            claim=dict(version=1,kind=self.operation['kind'],owner_id=self.owner_id,operation_id=self.operation['operation_id'],
                reader_operation_id=self.operation['reader_operation_id'],generation=self.operation['generation'],
                operation_revision=binding.operation_revision,execution={k:self.operation[k] for k in ('source_revision','runtime_revision','guard_revision')},
                expected_roles=list(self.roles),inputs=self.operation['inputs'])
            self.store.write('composite.json',claim,check=self.check_active);self.claim=claim
        finally:self.constructing=False

    def check_active(self):
        require(not getattr(self,'sealed',False) and not getattr(self,'cleanup_failed',False))
        self.clock.check();self.binding.recheck()
        require(digest(self.operation)==self.binding.operation_revision)
        require(self.registry.get(self.binding.operation['operation_id']) is self)
        if getattr(self,'store',None) is not None and getattr(self.store,'folder',None) is not None:self.store.recheck()
        self.clock.check()

    @property
    def children(self):return tuple(getattr(self,'_children',()))

    def begin_child(self,role):
        self.check_active();require(type(role) is str and len(self.children)<len(self.roles) and role==self.roles[len(self.children)])
        require(not self.children or self.children[-1].successful)
        child=ChildOwner.__new__(ChildOwner);self._children.append(child)
        # The composite/lease retain this object before any child __init__/mkdir.
        ChildOwner.__init__(child,self,role,len(self.children)-1)
        return child

    def settled(self):
        return (not getattr(self,'constructing',True) and getattr(self,'sealed',False)
                and getattr(self,'terminal_durable',False) and not getattr(self,'cleanup_failed',True)
                and getattr(self,'store',None) is not None and self.store.closed and not self.store.cleanup_failed
                and getattr(self,'authority',None) is not None and self.authority.closed and not self.authority.cleanup_failed
                and self.binding.examples.closed and self.binding.reader_scope.settled
                and not self.binding.reader_scope.cleanup_failed
                and all(child.settled() for child in getattr(self,'children',())))

    def check_publication(self):
        # Permission callbacks and held-file checks can consume the remaining
        # whole-operation budget; only a final callback-free clock check admits.
        self.clock.check();self.authority.recheck();self.clock.check()

    def finish(self,outcome,preparation_revision=None):
        if getattr(self,'cleanup_failed',False):raise CleanupUnconfirmed(self)
        if self.settled():return
        require(outcome in ('completed','failed','stopped'))
        self.sealed=True
        if self.constructing or any(not child.settled() for child in self.children):raise CleanupUnconfirmed(self)
        if outcome=='completed':
            # Actual successful-child terminal support is supplied only by the
            # later native wrapper, never by a test receipt or an absent process.
            require(len(self.children)==len(self.roles) and all(child.successful for child in self.children)
                    and type(preparation_revision) is str and len(preparation_revision)==64)
            self.check_publication()
        else:require(preparation_revision is None)
        _owned(self.binding)
        if self.store is None or self.authority is None:raise CleanupUnconfirmed(self)
        try:
            self.binding.examples.close();self.binding.reader_scope.close()
            if outcome=='completed':self.check_publication()
            if self.claim is None:
                require(not self.children and self.store.names()==ADMITTED)
                terminal=dict(version=1,kind=self.operation['kind'],owner_id=self.owner_id,operation_id=self.operation['operation_id'],
                    reader_operation_id=self.operation['reader_operation_id'],generation=self.operation['generation'],
                    operation_revision=self.binding.operation_revision,outcome='registered_before_claim_without_launch',
                    constructors_started=0,children_created=0,launch_attempted=False,registration_closed=True,
                    constructor_finished=True,work_handles_closed=True,reader_scope_closed=True)
                self.store.write('registration-failure.json',terminal)
            else:
                roles=[]
                for i,role in enumerate(self.roles):
                    roles.append(dict(role=role,outcome='settled' if i<len(self.children) else 'never_attempted',
                        terminal_sha256=digest(self.children[i].terminal) if i<len(self.children) else None))
                terminal=dict(version=1,owner_id=self.owner_id,claim_sha256=digest(self.claim),
                    operation_revision=self.binding.operation_revision,generation=self.operation['generation'],
                    reader_operation_id=self.operation['reader_operation_id'],roles=roles,outcome=outcome,
                    preparation_revision=preparation_revision,registration_closed=True,all_constructors_finished=True,
                    all_children_settled=True,work_handles_closed=True,reader_scope_closed=True,ledger_handles_pending=True)
                self.store.write('composite-terminal.json',terminal,
                    check=self.check_publication if outcome=='completed' else lambda:None)
            read_ledger(self.path,self.operation)
            if outcome=='completed':self.check_publication()
            self.terminal_durable=True
            self.authority.close();self.store.close()
        except BaseException:
            self.cleanup_failed=True;raise


def create_owner(binding,registry,clock):
    require(type(binding) is OperationBinding and type(registry) is OwnerRegistry and type(clock) is PreparationClock)
    clock.check();binding.recheck();clock.check()
    owner=CompositeOwner.__new__(CompositeOwner)
    registry.retain(binding.operation['operation_id'],owner)
    binding.lease.register_owner(owner,owner.settled)
    try:CompositeOwner.__init__(owner,binding,registry,clock)
    except BaseException as original:
        try:owner.finish('failed')
        except BaseException as cleanup:raise CleanupUnconfirmed(owner) from cleanup
        raise original
    return owner
