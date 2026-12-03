"""Durable registered-owner evidence, distinct from zero-owner and child exit."""
import os
import json
import math
from pathlib import Path
import re
import stat
from uuid import uuid4

from .gpt2_assets import HeldDirectory, read_metadata, write_metadata, strict_json, digest, stamp

MAX_BYTES = 8192
NAME = re.compile(r'constructor-([0-9a-f]{32})(-child|-terminal)?\.json\Z')
EXECUTION_KEYS = {'source_revision','policy_revision','runtime_revision','guard_revision'}


def _raw_settled(owner):
    process = getattr(owner, 'process', None)
    try:
        if process is not None and process.poll() is None:return False
        watchdog = getattr(owner, '_watchdog_thread', None)
        return getattr(owner, 'lock_fd', None) is None and not (watchdog is not None and watchdog.is_alive())
    except BaseException:return False


def operation_binding(lease, path):
    """Bind exact scheduler generation and immutable job/run request identity."""
    from modellab.training.auxiliary import AuxiliaryLease
    from modellab.training.gpt2_ownership import Gpt2RunLease
    from modellab.training.custody import PendingCustody
    from modellab.training.worker import TrainingWorker
    from .gpt2_no_native import job_identity
    from .gpt2_run_no_native import run_identity
    if type(lease.worker) is not TrainingWorker:raise ValueError('Concrete scheduler required')
    lease.assert_active()
    if type(lease) is AuxiliaryLease:
        ticket = lease.custody
        if type(ticket) is not PendingCustody or not ticket.matches_lease(lease):raise ValueError('Concrete pending custody required')
        record_kind, kind, operation_id = 'job', ticket.kind, ticket.operation_id
        generation, identity = ticket.generation, ticket.request_digest
        bound = lambda record: job_identity(record) == identity and record['info']['operation_id'] == operation_id
    elif type(lease) is Gpt2RunLease:
        from .gpt2_training import Gpt2Training
        if type(getattr(lease,'execution',None)) is not Gpt2Training or lease.execution.lease is not lease:
            raise ValueError('Concrete run execution custody required')
        record = lease._operation_identity
        if not isinstance(record, dict):raise ValueError('Run operation not bound')
        record_kind, kind, operation_id = 'run', 'train', record['operation_id']
        generation, identity = lease._receipt_generation, run_identity(record)
        bound = lambda record: run_identity(record) == identity
    else:raise ValueError('Concrete product lease required')
    if kind not in {'admit','prepare','compare','train'}:raise ValueError('Native owner kind differs')
    expected = Path(lease.worker.data_dir)/'gpt2-work'/operation_id
    if Path(path) != expected:raise ValueError('Owner operation root differs')
    with HeldDirectory(expected) as folder:
        record = strict_json(read_metadata(folder, record_kind+'.json', 65536))
        if not bound(record):raise ValueError('Owner operation identity differs')
    return dict(record_kind=record_kind, kind=kind, operation_id=operation_id,
                generation=generation, record_identity_sha256=identity)


def _validate_lineage(lineage, record, execution):
    from uuid import UUID
    from .gpt2_checkpoint import validate_identity
    if (not isinstance(lineage,dict) or set(lineage)!={'version','identity','effective_private','start_operation_id'}
            or type(lineage['version']) is not int or lineage['version']!=1 or type(lineage['effective_private']) is not bool
            or not isinstance(lineage['start_operation_id'],str) or str(UUID(lineage['start_operation_id']))!=lineage['start_operation_id']):
        raise ValueError('Constructor run lineage differs')
    identity=lineage['identity'];validate_identity(identity)
    preimage={**lineage,'identity':{k:v for k,v in identity.items() if k!='lineage_revision'}}
    if (identity['run_id']!=record['run_id'] or identity['lineage_revision']!=record['lineage_revision']
            or digest(preimage)!=record['lineage_revision'] or any(identity[k]!=v for k,v in execution.items())):
        raise ValueError('Constructor execution differs from immutable lineage')


def _never_launched_supervisor(value, execution):
    if (not isinstance(value,dict) or value.get('child_exit_confirmed') is not False
            or value.get('return_code') is not None or value.get('source_revision')!=execution['source_revision']
            or value.get('signal_outcome') is not None):
        raise ValueError('Never-launched supervisor evidence differs')
    for field in ('samples','checkpoint_observations','stage_observations'):
        if field in value and (type(value[field]) is not list or value[field]):
            raise ValueError('Never-launched receipt records child execution')
    for field in ('rss_sample_count','peak_sampled_child_rss_bytes'):
        if field in value and (type(value[field]) is not int or value[field]!=0):
            raise ValueError('Never-launched receipt records child resources')
    if 'observed_child_cpu_seconds' in value:
        count=value['observed_child_cpu_seconds']
        if type(count) not in (int,float) or not math.isfinite(count) or count!=0:
            raise ValueError('Never-launched receipt records child CPU')


class ConstructorState:
    """One retained actual owner; callbacks expose only durable settlement."""
    def __init__(self, owner, runtime, lease, path):
        from .gpt2_runtime import CheckedRuntime
        if type(runtime) is not CheckedRuntime or runtime._lease is not lease or runtime.ProductWorker is not type(owner):
            raise ValueError('Checked constructor authority required')
        runtime.recheck()
        self.owner, self.lease = owner, lease
        self.binding = operation_binding(lease, path)
        self.path = Path(path)
        self.execution = runtime.execution_identity
        if set(self.execution) != EXECUTION_KEYS or any(not isinstance(v,str) or not re.fullmatch('[0-9a-f]{64}',v) for v in self.execution.values()):
            raise ValueError('Constructor execution identity differs')
        self.lineage = None
        if self.binding['record_kind']=='run':
            self.lineage = json.loads(json.dumps(lease.execution.run.config['gpt2_product']))
            _validate_lineage(self.lineage,lease._operation_identity,self.execution)
        self.owner_id = uuid4().hex
        self.constructing = True
        self.launch_attempted = False
        self.allocation_pending = False
        self.child = None
        self.folder = self.child_folder = None
        self.claim = None
        self.claim_durable = False
        self._pins = {}
        self.terminal_durable = False
        self.child_binding = None

    def settled(self):
        """Read the terminal barrier without locks, callbacks or filesystem IO."""
        return self.terminal_durable

    def uncertain_launch(self):
        """A marked launch without a returned handle can never prove absence."""
        return self.launch_attempted and getattr(self.owner, 'process', None) is None

    def claim_owner(self):
        """Publish an immutable claim before this registered constructor starts."""
        self.folder = HeldDirectory(self.path)
        self.claim = dict(version=1, owner_id=self.owner_id, execution=self.execution, lineage=self.lineage, **self.binding)
        write_metadata(self.folder, self._name(), self.claim)
        self._pin(self._name())
        self._check_claim()
        self.claim_durable = True

    def _name(self, suffix=''):
        return 'constructor-'+self.owner_id+suffix+'.json'

    def _pin(self, name):
        if name in self._pins:
            self._recheck_pins()
            return
        fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=self.folder.fd)
        try:
            node=os.fstat(fd)
            if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1 or node.st_size>MAX_BYTES:
                raise ValueError('Constructor metadata bound')
            self._pins[name]=(fd,stamp(node))
            fd=None
            self._recheck_pins()
        finally:
            if fd is not None:os.close(fd)

    def _recheck_pins(self):
        for name,(fd,before) in self._pins.items():
            if stamp(os.fstat(fd))!=before or stamp(os.stat(name,dir_fd=self.folder.fd,follow_symlinks=False))!=before:
                raise ValueError('Held constructor metadata changed')

    def _check_claim(self):
        if self.folder is None or self.claim is None:raise ValueError('Constructor claim was not published')
        self.folder.recheck()
        self._recheck_pins()
        if strict_json(read_metadata(self.folder,self._name(),MAX_BYTES)) != self.claim:
            raise ValueError('Constructor claim changed')
        # Lifecycle status can change; immutable request/run identity cannot.
        from .gpt2_no_native import job_identity
        from .gpt2_run_no_native import run_identity
        record = strict_json(read_metadata(self.folder,self.binding['record_kind']+'.json',65536))
        identity = job_identity(record) if self.binding['record_kind']=='job' else run_identity(record)
        if identity != self.binding['record_identity_sha256']:raise ValueError('Constructor request changed')

    def begin_allocation(self):
        """Mark directory allocation before mkdir can create an unbound child."""
        if self.child is not None or self.allocation_pending:raise ValueError('Child allocation repeated')
        self.allocation_pending = True

    def bind_child(self, anchor):
        """Retain the exact newly allocated directory before staging can fail."""
        if not self.allocation_pending or self.child is not None:raise ValueError('Unexpected child allocation')
        anchor.recheck()
        if anchor.path.parent != self.path or not re.fullmatch('gpt2-worker-[0-9a-f]{32}',anchor.path.name):
            raise ValueError('Constructor child path differs')
        node = os.fstat(anchor.fd)
        self.child = dict(name=anchor.path.name,device=node.st_dev,inode=node.st_ino)
        self.child_folder = HeldDirectory(anchor.path)
        if (os.fstat(self.child_folder.fd).st_dev,os.fstat(self.child_folder.fd).st_ino)!=(node.st_dev,node.st_ino):
            raise ValueError('Constructor child replaced')
        self.child_binding = dict(version=1,owner_id=self.owner_id,claim_sha256=digest(self.claim),child=self.child)
        self._check_claim()
        write_metadata(self.folder,self._name('-child'),self.child_binding)
        self._pin(self._name('-child'))
        self._check_child()
        self.allocation_pending = False

    def _check_child(self):
        if self.child is None:return
        if self.child_folder is None:raise ValueError('Lost constructor child identity')
        self.child_folder.recheck()
        node=os.fstat(self.child_folder.fd)
        if (node.st_dev,node.st_ino)!=(self.child['device'],self.child['inode']):raise ValueError('Constructor child changed')
        if strict_json(read_metadata(self.folder,self._name('-child'),MAX_BYTES))!=self.child_binding:
            raise ValueError('Constructor child binding changed')

    def mark_launch_attempted(self):
        """Irreversibly mark the native Popen boundary before it is invoked."""
        if self.launch_attempted:raise RuntimeError('Native launch already attempted')
        self.launch_attempted = True

    def publish_terminal(self):
        """Sync affirmative settlement before a scheduler callback may succeed."""
        if self.terminal_durable:return
        if self.constructing:return
        if not self.lease.registered():raise RuntimeError('Constructor scheduler generation changed')
        if not self.claim_durable or self.allocation_pending or self.uncertain_launch() or not _raw_settled(self.owner):
            raise RuntimeError('Registered constructor settlement is unconfirmed')
        watchdog=getattr(self.owner,'_watchdog_thread',None)
        if watchdog is not None:
            watchdog.join(timeout=0)
            if watchdog.is_alive():raise RuntimeError('Constructor watchdog join is unconfirmed')
        self._check_claim();self._check_child()
        process = getattr(self.owner,'process',None)
        supervisor = None
        if self.launch_attempted:
            if self.child is None or process is None or type(process.returncode) is not int:
                raise ValueError('Actual native exit is missing')
            supervisor = strict_json(read_metadata(self.child_folder,'supervisor.json',4*1024*1024))
            if (supervisor.get('child_exit_confirmed') is not True or type(supervisor.get('return_code')) is not int
                    or supervisor['return_code'] != process.returncode or supervisor.get('source_revision') != self.execution['source_revision']):
                raise ValueError('Actual supervisor exit differs')
        elif process is not None:raise ValueError('Native handle without launch marker')
        elif self.child is not None:
            try:unspawned=strict_json(read_metadata(self.child_folder,'supervisor.json',4*1024*1024))
            except FileNotFoundError:pass
            else:
                _never_launched_supervisor(unspawned,self.execution)
        value = dict(version=1,owner_id=self.owner_id,claim_sha256=digest(self.claim),
            outcome='child_exited' if self.launch_attempted else 'registered_without_launch',
            child=self.child,child_binding_sha256=digest(self.child_binding) if self.child is not None else None,
            constructor_finished=True,launch_attempted=self.launch_attempted,return_code=process.returncode if process is not None else None,
            supervisor_sha256=digest(supervisor) if supervisor is not None else None,
            native_lock_released=True,watchdog_joined=True)
        name=self._name('-terminal')
        try:old=strict_json(read_metadata(self.folder,name,MAX_BYTES))
        except FileNotFoundError:write_metadata(self.folder,name,value)
        else:
            if old != value:raise ValueError('Conflicting constructor terminal')
            self._pin(name)
            os.fsync(self._pins[name][0]);os.fsync(self.folder.fd)
        self._check_claim();self._check_child()
        if strict_json(read_metadata(self.folder,name,MAX_BYTES)) != value:raise ValueError('Constructor terminal changed')
        # write_metadata fsyncs both file and held directory before this flag.
        self.terminal_durable = True
        self.close_handles()

    def close_handles(self):
        """Close retained metadata descriptors after proof or explicit test cleanup."""
        for fd,_ in self._pins.values():os.close(fd)
        self._pins.clear()
        if self.child_folder is not None:self.child_folder.close();self.child_folder=None
        if self.folder is not None:self.folder.close();self.folder=None


def validate_ledger(records, children, operation, record_kind):
    """Check complete bounded owner coverage without inferring missing launches."""
    from .gpt2_no_native import job_identity
    from .gpt2_run_no_native import run_identity
    kind = operation['kind'] if record_kind=='run' else operation['info']['kind']
    operation_id = operation['operation_id'] if record_kind=='run' else operation['info']['operation_id']
    identity = run_identity(operation) if record_kind=='run' else job_identity(operation)
    limit = {'train':41,'compare':2,'admit':1,'prepare':1}.get(kind,0)
    owners = {}
    for name,value in records.items():
        match=NAME.fullmatch(name)
        if match is None:raise ValueError('Unknown constructor record')
        owners.setdefault(match[1],{})[match[2] or ''] = value
    if not owners or len(owners)>limit:raise ValueError('Constructor owner count differs')
    covered=set();common=None
    for owner_id,parts in owners.items():
        if set(parts) not in ({'','-terminal'},{'','-child','-terminal'}):raise ValueError('Incomplete constructor ledger')
        claim,terminal=parts[''],parts['-terminal']
        if not isinstance(claim,dict) or set(claim)!={'version','owner_id','execution','lineage','record_kind','kind','operation_id','generation','record_identity_sha256'}:
            raise ValueError('Constructor claim fields differ')
        execution=claim['execution']
        if (type(claim['version']) is not int or claim['version']!=1 or claim['owner_id']!=owner_id
                or claim['record_kind']!=record_kind or claim['kind']!=kind or claim['operation_id']!=operation_id
                or claim['record_identity_sha256']!=identity or not isinstance(claim['generation'],str)
                or not re.fullmatch('[0-9a-f]{32}',claim['generation']) or not isinstance(execution,dict)
                or set(execution)!=EXECUTION_KEYS or any(not isinstance(v,str) or not re.fullmatch('[0-9a-f]{64}',v) for v in execution.values())):
            raise ValueError('Constructor claim identity differs')
        if record_kind=='run':_validate_lineage(claim['lineage'],operation,execution)
        elif claim['lineage'] is not None:raise ValueError('Unexpected job lineage')
        pair=(claim['generation'],execution)
        if common is not None and common!=pair:raise ValueError('Constructor generation/source differs')
        common=pair
        if not isinstance(terminal,dict) or set(terminal)!={'version','owner_id','claim_sha256','outcome','child','child_binding_sha256','constructor_finished','launch_attempted','return_code','supervisor_sha256','native_lock_released','watchdog_joined'}:
            raise ValueError('Constructor terminal fields differ')
        if (type(terminal['version']) is not int or terminal['version']!=1 or terminal['owner_id']!=owner_id
                or terminal['claim_sha256']!=digest(claim) or terminal['constructor_finished'] is not True
                or terminal['native_lock_released'] is not True or terminal['watchdog_joined'] is not True):
            raise ValueError('Constructor terminal identity differs')
        child=terminal['child'];receipt=None
        if child is None:
            if '-child' in parts or terminal['child_binding_sha256'] is not None:raise ValueError('Lost constructor child binding')
        else:
            binding=parts.get('-child')
            if (not isinstance(child,dict) or set(child)!={'name','device','inode'}
                    or not isinstance(child['name'],str) or not re.fullmatch('gpt2-worker-[0-9a-f]{32}',child['name'])
                    or type(child['device']) is not int or child['device']<0 or type(child['inode']) is not int or child['inode']<1
                    or not isinstance(binding,dict) or set(binding)!={'version','owner_id','claim_sha256','child'}
                    or type(binding['version']) is not int or binding['version']!=1 or binding['owner_id']!=owner_id
                    or binding['claim_sha256']!=digest(claim) or binding['child']!=child or terminal['child_binding_sha256']!=digest(binding)
                    or child['name'] in covered or child['name'] not in children):
                raise ValueError('Constructor child coverage differs')
            metadata,receipt=children[child['name']]
            if metadata != child:raise ValueError('Constructor child directory changed')
            covered.add(child['name'])
        if terminal['outcome']=='registered_without_launch':
            if terminal['launch_attempted'] is not False or terminal['return_code'] is not None or terminal['supervisor_sha256'] is not None:
                raise ValueError('Never-launched constructor contradicts child exit')
            if receipt is not None:_never_launched_supervisor(receipt,execution)
        elif terminal['outcome']=='child_exited':
            if (terminal['launch_attempted'] is not True or child is None or type(terminal['return_code']) is not int
                    or not isinstance(receipt,dict) or receipt.get('child_exit_confirmed') is not True
                    or type(receipt.get('return_code')) is not int or receipt['return_code']!=terminal['return_code']
                    or receipt.get('source_revision')!=execution['source_revision'] or terminal['supervisor_sha256']!=digest(receipt)):
                raise ValueError('Constructor actual child exit differs')
        else:raise ValueError('Unknown constructor terminal outcome')
    if covered != set(children):raise ValueError('Native child has no constructor coverage')
