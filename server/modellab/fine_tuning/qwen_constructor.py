"""Strict own-examples operation ledger contracts, not execution authority.

One ledger shape serves every kind in ``KINDS`` (preparation, training and the
held-back evaluation), each with its own roles. The composite terminal's
``preparation_revision`` field holds the operation's result revision for every
kind (the derived preparation, the saved training result or the comparison);
the name is kept so preparation records keep their exact earlier shape.

These pure validators consume records already read through checked held handles.
They do not scan disk, issue leases, grant permission, launch children or infer
volatile teardown from metadata. The future constructor owns those operations.
"""
import json
import re
from uuid import UUID
from .qwen_contracts import canonical, digest
from .qwen_launch import LaunchDescription

ROLES=('prepare-train','prepare-heldout')
KIND='qwen_examples_prepare'
# Every own-examples operation kind: its roles in launch order, the work folder
# under the data folder that the shared prior-job guard walks, and the scheduler
# ticket kind that holds the heavy lease. Preparation's entry is unchanged.
KINDS={
    KIND:dict(roles=ROLES,root='qwen-prepare-work',ticket='prepare'),
    'qwen_examples_train':dict(roles=('train',),root='qwen-train-work',ticket='train'),
    'qwen_examples_evaluate':dict(roles=('evaluate-base','evaluate-tuned'),root='qwen-evaluate-work',ticket='compare'),
}
MAX_RECORD_BYTES=8192
REQUEST_KEYS=frozenset(('version','kind','operation_id','reader_operation_id','job_id','examples_id',
    'examples_revision','permission_revision','effective_private','asset_revision','source_revision',
    'runtime_revision','guard_revision','expected_roles','inputs'))
REVISION_KEYS=('examples_revision','permission_revision','asset_revision','source_revision','runtime_revision','guard_revision')
EXECUTION_KEYS=('source_revision','runtime_revision','guard_revision')


def _require(condition):
    if not condition:raise ValueError('invalid_qwen_constructor_ledger')


def _hex(value,n=64):return type(value) is str and re.fullmatch('[0-9a-f]{'+str(n)+'}',value) is not None


def _uuid(value):
    if type(value) is not str:return False
    try:return str(UUID(value))==value
    except ValueError:return False


def _exact(value,keys):
    _require(type(value) is dict and set(value)==set(keys))
    try:_require(len(canonical(value))<=MAX_RECORD_BYTES)
    except (ValueError,TypeError,UnicodeError,RecursionError):raise ValueError('invalid_qwen_constructor_ledger') from None


def _same(a,b):return canonical(a)==canonical(b)


def spec(operation):
    """The kind entry for an operation record (validated by the caller)."""
    _require(type(operation) is dict and type(operation.get('kind')) is str and operation['kind'] in KINDS)
    return KINDS[operation['kind']]


def _copy(value):return json.loads(canonical(value))


def validate_request(value):
    """All operation input fields; generated generation/revision are forbidden."""
    _exact(value,REQUEST_KEYS)
    _require(type(value['version']) is int and value['version']==1 and value['kind'] in KINDS)
    roles=KINDS[value['kind']]['roles']
    _require(_uuid(value['operation_id']) and _uuid(value['reader_operation_id'])
             and value['operation_id']!=value['reader_operation_id'])
    _require(type(value['job_id']) is str and re.fullmatch('job_[0-9a-f]{32}',value['job_id'])
             and type(value['examples_id']) is str and re.fullmatch('examples_[0-9a-f]{32}',value['examples_id']))
    _require(type(value['effective_private']) is bool and all(_hex(value[k]) for k in REVISION_KEYS))
    _require(_same(value['expected_roles'],list(roles)))
    _exact(value['inputs'],roles)
    for record in value['inputs'].values():
        _exact(record,('input_sha256','input_receipt_sha256'))
        _require(all(_hex(v) for v in record.values()))
    return _copy(value)


def request_revision(value):
    return digest(validate_request(value))


def validate_operation(value):
    """Bind a derived request digest and the actual scheduler-issued generation.

    The caller must independently check that generation belongs to the live
    PendingCustody. This structural function cannot issue or substitute a ticket.
    """
    _exact(value,REQUEST_KEYS|{'request_revision','generation'})
    request={k:value[k] for k in REQUEST_KEYS}
    _require(_hex(value['generation'],32) and _hex(value['request_revision'])
             and value['request_revision']==request_revision(request))
    return _copy(value)


def _execution(op):return {k:op[k] for k in EXECUTION_KEYS}


def _claim(value,op):
    _exact(value,('version','kind','owner_id','operation_id','reader_operation_id','generation','operation_revision',
                  'execution','expected_roles','inputs'))
    _require(type(value['version']) is int and value['version']==1 and value['kind']==op['kind'] and _hex(value['owner_id'],32))
    for key in ('operation_id','reader_operation_id','generation','expected_roles','inputs'):
        _require(_same(value[key],op[key]))
    _require(value['operation_revision']==digest(op) and _same(value['execution'],_execution(op)))
    return value


def _child(value):
    _exact(value,('name','device','inode'))
    _require(type(value['name']) is str and re.fullmatch('qwen-worker-[0-9a-f]{32}',value['name'])
             and type(value['device']) is int and value['device']>=0
             and type(value['inode']) is int and value['inode']>0)


def _supervisor(value,op,role,popen_called):
    _exact(value,('version','kind','role','operation_revision','execution','launch_attempted','popen_called',
                  'child_exit_confirmed','return_code','profile_revision','plan_revision','commands_completed','output_sha256'))
    _require(type(value['version']) is int and value['version']==1 and value['kind']==op['kind']
             and value['role']==role and value['operation_revision']==digest(op)
             and _same(value['execution'],_execution(op)) and value['launch_attempted'] is True
             and value['popen_called'] is popen_called
             and _hex(value['profile_revision']) and _hex(value['plan_revision'])
             and type(value['commands_completed']) is bool
             and (value['output_sha256'] is None or _hex(value['output_sha256'])))
    if popen_called:
        _require(value['child_exit_confirmed'] is True and type(value['return_code']) is int)
    else:
        # Durable marker, Popen never called: no child, no exit, no output.
        _require(value['child_exit_confirmed'] is False and value['return_code'] is None
                 and value['commands_completed'] is False and value['output_sha256'] is None)


def _role(records,children,op,cl,role,ordinal,summary):
    expected={f'{role}-{suffix}.json' for suffix in ('intent','binding','launch','terminal')}
    present=set(records)&expected
    _exact(summary,('role','outcome','terminal_sha256'))
    _require(summary['role']==role)
    if summary['outcome']=='never_attempted':
        _require(summary['terminal_sha256'] is None and not present)
        return set(),None,False
    _require(summary['outcome']=='settled' and _hex(summary['terminal_sha256']))
    _require(present in (expected,expected-{f'{role}-launch.json'}))
    intent=records[f'{role}-intent.json'];binding=records[f'{role}-binding.json'];terminal=records[f'{role}-terminal.json']
    _exact(intent,('version','owner_id','claim_sha256','role','ordinal','child_id'))
    _require(type(intent['version']) is int and intent['version']==1 and intent['owner_id']==cl['owner_id']
             and intent['claim_sha256']==digest(cl) and intent['role']==role
             and type(intent['ordinal']) is int and intent['ordinal']==ordinal and _hex(intent['child_id'],32))
    _exact(binding,('version','owner_id','claim_sha256','intent_sha256','role','child'))
    _require(type(binding['version']) is int and binding['version']==1 and binding['owner_id']==cl['owner_id']
             and binding['claim_sha256']==digest(cl) and binding['intent_sha256']==digest(intent) and binding['role']==role)
    child=binding['child'];_child(child)
    _require(child['name']=='qwen-worker-'+intent['child_id'] and child['name'] in children)
    observed=children[child['name']];_exact(observed,('identity','supervisor','plan'))
    _require(_same(observed['identity'],child))
    plan=observed['plan']
    if plan is not None:
        LaunchDescription.from_record(plan)
        job=next(item for item in plan['inherited'] if item['role']=='job')
        _require(job['device']==child['device'] and job['inode']==child['inode'])
        _require(plan['operation_revision']==digest(op) and plan['binding_revision']==digest(binding)
                 and plan['role']==role and all(plan[k]==op[k] for k in EXECUTION_KEYS))
    _exact(terminal,('version','owner_id','claim_sha256','intent_sha256','binding_sha256','role','outcome',
                     'constructor_finished','launch_attempted','return_code','supervisor_sha256','native_lock_released',
                     'watchdog_joined','work_descriptors_closed','ledger_handles_pending'))
    _require(type(terminal['version']) is int and terminal['version']==1 and terminal['owner_id']==cl['owner_id']
             and terminal['claim_sha256']==digest(cl) and terminal['intent_sha256']==digest(intent)
             and terminal['binding_sha256']==digest(binding) and terminal['role']==role
             and digest(terminal)==summary['terminal_sha256'])
    for key in ('constructor_finished','native_lock_released','watchdog_joined','work_descriptors_closed','ledger_handles_pending'):
        _require(terminal[key] is True)
    if terminal['outcome']=='registered_without_launch':
        _require(f'{role}-launch.json' not in present and terminal['launch_attempted'] is False
                 and terminal['return_code'] is None and terminal['supervisor_sha256'] is None
                 and observed['supervisor'] is None)
        return present,child['name'],False
    _require(terminal['outcome'] in ('child_exited','marked_without_popen') and f'{role}-launch.json' in present
             and terminal['launch_attempted'] is True)
    popen_called=terminal['outcome']=='child_exited'
    _require(type(terminal['return_code']) is int if popen_called else terminal['return_code'] is None)
    launch=records[f'{role}-launch.json']
    _exact(launch,('version','owner_id','claim_sha256','binding_sha256','role','launch_attempted','plan_revision','profile_revision',
                   'weights_verified'))
    _require(type(launch['version']) is int and launch['version']==1 and launch['owner_id']==cl['owner_id']
             and launch['claim_sha256']==digest(cl) and launch['binding_sha256']==digest(binding)
             and launch['role']==role and launch['launch_attempted'] is True
             and plan is not None and launch['plan_revision']==digest(plan)
             and launch['profile_revision']==plan['profile_revision'])
    # The marker and the plan agree on whether the weights were verified, and a
    # plan whose job reads the weights was never launched without that check.
    _require(type(launch['weights_verified']) is bool and type(plan.get('weights_verified')) is bool
             and type(plan.get('reads_weights')) is bool and launch['weights_verified'] is plan['weights_verified']
             and (plan['weights_verified'] or not plan['reads_weights']))

    _supervisor(observed['supervisor'],op,role,popen_called)
    _require(terminal['supervisor_sha256']==digest(observed['supervisor'])
             and terminal['return_code']==observed['supervisor']['return_code']
             and observed['supervisor']['plan_revision']==launch['plan_revision']
             and observed['supervisor']['profile_revision']==launch['profile_revision'])
    return present,child['name'],(popen_called and terminal['return_code']==0
        and observed['supervisor']['commands_completed'] is True
        and observed['supervisor']['output_sha256'] is not None)


def _registration_failure(value,op):
    _exact(value,('version','kind','owner_id','operation_id','reader_operation_id','generation','operation_revision','outcome',
                  'constructors_started','children_created','launch_attempted','registration_closed','constructor_finished',
                  'work_handles_closed','reader_scope_closed'))
    _require(type(value['version']) is int and value['version']==1 and value['kind']==op['kind'] and _hex(value['owner_id'],32)
             and value['operation_revision']==digest(op) and value['outcome']=='registered_before_claim_without_launch')
    for key in ('operation_id','reader_operation_id','generation'):_require(value[key]==op[key])
    for key in ('constructors_started','children_created'):_require(type(value[key]) is int and value[key]==0)
    _require(value['launch_attempted'] is False)
    for key in ('registration_closed','constructor_finished','work_handles_closed','reader_scope_closed'):_require(value[key] is True)


def validate_ledger(operation,records,children):
    """Validate complete bounded durable coverage; never infer it from absence.

    A successful return is only a structural custody result. Runtime settlement
    also needs exact held-record/child identities, actual lock/process checks and
    live registered owner closure; future reads still require current permission.
    """
    op=validate_operation(operation);roles=spec(op)['roles']
    _require(type(records) is dict and 1<=len(records)<=2+4*len(roles) and all(type(k) is str for k in records)
             and type(children) is dict and len(children)<=len(roles))
    if set(records)=={'registration-failure.json'}:
        _require(not children);_registration_failure(records['registration-failure.json'],op)
        return dict(outcome='failed',preparation_revision=None,roles_settled=0)
    _require('composite.json' in records and 'composite-terminal.json' in records)
    cl=_claim(records['composite.json'],op);terminal=records['composite-terminal.json']
    _exact(terminal,('version','owner_id','claim_sha256','operation_revision','generation','reader_operation_id','roles','outcome',
                     'preparation_revision','registration_closed','all_constructors_finished','all_children_settled',
                     'work_handles_closed','reader_scope_closed','ledger_handles_pending'))
    _require(type(terminal['version']) is int and terminal['version']==1 and terminal['owner_id']==cl['owner_id']
             and terminal['claim_sha256']==digest(cl) and terminal['operation_revision']==digest(op)
             and terminal['generation']==op['generation'] and terminal['reader_operation_id']==op['reader_operation_id'])
    for key in ('registration_closed','all_constructors_finished','all_children_settled','work_handles_closed','reader_scope_closed','ledger_handles_pending'):
        _require(terminal[key] is True)
    _require(terminal['outcome'] in ('completed','failed','stopped') and type(terminal['roles']) is list and len(terminal['roles'])==len(roles))
    _require(_hex(terminal['preparation_revision']) if terminal['outcome']=='completed' else terminal['preparation_revision'] is None)
    used={'composite.json','composite-terminal.json'};covered=set();successful=[];unattempted=False
    for ordinal,role in enumerate(roles):
        names,child,success=_role(records,children,op,cl,role,ordinal,terminal['roles'][ordinal])
        if child is None:unattempted=True
        else:
            _require(not unattempted and child not in covered
                     and (ordinal==0 or successful[0]));covered.add(child)
        used|=names;successful.append(success)
    _require(used==set(records) and covered==set(children))
    if terminal['outcome']=='completed':_require(all(successful))
    return dict(outcome=terminal['outcome'],preparation_revision=terminal['preparation_revision'],roles_settled=len(covered))


def input_bindings(examples,operation_id):
    """Derive split-only file bindings from the live Task1 owned reader.

    This returns text-free digests, never row payloads or filesystem authority.
    The reader scope stays alive; a historical import receipt cannot substitute.
    """
    from .qwen_data import OwnedExamples
    from .qwen_preparation import partition_inputs
    _require(type(examples) is OwnedExamples and _uuid(operation_id))
    examples.recheck();info=examples.info
    groups=partition_inputs(examples.document.rows)
    result={}
    for role,group in zip(ROLES,('train','heldout')):
        rows=groups[group];raw=canonical(rows)
        receipt=dict(version=1,operation_id=operation_id,group=group,
            examples_revision=info.revision,permission_revision=info.permission_revision,
            effective_private=info.effective_private,input_sha256=digest(rows),input_bytes=len(raw),
            rows=[dict(id=row['id'],split=row['split'],source_sha256=digest(row)) for row in rows])
        result[role]=dict(input_sha256=digest(rows),input_receipt_sha256=digest(receipt))
    examples.recheck();return result


class OperationBinding:
    """Concrete heavy preparation lease plus retained non-heavy examples scope.

    This checks the actual existing scheduler objects, current private permission
    and partition identities. It is not runtime/source approval and does not
    register/construct a native owner. Component3b's durable constructor must use
    this binding before every claim/launch/publication and keep both scopes alive.
    """
    def __init__(self,lease,examples,operation,inputs=None):
        from modellab.training.auxiliary import AuxiliaryLease
        from modellab.training.custody import PendingCustody
        from modellab.training.worker import TrainingWorker
        from .qwen_data import OwnedExamples,_Scope
        _require(type(lease) is AuxiliaryLease and type(lease.worker) is TrainingWorker
                 and type(lease.custody) is PendingCustody and type(examples) is OwnedExamples
                 and type(examples.access.scope) is _Scope)
        self.lease=lease;self.ticket=lease.custody;self.examples=examples
        self.reader_scope=examples.access.scope;self.worker=lease.worker
        self._operation=validate_operation(operation)
        # Preparation derives its inputs from the examples themselves. Training
        # and evaluation inputs come from a saved preparation (and a saved
        # adapter), so their service supplies the callable that re-derives them
        # from the held files; it is compared with the operation at every check.
        if self._operation['kind']==KIND:_require(inputs is None)
        else:_require(callable(inputs))
        self._inputs=inputs
        self.operation_revision=digest(self._operation)
        self.recheck()

    @property
    def operation(self):return _copy(self._operation)

    def recheck(self):
        from pathlib import Path
        op=validate_operation(self._operation);lease=self.lease;ticket=self.ticket;scope=self.reader_scope
        _require(digest(op)==self.operation_revision and lease.worker is self.worker and lease.custody is ticket
                 and ticket.worker is self.worker and lease.heavy is True
                 and ticket.matches_lease(lease) and ticket.kind==spec(op)['ticket']
                 and ticket.operation_id==op['operation_id']==lease.operation_id
                 and ticket.job_id==op['job_id'] and ticket.request_digest==op['request_revision']
                 and ticket.generation==op['generation'])
        lease.assert_active()
        _require(self.examples.access.scope is scope and scope.worker is self.worker
                 and scope.lease.worker is self.worker and scope.operation_id==op['reader_operation_id']
                 and scope.lease.operation_id==op['reader_operation_id'] and scope.lease.heavy is False
                 and Path(scope.data_dir)==Path(self.worker.data_dir))
        scope();self.examples.recheck();info=self.examples.info
        _require(info.examples_id==op['examples_id'] and info.revision==op['examples_revision']
                 and info.permission_revision==op['permission_revision'] and info.effective_private==op['effective_private']
                 and _same(input_bindings(self.examples,op['operation_id']) if self._inputs is None
                           else self._inputs(),op['inputs']))
        self.examples.recheck();scope()
        # The explicit scope callback can revoke permission. End with the real
        # reader's permission-pin verification, then only callback-free lease
        # assertion; no external callback may run after that final verification.
        self.examples.recheck();lease.assert_active()
