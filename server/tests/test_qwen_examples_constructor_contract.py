"""Pure durable-ledger validation: no scheduler, processes or native imports."""
import copy
import importlib
import pytest
from modellab.fine_tuning.qwen_contracts import digest


def api():
    try:return importlib.import_module('modellab.fine_tuning.qwen_constructor')
    except ModuleNotFoundError:pytest.fail('custom constructor ledger contract missing')


D='a'*64
OWNER='b'*32
GEN='c'*32
ROLES=['prepare-train','prepare-heldout']


def request():
    return dict(version=1,kind='qwen_examples_prepare',operation_id='12345678-1234-4234-8234-123456789abc',
        reader_operation_id='12345678-1234-4234-8234-123456789abd',job_id='job_'+'d'*32,
        examples_id='examples_'+'e'*32,effective_private=True,
        **{k:D for k in ('examples_revision','permission_revision','asset_revision','source_revision','runtime_revision','guard_revision')},
        expected_roles=ROLES[:],inputs={role:dict(input_sha256=D,input_receipt_sha256=D) for role in ROLES})


def operation():
    req=request();return {**req,'request_revision':digest(req),'generation':GEN}


def execution(op):return {k:op[k] for k in ('source_revision','runtime_revision','guard_revision')}


def claim(op):
    return dict(version=1,kind='qwen_examples_prepare',owner_id=OWNER,
                operation_id=op['operation_id'],reader_operation_id=op['reader_operation_id'],
                generation=GEN,operation_revision=digest(op),execution=execution(op),
                expected_roles=ROLES[:],inputs=copy.deepcopy(op['inputs']))


def terminal(op,cl,roles,outcome='failed'):
    return dict(version=1,owner_id=OWNER,claim_sha256=digest(cl),operation_revision=digest(op),generation=GEN,
                reader_operation_id=op['reader_operation_id'],roles=roles,outcome=outcome,
                preparation_revision=D if outcome=='completed' else None,registration_closed=True,
                all_constructors_finished=True,all_children_settled=True,work_handles_closed=True,
                reader_scope_closed=True,ledger_handles_pending=True)


def never_attempted():return [dict(role=r,outcome='never_attempted',terminal_sha256=None) for r in ROLES]


def failed_before_child():
    op=operation();cl=claim(op)
    return op,{'composite.json':cl,'composite-terminal.json':terminal(op,cl,never_attempted())},{}


def launch_plan(op,binding,role):
    plan=dict(version=1,protocol='qwen-examples-v1',role=role,device='cpu',
        operation_revision=digest(op),binding_revision=digest(binding),**execution(op),profile_revision=D,
        acceptance_session='a'*32,interpreter_sha256=D,startup_sha256=D,argv_revision=D,environment_revision=D,
        deadline_ns=123456789,request_bytes=8192,reply_bytes=262144,reads_weights=False,weights_verified=False,
        inherited=[dict(role=name,fd=i,device=1,inode=i+1,mode=mode)
            for i,(name,mode) in enumerate([('startup',0o100400),('job',0o40700),('input',0o40700),
              ('output',0o40700),('model',0o40700),('native_lock',0o100600)],3)])
    job=next(item for item in plan['inherited'] if item['role']=='job')
    job.update(device=binding['child']['device'],inode=binding['child']['inode'])
    return plan


def complete_one(op,cl,role,ordinal):
    child_id=str(ordinal+1)*32
    intent=dict(version=1,owner_id=OWNER,claim_sha256=digest(cl),role=role,ordinal=ordinal,child_id=child_id)
    child=dict(name='qwen-worker-'+child_id,device=1,inode=100+ordinal)
    binding=dict(version=1,owner_id=OWNER,claim_sha256=digest(cl),intent_sha256=digest(intent),role=role,child=child)
    plan=launch_plan(op,binding,role)
    launch=dict(version=1,owner_id=OWNER,claim_sha256=digest(cl),binding_sha256=digest(binding),role=role,launch_attempted=True,plan_revision=digest(plan),profile_revision=D,weights_verified=False)

    supervisor=dict(version=1,kind='qwen_examples_prepare',role=role,operation_revision=digest(op),execution=execution(op),
                    launch_attempted=True,popen_called=True,child_exit_confirmed=True,return_code=0,profile_revision=D,plan_revision=digest(plan),commands_completed=True,output_sha256=D)
    ended=dict(version=1,owner_id=OWNER,claim_sha256=digest(cl),intent_sha256=digest(intent),binding_sha256=digest(binding),
               role=role,outcome='child_exited',constructor_finished=True,launch_attempted=True,return_code=0,
               supervisor_sha256=digest(supervisor),native_lock_released=True,watchdog_joined=True,
               work_descriptors_closed=True,ledger_handles_pending=True)
    records={f'{role}-{name}.json':value for name,value in [('intent',intent),('binding',binding),('launch',launch),('terminal',ended)]}
    return records,child,supervisor


def complete():
    op=operation();cl=claim(op);records={'composite.json':cl};children={};roles=[]
    for ordinal,role in enumerate(ROLES):
        added,child,supervisor=complete_one(op,cl,role,ordinal);records.update(added)
        children[child['name']]=dict(identity=child,supervisor=supervisor,plan=launch_plan(op,added[f'{role}-binding.json'],role))
        roles.append(dict(role=role,outcome='settled',terminal_sha256=digest(added[f'{role}-terminal.json'])))
    records['composite-terminal.json']=terminal(op,cl,roles,'completed')
    return op,records,children


def test_request_generation_distinction_binds_all_request_fields():
    m=api();op=operation();assert m.validate_operation(op)==op
    for key in request():
        bad=copy.deepcopy(op)
        if key=='effective_private':bad[key]=False
        elif key=='version':bad[key]=True
        elif key=='inputs':bad[key]['prepare-train']['input_sha256']='f'*64
        elif key=='expected_roles':bad[key].reverse()
        else:bad[key]='changed'
        with pytest.raises(ValueError):m.validate_operation(bad)
    with pytest.raises(ValueError):m.validate_operation({**op,'generation':True})


def test_complete_ledger_requires_all_children_and_exact_preparation_revision():
    m=api();op,records,children=complete()
    result=m.validate_ledger(op,records,children)
    assert result==dict(outcome='completed',preparation_revision=D,roles_settled=2)
    for mutate in (lambda r,c:r['composite-terminal.json'].update(preparation_revision=None),
                   lambda r,c:r['composite-terminal.json'].update(registration_closed=False),
                   lambda r,c:r.pop('prepare-heldout-terminal.json'),
                   lambda r,c:c.pop(next(iter(c))),
                   lambda r,c:c.update(extra=next(iter(c.values())))):
        r=copy.deepcopy(records);c=copy.deepcopy(children);mutate(r,c)
        with pytest.raises(ValueError):m.validate_ledger(op,r,c)


def test_generation_execution_and_child_inode_substitution_refused():
    m=api();op,records,children=complete()
    for change in ({'generation':'f'*32},{'source_revision':'f'*64}):
        bad={**op,**change}
        with pytest.raises(ValueError):m.validate_ledger(bad,records,children)
    bad=copy.deepcopy(children);bad[next(iter(bad))]['identity']['inode']+=1
    with pytest.raises(ValueError):m.validate_ledger(op,records,bad)


def test_no_first_child_requires_sealed_terminal_not_absence():
    m=api();op,records,children=failed_before_child()
    assert m.validate_ledger(op,records,children)['roles_settled']==0
    with pytest.raises(ValueError):m.validate_ledger(op,{'composite.json':records['composite.json']},{})
    bad=copy.deepcopy(records);bad['composite-terminal.json']['outcome']='completed';bad['composite-terminal.json']['preparation_revision']=D
    with pytest.raises(ValueError):m.validate_ledger(op,bad,{})


def test_intent_without_binding_is_conservatively_unsettled():
    m=api();op,records,children=failed_before_child()
    added,_,_=complete_one(op,records['composite.json'],ROLES[0],0)
    records['prepare-train-intent.json']=added['prepare-train-intent.json']
    with pytest.raises(ValueError):m.validate_ledger(op,records,children)


def test_launched_child_cannot_be_declared_never_launched():
    m=api();op,records,children=complete();bad=copy.deepcopy(records)
    end=bad['prepare-train-terminal.json'];end.update(outcome='registered_without_launch',launch_attempted=False,return_code=None,supervisor_sha256=None)
    bad['composite-terminal.json']['roles'][0]['terminal_sha256']=digest(end)
    with pytest.raises(ValueError):m.validate_ledger(op,bad,children)


def test_first_settled_second_never_attempted_is_failed_not_complete():
    m=api();op,records,children=complete()
    for key in list(records):
        if key.startswith('prepare-heldout-'):del records[key]
    del children['qwen-worker-'+'2'*32]
    records['composite-terminal.json']['roles'][1]=never_attempted()[1]
    records['composite-terminal.json'].update(outcome='stopped',preparation_revision=None)
    assert m.validate_ledger(op,records,children)==dict(outcome='stopped',preparation_revision=None,roles_settled=1)


def test_registration_failure_requires_exact_operation_and_no_child_records():
    m=api();op=operation()
    failure=dict(version=1,kind='qwen_examples_prepare',owner_id=OWNER,operation_id=op['operation_id'],
                 reader_operation_id=op['reader_operation_id'],generation=GEN,operation_revision=digest(op),
                 outcome='registered_before_claim_without_launch',constructors_started=0,children_created=0,
                 launch_attempted=False,registration_closed=True,constructor_finished=True,
                 work_handles_closed=True,reader_scope_closed=True)
    assert m.validate_ledger(op,{'registration-failure.json':failure},{})['roles_settled']==0
    for change in ({'constructors_started':False},{'generation':'d'*32},{'launch_attempted':True}):
        with pytest.raises(ValueError):m.validate_ledger(op,{'registration-failure.json':{**failure,**change}},{})
    with pytest.raises(ValueError):m.validate_ledger(op,{'registration-failure.json':failure,'composite.json':claim(op)},{})


def test_second_child_cannot_follow_failed_first_child():
    m=api();op,records,children=complete()
    supervisor=children['qwen-worker-'+'1'*32]['supervisor'];supervisor['return_code']=7
    ended=records['prepare-train-terminal.json'];ended['return_code']=7;ended['supervisor_sha256']=digest(supervisor)
    records['composite-terminal.json']['roles'][0]['terminal_sha256']=digest(ended)
    records['composite-terminal.json'].update(outcome='failed',preparation_revision=None)
    with pytest.raises(ValueError):m.validate_ledger(op,records,children)


def marked_without_popen():
    """First role: durable launch marker, Popen never called; second never attempted."""
    op,records,children=complete()
    for key in list(records):
        if key.startswith('prepare-heldout-'):del records[key]
    del children['qwen-worker-'+'2'*32]
    name='qwen-worker-'+'1'*32
    supervisor=children[name]['supervisor']
    supervisor.update(popen_called=False,child_exit_confirmed=False,return_code=None,commands_completed=False,output_sha256=None)
    ended=records['prepare-train-terminal.json']
    ended.update(outcome='marked_without_popen',return_code=None,supervisor_sha256=digest(supervisor))
    records['composite-terminal.json']['roles']=[dict(role=ROLES[0],outcome='settled',terminal_sha256=digest(ended)),never_attempted()[1]]
    records['composite-terminal.json'].update(outcome='failed',preparation_revision=None)
    return op,records,children


def _resign(records,children):
    name='qwen-worker-'+'1'*32
    ended=records['prepare-train-terminal.json']
    if children.get(name) and children[name]['supervisor'] is not None:
        ended['supervisor_sha256']=digest(children[name]['supervisor'])
    records['composite-terminal.json']['roles'][0]['terminal_sha256']=digest(ended)


def test_marked_without_popen_settles_only_with_its_launch_marker():
    m=api();op,records,children=marked_without_popen()
    assert m.validate_ledger(op,records,children)==dict(outcome='failed',preparation_revision=None,roles_settled=1)
    name='qwen-worker-'+'1'*32
    for mutate in (lambda r,c:r.pop('prepare-train-launch.json'),
                   lambda r,c:r['prepare-train-terminal.json'].update(return_code=0),
                   lambda r,c:r['prepare-train-terminal.json'].update(launch_attempted=False),
                   lambda r,c:c[name]['supervisor'].update(popen_called=True),
                   lambda r,c:c[name]['supervisor'].update(return_code=0),
                   lambda r,c:c[name]['supervisor'].update(child_exit_confirmed=True),
                   lambda r,c:c[name]['supervisor'].update(commands_completed=True),
                   lambda r,c:c[name]['supervisor'].update(launch_attempted=False),
                   lambda r,c:c[name].update(supervisor=None),
                   lambda r,c:c[name].update(plan=None),
                   lambda r,c:r['composite-terminal.json'].update(outcome='completed',preparation_revision=D)):
        r=copy.deepcopy(records);c=copy.deepcopy(children);mutate(r,c);_resign(r,c)
        with pytest.raises(ValueError):m.validate_ledger(op,r,c)


def test_exited_child_receipt_must_say_popen_was_called():
    m=api();op,records,children=complete()
    children['qwen-worker-'+'1'*32]['supervisor']['popen_called']=False
    _resign(records,children)
    with pytest.raises(ValueError):m.validate_ledger(op,records,children)


def _rebind_plan(records,children,**changes):
    """Change the first role's plan and re-point every record at its new digest,
    so only the weights fields can make the ledger refuse."""
    name='qwen-worker-'+'1'*32
    plan=children[name]['plan'];plan.update(changes)
    records['prepare-train-launch.json']['plan_revision']=digest(plan)
    children[name]['supervisor']['plan_revision']=digest(plan)
    _resign(records,children)


@pytest.mark.parametrize('plan,marker,accepted',[
    (dict(reads_weights=False,weights_verified=False),False,True),
    (dict(reads_weights=False,weights_verified=True),True,True),
    (dict(reads_weights=True,weights_verified=True),True,True),
    (dict(reads_weights=True,weights_verified=False),False,False),
    (dict(reads_weights=False,weights_verified=True),False,False),
    (dict(reads_weights=False,weights_verified=False),True,False),
    (dict(reads_weights=None,weights_verified=False),False,False)])
def test_marker_and_plan_must_agree_on_verified_weights(plan,marker,accepted):
    m=api();op,records,children=complete()
    records['prepare-train-launch.json']['weights_verified']=marker
    _rebind_plan(records,children,**plan)
    if accepted:
        assert m.validate_ledger(op,records,children)['outcome']=='completed'
    else:
        with pytest.raises(ValueError):m.validate_ledger(op,records,children)


def test_marker_without_weights_field_is_refused():
    m=api();op,records,children=complete()
    records['prepare-train-launch.json'].pop('weights_verified')
    with pytest.raises(ValueError):m.validate_ledger(op,records,children)
