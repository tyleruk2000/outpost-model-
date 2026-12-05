import pytest
from test_qwen_examples_constructor_contract import complete
from test_qwen_examples_native_join import rechain
from modellab.fine_tuning.qwen_contracts import digest
from modellab.fine_tuning.qwen_constructor import validate_ledger


def test_rehashed_plan_job_identity_must_match_bound_child():
    op,records,children=complete()
    child=children['qwen-worker-'+'1'*32]
    job=next(x for x in child['plan']['inherited'] if x['role']=='job')
    job['device']=child['identity']['device']+1
    job['inode']=child['identity']['inode']+1
    revision=digest(child['plan'])
    records['prepare-train-launch.json']['plan_revision']=revision
    child['supervisor']['plan_revision']=revision
    rechain(records,children)
    with pytest.raises(ValueError):validate_ledger(op,records,children)


@pytest.mark.parametrize('field,value', [('commands_completed',False),('commands_completed',1),('output_sha256',None),('output_sha256','x')])
def test_no_success_without_strict_command_and_output_evidence(field,value):
    op,records,children=complete()
    children['qwen-worker-'+'1'*32]['supervisor'][field]=value
    rechain(records,children)
    with pytest.raises(ValueError):validate_ledger(op,records,children)


def test_rehashed_startup_identity_must_match_pinned_file(tmp_path):
    import json
    from test_qwen_examples_ledger_io import _complete_fixture
    from modellab.fine_tuning.qwen_contracts import canonical
    from modellab.fine_tuning.qwen_ledger_io import read_ledger
    root,op=_complete_fixture(tmp_path)
    child=root/('qwen-worker-'+'1'*32)
    def read(p):return json.loads(p.read_bytes())
    def write(p,v):p.chmod(0o600);p.write_bytes(canonical(v));p.chmod(0o400)
    plan=read(child/'launch-plan.json')
    startup=next(x for x in plan['inherited'] if x['role']=='startup')
    node=(child/'startup.json').stat()
    startup.update(device=node.st_dev,inode=node.st_ino+1)
    write(child/'launch-plan.json',plan)
    launch=read(root/'prepare-train-launch.json');launch['plan_revision']=digest(plan)
    write(root/'prepare-train-launch.json',launch)
    supervisor=read(child/'supervisor.json');supervisor['plan_revision']=digest(plan)
    write(child/'supervisor.json',supervisor)
    terminal=read(root/'prepare-train-terminal.json');terminal['supervisor_sha256']=digest(supervisor)
    write(root/'prepare-train-terminal.json',terminal)
    composite=read(root/'composite-terminal.json');composite['roles'][0]['terminal_sha256']=digest(terminal)
    write(root/'composite-terminal.json',composite)
    with pytest.raises(ValueError):read_ledger(root,op)


@pytest.mark.parametrize('role',['input','output','model'])
def test_persisted_plan_directory_identity_matches_actual_role_directory(tmp_path,role):
    from test_qwen_examples_ledger_io import _complete_fixture
    from modellab.fine_tuning.qwen_ledger_io import read_ledger
    root,op=_complete_fixture(tmp_path);directory=root/('qwen-worker-'+'1'*32)/role
    if directory.exists():directory.rename(tmp_path/('moved-'+role))
    directory.mkdir(mode=0o700)
    with pytest.raises(ValueError):read_ledger(root,op)
