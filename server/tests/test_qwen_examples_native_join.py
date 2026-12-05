"""Durable native exit contract only; synthetic metadata is not native evidence."""
import copy
import pytest
from test_qwen_examples_constructor_contract import complete
from modellab.fine_tuning.qwen_contracts import digest
from modellab.fine_tuning.qwen_constructor import validate_ledger


def rechain(records,children):
    for i,role in enumerate(('prepare-train','prepare-heldout')):
        supervisor=children['qwen-worker-'+str(i+1)*32]['supervisor']
        records[role+'-terminal.json']['supervisor_sha256']=digest(supervisor)
        records['composite-terminal.json']['roles'][i]['terminal_sha256']=digest(records[role+'-terminal.json'])


def test_exit_zero_without_command_and_output_validation_cannot_complete():
    op,records,children=complete()
    for child in children.values():
        child['supervisor'].pop('commands_completed',None)
        child['supervisor'].pop('output_sha256',None)
    rechain(records,children)
    with pytest.raises(ValueError):validate_ledger(op,records,children)


def test_unrelated_profile_digest_cannot_be_rechained_as_success():
    op,records,children=complete()
    children['qwen-worker-'+'1'*32]['supervisor']['profile_revision']='f'*64
    rechain(records,children)
    with pytest.raises(ValueError):validate_ledger(op,records,children)


@pytest.mark.parametrize('key',['operation_revision','binding_revision','source_revision','runtime_revision','guard_revision','role'])
def test_even_rehashed_plan_cannot_change_its_operation_binding(key):
    op,records,children=complete();child=children['qwen-worker-'+'1'*32]
    child['plan'][key]='prepare-heldout' if key=='role' else 'f'*64
    records['prepare-train-launch.json']['plan_revision']=digest(child['plan'])
    child['supervisor']['plan_revision']=digest(child['plan']);rechain(records,children)
    with pytest.raises(ValueError):validate_ledger(op,records,children)


@pytest.mark.parametrize('filename',['profile.sb','startup.json','launch-plan.json'])
def test_raw_restart_requires_original_plan_profile_startup_bytes(tmp_path,filename):
    from test_qwen_examples_ledger_io import _complete_fixture
    from modellab.fine_tuning.qwen_ledger_io import read_ledger
    root,op=_complete_fixture(tmp_path);p=root/('qwen-worker-'+'1'*32)/filename
    p.chmod(0o600);p.write_bytes(p.read_bytes()+b' ');p.chmod(0o400)
    with pytest.raises(ValueError):read_ledger(root,op)
