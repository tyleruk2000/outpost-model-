"""The optional runtime's launch description, which re-exports the server's qwen_launch."""
import importlib
from pathlib import Path
import sys
import pytest

# qwen_examples.execution imports modellab.fine_tuning.qwen_launch, so this runs in the
# server suite with the optional examples package on the path, as
# test_qwen_examples_preparation.py does.
OPTIONAL = Path(__file__).resolve().parents[2] / 'examples' / 'standard_tools'
if str(OPTIONAL) not in sys.path:
    sys.path.insert(0, str(OPTIONAL))


def api():
    try:return importlib.import_module('qwen_examples.execution')
    except ModuleNotFoundError:pytest.fail('custom launch description missing')


def record():
    return dict(version=1,protocol='qwen-examples-v1',role='prepare-train',device='cpu',
        operation_revision='a'*64,binding_revision='b'*64,source_revision='c'*64,
        runtime_revision='d'*64,guard_revision='e'*64,profile_revision='f'*64,
        acceptance_session='a'*32,interpreter_sha256='b'*64,startup_sha256='c'*64,
        argv_revision='d'*64,environment_revision='e'*64,deadline_ns=123456789,request_bytes=8192,reply_bytes=262144,
        reads_weights=False,weights_verified=True,
        inherited=[dict(role=role,fd=i,device=1,inode=i+1,mode=mode)
            for i,(role,mode) in enumerate([('startup',0o100400),('job',0o40700),('input',0o40700),
              ('output',0o40700),('model',0o40700),('native_lock',0o100600)],3)])


def test_launch_contract_is_opaque_and_exact():
    m=api();r=record();p=m.LaunchDescription.from_record(r)
    assert p.revision==m.digest(r) and p.record==r
    r['role']='prepare-heldout';assert p.record['role']=='prepare-train'
    assert 'path' not in str(p.record)


@pytest.mark.parametrize('change',[dict(role='train'),dict(device='mps'),dict(request_bytes=262144),
    dict(version=True),dict(deadline_ns=True),dict(extra='private text'),
    dict(reads_weights=None),dict(weights_verified=1),dict(reads_weights=True,weights_verified=False)])
def test_launch_contract_rejects_wrong_role_bounds_types_or_payload(change):
    with pytest.raises(ValueError):api().LaunchDescription.from_record({**record(),**change})


def test_fd_allowlist_identity_and_exact_plan_join():
    m=api();r=record();r['inherited'][1]['fd']=r['inherited'][0]['fd']
    with pytest.raises(ValueError):m.LaunchDescription.from_record(r)
    p=m.LaunchDescription.from_record(record())
    with pytest.raises(ValueError):p.match('0'*64,p.record['profile_revision'],True)
    with pytest.raises(ValueError):p.match(p.revision,'0'*64,True)
    with pytest.raises(ValueError):p.match(p.revision,p.record['profile_revision'],False)
    with pytest.raises(ValueError):p.match(p.revision,p.record['profile_revision'],1)
    p.match(p.revision,p.record['profile_revision'],True)


def test_plan_that_reads_weights_needs_a_verified_execution():
    m=api()
    m.LaunchDescription.from_record({**record(),'reads_weights':True,'weights_verified':True})
    m.LaunchDescription.from_record({**record(),'reads_weights':False,'weights_verified':False})
    for missing in ('reads_weights','weights_verified'):
        value=record();value.pop(missing)
        with pytest.raises(ValueError):m.LaunchDescription.from_record(value)



def test_launch_description_cannot_bypass_validation_with_raw_bytes():
    with pytest.raises(TypeError):api().LaunchDescription(b'{}')
