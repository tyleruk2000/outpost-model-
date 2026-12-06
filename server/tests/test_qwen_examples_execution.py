"""Preparation acceptance intent/launch contracts, never native proof."""
import importlib
import pytest


def api():
    try:return importlib.import_module('modellab.fine_tuning.qwen_execution')
    except ModuleNotFoundError:pytest.fail('checked preparation execution missing')


def identity():
    return dict(source_revision='a'*64,runtime_revision='b'*64,guard_revision='c'*64,
                asset_revision='78c18f2779924e2f9427fd085d00022d91d7865a660777f35a047de7069cfd8f')


def test_acceptance_requires_explicit_root_opt_in(tmp_path):
    m=api()
    with pytest.raises(ValueError):m.issue_acceptance(tmp_path,identity(),root_opt_in=False)
    assert list(tmp_path.iterdir())==[]


def test_acceptance_is_fresh_scoped_intent_not_production_approval(tmp_path):
    m=api();a=m.issue_acceptance(tmp_path,identity(),root_opt_in=True)
    try:
        a.recheck();assert a.production_ready is False
        assert a.record['roles']==['prepare-train','prepare-heldout']
        assert a.record['device']=='cpu' and a.record['protocol']=='qwen-examples-v1'
        assert a.record['root']['inode']==a.path.stat().st_ino
        with pytest.raises(ValueError):m.checked_execution(a,None,None,None)
        a.record['device']='mps';assert a.record['device']=='cpu'
    finally:a.close()


def test_marker_mutation_and_replacement_refuse(tmp_path):
    m=api();a=m.issue_acceptance(tmp_path,identity(),root_opt_in=True)
    p=a.path/'acceptance.json';p.chmod(0o600);p.write_bytes(b'{}');p.chmod(0o400)
    try:
        with pytest.raises(ValueError):a.recheck()
    finally:a.close()


def test_root_identity_and_exact_revision_types(tmp_path):
    m=api()
    with pytest.raises(ValueError):m.issue_acceptance(tmp_path,{**identity(),'runtime_revision':True},root_opt_in=True)
    a=m.issue_acceptance(tmp_path,identity(),root_opt_in=True)
    old=a.path;old.rename(old.with_name(old.name+'-moved'));old.mkdir(mode=0o700)
    try:
        with pytest.raises((ValueError,OSError)):a.recheck()
    finally:a.close()


def test_source_closure_pins_custom_policy_child_and_checked_loader_only():
    m=api();paths=m.source_paths()
    assert {'runtime/qwen_examples/policy.json','server/modellab/fine_tuning/qwen_launch.py',
            'examples/standard_tools/qwen_examples/supervision.py',
            'examples/standard_tools/qwen_examples/entrypoint.py'}<=set(paths)
    # Review S5: lab-side modules are already imported, so hashing them binds
    # nothing.
    for name in ('server/modellab/fine_tuning/qwen_custody.py','server/modellab/fine_tuning/qwen_execution.py'):
        assert name not in paths
    # The training role runs the lesson's recipe unchanged, so the child reads
    # it and the identity pins it with the modules it imports.
    for name in ('recipe','maths','resources','targets'):
        assert f'examples/standard_tools/chat_tuning/{name}.py' in paths
    assert 'examples/standard_tools/qwen_examples/checkpoint.py' in paths


def test_uncertain_pin_close_never_retries_reused_descriptor(tmp_path,monkeypatch):
    import os
    m=api();p=tmp_path/'source.py';p.write_bytes(b'x')
    pins=m.Pins();pins.add(p,32);owned=pins.items[0][1];real_close=os.close;foreign=[]
    def uncertain(fd):
        real_close(fd)
        if fd==owned:
            foreign.append(os.open(p,os.O_RDONLY))
            raise OSError('close outcome unknown')
    with monkeypatch.context() as patch:
        patch.setattr(os,'close',uncertain)
        with pytest.raises(OSError):pins.close()
    try:
        assert foreign==[owned]
        with pytest.raises(RuntimeError):pins.close()
        assert os.read(foreign[0],1)==b'x'
    finally:real_close(foreign[0])


def test_checked_closure_names_the_supervisor_and_admission_hook():
    # Both former placeholders now exist; the closure is complete, but listing
    # it still grants nothing: checked_execution needs acceptance and assets.
    m=api();paths=m.source_paths()
    assert [p for p in paths if not (m.ROOT/p).is_file()]==[]
    for name in ('examples/standard_tools/qwen_examples/supervision.py','examples/standard_tools/qwen_examples/execution.py'):
        assert name in paths


def test_acceptance_data_root_cannot_be_replaced(tmp_path):
    m=api();a=m.issue_acceptance(tmp_path,identity(),root_opt_in=True)
    data=a.path/'data';data.rename(a.path/'previous');data.mkdir(mode=0o700)
    try:
        with pytest.raises(ValueError):a.recheck()
    finally:a.close()


def test_pins_hash_each_file_once_and_recheck_stamps(tmp_path, monkeypatch):
    """Review S6: every add re-hashed all earlier pins (quadratic)."""
    import hashlib
    m=api();pins=m.Pins();hashed=[];real=hashlib.sha256
    class Counting:
        def __init__(self,data=b''):hashed.append(len(data));self.inner=real(data)
        def hexdigest(self):return self.inner.hexdigest()
    monkeypatch.setattr(m.hashlib,'sha256',Counting)
    files=[]
    for i in range(20):
        p=tmp_path/f'{i}.py';p.write_bytes(b'x'*i);files.append(p);pins.add(p,64)
    assert len(hashed)==20
    pins.recheck();assert len(hashed)==20
    pins.recheck(full=True);assert len(hashed)==40
    # A write changes the stamp, so the cheap recheck still refuses it.
    files[5].chmod(0o600);files[5].write_bytes(b'y'*5)
    with pytest.raises(ValueError):pins.recheck()
    pins.close()
