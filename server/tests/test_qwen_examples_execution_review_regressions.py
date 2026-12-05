import pytest
from test_qwen_examples_execution import identity
from modellab.fine_tuning import qwen_execution as e


def test_acceptance_path_rebinding_cannot_move_isolated_context(tmp_path):
    a=e.issue_acceptance(tmp_path,identity(),root_opt_in=True)
    try:
        other=tmp_path/'other';other.mkdir(mode=0o700);(other/'data').mkdir(mode=0o700)
        a.path=other
        with pytest.raises((ValueError,RuntimeError,AttributeError)):a.recheck()
    finally:a.close()


def test_typed_nonoriginal_asset_refused_before_source_admission(tmp_path,monkeypatch):
    # Negative metadata fixture only: no executable approval or native process.
    from modellab.events import EventBus
    from modellab.training.runs import RunStore
    from modellab.training.worker import TrainingWorker
    from modellab.fine_tuning.qwen_data import ExamplesService
    from modellab.tuning.chat_assets import AssetReceipt
    from modellab.downloads.safefs import Folder,CompletedFile
    from test_qwen_examples_custody import bound
    from pathlib import Path
    install=tmp_path/'installation';python=install/'examples/standard_tools/.venv/bin/python'
    python.parent.mkdir(parents=True);python.write_bytes(b'not executable')
    monkeypatch.setattr(e,'ROOT',install)
    a=e.issue_acceptance(tmp_path,dict(source_revision='a'*64,runtime_revision='a'*64,guard_revision='a'*64,asset_revision=e.ASSET),root_opt_in=True)
    worker=TrainingWorker(a.path/'data',EventBus(),RunStore(a.path/'data'));service=ExamplesService(worker)
    bundle=tmp_path/'bundle';bundle.mkdir()
    names=('LICENSE','README.md','config.json','generation_config.json','merges.txt','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json')
    for n in (*names,'receipt.json'):(bundle/n).write_bytes(b'x')
    with Folder.anchored(bundle) as f:
        asset=AssetReceipt(e.ASSET,{n:CompletedFile.capture(f,n) for n in names},CompletedFile.capture(f,'receipt.json'))
    runtime=e.RuntimeInventory(python.resolve(),tuple((str(python),'a'*64,1) for _ in range(7)),'a'*64)
    def walked():raise AssertionError('Nonoriginal asset reached source admission')
    monkeypatch.setattr(e,'source_paths',walked)
    import test_qwen_examples_custody as fixtures
    original_request=fixtures.request
    monkeypatch.setattr(fixtures,'request',lambda:{**original_request(),'asset_revision':e.ASSET})
    try:
        with bound(service) as (binding,root,clock):
            try:
                with pytest.raises(ValueError):e.checked_execution(a,binding,asset,runtime)
            finally:binding.lease.confirm_teardown()
    finally:worker.shutdown(timeout=0.01);a.close()


def test_failed_directory_constructor_cannot_be_reported_clean(tmp_path,monkeypatch):
    import os
    held=[]
    def reject(self):
        held.append(self)
        raise ValueError('injected ancestry failure')
    original_close=os.close
    def uncertain(fd):raise OSError('injected uncertain close')
    pins=e.Pins()
    try:
        with monkeypatch.context() as m:
            m.setattr(e.HeldDirectory,'recheck',reject)
            m.setattr(os,'close',uncertain)
            with pytest.raises(OSError):pins.add(tmp_path/'source.py',8192)
        # Real directory construction allocated handles, but cleanup was unknown.
        assert held and held[0].handles
        try:pins.close()
        except (ValueError,RuntimeError,OSError):pass
        assert not pins.closed, 'Unretained constructor uncertainty became clean custody'
    finally:
        for owner in held:
            for fd,*_ in owner.handles:
                try:original_close(fd)
                except OSError:pass
            owner.handles=[]


def test_issuer_retains_partial_directory_and_never_retries_uncertain_close(tmp_path,monkeypatch):
    import os
    owners=[];calls=[];real_close=os.close
    def reject(owner):
        owners.append(owner);raise ValueError('injected constructor failure')
    def uncertain(fd):
        calls.append(fd);raise OSError('close uncertainty')
    try:
        with monkeypatch.context() as patch:
            patch.setattr(e.HeldDirectory,'recheck',reject)
            patch.setattr(os,'close',uncertain)
            with pytest.raises(RuntimeError) as caught:
                e.issue_acceptance(tmp_path,identity(),root_opt_in=True)
        a=caught.value.owner
        assert a.folder is owners[0] and a.failed and not a.closed
        before=list(calls)
        with pytest.raises(RuntimeError):a.close()
        assert calls==before and len(calls)==1
    finally:
        for owner in owners:
            for fd,*_ in owner.handles:
                try:real_close(fd)
                except OSError:pass
            owner.handles=[]


def test_convenience_and_held_path_rebinding_cannot_change_context(tmp_path):
    a=e.issue_acceptance(tmp_path,identity(),root_opt_in=True)
    try:
        a.path=tmp_path/'other';a.folder.path=a.path
        with pytest.raises(ValueError):a.data_root
    finally:a.close()
