import pytest
from test_qwen_examples_custody import service,bound,api
from test_qwen_examples_ledger_io import ledger_root
from test_qwen_examples_constructor_contract import claim
from modellab.fine_tuning.qwen_contracts import canonical
from modellab.fine_tuning.qwen_ledger_io import LedgerFiles


def test_active_check_rechecks_deadline_after_reader_callback(service,monkeypatch):
    m=api();registry=m.OwnerRegistry()
    with bound(service) as (binding,root,clock):
        owner=m.create_owner(binding,registry,clock)
        now=[clock.started]
        monkeypatch.setattr(m.time,'monotonic',lambda:now[0])
        def slow_authority():now[0]=clock.deadline+1
        monkeypatch.setattr(binding.reader_scope,'stop',slow_authority)
        try:
            with pytest.raises(TimeoutError):owner.check_active()
        finally:
            owner.finish('stopped');binding.lease.confirm_teardown()


def test_raw_ledger_cannot_reencode_hashed_record(ledger_root):
    root,op=ledger_root
    (root/'composite.json').write_bytes(canonical(claim(op))+b'\n')
    (root/'composite.json').chmod(0o400)
    with LedgerFiles(root,op) as files:
        with pytest.raises(ValueError):files.read('composite.json')


def test_operation_bytes_cannot_replace_integer_version_with_boolean(ledger_root):
    root,op=ledger_root
    p=root/'operation.json';p.chmod(0o600);p.write_bytes(canonical({**op,'version':True}));p.chmod(0o400)
    with pytest.raises(ValueError):
        with LedgerFiles(root,op):pass


def test_publication_rechecks_same_deadline_after_final_authority(service,monkeypatch):
    m=api();registry=m.OwnerRegistry()
    with bound(service) as (binding,root,clock):
        owner=m.create_owner(binding,registry,clock)
        now=[clock.started]
        monkeypatch.setattr(m.time,'monotonic',lambda:now[0])
        def slow_authority():now[0]=clock.deadline+1
        monkeypatch.setattr(owner.authority,'stop',slow_authority)
        try:
            with pytest.raises(TimeoutError):owner.check_publication()
        finally:
            owner.finish('stopped');binding.lease.confirm_teardown()
