"""Real scheduler construction-failure custody; no subprocess/native execution."""
import importlib
import pytest
from test_qwen_examples_custody import service,bound,api


def process_api():
    try:return importlib.import_module('modellab.fine_tuning.qwen_process')
    except ModuleNotFoundError:pytest.fail('custom process custodian missing')


def test_native_owner_is_retained_before_validation_and_known_no_launch_can_settle(service,monkeypatch):
    p=process_api();m=api();registry=m.OwnerRegistry()
    with bound(service) as (binding,root,clock):
        composite=m.create_owner(binding,registry,clock);child=composite.begin_child('prepare-train')
        original=p.NativeOwner.__init__;seen=[]
        def before(self,child,execution,files):
            assert child.native_owners==(self,) and not child.settled()
            seen.append(self);return original(self,child,execution,files)
        monkeypatch.setattr(p.NativeOwner,'__init__',before)
        with pytest.raises(ValueError):p.open_preparation(child,None,None)
        native=seen[0]
        assert child.native_owners==(native,) and native.settled_without_launch()
        child.finish_without_launch();assert child.settled()
        composite.finish('failed');binding.lease.confirm_teardown()


def test_retained_object_without_concrete_cleanup_contract_cannot_settle(service):
    p=process_api();m=api();registry=m.OwnerRegistry();service.expected_unsettled=True
    with pytest.raises(RuntimeError):
        with bound(service) as (binding,root,clock):
            composite=m.create_owner(binding,registry,clock);child=composite.begin_child('prepare-train')
            child.retain_native(object())
            with pytest.raises(RuntimeError):child.finish_without_launch()
            assert not child.settled()


def test_failure_before_first_native_constructor_instruction_remains_unsettled(service,monkeypatch):
    p=process_api();m=api();registry=m.OwnerRegistry();service.expected_unsettled=True
    def unknown(*args):raise OSError('constructor did not report its state')
    monkeypatch.setattr(p.NativeOwner,'__init__',unknown)
    with pytest.raises(RuntimeError):
        with bound(service) as (binding,root,clock):
            composite=m.create_owner(binding,registry,clock);child=composite.begin_child('prepare-train')
            with pytest.raises(OSError):p.open_preparation(child,None,None)
            assert len(child.native_owners)==1 and not child.settled()
            assert not child.native_owners[0].settled()
            with pytest.raises(RuntimeError):child.finish_without_launch()


def test_launch_marker_prevents_no_launch_settlement_even_after_constructor_failure(service):
    p=process_api();m=api();registry=m.OwnerRegistry();service.expected_unsettled=True
    with pytest.raises(RuntimeError):
        with bound(service) as (binding,root,clock):
            composite=m.create_owner(binding,registry,clock);child=composite.begin_child('prepare-train')
            with pytest.raises(ValueError):p.open_preparation(child,None,None)
            native=child.native_owners[0];assert native.settled_without_launch()
            child.mark_launch_attempted()
            assert not native.settled_without_launch()
            with pytest.raises(RuntimeError):child.finish_without_launch()
