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
            child.mark_launch_attempted('a'*64,'b'*64,False)
            assert not native.settled_without_launch()
            with pytest.raises(RuntimeError):child.finish_without_launch()


def _payload_owner(p,raw,monkeypatch):
    """A NativeOwner reduced to its command/output step, with stand-ins for custody.

    Only the bytes of the child's preparation.json vary; every other check
    in _run is satisfied, so a refusal comes from the payload itself.
    """
    import hashlib
    from types import SimpleNamespace
    from modellab.fine_tuning.qwen_contracts import canonical
    rows=[{'id':'one','split':'train'}]
    monkeypatch.setattr(p,'partition_inputs',lambda _:{'train':rows})
    closed=canonical({'status':'closed'})
    outputs={'preparation.json':raw,'close.json':closed}
    replies={'prepare':dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),row_count=1),
             'close':dict(bytes=len(closed),sha256=hashlib.sha256(closed).hexdigest())}
    owner=p.NativeOwner.__new__(p.NativeOwner)
    owner.initialised=True;owner.commands_completed=False;owner.closed=False
    owner.failed=False;owner.cleanup_failed=False;owner.output_sha256=None
    owner.check=lambda:None
    owner.child=SimpleNamespace(role='prepare-train',parent=SimpleNamespace(
        operation={'operation_id':'12345678-1234-4234-8234-123456789abc'},
        binding=SimpleNamespace(examples=SimpleNamespace(document=SimpleNamespace(rows=rows)))))
    owner.backend=SimpleNamespace(command=lambda name,_:replies[name])
    owner.files=SimpleNamespace(read_output=lambda name,_:outputs[name])
    return owner


def test_child_payload_must_be_exactly_the_canonical_encoding_of_its_outcomes(monkeypatch):
    # The child writes canonical(outcomes). Bytes that decode to the same
    # outcomes but are not that encoding (a repeated key, spacing, an escape)
    # do not match the producer's contract and are refused.
    p=process_api()
    from modellab.fine_tuning.qwen_contracts import canonical
    outcome={'id':'one','reason':'token_boundary','row':None,'split':'train'}
    good=canonical([outcome])
    owner=_payload_owner(p,good,monkeypatch)
    assert owner.run()==[outcome] and owner.commands_completed
    for raw in (b'[{"id":"one","id":"one","reason":"token_boundary","row":null,"split":"train"}]',
                b'[ {"id":"one","reason":"token_boundary","row":null,"split":"train"} ]',
                b'[{"id":"\\u006fne","reason":"token_boundary","row":null,"split":"train"}]',
                b'[{"split":"train","row":null,"reason":"token_boundary","id":"one"}]'):
        owner=_payload_owner(p,raw,monkeypatch)
        with pytest.raises(ValueError,match='worker_failed'):owner.run()
        assert owner.failed and not owner.commands_completed and owner.output_sha256 is None
