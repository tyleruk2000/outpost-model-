"""Generation custody is tested without a model or optional interpreter."""
import threading
from types import SimpleNamespace

import pytest


def setup_owner():
    from modellab.training.gpt2_ownership import Gpt2RunLease
    token = object()
    worker = SimpleNamespace(_changed=threading.Condition(threading.RLock()), _starting='a'*12,
                             _starting_token=token, _run_id=None, _closing=False, _gpt2_lease=None)
    lease = Gpt2RunLease.claim(worker, 'a'*12, token)
    return worker, lease


def test_generation_survives_only_its_exact_starting_to_running_transfer():
    worker, lease = setup_owner()
    lease.assert_active()
    with worker._changed:
        worker._run_id = 'a'*12
        lease.transfer_running()
        worker._starting = worker._starting_token = None
    lease.assert_active()
    worker._gpt2_lease = object()
    with pytest.raises(RuntimeError):
        lease.assert_active()


def test_confirmation_runs_outside_worker_condition_and_retains_unknown_owner():
    worker, lease = setup_owner()
    settled, examined = threading.Event(), threading.Event()
    def check():
        def lock():
            with worker._changed:
                examined.set()
        thread = threading.Thread(target=lock); thread.start()
        assert examined.wait(1)
        thread.join(1)
        return settled.is_set()
    owner = object()
    lease.register_owner(owner, check)
    with pytest.raises(RuntimeError):
        lease.confirm_teardown()
    assert lease.owners[0][0] is owner and worker._gpt2_lease is lease
    with pytest.raises(RuntimeError):
        lease.release()
    settled.set(); lease.confirm_teardown(); lease.release()
    assert worker._gpt2_lease is None
    with pytest.raises(RuntimeError):
        lease.assert_active()


def test_revocation_prevents_work_but_allows_confirmed_cleanup():
    worker, lease = setup_owner()
    lease.revoke()
    with pytest.raises(RuntimeError):
        lease.register_owner(object(), lambda: True)
    lease.confirm_teardown(); lease.release()
    assert worker._gpt2_lease is None


def test_constructor_is_registered_before_initialisation_and_failure_retains_it():
    from modellab.fine_tuning.gpt2_assets import construct_owned, CleanupUnconfirmed
    worker, lease = setup_owner()
    alive = [True]
    class Bad:
        def __init__(self, *, lease):
            assert lease.owners[0][0] is self
            assert not lease.owners[0][1]()
            self.process = SimpleNamespace(poll=lambda: None if alive[0] else 0)
            raise ValueError('constructor failed')
        def close(self):
            raise RuntimeError('close failed')
        def abort(self):
            pass
    with pytest.raises(CleanupUnconfirmed) as error:
        construct_owned(Bad, lease=lease)
    assert lease.owners[0][0] is error.value.worker
    with pytest.raises(RuntimeError):
        lease.confirm_teardown()
    alive[0] = False
    lease.confirm_teardown(); lease.release()


def test_closed_worker_with_live_watchdog_cannot_attest_settlement():
    _, lease = setup_owner()
    worker = SimpleNamespace(closed=True,process=SimpleNamespace(poll=lambda:0),lock_fd=None,
                             _watchdog=SimpleNamespace(is_alive=lambda:True))
    lease.register_owner(worker, lambda: False)
    with pytest.raises(RuntimeError):
        lease.settle_segment(worker, 'operation', {})


def test_shutdown_grace_keeps_current_segment_authority_until_forced_revocation():
    worker, lease = setup_owner()
    worker._closing = True
    lease.assert_active()
    lease.revoke()
    with pytest.raises(RuntimeError):
        lease.assert_active()
    lease.confirm_teardown(); lease.release()


def test_settlement_rechecks_live_generation_and_actual_terminal_receipt(tmp_path):
    import json
    from uuid import uuid4
    _, lease = setup_owner()
    identity = dict(run_id='a'*12,source_revision='b'*64,guard_revision='c'*64)
    budget = dict(session_id='d'*32,started_monotonic=1.,deadline_monotonic=901.)
    record = dict(child_exit_confirmed=True,return_code=0,stop_reason=None,source_revision='b'*64,
                  profile_revision='e'*64,session_budget=budget)
    path = tmp_path / 'supervisor.json'; path.write_text(json.dumps(record))
    process = SimpleNamespace(poll=lambda:0,pid=123)
    owner = SimpleNamespace(job=tmp_path,process=process,stop_reason=None,source_revision='b'*64,
                            profile_revision='e'*64,creation_time=1.,operation={'training':identity},
                            session_budget=SimpleNamespace(as_dict=lambda:budget),lock_fd=None,
                            probe={'guard':{'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}})
    lease.register_owner(owner, lambda: True)
    op = str(uuid4()); receipt = lease.settle_segment(owner,op,identity)
    evidence = receipt.require_clean('a'*12,op,'b'*64,'c'*64)
    assert evidence['lock_released'] and evidence['watchdog_joined'] and evidence['constructor_complete']
    assert evidence['version'] == 2
    assert evidence['guard'] == {'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}
    owner.probe = {'guard':{'outside_read_refused':True,'outside_write_refused':True,'network_refused':False}}
    with pytest.raises(RuntimeError):
        receipt.require_clean('a'*12,op,'b'*64,'c'*64)
    owner.probe = {'guard':{'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}}
    assert evidence['pid'] == 123 and evidence['process_created_at'] == 1.
    record['return_code'] = 7; path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError):
        receipt.require_clean('a'*12,op,'b'*64,'c'*64)
    lease.revoke()
    with pytest.raises(RuntimeError):
        receipt.require_clean('a'*12,op,'b'*64,'c'*64)
    lease.confirm_teardown(); lease.release()


def test_settlement_requires_concrete_run_lease():
    from modellab.training.gpt2_ownership import SegmentSettlement
    fake=SimpleNamespace(assert_active=lambda:None)
    value=SegmentSettlement(fake,object(),'a'*32,{})
    fake._settlements=[value]
    with pytest.raises(RuntimeError,match='concrete'):
        value.require_clean('a'*12,'a'*32,'b'*64,'c'*64)
