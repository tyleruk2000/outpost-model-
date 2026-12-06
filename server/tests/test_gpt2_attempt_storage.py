"""Aggregate run/attempt budgets use metadata only and never load model bytes."""
from pathlib import Path
from uuid import uuid4
import threading
from types import SimpleNamespace
import pytest
from modellab.training.gpt2_ownership import Gpt2RunLease

MiB=1024**2

def sparse(path,size):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('wb') as stream:stream.truncate(size)

@pytest.fixture
def owned(tmp_path):
    from modellab.fine_tuning.gpt2_attempt_storage import AttemptStorage
    operation=tmp_path/'gpt2-work'/str(uuid4());operation.mkdir(parents=True)
    run=tmp_path/'runs'/('a'*12)/'gpt2';run.mkdir(parents=True)
    token=object();worker=SimpleNamespace(_gpt2_lease=None,_starting='a'*12,_starting_token=token,_run_id=None,
                           data_dir=tmp_path,store=SimpleNamespace(root=tmp_path/'runs'))
    lease=Gpt2RunLease.claim(worker,'a'*12,token)
    lease.execution=object();lease.bind_operation(lease.execution,dict(run_id='a'*12,phase='queued',operation_id=operation.name))
    with AttemptStorage(lease,operation,run) as budget:
        yield budget,operation,run,lease

def test_all_prior_segments_count_as_temporary(owned):
    budget,operation,_,_=owned
    sparse(operation/'gpt2-worker-one'/'preparation.json',600*MiB)
    sparse(operation/'gpt2-worker-two'/'preparation.json',500*MiB)
    with pytest.raises(ValueError,match='attempt'):budget.check()

def test_retained_saved_states_count_toward_whole_job(owned):
    budget,operation,run,_=owned
    sparse(operation/'segment'/'model',600*MiB);sparse(run/'checkpoints'/'step_0'/'saved',1500*MiB)
    with pytest.raises(ValueError,match='attempt'):budget.check()

def test_reservation_refuses_before_allocating_next_segment(owned):
    budget,operation,_,_=owned;sparse(operation/'prior'/'output',800*MiB)
    with pytest.raises(ValueError):budget.check(extra_work=300*MiB)
    assert not (operation/'next').exists()

def test_publication_reserve_preserves_previous_saved_bytes(owned):
    budget,operation,run,_=owned;sparse(operation/'prior',500*MiB);sparse(run/'previous',1500*MiB)
    before=(run/'previous').stat().st_size
    with pytest.raises(ValueError):budget.check(extra_saved=100*MiB)
    assert (run/'previous').stat().st_size==before

@pytest.mark.parametrize('unsafe',['link','fifo'])
def test_unsafe_attempt_entries_refuse_without_following(owned,unsafe):
    import os
    budget,operation,run,_=owned;outside=run/'outside';outside.write_text('untouched')
    if unsafe=='link':(operation/'unsafe').symlink_to(outside)
    else:os.mkfifo(operation/'unsafe')
    with pytest.raises(ValueError):budget.check()
    assert outside.read_text()=='untouched'

def test_replaced_owned_ancestor_refuses(owned):
    budget,operation,_,_=owned;operation.rename(operation.with_name('old'));operation.mkdir()
    with pytest.raises(ValueError):budget.check()

def test_accounting_is_metadata_only_and_includes_temporary_publication(owned,monkeypatch):
    budget,operation,run,_=owned;sparse(operation/'segment'/'output',10);sparse(run/'step_0'/'saved',20);sparse(run/'step_1'/'.pending-checkpoint',30)
    monkeypatch.setattr(Path,'read_bytes',lambda *a:(_ for _ in ()).throw(AssertionError('read payload')))
    result=budget.check()
    assert result['job_bytes']==60 and result['temporary_bytes']==40

def test_bound_cannot_outlive_its_generation(owned):
    budget,_,_,lease=owned;lease.revoke()
    with pytest.raises(RuntimeError):budget.check()

def test_depth_and_entry_bounds(owned):
    budget,operation,_,_=owned
    leaf=operation
    for _ in range(15):leaf=leaf/'nested'
    leaf.mkdir(parents=True)
    with pytest.raises(ValueError):budget.check()

def test_training_checks_aggregate_before_constructing_segment(owned,monkeypatch):
    from modellab.fine_tuning.gpt2_training import Gpt2Training
    budget,operation,_,lease=owned
    execution=Gpt2Training.__new__(Gpt2Training);execution.lease=lease;execution.attempt_storage=budget
    assert execution.check_storage(extra_work=1)['job_bytes']==0
    sparse(operation/'prior',1024*MiB)
    with pytest.raises(ValueError):execution.check_storage(extra_work=1)

def test_shape_goal_admission_includes_all_outputs_and_live_copy():
    from modellab.fine_tuning.gpt2_attempt_storage import require_plan_budget
    require_plan_budget(bundle_bytes=500*MiB,preparation_bytes=4*MiB,checkpoint_bytes=3*MiB,goal=40)
    with pytest.raises(ValueError):require_plan_budget(bundle_bytes=500*MiB,preparation_bytes=500*MiB,checkpoint_bytes=3*MiB,goal=40)


def test_native_disk_sample_checks_real_aggregate_budget(owned,monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'examples'/'standard_tools'))
    from gpt2_product.supervision import ProductWorker
    budget,operation,_,_=owned
    worker=ProductWorker.__new__(ProductWorker);worker._attempt_storage=budget
    sparse(operation/'prior1',600*MiB);sparse(operation/'prior2',600*MiB)
    with pytest.raises(ValueError,match='attempt'):worker._check_disk()
    assert budget.peak_temporary_bytes==1200*MiB

@pytest.mark.parametrize('wrong',['operation_root','run_id','different_data_root'])
def test_storage_roots_must_match_same_owned_run_layout(owned,tmp_path,wrong):
    from modellab.fine_tuning.gpt2_attempt_storage import AttemptStorage
    _,operation,run,lease=owned
    if wrong=='operation_root':operation=tmp_path/'elsewhere'/operation.name;operation.mkdir(parents=True)
    elif wrong=='run_id':run=tmp_path/'runs'/('b'*12)/'gpt2';run.mkdir(parents=True)
    else:run=tmp_path/'other-data'/'runs'/('a'*12)/'gpt2';run.mkdir(parents=True)
    with pytest.raises(ValueError):AttemptStorage(lease,operation,run)

def test_segment_overflow_refuses_before_native_constructor(owned,monkeypatch):
    from modellab.fine_tuning.gpt2_training import Gpt2Training
    from modellab.fine_tuning import gpt2_assets
    from modellab.tuning import chat_ownership
    budget,operation,run,lease=owned
    sparse(operation/'prior-output',1024*MiB);(run/'preserved').write_bytes(b'last committed')
    monkeypatch.setattr(chat_ownership,'assert_jobs_settled',lambda _:None)
    constructed=[]
    monkeypatch.setattr(gpt2_assets,'construct_owned',lambda *a,**k:constructed.append(True))
    execution=Gpt2Training.__new__(Gpt2Training);execution.lease=lease;execution.attempt_storage=budget
    execution.recheck=lambda:None;execution.step=None;execution.operation_id=operation.name
    execution.identity={'goal':3,'asset_id':'asset_one','asset_revision':'a'*64,'base_digest':'b'*64}
    execution.shape={'n_layer':1,'n_embd':8};execution.operation_path=operation
    execution.service=SimpleNamespace(data_dir=operation.parent.parent)
    execution.preparation_path=run/'preserved';execution.asset_receipt=SimpleNamespace(records=[SimpleNamespace(bytes=10)])
    execution.runtime=SimpleNamespace(InputFile=SimpleNamespace(capture=lambda *a,**k:SimpleNamespace(record=lambda _:dict(length=14))))
    execution._phase=lambda _:(_ for _ in ()).throw(AssertionError('phase before reserve'))
    with pytest.raises(ValueError,match='attempt'):execution._segment()
    assert not constructed and (run/'preserved').read_bytes()==b'last committed'


from modellab.fine_tuning.gpt2_attempt_storage import AttemptStorage
import os
import pytest

def test_native_exclusive_link_window_is_conservatively_counted(owned):
    budget,operation,_,_=owned
    output=operation/'segment'/'output';output.mkdir(parents=True)
    temporary=output/'.pending-save';temporary.write_bytes(b'checkpoint')
    target=output/'saved.safetensors'
    os.link(temporary,target)
    try:
        result=budget.check()
        assert result['job_bytes']==2*len(b'checkpoint')
    finally:temporary.unlink()

def test_both_roots_must_match_actual_scheduler_root(tmp_path):
    from modellab.training.worker import TrainingWorker
    from modellab.training.runs import RunStore
    from modellab.training.gpt2_ownership import Gpt2RunLease
    from modellab.events import EventBus
    from uuid import uuid4
    data=tmp_path/'actual';data.mkdir()
    worker=TrainingWorker(data,EventBus(),RunStore(data));token=object()
    worker._starting='a'*12;worker._starting_token=token
    lease=Gpt2RunLease.claim(worker,'a'*12,token);lease.execution=object();op=str(uuid4())
    lease.bind_operation(lease.execution,dict(run_id='a'*12,phase='queued',operation_id=op))
    other=tmp_path/'other';operation=other/'gpt2-work'/op;run=other/'runs'/('a'*12)/'gpt2'
    operation.mkdir(parents=True);run.mkdir(parents=True)
    with pytest.raises(ValueError):
        with AttemptStorage(lease,operation,run):pass
    lease.confirm_teardown();lease.release()

@pytest.mark.parametrize('field',['data_dir','store'])
def test_storage_refuses_scheduler_root_rebinding_after_capture(owned,tmp_path,field):
    budget,_,_,lease=owned
    if field=='data_dir':lease.worker.data_dir=tmp_path/'other'
    else:lease.worker.store=SimpleNamespace(root=tmp_path/'other'/'runs')
    with pytest.raises(ValueError):budget.check()

def test_budget_refusal_carries_the_measure_and_numbers(owned):
    budget,operation,_,_=owned;sparse(operation/'prior'/'output',800*MiB)
    with pytest.raises(ValueError) as caught:budget.check(extra_work=300*MiB)
    assert caught.value.gpt2_reason=={'cause':'storage','measure':'temporary_bytes','limit_bytes':1024**3,'observed_bytes':1100*MiB}

def test_whole_job_refusal_names_the_job_limit(owned):
    budget,operation,run,_=owned
    sparse(operation/'segment'/'model',600*MiB);sparse(run/'checkpoints'/'step_0'/'saved',1500*MiB)
    with pytest.raises(ValueError) as caught:budget.check()
    assert caught.value.gpt2_reason=={'cause':'storage','measure':'job_bytes','limit_bytes':2*1024**3,'observed_bytes':2100*MiB}
