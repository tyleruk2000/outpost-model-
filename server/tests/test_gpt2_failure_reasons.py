"""What the person is told when memory, storage or the time limit ends a GPT-2 attempt.

The supervisor puts a bounded `gpt2_reason` on the exception it raises; the attempt adds
the last committed step. Structural doubles only: no model, guarded runtime or approval.
"""
import pytest

from test_gpt2_training import admitted_service  # noqa: F401
from test_gpt2_segments import structural_runtime  # noqa: F401

GIB=1024**3


def reason_error(kind=RuntimeError,**reason):
    error=kind('private detail /Users/someone/model')
    error.gpt2_reason=reason
    return error


def info(error,saved_step=None,started=True):
    from modellab.fine_tuning.gpt2_training import failure_info
    error.gpt2_progress={'saved_step':saved_step,'started':started}
    return failure_info(error)


def test_memory_stop_names_the_running_limit_and_the_kept_states():
    value=info(reason_error(cause='memory_stopped',limit_bytes=4*GIB,available_bytes=3*GIB+5),saved_step=21)
    assert value=={'code':'gpt2_memory_stopped',
                   'message':'Stopped: free memory fell below 4 GiB. Saved states up to step 21 are kept.',
                   'hint':'Close other apps, then Continue.'}


def test_open_refusal_says_not_started_with_both_numbers():
    value=info(reason_error(cause='memory_not_started',needed_bytes=8*GIB,available_bytes=int(7.99*GIB)),started=False)
    assert value['code']=='gpt2_memory_not_started'
    assert value['message']=='Not started: this needs 8 GiB of free memory and 7.9 GiB is free now.'
    assert value['hint']=='No state has been saved yet. Close other apps, then Continue.'


def test_open_refusal_on_continue_keeps_the_saved_states():
    value=info(reason_error(cause='memory_not_started',needed_bytes=8*GIB,available_bytes=6*GIB),saved_step=3,started=False)
    assert value['hint']=='Saved states up to step 3 are kept. Close other apps, then Continue.'


@pytest.mark.parametrize('measure,limit,observed,started,message',[
    ('disk_free',4*GIB,int(3.25*GIB),True,'Stopped: free disk space fell below 4 GiB (3.2 GiB free).'),
    ('disk_free',6*GIB,5*GIB,False,'Not started: this needs 6 GiB of free disk space and 5 GiB is free now.'),
    ('temporary_bytes',GIB,int(1.5*GIB),True,'Stopped: this attempt’s working files would take 1.5 GiB, over their 1 GiB limit.'),
    ('job_bytes',2*GIB,int(2.25*GIB),False,'Not started: this attempt’s files would take 2.2 GiB, over their 2 GiB limit.'),
])
def test_storage_reasons_carry_the_real_numbers(measure,limit,observed,started,message):
    value=info(reason_error(ValueError,cause='storage',measure=measure,limit_bytes=limit,observed_bytes=observed),saved_step=5,started=started)
    assert value['code']=='gpt2_storage_stopped' and value['message']==message
    expected='Free some space, then Continue.' if measure=='disk_free' else 'Continue starts a new attempt with its own working files.'
    assert value['hint']=='Saved states up to step 5 are kept. '+expected


def test_attempt_deadline_states_the_limit_in_minutes():
    value=info(reason_error(TimeoutError,cause='deadline',scope='attempt',seconds=900),saved_step=12)
    assert value=={'code':'gpt2_deadline',
                   'message':'Stopped: this attempt reached its 15-minute time limit. Saved states up to step 12 are kept.',
                   'hint':'Continue starts a new attempt with a new time limit.'}


def test_stage_deadline_names_the_step_and_its_seconds():
    value=info(reason_error(TimeoutError,cause='deadline',scope='update',seconds=90),saved_step=None)
    assert value['message']=='Stopped: one update took longer than its 90-second limit. No state has been saved yet.'
    assert value['hint']=='A busy computer can slow a step. Close other apps, then Continue.'


@pytest.mark.parametrize('reason',[
    {'cause':'memory_stopped','limit_bytes':'4','available_bytes':1},
    {'cause':'memory_stopped','limit_bytes':4*GIB},
    {'cause':'storage','measure':'elsewhere','limit_bytes':1,'observed_bytes':2},
    {'cause':'deadline','scope':'shell','seconds':1},
    {'cause':'unknown'},
    'memory',
])
def test_malformed_reasons_fall_back_to_the_general_message(reason):
    from modellab.fine_tuning.gpt2_training import failure_info
    error=RuntimeError('x');error.gpt2_reason=reason
    assert failure_info(error)['code']=='gpt2_training_failed'


def test_private_detail_never_reaches_the_message():
    value=info(reason_error(cause='memory_stopped',limit_bytes=4*GIB,available_bytes=1),saved_step=0)
    assert '/Users/' not in value['message']+value['hint']


def test_slot_busy_hint_still_appears():
    from modellab.fine_tuning.gpt2_training import failure_info
    from modellab.tuning.chat_process import ModelSlotBusy
    error=ModelSlotBusy();error.gpt2_progress={'saved_step':2,'started':True}
    value=failure_info(error)
    assert value['code']=='model_slot_busy' and value['hint']==error.hint


# The attempt: only its first segment is held to the open floor; the reason reaches the run.

def recording(monkeypatch,fail=None):
    from modellab.fine_tuning import gpt2_runtime
    checked=gpt2_runtime.checked_runtime;flags=[]
    def wrap(*args,**kwargs):
        runtime=checked(*args,**kwargs);native=runtime.ProductWorker
        class Recording(native):
            def __init__(self,*args,within_running_attempt=False,**kwargs):
                flags.append(within_running_attempt)
                super().__init__(*args,**kwargs)
            def command(self,name,payload):
                if fail is not None:fail(self,name,len(flags))
                return super().command(name,payload)
        runtime.ProductWorker=Recording;return runtime
    monkeypatch.setattr(gpt2_runtime,'checked_runtime',wrap)
    return flags


def run_queue(service):
    service.worker._hand_over_safely()
    if service.worker._thread:service.worker._thread.join(10)


def test_only_the_first_segment_of_each_attempt_needs_the_open_floor(structural_runtime,monkeypatch):
    from uuid import uuid4
    from modellab.fine_tuning import gpt2_publication as publication
    from modellab.fine_tuning.gpt2_contracts import ContinueRequest
    service,run,workers,budgets,events=structural_runtime
    flags=recording(monkeypatch)
    publish=publication.publish_checkpoint
    def stop_at_one(*args,**kwargs):
        saved=publish(*args,**kwargs)
        if saved.step==1:service.worker.stop(run.id)
        return saved
    monkeypatch.setattr(publication,'publish_checkpoint',stop_at_one)
    run_queue(service)
    assert flags==[False,True]
    request=ContinueRequest(expected_revision=run.config['gpt2_product']['identity']['lineage_revision'],operation_id=str(uuid4()))
    service.continue_run(run.id,request)
    if service.worker._thread:service.worker._thread.join(10)
    assert service.worker.store.get(run.id,measure=False).status=='finished'
    assert flags==[False,True,False,True]


def test_memory_stop_mid_run_keeps_committed_states_and_says_why(structural_runtime,monkeypatch):
    service,run,workers,budgets,events=structural_runtime
    def fail(worker,name,segment):
        if segment==2 and name=='update':
            raise reason_error(cause='memory_stopped',limit_bytes=4*GIB,available_bytes=3*GIB)
    recording(monkeypatch,fail)
    run_queue(service)
    result=service.worker.store.get(run.id,measure=False)
    assert result.status=='failed' and result.checkpoints==[0]
    assert result.error=={'code':'gpt2_memory_stopped',
                          'message':'Stopped: free memory fell below 4 GiB. Saved states up to step 0 are kept.',
                          'hint':'Close other apps, then Continue.'}
    assert all(w.process.poll() is not None for w in workers)


def test_open_refusal_is_reported_as_not_started(structural_runtime,monkeypatch):
    service,run,workers,budgets,events=structural_runtime
    def fail(worker,name,segment):
        if name=='open':raise reason_error(cause='memory_not_started',needed_bytes=8*GIB,available_bytes=7*GIB)
    recording(monkeypatch,fail)
    run_queue(service)
    result=service.worker.store.get(run.id,measure=False)
    assert result.status=='failed' and result.checkpoints==[]
    assert result.error['message']=='Not started: this needs 8 GiB of free memory and 7 GiB is free now.'


def test_parent_free_space_refusal_carries_numbers(structural_runtime,monkeypatch):
    import shutil
    from types import SimpleNamespace
    service,run,workers,budgets,events=structural_runtime
    real=shutil.disk_usage
    def usage(path):
        if 'gpt2-work' in str(path):return SimpleNamespace(total=1,used=0,free=GIB)
        return real(path)
    monkeypatch.setattr(shutil,'disk_usage',usage)
    run_queue(service)
    result=service.worker.store.get(run.id,measure=False)
    assert result.status=='failed' and result.checkpoints==[] and workers==[]
    assert result.error['code']=='gpt2_storage_stopped'
    assert result.error['message'].startswith('Not started: this needs ')
    assert result.error['message'].endswith(' of free disk space and 1 GiB is free now.')
