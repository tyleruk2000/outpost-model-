"""Comparison results publish while the provider still holds exact inputs."""
import json
import threading
from contextlib import contextmanager

import pytest
from modellab.fine_tuning import gpt2_contracts as c
from modellab.fine_tuning.gpt2_jobs import JobService
from test_gpt2_assets import service,Lease
from test_gpt2_jobs import wait

@contextmanager
def lease_factory(**kwargs):
    kwargs['check_stop']()
    yield Lease()

class Provider:
    def __init__(self):
        self.calls=0;self.held=False;self.revoked=False
        self.checking=None;self.proceed=None
    def metadata(self,request):return 'local',False
    def view(self,request,result,confirm_private):return result
    def execute(self,request,*,lease,check_stop,publish,check_cancel):
        self.calls+=1;self.held=True
        try:
            result=c.ComparisonInfo.model_validate(c.contract_examples()['ComparisonInfo'])
            def recheck():
                assert self.held
                if self.checking is not None:
                    self.checking.set();assert self.proceed.wait(2)
                check_stop()
                if self.revoked:raise ValueError('Saved authority changed')
            return publish(result,recheck)
        finally:self.held=False

def setup(tmp_path):
    assets,*_=service(tmp_path);provider=Provider()
    jobs=JobService(assets,lease_factory=lease_factory,comparisons=provider)
    request=c.CompareRequest.model_validate(c.contract_examples()['CompareRequest'])
    return assets,provider,jobs,request

def test_comparison_publish_is_held_and_replay_does_not_rerun(tmp_path,monkeypatch):
    assets,provider,jobs,request=setup(tmp_path)
    from modellab.fine_tuning import gpt2_jobs
    original=gpt2_jobs.write_metadata;seen=[]
    def write(folder,name,value):
        if value.get('info',{}).get('status')=='complete':
            assert provider.held;seen.append(True)
        return original(folder,name,value)
    monkeypatch.setattr(gpt2_jobs,'write_metadata',write)
    try:
        result=wait(jobs,jobs.submit('compare',request).job_id)
        assert result.status=='complete' and seen==[True]
        assert jobs.submit('compare',request).job_id==result.job_id and provider.calls==1
    finally:jobs.close()
    reopened=JobService(assets,lease_factory=lease_factory,comparisons=provider)
    try:assert reopened.get(result.job_id).result==result.result and provider.calls==1
    finally:reopened.close()

def test_final_comparison_authority_runs_after_completed_temp_write(tmp_path,monkeypatch):
    _,provider,jobs,request=setup(tmp_path)
    from modellab.fine_tuning import gpt2_jobs
    original=gpt2_jobs.write_metadata
    def write(folder,name,value):
        result=original(folder,name,value)
        if value.get('info',{}).get('status')=='complete':provider.revoked=True
        return result
    monkeypatch.setattr(gpt2_jobs,'write_metadata',write)
    try:
        result=wait(jobs,jobs.submit('compare',request).job_id)
        assert result.status=='failed' and result.result is None
        saved=json.loads((jobs.root/request.operation_id/'job.json').read_bytes())
        assert saved['info']['status']=='failed' and saved['info']['result'] is None
    finally:jobs.close()

def test_slow_final_comparison_recheck_does_not_block_stop_or_expose_result(tmp_path):
    _,provider,jobs,request=setup(tmp_path)
    provider.checking=threading.Event();provider.proceed=threading.Event()
    done=threading.Event()
    try:
        result=jobs.submit('compare',request)
        assert provider.checking.wait(2)
        assert jobs.get(result.job_id).status=='running'
        stopper=threading.Thread(target=lambda:(jobs.stop(result.job_id),done.set()))
        stopper.start()
        assert done.wait(.5),'Final result validation held the cancellation lock'
        provider.proceed.set();stopper.join(2)
        assert wait(jobs,result.job_id).status=='cancelled'
    finally:provider.proceed.set();jobs.close()

def test_final_metadata_check_does_not_block_stop(tmp_path):
    _,provider,jobs,request=setup(tmp_path)
    after=threading.Event();checking=threading.Event();proceed=threading.Event();stopped=threading.Event()
    execute=provider.execute;metadata=provider.metadata
    def wrapped(request,*,lease,check_stop,publish,check_cancel):
        def wrapped_publish(result,recheck):
            def last():recheck();after.set()
            return publish(result,last)
        return execute(request,lease=lease,check_stop=check_stop,publish=wrapped_publish,check_cancel=check_cancel)
    def slow_metadata(req):
        if after.is_set() and threading.current_thread().name.startswith('gpt2-'):
            checking.set();assert proceed.wait(3)
        return metadata(req)
    provider.execute=wrapped;provider.metadata=slow_metadata
    try:
        result=jobs.submit('compare',request);assert checking.wait(2)
        thread=threading.Thread(target=lambda:(jobs.stop(result.job_id),stopped.set()));thread.start()
        try:assert stopped.wait(.4),'Final metadata checks hold cancellation lock'
        finally:proceed.set();thread.join(3)
    finally:proceed.set();jobs.close()


GIB=1024**3


@pytest.mark.parametrize('reason,code,message',[
    ({'cause':'memory_not_started','needed_bytes':8*GIB,'available_bytes':6*GIB},'gpt2_memory_not_started',
     'Not started: this comparison needs 8 GiB of free memory and 6 GiB is free now. Close other apps, then use Compare saved states again.'),
    ({'cause':'memory_stopped','limit_bytes':4*GIB,'available_bytes':3*GIB},'gpt2_memory_stopped',
     'Stopped: free memory fell below 4 GiB. Close other apps, then use Compare saved states again.'),
    ({'cause':'deadline','scope':'compare','seconds':120},'gpt2_deadline',
     'Stopped: the comparison took longer than its 120-second limit. A busy computer can slow a step. Close other apps, then use Compare saved states again.'),
    ({'cause':'deadline','scope':'attempt','seconds':900},'gpt2_deadline',
     'Stopped: this comparison reached its 15-minute time limit. Close other apps, then use Compare saved states again.'),
    ({'cause':'storage','measure':'disk_free','limit_bytes':4*GIB,'observed_bytes':3*GIB},'gpt2_storage_stopped',
     'Stopped: free disk space fell below 4 GiB (3 GiB free). Free some space, then use Compare saved states again.'),
])
def test_failed_comparison_gives_the_specific_reason_not_the_general_refusal(tmp_path,reason,code,message):
    """A bounded supervisor reason on the comparison's failure reaches the job's
    public error; private detail in the exception text never does."""
    assets,provider,jobs,request=setup(tmp_path)
    def execute(request,**kwargs):
        error=RuntimeError('private detail /Users/someone/model');error.gpt2_reason=reason;raise error
    provider.execute=execute
    try:
        result=wait(jobs,jobs.submit('compare',request).job_id)
        assert result.status=='failed' and result.error.code==code and result.error.message==message
    finally:jobs.close()


@pytest.mark.parametrize('reason',[None,{'cause':'deadline','scope':'compare','seconds':-1},
                                   {'cause':'memory_stopped','limit_bytes':1},{'cause':'unknown'}])
def test_failed_comparison_without_a_usable_reason_keeps_the_general_refusal(tmp_path,reason):
    assets,provider,jobs,request=setup(tmp_path)
    def execute(request,**kwargs):
        error=RuntimeError('private detail');error.gpt2_reason=reason;raise error
    provider.execute=execute
    try:
        result=wait(jobs,jobs.submit('compare',request).job_id)
        assert result.status=='failed' and result.error.code=='work_refused'
    finally:jobs.close()
