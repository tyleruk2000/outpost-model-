"""Explicit asynchronous work, operation retries and private result access."""
from contextlib import contextmanager
import time

import pytest

from test_gpt2_assets import service, request, Lease


@contextmanager
def lease_factory(*, operation_id, kind, check_stop):
    check_stop()
    yield Lease()


def wait(jobs, job_id, private=False):
    for _ in range(200):
        result = jobs.get(job_id, private)
        if result.status not in ('queued','running'):
            return result
        time.sleep(.01)
    raise AssertionError('job did not settle')


def test_explicit_scan_job_idempotency_and_restart(tmp_path):
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory)
    req = request(assets)
    job = jobs.submit('scan', req)
    result = wait(jobs, job.job_id)
    assert result.status == 'complete' and result.result.source_id == 'local'
    assert jobs.submit('scan', req).job_id == job.job_id
    with pytest.raises(ValueError, match='operation'):
        jobs.submit('scan', req.model_copy(update={'confirm_private':True}))
    jobs.close()
    reopened = JobService(assets, lease_factory=lease_factory)
    assert reopened.get(job.job_id, False).status == 'interrupted'


def test_private_job_results_require_current_access_and_consent(tmp_path):
    from modellab.fine_tuning.gpt2_jobs import JobService
    from modellab.fine_tuning.gpt2_assets import Permission
    assets, _, _, permission = service(tmp_path, True)
    jobs = JobService(assets, lease_factory=lease_factory)
    job = jobs.submit('scan', request(assets, confirm_private=True))
    assert wait(jobs, job.job_id, True).status == 'complete'
    with pytest.raises(PermissionError):
        jobs.get(job.job_id, False)
    permission[0] = Permission(False, 'd'*64, False)
    with pytest.raises(PermissionError):
        jobs.get(job.job_id, True)
    jobs.close()


def test_cancel_queued_job_without_source_read(tmp_path):
    from modellab.fine_tuning.gpt2_jobs import JobService
    import threading
    entered, proceed = threading.Event(), threading.Event()
    @contextmanager
    def queued(*, operation_id, kind, check_stop):
        entered.set()
        assert proceed.wait(2)
        check_stop()
        yield Lease()
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=queued)
    job = jobs.submit('scan', request(assets))
    assert entered.wait(2)
    jobs.stop(job.job_id, False)
    proceed.set()
    assert wait(jobs, job.job_id).status == 'cancelled'
    assert not assets._scans
    jobs.close()


def test_no_work_without_shared_scheduler(tmp_path):
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets, _, _, _ = service(tmp_path)
    with pytest.raises(ValueError, match='scheduler'):
        JobService(assets).submit('scan', request(assets))


def test_current_configuration_privacy_upgrade_blocks_old_public_job(tmp_path):
    import json
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets, _, config, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory)
    job = jobs.submit('scan', request(assets))
    assert wait(jobs, job.job_id).status == 'complete'
    values = json.loads(config.read_text()); values[0]['private'] = True; config.write_text(json.dumps(values))
    with pytest.raises(PermissionError):
        jobs.get(job.job_id, False)
    jobs.close()


def test_unsupported_local_inventory_has_bounded_actionable_reason(tmp_path):
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets, source, _, _ = service(tmp_path)
    (source/'model.gguf').write_bytes(b'inert unsupported format')
    jobs = JobService(assets, lease_factory=lease_factory)
    result = wait(jobs, jobs.submit('scan', request(assets)).job_id)
    assert result.status == 'failed'
    assert result.error.code == 'unsupported_inventory'
    assert 'GGUF' in result.error.message and 'GPT-2' in result.error.message
    assert str(source) not in result.model_dump_json()
    jobs.close()


def test_no_child_scan_confirms_teardown_before_releasing_context(tmp_path):
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets, _, _, _ = service(tmp_path)
    captured = []
    @contextmanager
    def tracked(*, operation_id, kind, check_stop):
        assert kind == 'scan'
        lease = Lease(); captured.append((operation_id, lease))
        try: yield lease
        finally: assert lease.confirmed
    jobs = JobService(assets, lease_factory=tracked)
    req = request(assets)
    result = wait(jobs, jobs.submit('scan', req).job_id)
    jobs.close()
    assert result.status == 'complete'
    assert captured[0][0] == req.operation_id and captured[0][1].confirmed


def test_interrupted_unconfirmed_record_blocks_restart_until_reconciled(tmp_path):
    import json
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets, _, _, _ = service(tmp_path)
    jobs = JobService(assets, lease_factory=lease_factory)
    result = wait(jobs, jobs.submit('scan', request(assets)).job_id)
    jobs.close()
    path = tmp_path/'data'/'gpt2-work'/result.operation_id/'job.json'
    path.chmod(0o600)
    record = json.loads(path.read_text())
    record['info'].update(status='interrupted', result=None,
        error={'code':'cleanup_unconfirmed','message':'Previous owner did not confirm cleanup.'})
    path.write_text(json.dumps(record))
    recovered = JobService(assets, lease_factory=lease_factory)
    with pytest.raises(ValueError, match='scheduler'):
        recovered.submit('scan', request(assets))
    confirmed = []
    reconciled = JobService(assets, lease_factory=lease_factory,
        ownership_reconciled=lambda info: confirmed.append(info.job_id) is None)
    fresh = reconciled.submit('scan', request(assets))
    assert wait(reconciled, fresh.job_id).status == 'complete'
    assert confirmed == [result.job_id]
    recovered.close(); reconciled.close()


def preparation_provider(private=None):
    from modellab.fine_tuning import gpt2_contracts as c
    private=private if private is not None else [False]
    class Prepared:
        def __init__(self):self.calls=0
        def metadata(self,request):
            if private[0] and not request.confirm_private:raise PermissionError('Private dataset acknowledgement required')
            return 'local',private[0]
        def execute(self,request,*,lease,check_stop):
            check_stop();self.calls+=1
            return c.PreparationInfo.model_validate(c.contract_examples()['PreparationInfo']).model_copy(update={'available':True,'effective_private':private[0]})
        def view(self,request,result,confirm_private):
            self.metadata(request.model_copy(update={'confirm_private':confirm_private}))
            return result.model_copy(update={'effective_private':result.effective_private or private[0]})
    return Prepared()


def test_prepare_job_is_idempotent_and_reopens_exact_result(tmp_path):
    from modellab.fine_tuning import gpt2_contracts as c
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets,_,_,_=service(tmp_path);preparations=preparation_provider()
    req=c.PrepareRequest.model_validate(c.contract_examples()['PrepareRequest'])
    jobs=JobService(assets,lease_factory=lease_factory,preparations=preparations)
    try:
        result=wait(jobs,jobs.submit('prepare',req).job_id)
        assert result.status=='complete' and result.result.available
        assert jobs.submit('prepare',req).job_id==result.job_id and preparations.calls==1
    finally:jobs.close()
    reopened=JobService(assets,lease_factory=lease_factory,preparations=preparations)
    try:assert reopened.get(result.job_id).result==result.result
    finally:reopened.close()


def test_prepare_job_private_dataset_protects_submission_and_result(tmp_path):
    from modellab.fine_tuning import gpt2_contracts as c
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets,_,_,_=service(tmp_path);private=[True];preparations=preparation_provider(private)
    req=c.PrepareRequest.model_validate(c.contract_examples()['PrepareRequest'])
    jobs=JobService(assets,lease_factory=lease_factory,preparations=preparations)
    try:
        with pytest.raises(PermissionError):jobs.submit('prepare',req)
        assert not jobs._jobs and not preparations.calls
        private[0]=False
        result=wait(jobs,jobs.submit('prepare',req).job_id)
        private[0]=True
        with pytest.raises(PermissionError):jobs.get(result.job_id)
        assert jobs.get(result.job_id,True).result.effective_private
    finally:jobs.close()


def test_cancel_waiting_prepare_never_calls_worker(tmp_path):
    import threading
    from modellab.fine_tuning import gpt2_contracts as c
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets,_,_,_=service(tmp_path);preparations=preparation_provider();entered=threading.Event();release=threading.Event()
    @contextmanager
    def held(**kwargs):
        entered.set();assert release.wait(3);kwargs['check_stop']();yield Lease()
    jobs=JobService(assets,lease_factory=held,preparations=preparations)
    try:
        req=c.PrepareRequest.model_validate(c.contract_examples()['PrepareRequest'])
        job=jobs.submit('prepare',req);assert entered.wait(3)
        jobs.stop(job.job_id);release.set()
        assert wait(jobs,job.job_id).status=='cancelled' and preparations.calls==0
    finally:release.set();jobs.close()


def test_replayed_preparation_read_does_not_hold_job_lock(tmp_path):
    import threading
    from modellab.fine_tuning import gpt2_contracts as c
    from modellab.fine_tuning.gpt2_jobs import JobService
    assets,_,_,_=service(tmp_path);preparations=preparation_provider()
    request=c.PrepareRequest.model_validate(c.contract_examples()['PrepareRequest'])
    jobs=JobService(assets,lease_factory=lease_factory,preparations=preparations)
    entered=threading.Event();release=threading.Event();active_done=threading.Event()
    replay=None;reader=None
    try:
        wait(jobs,jobs.submit('prepare',request).job_id)
        original=preparations.view
        def view(*args):
            entered.set();assert release.wait(3)
            return original(*args)
        preparations.view=view
        replay=threading.Thread(target=lambda:jobs.submit('prepare',request));replay.start()
        assert entered.wait(2)
        reader=threading.Thread(target=lambda:(jobs.active(),active_done.set()));reader.start()
        assert active_done.wait(.2),'replay view holds outer submit lock'
    finally:
        release.set()
        if replay:replay.join(3)
        if reader:reader.join(3)
        jobs.close()
