"""Passive product composition with current operator authority and shared custody.

Configuration authorises only its named sources; it never opens their contents.
An approval file is operator supplied and must match the frozen production policy.
Neither configuration nor this factory activates a model or approves a fixture.
"""
import os

from modellab.errors import LabError
from modellab import retention_host
from modellab.tuning.chat_ownership import assert_jobs_settled

from .gpt2_assets import AssetService, GuardedExecutor, Permission, digest
from .gpt2_jobs import JobService
from .gpt2_prepare_jobs import PreparationJobs


def open_services(data_dir, worker, bus, *, host=None, acceptance=None):
    """Bind passive assets and explicit jobs to this app's concrete scheduler."""
    if acceptance is not None:
        from pathlib import Path
        from .gpt2_activation import IsolatedAcceptance
        if (type(acceptance) is not IsolatedAcceptance or Path(data_dir)!=acceptance.data_dir
                or Path(worker.data_dir)!=acceptance.data_dir):
            raise ValueError('Acceptance services must use the exact disposable root')
        acceptance.recheck()
    executor = GuardedExecutor(approval_file=os.environ.get('MODELLAB_GPT2_APPROVAL_FILE'),
                               production_lease_verifier=worker.verifies_auxiliary_lease, acceptance=acceptance)
    assets = AssetService(data_dir, policy_revision=executor.trusted_policy_revision(), executor=executor)

    def permission(source_id):
        sources, revision = assets._config()
        source = sources.get(source_id)
        return Permission(source is not None,
                          digest({'configuration': revision, 'source_id': source_id}),
                          source.private if source is not None else False)

    def reconciled(_info):
        try:
            assert_jobs_settled(data_dir)
            return True
        except (LabError, OSError, ValueError, RuntimeError):
            return False

    def lease_factory(*, operation_id, kind, check_stop):
        # Before every kind, including scans; never exclude the current operation.
        # A queued, checked no-child record is accepted by the shared guard.
        assert_jobs_settled(data_dir)
        return worker.auxiliary_job(operation_id=operation_id, kind=kind, check_stop=check_stop)

    assets.permission = permission
    preparations = PreparationJobs(assets, lease_verifier=worker.verifies_auxiliary_lease)
    jobs = JobService(assets, lease_factory=lease_factory, ownership_reconciled=reconciled, preparations=preparations, custody_factory=worker.pending_job_custody,
                      notify=bus.publish,
                      start_thread=lambda thread: retention_host.start_thread(thread, host=host))
    from .gpt2_training import Gpt2RunService
    from .gpt2_comparison import ComparisonJobs
    runs = Gpt2RunService(data_dir, assets, worker)
    jobs.comparisons = ComparisonJobs(runs, lease_verifier=worker.verifies_auxiliary_lease)
    worker.gpt2_runs = runs
    return assets, jobs


def close_services(assets, jobs):
    """Keep asset handles owned if job teardown cannot be confirmed."""
    jobs.close()
    assets.close()
