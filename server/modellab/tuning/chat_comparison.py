"""Owned post-training comparison publication and passive status projection."""
from __future__ import annotations

import logging
from typing import Literal
from modellab.downloads.safefs import CompletedFile, Folder
from modellab.errors import LabError
from . import chat_lesson_contract as c
from . import chat_evaluation as evaluation
from .chat_assets import read_receipt
from .chat_comparison_status import comparison_status
from .chat_results import publish_comparison, read_envelope

logger = logging.getLogger(__name__)
STATE = 'chat-comparison-state.json'


class Phase(c.Strict):
    version: Literal[1] = 1
    run_id: c.RunId
    identity: c.RunIdentity
    checkpoint_revision: c.Digest
    phase: Literal['base', 'tuned', 'measured', 'published', 'stopped', 'failed']
    status: Literal['running', 'complete', 'incomplete', 'unavailable']
    reason: c.Text | None


def _state(ctx, saved, phase, status, reason=None):
    value = Phase(run_id=ctx.run.id, identity=ctx.chat_inputs.identity,
                  checkpoint_revision=saved.revision, phase=phase, status=status, reason=reason)
    with Folder.anchored(ctx.store.root/ctx.run.id) as folder:
        folder.write(STATE, value.model_dump_json().encode(), durable=True, strict=True)
    current = ctx.store.get(ctx.run.id, measure=False, recover_placed=False)
    # The ordinary training status need not change for saved comparison data to change.
    ctx.chat_service.worker.bus.publish({'type':'run.status', 'run_id':ctx.run.id,
        'status':current.status, 'error':current.error, 'comparison_phase':phase,
        'comparison_status':status})


def finish_comparison(ctx, receipt, saved, *, training):
    """Called only after training reap, while the shared training slot is still owned."""
    from .chat_run import recorded_inputs, JOBS
    from .chat_saved import read_saved
    service = ctx.chat_service
    if not training.closed or service.worker.active_run_id != ctx.run.id:
        raise LabError('chat_comparison_ownership', 'Comparison needs the owned queue slot and a reaped training child.', status=409)
    owned = []
    operation = object()
    with service._lock:
        service._active.add(operation)

    def stopped():
        # Native watchdogs must not acquire the worker condition or wait for pause.
        # The driver acknowledges normal Stop through should_stop after unwinding.
        if service._closed.is_set() or ctx._chat_force_stop.is_set() or service.worker._stop_requested:
            raise InterruptedError('Comparison stopped')

    def phase_changed(phase):
        stopped()
        ctx.wait_if_paused()
        stopped()
        _state(ctx, saved, phase, 'running', 'The saved base and tuned model replies are being compared.')

    def factory(*args, **kwargs):
        child = service.allocate_evaluation(*args, **kwargs)
        owned.append(child)
        return child

    try:
        stopped()
        envelope = evaluation.evaluate_comparison(receipt, ctx.run.id, ctx.chat_inputs.identity, saved,
            job_parent=service.data_dir/JOBS, check_stop=stopped, phase_changed=phase_changed,
            worker_factory=factory)
        status, reason = comparison_status(envelope)

        def recheck():
            stopped()
            current = ctx.store.get(ctx.run.id, measure=False, recover_placed=False)
            if recorded_inputs(current.config) != ctx.chat_inputs:
                raise ValueError('The run inputs changed before comparison publication')
            current_saved = read_saved(ctx.store, current, 12, revision=saved.revision)
            if current_saved.handle.identity != saved.handle.identity:
                raise ValueError('The final saved checkpoint was replaced')
            evaluation.recheck_comparison_inputs(receipt, saved, envelope, stopped)
            stopped()

        publish_comparison(ctx.store.root/ctx.run.id, envelope, recheck)
        _state(ctx, saved, 'published', status, reason)
    except InterruptedError:
        _state(ctx, saved, 'stopped', 'incomplete', 'Comparison stopped; the verified training saves are retained.')
        raise
    except Exception:
        logger.exception('Comparison for %s could not be published', ctx.run.id)
        _state(ctx, saved, 'failed', 'incomplete', 'Comparison could not be verified; the training saves are retained.')
    finally:
        # Accepted evaluator cleanup plus the service's retained references are both required.
        for child in owned:
            service.reap_native(child)
        with service._lock:
            service._active.discard(operation)


def _read_phase(directory):
    from .chat_saved import parse
    with Folder.anchored(directory) as folder:
        handle = CompletedFile.capture(folder, STATE)
        if not 0 < handle.size <= c.MAX_RECEIPT_BYTES:
            raise ValueError('comparison phase byte bound')
        with handle.open() as stream:
            value = Phase.model_validate(parse(stream.read(c.MAX_RECEIPT_BYTES+1)))
        handle.check(folder.lstat(STATE))
        return value


def saved_comparison(store, run):
    """Return available evidence or an honest phase/refusal; never execute inference."""
    from .chat_run import recorded_inputs
    from .chat_saved import read_saved
    identity = recorded_inputs(run.config).identity
    directory = store.root/run.id
    try:
        with Folder.anchored(directory) as folder:
            exists = folder.lstat('comparison.json') is not None
        if exists:
            saved = read_saved(store, run, 12)
            receipt = read_receipt(store.root.parent)
            with Folder.anchored(directory) as folder:
                original = CompletedFile.capture(folder, 'comparison.json')
                response = evaluation.read_verified_comparison(directory, receipt, run.id, identity, saved)
                envelope = read_envelope(directory)
                original.check(folder.lstat('comparison.json'))
            if response.result is None or response.result.model_dump(mode='json') != envelope['comparison']:
                raise ValueError('The saved comparison changed during reading')
            status, reason = comparison_status(envelope)
            return response, status, reason
        try:
            phase = _read_phase(directory)
        except FileNotFoundError:
            reason = 'No comparison has been saved for this run yet.'
            return c.ComparisonResponse(run_id=run.id, status='pending', reason=reason, result=None), 'pending', reason
        if phase.run_id != run.id or phase.identity != identity:
            raise ValueError('The saved comparison phase belongs to another run')
        saved = read_saved(store, run, 12, revision=phase.checkpoint_revision)
        if phase.status == 'running' and run.status in ('running', 'paused'):
            return c.ComparisonResponse(run_id=run.id, status='running', reason=phase.reason, result=None), 'running', phase.reason
        reason = phase.reason if phase.status in ('incomplete', 'unavailable') else 'Comparison was interrupted before a verified result was saved.'
        return c.ComparisonResponse(run_id=run.id, status='failed', reason=reason, result=None), 'incomplete', reason
    except (OSError, ValueError, TypeError, KeyError, LabError):
        # The same words for damage and for a lock change: a comparison saved by older
        # comparison or device-check code fails its identity check (lab-cug). It is kept
        # as it was; only a run that reaches update 12 makes another.
        reason = ('The saved comparison or its dependencies could not be verified against the '
                  'lab’s current code, installed tools and model files: a comparison saved by older '
                  'code no longer reads. Training saves remain separate. A run that reaches update 12 '
                  'makes a new comparison.')
        return c.ComparisonResponse(run_id=run.id, status='failed', reason=reason, result=None), 'unavailable', reason
