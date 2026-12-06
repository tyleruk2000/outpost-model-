"""Explicit auxiliary ownership of the existing training slot.

Native callbacks only inspect an issued lease. They never acquire the training
condition or scan files. Custody predicates run outside that condition too.
"""
from contextlib import contextmanager
import os
import threading

from modellab.errors import LabError


class AuxiliaryLease:
    """An issued model-slot or scan reservation retaining its native owners."""
    def __init__(self, worker, operation_id, *, heavy, kind=None):
        self.worker = worker
        self.operation_id = operation_id
        self.heavy = heavy
        self.pid = os.getpid()
        self.cancelled = threading.Event()
        self.finished = threading.Event()
        self.custody = worker._pending_custody.get(operation_id)
        if self.custody is not None:self.custody.attach(self,kind)
        self._owners = self.custody._owners if self.custody is not None else []
        self._confirmed = False

    def registered(self):
        """Read this process's exact current reservation without taking a lock."""
        return (not self.finished.is_set() and self.pid == os.getpid()
                and (self.worker._auxiliary is self if self.heavy else
                     self.worker._auxiliary_scans.get(self.operation_id) is self))

    def assert_active(self):
        """Refuse new work after cancellation, shutdown or ownership release."""
        if not self.registered() or self.cancelled.is_set() or self.worker._closing:
            raise RuntimeError('Auxiliary lease is no longer active')

    assert_owned = assert_active

    def register_owner(self, owner, settled_callback):
        """Retain an owner before construction and its trusted cleanup predicate."""
        self.assert_active()
        if self.custody is not None:
            self.custody.register_owner(self,owner,settled_callback)
            self._confirmed = False
            return
        if not callable(settled_callback) or any(item is owner for item, _ in self._owners):
            raise ValueError('Invalid auxiliary custody registration')
        self._confirmed = False
        self._owners.append((owner, settled_callback))

    def _settled(self):
        try:
            return all(check() is True for _, check in self._owners)
        except BaseException:
            return False

    def confirm_teardown(self):
        """Confirm every registered owner has settled, even after cancellation."""
        # Cancellation revokes work, never the caller's ability to finish cleanup.
        if not self.registered() or not self._settled():
            raise RuntimeError('Auxiliary custody is not settled')
        self._confirmed = True

    def release(self):
        """Release confirmed custody once, then offer the slot to queued runs."""
        if self.finished.is_set():
            return
        if not self._confirmed or not self._settled():
            raise RuntimeError('Auxiliary custody has not been confirmed')
        worker = self.worker
        with worker._changed:
            if not self.registered():
                raise RuntimeError('Auxiliary ownership changed')
            if self.heavy:
                worker._auxiliary = None
            else:
                del worker._auxiliary_scans[self.operation_id]
            self.finished.set()
            worker._changed.notify_all()
        if self.heavy:
            worker._hand_over_in_background()


@contextmanager
def operation(worker, operation_id, cancelled, *, heavy=True, kind=None):
    """Reserve the shared slot or scan lifetime without jumping queued runs."""
    if not isinstance(operation_id, str) or not operation_id or len(operation_id) > 128:
        raise ValueError('Invalid auxiliary operation identity')
    if cancelled():
        raise InterruptedError('Auxiliary operation cancelled')
    with worker._changed:
        if (worker._closing or operation_id in worker._auxiliary_scans
                or (worker._auxiliary is not None and worker._auxiliary.operation_id == operation_id)
                or (heavy and worker._busy())):
            raise LabError('training_busy', 'The shared training slot is busy or closing.',
                           'Wait for existing work to finish, then try again.', status=409)
        lease = AuxiliaryLease(worker, operation_id, heavy=heavy, kind=kind)
        if heavy:
            worker._auxiliary = lease
        else:
            worker._auxiliary_scans[operation_id] = lease
    try:
        if cancelled():
            raise InterruptedError('Auxiliary operation cancelled')
        if heavy:
            from modellab.tuning.chat_ownership import assert_jobs_settled
            assert_jobs_settled(worker.data_dir)
    except BaseException:
        # No caller has received the lease, so no native owner can exist yet.
        lease.confirm_teardown()
        lease.release()
        raise
    try:
        yield lease
    finally:
        lease.release()


@contextmanager
def job(worker, *, operation_id, kind, check_stop):
    """Bind an admitted job's identity and cancellation to the shared worker."""
    # 'train' is own-examples Qwen training; 'export' is the chat model export's
    # merge and convert children. Both hold the heavy slot like preparation.
    if kind not in {'scan', 'import', 'admit', 'prepare', 'train', 'compare', 'export'}:
        raise ValueError('Unknown auxiliary job kind')
    def cancelled():
        check_stop()
        return False
    with operation(worker, operation_id, cancelled, heavy=kind not in {'scan', 'import'}, kind=kind) as lease:
        yield lease


def verifies(worker, lease):
    """Accept only this worker's exact active lease for model work."""
    if type(lease) is not AuxiliaryLease or lease.worker is not worker or not lease.heavy:
        return False
    try:
        lease.assert_active()
    except RuntimeError:
        return False
    return True
