"""Run-generation custody across preparation, training and confirmed publication.

Health checks are lock-free. Settlement predicates run outside the worker condition;
only an exact confirmed generation can be released for the next queued run.
"""
from dataclasses import dataclass
import json
import math
import os
import re
import threading
from uuid import UUID, uuid4

from modellab.fine_tuning.gpt2_assets import HeldDirectory, read_metadata, strict_json, digest, worker_unsettled


class Gpt2RunLease:
    """An ordinary run reservation; never a second auxiliary scheduler slot."""

    def __init__(self, worker, run_id, generation):
        self.worker, self.run_id, self.generation = worker, run_id, generation
        self.pid = os.getpid()
        self.phase = 'preparing'
        self.revoked = threading.Event()
        self.finished = threading.Event()
        self.owners = []
        self._settlements = []
        self._confirmed = False
        self._registration_lock = threading.Lock()
        self._registration_closed = False
        self._ever_registered = 0
        self._no_native_witness = None
        self._receipt_generation = uuid4().hex
        self._operation_identity = None

    @classmethod
    def claim(cls, worker, run_id, generation):
        """Issue under the condition only to the exact current ordinary claim."""
        if (not re.fullmatch('[0-9a-f]{12}', run_id) or worker._gpt2_lease is not None
                or worker._starting != run_id or worker._starting_token is not generation):
            raise RuntimeError('GPT-2 run generation cannot be claimed')
        value = cls(worker, run_id, generation)
        worker._gpt2_lease = value
        return value

    def registered(self):
        """Read exact ownership without locking or invoking an owner callback."""
        return (self.pid == os.getpid() and not self.finished.is_set()
                and self.worker._gpt2_lease is self
                and ((self.phase == 'preparing' and self.worker._starting == self.run_id
                      and self.worker._starting_token is self.generation)
                     or (self.phase == 'running' and self.worker._run_id == self.run_id)))

    def assert_active(self):
        """Refuse work for a stale or forced-cancelled generation."""
        if not self.registered() or self.revoked.is_set():
            raise RuntimeError('GPT-2 run ownership is no longer active')

    def transfer_running(self):
        """Transfer under the condition before clearing the preparation claim."""
        self.assert_active()
        if self.worker._run_id != self.run_id:
            raise RuntimeError('GPT-2 running identity differs')
        self.phase = 'running'

    def revoke(self):
        """Revoke future work without revoking cleanup authority."""
        self.revoked.set()

    def register_owner(self, owner, settled_callback):
        """Retain the actual object before its constructor can allocate a child."""
        with self._registration_lock:
            self.assert_active()
            if self._registration_closed:
                raise RuntimeError('GPT-2 owner registration is closed')
            if not callable(settled_callback) or len(self.owners) >= 41 or any(item is owner for item, _ in self.owners):
                raise ValueError('GPT-2 ownership registration differs')
            self._confirmed = False
            self._ever_registered += 1
            self.owners.append((owner, settled_callback))

    def bind_operation(self, execution, record):
        """Pin the immutable operation before its first on-disk run record."""
        with self._registration_lock:
            self.assert_active()
            if (getattr(self, 'execution', None) is not execution
                    or self._registration_closed or self._operation_identity is not None
                    or record.get('run_id') != self.run_id or record.get('phase') != 'queued'
                    or str(UUID(record['operation_id'])) != record['operation_id']):
                raise ValueError('Run operation custody differs')
            self._operation_identity = json.loads(json.dumps(record))

    def seal_no_native(self):
        """Close registration atomically; only zero-ever owners can attest absence."""
        with self._registration_lock:
            if not self.registered():
                raise RuntimeError('GPT-2 generation changed')
            self._registration_closed = True
            if self._ever_registered or self.owners:
                return None
            if self._no_native_witness is None:
                from modellab.fine_tuning.gpt2_run_no_native import RunNoNativeWitness
                self._no_native_witness = RunNoNativeWitness(self)
            return self._no_native_witness

    def _owner_settled(self, owner):
        for item, check in self.owners:
            if item is owner:
                try:
                    return check() is True and not worker_unsettled(owner)
                except BaseException:
                    return False
        return False

    def confirm_teardown(self):
        """Confirm all native owners outside the worker condition, even revoked."""
        if not self.registered():
            raise RuntimeError('GPT-2 generation changed')
        try:
            settled = all(check() is True and not worker_unsettled(owner) for owner, check in self.owners)
        except BaseException:
            settled = False
        if not settled:
            raise RuntimeError('GPT-2 custody is not settled')
        self._confirmed = True

    def release(self):
        """Release only this confirmed generation; claim/run state is caller-owned."""
        if self.finished.is_set():
            return
        if not self._confirmed:
            raise RuntimeError('GPT-2 custody has not been confirmed')
        self.confirm_teardown()
        with self.worker._changed:
            if not self.registered():
                raise RuntimeError('GPT-2 generation changed')
            self.worker._gpt2_lease = None
            self.finished.set()
            self.worker._changed.notify_all()

    def settle_segment(self, owner, operation_id, identity):
        """Issue a live-generation attestation only for actual clean native exit."""
        self.assert_active()
        if not self._owner_settled(owner):
            raise RuntimeError('GPT-2 segment custody is not settled')
        if str(UUID(operation_id)) != operation_id or identity.get('run_id') != self.run_id:
            raise ValueError('GPT-2 segment identity differs')
        value = SegmentSettlement(self, owner, operation_id, json.loads(json.dumps(identity)))
        self._settlements.append(value)
        try:
            value.require_clean(self.run_id, operation_id, identity['source_revision'], identity['guard_revision'])
        except BaseException:
            self._settlements.remove(value)
            raise
        return value


@dataclass(frozen=True, eq=False)
class SegmentSettlement:
    """Concrete process-backed attestation, valid only while its run remains owned."""
    lease: Gpt2RunLease
    owner: object
    operation_id: str
    identity: dict

    def require_clean(self, run_id, operation_id, source_revision, guard_revision):
        """Recheck actual child/lock/watchdog and bounded terminal evidence."""
        lease, owner = self.lease, self.owner
        if type(lease) is not Gpt2RunLease:
            raise RuntimeError('A concrete GPT-2 run lease is required')
        lease.assert_active()
        if (not any(value is self for value in lease._settlements)
                or not lease._owner_settled(owner) or owner.process is None
                or owner.process.poll() != 0 or owner.stop_reason is not None
                or run_id != lease.run_id or operation_id != self.operation_id
                or self.identity.get('source_revision') != source_revision
                or self.identity.get('guard_revision') != guard_revision
                or owner.source_revision != source_revision
                or owner.operation.get('training') != self.identity):
            raise RuntimeError('GPT-2 clean segment ownership differs')
        with HeldDirectory(owner.job) as folder:
            raw = read_metadata(folder, 'supervisor.json', 4 * 1024 * 1024)
        receipt = strict_json(raw)
        if (receipt.get('child_exit_confirmed') is not True
                or type(receipt.get('return_code')) is not int or receipt['return_code'] != 0
                or receipt.get('stop_reason') is not None
                or receipt.get('source_revision') != source_revision
                or receipt.get('profile_revision') != owner.profile_revision
                or receipt.get('session_budget') != owner.session_budget.as_dict()):
            raise RuntimeError('GPT-2 terminal supervisor evidence differs')
        if (type(owner.process.pid) is not int or owner.process.pid <= 0
                or type(owner.creation_time) not in (int, float) or not math.isfinite(owner.creation_time) or owner.creation_time <= 0):
            raise RuntimeError('GPT-2 process identity differs')
        # The child's own sandbox check (ProductWorker.probe, taken before any work):
        # every refusal must be exactly True, as for admission, preparation and comparison.
        probe = getattr(owner, 'probe', None)
        guard = probe.get('guard') if isinstance(probe, dict) else None
        if (not isinstance(guard, dict) or set(guard) != {'outside_read_refused', 'outside_write_refused', 'network_refused'}
                or any(value is not True for value in guard.values())):
            raise RuntimeError('GPT-2 segment sandbox check was not confirmed')
        lease.assert_active()
        return {'version': 2, 'guard': dict(guard), 'pid': owner.process.pid, 'process_created_at': owner.creation_time,
                'lock_released': True, 'watchdog_joined': True, 'constructor_complete': True,
                'child_exit_confirmed': True, 'return_code': 0, 'stop_reason': None,
                'run_id': run_id, 'operation_id': operation_id, 'source_revision': source_revision,
                'guard_revision': guard_revision, 'profile_revision': owner.profile_revision,
                'session_budget': receipt['session_budget'], 'supervisor_revision': digest(receipt)}
