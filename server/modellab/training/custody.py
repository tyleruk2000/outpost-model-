"""Scheduler-issued pending custody; sealing proves no concrete owner ever existed.

This ledger does not reserve the model slot. Native construction still needs the
ordinary auxiliary/run lease. No filesystem absence or terminal status is proof.
"""
from dataclasses import dataclass
import os
import re
import threading
from uuid import UUID, uuid4


@dataclass(frozen=True)
class NoNativeWitness:
    """A sealed scheduler ledger proving no concrete native owner was registered."""
    _ledger: object
    _token: object

    def record(self, *, operation_id, kind, job_id, request_digest):
        """Bind a still-registered sealed witness to its immutable job identity."""
        from .worker import TrainingWorker
        ledger=self._ledger
        if type(ledger) is not PendingCustody or type(ledger.worker) is not TrainingWorker:raise ValueError('Concrete custody witness required')
        with ledger._lock:
            ledger._require_registered()
            if (ledger._witness is not self or self._token is not ledger._token
                    or not ledger._sealed or ledger._foreign_lease or ledger.ever_registered!=0
                    or (operation_id,kind,job_id,request_digest)!=(ledger.operation_id,ledger.kind,ledger.job_id,ledger.request_digest)):
                raise ValueError('No-native witness identity differs')
            return {'version':1,'kind':kind,'operation_id':operation_id,'record_kind':'job',
                'record_identity_sha256':request_digest,'generation':ledger.generation,
                'outcome':'sealed_without_native_owner','ever_registered':0,
                'registration_closed':True,'issuer':'modellab-scheduler-custody-v1'}


class PendingCustody:
    """Keep pending work visible until lease settlement and terminal publication."""
    def __init__(self,worker,operation_id,kind,job_id,request_digest):
        self.worker,self.operation_id,self.kind=worker,operation_id,kind
        self.job_id,self.request_digest=job_id,request_digest
        self.pid=os.getpid();self.generation=uuid4().hex
        self._lock=threading.Lock();self._owners=[];self.ever_registered=0
        self._sealed=False;self._foreign_lease=False;self._lease=None;self._token=object();self._witness=None
        self.cancelled=threading.Event();self.finished=threading.Event()

    def _require_registered(self):
        if self.pid!=os.getpid() or self.finished.is_set() or self.worker._pending_custody.get(self.operation_id) is not self:
            raise RuntimeError('Pending custody identity changed')

    def attach(self,lease,kind):
        """Attach this pending operation to its one actual scheduler lease."""
        with self._lock:
            self._require_registered()
            if self._sealed or self.cancelled.is_set() or self._lease is not None or kind!=self.kind:
                raise RuntimeError('Pending custody cannot acquire another lease')
            self._lease=lease

    def register_owner(self,lease,owner,callback):
        """Retain each owner before construction and count it permanently."""
        with self._lock:
            self._require_registered();lease.assert_active()
            if self._sealed or lease is not self._lease:
                raise RuntimeError('Custody registration is sealed')
            limit = {'admit':1, 'prepare':1, 'train':1, 'compare':2}.get(self.kind, 0)
            if not callable(callback) or len(self._owners) >= limit or any(item is owner for item,_ in self._owners):
                raise ValueError('Invalid custody registration')
            self._owners.append((owner,callback));self.ever_registered+=1

    def matches_lease(self,lease):
        """Check the exact concrete lease still holds this scheduler reservation."""
        from .auxiliary import AuxiliaryLease
        return (type(lease) is AuxiliaryLease and lease.worker is self.worker
                and lease is self._lease and lease.custody is self and lease.registered())

    def refuse_foreign_lease(self):
        """A mismatched factory cannot supply affirmative ledger evidence."""
        with self._lock:
            self._require_registered();self._foreign_lease=True;self._sealed=True

    def seal_no_native(self):
        """Permanently close registration; only zero-ever ledgers issue witnesses."""
        with self._lock:
            self._require_registered();self._sealed=True
            if self.ever_registered or self._foreign_lease:return None
            if self._witness is None:self._witness=NoNativeWitness(self,self._token)
            return self._witness

    def finish(self):
        """Retire bookkeeping only after sealed admission and actual lease exit."""
        with self.worker._changed:
            with self._lock:
                self._require_registered()
                if not self._sealed or (self._lease is not None and not self._lease.finished.is_set()):
                    raise RuntimeError('Pending custody has not finished')
                del self.worker._pending_custody[self.operation_id]
                self.finished.set();self.worker._changed.notify_all()


def issue(worker,*,operation_id,kind,job_id,request_digest):
    """Register bounded pending custody without taking the heavy training slot."""
    from .worker import TrainingWorker
    if type(worker) is not TrainingWorker:raise ValueError("Concrete scheduler required")
    if (not isinstance(operation_id,str) or str(UUID(operation_id))!=operation_id
            or kind not in {'scan','admit','prepare','train','compare'}
            or not isinstance(job_id,str) or not re.fullmatch('job_[0-9a-f]{32}',job_id)
            or not isinstance(request_digest,str) or not re.fullmatch('[0-9a-f]{64}',request_digest)):
        raise ValueError('Invalid pending custody identity')
    with worker._changed:
        if worker._closing or operation_id in worker._pending_custody or len(worker._pending_custody)>=1024:
            raise RuntimeError('Pending custody is unavailable')
        if (operation_id in worker._auxiliary_scans or
                worker._auxiliary is not None and worker._auxiliary.operation_id==operation_id):
            raise RuntimeError('Operation already has a lease')
        ticket=PendingCustody(worker,operation_id,kind,job_id,request_digest)
        worker._pending_custody[operation_id]=ticket
        return ticket
