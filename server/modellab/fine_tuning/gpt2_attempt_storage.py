"""Bounded metadata-only accounting across one run attempt and its saved states."""
from contextlib import ExitStack
import os
import stat
import threading
from pathlib import Path
from uuid import UUID
from .gpt2_assets import HeldDirectory

JOB_BYTES=2*1024**3
TEMPORARY_BYTES=1024**3
MAX_ENTRIES=4096
MAX_DEPTH=12


def _identity(node):
    return node.st_dev,node.st_ino,node.st_mode,node.st_uid,node.st_gid


def _tree(fd, entries, *, temporary, depth=0):
    if depth>MAX_DEPTH:raise ValueError('GPT-2 attempt storage depth exceeds bound')
    total=scratch=0
    with os.scandir(fd) as names:
        for item in names:
            entries[0]+=1
            if entries[0]>MAX_ENTRIES:raise ValueError('GPT-2 attempt storage entries exceed bound')
            try:before=os.stat(item.name,dir_fd=fd,follow_symlinks=False)
            except FileNotFoundError:continue  # An atomic child scratch-file rename.
            is_temp=temporary or item.name.startswith('.') or item.name=='cache'
            if stat.S_ISDIR(before.st_mode):
                child=os.open(item.name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
                try:
                    if _identity(before)!=_identity(os.fstat(child)):raise ValueError('Attempt directory changed')
                    size,temp=_tree(child,entries,temporary=is_temp,depth=depth+1)
                    if _identity(before)!=_identity(os.stat(item.name,dir_fd=fd,follow_symlinks=False)):
                        raise ValueError('Attempt directory changed')
                    total+=size;scratch+=temp
                finally:os.close(child)
            elif stat.S_ISREG(before.st_mode):
                # Native exclusive publication briefly has two names for one inode.
                # Count each entry conservatively; this scanner grants no read authority.
                total+=before.st_size
                if is_temp:scratch+=before.st_size
            else:raise ValueError('Unsafe attempt storage entry')
    return total,scratch


class AttemptStorage:
    """Pin the whole work operation and run output tree to its live run lease."""
    def __init__(self,lease,operation_path,run_path):
        from modellab.training.gpt2_ownership import Gpt2RunLease
        if type(lease) is not Gpt2RunLease:raise ValueError('Concrete run lease required')
        lease.assert_active()
        operation_path,run_path=Path(operation_path),Path(run_path)
        bound=getattr(lease,'_operation_identity',None)
        if (not operation_path.is_absolute() or not run_path.is_absolute() or '..' in operation_path.parts or '..' in run_path.parts
                or operation_path.parent.name!='gpt2-work' or str(UUID(operation_path.name))!=operation_path.name
                or run_path.name!='gpt2' or run_path.parent.name!=lease.run_id or run_path.parent.parent.name!='runs'
                or operation_path.parent.parent!=run_path.parents[2]
                or operation_path.parent.parent!=Path(lease.worker.data_dir)
                or run_path!=Path(lease.worker.store.root)/lease.run_id/'gpt2'
                or bound is None or bound['operation_id']!=operation_path.name):
            raise ValueError('Attempt storage roots differ from owned run')
        self.lease=lease;self._lock=threading.RLock();self._held=ExitStack()
        self.peak_job_bytes=self.peak_temporary_bytes=0
        try:
            self.operation=self._held.enter_context(HeldDirectory(operation_path))
            self.run=self._held.enter_context(HeldDirectory(run_path))
            self.check()
        except BaseException:self.close();raise

    def check(self,*,extra_work=0,extra_saved=0):
        """Refuse actual totals or an incoming allocation before bytes are written."""
        if any(type(n) is not int or n<0 for n in (extra_work,extra_saved)):
            raise ValueError('Invalid attempt reservation')
        with self._lock:
            self.lease.assert_active()
            if (self.operation.path.parent.parent!=Path(self.lease.worker.data_dir)
                    or self.run.path!=Path(self.lease.worker.store.root)/self.lease.run_id/'gpt2'):
                raise ValueError('Attempt scheduler roots changed')
            self.operation.recheck();self.run.recheck()
            entries=[0]
            work,work_temp=_tree(self.operation.fd,entries,temporary=True)
            saved,saved_temp=_tree(self.run.fd,entries,temporary=False)
            self.operation.recheck();self.run.recheck();self.lease.assert_active()
            total=work+saved;temporary=work_temp+saved_temp
            self.peak_job_bytes=max(self.peak_job_bytes,total)
            self.peak_temporary_bytes=max(self.peak_temporary_bytes,temporary)
            for measure,used,limit in (('job_bytes',total,JOB_BYTES),('temporary_bytes',temporary,TEMPORARY_BYTES)):
                if used+extra_work+extra_saved>limit:
                    error=ValueError('GPT-2 whole-attempt storage budget exceeded')
                    error.gpt2_reason={'cause':'storage','measure':measure,'limit_bytes':limit,'observed_bytes':used+extra_work+extra_saved}
                    raise error
            return {'job_bytes':total,'temporary_bytes':temporary,'peak_job_bytes':self.peak_job_bytes,
                    'peak_temporary_bytes':self.peak_temporary_bytes}

    def close(self):
        """Release only accounting descriptors; never delete saved or work data."""
        self._held.close()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def require_plan_budget(*,bundle_bytes,preparation_bytes,checkpoint_bytes,goal):
    """Reserve retained outputs and one active segment without weakening caps."""
    if any(type(n) is not int or n<0 for n in (bundle_bytes,preparation_bytes,checkpoint_bytes,goal)) or not 1<=goal<=40:
        raise ValueError('Invalid attempt plan')
    # Terminal evidence allowance per segment; checkpoint sources are retained.
    evidence=(goal+1)*(4*1024**2+128*1024)
    work=bundle_bytes+preparation_bytes+checkpoint_bytes*(goal+4)+evidence
    saved=preparation_bytes+checkpoint_bytes*(goal+1)
    if work>TEMPORARY_BYTES or work+saved>JOB_BYTES:
        raise ValueError('GPT-2 whole-attempt planned storage exceeds budget')
    return {'job_bytes':work+saved,'temporary_bytes':work}
