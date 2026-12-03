"""Internal native-child custody across constructor and cleanup failures."""
from contextlib import nullcontext


class CleanupUnconfirmed(RuntimeError):
    """Keep the actual worker recoverable until its owner confirms cleanup."""
    def __init__(self,worker):
        super().__init__('native child cleanup unconfirmed; retain worker custody')
        self.worker=worker


def unsettled(worker):
    """A retained process, inherited slot or watchdog still needs its owner."""
    with getattr(worker,'_lifecycle_lock',nullcontext()):
        process=getattr(worker,'process',None)
        try:alive=process is not None and process.poll() is None
        except BaseException:return True
        thread=getattr(worker,'_watchdog_thread',None)
        return alive or getattr(worker,'lock_fd',None) is not None or (thread is not None and thread.is_alive())


def cleanup_owned(worker):
    if not unsettled(worker):return
    try:worker.abort()
    except BaseException as error:
        if unsettled(worker):raise CleanupUnconfirmed(worker) from error
        raise
    if unsettled(worker):raise CleanupUnconfirmed(worker)


def construct_owned(worker_type,*args,**kwargs):
    """Assign ownership before __init__, including when __init__ never returns."""
    worker=worker_type.__new__(worker_type)
    try:worker_type.__init__(worker,*args,**kwargs)
    except BaseException:
        # Raising cleanup failure preserves the constructor's exception chain.
        # The exception retains the instance if cleanup cannot be confirmed.
        cleanup_owned(worker)
        raise
    return worker
