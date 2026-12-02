"""Retain one managed catalogue owner until its real work has settled."""
import asyncio
import os
import threading
from contextlib import ExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar

from starlette.concurrency import run_in_threadpool as _run_in_threadpool
from starlette.responses import JSONResponse

from modellab import retention_admission as admission
from modellab.errors import LabError
from modellab.retention_runtime import _admit, _root_name, _unavailable, enrolled

_active = ContextVar("modellab_managed_work", default=None)
_INHERIT = object()


def _closed():
    return LabError("retention_closed", "This managed lab has closed.",
                    "Connect to the current running lab.", status=409)


class _Work:
    """One admitted use, which may finish after its caller has returned."""

    def __init__(self, host):
        self.host = host
        self.resources = ExitStack()

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)

    def close(self):
        self.host.release(self)


class Host:
    """Keep the host lease across service startup, requests and real work lifetimes."""

    def __init__(self, root, lease):
        self.root = root
        self._lease = lease
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._closed = False
        self._quiescing = False
        self._quiescence_ended = threading.Event()
        self._quiescence_ended.set()
        self._started = False
        self._work = set()

    def verify(self):
        """Require the elected catalogue and its coordination files to remain bound."""
        try:
            self._lease._check()
        except (admission.AdmissionUnavailable, OSError) as error:
            raise _unavailable() from error

    @contextmanager
    def folder(self, *parts):
        """Open children of the physically elected catalogue for an active operation."""
        self.verify()
        folder = self._lease._domain.root
        with ExitStack() as children:
            for part in parts:
                folder = children.enter_context(folder.folder(part))
            yield folder
        self.verify()

    def exclusive(self):
        """Obtain exclusive external-reader admission for one maintenance operation."""
        return _admit(self.root, lambda _: self._lease.exclusive())

    def reserve(self):
        """Reserve one root use before handing it to a worker."""
        if self._pid != os.getpid():
            raise _closed()
        parent = _active.get()
        with self._lock:
            inherited = parent is not None and parent in self._work
            if self._quiescing or (self._closed and not inherited):
                raise _closed()
            work = _Work(self)
            self._work.add(work)
        try:
            self.verify()
        except BaseException:
            work.close()
            raise
        return work

    def release(self, work):
        """Finish exactly one use and release the owner when its last work is done."""
        if self._pid != os.getpid():
            return
        with self._lock:
            if work not in self._work:
                return
            self._work.remove(work)
            release = self._closed and not self._work
        try:
            work.resources.close()
        finally:
            if release:
                self._lease.close()

    @contextmanager
    def active(self):
        """Use this host synchronously until the guarded body actually returns."""
        work = self.reserve()
        try:
            with work.activate():
                yield
        finally:
            work.close()

    def start(self):
        """Begin the one service lifetime owned by this construction."""
        with self._lock:
            if self._closed or self._started:
                raise _closed()
            self._started = True

    def close(self, *, unstarted=False):
        """Stop admitting work, retaining ownership until all existing uses return."""
        with self._lock:
            if self._closed:
                return
            if unstarted and self._started:
                raise LabError("retention_busy", "This lab has an active lifespan.", status=409)
            self._closed = True
            release = not self._work
        if release:
            self._lease.close()

    @asynccontextmanager
    async def teardown(self):
        """Close ordinary admission and let an already admitted reset settle first."""
        with self._lock:
            if self._closed:
                raise _closed()
            self._closed = True
            work = _Work(self)
            self._work.add(work)
        try:
            with work.activate():
                await asyncio.to_thread(self._quiescence_ended.wait)
                self.verify()
                yield
        finally:
            work.close()

    @contextmanager
    def quiesce(self):
        """Temporarily stop new admissions while this request gets exclusive use."""
        from modellab.reset_data import busy

        own = _active.get()
        with self._lock:
            if self._closed or self._quiescing or self._work != {own}:
                raise busy()
            self._quiescing = True
            self._quiescence_ended.clear()
        try:
            with self.exclusive():
                yield
        finally:
            with self._lock:
                self._quiescing = False
                self._quiescence_ended.set()

    def owns(self, work):
        """Check that a copied context still represents an actual admitted use."""
        if self._pid != os.getpid():
            return False
        with self._lock:
            return work in self._work


def elect(data_dir):
    """Open an explicitly enrolled managed root before any eager recovery."""
    root = _root_name(data_dir)
    if not enrolled(root):
        return None
    return Host(root, _admit(root, admission.owner))


@contextmanager
def constructing(host):
    """Roll back election if eager construction or exclusive recovery fails."""
    if host is None:
        yield
        return
    try:
        with host.active(), host.exclusive():
            yield
    except BaseException:
        host.close()
        raise


def current(data_dir=None):
    """The host of the active managed operation, optionally requiring the named root."""
    work = _active.get()
    if work is None or not work.host.owns(work):
        return None
    if data_dir is not None and work.host.root != _root_name(data_dir):
        return None
    return work.host


def keep_for_work(host, close):
    """Release one in-process resource when the actual admitted operation returns."""
    work = _active.get()
    with host._lock:
        if host._pid != os.getpid() or work not in host._work:
            raise _closed()
        work.resources.callback(close)


def start_thread(thread, *, host=_INHERIT):
    """Reserve before dispatch and release on the real target's return."""
    if host is _INHERIT:
        host = current()
    if host is None:
        thread.start()
        return
    work = host.reserve()
    run = thread.run

    def run_owned():
        try:
            with work.activate():
                run()
        finally:
            thread.run = run
            work.close()

    thread.run = run_owned
    try:
        thread.start()
    except BaseException:
        if thread.ident is None:
            thread.run = run
            work.close()
        raise


def retain_child(process):
    """Keep an admitted owner if a stopped child has not yet actually exited."""
    host = current()
    if host is None or not process.is_alive():
        return
    waiter = threading.Thread(target=process.join, name="managed-child-reaper", daemon=True)
    try:
        start_thread(waiter, host=host)
    except BaseException:
        # The caller still holds its own admission. Do not release it on a
        # failed attempt to hand off the child's actual lifetime.
        process.join()
        raise


async def to_thread(function, *args, **kwargs):
    """Keep owner admission through an asyncio worker's actual return."""
    return await _offload(asyncio.to_thread, function, args, kwargs)


async def run_in_threadpool(function, *args, **kwargs):
    """Keep owner admission through a Starlette worker's actual return."""
    return await _offload(_run_in_threadpool, function, args, kwargs)


async def _offload(dispatch, function, args, kwargs):
    host = current()
    if host is None:
        return await dispatch(function, *args, **kwargs)

    work = host.reserve()
    lock = threading.Lock()
    claimed = False
    cancelled = False

    def run_owned():
        nonlocal claimed
        with lock:
            if cancelled:
                return None
            claimed = True
        try:
            with work.activate():
                return function(*args, **kwargs)
        finally:
            work.close()

    try:
        task = asyncio.create_task(dispatch(run_owned))
    except BaseException:
        work.close()
        raise
    task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    try:
        return await asyncio.shield(task)
    finally:
        with lock:
            if not claimed:
                # A dispatch can fail before starting a worker, or return
                # before a scheduled callback has entered it. Fence that
                # callback before giving up the host reservation.
                cancelled = True
                work.close()


class HostMiddleware:
    """Reserve root-using foreground requests through response or stream completion."""

    def __init__(self, app, host):
        self.app = app
        self.host = host

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or scope.get("path") == "/api/events":
            return await self.app(scope, receive, send)
        try:
            work = self.host.reserve()
        except LabError as error:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1013})
            response = JSONResponse({"error": {"code": error.code, "message": error.message, "hint": error.hint}},
                                    status_code=error.status)
            return await response(scope, receive, send)
        async def serve():
            with work.activate():
                await self.app(scope, receive, send)

        def settled(task):
            work.close()
            if not task.cancelled():
                task.exception()

        try:
            task = asyncio.create_task(serve())
        except BaseException:
            work.close()
            raise
        task.add_done_callback(settled)
        # Cancelling the caller does not settle a synchronous endpoint that is
        # still in its worker thread. The actual ASGI task owns this ticket.
        await asyncio.shield(task)
