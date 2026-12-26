"""Off-loop prompt observation with a cooperative stop and a thread-owned lease."""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager, ExitStack
from threading import Event, Lock
from time import monotonic

from modellab.catalogue.owner import run_in_threadpool

from modellab.errors import LabError
from modellab.inspect.model_prompt_forward import PromptCalculation
from modellab.inspect.model_prompt_generation import GenerationCalculation
from modellab.inspect.model_prompt_scoring import MatchedScoreCalculation, ScoreMatched
from modellab.inspect.model_prompt_types import GeneratePrompt, ObservePrompt

DEADLINE_SECONDS = 15.0

type StopCheck = Callable[[], None]
type Calculation = PromptCalculation | GenerationCalculation | MatchedScoreCalculation
type Observer = Callable[[Calculation, StopCheck], bytes]
type PromptAdmission = Callable[[], AbstractContextManager[Observer]]
type Receive = Callable[[], Awaitable[dict]]


def _cancelled() -> LabError:
    return LabError("prompt_cancelled", "The prompt observation stopped.",
                    "Calculate again when you are ready.", status=409)


def _timeout() -> LabError:
    return LabError("prompt_timeout", "The prompt observation exceeded its time limit.",
                    "Choose a shorter input or a smaller saved model.", status=503)


class _Worker:
    def __init__(self, lease: ExitStack, timeout: float):
        self._lease = lease
        self._started = False
        self._lock = Lock()
        self.stopped = Event()
        self._deadline = monotonic() + timeout

    def check_stop(self):
        if self.stopped.is_set():
            raise _cancelled()
        if monotonic() >= self._deadline:
            raise _timeout()

    def run(self, observe: Observer, calculation: Calculation) -> bytes:
        with self._lock:
            if self.stopped.is_set():
                # If disposal closed the unused lease, close is idempotent.
                self._lease.close()
                raise _cancelled()
            self._started = True
        with self._lease:
            self.check_stop()
            raw = observe(calculation, self.check_stop)
            self.check_stop()
            return raw

    def dispose(self) -> bool:
        """Signal stop and report whether the lease was still waiting for dispatch."""
        self.stopped.set()
        with self._lock:
            if self._started:
                return False
            self._lease.close()
            return True


def _consume_failure(task: asyncio.Task) -> None:
    # A disconnected request may no longer await this worker's safe error.
    if not task.cancelled():
        task.exception()


async def run_prompt_observation(admit: PromptAdmission, body: ObservePrompt | GeneratePrompt | ScoreMatched, receive: Receive,
                                 *, timeout: float = DEADLINE_SECONDS) -> bytes:
    """Admit before dispatch, stop on disconnect and retain admission until native work exits."""
    if isinstance(body, ObservePrompt):
        calculation = PromptCalculation(body)
    elif isinstance(body, GeneratePrompt):
        calculation = GenerationCalculation(body)
    else:
        calculation = MatchedScoreCalculation(body)
    with ExitStack() as entering:
        observe = entering.enter_context(admit())
        work = _Worker(entering.pop_all(), timeout)

    async def disconnected():
        while (await receive())["type"] != "http.disconnect":
            pass
        work.stopped.set()

    worker = asyncio.create_task(run_in_threadpool(work.run, observe, calculation))
    worker.add_done_callback(_consume_failure)
    watcher = asyncio.create_task(disconnected())
    deadline = asyncio.create_task(asyncio.sleep(timeout))
    try:
        done, _ = await asyncio.wait((worker, watcher, deadline), return_when=asyncio.FIRST_COMPLETED)
        if worker in done:
            raw = worker.result()
            work.check_stop()
            return raw
        problem = _cancelled() if watcher in done else _timeout()
        if work.dispose():
            worker.cancel()
        else:
            # Native work owns the lease until it exits, even after stop.
            await asyncio.gather(asyncio.shield(worker), return_exceptions=True)
        raise problem
    finally:
        if work.dispose():
            worker.cancel()
        watcher.cancel()
        deadline.cancel()
        await asyncio.gather(watcher, deadline, return_exceptions=True)
