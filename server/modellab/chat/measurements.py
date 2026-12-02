"""Opt-in wall timings and bounded, process-wide measurements for native Chat."""

from collections.abc import Callable
from threading import Event, Lock, Thread
from time import monotonic_ns, process_time_ns

import psutil

SAMPLE_INTERVAL_MS = 100
MAX_SAMPLES = 600


def milliseconds(nanoseconds: int) -> float:
    return nanoseconds / 1_000_000


class RssSamples:
    def __init__(self):
        self._rows: list[dict] = []
        self._last_ms: int | None = None
        self._peak: int | None = None
        self._overflow: dict | None = None

    def observe(self, elapsed_ms: int, rss_bytes: int) -> None:
        if self._last_ms is not None and elapsed_ms - self._last_ms < SAMPLE_INTERVAL_MS:
            return
        self._last_ms = elapsed_ms
        self._peak = max(self._peak or 0, rss_bytes)
        if len(self._rows) < MAX_SAMPLES:
            self._rows.append({"elapsed_ms": elapsed_ms, "rss_bytes": rss_bytes})
        elif self._overflow is None:
            self._overflow = {"count": 1, "from_ms": elapsed_ms, "through_ms": elapsed_ms,
                              "min_rss_bytes": rss_bytes, "max_rss_bytes": rss_bytes}
        else:
            self._overflow["count"] += 1
            self._overflow["through_ms"] = elapsed_ms
            self._overflow["min_rss_bytes"] = min(self._overflow["min_rss_bytes"], rss_bytes)
            self._overflow["max_rss_bytes"] = max(self._overflow["max_rss_bytes"], rss_bytes)

    def evidence(self, *, include_rows: bool) -> dict:
        overflow = self._overflow.copy() if self._overflow is not None else None
        first = self._rows[0] if self._rows else None
        return {"baseline_rss_bytes": first["rss_bytes"] if first and first["elapsed_ms"] == 0 else None,
                "peak_sampled_rss_bytes": self._peak,
                "rss_samples_taken": len(self._rows) + (overflow["count"] if overflow else 0),
                "minimum_sample_interval_ms": SAMPLE_INTERVAL_MS, "overflow": overflow,
                **({"samples": self._rows.copy()} if include_rows else {})}


_active: set["ChatActivity"] = set()
_active_lock = Lock()


class ChatActivity:
    """Observe overlapping native Chat requests in this process, including unmeasured ones."""

    def __init__(self):
        self.overlapped = False
        with _active_lock:
            self.overlapped = bool(_active)
            for current in _active:
                current.overlapped = True
            _active.add(self)

    def close(self) -> None:
        with _active_lock:
            _active.discard(self)


class ReplyMeasurement:
    def __init__(self, activity: ChatActivity, background: Callable[[], tuple[bool, bool]]):
        self._started = monotonic_ns()
        self._cpu_started = process_time_ns()
        self._activity = activity
        self._background = background
        self._finished = Event()
        self._lock = Lock()
        self._rss = RssSamples()
        self._process = psutil.Process()
        self._observed_background = [False, False]
        self.model_load = None
        self.model_load_ms = self.token_preparation_ms = None
        self.generation_started = self._first_token = None
        self.generated_tokens = 0
        self._observe(baseline=True)
        Thread(target=self._sample, name="chat-inference-rss", daemon=True).start()

    def cache_result(self, reused: bool) -> None:
        self.model_load = "cached" if reused else "loaded"

    def token_completed(self) -> None:
        self.generated_tokens += 1
        if self._first_token is None:
            self._first_token = monotonic_ns()

    def close(self) -> None:
        self._finished.set()

    def _observe(self, *, baseline: bool = False) -> None:
        try:
            rss = self._process.memory_info().rss
        except psutil.Error:
            rss = None
        elapsed_ms = 0 if baseline else (monotonic_ns() - self._started) // 1_000_000
        with self._lock:
            if rss is not None:
                self._rss.observe(elapsed_ms, rss)
            self._observe_background()

    def _observe_background(self) -> None:
        for index, flag in enumerate(self._background()):
            self._observed_background[index] |= flag

    def _sample(self) -> None:
        while not self._finished.wait(SAMPLE_INTERVAL_MS / 1000):
            self._observe()

    def snapshot(self, prompt_tokens: int, *, complete: bool = False) -> dict:
        now = monotonic_ns()
        cpu_ns = process_time_ns() - self._cpu_started
        if complete:
            self.close()
        first = self._first_token
        with self._lock:
            self._observe_background()
            return {
                "version": 1, "scope": "lab_server_process", "device": "cpu", "complete": complete,
                "model_load": self.model_load, "model_load_ms": self.model_load_ms,
                "token_preparation_ms": self.token_preparation_ms,
                "first_token_wall_ms": milliseconds(first - self.generation_started) if first is not None else None,
                "time_to_first_token_ms": milliseconds(first - self._started) if first is not None else None,
                "later_tokens_wall_ms": milliseconds(now - first) if first is not None and self.generated_tokens > 1 else None,
                "reply_work_wall_ms": milliseconds(now - self._started),
                "process_cpu_ms": milliseconds(cpu_ns),
                "prompt_tokens": prompt_tokens, "generated_tokens": self.generated_tokens,
                "overlap": {"native_chat": self._activity.overlapped, "training": self._observed_background[0],
                            "knowledge": self._observed_background[1]},
                **self._rss.evidence(include_rows=complete),
            }
