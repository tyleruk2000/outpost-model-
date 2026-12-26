"""The rate limit: a token bucket per caller, whose contents the page calls permits.

A bucket holds up to ``capacity`` permits and gains one every ``refill_seconds``, on the
clock it is given (the lab's monotonic clock; a test passes its own). It starts full and
never holds more than its capacity. Each request takes one permit; with less than one
left the request is refused at once, with the whole seconds until the next permit
(``retry_after``, at least 1). There is no waiting queue.

Buckets are kept in memory only: a lab restart starts every caller's bucket full again.

At most ``MAX_CALLERS`` buckets are kept, so a script cannot grow memory by inventing
caller names. A new name when that many are kept first forgets the buckets that are full
again (a full bucket is the same as a new one, so nothing is lost); if none is full the
new caller is refused.
"""

import math
import threading
from dataclasses import dataclass

MAX_CALLERS = 16
# Float arithmetic on clock readings: a level this close to a whole permit counts as one.
EPSILON = 1e-9


@dataclass(frozen=True)
class Taken:
    allowed: bool
    before: float
    after: float
    retry_after: int | None
    reason: str | None = None  # "empty" or "callers" when refused


class Buckets:
    def __init__(self, clock, max_callers: int = MAX_CALLERS):
        self.clock, self.max_callers = clock, max_callers
        self._lock = threading.Lock()
        self._kept: dict[str, list[float]] = {}  # caller -> [level, at]

    def _level(self, state, now, capacity, refill_seconds) -> float:
        level, at = state
        return min(float(capacity), level + max(0.0, now - at) / refill_seconds)

    def take(self, caller: str, capacity: int, refill_seconds: float) -> Taken:
        """Take one permit from ``caller``'s bucket, or say why not."""
        with self._lock:
            now = self.clock()
            state = self._kept.get(caller)
            if state is None:
                if len(self._kept) >= self.max_callers:
                    for name in [n for n, s in self._kept.items()
                                 if self._level(s, now, capacity, refill_seconds) >= capacity - EPSILON]:
                        del self._kept[name]
                if len(self._kept) >= self.max_callers:
                    return Taken(False, 0.0, 0.0, None, "callers")
                state = self._kept[caller] = [float(capacity), now]
            before = self._level(state, now, capacity, refill_seconds)
            if before >= 1 - EPSILON:
                after = max(0.0, before - 1)
                state[0], state[1] = after, now
                return Taken(True, before, after, None)
            state[0], state[1] = before, now
            return Taken(False, before, before, max(1, math.ceil((1 - before) * refill_seconds - EPSILON)), "empty")

    def forget(self, caller: str) -> None:
        """Start ``caller``'s bucket full again (the burst experiment does, so each burst
        starts from the same level whatever the last one left)."""
        with self._lock:
            self._kept.pop(caller, None)

    def levels(self, capacity: int, refill_seconds: float) -> dict[str, float]:
        """Each kept caller's permits now, for the page."""
        with self._lock:
            now = self.clock()
            return {name: self._level(state, now, capacity, refill_seconds) for name, state in self._kept.items()}
