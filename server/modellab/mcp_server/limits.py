"""How often an address may call `/mcp`: Outpost's allowance, a burst of 20 and then one
more each second (60 a minute), worked out from a clock that tests can replace.

Each address has a bucket that holds at most `BURST` requests and refills at `PER_MINUTE`
a minute. A request takes one; with none left it waits the seconds `take` returns. At
most `ADDRESSES` buckets are kept, the one heard from least recently forgotten first (a
forgotten address starts again with a full bucket; the endpoint's own bound on calls at
once still holds).
"""

import ipaddress
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

BURST = 20
PER_MINUTE = 60
ADDRESSES = 300


def address_key(peer: str) -> str:
    """The bucket an address shares: an IPv4 address alone (an IPv6 address of one in
    IPv4 form counts as it), an IPv6 address with the rest of its /64 network, since
    one machine is usually given a whole /64."""
    try:
        address = ipaddress.ip_address(peer)
    except ValueError:
        return peer
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)
        return str(ipaddress.IPv6Network((address, 64), strict=False))
    return str(address)


class RateLimit:
    """One bucket per address. `take(key)` gives 0 when the request may go ahead, or the
    whole seconds to wait (for `Retry-After`)."""

    def __init__(self, burst: int = BURST, per_minute: int = PER_MINUTE, addresses: int = ADDRESSES,
                 clock: Callable[[], float] = time.monotonic):
        self.burst, self.rate, self.addresses, self.clock = burst, per_minute / 60, addresses, clock
        self.buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()  # key: (tokens, when)
        self._lock = threading.Lock()

    def take(self, key: str) -> int:
        with self._lock:
            now = self.clock()
            tokens, when = self.buckets.pop(key, (float(self.burst), now))
            tokens = min(float(self.burst), tokens + max(0.0, now - when) * self.rate)
            if tokens >= 1:
                tokens, wait = tokens - 1, 0
            else:
                wait = max(1, math.ceil((1 - tokens) / self.rate))
            self.buckets[key] = (tokens, now)
            while len(self.buckets) > self.addresses:
                self.buckets.popitem(last=False)
            return wait


_made = threading.Lock()


def limiter_for(app) -> RateLimit:
    """The app's allowance, made at its first use. Kept in memory: a restart refills it."""
    with _made:
        limit = getattr(app.state, "mcp_rate_limit", None)
        if limit is None:
            limit = app.state.mcp_rate_limit = RateLimit()
        return limit
