"""In-process publish/subscribe for live events, and the SSE stream that carries them."""

import asyncio
import json
import threading
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

HEARTBEAT_SECONDS = 15.0


class Subscription:
    """One listener's queue of events, read with `async for` and released with `aclose()`."""

    def __init__(self, bus: "EventBus", loop: asyncio.AbstractEventLoop):
        self._bus = bus
        self.loop = loop
        # Each event as the JSON text it was published as.
        self.queue: asyncio.Queue[str] = asyncio.Queue()

    def __aiter__(self) -> "Subscription":
        return self

    async def __anext__(self) -> dict:
        # Parsed afresh for each listener, so no two share (and can change) one dict.
        return json.loads(await self.next_text())

    async def next_text(self) -> str:
        """The next event, as JSON text."""
        return await self.queue.get()

    async def aclose(self) -> None:
        self._bus._remove(self)


class EventBus:
    """Fans events out to every subscriber. `publish` is safe to call from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscriptions: list[Subscription] = []

    def publish(self, event: dict) -> None:
        """Deliver `event` to every current subscriber, each on its own event loop.

        The event is turned into JSON once, here, so an event that cannot be (one
        holding NaN, or an object JSON has no form for) raises in the caller instead of
        breaking every open stream later.
        """
        # NaN and infinity are not JSON, and the browser could not parse them.
        text = json.dumps(event, allow_nan=False)
        with self._lock:
            subscriptions = list(self._subscriptions)
        for subscription in subscriptions:
            try:
                subscription.loop.call_soon_threadsafe(subscription.queue.put_nowait, text)
            except RuntimeError:
                # The subscriber's loop has closed; it can no longer listen.
                self._remove(subscription)

    def subscribe(self) -> Subscription:
        """Start listening; call from inside a running event loop. Events published after this arrive."""
        subscription = Subscription(self, asyncio.get_running_loop())
        with self._lock:
            self._subscriptions.append(subscription)
        return subscription

    def _remove(self, subscription: Subscription) -> None:
        with self._lock:
            if subscription in self._subscriptions:
                self._subscriptions.remove(subscription)


async def event_stream(bus: EventBus, heartbeat_seconds: float = HEARTBEAT_SECONDS) -> AsyncIterator[str]:
    """SSE text: one JSON object per `data:` line, and a comment line when nothing has happened for a while."""
    subscription = bus.subscribe()
    try:
        while True:
            try:
                text = await asyncio.wait_for(subscription.next_text(), timeout=heartbeat_seconds)
            except TimeoutError:
                # A comment keeps proxies and the browser from treating the stream as dead.
                yield ": heartbeat\n\n"
                continue
            yield f"data: {text}\n\n"
    finally:
        await subscription.aclose()


router = APIRouter()


@router.get("/api/events")
async def events(request: Request) -> StreamingResponse:
    return StreamingResponse(
        event_stream(request.app.state.bus),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
