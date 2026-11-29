"""In-process publish/subscribe for live events, and the SSE stream that carries them."""

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

HEARTBEAT_SECONDS = 15.0

logger = logging.getLogger(__name__)


class Subscription:
    """One listener's queue of events, read with `async for` and released with `aclose()`."""

    def __init__(self, bus: "EventBus", loop: asyncio.AbstractEventLoop):
        self._bus = bus
        self.loop = loop
        # Each event as the JSON text it was published as; None once the bus has closed.
        self.queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._ended = False

    def __aiter__(self) -> "Subscription":
        return self

    async def __anext__(self) -> dict:
        text = await self.next_text()
        if text is None:
            raise StopAsyncIteration
        # Parsed afresh for each listener, so no two share (and can change) one dict.
        return json.loads(text)

    async def next_text(self) -> str | None:
        """The next event, as JSON text, or None once the bus has closed (and ever after)."""
        if self._ended:
            return None
        text = await self.queue.get()
        if text is None:
            self._ended = True
        return text

    async def aclose(self) -> None:
        self._bus._remove(self)


class EventBus:
    """Fans events out to every subscriber. `publish` is safe to call from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscriptions: list[Subscription] = []
        self._listeners: list = []
        self._closed = False

    def listen(self, listener) -> None:
        """Call `listener(event)` with every event published from now on, in the
        publisher's thread, before the event goes out: for keeping a view in step (the
        tasks list), so it must be quick and must not publish. Whatever it raises is
        logged and does not reach the publisher."""
        with self._lock:
            self._listeners.append(listener)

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
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                logger.exception("An event listener failed on %s", event.get("type"))
        for subscription in subscriptions:
            try:
                subscription.loop.call_soon_threadsafe(subscription.queue.put_nowait, text)
            except RuntimeError:
                # The subscriber's loop has closed; it can no longer listen.
                self._remove(subscription)

    def subscribe(self) -> Subscription:
        """Start listening; call from inside a running event loop. Events published after this arrive.

        Once the bus has closed, the subscription ends at once.
        """
        subscription = Subscription(self, asyncio.get_running_loop())
        with self._lock:
            if self._closed:
                subscription.queue.put_nowait(None)
            else:
                self._subscriptions.append(subscription)
        return subscription

    def close(self) -> None:
        """End every subscription, now and to come: the app is stopping.

        An open event stream is a response that never finishes, and the server waits
        for open responses before it stops; ending the streams lets it stop at once.
        Safe to call from any thread, and more than once.
        """
        with self._lock:
            self._closed = True
            subscriptions = list(self._subscriptions)
            self._subscriptions.clear()
        for subscription in subscriptions:
            try:
                subscription.loop.call_soon_threadsafe(subscription.queue.put_nowait, None)
            except RuntimeError:
                pass  # Its loop has closed already; nothing is listening.

    def _remove(self, subscription: Subscription) -> None:
        with self._lock:
            if subscription in self._subscriptions:
                self._subscriptions.remove(subscription)


async def event_stream(bus: EventBus, heartbeat_seconds: float = HEARTBEAT_SECONDS) -> AsyncIterator[str]:
    """SSE text: one JSON object per `data:` line, and a comment line when nothing has happened for a while.

    Ends when the bus closes; the browser then reconnects on its own once the server is back.
    """
    subscription = bus.subscribe()
    try:
        while True:
            try:
                text = await asyncio.wait_for(subscription.next_text(), timeout=heartbeat_seconds)
            except TimeoutError:
                # A comment keeps proxies and the browser from treating the stream as dead.
                yield ": heartbeat\n\n"
                continue
            if text is None:
                return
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
