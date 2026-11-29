"""Working out what the download queue will do: when each download is likely to start
and finish.

Ported from Outpost's `apps/server/src/modules/downloads/plan.ts` (MIT, the same owner).
It is an estimate and is presented as one: it assumes the present total speed holds and
is shared equally between the transfers running at any moment.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass
class QueueItem:
    """A download in the forecast: transferring now (`active`) or waiting for a slot.
    Paused downloads and those that need attention are not part of it."""

    id: str
    phase: Literal["active", "waiting"]
    remaining_bytes: int | None  # None while its size is not known


@dataclass
class Forecast:
    id: str
    starts_in_seconds: int | None  # from now; None when it cannot be estimated
    finishes_in_seconds: int | None


# [excerpt: download_plan]
def forecast_queue(items: list[QueueItem], concurrency: int, bytes_per_second: float | None) -> list[Forecast]:
    """When each of `items` (in queue order) should start and finish, with `concurrency`
    transfers at once sharing `bytes_per_second` equally."""
    result = {item.id: Forecast(item.id, None, None) for item in items}
    if not bytes_per_second or bytes_per_second <= 0:
        for item in items:
            if item.phase == "active":
                result[item.id].starts_in_seconds = 0
        return [result[item.id] for item in items]

    slots = max(1, concurrency)
    waiting = [item for item in items if item.phase == "waiting"]
    running: list[list] = [[item.id, item.remaining_bytes] for item in items if item.phase == "active"]
    for item_id, _ in running:
        result[item_id].starts_in_seconds = 0
    clock = 0.0
    # Once a transfer of unknown size holds a slot, nothing after it can be timed.
    blind = False

    def admit() -> None:
        while len(running) < slots and waiting:
            following = waiting.pop(0)
            running.append([following.id, following.remaining_bytes])
            result[following.id].starts_in_seconds = None if blind else round(clock)

    admit()
    while running:
        sized = [entry for entry in running if entry[1] is not None]
        if not sized:
            break
        if len(sized) < len(running):
            blind = True
        each = bytes_per_second / len(running)
        soonest = min(entry[1] for entry in sized)
        clock += soonest / each
        for entry in sized:
            entry[1] -= soonest
        for entry in list(running):
            if entry[1] is not None and entry[1] <= 0:
                result[entry[0]].finishes_in_seconds = round(clock)
                running.remove(entry)
        admit()
    return [result[item.id] for item in items]
# [/excerpt]
