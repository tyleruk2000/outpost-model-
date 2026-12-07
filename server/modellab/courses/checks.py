"""Do-it checks: is what a course step asked for really in the lab?

Each check reads the lab's own catalogue (datasets, tokenisers, runs and the rest) and
answers with `passed`, a sentence that says what it found (`says`), and the record it
found (`found`), so the lesson can link to it. A check never changes anything. The
course manifest names the check and its parameters for each do-it step; the server
runs the check again before it records the step as done, so a browser cannot mark a
do-it done on its own.

The checks of each course are in their own module (`checks_<course>.py`) and register
themselves here.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


# A build's do-it asks for something made in its lesson: made after the person first
# opened the lesson, or this long before it, so someone who started the work a moment
# before opening the lesson (reading ahead, say) is not turned away.
FRESH_GRACE = timedelta(hours=1)


def made_since(stamp: str | None, since: datetime | None) -> bool:
    """Whether a saved item's ISO time is at or after `since` (always, with no `since`)."""
    if since is None:
        return True
    try:
        made = datetime.fromisoformat(stamp) if stamp else None
    except ValueError:
        made = None
    if made is not None and made.tzinfo is None:
        made = made.replace(tzinfo=UTC)
    return made is not None and made >= since


def fresh_says(since: datetime) -> str:
    """The sentences a fresh check adds when only older items were found: what counts, and
    what to do. The time is this computer's, the clock the person sees: the lab runs there."""
    local = since.astimezone()
    return (f"This step counts only what you make in this lesson: anything made after {local:%H:%M} on "
            f"{local.day} {local:%B %Y} (this computer's time, an hour before you first opened the lesson) counts. "
            "Do the task above again now, then check again.")


@dataclass(frozen=True)
class Check:
    """One named check: its parameters' model and the function that reads the lab.

    A `fresh` check can be limited to what was made since a time (`run(..., since=)`),
    for a build's do-it that asks for something made in its lesson; its `read` then
    takes that time as a third argument (None: anything counts).
    """

    name: str
    params: type[BaseModel]
    read: Callable[..., dict]
    fresh: bool = False

    def validate(self, params: dict) -> BaseModel:
        """The parameters as the check reads them; a `ValueError` for any the check does not take."""
        try:
            return self.params.model_validate(params)
        except ValidationError as error:
            raise ValueError(str(error)) from None

    def run(self, state: Any, params: BaseModel, since: datetime | None = None) -> dict:
        """Read the lab and answer `{"passed", "says", "found"}`; with `since`, only what was made since then counts."""
        if since is not None and not self.fresh:
            raise ValueError(f"The check {self.name} cannot be limited to what was made since a time.")
        result = self.read(state, params, since) if self.fresh else self.read(state, params)
        return {"passed": bool(result["passed"]), "says": result["says"], "found": result.get("found")}


CHECKS: dict[str, Check] = {}


def register(name: str, params: type[BaseModel] = NoParams, *, fresh: bool = False):
    """Register the decorated function as the check `name` (`fresh`: it takes a `since` time too)."""
    def wrap(read: Callable[..., dict]) -> Callable[..., dict]:
        assert name not in CHECKS, name
        CHECKS[name] = Check(name, params, read, fresh)
        return read
    return wrap


# The courses' own checks, each registering on import.
from . import checks_writes  # noqa: E402,F401
from . import checks_learns  # noqa: E402,F401
from . import checks_assistant  # noqa: E402,F401
