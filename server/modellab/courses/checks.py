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
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError


class NoParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class Check:
    """One named check: its parameters' model and the function that reads the lab."""

    name: str
    params: type[BaseModel]
    read: Callable[[Any, Any], dict]

    def validate(self, params: dict) -> BaseModel:
        """The parameters as the check reads them; a `ValueError` for any the check does not take."""
        try:
            return self.params.model_validate(params)
        except ValidationError as error:
            raise ValueError(str(error)) from None

    def run(self, state: Any, params: BaseModel) -> dict:
        """Read the lab and answer `{"passed", "says", "found"}`."""
        result = self.read(state, params)
        return {"passed": bool(result["passed"]), "says": result["says"], "found": result.get("found")}


CHECKS: dict[str, Check] = {}


def register(name: str, params: type[BaseModel] = NoParams):
    """Register the decorated function as the check `name`."""
    def wrap(read: Callable[[Any, Any], dict]) -> Callable[[Any, Any], dict]:
        assert name not in CHECKS, name
        CHECKS[name] = Check(name, params, read)
        return read
    return wrap


# The courses' own checks, each registering on import.
from . import checks_writes  # noqa: E402,F401
from . import checks_learns  # noqa: E402,F401
from . import checks_assistant  # noqa: E402,F401
