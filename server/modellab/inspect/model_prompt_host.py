"""Connect request-local prompt arithmetic to the exact saved-state reader."""

from contextlib import contextmanager
from pathlib import Path
from threading import Event

from modellab.inspect import checkpoint
from modellab.inspect.model_prompt_forward import materialise_eval
from modellab.inspect.model_prompt_provider import Calculation, StopCheck
from modellab.inspect.model_prompt_scoring import MatchedScoreCalculation
from modellab.inspect.model_prompt_types import MAX_ARCHIVE_BYTES


class PromptWork:
    """Track this local app's accepted prompt work until the shared lease closes."""

    def __init__(self, data_dir: Path):
        self._data_dir = data_dir
        self._occupied = Event()

    @property
    def occupied(self) -> bool:
        return self._occupied.is_set()

    @contextmanager
    def admission(self):
        with checkpoint.evaluation_admission() as observe:
            self._occupied.set()

            def read(calculation: Calculation, check_stop: StopCheck) -> bytes:
                if isinstance(calculation, MatchedScoreCalculation):
                    return calculation.read(self._data_dir, check_stop)
                return observe(self._data_dir, calculation.sources, max_archive_bytes=MAX_ARCHIVE_BYTES,
                               prepare=calculation.prepare, materialise=materialise_eval, evaluate=calculation.evaluate,
                               finish=calculation.finish, check_stop=check_stop)

            try:
                yield read
            finally:
                self._occupied.clear()
