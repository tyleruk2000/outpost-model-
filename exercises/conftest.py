"""Give each exercise's behaviour tests the answer from its own folder."""

import pytest

from solutions import load_answer


@pytest.fixture
def answer(request):
    """Select the learner's function, or its lab reference in EXERCISE_SOLUTIONS=lab."""
    return load_answer(request.path.parent.name)
