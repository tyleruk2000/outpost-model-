"""`GET /api/limits`: the limits the routes enforce, for the web app to show and check.

Read-only and the same for every request: the generation settings of each kind of
model (`generation_limits.py`) and the text fields counted in UTF-8 bytes
(`text_limits.py`), and how many ZIM articles a dataset source may ask for
(`datasets/limits.py`). The web app reads its fields' limits from here, so no limit is
written twice.
"""

from fastapi import APIRouter

from modellab import generation_limits, text_limits
from modellab.datasets import limits as dataset_limits

router = APIRouter()


@router.get("/api/limits")
def limits() -> dict:
    """Every advertised limit. A whole number beyond 2^53 - 1 is a decimal string."""
    return {"generation": generation_limits.advertised(), "text": text_limits.advertised(),
            "datasets": dataset_limits.advertised()}
