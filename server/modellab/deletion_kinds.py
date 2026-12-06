"""The lab's deletable record kinds, registered with `modellab.deletion`.

Each kind says what one deletion removes, what still uses it and what may be working
on it; `modellab.deletion` does the preview, the token, the checks and the removal.
"""

import re

from modellab.deletion import Item, Kind, register
from modellab.errors import LabError

_HEX32 = re.compile(r"[0-9a-f]{32}")


def _unknown(noun: str, item_id: str) -> LabError:
    return LabError("deletion_not_found", f"There is no {noun} {item_id!r} to delete.",
                    "Refresh the page to see what is saved now.", status=404)


# ---------------------------------------------------------------- knowledge practice attempts
# knowledge_bases/practice/<id>.json (knowledge/practice_routes.py). An answer attempt keeps
# its own copy of the search it answered, so no saved record points at another attempt.

def _practice_listing(state, item_id: str) -> list[Item]:
    from modellab.knowledge.practice_routes import saved_attempts

    if not _HEX32.fullmatch(item_id):
        raise _unknown("practice attempt", item_id)
    row = next((row for row in saved_attempts(state.knowledge.data_dir) if row["id"] == item_id), None)
    if row is None:
        raise _unknown("practice attempt", item_id)
    words = {"search": "Practice search", "answers": "Practice answers"}.get(row["kind"], "Practice attempt (damaged)")
    name = f"{words} for “{row['question']}”" if row["question"] else words
    return [Item("practice attempt", item_id, name, ("knowledge_bases", "practice", item_id + ".json"))]


def _practice_working(state, item_id: str) -> str | None:
    return "The knowledge-base lab is working (a practice search or answer may be reading it)" if state.knowledge.busy() else None


register(Kind("practice-attempt", "practice attempt", _practice_listing, working=_practice_working))
