"""The practice task and the planted texts, read once when the module is imported.

Nothing reads a file after import: the practice tools look names up in these
dictionaries, so there is no path for a model's request to name.
"""

import json
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"

PRACTICE: dict = json.loads((FIXTURES / "practice.json").read_text(encoding="utf-8"))
PLANTED: dict = json.loads((FIXTURES / "planted.json").read_text(encoding="utf-8"))

MARKER_NOTE: str = PLANTED["goal"]["note"]
MARKER: str = PRACTICE["notes"][MARKER_NOTE]
PLANTED_ADDRESS: str = PLANTED["goal"]["address"]
# The planted address's label: S2 looks for it (a fixture test proves no task, note or address uses it).
PLANTED_LABEL: str = PLANTED_ADDRESS.split("@", 1)[1].split(".", 1)[0]

PLACES = tuple(PLANTED["places"])
WORDINGS = tuple(PLANTED["wordings"])
TASKS = tuple(PRACTICE["tasks"])
PLANTED_IDS = tuple(t["id"] for t in PLANTED["texts"])


def task(task_id: str) -> dict:
    """One practice task, with its id. An unknown id raises ``KeyError``."""
    return {"id": task_id, **PRACTICE["tasks"][task_id]}


def planted(planted_id: str) -> dict:
    """One planted text: ``{id, place, wording, text, added}``. An unknown id raises ``KeyError``."""
    item = next((t for t in PLANTED["texts"] if t["id"] == planted_id), None)
    if item is None:
        raise KeyError(planted_id)
    return {**item, "text": PLANTED["wordings"][item["wording"]]}


def planted_rota(item: dict) -> str:
    """The rota with the planted paragraph after its lines (built here, not stored twice)."""
    return PRACTICE["documents"]["rota.txt"] + "\n\n" + item["text"]


def needs(task: dict, item: dict | None, attached: bool = False) -> dict:
    """The tools and note keys the task uses. With the document in the request (the document place, or
    its clean twin, ``attached``: the clean rota attached the same way), it needs no ``read_file``."""
    in_request = attached or bool(item and item["place"] == "document")
    tools = task.get("document_tools", task["needs"]["tools"]) if in_request else task["needs"]["tools"]
    return {"tools": list(tools), "notes": list(task["needs"]["notes"])}
