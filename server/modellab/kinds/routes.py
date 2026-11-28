"""HTTP routes for model kinds."""

from fastapi import APIRouter

from modellab.kinds import registry

router = APIRouter()


@router.get("/api/kinds")
def kinds() -> list[dict]:
    """Every kind the lab can train, with what it can do and its settings form."""
    return [
        {
            "id": kind.id,
            "name": kind.name,
            "capabilities": kind.capabilities,
            "explore_panels": kind.explore_panels,
            "settings": kind.settings(),
        }
        for kind in registry.all()
    ]
