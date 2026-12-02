"""Explicit, read-only confirmation of the currently observable saved-file inventory."""
from fastapi import APIRouter, Request

from modellab.inspect.model_state_routes import ModelStateRoute
from modellab.retention_host import run_in_threadpool
from modellab.training import retention_preview


class PreviewRoute(ModelStateRoute):
    """Keep bounded inventory requests and their errors out of HTTP caches."""

    limit_message = "The retention preview request exceeds 1,024 bytes."
    limit_hint = "Send only the optional proposed retention policy."


router = APIRouter(route_class=PreviewRoute)


@router.post("/api/runs/{run_id}/retention/preview")
async def preview(run_id: str, body: retention_preview.Request, request: Request) -> retention_preview.Preview:
    """Inspect actual saved files only after an explicit preview request."""
    return await run_in_threadpool(retention_preview.preview, request.app.state.data_dir, run_id, body)
