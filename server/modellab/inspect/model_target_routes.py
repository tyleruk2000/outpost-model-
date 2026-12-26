"""Read one explicitly selected excerpt or batch sample for an exact saved GPT."""

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field
from modellab.catalogue.owner import run_in_threadpool

from modellab.inspect.checkpoint import Source, StateRequest, input_admission
from modellab.inspect.model_state_routes import ModelStateRoute
from modellab.inspect.model_targets import BatchRequest, Selection, TargetObservation, inspect_targets

router = APIRouter(route_class=ModelStateRoute)


class ExactSource(StateRequest):
    run_id: str = Field(pattern=r"^[a-f0-9]{12}$")
    expected_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    confirm_private: bool


class TargetsRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    source: ExactSource
    selection: Selection = Field(discriminator="mode")
    confirm_current_private: bool = False


@router.post("/api/model-targets/read")
async def read_targets(body: TargetsRequest, request: Request) -> TargetObservation:
    """Measure only the selected inputs, pinned to the exact previously checked save."""
    data_dir = request.app.state.data_dir

    def measure(inputs):
        return inspect_targets(data_dir, inputs, body.selection, confirm_private=body.source.confirm_private,
                               confirm_current_private=body.confirm_current_private)

    with input_admission() as observe:
        return await run_in_threadpool(observe, data_dir, Source(body.source.run_id, body.source), measure,
                                       include_batch_rng=isinstance(body.selection, BatchRequest))
