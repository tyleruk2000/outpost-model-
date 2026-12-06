"""Start a Hugging Face dataset split's download from the Downloads page (lab-52o, part 1).

`POST /api/downloads/hub/plan` asks the Hub (only because the person pressed the button)
for one split's Parquet files: each file's size and published SHA-256, the licence and
the total, and whether it fits on the disk. It downloads nothing. `POST
/api/downloads/hub/start` plans again and, only if the total is still the one the person
confirmed, queues one download per file in the existing download manager, each checked
against its size and SHA-256. The files are kept in Downloads; a dataset is made from a
split in Datasets.
"""

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from modellab.datasets import hub
from modellab.downloads.routes import _service
from modellab.errors import LabError

router = APIRouter()


class SplitChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(min_length=1, max_length=200)
    config: str = Field(min_length=1, max_length=200)
    split: str = Field(min_length=1, max_length=200)


class StartSplit(SplitChoice):
    # The total the person saw and confirmed; a different total now means the split changed.
    confirm_total_bytes: StrictInt = Field(ge=1)


def _plan(body: SplitChoice, request: Request) -> dict:
    service = _service(request)
    plan = hub.plan_split(body.dataset_id, body.config, body.split)
    try:
        service.check_room(plan["total_bytes"])
        fits, room = True, None
    except LabError as error:
        fits, room = False, error.message
    return {**plan, "cap_bytes": service.max_bytes, "fits": fits, "room": room}


@router.post("/api/downloads/hub/plan")
def plan(body: SplitChoice, request: Request) -> dict:
    return _plan(body, request)


@router.post("/api/downloads/hub/start")
def start(body: StartSplit, request: Request) -> dict:
    planned = _plan(body, request)
    if planned["total_bytes"] != body.confirm_total_bytes:
        raise LabError("hub_plan_changed",
                       f"The split's files now come to {planned['total_bytes']:,} bytes, not the {body.confirm_total_bytes:,} you confirmed.",
                       "Plan the download again and check the new total.", status=409)
    service = _service(request)
    count = len(planned["files"])
    started = []
    for index, file in enumerate(planned["files"]):
        label = f"{planned['dataset_id']} {planned['config']}/{planned['split']}, file {index + 1} of {count}"
        started.append(service.start(
            file["url"], label, file["file_name"], expected_bytes=file["bytes"], sha256=file["sha256"],
            purpose={"kind": "hub_split", "hub_dataset_id": planned["dataset_id"], "config": planned["config"],
                     "split": planned["split"], "revision": planned["revision"], "file": index},
            note=f"Started from the Downloads page: {label}. Licence: {planned['licence'] or 'none stated'}.",
        ))  # fmt: skip
    return {"downloads": started}
