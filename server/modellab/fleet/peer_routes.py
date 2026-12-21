"""The machine API's first operations: hello, status and have.

Each answers only the fields the design's operation table lists. None reuses
`/api/system`, which carries the data folder, the chosen folders and more; none names
a run, a dataset or a tokeniser of the machine's own. Every request reaching these
routes has been verified by `peer_auth.FleetPeerMiddleware`, which signs the answers.
"""

import os
import platform
import shutil
import time

import psutil
import torch
from fastapi import Request
from starlette.concurrency import run_in_threadpool

from modellab.config import available_devices
from modellab.datasets.formats import MAX_INPUT
from modellab.errors import LabError
from modellab.fleet import protocol
from modellab.fleet.peer_auth import PeerRoutes, _invalid, controller, read_json
from modellab.fleet.text import clean_text
from modellab.training.worker import QUEUE_LIMIT
from modellab.version import software_version

routes = PeerRoutes()

NAME_LIMIT = 80
"""Names from a control lab, and this machine's own name, are cut to this many characters."""
MAX_PAIRS = 16

KINDS = ["gpt"]
"""The run kinds a control lab may send in the first release."""


# ---------------------------------------------------------------- hello


@routes.operation("POST", "hello", request_cap=4 * 1024, answer_cap=16 * 1024)
async def hello(request: Request) -> dict:
    """Who this machine is and what it can do, for a control lab adding or checking it."""
    controller(request)  # only a request the middleware verified
    body = await read_json(request)
    if type(body) is not dict or body.keys() != {"controller_name"} or type(body["controller_name"]) is not str:
        raise _invalid('the body must be {"controller_name": text}')
    # Checked and cleaned; this operation keeps nothing of it.
    clean_text(body["controller_name"], NAME_LIMIT)
    return await run_in_threadpool(hello_answer, request.app.state)


def hello_answer(state) -> dict:
    _, queued, _ = state.worker.work_status()
    return {
        "machine": state.fleet.machine,
        "name": clean_text(state.network.machine, NAME_LIMIT),
        "protocol": protocol.FLEET_PROTOCOL,
        "lab_version": software_version(),
        "torch_version": torch.__version__,
        "operating_system": platform.system(),
        "container": os.environ.get("MODELLAB_CONTAINER") == "1",
        "devices": available_devices(),
        "memory_bytes": psutil.virtual_memory().total,
        "free_disk_bytes": shutil.disk_usage(state.data_dir).free,
        "max_dataset_bytes": MAX_INPUT,
        "queue_room": max(QUEUE_LIMIT - queued, 0),
        "kinds": list(KINDS),
        "time": int(time.time()),
    }


# ---------------------------------------------------------------- status


@routes.operation("GET", "status", request_cap=0, answer_cap=64 * 1024)
def status(request: Request) -> dict:
    """What the machine is doing now: its queue and the active run, without names."""
    state = request.app.state
    asking = controller(request)
    worker = state.worker
    active_id, queued, _ = worker.work_status()
    active = None
    if active_id is not None:
        active = _active_run(state, worker, active_id, asking)
    return {
        "time": int(time.time()),
        "free_disk_bytes": shutil.disk_usage(state.data_dir).free,
        "memory_bytes": psutil.virtual_memory().total,
        "devices": available_devices(),
        "queued": queued,
        "active": active,
    }


def sent_by(data_dir, run_id: str, asking: str) -> bool:
    """Whether the control lab `asking` sent this run, from the records of received runs."""
    from modellab.fleet import received

    try:
        return received.sent_by(data_dir, run_id, asking)
    except (OSError, ValueError):
        return False


def _active_run(state, worker, run_id: str, asking: str) -> dict | None:
    try:
        run = worker.store.get(run_id, measure=False)
    except (LabError, OSError, ValueError):
        return None  # it settled (or was deleted) since the worker was asked
    try:  # the device the worker resolved and recorded when it launched this run
        _, device = worker.store.hardware_session(run_id)
    except (LabError, OSError, ValueError):
        device = None
    mine = sent_by(state.data_dir, run_id, asking)
    return {
        "kind": run.kind,
        "status": run.status,
        "step": run.step,
        "total_steps": run.total_steps,
        "device": device if isinstance(device, str) else None,
        "sent_by_you": mine,
        "run_id": run_id if mine else None,
    }


# ---------------------------------------------------------------- have


@routes.operation("POST", "have", request_cap=8 * 1024, answer_cap=4 * 1024)
async def have(request: Request) -> dict:
    """For each (train, validation, tokeniser) hash triple, in order: whether a ready
    dataset with both split hashes is held, and a ready tokeniser of that hash fitted
    on such a dataset."""
    controller(request)  # only a request the middleware verified
    body = await read_json(request)
    pairs = body.get("pairs") if type(body) is dict and body.keys() == {"pairs"} else None
    if type(pairs) is not list or not 1 <= len(pairs) <= MAX_PAIRS:
        raise _invalid(f'the body must be {{"pairs": [...]}} with 1 to {MAX_PAIRS} entries')
    for pair in pairs:
        if (type(pair) is not dict or pair.keys() != {"train", "validation", "tokeniser"}
                or any(type(value) is not str or protocol.HEX64.fullmatch(value) is None for value in pair.values())):
            raise _invalid("each entry must be train, validation and tokeniser, each 64 lowercase hex")
    return {"pairs": await run_in_threadpool(held, request.app.state.data_dir, pairs)}


def held(data_dir, pairs: list[dict]) -> list[dict]:
    from modellab.datasets.store import list_datasets, split_text_sha256
    from modellab.tokenisers.store import list_tokenisers, tokeniser_sha256

    wanted = {(pair["train"], pair["validation"]) for pair in pairs}
    holders: dict[tuple[str, str], set[str]] = {}
    for info in list_datasets(data_dir):
        if info.status != "ready":
            continue
        try:
            splits = (split_text_sha256(data_dir, info, "train"), split_text_sha256(data_dir, info, "val"))
        except (LabError, OSError, ValueError, KeyError, TypeError):
            continue  # one unreadable dataset does not hide the others
        if splits in wanted:
            holders.setdefault(splits, set()).add(info.id)
    datasets = set().union(*holders.values())
    fitted: dict[str, set[str]] = {}  # dataset id -> hashes of the ready tokenisers fitted on it
    for tokeniser in list_tokenisers(data_dir):
        if tokeniser.status != "ready" or tokeniser.dataset_id not in datasets:
            continue
        try:
            digest = tokeniser_sha256(data_dir, tokeniser.id)
        except (LabError, OSError, ValueError):
            continue
        fitted.setdefault(tokeniser.dataset_id, set()).add(digest)
    answer = []
    for pair in pairs:
        ids = holders.get((pair["train"], pair["validation"]), set())
        answer.append({"dataset": bool(ids),
                       "tokeniser": any(pair["tokeniser"] in fitted.get(dataset_id, ()) for dataset_id in ids)})
    return answer
