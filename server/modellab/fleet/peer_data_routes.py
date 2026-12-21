"""The machine API for data: announce a dataset, upload its export, ask its status, send
its tokeniser (task 5). The work is in `peer_receive.py`; these routes read the verified
request and answer in the shapes `fleet/schemas.py` reads. Every request reaching them
has been verified by `peer_auth.FleetPeerMiddleware`, which signs the answers.
"""

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from modellab.datasets.formats import MAX_INPUT
from modellab.fleet import peer_receive, protocol
from modellab.fleet.peer_auth import (
    UPLOAD_DEADLINE_S, PeerRoutes, _invalid, body_verified, controller, query, read_json,
)

routes = PeerRoutes()

TOKENISER_QUERY = ("tokeniser", "train", "validation")


@routes.operation("POST", "datasets", request_cap=4 * 1024, answer_cap=4 * 1024)
async def announce(request: Request) -> dict:
    """Say which export would be sent: a held dataset's id, or an upload to send it as."""
    asking = controller(request)
    body = await read_json(request)
    return await run_in_threadpool(peer_receive.announce, request.app.state.data_dir, asking, body)


@routes.operation("PUT", "datasets/{upload}", request_cap=MAX_INPUT, answer_cap=4 * 1024, streamed=True,
                  deadline_s=UPLOAD_DEADLINE_S)
async def upload(request: Request, upload: str):
    """The export ZIP, streamed to a staging file and kept only if it ends verified."""
    asking = controller(request)
    state = request.app.state
    declared = int(request.headers["content-length"])  # checked by the middleware: one plain decimal, within the cap
    claim = await run_in_threadpool(peer_receive.claim_upload, state.data_dir, asking, upload, declared)
    if claim.repeat:  # received already (an answer lost on the way): the body is checked, then dropped
        async for _ in request.stream():
            pass
        return JSONResponse({"dataset_id": claim.upload.dataset_id, "status": "building"}, status_code=202)
    try:
        await peer_receive.stream_to_staging(state.data_dir, claim.upload, request.stream())
        if not body_verified(request):  # never kept or acted on unless the whole body matched its hash
            raise RuntimeError("an upload ended without its body verified")
    except BaseException:  # released here, not on a thread, so a cancelled request still releases it
        peer_receive.release(state.data_dir, claim.upload, drop=False)
        raise
    try:
        export = await run_in_threadpool(peer_receive.unpack, state.data_dir, claim.upload)
        dataset_id = await run_in_threadpool(peer_receive.build, state.data_dir, claim.upload, export, state.bus)
    except BaseException:
        peer_receive.release(state.data_dir, claim.upload, drop=True)
        raise
    return JSONResponse({"dataset_id": dataset_id, "status": "building"}, status_code=202)


@routes.operation("GET", "datasets/{dataset_id}", request_cap=0, answer_cap=4 * 1024)
def dataset_status(request: Request, dataset_id: str) -> dict:
    """Building, ready, failed or refused: only for a dataset received from the control lab asking."""
    asking = controller(request)
    return peer_receive.dataset_status(request.app.state.data_dir, asking, dataset_id)


@routes.operation("PUT", "tokenisers", request_cap=peer_receive.MAX_TOKENISER_BYTES, answer_cap=4 * 1024,
                  deadline_s=UPLOAD_DEADLINE_S)
async def tokeniser(request: Request) -> dict:
    """One `tokeniser.json`, fitted on the ready dataset with the two split hashes."""
    asking = controller(request)
    asked = query(request)
    if tuple(asked) != TOKENISER_QUERY or any(protocol.HEX64.fullmatch(value) is None for value in asked.values()):
        raise _invalid("the query must be tokeniser, train and validation, in that order, each 64 lowercase hex")
    raw = await request.body()
    return await run_in_threadpool(peer_receive.receive_tokeniser, request.app.state.data_dir, asking,
                                   tokeniser=asked["tokeniser"], train=asked["train"],
                                   validation=asked["validation"], raw=raw)
