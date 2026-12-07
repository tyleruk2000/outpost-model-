"""Explicit descendant Start; Continue keeps the ordinary run route."""
from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from modellab.errors import LabError
from .gpt2_contracts import (StartRequest, SavedReadRequest, SavedStateInfo, NO_STORE_HEADERS, PublicationRequest,
                             PublicationRecoveryRequest, PublicationState)
from .gpt2_routes import NoStoreRoute


class RunActionRoute(NoStoreRoute):
    """Keep bounded product errors private from browser and intermediary caches."""
    def get_route_handler(self):
        handler=super().get_route_handler()
        async def wrapped(request):
            try:return await handler(request)
            except LabError as error:
                return JSONResponse({'error':{'code':error.code,'message':error.message,'hint':error.hint}},
                                    status_code=error.status,headers=NO_STORE_HEADERS)
            except Exception:
                import logging
                logging.getLogger(__name__).exception('Checked run action failed')
                return JSONResponse({'detail':'The checked run action could not finish.'},status_code=500,headers=NO_STORE_HEADERS)
        return wrapped


def service(request):
    value=getattr(request.app.state,'gpt2_runs',None)
    if value is None:raise HTTPException(503,'Local GPT-2 run services are unavailable.')
    return value


router=APIRouter(prefix='/api/fine-tuning/gpt2',tags=['gpt2-product'],route_class=RunActionRoute)


@router.post('/runs')
def start(request:Request,body:StartRequest):
    return asdict(service(request).start(body))


@router.post('/runs/{run_id}/saved',response_model=SavedStateInfo)
def saved(request:Request,run_id:str,body:SavedReadRequest):
    """Read exact committed states only after current explicit private consent."""
    return service(request).read_saved(run_id,body.expected_revision,body.confirm_private)


@router.post('/runs/{run_id}/publication',response_model=PublicationState)
def publication(request:Request,run_id:str,body:PublicationRequest):
    """Read only: whether a save of this run was interrupted, and whether it can be finished."""
    return service(request).publication_preview(run_id,body)


@router.post('/runs/{run_id}/publication/finish',response_model=PublicationState)
def finish_publication(request:Request,run_id:str,body:PublicationRecoveryRequest):
    """Finish exactly the interrupted save the preview named; it removes nothing."""
    return service(request).recover_publication(run_id,body)
