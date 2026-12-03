"""Metadata-only routes; root registers the existing access/Host/Origin middleware.

Only explicit POST actions submit work. No route accepts paths or installs
operator configuration, runtime approval, worker code or scheduler ownership.
"""
from fastapi import APIRouter, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from . import gpt2_contracts as c


class NoStoreRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()
        async def wrapped(request):
            try:
                response = await handler(request)
            except RequestValidationError:
                response = JSONResponse({'detail':'Invalid bounded product request.'}, status_code=422)
            except PermissionError:
                response = JSONResponse({'detail':'Current access and explicit private-use acknowledgement are required.'}, status_code=403)
            except (ValueError, OSError):
                response = JSONResponse({'detail':'Local product work is unavailable or its source revision changed.'}, status_code=409)
            except HTTPException as error:
                response = JSONResponse({'detail':error.detail}, status_code=error.status_code)
            response.headers.update(c.NO_STORE_HEADERS)
            return response
        return wrapped


router = APIRouter(prefix='/api/fine-tuning/gpt2', tags=['gpt2-product'], route_class=NoStoreRoute)


def services(request):
    assets = getattr(request.app.state, 'gpt2_assets', None)
    jobs = getattr(request.app.state, 'gpt2_jobs', None)
    if assets is None or jobs is None:
        raise HTTPException(503, 'Local GPT-2 product services are unavailable.')
    return assets, jobs


@router.get('/sources', response_model=list[c.SourceInfo])
def sources(request: Request):
    assets, _ = services(request)
    return assets.sources()


@router.post('/scan', response_model=c.JobInfo)
def scan(request: Request, body: c.ScanRequest):
    _, jobs = services(request)
    return jobs.submit('scan', body)


@router.post('/admit', response_model=c.JobInfo)
def admit(request: Request, body: c.AdmissionRequest):
    _, jobs = services(request)
    return jobs.submit('admit', body)


@router.post('/prepare', response_model=c.JobInfo)
def prepare(request: Request, body: c.PrepareRequest):
    _, jobs = services(request)
    return jobs.submit('prepare', body)


@router.post('/compare', response_model=c.JobInfo)
def compare(request: Request, body: c.CompareRequest):
    _, jobs = services(request)
    return jobs.submit('compare', body)


@router.get('/jobs/{job_id}', response_model=c.JobInfo)
def job(request: Request, job_id: str, confirm_private: bool = False):
    _, jobs = services(request)
    return jobs.get(job_id, confirm_private)


@router.post('/jobs/{job_id}/stop', response_model=c.JobInfo)
def stop(request: Request, job_id: str, confirm_private: bool = False):
    _, jobs = services(request)
    return jobs.stop(job_id, confirm_private)
