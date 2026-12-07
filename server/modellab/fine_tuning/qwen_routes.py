"""Explicit bounded own-example I/O only; no registration or native task stubs."""
from fastapi import APIRouter,HTTPException,Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import ValidationError
from modellab.errors import LabError
from . import qwen_contracts as c
from .qwen_data import ExamplesError,strict_json,import_examples


class NoStoreRoute(APIRoute):
    def get_route_handler(self):
        original=super().get_route_handler()
        async def handler(request):
            try:response=await original(request)
            except (RequestValidationError,ValidationError):response=JSONResponse({'code':'invalid_request'},status_code=422)
            except ExamplesError as error:response=JSONResponse({'code':error.code,'line':error.line,'field':error.field},status_code=409)
            except PermissionError:response=JSONResponse({'code':'current_private_permission_required'},status_code=403)
            except (ValueError,OSError,RuntimeError):response=JSONResponse({'code':'owned_examples_unavailable'},status_code=409)
            except LabError as error:response=JSONResponse({'code':error.code},status_code=error.status)
            except HTTPException as error:response=JSONResponse({'code':error.detail},status_code=error.status_code)
            response.headers['Cache-Control']='no-store'
            return response
        return handler


router=APIRouter(prefix='/api/fine-tuning/qwen',tags=['qwen-examples'],route_class=NoStoreRoute)


def service(request):
    value=getattr(request.app.state,'qwen_examples',None)
    if value is None:raise HTTPException(503,'examples_service_unavailable')
    return value


def import_request(request):
    headers=request.headers.getlist('x-qwen-import')
    if len(headers)!=1:raise HTTPException(422,'one_import_header_required')
    try:raw=headers[0].encode('ascii')
    except UnicodeError:raise HTTPException(422,'import_header_requires_ascii_json') from None
    if len(raw)>2048:raise HTTPException(422,'import_header_limit')
    value=c.ImportRequest.model_validate(strict_json(raw))
    if value.private and not value.confirm_private:raise PermissionError('Private acknowledgement required before upload')
    return value


@router.get('/setup',response_model=c.SetupInfo)
def setup(request:Request):
    # Preparation follows the owner's switch (qwen_activation.QwenPreparation.status).
    preparation=getattr(request.app.state,'qwen_preparation',None)
    return c.SetupInfo(import_available=getattr(request.app.state,'qwen_examples',None) is not None,
                       preparation_available=preparation is not None and preparation.status()['available'] is True)


@router.get('/examples',response_model=list[c.ExamplesInfo])
def examples(request:Request):return service(request).list_examples()


@router.post('/examples',response_model=c.ExamplesInfo)
async def upload(request:Request):
    metadata=import_request(request);owned=service(request)
    if request.headers.get('content-type','').split(';')[0].strip()!='application/x-ndjson':raise HTTPException(415,'ndjson_required')
    length=request.headers.get('content-length')
    if length is not None:
        if not length.isascii() or not length.isdecimal():raise HTTPException(422,'invalid_content_length')
        if len(length)>8 or int(length)>c.MAX_UPLOAD:raise HTTPException(413,'upload_byte_limit')
    with owned.operation(metadata.operation_id) as check:
        data=bytearray()
        async for block in request.stream():
            check()
            if len(data)+len(block)>c.MAX_UPLOAD:raise HTTPException(413,'upload_byte_limit')
            data.extend(block)
        check()
        return import_examples(owned.data_dir,bytes(data),metadata,check)


@router.post('/examples/{examples_id}/read',response_model=c.ExamplesPage)
def read(request:Request,examples_id:str,body:c.ReadRequest):
    owned=service(request)
    with owned.read(examples_id,body.expected_revision,confirm_private=body.confirm_private,operation_id=body.operation_id) as value:
        return value.page(body.offset,body.limit)
