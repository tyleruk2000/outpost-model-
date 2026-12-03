"""Explicit whole-document preparation through the checked, owned native worker."""
from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
import shutil
import threading
import time
from uuid import uuid4

from modellab.datasets import store
from . import gpt2_contracts as c
from .gpt2_assets import (HeldDirectory, CleanupUnconfirmed, cleanup_owned, cleanup_stage,
                          construct_owned, strict_json, worker_unsettled)
from .gpt2_preparation import (MAX_METADATA_BYTES, MAX_PREPARATION_BYTES, _admit,
    canonical, read_preparation_info, publish_preparation, stage_documents)
from .gpt2_runtime import checked_runtime


def _settle(worker):
    # Keep this original owner thread and its dataset/asset handles until actual
    # process, inherited lock and watchdog settlement. Shutdown may time out and
    # report retained ownership; it must not manufacture successful cleanup.
    pause=threading.Event()
    while True:
        try:
            cleanup_owned(worker)
            return
        except CleanupUnconfirmed:
            pause.wait(.25)


@contextmanager
def _staged_document(data_dir,operation_id,raw,runtime,check_stop):
    if len(raw)>MAX_PREPARATION_BYTES:raise ValueError('Preparation input exceeds bound')
    if shutil.disk_usage(data_dir).free<6*1024**3:raise ValueError('Preparation disk safety bound')
    with HeldDirectory(data_dir) as data:
        try:os.mkdir('gpt2-preparations',0o700,dir_fd=data.fd)
        except FileExistsError:pass
        data.recheck()
    with HeldDirectory(Path(data_dir)/'gpt2-preparations') as parent:
        name='.prepare_'+operation_id.replace('-','')
        os.mkdir(name,0o700,dir_fd=parent.fd)
        original=os.stat(name,dir_fd=parent.fd,follow_symlinks=False)
        try:
            path=parent.path/name
            with HeldDirectory(path) as folder:
                fd=os.open('documents.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=folder.fd)
                with os.fdopen(fd,'wb') as stream:
                    for at in range(0,len(raw),65536):
                        check_stop();folder.recheck();stream.write(raw[at:at+65536])
                    stream.flush();os.fsync(stream.fileno())
                folder.recheck()
                yield runtime.InputFile.capture(path/'documents.json',limit=MAX_PREPARATION_BYTES)
        finally:
            cleanup_stage(parent,name,original)


class PreparationJobs:
    """Preparation work and result reads with fresh model and dataset authority."""
    def __init__(self,assets,*,lease_verifier):
        self.assets,self.lease_verifier=assets,lease_verifier

    def _selected(self,request):
        if not isinstance(request,c.PrepareRequest):raise ValueError('Strict preparation request required')
        info,_=self.assets._asset_metadata(request.asset_id)
        if info.revision!=request.asset_revision:raise ValueError('Selected asset changed')
        access=self.assets.access(info.source_id,'prepare')
        self.assets._authorise(access,request.confirm_private,'prepare')
        dataset=store.get_dataset(self.assets.data_dir,request.dataset_id,
            admit=lambda value:_admit(value,request.expected_dataset_revision,request.confirm_private),
            max_metadata_bytes=MAX_METADATA_BYTES,verify_linked=False)
        if dataset.status!='ready':raise ValueError('Selected dataset is not ready')
        return info.model_copy(update={'effective_private':info.effective_private or access.effective_private}),dataset.private

    def metadata(self,request):
        """Resolve a request's source and privacy before any content is opened."""
        info,private=self._selected(request)
        return info.source_id,info.effective_private or private

    def execute(self,request,*,lease,check_stop):
        """Prepare exact documents and publish only after a successful clean exit."""
        lease.assert_active()
        if self.lease_verifier(lease) is not True:raise ValueError('Shared preparation lease required')
        selected,_=self._selected(request)
        info=self.assets.asset_view(selected,request.confirm_private)
        info=info.model_copy(update={'effective_private':info.effective_private or selected.effective_private})
        if not info.available:raise ValueError('Current model execution is unavailable')
        def stop():
            check_stop();lease.assert_active()
            if self.lease_verifier(lease) is not True:raise ValueError('Preparation ownership changed')
            current,_=self._selected(request)
            if current.effective_private!=info.effective_private:raise PermissionError('Model privacy changed')
        with self.assets.open_asset(info.asset_id,info.revision,request.confirm_private) as asset:
            with stage_documents(self.assets.data_dir,request.dataset_id,request.expected_dataset_revision,
                                 request.confirm_private,stop) as documents:
                runtime=checked_runtime(self.assets.executor,info,lease,lease_verifier=self.lease_verifier,check_stop=stop)
                started=time.monotonic();budget=runtime.SessionBudget(uuid4().hex,started,started+900)
                with _staged_document(self.assets.data_dir,request.operation_id,canonical(documents.payload()),runtime,stop) as source:
                    operation={'version':1,'mode':'prepare','asset_id':info.asset_id,'asset_revision':info.revision,
                        'base_digest':asset.authority.base_digest,'files':{'documents':source.record('documents.json')},
                        'training':None,'restore_step':None}
                    worker=None
                    try:
                        worker=construct_owned(runtime.ProductWorker,asset,runtime_authority=runtime,
                            job_parent=self.assets.data_dir/'gpt2-work'/request.operation_id,lease=lease,check_stop=stop,
                            operation=operation,inputs={'documents':source},session_budget=budget)
                        if worker.probe.get('guard')!={'outside_read_refused':True,'outside_write_refused':True,'network_refused':True}:
                            raise ValueError('Preparation guard was not confirmed')
                        structure=worker.command('inspect',{})
                        if structure.get('base_digest')!=asset.authority.base_digest or structure.get('shape_class')!=info.shape_class:
                            raise ValueError('Inspected preparation base changed')
                        result=worker.command('prepare',{})
                        worker.close()
                        if worker_unsettled(worker) or not worker.closed or worker.process.returncode!=0 or worker._failure is not None:
                            raise ValueError('Preparation child exit is unconfirmed')
                        stop();runtime.recheck();documents.recheck();source.recheck();asset.recheck(stop)
                        timing={'operation_cpu_seconds','operation_wall_seconds'}
                        if not isinstance(result,dict) or not timing<=set(result):
                            raise ValueError('Preparation duration fields missing')
                        result=dict(result)
                        for key in timing:
                            value=result.pop(key)
                            if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=900:
                                raise ValueError('Preparation duration bound')
                        expected={'name','length','sha256','preparation_revision','base_digest','train_targets','validation_targets','available'}
                        if (set(result)!=expected or result['name']!='preparation.json' or result['available'] is not False
                                or type(result['length']) is not int or not 1<=result['length']<=MAX_PREPARATION_BYTES
                                or result['base_digest']!=asset.authority.base_digest):
                            raise ValueError('Preparation output receipt differs')
                        output=runtime.InputFile.capture(worker.job/'output/preparation.json',limit=MAX_PREPARATION_BYTES)
                        if (output.length,output.sha256)!=(result['length'],result['sha256']):
                            raise ValueError('Prepared output bytes changed')
                        prepared=strict_json(output.read())
                        if (prepared.get('revision')!=result['preparation_revision'] or any(type(result[k]) is not int
                                or result[k]!=prepared.get(k) for k in ('train_targets','validation_targets'))):
                            raise ValueError('Prepared output identity differs')
                        def authorize(value):
                            if value.asset_id!=info.asset_id or value.revision!=info.revision:
                                raise ValueError('Prepared asset differs')
                            stop();runtime.recheck();asset.recheck(stop);output.recheck()
                            return asset.authority
                        return publish_preparation(self.assets.data_dir,documents,info,prepared,request.confirm_private,
                            authorize_asset=authorize,check_stop=stop)
                    except CleanupUnconfirmed as error:
                        _settle(error.worker)
                        raise
                    finally:
                        if worker is not None:_settle(worker)

    def view(self,request,result,confirm_private):
        """Recheck retained preparation bytes and current consent before a result read."""
        current_request=request.model_copy(update={'confirm_private':confirm_private})
        info,private=self._selected(current_request)
        if result.asset_id!=info.asset_id or result.asset_revision!=info.revision:
            raise ValueError('Saved preparation source differs')
        with self.assets.open_asset(info.asset_id,info.revision,confirm_private) as receipt:
            def authorize(value):
                if value.asset_id!=info.asset_id or value.revision!=info.revision:raise ValueError('Preparation asset changed')
                self._selected(current_request);receipt.recheck(lambda:None)
                return receipt.authority
            saved=read_preparation_info(self.assets.data_dir,result.preparation_id,result.revision,confirm_private,
                                        authorize_asset=authorize)
            current_asset=self.assets.asset_view(info,confirm_private)
            final_info,final_private=self._selected(current_request)
            if final_info.asset_id!=info.asset_id or final_info.revision!=info.revision:raise ValueError('Preparation authority changed')
            private=private or final_private or final_info.effective_private
            return saved.model_copy(update={'effective_private':result.effective_private or info.effective_private or private,
                'available':current_asset.available,'reasons':current_asset.reasons if not current_asset.available else saved.reasons})
