"""Real non-heavy ownership and private-safe immutable own-example reads."""
import json
import os
from uuid import uuid4
import pytest
from test_qwen_examples_contract import rows,encode
from modellab.events import EventBus
from modellab.training.runs import RunStore
from modellab.training.worker import TrainingWorker


@pytest.fixture
def service(tmp_path):
    from modellab.fine_tuning.qwen_data import ExamplesService
    worker=TrainingWorker(tmp_path,EventBus(),RunStore(tmp_path))
    result=ExamplesService(worker)
    yield result
    worker.shutdown()


def request(**changes):
    from modellab.fine_tuning.qwen_contracts import ImportRequest
    return ImportRequest(display_name='My examples',reviewed=True,operation_id=str(uuid4()),**changes)


def test_private_bytes_require_current_consent(service,monkeypatch):
    from modellab.fine_tuning import qwen_data as d
    raw=encode(rows())
    with pytest.raises(PermissionError):service.import_bytes(raw,request())
    info=service.import_bytes(raw,request(confirm_private=True))
    assert info.effective_private and info.display_name=='Private examples'
    with pytest.raises(PermissionError):
        with service.read(info.examples_id,info.revision,confirm_private=False,operation_id=str(uuid4())):pytest.fail('private read')
    with service.read(info.examples_id,info.revision,confirm_private=True,operation_id=str(uuid4())) as owned:
        assert owned.document.rows[0].reference=='Answer 0.'
        service.revoke(info.examples_id)
        with pytest.raises(PermissionError):owned.recheck()
    with pytest.raises(PermissionError):
        with service.read(info.examples_id,info.revision,confirm_private=True,operation_id=str(uuid4())):pass


def test_import_atomic_and_idempotent(service):
    raw=encode(rows());req=request(confirm_private=True)
    first=service.import_bytes(raw,req)
    assert service.import_bytes(raw,req)==first
    with pytest.raises(ValueError):service.import_bytes(raw+b'\n',req)
    assert len(list((service.data_dir/'qwen-examples').iterdir()))==1
    assert service.list_examples()==[first]
    for name in ('raw.jsonl','rows.json','manifest.json'):
        assert (service.data_dir/'qwen-examples'/first.examples_id/name).stat().st_mode&0o222==0
    service.revoke(first.examples_id)
    with pytest.raises(PermissionError):service.import_bytes(raw,req)


def test_import_owns_reset_but_not_native_slot(service):
    from modellab.fine_tuning.qwen_data import import_examples
    req=request(confirm_private=True)
    with service.operation(req.operation_id) as check:
        assert service.worker.work_status()[2] and not service.worker._busy()
        with service.worker.auxiliary_operation('other-model',lambda:False) as heavy:
            import_examples(service.data_dir,encode(rows()),req,check)
            heavy.confirm_teardown()
        assert service.worker.work_status()[2]
    assert not service.worker.work_status()[2]


@pytest.mark.parametrize('change',['symlink','hardlink','replace_directory','mutate'])
def test_owned_rechecks_refuse_replaced_files(service,change):
    info=service.import_bytes(encode(rows()),request(confirm_private=True))
    with service.read(info.examples_id,info.revision,confirm_private=True,operation_id=str(uuid4())) as owned:
        folder=service.data_dir/'qwen-examples'/info.examples_id;path=folder/'raw.jsonl'
        if change=='symlink':path.unlink();path.symlink_to(folder/'rows.json')
        elif change=='hardlink':os.link(path,folder/'extra-link')
        elif change=='replace_directory':folder.rename(folder.with_name('old'));folder.mkdir()
        else:path.chmod(0o600);path.write_bytes(path.read_bytes()+b' ')
        with pytest.raises((ValueError,OSError)):owned.recheck()


def test_cancelled_import_never_publishes(service):
    calls=[0]
    def stop():
        calls[0]+=1
        if calls[0]>=8:raise InterruptedError('cancelled')
    with pytest.raises(InterruptedError):service.import_bytes(encode(rows()),request(confirm_private=True),check_stop=stop)
    assert not list((service.data_dir/'qwen-examples').glob('*/manifest.json'))
    assert not service.worker.work_status()[2]


@pytest.fixture
def client(service):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from modellab.fine_tuning.qwen_routes import router
    app=FastAPI();app.state.qwen_examples=service;app.include_router(router)
    with TestClient(app) as value:yield value


def test_real_import_read_routes_are_private_and_no_store(client,service):
    req=request(confirm_private=True).model_copy(update={'display_name':'Café 🐈'})
    header=json.dumps(req.model_dump(mode='json'),ensure_ascii=True)
    response=client.post('/api/fine-tuning/qwen/examples',headers={'X-Qwen-Import':header,'Content-Type':'application/x-ndjson'},content=encode(rows()))
    assert response.status_code==200,response.text
    assert response.headers['cache-control']=='no-store'
    info=response.json();path='/api/fine-tuning/qwen/examples/'+info['examples_id']+'/read'
    body=dict(expected_revision=info['revision'],operation_id=str(uuid4()))
    assert client.post(path,json=body).status_code==403
    response=client.post(path,json={**body,'confirm_private':True})
    assert response.status_code==200 and len(response.json()['rows'])==3
    passive=client.get('/api/fine-tuning/qwen/examples')
    assert 'Answer 0.' not in passive.text and 'Café' not in passive.text
    assert passive.headers['cache-control']=='no-store'
    service.revoke(info['examples_id'])
    assert client.post(path,json={**body,'confirm_private':True}).status_code==403
    assert not client.get('/api/fine-tuning/qwen/setup').json()['training_available']


@pytest.mark.parametrize('header',['{}','{"reviewed":true,"reviewed":true}','{"display_name":NaN}','{"path":"private-secret"}'])
def test_invalid_header_never_consumes_body(client,service,header):
    read=[]
    def body():read.append(True);yield b'private-secret'
    response=client.post('/api/fine-tuning/qwen/examples',headers={'X-Qwen-Import':header,'Content-Type':'application/x-ndjson'},content=body())
    assert response.status_code in (409,422)
    assert 'private-secret' not in response.text and response.headers['cache-control']=='no-store'
    assert not read and not service.worker.work_status()[2]


def test_stream_limit_without_content_length_is_enforced(client,service):
    req=request(confirm_private=True)
    response=client.post('/api/fine-tuning/qwen/examples',headers={'X-Qwen-Import':req.model_dump_json(),'Content-Type':'application/x-ndjson'},content=iter([b' '*524288,b' '*524289]))
    assert response.status_code==413 and response.headers['cache-control']=='no-store'
    assert not service.worker.work_status()[2]
    assert not list((service.data_dir/'qwen-examples').glob('*/manifest.json'))


def test_scope_refuses_data_root_replacement_before_writes(service):
    from modellab.fine_tuning.qwen_data import import_examples
    req=request(confirm_private=True)
    with service.operation(req.operation_id) as check:
        old=service.data_dir.with_name(service.data_dir.name+'-replaced')
        service.data_dir.rename(old);service.data_dir.mkdir()
        try:
            with pytest.raises((ValueError,OSError)):import_examples(service.data_dir,encode(rows()),req,check)
            assert not list(service.data_dir.iterdir())
        finally:
            service.data_dir.rmdir();old.rename(service.data_dir)


def test_undeclared_owned_file_refuses_reopen(service):
    info=service.import_bytes(encode(rows()),request(confirm_private=True))
    (service.data_dir/'qwen-examples'/info.examples_id/'extra').write_bytes(b'unknown')
    with pytest.raises((ValueError,OSError)):
        with service.read(info.examples_id,info.revision,confirm_private=True,operation_id=str(uuid4())):pass


def test_unconfirmed_descriptor_cleanup_keeps_real_import_lease(service):
    context=service.operation(str(uuid4()));scope=context.__enter__();settled=[False]
    def close():
        if not settled[0]:raise OSError('Injected close uncertainty')
    scope.held.callback(close)
    with pytest.raises(RuntimeError):context.__exit__(None,None,None)
    assert service.worker.work_status()[2] and not scope.settled
    settled[0]=True
    # A failed-close callback cannot be inferred settled by generic finally.
    # Explicit test recovery after the injected resource itself is confirmed.
    try:
        with pytest.raises(RuntimeError):scope.close()
        assert not scope.settled
    finally:
        # Test-only disposal after the injected resource itself was settled;
        # production deliberately has no guessed-close recovery operation.
        scope.settled=True;scope.lease.confirm_teardown();scope.lease.release()
    assert not service.worker.work_status()[2]


def test_private_header_refuses_before_stream_receive(client):
    read=[]
    def body():read.append(True);yield encode(rows())
    response=client.post('/api/fine-tuning/qwen/examples',headers={'X-Qwen-Import':request().model_dump_json(),'Content-Type':'application/x-ndjson'},content=body())
    assert response.status_code==403 and response.headers['cache-control']=='no-store' and not read


def test_stream_ownership_revocation_returns_no_store_and_no_publication(client,service):
    req=request(confirm_private=True)
    def body():
        yield b' '
        lease=service.worker._auxiliary_scans[req.operation_id]
        lease.cancelled.set()
        yield encode(rows())
    response=client.post('/api/fine-tuning/qwen/examples',headers={'X-Qwen-Import':req.model_dump_json(),'Content-Type':'application/x-ndjson'},content=body())
    assert response.status_code==409 and response.headers['cache-control']=='no-store'
    assert not service.worker.work_status()[2]
    assert not list((service.data_dir/'qwen-examples').glob('*/manifest.json'))


def test_owned_bounded_read_detects_growth(service,monkeypatch):
    from modellab.fine_tuning import qwen_data as d
    info=service.import_bytes(encode(rows()),request(confirm_private=True))
    target=service.data_dir/'qwen-examples'/info.examples_id/'raw.jsonl';inode=target.stat().st_ino
    original=os.pread;changed=[]
    def read(fd,size,offset):
        block=original(fd,size,offset)
        if os.fstat(fd).st_ino==inode and not changed:
            changed.append(True);target.chmod(0o600)
            with target.open('ab') as stream:stream.write(b' '*1048576)
        return block
    monkeypatch.setattr(d.os,'pread',read)
    with pytest.raises((ValueError,OSError)):
        with service.read(info.examples_id,info.revision,confirm_private=True,operation_id=str(uuid4())):pytest.fail('grown content read')
    assert changed


def test_import_failed_atomic_rename_leaves_no_owned_receipt(service,monkeypatch):
    from modellab.fine_tuning import qwen_data as d
    req=request(confirm_private=True)
    def refuse(*args):raise OSError('Injected exclusive publication failure')
    monkeypatch.setattr(d.Folder,'rename_exclusive',refuse)
    with pytest.raises(OSError):service.import_bytes(encode(rows()),req)
    assert not list((service.data_dir/'qwen-examples').iterdir())
    assert not service.worker.work_status()[2]
    with pytest.raises(ValueError,match='interrupted_import'):service.import_bytes(encode(rows()),req)


def test_duplicate_active_operation_has_bounded_no_store_error(client,service):
    req=request(confirm_private=True)
    with service.operation(req.operation_id):
        response=client.post('/api/fine-tuning/qwen/examples',headers={'X-Qwen-Import':req.model_dump_json(),'Content-Type':'application/x-ndjson'},content=encode(rows()))
        assert response.status_code==409 and response.headers['cache-control']=='no-store'


def test_import_request_does_not_satisfy_read_consent_after_reopen(client):
    req=request(confirm_private=True)
    info=client.post('/api/fine-tuning/qwen/examples',headers={'X-Qwen-Import':req.model_dump_json(),'Content-Type':'application/x-ndjson'},content=encode(rows())).json()
    response=client.post('/api/fine-tuning/qwen/examples/'+info['examples_id']+'/read',json=dict(expected_revision=info['revision'],operation_id=str(uuid4()),confirm_private=False))
    assert response.status_code==403


def test_read_pagination_preserves_every_row_and_public_name(client,service):
    req=request(private=False)
    info=service.import_bytes(encode(rows(35,12)),req)
    assert not info.effective_private and info.display_name==req.display_name
    seen=[];offset=0
    while offset is not None:
        response=client.post('/api/fine-tuning/qwen/examples/'+info.examples_id+'/read',json=dict(expected_revision=info.revision,operation_id=str(uuid4()),offset=offset,limit=16))
        assert response.status_code==200,response.text
        value=response.json();seen.extend(row['id'] for row in value['rows']);offset=value['next_offset']
    assert seen==[row['id'] for row in rows(35,12)]


def test_denied_read_never_opens_raw_or_canonical_bytes(service,monkeypatch):
    from modellab.fine_tuning import qwen_data as d
    info=service.import_bytes(encode(rows()),request(confirm_private=True))
    opened=[];original=os.open
    def track(name,*args,**kwargs):
        if name in ('raw.jsonl','rows.json'):opened.append(name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(d.os,'open',track)
    with pytest.raises(PermissionError):
        with service.read(info.examples_id,info.revision,confirm_private=False,operation_id=str(uuid4())):pass
    assert not opened


def test_nonheavy_import_does_not_block_ordinary_queue_claim(service):
    with service.operation(str(uuid4())):
        run=service.worker.store.create('gpt',{'steps':1})
        claim=service.worker._claim_next()
        assert claim[0]==run.id and service.worker.work_status()[2]
        with service.worker._changed:service.worker._release_claim()
        service.worker.store.set_status(run.id,'stopped')
    assert not service.worker.work_status()[2]


def test_import_refuses_structural_worker_before_any_owned_write(tmp_path):
    from contextlib import contextmanager
    from types import SimpleNamespace
    from modellab.fine_tuning.qwen_data import ExamplesService
    class FakeWorker:
        data_dir=tmp_path
        @contextmanager
        def auxiliary_job(self,**kwargs):
            yield SimpleNamespace(operation_id=kwargs['operation_id'],assert_active=lambda:None,
                register_owner=lambda *args:None,confirm_teardown=lambda:None)
    with pytest.raises((PermissionError,TypeError,ValueError)):
        ExamplesService(FakeWorker()).import_bytes(encode(rows()),request(confirm_private=True))
    assert not (tmp_path/'qwen-examples').exists()


@pytest.mark.parametrize('invalid',['structural','foreign','heavy','operation','stale','unissued'])
def test_import_refuses_wrong_concrete_lease_before_open(service,tmp_path,monkeypatch,invalid):
    from contextlib import contextmanager,ExitStack
    from types import SimpleNamespace
    from modellab.training import auxiliary
    req=request(confirm_private=True)
    other_root=tmp_path/'foreign';other_root.mkdir()
    other=TrainingWorker(other_root,EventBus(),RunStore(other_root))
    original=auxiliary.job
    with ExitStack() as stack:
        stack.callback(other.shutdown)
        if invalid=='structural':
            lease=SimpleNamespace(operation_id=req.operation_id,assert_active=lambda:None,
                register_owner=lambda *args:None,confirm_teardown=lambda:None)
        elif invalid=='unissued':
            lease=auxiliary.AuxiliaryLease(service.worker,req.operation_id,heavy=False)
        else:
            lease=stack.enter_context(original(other if invalid=='foreign' else service.worker,
                operation_id=str(uuid4()) if invalid=='operation' else req.operation_id,
                kind='admit' if invalid=='heavy' else 'import',check_stop=lambda:None))
            stack.callback(lambda: None if lease.finished.is_set() else lease.confirm_teardown())
            if invalid=='stale':lease.confirm_teardown();lease.release()
        @contextmanager
        def substituted(*args,**kwargs):yield lease
        monkeypatch.setattr(auxiliary,'job',substituted)
        with pytest.raises((PermissionError,ValueError,RuntimeError)):
            service.import_bytes(encode(rows()),req)
        assert not (service.data_dir/'qwen-examples').exists()


@pytest.mark.parametrize('changed',['service','worker'])
def test_import_refuses_rebound_service_or_worker_root(service,tmp_path,changed):
    original=service.data_dir
    other=tmp_path/'other';other.mkdir()
    target=service if changed=='service' else service.worker
    target.data_dir=other
    try:
        with pytest.raises((PermissionError,ValueError,RuntimeError)):
            service.import_bytes(encode(rows()),request(confirm_private=True))
        assert not (original/'qwen-examples').exists()
        assert not (other/'qwen-examples').exists()
    finally:target.data_dir=original
