"""Prior GPT-2 custody uses the same conservative guard as every training kind."""
import json
import os
import subprocess
import sys
from uuid import uuid4

import pytest

from modellab.errors import LabError
from modellab.tuning import chat_ownership as guard


def operation(data, *, kind='admit', status='running'):
    op = str(uuid4())
    path = data / 'gpt2-work' / op
    path.mkdir(parents=True)
    request = dict(source_id='local', operation_id=op, confirm_private=False)
    request.update(expected_config_revision='a'*64) if kind == 'scan' else request.update(scan_id='scan_one', expected_source_revision='a'*64)
    info = dict(job_id='job_one', operation_id=op, kind=kind, status=status, result=None,
                error={'code':'refused', 'message':'Refused.'} if status == 'failed' else None)
    (path / 'job.json').write_text(json.dumps(dict(info=info, request=request,
                                                 source_id='local', effective_private=False)))
    return path


def native(op, receipt=None):
    path = op / ('gpt2-worker-' + uuid4().hex)
    path.mkdir()
    if receipt is not None:
        (path / 'supervisor.json').write_text(json.dumps(receipt))
    return path


def refused(data):
    with pytest.raises(LabError) as error:
        guard.assert_jobs_settled(data)
    assert error.value.code == 'chat_ownership_unresolved'
    assert error.value.status == 409


@pytest.mark.parametrize('status', ['queued','running','failed','interrupted','cancelled'])
@pytest.mark.parametrize('receipt', [None, {'child_exit_confirmed':False,'return_code':None},
                                    {'child_exit_confirmed':True,'return_code':True}])
def test_native_directory_needs_terminal_receipt_in_every_job_state(tmp_path,status,receipt):
    native(operation(tmp_path,status=status),receipt)
    refused(tmp_path)


@pytest.mark.parametrize('code', [0,7,-9])
def test_terminal_native_receipt_proves_exit_despite_interrupted_job(tmp_path,code):
    native(operation(tmp_path,status='interrupted'),{'child_exit_confirmed':True,'return_code':code})
    guard.assert_jobs_settled(tmp_path)


@pytest.mark.parametrize('status',['running','failed','cancelled','interrupted'])
def test_no_child_nonqueued_admit_is_not_assumed_settled(tmp_path,status):
    operation(tmp_path,status=status)
    refused(tmp_path)


def test_checked_queued_admit_precedes_any_native_launch(tmp_path):
    operation(tmp_path,status='queued')
    guard.assert_jobs_settled(tmp_path)


@pytest.mark.parametrize('status',['queued','running','failed','cancelled','interrupted'])
def test_checked_scan_only_record_needs_no_native_receipt(tmp_path,status):
    operation(tmp_path,kind='scan',status=status)
    guard.assert_jobs_settled(tmp_path)


def test_scan_record_cannot_hide_native_child(tmp_path):
    native(operation(tmp_path,kind='scan'))
    refused(tmp_path)


@pytest.mark.parametrize('mutation',['missing','wrong_operation','wrong_source','extra','private_type','kind','duplicate','deep'])
def test_operation_metadata_must_be_checked(tmp_path,mutation):
    op=operation(tmp_path,kind='scan');path=op/'job.json';value=json.loads(path.read_text())
    if mutation=='missing':path.unlink()
    elif mutation=='duplicate':path.write_text('{"info":{},"info":{}}')
    elif mutation=='deep':path.write_text('['*2000+'0'+']'*2000)
    else:
        if mutation=='wrong_operation':value['info']['operation_id']=str(uuid4())
        elif mutation=='wrong_source':value['source_id']='other'
        elif mutation=='extra':value['extra']=1
        elif mutation=='private_type':value['effective_private']=1
        elif mutation=='kind':value['info']['kind']='unknown'
        path.write_text(json.dumps(value))
    refused(tmp_path)


@pytest.mark.parametrize('where',['root','operation','job','receipt','metadata','sentinel'])
def test_nested_links_refuse_without_following(tmp_path,where):
    outside=tmp_path/'outside';outside.mkdir();(outside/'evidence').write_bytes(b'preserve')
    op=operation(tmp_path,kind='scan');job=native(op,{'child_exit_confirmed':True,'return_code':0})
    target={'root':tmp_path/'gpt2-work','operation':op,'job':job,'receipt':job/'supervisor.json',
            'metadata':op/'job.json','sentinel':op/('outside-sentinel-'+job.name)}[where]
    if target.exists():target.rename(target.with_name(target.name+'-old'))
    target.symlink_to(outside,target_is_directory=True)
    refused(tmp_path)
    assert (outside/'evidence').read_bytes()==b'preserve'


def test_known_plain_metadata_and_sentinel_are_not_native_receipts(tmp_path):
    op=operation(tmp_path,kind='scan')
    (op/('.job_'+uuid4().hex)).write_text('{}')
    (op/('outside-sentinel-gpt2-worker-'+uuid4().hex)).write_bytes(b'sentinel')
    guard.assert_jobs_settled(tmp_path)


@pytest.mark.parametrize('name',['unexpected','gpt2-worker-','outside-sentinel-unknown'])
def test_unknown_operation_entry_refuses(tmp_path,name):
    op=operation(tmp_path,kind='scan');(op/name).write_text('')
    refused(tmp_path)


def test_receipt_replacement_and_root_replacement_during_read_refuse(tmp_path,monkeypatch):
    op=operation(tmp_path);job=native(op,{'child_exit_confirmed':True,'return_code':0})
    read=os.read;changed=False
    def replacing(fd,size):
        nonlocal changed
        raw=read(fd,size)
        if not changed and b'child_exit_confirmed' in raw:
            changed=True
            (job/'supervisor.json').rename(job/'previous')
            (job/'supervisor.json').write_text('{"child_exit_confirmed":false,"return_code":null}')
        return raw
    monkeypatch.setattr(os,'read',replacing)
    refused(tmp_path)


def test_nested_entry_budget_is_global(tmp_path,monkeypatch):
    operation(tmp_path,kind='scan');operation(tmp_path,kind='scan')
    monkeypatch.setattr(guard,'MAX_ENTRIES',3)  # Two operations plus their two metadata files.
    refused(tmp_path)


def test_nested_byte_budget_is_global(tmp_path,monkeypatch):
    first=operation(tmp_path,kind='scan');operation(tmp_path,kind='scan')
    monkeypatch.setattr(guard,'MAX_TOTAL_BYTES',(first/'job.json').stat().st_size)
    refused(tmp_path)


def test_metadata_and_receipt_bounds_and_fifo(tmp_path):
    op=operation(tmp_path,kind='scan');(op/'job.json').unlink();os.mkfifo(op/'job.json')
    refused(tmp_path)


def test_actual_prior_child_blocks_guard_until_owned_exit_receipt(tmp_path):
    op=operation(tmp_path);job=native(op)
    child=subprocess.Popen([sys.executable,'-c',
        'import pathlib,sys; sys.stdin.read(1); pathlib.Path(sys.argv[1]).write_text("finished")',
        str(job/'finished.txt')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        assert child.poll() is None
        refused(tmp_path)
        assert (op/'job.json').exists() and job.exists()
        _,error=child.communicate(b'1',timeout=5)
        assert child.returncode==0,error.decode()
        assert (job/'finished.txt').read_text()=='finished'
        (job/'supervisor.json').write_text(json.dumps({'child_exit_confirmed':True,'return_code':child.returncode}))
        guard.assert_jobs_settled(tmp_path)
    finally:
        if child.poll() is None:child.kill();child.communicate(timeout=5)


def test_operation_metadata_change_after_read_refuses(tmp_path,monkeypatch):
    op=operation(tmp_path);native(op,{'child_exit_confirmed':True,'return_code':0})
    read=os.read;changed=False
    def replacing(fd,size):
        nonlocal changed
        raw=read(fd,size)
        if not changed and b'child_exit_confirmed' in raw:
            changed=True
            value=json.loads((op/'job.json').read_text());value['source_id']='swapped'
            (op/'job.json').write_text(json.dumps(value))
        return raw
    monkeypatch.setattr(os,'read',replacing)
    refused(tmp_path)


def test_root_replacement_during_nested_read_refuses(tmp_path,monkeypatch):
    op=operation(tmp_path);native(op,{'child_exit_confirmed':True,'return_code':0})
    read=os.read;changed=False
    def replacing(fd,size):
        nonlocal changed
        raw=read(fd,size)
        if not changed and b'child_exit_confirmed' in raw:
            changed=True
            (tmp_path/'gpt2-work').rename(tmp_path/'old-work')
            (tmp_path/'gpt2-work').mkdir()
        return raw
    monkeypatch.setattr(os,'read',replacing)
    refused(tmp_path)


def test_both_root_metadata_share_one_byte_budget(tmp_path,monkeypatch):
    op=operation(tmp_path,kind='scan')
    chat=tmp_path/'chat-tuning-jobs/worker-old';chat.mkdir(parents=True)
    raw=json.dumps({'child_exit_confirmed':True,'return_code':0})
    (chat/'supervisor.json').write_text(raw)
    monkeypatch.setattr(guard,'MAX_TOTAL_BYTES',(op/'job.json').stat().st_size+len(raw)-1)
    refused(tmp_path)


def test_completed_scan_snapshot_is_checked_without_native_work(tmp_path):
    from modellab.fine_tuning import gpt2_contracts as c
    op=operation(tmp_path,kind='scan');path=op/'job.json';value=json.loads(path.read_text())
    result=c.contract_examples()['ScanReceipt'];result['source_id']='local'
    value['info'].update(status='complete',result=result)
    path.write_text(json.dumps(value))
    guard.assert_jobs_settled(tmp_path)


def test_oversized_operation_metadata_refuses(tmp_path):
    op=operation(tmp_path,kind='scan');(op/'job.json').write_bytes(b' ' * (65536+1))
    refused(tmp_path)


@pytest.mark.parametrize('kind',['gpt','embedding','minilm','chat_tuning'])
def test_nested_unconfirmed_child_reaches_existing_all_kind_entry_guards(tmp_path,kind):
    from types import SimpleNamespace
    from modellab.training.worker import TrainingWorker
    from modellab.training.runs import RunStore
    from modellab.events import EventBus
    native(operation(tmp_path))
    worker=TrainingWorker(tmp_path,EventBus(),RunStore(tmp_path))
    with pytest.raises(LabError) as restored:
        worker._prepare_continuation(SimpleNamespace(kind=kind),1,None,'cpu')
    assert restored.value.code=='chat_ownership_unresolved'
    with pytest.raises(LabError) as launched:
        worker._launch(SimpleNamespace(id=kind),SimpleNamespace(id='uncreated'),'cpu',None,None)
    assert launched.value.code=='chat_ownership_unresolved'
