"""Strict run-owned predecessor records share the all-kind native guard."""
import json
from uuid import uuid4

import pytest
from modellab.errors import LabError
from modellab.tuning.chat_ownership import assert_jobs_settled


def operation(tmp_path, phase='queued'):
    op=str(uuid4()); path=tmp_path/'gpt2-work'/op;path.mkdir(parents=True)
    value=dict(version=1,kind='train',run_id='a'*12,lineage_revision='b'*64,operation_id=op,phase=phase)
    (path/'run.json').write_text(json.dumps(value));return path


def terminal(path):
    child=path/('gpt2-worker-'+uuid4().hex);child.mkdir()
    (child/'supervisor.json').write_text(json.dumps(dict(child_exit_confirmed=True,return_code=0)))
    return child


def test_checked_queued_run_is_safe_before_constructor(tmp_path):
    operation(tmp_path);assert_jobs_settled(tmp_path)


def test_restored_closed_segment_passes_launch_guard_without_current_exclusion(tmp_path):
    path=operation(tmp_path,'running');terminal(path);assert_jobs_settled(tmp_path)


@pytest.mark.parametrize('phase',['running','interrupted','settled'])
def test_failed_constructor_without_native_receipt_is_not_inferred_settled(tmp_path,phase):
    operation(tmp_path,phase)
    with pytest.raises(LabError):assert_jobs_settled(tmp_path)


def test_queued_training_cannot_hide_unconfirmed_child(tmp_path):
    child=terminal(operation(tmp_path));(child/'supervisor.json').unlink()
    with pytest.raises(LabError):assert_jobs_settled(tmp_path)


@pytest.mark.parametrize('change',[{'run_id':'invalid'},{'version':True},{'kind':'scan'},{'phase':'complete'},{'extra':1}])
def test_run_record_is_strict_bounded_server_identity(tmp_path,change):
    path=operation(tmp_path);record=json.loads((path/'run.json').read_text());record.update(change)
    (path/'run.json').write_text(json.dumps(record))
    with pytest.raises(LabError):assert_jobs_settled(tmp_path)


def test_ambiguous_job_and_run_records_refuse(tmp_path):
    path=operation(tmp_path);(path/'job.json').write_text('{}')
    with pytest.raises(LabError):assert_jobs_settled(tmp_path)


def test_prepare_job_record_checks_opaque_source_without_request_source_field(tmp_path):
    from modellab.fine_tuning.gpt2_contracts import PrepareRequest,JobInfo
    op=str(uuid4());path=tmp_path/'gpt2-work'/op;path.mkdir(parents=True)
    request=PrepareRequest(asset_id='asset_one',asset_revision='a'*64,dataset_id='a'*12,expected_dataset_revision='b'*64,operation_id=op)
    info=JobInfo(job_id='job_one',operation_id=op,kind='prepare',status='queued',result=None,error=None)
    record={'info':info.model_dump(),'request':request.model_dump(),'source_id':'source_one','effective_private':False}
    (path/'job.json').write_text(json.dumps(record));assert_jobs_settled(tmp_path)
    record['source_id']='../private'
    (path/'job.json').write_text(json.dumps(record))
    with pytest.raises(LabError):assert_jobs_settled(tmp_path)
