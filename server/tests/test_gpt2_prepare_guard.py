"""Preparation metadata shares the strict existing predecessor guard."""
import json
from uuid import uuid4
import pytest
from modellab.errors import LabError
from modellab.tuning.chat_ownership import assert_jobs_settled

@pytest.mark.parametrize('kind',['prepare','compare'])
def test_derived_source_job_checks_opaque_source_without_request_source_field(tmp_path,kind):
    from modellab.fine_tuning.gpt2_contracts import PrepareRequest,CompareRequest,JobInfo,contract_examples
    op=str(uuid4());path=tmp_path/'gpt2-work'/op;path.mkdir(parents=True)
    request=PrepareRequest(asset_id='asset_one',asset_revision='a'*64,dataset_id='a'*12,expected_dataset_revision='b'*64,operation_id=op)
    if kind=='compare':request=CompareRequest.model_validate({**contract_examples()['CompareRequest'],'operation_id':op})
    info=JobInfo(job_id='job_one',operation_id=op,kind=kind,status='queued',result=None,error=None)
    record={'info':info.model_dump(),'request':request.model_dump(),'source_id':'source_one','effective_private':False}
    (path/'job.json').write_text(json.dumps(record));assert_jobs_settled(tmp_path)
    record['source_id']='../private'
    (path/'job.json').write_text(json.dumps(record))
    with pytest.raises(LabError):assert_jobs_settled(tmp_path)
