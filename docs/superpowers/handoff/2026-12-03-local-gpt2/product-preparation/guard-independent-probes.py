import json
from uuid import uuid4
import pytest
from modellab.errors import LabError
from modellab.tuning.chat_ownership import assert_jobs_settled

@pytest.mark.parametrize('status',['queued','running','failed','cancelled','interrupted'])
@pytest.mark.parametrize('child',['none','missing','false','confirmed'])
def test_prepare_custody(status,child,tmp_path):
 op=str(uuid4());p=tmp_path/'gpt2-work'/op;p.mkdir(parents=True)
 info={'job_id':'job_one','operation_id':op,'kind':'prepare','status':status,'result':None,'error':{'code':'refused','message':'Refused.'} if status=='failed' else None}
 req={'asset_id':'asset_one','asset_revision':'a'*64,'dataset_id':'a'*12,'expected_dataset_revision':'b'*64,'operation_id':op,'confirm_private':False}
 (p/'job.json').write_text(json.dumps({'info':info,'request':req,'source_id':'source_one','effective_private':False}))
 if child!='none':
  c=p/('gpt2-worker-'+uuid4().hex);c.mkdir()
  if child!='missing':(c/'supervisor.json').write_text(json.dumps({'child_exit_confirmed':child=='confirmed','return_code':0}))
 if child=='confirmed' or (child=='none' and status=='queued'):assert_jobs_settled(tmp_path)
 else:
  with pytest.raises(LabError):assert_jobs_settled(tmp_path)
