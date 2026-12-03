import importlib
from types import SimpleNamespace
import pytest
import torch

def evaluator():return importlib.import_module('chat_tuning.evaluate')

class Model(torch.nn.Module):
    def forward(self,input_ids,**kwargs):
        # Known uniform logits, causal answer-only NLL = log(8).
        return SimpleNamespace(logits=torch.zeros((*input_ids.shape,8)))

class Tokenizer:
    def decode(self,ids,**kwargs):return ''.join(str(x) for x in ids)

def test_actual_answer_only_loss_denominator_and_candidate():
    e=evaluator();model=Model()
    result=e.measure_loss(model,{'input_ids':[1,2,3,4],'labels':[-100,-100,3,4]},'cpu')
    assert result['valid_labels']==2
    assert result['nll_sum']==pytest.approx(2*torch.log(torch.tensor(8.)).item())
    assert result['target_observation']['token_id']==3
    assert result['target_observation']['probability']==pytest.approx(1/8)

def test_cap_retains_actual_partial_ids_and_text():
    e=evaluator();progress=[]
    result=e.greedy_reply(Model(),Tokenizer(),[1,2],'cpu',dict(max_new_tokens=3,eos_token_ids=[7]),progress.append)
    assert result['status']=='incomplete' and result['generated_ids']==[0,0,0]
    assert result['reply']=='000' and len(progress)==4

def test_stop_id_is_observed_not_invented():
    e=evaluator()
    result=e.greedy_reply(Model(),Tokenizer(),[1,2],'cpu',dict(max_new_tokens=3,eos_token_ids=[0]),lambda value:None)
    assert result['status']=='complete' and result['generated_ids']==[0]
    assert result['reply']=='' and result['stop_token_id']==0

def test_no_targets_is_refused():
    e=evaluator()
    with pytest.raises(ValueError):e.measure_loss(Model(),{'input_ids':[1,2],'labels':[-100,-100]},'cpu')

def test_frozen_heldout_prefixes_with_actual_local_tokenizer():
    import os,json
    from pathlib import Path
    bundle=os.environ.get('MODELLAB_TEST_QWEN_BUNDLE')
    if not bundle:pytest.skip('Explicit approved local tokenizer fixture required')
    from transformers import AutoTokenizer
    from chat_tuning.common import policy
    root=Path(__file__).resolve().parents[3]
    fixture=json.loads((root/'server/modellab/tuning/authored_chat.json').read_bytes())
    tok=AutoTokenizer.from_pretrained(bundle,local_files_only=True,trust_remote_code=False)
    e=evaluator();rows=[r for r in fixture['rows'] if r['split']!='train']
    frozen={**policy(),'case_inputs':json.loads((root/'server/modellab/tuning/authored_chat_inputs.json').read_bytes())['cases']}
    assert not set(r['id'] for r in rows)&set(policy()['case_inputs'])
    for row in rows:
        prepared,observed=e.prepare_case(tok,row,frozen)
        assert observed['input_ids']==frozen['case_inputs'][row['id']]['input_ids']
        assert sum(i!=-100 for i in prepared['labels'])==prepared['end_marker_position']+1-prepared['answer_start']
    with pytest.raises(ValueError,match='training'):
        e.prepare_case(tok,fixture['rows'][0],policy())
