import importlib.util
import json
import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def test_answer_mask_is_native_suffix():
    assert importlib.util.find_spec('chat_tuning.targets') is not None, 'native target preparer missing'
    from chat_tuning.targets import admit, positions
    class Tokenizer:
        added_tokens_decoder={}
        def apply_chat_template(self,messages,add_generation_prompt,**kw):
            return 'P' if add_generation_prompt else 'P'+messages[-1]['content']+'<|im_end|>\n'
        def __call__(self,text,**kw):
            return {'input_ids':{'P':[1], 'PA':[1,2], 'PA<|im_end|>\n':[1,2,151645,3],'<|im_end|>':[151645],'\n':[3]}[text]}
    row={'id':'a','family':'a','messages':[{'role':'user','content':'Q'},{'role':'assistant','content':'A'}]}
    result=admit(Tokenizer(),row)
    assert result['labels']==[-100,2,151645,-100]
    assert positions(result)==[{'target_position':1,'predicted_by':0,'token_id':2},{'target_position':2,'predicted_by':1,'token_id':151645}]
    for answer in [' A','A\n','<think>A','']:
        row['messages'][-1]['content']=answer
        with pytest.raises(ValueError):admit(Tokenizer(),row)

def test_checkpoint_is_one_strict_object(tmp_path):
    assert importlib.util.find_spec('chat_tuning.checkpoint') is not None, 'single safetensors checkpoint missing'
    import torch
    from chat_tuning.checkpoint import save,restore
    p=torch.nn.Parameter(torch.ones(2,3));named={'x':p}
    optimizer=torch.optim.AdamW([p],lr=.0002,foreach=False,fused=False)
    identity={'device':'cpu','recipe':'fixed'}
    path=tmp_path/'step.safetensors'
    save(path,0,named,optimizer,identity)
    assert len(list(tmp_path.iterdir()))==1
    restore(path,0,named,optimizer,identity)
    with pytest.raises(ValueError):restore(path,1,named,optimizer,identity)
    p.sum().backward();optimizer.step()
    path1=tmp_path/'step1.safetensors';save(path1,1,named,optimizer,identity)
    expected=p.detach().clone();p.data.zero_()
    restore(path1,1,named,optimizer,identity)
    assert torch.equal(p,expected)
    with pytest.raises(ValueError):restore(path1,1,named,optimizer,{'device':'mps'})

def test_checkpoint_refuses_nonfinite_before_publication(tmp_path):
    import torch
    from chat_tuning.checkpoint import save
    p=torch.nn.Parameter(torch.tensor([float('nan')]))
    with pytest.raises(ValueError):save(tmp_path/'bad.safetensors',0,{'x':p},torch.optim.AdamW([p]),{'device':'cpu'})
    assert list(tmp_path.iterdir())==[]

def test_native_preparation_and_unicode_boundaries():
    from chat_tuning.common import policy
    from chat_tuning.prepare import prepare_rows
    from chat_tuning.targets import admit
    from transformers import AutoTokenizer
    import os
    source=os.environ.get('MODELLAB_TEST_QWEN_BUNDLE')
    if not source:pytest.skip('explicit checked local tokenizer fixture required')
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True,trust_remote_code=False)
    frozen=policy();rows=prepare_rows(tok,frozen['train_rows'])
    assert len(rows)==4
    assert all(r['labels'][r['assistant_start']]>=0 for r in rows)
    row={'id':'unicode','family':'unicode','messages':[{'role':'user','content':'é界'},{'role':'assistant','content':'Café 世界.'}]}
    result=admit(tok,row)
    assert result['rendered'].endswith('Café 世界.<|im_end|>\n')
    for answer in ['\nCafé',' Café','Café ','<think>Café','']:
        row['messages'][-1]['content']=answer
        with pytest.raises(ValueError):admit(tok,row)
    row['messages'][-1]['content']='word '*200
    with pytest.raises(ValueError):admit(tok,row)
    row['messages']=[{'role':'assistant','content':'A'}]
    with pytest.raises(ValueError):admit(tok,row)

def test_read_identity_ignores_access_time_only(tmp_path):
    from chat_tuning.common import file_identity
    import os
    p=tmp_path/'read';p.write_text('x')
    before=p.stat()
    values=list(before);values[7]=before.st_atime-100
    changed_access=os.stat_result(values)
    # Stable read identity excludes atime, but includes inode, size and mtime/ctime.
    assert file_identity(before)[:3]==file_identity(changed_access)[:3]
    assert len(file_identity(before))==6

@pytest.mark.parametrize('change',['extra','negative_moment','nonfinite','counter','rng','shape','metadata'])
def test_corrupt_restore_never_changes_live_state(tmp_path,change):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    from chat_tuning.checkpoint import save,restore
    p=torch.nn.Parameter(torch.ones(2,3));opt=torch.optim.AdamW([p],foreach=False,fused=False)
    p.sum().backward();opt.step()
    identity={'device':'cpu'};path=tmp_path/'state.safetensors';save(path,1,{'x':p},opt,identity)
    tensors=load_file(path)
    with safe_open(path,framework='pt') as f:metadata=f.metadata()
    if change=='extra':tensors['surprise']=torch.tensor(1.)
    if change=='negative_moment':tensors['adam.exp_avg_sq.x'].fill_(-1)
    if change=='nonfinite':tensors['adapter.x'].fill_(float('inf'))
    if change=='counter':tensors['adam.step.x'].fill_(2)
    if change=='rng':tensors['rng.cpu']=torch.zeros_like(tensors['rng.cpu'])
    if change=='shape':tensors['adapter.x']=torch.ones(6)
    if change=='metadata':metadata['surprise']='x'
    save_file(tensors,path,metadata=metadata)
    before=p.detach().clone();rng=torch.get_rng_state().clone();moment=opt.state[p]['exp_avg'].clone()
    with pytest.raises(ValueError):restore(path,1,{'x':p},opt,identity)
    assert torch.equal(p,before) and torch.equal(torch.get_rng_state(),rng)
    assert torch.equal(opt.state[p]['exp_avg'],moment)

def test_target_measurements_use_one_shift_and_native_denominator():
    from chat_tuning.maths import target_measurements
    import math,torch
    logits=torch.tensor([[[0.,1.,2.],[2.,1.,0.],[0.,0.,0.],[9.,0.,0.]]])
    example={'input_ids':[0,2,1,0],'labels':[-100,2,1,-100]}
    native=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,3),torch.tensor(example['labels'][1:]),ignore_index=-100).item()
    rows,mean=target_measurements(logits,example,native)
    assert [(r['predicted_by'],r['target_position']) for r in rows]==[(0,1),(1,2)]
    assert math.isclose(mean,native,abs_tol=2e-5)
    assert rows[0]['probability']==pytest.approx(torch.softmax(logits[0,0],0)[2].item())

def test_accelerator_history_is_bounded_with_lifetime_peaks(monkeypatch):
    from chat_tuning.maths import AcceleratorSamples
    import torch
    sampler=AcceleratorSamples(True)
    monkeypatch.setattr(torch.mps,'current_allocated_memory',lambda:5)
    monkeypatch.setattr(torch.mps,'recommended_max_memory',lambda:100)
    counter=iter([1000]+[7]*16000)
    monkeypatch.setattr(torch.mps,'driver_allocated_memory',lambda:next(counter))
    for _ in range(16001):sampler.read('test')
    assert len(sampler.samples)<=15000
    assert sampler.total_count==16001
    assert sampler.peak_driver_bytes==1000
    assert sampler.peak_active_bytes==5
