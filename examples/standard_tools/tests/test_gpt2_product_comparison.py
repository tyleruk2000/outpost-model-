"""Tiny authored comparison observations only; no guarded/full-size jobs."""
import hashlib
import importlib
import json
import struct
import sys
from pathlib import Path
import pytest
import torch
from test_gpt2_tuning_inputs import bundle
from test_gpt2_product_training import prepared
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def api():return importlib.import_module('gpt2_product.comparison')


def states(prepared,tmp_path):
    from gpt2_product.training import Training
    base,body,identity=prepared;identity={**identity,'goal':1}
    t=Training(base,body,identity,source_revision='b'*64)
    zero=t.save(tmp_path/'step-0.safetensors');t.update();final=t.save(tmp_path/'step-1.safetensors')
    return base,body,identity,t,zero,final


def test_saved_zero_and_completed_state_observe_exact_numerical_loss_and_vector(prepared,tmp_path):
    base,body,identity,t,zero,final=states(prepared,tmp_path);m=api()
    from gpt2_product.training import Training
    with pytest.raises(ValueError):Training.restore(base,body,identity,final,source_revision='b'*64)
    initial_global=torch.get_rng_state().clone()
    before={n:p.detach().clone() for n,p in t.recipe.model.named_parameters()}
    cpu=t.recipe.cpu_rng.clone();sampler=t.recipe.sampler.get_state().clone()
    first,raw0=m.observe_saved(base,body,identity,zero,prompt='Rain',expected_prompt_ids=None,source_revision='b'*64)
    result,raw=m.observe_saved(base,body,identity,final,prompt='Rain',expected_prompt_ids=first['prompt_ids'],source_revision='b'*64)
    assert torch.equal(torch.get_rng_state(),initial_global)
    assert all(torch.equal(before[n],p) for n,p in t.recipe.model.named_parameters())
    assert torch.equal(cpu,t.recipe.cpu_rng) and torch.equal(sampler,t.recipe.sampler.get_state())
    assert result['step']==1 and first['step']==0
    assert result['heldout_revision']==first['heldout_revision']
    assert result['heldout_target_count']==body['preparation']['validation_targets']
    assert result['prompt_sha256']==hashlib.sha256(b'Rain').hexdigest()
    assert len(raw)==4*t.recipe.model.config.vocab_size<=262144 and raw!=raw0
    values=torch.tensor(struct.unpack('<'+'f'*(len(raw)//4),raw))
    t.recipe.model.eval();total=0.;count=0
    with torch.no_grad():
        for w in t.numerical.windows:
            if w.split!='validation':continue
            ids=torch.tensor([w.ids]);logits=t.recipe.model(input_ids=ids,use_cache=False).logits
            losses=torch.nn.functional.cross_entropy(logits[0,:-1],torch.tensor(w.labels[1:]),reduction='sum')
            total+=float(losses);count+=w.targets
        logits=t.recipe.model(input_ids=torch.tensor([result['prompt_ids']]),use_cache=False).logits[0,-1]
    assert result['mean_loss']==pytest.approx(total/count,abs=1e-6)
    assert torch.equal(values,logits.float().softmax(-1,dtype=torch.float64).float())
    assert sum(values.tolist())==pytest.approx(1,abs=1e-6)
    assert len(result['top_tokens'])==min(8,len(values))
    assert len(json.dumps(result))<8192 and 'generated_text' not in result
    repeat,raw_repeat=m.observe_saved(base,body,identity,final,prompt='Rain',expected_prompt_ids=first['prompt_ids'],source_revision='b'*64)
    assert repeat==result and raw_repeat==raw


@pytest.mark.parametrize('prompt,expected',[('',None),('x'*257,None),('é'*129,None),('Rain',[True]),('Rain',[999999]),('Rain',[1])])
def test_invalid_prompt_or_pinned_ids_refuses_before_model_allocation(prepared,tmp_path,monkeypatch,prompt,expected):
    base,body,identity,t,zero,final=states(prepared,tmp_path)
    from gpt2_tuning import recipe
    monkeypatch.setattr(recipe,'open_recipe',lambda *a,**k:pytest.fail('Model allocated for invalid prompt'))
    with pytest.raises(ValueError):api().observe_saved(base,body,identity,zero,prompt=prompt,expected_prompt_ids=expected,source_revision='b'*64)


def test_over_context_prompt_is_never_truncated(prepared,tmp_path,monkeypatch):
    base,body,identity,t,zero,final=states(prepared,tmp_path)
    from gpt2_tuning import recipe
    monkeypatch.setattr(recipe,'open_recipe',lambda *a,**k:pytest.fail('Model allocated for oversized prompt'))
    with pytest.raises(ValueError):api().observe_saved(base,body,identity,zero,prompt='a'*65,expected_prompt_ids=None,source_revision='b'*64)


def test_corrupt_checkpoint_refuses_before_model_allocation(prepared,tmp_path,monkeypatch):
    base,body,identity,t,zero,final=states(prepared,tmp_path)
    final.path.write_bytes(final.path.read_bytes()[:-1]+b'x')
    from gpt2_tuning import recipe
    monkeypatch.setattr(recipe,'open_recipe',lambda *a,**k:pytest.fail('Model allocated before corrupt state refused'))
    with pytest.raises(ValueError):api().observe_saved(base,body,identity,final,prompt='Rain',expected_prompt_ids=None,source_revision='b'*64)


def test_target_weighted_negative_log_loss_and_worse_values_are_preserved():
    from types import SimpleNamespace
    m=api()
    class Model:
        training=True
        def eval(self):self.training=False
        def train(self,value=True):self.training=value
        def __call__(self,input_ids,**kw):
            # All target IDs are 1: probability .25 gives loss -log(.25).
            logits=torch.log(torch.tensor([.75,.25])).repeat(1,input_ids.shape[1],1)
            return SimpleNamespace(logits=logits)
    windows=[SimpleNamespace(split='validation',ids=(0,1),labels=(0,1),targets=1),SimpleNamespace(split='validation',ids=(0,1,1,1),labels=(0,1,1,1),targets=3)]
    r=SimpleNamespace(model=Model(),preparation=SimpleNamespace(windows=windows,validation_targets=4))
    loss,count,probs=m.measure(r,[0])
    assert count==4 and loss==pytest.approx(-__import__('math').log(.25),abs=1e-6)
    assert loss>-__import__('math').log(.5) and probs.tolist()==pytest.approx([.75,.25])
    assert r.model.training is True


@pytest.mark.parametrize('values',[[float('nan'),0.],[float('inf'),0.],[-.1,1.1],[.2,.2],[1.]*65537,[]])
def test_probability_vector_refuses_invalid_values_or_bound(values):
    with pytest.raises(ValueError):api().probability_bytes(torch.tensor(values))


def compare_operation(base,body,identity,saved,job):
    from gpt2_product.execution import InputFile,canonical,MAX_JSON,MAX_CHECKPOINT
    (job/'output').mkdir(exist_ok=True)
    (job/'preparation.json').write_bytes(canonical(body));(job/'restore.safetensors').write_bytes(saved.path.read_bytes())
    return {'version':1,'mode':'compare','asset_id':identity['asset_id'],'asset_revision':identity['asset_revision'],
        'base_digest':base.digest,'files':{'preparation':InputFile.capture(job/'preparation.json',limit=MAX_JSON).record('preparation.json'),
        'restore':InputFile.capture(job/'restore.safetensors',limit=MAX_CHECKPOINT).record('restore.safetensors')},
        'training':identity,'restore_step':saved.step,'observation':{'prompt':'Rain','prompt_ids':None}}


def test_compare_launch_is_strict_and_does_not_relax_training(prepared,tmp_path):
    from gpt2_product.execution import validate_operation
    base,body,identity,t,zero,final=states(prepared,tmp_path);job=tmp_path/'job';job.mkdir()
    op=compare_operation(base,body,identity,final,job)
    assert validate_operation(op)==op
    for change in [{'observation':{'prompt':'x'*257,'prompt_ids':None}}, {'observation':{'prompt':'Rain','prompt_ids':[False]}},
                   {'observation':{'prompt':'Rain','prompt_ids':[]}}, {'restore_step':None}, {'restore_step':2},
                   {'observation':{'prompt':'Rain','prompt_ids':None,'extra':True}}, {'mode':'train'}]:
        with pytest.raises(ValueError):validate_operation({**op,**change})
    train={k:v for k,v in op.items() if k!='observation'};train['mode']='train'
    with pytest.raises(ValueError):validate_operation(train)
    train['restore_step']=0;assert validate_operation(train)==train


def run_worker(monkeypatch,job,base,op,commands):
    import io,time
    from types import SimpleNamespace
    from gpt2_product import worker,admission
    from gpt2_product.execution import canonical,SessionBudget
    from gpt2_product.protocol import encode,decode
    now=time.monotonic();launch={'source_revision':'b'*64,'policy':worker.POLICY,'operation':op,
        'session_budget':SessionBudget('a'*32,now,now+900).as_dict()}
    (job/'launch.json').write_bytes(canonical(launch))
    monkeypatch.setattr(worker,'checked_sources',lambda:'b'*64)
    monkeypatch.setattr(admission,'inspect_product_base',lambda *a,**k:base)
    incoming=io.BytesIO(b''.join(encode(c,p,i+1) for i,(c,p) in enumerate(commands)));outgoing=io.BytesIO()
    monkeypatch.setattr(worker.sys,'stdin',SimpleNamespace(buffer=incoming));monkeypatch.setattr(worker.sys,'stdout',SimpleNamespace(buffer=outgoing))
    worker.main(job)
    return [decode(line)['payload'] for line in outgoing.getvalue().splitlines()]


def test_worker_compare_writes_only_fixed_bounded_exclusive_vector(prepared,tmp_path,monkeypatch):
    base,body,identity,t,zero,final=states(prepared,tmp_path);job=tmp_path/'job';job.mkdir()
    op=compare_operation(base,body,identity,final,job)
    replies=run_worker(monkeypatch,job,base,op,[('inspect',{}),('compare',{}),('close',{})])
    result=replies[1]
    for timing in ('operation_cpu_seconds','operation_wall_seconds'):
        assert __import__('math').isfinite(result[timing]) and 0<=result[timing]<=120
    ref=result['probability_vector'];raw=(job/'output'/'probabilities.f32').read_bytes()
    assert ref=={'name':'probabilities.f32','length':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),
                 'vocab_size':t.recipe.model.config.vocab_size,'dtype':'float32-le'}
    assert set(p.name for p in (job/'output').iterdir())=={'probabilities.f32'}
    assert result['step']==identity['goal'] and len(json.dumps(result).encode())<8192
    with pytest.raises((ValueError,OSError)):
        run_worker(monkeypatch,job,base,op,[('inspect',{}),('compare',{}),('close',{})])


@pytest.mark.parametrize('command,payload',[('open',{}),('restore',{}),('update',{}),('save',{'name':'step-1.safetensors'}),('prepare',{})])
def test_compare_mode_refuses_training_commands_before_model_allocation(prepared,tmp_path,monkeypatch,command,payload):
    base,body,identity,t,zero,final=states(prepared,tmp_path);job=tmp_path/'job';job.mkdir()
    op=compare_operation(base,body,identity,final,job)
    from gpt2_tuning import recipe
    monkeypatch.setattr(recipe,'open_recipe',lambda *a,**k:pytest.fail('Allocated for forbidden compare-mode command'))
    with pytest.raises(ValueError):run_worker(monkeypatch,job,base,op,[('inspect',{}),(command,payload)])


def test_compare_request_cannot_choose_path_or_prompt_command_payload():
    from gpt2_product.protocol import encode
    for payload in [{'prompt':'Rain'}, {'name':'elsewhere'}, {'step':0}]:
        with pytest.raises(ValueError):encode('compare',payload,1)


def test_fixed_vector_output_checks_budget_and_byte_cap(tmp_path,monkeypatch):
    from gpt2_product import worker
    (tmp_path/'output').mkdir();calls=[]
    monkeypatch.setattr(worker,'check_write_budget',lambda job,size:calls.append(size))
    with pytest.raises(ValueError):worker.write_output(tmp_path,'probabilities.f32',b'x'*262145,262145)
    result=worker.write_output(tmp_path,'probabilities.f32',struct.pack('<2f',.5,.5),262144)
    assert result['length']==8 and calls==[8]


def test_fresh_process_observation_matches_exact_saved_receipt(prepared,tmp_path,bundle):
    import subprocess
    from gpt2_product.execution import canonical
    base,body,identity,t,zero,final=states(prepared,tmp_path)
    result,raw=api().observe_saved(base,body,identity,final,prompt='Rain',expected_prompt_ids=None,source_revision='b'*64)
    (tmp_path/'body.json').write_bytes(canonical(body));(tmp_path/'identity.json').write_bytes(canonical(identity))
    script='''
import sys,json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from gpt2_product.admission import inspect_product_base,product_policy
from gpt2_product.comparison import observe_saved
from gpt2_product.execution import read_json,canonical,MAX_JSON
from gpt2_tuning.checkpoint import CheckpointReceipt
root=Path(sys.argv[2]);base=inspect_product_base(Path(sys.argv[3]),policy=product_policy())
body=read_json(root/'body.json',limit=MAX_JSON);identity=read_json(root/'identity.json',limit=16384)
saved=CheckpointReceipt(root/'step-1.safetensors',sys.argv[4],int(sys.argv[5]),1)
result,raw=observe_saved(base,body,identity,saved,prompt='Rain',expected_prompt_ids=json.loads(sys.argv[6]),source_revision='b'*64)
(root/'fresh.json').write_bytes(canonical(result));(root/'fresh.f32').write_bytes(raw)
'''
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
    completed=subprocess.run([sys.executable,'-I','-c',script,str(Path(__file__).resolve().parents[1]),str(tmp_path),str(bundle),
        final.sha256,str(final.length),json.dumps(result['prompt_ids'])],capture_output=True,text=True,timeout=60)
    assert completed.returncode==0,completed.stderr
    assert json.loads((tmp_path/'fresh.json').read_bytes())==result
    assert (tmp_path/'fresh.f32').read_bytes()==raw
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}


def test_observation_refuses_oversized_decoded_piece(prepared,tmp_path,monkeypatch):
    base,body,identity,t,zero,final=states(prepared,tmp_path)
    from gpt2_product import admission
    original=admission.open_product_tokeniser
    class Oversized:
        def __init__(self,tokenizer):self.tokenizer=tokenizer
        def __getattr__(self,name):return getattr(self.tokenizer,name)
        def __len__(self):return len(self.tokenizer)
        def decode(self,*args,**kwargs):return 'é'*513
    monkeypatch.setattr(admission,'open_product_tokeniser',lambda b:Oversized(original(b)))
    with pytest.raises(ValueError):api().observe_saved(base,body,identity,final,prompt='Rain',expected_prompt_ids=None,source_revision='b'*64)


def test_fixed_output_refuses_symlink_ancestor(tmp_path,monkeypatch):
    from gpt2_product import worker
    actual=tmp_path/'actual';actual.mkdir();(actual/'output').mkdir()
    alias=tmp_path/'alias';alias.symlink_to(actual,target_is_directory=True)
    monkeypatch.setattr(worker,'check_write_budget',lambda *args:None)
    with pytest.raises((ValueError,OSError)):worker.write_output(alias,'probabilities.f32',struct.pack('<f',1.),262144)
    assert not (actual/'output'/'probabilities.f32').exists()


@pytest.mark.parametrize('value',[float('nan'),float('inf')])
def test_nonfinite_logits_refuse_measured_output(value):
    from types import SimpleNamespace
    class Model:
        training=False
        def eval(self):pass
        def train(self,*args):pass
        def __call__(self,input_ids,**kwargs):return SimpleNamespace(logits=torch.full((1,len(input_ids[0]),2),value))
    window=SimpleNamespace(split='validation',ids=(0,1),labels=(0,1),targets=1)
    r=SimpleNamespace(model=Model(),preparation=SimpleNamespace(windows=[window],validation_targets=1))
    with pytest.raises(ValueError):api().measure(r,[0])


def test_compare_rechecks_owned_asset_before_supervisor_command_write(monkeypatch):
    import time
    from types import SimpleNamespace
    from gpt2_product.supervision import ProductWorker
    worker=object.__new__(ProductWorker);worker.closed=False;worker.sequence=0;worker.started=time.monotonic()
    worker._ensure_lifetime();worker._session_deadline=lambda:time.monotonic()+900
    worker._start_watchdog=lambda:None;worker._check_health=lambda:None;worker._finish=lambda **kwargs:None;worker._join_watchdog=lambda:None
    writes=[]
    def write(raw):
        writes.append(raw)
        raise AssertionError('Command written before owned asset recheck')
    worker.process=SimpleNamespace(stdin=SimpleNamespace(write=write),poll=lambda:0,returncode=0)
    worker.lock_fd=None
    def revoked(stop):raise PermissionError('Owned asset was revoked before compare')
    worker.receipt=SimpleNamespace(recheck=revoked)
    monkeypatch.setattr(worker,'check_stop',lambda:None)
    with pytest.raises(PermissionError,match='Owned asset was revoked'):
        worker.command('compare',{})
    assert writes==[]


def test_standard_vocabulary_measurement_preserves_valid_probability_mass():
    """Real FP32 softmax roundoff must not reject a finite 50,257-way output."""
    import math
    from types import SimpleNamespace
    logits=torch.randn(50257,generator=torch.Generator().manual_seed(3))
    class Model:
        training=True
        def eval(self):self.training=False
        def train(self,mode=True):self.training=mode
        def __call__(self,input_ids,**_):
            return SimpleNamespace(logits=logits.repeat(1,input_ids.shape[1],1))
    value=SimpleNamespace(model=Model(),preparation=SimpleNamespace(
        windows=[SimpleNamespace(split='validation',ids=(0,1),labels=(0,1))],validation_targets=1))
    loss,count,probabilities=api().measure(value,[0])
    # Independent scalar normalisation, rounded once to the stored FP32 format.
    maximum=max(logits.tolist());weights=[math.exp(x-maximum) for x in logits.tolist()]
    denominator=math.fsum(weights)
    expected=torch.tensor([x/denominator for x in weights],dtype=torch.float32)
    assert torch.equal(probabilities,expected)
    assert abs(math.fsum(probabilities.tolist())-1)<1e-6
    assert count==1 and math.isfinite(loss) and value.model.training is True
    assert len(api().probability_bytes(probabilities))==50257*4
