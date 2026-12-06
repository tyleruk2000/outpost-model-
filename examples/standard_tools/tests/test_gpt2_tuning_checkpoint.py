"""Real CPU adapter updates and independently reopened canonical state."""
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from test_gpt2_tuning_inputs import bundle, texts
from gpt2_tuning.inputs import inspect_base, prepare_texts


def api():
    from gpt2_tuning.recipe import open_recipe
    from gpt2_tuning.checkpoint import restore_recipe
    return open_recipe, restore_recipe


@pytest.fixture
def prepared(bundle, tmp_path):
    base = inspect_base(bundle)
    return base, prepare_texts(texts(tmp_path), base)


def test_zero_update_math_and_preservation(prepared, bundle, tmp_path):
    open_recipe, restore = api()
    base, prep = prepared
    original = {p.name: p.read_bytes() for p in bundle.iterdir()}
    recipe = open_recipe(base, prep, 71, .005)
    zero = recipe.save(tmp_path/'zero.safetensors')
    assert recipe.step == 0 and not recipe.optimiser.state
    assert restore(base, prep, zero).step == 0
    before = {n: p.detach().clone() for n,p in recipe.model.named_parameters()}
    receipt = recipe.update()
    assert receipt.step == 1 and receipt.targets > 0
    assert receipt.target_loss == pytest.approx(-math.log(receipt.target_probability), rel=1e-6)
    m = receipt.math
    moment = .9*m['moment_before'] + .1*m['gradient']
    variance = .999*m['variance_before'] + .001*m['gradient']**2
    expected = m['before']*(1-.005*.01) - .005*(moment/(1-.9**receipt.step))/(math.sqrt(variance/(1-.999**receipt.step))+1e-8)
    assert m['after'] == pytest.approx(expected, abs=2e-8)
    assert m['after'] != m['before']
    for n,p in recipe.model.named_parameters():
        if not p.requires_grad: assert torch.equal(before[n],p)
    assert any(not torch.equal(before[n],p) for n,p in recipe.model.named_parameters() if p.requires_grad)
    assert recipe.model.get_input_embeddings().weight is recipe.model.get_output_embeddings().weight
    assert original == {p.name:p.read_bytes() for p in bundle.iterdir()}
    bundle.rename(tmp_path/'moved-base')
    reopened = restore(base, prep, recipe.save(tmp_path/'one.safetensors'))
    assert reopened.update().step == 2


@pytest.mark.parametrize('seed,lr', [(-1,.005),(True,.005),(2**31,.005),(42,float('nan')),(42,0),(42,.1)])
def test_controls_refuse(prepared, seed, lr):
    with pytest.raises(ValueError): api()[0](*prepared, seed, lr)


@pytest.mark.parametrize('change', ['base','prep','runtime','recipe','missing','extra','shape','moment','counter','rng','sampler','step','nan','bytes'])
def test_strict_restore_refusals(prepared, tmp_path, change):
    open_recipe, restore = api(); base, prep = prepared
    recipe = open_recipe(base, prep, 71, .005); recipe.update()
    saved = recipe.save(tmp_path/'saved.safetensors'); before = saved.path.read_bytes()
    if change == 'base': base = replace(base,digest='0'*64)
    elif change == 'prep': prep = replace(prep,digest='0'*64)
    else:
        state = load_file(saved.path)
        with safe_open(saved.path,framework='pt') as f: metadata=f.metadata()
        manifest=json.loads(metadata['manifest'])
        if change in {'runtime','recipe'}: manifest[change]='wrong'
        elif change == 'missing': state.pop(next(k for k in state if k.startswith('adapter/')))
        elif change == 'extra': state['surprise']=torch.zeros(1)
        elif change == 'shape': state[next(k for k in state if k.startswith('adapter/'))]=torch.zeros(1)
        elif change == 'moment': state['optim/wrong/exp_avg']=state.pop(next(k for k in state if k.endswith('/exp_avg')))
        elif change == 'counter': state[next(k for k in state if k.endswith('/step'))]=torch.tensor(99.)
        elif change == 'rng': state['rng/cpu']=torch.zeros(2,dtype=torch.uint8)
        elif change == 'sampler': manifest['samples_seen']=99
        elif change == 'step': manifest['step']=1001
        elif change == 'nan': state[next(k for k in state if k.startswith('adapter/'))].fill_(float('nan'))
        if change == 'bytes':
            data=bytearray(before); data[-1]^=1; saved.path.write_bytes(data)
        else:
            metadata['manifest']=json.dumps(manifest,sort_keys=True,separators=(',',':'))
            save_file(state,saved.path,metadata=metadata)
            # Recompute outer identity: structural validation must still refuse.
            saved=replace(saved,sha256=hashlib.sha256(saved.path.read_bytes()).hexdigest(),length=saved.path.stat().st_size)
    untouched=saved.path.read_bytes()
    with pytest.raises(ValueError): restore(base, prep, saved)
    assert untouched==saved.path.read_bytes()


def test_exclusive_and_interrupted_publication(prepared,tmp_path,monkeypatch):
    recipe=api()[0](*prepared,71,.005)
    path=tmp_path/'saved.safetensors'; recipe.save(path); before=path.read_bytes()
    with pytest.raises(FileExistsError): recipe.save(path)
    import gpt2_tuning.checkpoint as checkpoint
    def interrupt(*args,**kwargs): raise OSError('interrupted publication')
    monkeypatch.setattr(checkpoint.os,'link',interrupt)
    with pytest.raises(OSError): recipe.save(tmp_path/'other.safetensors')
    assert path.read_bytes()==before and not (tmp_path/'other.safetensors').exists()
    assert sorted(p.name for p in tmp_path.glob('.*'))==[]


def test_fresh_process_restart_and_comparison(prepared,bundle,tmp_path):
    open_recipe,restore=api(); base,prep=prepared
    recipe=open_recipe(base,prep,71,.005)
    assert recipe.model.config.resid_pdrop > 0
    zero=recipe.save(tmp_path/'zero.safetensors')
    recipe.update(); stopped=recipe.save(tmp_path/'stop.safetensors')
    recipe.update(); final=recipe.save(tmp_path/'final.safetensors')
    expected_update=recipe.update(); expected=recipe.save(tmp_path/'expected.safetensors')
    owned=tmp_path/'owned'; owned.mkdir()
    for f in base.files: (owned/f.name).write_bytes(f.data)
    bundle.rename(tmp_path/'original-moved')
    script='''
import json,sys
from pathlib import Path
from dataclasses import asdict
from gpt2_tuning.inputs import inspect_base,prepare_texts
from gpt2_tuning.checkpoint import restore_recipe,CheckpointReceipt
base=inspect_base(Path(sys.argv[1])); prep=prepare_texts(Path(sys.argv[2]),base)
saved=CheckpointReceipt(Path(sys.argv[3]),sys.argv[4],int(sys.argv[5]),int(sys.argv[6]))
r=restore_recipe(base,prep,saved)
if sys.argv[7]=='resume':
 r.update(); update=r.update(); r.save(Path(sys.argv[8])); print(json.dumps(asdict(update),sort_keys=True))
else: print(json.dumps(r.compare((base.eos_id,)),sort_keys=True))
'''
    def child(saved,mode,out):
        env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        return subprocess.run([sys.executable,'-c',script,str(owned),str(tmp_path/'texts'),str(saved.path),saved.sha256,str(saved.length),str(saved.step),mode,str(out)],env=env,capture_output=True,text=True,check=True).stdout
    actual_update=json.loads(child(stopped,'resume',tmp_path/'actual.safetensors'))
    from dataclasses import asdict
    assert actual_update==json.loads(json.dumps(asdict(expected_update)))
    left=load_file(expected.path);right=load_file(tmp_path/'actual.safetensors')
    assert set(left)==set(right)
    assert all(torch.equal(left[k],right[k]) for k in left)
    before=json.loads(child(zero,'compare','unused')); after=json.loads(child(final,'compare','unused'))
    assert before['targets']==after['targets']==prep.validation_targets
    assert before['prompt_ids']==after['prompt_ids']==[base.eos_id]
    assert before['preparation']==after['preparation']==prep.digest
    assert math.isfinite(before['loss']) and math.isfinite(after['loss'])
    assert before['loss']!=after['loss']


def test_independent_scored_target_and_owned_rng(prepared,tmp_path):
    recipe=api()[0](*prepared,71,.005)
    generator=torch.Generator().set_state(recipe.sampler.get_state())
    indices=torch.randint(len(recipe.train_windows),(4,),generator=generator).tolist()
    ids,labels,mask=recipe.batch([recipe.train_windows[i] for i in indices])
    outer=torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.set_rng_state(recipe.cpu_rng)
        recipe.model.train()
        logits=recipe.model(input_ids=ids,attention_mask=mask,use_cache=False).logits.double()
    first=logits[0,0]; target=int(labels[0,1])
    probability=math.exp(float(first[target]))/sum(math.exp(float(x)) for x in first)
    independent=[]
    for row in range(len(ids)):
        for position in range(1,len(ids[row])):
            if labels[row,position]!=-100:
                values=logits[row,position-1]
                independent.append(float(torch.logsumexp(values,0)-values[labels[row,position]]))
    receipt=recipe.update()
    assert receipt.target_probability==pytest.approx(probability,rel=1e-6)
    assert receipt.loss==pytest.approx(sum(independent)/len(independent),rel=1e-6)
    assert receipt.targets==len(independent)
    assert torch.equal(torch.get_rng_state(),outer)


def test_refuse_unexpected_zero_optimiser_and_negative_variance(prepared,tmp_path):
    from dataclasses import replace
    recipe=api()[0](*prepared,71,.005)
    for step in (0,1):
        saved=recipe.save(tmp_path/f'{step}.safetensors')
        state=load_file(saved.path)
        with safe_open(saved.path,framework='pt') as f: metadata=f.metadata()
        if step==0:
            state['optim/'+next(iter(recipe.parameters))+'/step']=torch.tensor(0.)
        else:
            state[next(k for k in state if k.endswith('/exp_avg_sq'))].fill_(-1)
        save_file(state,saved.path,metadata=metadata)
        saved=replace(saved,sha256=hashlib.sha256(saved.path.read_bytes()).hexdigest(),length=saved.path.stat().st_size)
        with pytest.raises(ValueError): api()[1](*prepared,saved)
        if step==0:recipe.update()


def test_restore_refuses_rng_with_valid_shape_but_bad_internal_state(prepared,tmp_path):
    recipe=api()[0](*prepared,71,.005); recipe.update()
    saved=recipe.save(tmp_path/'state.safetensors'); state=load_file(saved.path)
    with safe_open(saved.path,framework='pt') as f: metadata=f.metadata()
    state['rng/cpu'].fill_(255)
    save_file(state,saved.path,metadata=metadata)
    saved=replace(saved,sha256=hashlib.sha256(saved.path.read_bytes()).hexdigest(),length=saved.path.stat().st_size)
    with pytest.raises(ValueError):api()[1](*prepared,saved)


def test_excessive_checkpoint_dimensions_refuse_before_tensor_decode(prepared,tmp_path,monkeypatch):
    import struct
    import gpt2_tuning.checkpoint as checkpoint
    recipe=api()[0](*prepared,71,.005); saved=recipe.save(tmp_path/'shape.safetensors')
    raw=saved.path.read_bytes(); size=struct.unpack('<Q',raw[:8])[0]
    header=json.loads(raw[8:8+size]); key=next(k for k in header if k.startswith('adapter/'))
    header[key]['shape']=[2**60,2**60]
    encoded=json.dumps(header).encode(); encoded+=b' '*((-len(encoded))%8)
    data=struct.pack('<Q',len(encoded))+encoded+raw[8+size:]
    saved.path.write_bytes(data); saved=replace(saved,sha256=hashlib.sha256(data).hexdigest(),length=len(data))
    def forbidden(*args,**kwargs): pytest.fail('Untrusted checkpoint reached tensor decoder')
    monkeypatch.setattr(checkpoint,'load',forbidden)
    with pytest.raises(ValueError):api()[1](*prepared,saved)


def test_recipe_enforces_cpu_float32_despite_caller_default(prepared,tmp_path):
    previous=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        recipe=api()[0](*prepared,71,.005)
        assert all(p.dtype==torch.float32 and p.device.type=='cpu' for p in recipe.model.parameters())
        recipe.update(); recipe.save(tmp_path/'fp32.safetensors')
        assert torch.get_default_dtype()==torch.float64
    finally:torch.set_default_dtype(previous)


@pytest.mark.parametrize('change', ['runtime','recipe','base','preparation','execution','extra_metadata','missing','extra','shape','nan','counter','rng'])
def test_invalid_checkpoint_refuses_before_model_construction(prepared,tmp_path,monkeypatch,change):
    import gpt2_tuning.checkpoint as checkpoint
    recipe=api()[0](*prepared,71,.005); recipe.update()
    saved=recipe.save(tmp_path/'invalid.safetensors'); state=load_file(saved.path)
    with safe_open(saved.path,framework='pt') as f: metadata=f.metadata()
    manifest=json.loads(metadata['manifest'])
    if change in {'runtime','recipe','base','preparation','execution'}:manifest[change]='incorrect'
    elif change=='extra_metadata':manifest['surprise']=True
    elif change=='missing':state.pop(next(k for k in state if k.startswith('adapter/')))
    elif change=='extra':state['surprise']=torch.zeros(1)
    elif change=='shape':state[next(k for k in state if k.startswith('adapter/'))]=torch.zeros(1)
    elif change=='nan':state[next(k for k in state if k.startswith('adapter/'))].fill_(float('nan'))
    elif change=='counter':state[next(k for k in state if k.endswith('/step'))].fill_(99)
    elif change=='rng':state['rng/cpu'].fill_(255)
    metadata['manifest']=json.dumps(manifest)
    save_file(state,saved.path,metadata=metadata)
    saved=replace(saved,sha256=hashlib.sha256(saved.path.read_bytes()).hexdigest(),length=saved.path.stat().st_size)
    def forbidden(*args,**kwargs):pytest.fail('Checkpoint refusal reached model construction')
    monkeypatch.setattr(checkpoint,'open_recipe',forbidden)
    previous_threads=torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with pytest.raises(ValueError):checkpoint.restore_recipe(*prepared,saved)
        assert torch.get_num_threads()==2
    finally:torch.set_num_threads(previous_threads)


def test_public_operations_preserve_threads_and_enforce_one_thread(prepared,tmp_path):
    previous=torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        recipe=api()[0](*prepared,71,.005)
        assert torch.get_num_threads()==2
        observed=[]
        hook=recipe.model.register_forward_pre_hook(lambda *args: observed.append(torch.get_num_threads()))
        recipe.update(); assert torch.get_num_threads()==2
        recipe.compare((prepared[0].eos_id,)); assert torch.get_num_threads()==2
        hook.remove()
        assert observed and set(observed)=={1}
        saved=recipe.save(tmp_path/'threads.safetensors'); assert torch.get_num_threads()==2
        api()[1](*prepared,saved); assert torch.get_num_threads()==2
        with pytest.raises(FileExistsError):recipe.save(saved.path)
        assert torch.get_num_threads()==2
    finally:torch.set_num_threads(previous)


@pytest.mark.parametrize('operation',['open','update','compare','restore'])
def test_failed_operations_restore_threads_dtype_and_rng(prepared,tmp_path,monkeypatch,operation):
    import gpt2_tuning.recipe as module
    recipe=api()[0](*prepared,71,.005)
    saved=recipe.save(tmp_path/'failed.safetensors')
    previous_threads=torch.get_num_threads(); previous_dtype=torch.get_default_dtype()
    def interrupt(*args,**kwargs):
        assert torch.get_num_threads()==1
        raise RuntimeError('interrupted calculation')
    try:
        torch.set_num_threads(2); torch.set_default_dtype(torch.float64)
        rng=torch.get_rng_state().clone()
        if operation in {'open','restore'}:monkeypatch.setattr(module,'GPT2LMHeadModel',interrupt)
        else:monkeypatch.setattr(recipe.model,'forward',interrupt)
        with pytest.raises(RuntimeError,match='interrupted calculation'):
            if operation=='open':api()[0](*prepared,71,.005)
            elif operation=='restore':api()[1](*prepared,saved)
            elif operation=='update':recipe.update()
            else:recipe.compare((prepared[0].eos_id,))
        assert torch.get_num_threads()==2
        assert torch.get_default_dtype()==torch.float64
        assert torch.equal(torch.get_rng_state(),rng)
    finally:
        torch.set_num_threads(previous_threads);torch.set_default_dtype(previous_dtype)


@pytest.mark.parametrize('limit', [None, .005])
def test_gradient_clipped_before_adamw_and_rate_constant(prepared, monkeypatch, limit):
    """The combined adapter gradient AdamW sees is at most the clip norm (1.0); the
    pre-clip norm is recorded. The small limit makes this tiny model's gradient clip."""
    import json
    from gpt2_tuning import inputs, recipe as module
    recipe_json = json.loads(inputs.RECIPE_JSON)
    assert module.CLIP_NORM == 1.0 and recipe_json['gradient_clip_norm'] == 1.0
    assert recipe_json['learning_rate_schedule'] == 'constant'
    if limit is not None: monkeypatch.setattr(module, 'CLIP_NORM', limit)
    open_recipe, _ = api()
    base, prep = prepared
    recipe = open_recipe(base, prep, 5, .005)
    seen = []
    original_step = recipe.optimiser.step
    def observed_step(*args, **kwargs):
        seen.append(math.sqrt(sum(float(p.grad.double().pow(2).sum()) for p in recipe.parameters.values())))
        return original_step(*args, **kwargs)
    monkeypatch.setattr(recipe.optimiser, 'step', observed_step)
    for _ in range(3):
        receipt = recipe.update()
        norm = receipt.math['gradient_norm']
        assert math.isfinite(norm) and norm > 0
        assert seen[-1] == pytest.approx(min(norm, module.CLIP_NORM), rel=1e-3)
        assert receipt.math['clipped'] == (norm > module.CLIP_NORM) == (limit is not None)
    assert all(group['lr'] == .005 for group in recipe.optimiser.param_groups)
