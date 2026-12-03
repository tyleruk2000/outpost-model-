"""Tiny authored development base only; no guarded/native supervisor jobs."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import pytest
import torch
from safetensors.torch import load_file
from test_gpt2_tuning_inputs import bundle
from test_gpt2_product_preparation import receipt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def api():return importlib.import_module('gpt2_product.training')


@pytest.fixture
def prepared(bundle):
    from gpt2_product.admission import inspect_product_base,product_policy
    from gpt2_product.preparation import prepare_documents
    from gpt2_product.execution import digest
    base=inspect_product_base(bundle,policy=product_policy())
    document=receipt(['Rain fills the stone basin.','A silver cloud crosses the moon.','The old clock ticks softly.'])
    product=prepare_documents(document,base).payload()
    body={'version':1,'asset':{'asset_id':'asset1','revision':'a'*64,'tokeniser_revision':base.tokeniser_sha256},
          'document':document,'preparation':product,'consent':False}
    body={**body,'revision':digest(body)}
    policy_revision=hashlib.sha256((Path(__file__).resolve().parents[3]/'runtime/gpt2_product/policy.json').read_bytes()).hexdigest()
    execution={'source_revision':'b'*64,'runtime_revision':digest(product_policy()['runtime']),'policy_revision':policy_revision,
        'guard_revision':digest({'platform':product_policy()['platform'],'source_revision':'b'*64,'policy_revision':policy_revision})}
    identity={'run_id':'abc012345678','lineage_revision':'d'*64,'asset_id':'asset1','asset_revision':'a'*64,'base_digest':base.digest,
        'preparation_revision':body['revision'],'product_preparation_revision':product['revision'],
        'goal':3,'seed':71,'learning_rate':.005,**execution}
    return base,body,identity


def test_zero_save_then_exact_restore_next_update_with_dropout(prepared,tmp_path):
    base,body,identity=prepared;m=api()
    assert json.loads(base.config_json)['resid_pdrop']==.1
    first=m.Training(base,body,identity,source_revision='b'*64)
    assert not first.recipe.optimiser.state and first.recipe.step==0
    with pytest.raises(ValueError,match='save'):first.update()
    zero=first.save(tmp_path/'step-0.safetensors')
    before={n:p.detach().clone() for n,p in first.recipe.model.named_parameters()}
    first.update();one=first.save(tmp_path/'step-1.safetensors')
    assert any(not torch.equal(before[n],p) for n,p in first.recipe.model.named_parameters() if p.requires_grad)
    assert all(torch.equal(before[n],p) for n,p in first.recipe.model.named_parameters() if not p.requires_grad)
    next_full=first.update();two=first.save(tmp_path/'step-2.safetensors')
    resumed=m.Training.restore(base,body,identity,one,source_revision='b'*64)
    next_resumed=resumed.update();other=tmp_path/'resumed';other.mkdir()
    saved=resumed.save(other/'step-2.safetensors')
    assert next_resumed==next_full
    a,b=load_file(two.path),load_file(saved.path)
    assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    assert m.Training.restore(base,body,identity,zero,source_revision='b'*64).recipe.step==0


@pytest.mark.parametrize('key',['run_id','lineage_revision','asset_id','asset_revision','base_digest','preparation_revision','product_preparation_revision',
                                 'goal','seed','learning_rate','source_revision','guard_revision','runtime_revision','policy_revision'])
def test_restore_changed_identity_refuses_before_model_construction(prepared,tmp_path,monkeypatch,key):
    base,body,identity=prepared;m=api();training=m.Training(base,body,identity,source_revision='b'*64)
    saved=training.save(tmp_path/'step-0.safetensors')
    changed={**identity,key:2 if key=='goal' else 72 if key=='seed' else .006 if key=='learning_rate' else 'other' if key=='asset_id' else 'def012345678' if key=='run_id' else 'f'*64}
    from gpt2_tuning import recipe
    monkeypatch.setattr(recipe,'open_recipe',lambda *a,**k:pytest.fail('Allocated before identity validation'))
    with pytest.raises(ValueError):m.Training.restore(base,body,changed,saved,source_revision='b'*64)


def test_original_goal_and_saved_name_are_enforced(prepared,tmp_path):
    base,body,identity=prepared;m=api();identity={**identity,'goal':1}
    training=m.Training(base,body,identity,source_revision='b'*64)
    with pytest.raises(ValueError):training.save(tmp_path/'wrong.safetensors')
    training.save(tmp_path/'step-0.safetensors');training.update()
    with pytest.raises(ValueError):training.save(tmp_path/'step-0.safetensors')
    saved=training.save(tmp_path/'step-1.safetensors')
    with pytest.raises(ValueError):training.update()
    with pytest.raises(ValueError):m.Training.restore(base,body,identity,saved,source_revision='b'*64)


def test_actual_worker_commands_use_checked_files_and_small_replies(prepared,tmp_path,monkeypatch,bundle):
    import io,time
    from gpt2_product import worker
    from gpt2_product.execution import canonical,InputFile,SessionBudget
    from gpt2_product.protocol import encode,decode
    base,body,identity=prepared
    (tmp_path/'output').mkdir();(tmp_path/'preparation.json').write_bytes(canonical(body))
    ref=InputFile.capture(tmp_path/'preparation.json',limit=128*1024**2)
    operation={'version':1,'mode':'train','asset_id':identity['asset_id'],'asset_revision':identity['asset_revision'],
        'base_digest':base.digest,'files':{'preparation':ref.record('preparation.json')},'training':identity,'restore_step':None}
    now=time.monotonic()
    launch={'source_revision':'b'*64,'policy':worker.POLICY,'operation':operation,
            'session_budget':SessionBudget('a'*32,now,now+900).as_dict()}
    (tmp_path/'launch.json').write_bytes(canonical(launch))
    monkeypatch.setattr(worker,'checked_sources',lambda:'b'*64)
    from gpt2_product import admission
    monkeypatch.setattr(admission,'inspect_product_base',lambda *a,**k:base)
    commands=[('inspect',{}),('open',{}),('save',{'name':'step-0.safetensors'}),('update',{}),
              ('save',{'name':'step-1.safetensors'}),('close',{})]
    incoming=io.BytesIO(b''.join(encode(c,p,i+1) for i,(c,p) in enumerate(commands)));outgoing=io.BytesIO()
    from types import SimpleNamespace
    monkeypatch.setattr(worker.sys,'stdin',SimpleNamespace(buffer=incoming))
    monkeypatch.setattr(worker.sys,'stdout',SimpleNamespace(buffer=outgoing))
    worker.main(tmp_path)
    replies=[decode(line)['payload'] for line in outgoing.getvalue().splitlines()]
    assert replies[2]['name']=='step-0.safetensors' and replies[4]['step']==1
    assert len(outgoing.getvalue())<8192
    assert replies[-1]['closed'] is True


def test_fresh_process_restore_after_original_bundle_move_is_bitwise_exact(prepared,tmp_path,bundle):
    import subprocess
    from gpt2_product.execution import canonical
    base,body,identity=prepared;m=api()
    before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
    full=m.Training(base,body,identity,source_revision='b'*64)
    full.save(tmp_path/'step-0.safetensors');full.update();one=full.save(tmp_path/'step-1.safetensors')
    full.update();two=full.save(tmp_path/'step-2.safetensors')
    owned=tmp_path/'owned-model';bundle.rename(owned)
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in owned.iterdir()}
    (tmp_path/'body.json').write_bytes(canonical(body));(tmp_path/'identity.json').write_bytes(canonical(identity))
    out=tmp_path/'fresh';out.mkdir()
    script='''
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from gpt2_product.admission import inspect_product_base,product_policy
from gpt2_product.training import Training
from gpt2_product.execution import read_json,MAX_JSON
from gpt2_tuning.checkpoint import CheckpointReceipt
root=Path(sys.argv[2])
base=inspect_product_base(root/'owned-model',policy=product_policy())
body=read_json(root/'body.json',limit=MAX_JSON)
identity=read_json(root/'identity.json',limit=16384)
state=CheckpointReceipt(root/'step-1.safetensors',sys.argv[3],int(sys.argv[4]),1)
training=Training.restore(base,body,identity,state,source_revision='b'*64)
training.update();training.save(root/'fresh'/'step-2.safetensors')
'''
    result=subprocess.run([sys.executable,'-I','-c',script,str(Path(__file__).resolve().parents[1]),str(tmp_path),one.sha256,str(one.length)],
                          capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    a,b=load_file(two.path),load_file(out/'step-2.safetensors')
    assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    assert before=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in owned.iterdir()}


def test_zero_adapter_has_no_effect_on_original_base(prepared):
    base,body,identity=prepared;training=api().Training(base,body,identity,source_revision='b'*64)
    model=training.recipe.model;model.eval()
    ids=torch.tensor([[1,2,3]],dtype=torch.long)
    with torch.no_grad():
        actual=model(input_ids=ids,use_cache=False).logits
        with model.disable_adapter():original=model(input_ids=ids,use_cache=False).logits
    assert torch.equal(actual,original)
    assert not training.recipe.optimiser.state


@pytest.mark.parametrize('change',['metadata_extra','nan','moment','counter','missing','step'])
def test_product_checkpoint_schema_refuses_before_model_allocation(prepared,tmp_path,monkeypatch,change):
    from safetensors import safe_open
    from safetensors.torch import save_file
    from gpt2_tuning.checkpoint import CheckpointReceipt
    base,body,identity=prepared;m=api();training=m.Training(base,body,identity,source_revision='b'*64)
    training.save(tmp_path/'step-0.safetensors');training.update();saved=training.save(tmp_path/'step-1.safetensors')
    state=load_file(saved.path)
    with safe_open(saved.path,framework='pt') as stream:metadata=stream.metadata()
    if change=='metadata_extra':
        product=json.loads(metadata['product']);product['extra']=True;metadata['product']=json.dumps(product)
    elif change=='nan':state[next(k for k in state if k.startswith('adapter/'))].fill_(float('nan'))
    elif change=='moment':state[next(k for k in state if k.endswith('exp_avg_sq'))].fill_(-1)
    elif change=='counter':state[next(k for k in state if k.endswith('/step'))].fill_(99)
    elif change=='missing':state.pop('rng/sampler')
    else:
        manifest=json.loads(metadata['manifest']);manifest['step']=2;metadata['manifest']=json.dumps(manifest)
    save_file(state,saved.path,metadata=metadata)
    raw=saved.path.read_bytes();changed=CheckpointReceipt(saved.path,hashlib.sha256(raw).hexdigest(),len(raw),1)
    from gpt2_tuning import recipe
    monkeypatch.setattr(recipe,'open_recipe',lambda *a,**k:pytest.fail('Model constructed before checkpoint validation'))
    with pytest.raises(ValueError):m.Training.restore(base,body,identity,changed,source_revision='b'*64)


@pytest.mark.parametrize('expire',[False,True])
def test_prepare_command_returns_only_checked_output_reference(prepared,tmp_path,monkeypatch,expire):
    import io
    from types import SimpleNamespace
    from gpt2_product import worker,preparation
    from gpt2_product.execution import canonical,InputFile,SessionBudget
    from gpt2_product.protocol import encode,decode
    base,body,identity=prepared;(tmp_path/'output').mkdir()
    path=tmp_path/'documents.json';path.write_bytes(canonical(body['document']))
    ref=InputFile.capture(path,limit=128*1024**2)
    op={'version':1,'mode':'prepare','asset_id':'asset1','asset_revision':'a'*64,'base_digest':base.digest,
        'files':{'documents':ref.record('documents.json')},'training':None,'restore_step':None}
    clock=[10.]
    monkeypatch.setattr(worker.time,'monotonic',lambda:clock[0])
    launch={'source_revision':'b'*64,'policy':worker.POLICY,'operation':op,'session_budget':SessionBudget('a'*32,0.,100.).as_dict()}
    (tmp_path/'launch.json').write_bytes(canonical(launch))
    monkeypatch.setattr(worker,'checked_sources',lambda:'b'*64)
    from gpt2_product import admission
    monkeypatch.setattr(admission,'inspect_product_base',lambda *a,**k:base)
    original=preparation.prepare_documents
    def finish(*args,**kwargs):
        result=original(*args,**kwargs)
        if expire:clock[0]=101.
        return result
    monkeypatch.setattr(preparation,'prepare_documents',finish)
    incoming=io.BytesIO(encode('inspect',{},1)+encode('prepare',{},2)+encode('close',{},3));outgoing=io.BytesIO()
    monkeypatch.setattr(worker.sys,'stdin',SimpleNamespace(buffer=incoming));monkeypatch.setattr(worker.sys,'stdout',SimpleNamespace(buffer=outgoing))
    if expire:
        with pytest.raises(TimeoutError):worker.main(tmp_path)
        assert len(outgoing.getvalue().splitlines())==1
    else:
        worker.main(tmp_path)
        reply=decode(outgoing.getvalue().splitlines()[1])['payload']
        assert reply['name']=='preparation.json' and 'documents' not in reply and 'windows' not in reply
        raw=(tmp_path/'output'/'preparation.json').read_bytes()
        assert reply['length']==len(raw) and reply['sha256']==hashlib.sha256(raw).hexdigest()
        assert json.loads(raw)==json.loads(canonical(body['preparation']))
        assert len(outgoing.getvalue())<8192
