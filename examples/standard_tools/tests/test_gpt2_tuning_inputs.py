"""Local fixtures exercise admission, immutable identity and actual scored targets."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import GPT2Config, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import Document, train_tokeniser, tokeniser_identity, held_out_loss


@pytest.fixture
def bundle(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    folder = tmp_path / 'base'
    folder.mkdir()
    tok = train_tokeniser([Document('a', 'café rain water moon 🌙', '')])
    tok.pad_token = tok.eos_token
    tok.bos_token = tok.eos_token
    tok.save_pretrained(folder)
    config = GPT2Config(vocab_size=len(tok), n_positions=8, n_embd=8, n_layer=1,
                       n_head=2, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                       bos_token_id=tok.eos_token_id)
    config.standard_tools_tokeniser_sha256 = tokeniser_identity(tok)
    GPT2LMHeadModel(config).save_pretrained(folder)
    return folder


def api():
    from gpt2_tuning import inputs
    return inputs


def edit_json(path, **updates):
    data = json.loads(path.read_text()); data.update(updates)
    path.write_text(json.dumps(data))


def test_admission_binds_exact_immutable_files(bundle):
    inputs = api()
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}
    base = inputs.inspect_base(bundle)
    assert base.compatibility == 'checked_local_gpt2_structure'
    assert base.hardware_readiness == 'unmeasured'
    assert base.tokeniser_provenance == 'matches_recorded_identity'
    assert {f.name: f.sha256 for f in base.files} == before
    assert base.parameter_count == 3016
    assert base.digest == inputs.inspect_base(bundle).digest
    with pytest.raises((AttributeError, TypeError)):
        base.digest = 'changed'
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in bundle.iterdir()}


@pytest.mark.parametrize('change', ['family','quantised','sharded','adapter','code','symlink','missing','extra','nan','shape','dictionary','ids'])
def test_refuses_unsupported_or_inconsistent_source(bundle, change):
    if change == 'family': edit_json(bundle/'config.json', model_type='llama')
    elif change == 'quantised': edit_json(bundle/'config.json', quantization_config={})
    elif change in {'sharded','adapter','code'}:
        (bundle/{'sharded':'model.safetensors.index.json','adapter':'adapter_config.json','code':'model.py'}[change]).write_text('{}')
    elif change == 'symlink':
        target = bundle/'copy'; (bundle/'config.json').rename(target); (bundle/'config.json').symlink_to(target)
    elif change in {'missing','extra','nan'}:
        state = load_file(bundle/'model.safetensors')
        if change == 'missing': del state['transformer.ln_f.weight']
        if change == 'extra': state['surprise'] = torch.zeros(1)
        if change == 'nan': state['transformer.ln_f.weight'][0] = float('nan')
        save_file(state, bundle/'model.safetensors')
    elif change == 'shape':
        header = json.dumps({'x': {'dtype':'F32','shape':[2**60,2**60], 'data_offsets':[0,4]}}).encode()
        (bundle/'model.safetensors').write_bytes(struct.pack('<Q',len(header))+header+b'0000')
    elif change == 'dictionary': edit_json(bundle/'config.json', vocab_size=12)
    elif change == 'ids':
        data=json.loads((bundle/'tokenizer.json').read_text()); vocab=data['model']['vocab']; names=list(vocab)
        vocab[names[0]],vocab[names[1]]=vocab[names[1]],vocab[names[0]]
        (bundle/'tokenizer.json').write_text(json.dumps(data))
    with pytest.raises(ValueError): api().inspect_base(bundle)


def test_rejects_source_change_during_snapshot(bundle, monkeypatch):
    inputs=api(); original=inputs._read_regular
    def mutate(directory, name, limit):
        result=original(directory,name,limit)
        if name == 'model.safetensors':
            with (directory/'config.json').open('ab') as f: f.write(b' ')
        return result
    monkeypatch.setattr(inputs,'_read_regular',mutate)
    with pytest.raises(ValueError, match='changed'): inputs.inspect_base(bundle)


def texts(tmp_path):
    folder=tmp_path/'texts'; folder.mkdir()
    for name,text in {'a.txt':'café 🌙 rain '*12,'b.txt':'water','c.md':'moon rain water','duplicate.txt':'  water  ','empty.txt':'  '}.items():
        (folder/name).write_text(text)
    return folder


def test_whole_document_split_and_exact_target_windows(bundle,tmp_path):
    inputs=api(); base=inputs.inspect_base(bundle); folder=texts(tmp_path)
    prepared=inputs.prepare_texts(folder,base)
    assert [d.path for d in prepared.train] == ['a.txt','c.md']
    assert [d.path for d in prepared.validation] == ['b.txt']
    assert prepared.base_digest == base.digest
    assert prepared.base_training_scope == 'unknown'
    assert [(e.path,e.reason) for e in prepared.excluded] == [('duplicate.txt','duplicate'),('empty.txt','empty')]
    tok=inputs.open_tokeniser(base)
    for doc in prepared.train+prepared.validation:
        rows=[w for w in prepared.windows if w.document_sha256==doc.sha256]
        expected=tok.encode(doc.text,add_special_tokens=False)+[tok.eos_token_id]
        assert [i for row in rows for i in row.labels[1:]] == expected[1:]
        assert all(row.ids==row.labels for row in rows)
        assert all(row.stop-row.start==len(row.ids) for row in rows)
    assert prepared.train_targets == sum(w.targets for w in prepared.windows if w.split=='train')
    assert prepared.validation_targets > 0
    # Receipt owns original bytes, even after the original directory disappears.
    bundle.rename(tmp_path/'moved')
    assert inputs.prepare_texts(folder,base).digest == prepared.digest


def test_real_eos_and_short_windows_match_independent_loss(bundle,tmp_path):
    inputs=api(); base=inputs.inspect_base(bundle); prepared=inputs.prepare_texts(texts(tmp_path),base)
    model=GPT2LMHeadModel.from_pretrained(bundle,local_files_only=True).eval()
    rows=[list(w.ids) for w in prepared.windows]
    actual,count=held_out_loss(model,rows,base.pad_id)
    losses=[]
    with torch.no_grad():
        for row in rows:
            logits=model(torch.tensor([row])).logits[0,:-1].double()
            losses.extend((-torch.log_softmax(logits,-1)[torch.arange(len(row)-1),torch.tensor(row[1:])]).tolist())
    assert count==len(losses)
    assert actual==pytest.approx(sum(losses)/len(losses),abs=1e-6)
    assert any(len(row)<8 for row in rows)
    assert base.eos_id==base.pad_id


def test_overlap_from_even_incomplete_provenance_refuses(bundle,tmp_path):
    folder=texts(tmp_path)
    (bundle/'split.json').write_text(json.dumps({'train':[{'sha256':hashlib.sha256(b'water').hexdigest()}]}))
    with pytest.raises(ValueError,match='overlap'): api().prepare_texts(folder,api().inspect_base(bundle))


def test_too_few_distinct_documents_refuses(bundle,tmp_path):
    folder=tmp_path/'texts';folder.mkdir()
    (folder/'a.txt').write_text('same');(folder/'b.txt').write_text(' same ')
    with pytest.raises(ValueError,match='distinct'): api().prepare_texts(folder,api().inspect_base(bundle))


def test_absent_pairing_record_stays_unknown(bundle):
    path=bundle/'config.json'; data=json.loads(path.read_text()); del data['standard_tools_tokeniser_sha256']; path.write_text(json.dumps(data))
    assert api().inspect_base(bundle).tokeniser_provenance=='original_pairing_unknown'


def test_linked_parent_refused(bundle,tmp_path):
    link=tmp_path/'linked';link.symlink_to(bundle.parent,target_is_directory=True)
    with pytest.raises(ValueError,match='link'): api().inspect_base(link/bundle.name)


def test_malformed_shape_refused_before_tensor_decode(bundle,monkeypatch):
    inputs=api(); data=json.loads((bundle/'config.json').read_text()); data['n_layer']=1000000
    (bundle/'config.json').write_text(json.dumps(data))
    def forbidden(*args,**kwargs): pytest.fail('Tensor allocation reached for excessive config')
    monkeypatch.setattr(inputs,'load',forbidden)
    with pytest.raises(ValueError,match='dimensions'): inputs.inspect_base(bundle)


def test_text_change_during_read_refuses(bundle,tmp_path,monkeypatch):
    inputs=api(); base=inputs.inspect_base(bundle); folder=texts(tmp_path); original=inputs._read_regular
    def mutate(directory,name,limit):
        result=original(directory,name,limit)
        if name=='b.txt': (directory/'a.txt').write_text('changed')
        return result
    monkeypatch.setattr(inputs,'_read_regular',mutate)
    with pytest.raises(ValueError,match='changed'): inputs.prepare_texts(folder,base)


def test_huge_header_refuses(bundle):
    path=bundle/'model.safetensors';path.write_bytes(struct.pack('<Q',2**50))
    with pytest.raises(ValueError,match='header'): api().inspect_base(bundle)


@pytest.mark.parametrize('canonical,alias', [
    ('n_layer','num_hidden_layers'), ('n_embd','hidden_size'),
    ('n_positions','max_position_embeddings'), ('n_head','num_attention_heads'),
])
def test_effective_dimension_alias_refuses_before_model_construction(bundle, monkeypatch, canonical, alias):
    inputs=api()
    edit_json(bundle/'config.json', **{alias:1000000})
    def forbidden(*args, **kwargs):
        pytest.fail('Model constructor reached with conflicting excessive alias')
    monkeypatch.setattr(inputs,'GPT2LMHeadModel',forbidden)
    with pytest.raises(ValueError,match='alias|dimension'): inputs.inspect_base(bundle)


def test_unknown_config_key_refuses_before_model_construction(bundle,monkeypatch):
    inputs=api(); edit_json(bundle/'config.json',pruned_heads={'0':[0]})
    def forbidden(*args,**kwargs): pytest.fail('Unsupported config reached model construction')
    monkeypatch.setattr(inputs,'GPT2LMHeadModel',forbidden)
    with pytest.raises(ValueError,match='Unsupported config'): inputs.inspect_base(bundle)


def test_supported_dimension_alias_without_conflict_is_resolved(bundle):
    before=api().inspect_base(bundle)
    config=json.loads((bundle/'config.json').read_text())
    config['num_hidden_layers']=config.pop('n_layer')
    (bundle/'config.json').write_text(json.dumps(config))
    after=api().inspect_base(bundle)
    assert after.parameters==before.parameters


def test_expanding_normaliser_refuses_before_backend_construction(bundle,monkeypatch):
    inputs=api()
    backend=json.loads((bundle/'tokenizer.json').read_text())
    backend['normalizer']={'type':'Replace','pattern':{'String':'x'},'content':'x'*1024}
    (bundle/'tokenizer.json').write_text(json.dumps(backend))
    class ForbiddenBackend:
        @staticmethod
        def from_str(*args,**kwargs): pytest.fail('Expanding graph reached backend construction')
    monkeypatch.setattr(inputs,'Tokenizer',ForbiddenBackend)
    with pytest.raises(ValueError,match='Unsupported tokeniser graph'): inputs.inspect_base(bundle)


@pytest.mark.parametrize('field,value',[
    ('pre_tokenizer',{'type':'Sequence','pretokenizers':[]}),
    ('post_processor',{'type':'TemplateProcessing','single':[],'pair':[],'special_tokens':{}}),
    ('normalizer',{'type':'Sequence','normalizers':[]}),
    ('padding',{'strategy':{'Fixed':1000000},'direction':'Right','pad_to_multiple_of':None,'pad_id':1,'pad_type_id':0,'pad_token':'<|endoftext|>'}),
])
def test_unsupported_tokeniser_graph_refuses_before_backend(bundle,monkeypatch,field,value):
    inputs=api(); backend=json.loads((bundle/'tokenizer.json').read_text());backend[field]=value
    (bundle/'tokenizer.json').write_text(json.dumps(backend))
    class ForbiddenBackend:
        @staticmethod
        def from_str(*args,**kwargs): pytest.fail('Unsupported graph reached backend')
    monkeypatch.setattr(inputs,'Tokenizer',ForbiddenBackend)
    with pytest.raises(ValueError,match='Unsupported tokeniser graph'): inputs.inspect_base(bundle)


def test_preencoding_byte_budget_refuses_before_encoding(bundle,tmp_path,monkeypatch):
    inputs=api(); base=inputs.inspect_base(bundle)
    folder=tmp_path/'texts'; folder.mkdir();(folder/'a.txt').write_text('x'*(inputs.MAX_TOKENS+1));(folder/'b.txt').write_text('water')
    class ForbiddenEncoder:
        def encode(self,*args,**kwargs): pytest.fail('Over-budget document reached encoding')
    monkeypatch.setattr(inputs,'open_tokeniser',lambda _:ForbiddenEncoder())
    with pytest.raises(ValueError,match='encoding byte budget'): inputs.prepare_texts(folder,base)


def test_single_byte_added_special_refuses_before_backend(bundle,monkeypatch):
    inputs=api(); graph=json.loads((bundle/'tokenizer.json').read_text())
    graph['added_tokens'].append({'id':graph['model']['vocab']['x'],'content':'x','single_word':False,'lstrip':False,'rstrip':False,'normalized':False,'special':True})
    graph['pre_tokenizer']['add_prefix_space']=True
    (bundle/'tokenizer.json').write_text(json.dumps(graph))
    class ForbiddenBackend:
        @staticmethod
        def from_str(*args,**kwargs): pytest.fail('Unbounded added-special graph reached backend')
    monkeypatch.setattr(inputs,'Tokenizer',ForbiddenBackend)
    with pytest.raises(ValueError,match='Unsupported tokeniser graph'): inputs.inspect_base(bundle)


def test_metadata_cannot_introduce_special_tokens_outside_checked_graph(bundle,monkeypatch):
    inputs=api(); edit_json(bundle/'tokenizer_config.json',unk_token='x')
    class ForbiddenBackend:
        @staticmethod
        def from_str(*args,**kwargs): pytest.fail('Unchecked special token reached backend')
    monkeypatch.setattr(inputs,'Tokenizer',ForbiddenBackend)
    with pytest.raises(ValueError,match='Unsupported tokeniser special'): inputs.inspect_base(bundle)
