"""Structural preparation only: full-size execution remains supervisor-gated."""
import json
from pathlib import Path
import struct
import sys

import pytest
import torch
from transformers import GPT2Config,GPT2LMHeadModel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def api():
    from gpt2_tuning import probe
    return probe


def test_fullsize_inventory_matches_standard_meta_model_without_allocating():
    p=api()
    with torch.device('meta'):
        model=GPT2LMHeadModel(GPT2Config(**p.FULL_CONFIG))
    actual={name:tuple(value.shape) for name,value in model.state_dict().items() if name!='lm_head.weight'}
    assert p.fullsize_inventory()==actual
    assert sum(value.numel() for name,value in model.named_parameters())==124439808
    assert p.FULL_PARAMETER_COUNT==124439808
    assert p.FULL_TENSOR_BYTES==497759232


def test_proposed_policy_never_advertises_eligibility():
    proposal=api().policy_proposal()
    assert proposal['available'] is False
    assert proposal['resource_measurement']=='pending_accepted_supervisor'
    assert proposal['quality_claim']=='none_random_authored_fixture'
    assert proposal['weights_limit']>=497759232
    from gpt2_tuning.inputs import MAX_WEIGHTS,MAX_PARAMETERS
    assert MAX_WEIGHTS==64*1024*1024 and MAX_PARAMETERS==16000000


@pytest.mark.parametrize('change',['missing','extra','shape','offset','dtype','huge_header','huge_shape'])
def test_structural_refusals_without_tensor_allocation(change):
    p=api(); header=p.fullsize_header()
    key='transformer.wte.weight'
    if change=='missing':del header[key]
    elif change=='extra':header['surprise']={'dtype':'F32','shape':[1],'data_offsets':[0,4]}
    elif change=='shape':header[key]['shape']=[50258,768]
    elif change=='offset':header[key]['data_offsets'][1]+=4
    elif change=='dtype':header[key]['dtype']='F16'
    elif change=='huge_shape':header[key]['shape']=[2**60,2**60]
    raw=json.dumps(header).encode()
    if change=='huge_header':raw+=b' '*65536
    with pytest.raises(ValueError):p.validate_fullsize_header(raw,497759232)


def test_canonical_header_has_complete_bounded_payload():
    p=api(); raw=p.encode_header(p.fullsize_header())
    records=p.validate_fullsize_header(raw,p.FULL_TENSOR_BYTES)
    assert len(records)==148
    assert max(r['data_offsets'][1] for r in records.values())==497759232
    assert len(raw)<=65536 and len(raw)%8==0


def test_authored_dictionary_is_original_bounded_bytelevel():
    p=api(); tok=p.authored_tokeniser()
    assert len(tok)==50257 and tok.eos_token_id==50256
    assert tok.pad_token_id==tok.eos_token_id
    from gpt2_tuning.inputs import _checked_tokeniser_graph
    _checked_tokeniser_graph(tok.backend_tokenizer.to_str().encode())
    for text in ['Rain water.','café 🌙','<|endoftext|> rain','\nline\twords']:
        ids=tok.encode(text,add_special_tokens=False)
        assert ids and all(0<=i<50257 for i in ids)
        assert tok.decode(ids)==text


def test_authored_config_passes_existing_checked_config_contract():
    p=api()
    from gpt2_tuning.inputs import _checked_config
    raw=json.loads(p.authored_config_json(p.authored_tokeniser()))
    config=_checked_config(raw)
    assert (config.n_layer,config.n_head,config.n_embd,config.n_positions,config.vocab_size)==(12,12,768,1024,50257)


def test_actual_authored_fixture_still_refuses_development_admission(monkeypatch):
    import os,hashlib
    location=os.environ.get('MODELLAB_AUTHORED_GPT2')
    if not location:pytest.skip('Explicit authored fixture path required; no model acquisition')
    root=Path(location); report=json.loads((root/'provenance.json').read_text());base=root/'base'
    import gpt2_tuning.inputs as inputs
    def forbidden(*args,**kwargs):pytest.fail('Development policy reached full-size tensor inspection')
    monkeypatch.setattr(inputs,'_inventory',forbidden)
    with pytest.raises(ValueError,match='bounded plain single-link'):inputs.inspect_base(base)
    with (base/'model.safetensors').open('rb') as stream:
        header_size=struct.unpack('<Q',stream.read(8))[0]
        assert header_size<=65536
        api().validate_fullsize_header(stream.read(header_size),report['tensor_bytes'])
    for record in report['files']:
        path=base/record['name'];digest=hashlib.sha256()
        with path.open('rb') as stream:
            while chunk:=stream.read(1024*1024):digest.update(chunk)
        assert digest.hexdigest()==record['sha256']
        assert path.stat().st_size==record['bytes']


def test_every_authored_merged_piece_is_reachable_from_literal_text():
    tok=api().authored_tokeniser()
    merged=sorted((index,piece) for piece,index in tok.get_vocab().items() if 256<=index<50256)
    encoded=tok.backend_tokenizer.encode_batch([piece for _,piece in merged],add_special_tokens=False)
    assert len(merged)==50000
    assert all(row.ids==[index] for (index,_),row in zip(merged,encoded))
