"""Tokenizer-only product preparation; no model allocation or loading."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
from transformers import PreTrainedTokenizerFast
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def api():return importlib.import_module('gpt2_product.preparation')


def sha(text):return hashlib.sha256(text.encode()).hexdigest()


def receipt(texts):
    docs=[{'document_id':f'{i:064x}','text':t,'source_sha256':sha(t),'source_length':len(t.encode()),
           'document_index':i,'source_index':0,'positions':[{'split':'train','start':0,'chars':len(t)}]} for i,t in enumerate(texts)]
    value={'version':1,'dataset_id':'abc012345678','dataset_revision':'a'*64,'metadata_sha256':'b'*64,
           'consent':False,'effective_private':False,'source':{},'documents':docs}
    raw=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
    return {**value,'revision':hashlib.sha256(raw).hexdigest()}


@pytest.fixture
def base(monkeypatch):
    # Original byte dictionary; fixed mappings, no fitting/extension.
    alphabet=sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab={'<|endoftext|>':0,**{c:i+1 for i,c in enumerate(alphabet)}}
    backend=Tokenizer(models.BPE(vocab,[]));backend.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder=decoders.ByteLevel()
    tok=PreTrainedTokenizerFast(tokenizer_object=backend,eos_token='<|endoftext|>',pad_token='<|endoftext|>')
    from gpt2_product import admission
    from gpt2_tuning.inputs import tokeniser_identity
    monkeypatch.setattr(admission,'open_product_tokeniser',lambda _:tok)
    return SimpleNamespace(digest='c'*64,tokeniser_sha256=tokeniser_identity(tok),files=(),eos_id=0,pad_id=0,block_size=8),tok


def test_whole_document_dedup_split_and_exact_eos_targets(base):
    b,tok=base
    r=receipt(['  alpha café 🌙  ','beta water','alpha café 🌙','','z'])
    p=api().prepare_documents(r,b)
    assert len(p.train)==2 and len(p.validation)==1
    assert len(p.excluded)==2
    docs={d.sha256:d for d in p.train+p.validation}
    assert not {d.sha256 for d in p.train}&{d.sha256 for d in p.validation}
    assert p.train_targets+p.validation_targets==sum(len(tok.encode(d.text,add_special_tokens=False)) for d in docs.values())
    for d in docs.values():
        windows=[w for w in p.windows if w.document_sha256==d.sha256]
        assert windows[-1].ids[-1]==0
        assert [x for w in windows for x in w.labels[1:]]==(tok.encode(d.text,add_special_tokens=False)+[0])[1:]
        assert all(w.ids==w.labels and len(w.ids)<=8 for w in windows)
    payload=p.payload()
    assert len(payload['sample']['ids'])<=64
    assert payload['revision']==p.digest
    assert api().prepare_documents(r,b).digest==p.digest


@pytest.mark.parametrize('texts',[['same','same'],['','x'],['x'],['a'*262141,'b'],['🌙'*65536,'b']])
def test_refuses_empty_duplicate_or_pretoken_overflow_before_tokenisation(base,monkeypatch,texts):
    b,_=base
    from gpt2_product import admission
    monkeypatch.setattr(admission,'open_product_tokeniser',lambda _:pytest.fail('Tokeniser opened before document checks'))
    with pytest.raises(ValueError):api().prepare_documents(receipt(texts),b)


def test_padding_uses_attention_not_eos_identity(base):
    b,_=base
    p=api().prepare_documents(receipt(['abcdefghi','z']),b)
    # Exercise the existing reviewed batch implementation without a constructor.
    from gpt2_tuning.recipe import Recipe
    owner=SimpleNamespace(base=b)
    ids,labels,mask=Recipe.batch(owner,[p.windows[0],p.windows[-1]])
    assert (labels[mask==0]==-100).all()
    assert (labels[(ids==0)&(mask==1)]==0).all()


def test_changes_to_source_consent_or_policy_change_digest(base,monkeypatch):
    b,_=base;r=receipt(['alpha','beta']);first=api().prepare_documents(r,b)
    r['consent']=True;r['revision']=api().digest({k:v for k,v in r.items() if k!='revision'})
    assert api().prepare_documents(r,b).digest!=first.digest
    r['documents'][0]['text']='tampered'
    with pytest.raises(ValueError):api().prepare_documents(r,b)


def test_exact_known_heldout_overlap_refuses_and_incomplete_remains_unknown(base):
    b,_=base;r=receipt(['alpha','beta']);p=api().prepare_documents(r,b)
    from gpt2_tuning.inputs import CheckedFile
    def file(records,complete=False):
        raw=json.dumps({'train':records,'complete':complete}).encode()
        return CheckedFile('split.json',len(raw),hashlib.sha256(raw).hexdigest(),raw)
    b.files=(file([{'sha256':p.validation[0].sha256}]),)
    with pytest.raises(ValueError,match='overlap'):api().prepare_documents(r,b)
    b.files=(file([{'sha256':'f'*64}]),)
    assert api().prepare_documents(r,b).base_training_scope=='unknown'


def test_actual_original_product_tokeniser_without_model(base,monkeypatch,tmp_path):
    b,tok=base
    monkeypatch.undo()
    tok.save_pretrained(tmp_path)
    from gpt2_tuning.inputs import CheckedFile
    b.files=tuple(CheckedFile(p.name,len(p.read_bytes()),hashlib.sha256(p.read_bytes()).hexdigest(),p.read_bytes())
                  for p in tmp_path.iterdir() if p.is_file())
    from gpt2_product.admission import open_product_tokeniser
    before=tok.get_vocab()
    p=api().prepare_documents(receipt(['é🌙 prose','second document']),b)
    assert open_product_tokeniser(b).get_vocab()==before
    assert p.train_targets+p.validation_targets==len('é🌙 prose'.encode())+len('second document'.encode())


def test_actual_token_count_guard_even_for_unexpected_expansion(base,monkeypatch):
    b,tok=base
    monkeypatch.setattr(tok,'encode',lambda *a,**k:[1]*262144)
    with pytest.raises(ValueError,match='Actual token bound'):api().prepare_documents(receipt(['a','b']),b)
