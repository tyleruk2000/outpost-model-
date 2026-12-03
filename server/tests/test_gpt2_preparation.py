"""Whole-document provenance and current access, with disposable genuine Parquet."""
import hashlib
import importlib
import json
from dataclasses import asdict
from pathlib import Path
import pytest
from modellab.datasets import records, store

ID = 'abc012345678'


def api():
    return importlib.import_module('modellab.fine_tuning.gpt2_preparation')


def dataset(tmp_path, texts=('Alpha\n\n café 🌙 and rain.', 'Beta water and sunlight.'), private=False, mutate=None):
    root = tmp_path / 'datasets' / ID
    (root / 'data').mkdir(parents=True)
    info = store.DatasetInfo(ID, 'Disposable', None, [], [], 0, 0, '2026-12-03', '', private=private)
    info.sources = [{'type': 'paste', 'label': 'Authored'}]
    info.files = [{'path': f'{i}.txt', 'source': 0, 'chars': len(t), 'format': 'text'} for i,t in enumerate(texts)]
    results = {}
    for split in ('train','val'):
        writer = records.SplitWriter(root/'data', split)
        for i,text in enumerate(texts):
            cut = len(text)-int(len(text)*.1)
            row = {'doc_index':i,'source':0,'doc':f'{i}.txt','offset':0 if split=='train' else cut,
                   'part':text[:cut] if split=='train' else text[cut:]}
            if mutate: mutate(split,row)
            writer.add(**row)
        results[split] = writer.close()
    for key,value in records.describe(results['train'],results['val'],[]).items(): setattr(info,key,value)
    info.cleaning={'steps':[],'passages_in':len(texts),'passages_out':len(texts)}
    info.train_chars=results['train']['chars']; info.val_chars=results['val']['chars']
    (root/'info.json').write_text(json.dumps(asdict(info)))
    return info,root


@pytest.fixture
def inline(monkeypatch,tmp_path):
    from modellab.datasets import builds
    def read(fn,options,**kwargs):
        kwargs['check_stop']()
        out=tmp_path/'reader';out.mkdir(exist_ok=True)
        fn([],out,lambda *a,**k:None,**options)
        kwargs['check_stop']()
        return json.loads((out/'result.json').read_text())
    monkeypatch.setattr(builds,'read_split_in_child',read)


def test_reconstructs_complete_unicode_documents_and_retains_evidence(tmp_path,inline):
    texts=('Alpha\n\n café 🌙 and rain.', 'Beta water and sunlight.')
    info,root=dataset(tmp_path,texts)
    before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    with api().stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
        payload=receipt.payload()
        assert [d['text'] for d in payload['documents']]==list(texts)
        assert payload['dataset_revision']==info.fingerprint
        assert payload['source']['cleaning']==info.cleaning
        assert payload['source']['data_files']==info.data_files
        assert {s['split'] for s in payload['documents'][0]['positions']}=={'train','val'}
        receipt.recheck()
    assert before=={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='closed'): receipt.payload()


@pytest.mark.parametrize('kind',['gap','overlap','source','doc','index'])
def test_refuses_unproven_cross_split_identity(tmp_path,inline,kind):
    def mutate(split,row):
        if split=='val' and row['doc_index']==0:
            if kind=='gap':row['offset']+=1
            elif kind=='overlap':row['offset']-=1
            elif kind=='source':row['source']=1
            elif kind=='doc':row['doc']='other.txt'
            else:row['doc_index']=1
    info,_=dataset(tmp_path,mutate=mutate)
    with pytest.raises(ValueError,match='document|reconstruct'):
        api().stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None)


def test_private_acknowledgement_before_reader_and_revocation(tmp_path,inline,monkeypatch):
    info,root=dataset(tmp_path,private=True)
    from modellab.datasets import builds
    original=builds.read_split_in_child
    def forbidden(*a,**k):pytest.fail('Read private content without acknowledgement')
    monkeypatch.setattr(builds,'read_split_in_child',forbidden)
    with pytest.raises(Exception,match='private'):api().stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None)
    monkeypatch.setattr(builds,'read_split_in_child',original)
    with api().stage_documents(tmp_path,ID,info.fingerprint,True,lambda:None) as receipt:
        info.status='failed';(root/'info.json').write_text(json.dumps(asdict(info)))
        with pytest.raises(Exception):receipt.payload()


@pytest.mark.parametrize('change',['metadata','shard','delete','legacy','ambiguous','count','revision'])
def test_refuses_changed_or_unverifiable_dataset(tmp_path,inline,change):
    module=api()
    info,root=dataset(tmp_path)
    if change in {'metadata','shard','delete'}:
        with api().stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
            path=root/'info.json' if change in {'metadata','delete'} else next((root/'data').iterdir())
            if change=='delete':path.unlink()
            else:path.write_bytes(path.read_bytes()+b' ')
            with pytest.raises(Exception):receipt.payload()
    else:
        if change=='legacy':info.format_version=1
        elif change=='ambiguous':info.files[0]['stored_documents']={'train':1,'val':1}
        elif change=='count':info.files*=129
        (root/'info.json').write_text(json.dumps(asdict(info)))
        with pytest.raises(Exception):api().stage_documents(tmp_path,ID,'f'*64 if change=='revision' else info.fingerprint,False,lambda:None)


def test_actual_bounded_dataset_child(tmp_path):
    info,_=dataset(tmp_path)
    with api().stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
        assert len(receipt.payload()['documents'])==2


def authority_and_asset():
    from modellab.fine_tuning.gpt2_contracts import AssetInfo,contract_examples
    from dataclasses import make_dataclass
    asset=AssetInfo.model_validate(contract_examples()['AssetInfo']).model_copy(update={'available':True,'effective_private':False})
    Authority=make_dataclass('Authority',[('asset_id',str),('asset_revision',str),('base_digest',str)],frozen=True)
    return asset,lambda _:Authority(asset.asset_id,asset.revision,'c'*64)


def worker_result(payload,asset):
    module=api();docs=[]
    for row in payload['documents']:
        text=row['text'].strip()
        docs.append({'path':row['document_id'],'text':text,'sha256':hashlib.sha256(text.encode()).hexdigest(),
                     'source_sha256':row['source_sha256'],'source_length':row['source_length']})
    import random
    docs.sort(key=lambda d:d['path']);random.Random(42).shuffle(docs)
    windows=[{'split':s,'document_sha256':d['sha256'],'start':0,'stop':2,'ids':[1,0],'labels':[1,0],'targets':1}
             for s,d in [('train',docs[1]),('validation',docs[0])]]
    result={'base_digest':'c'*64,'train':[docs[1]],'validation':[docs[0]],'windows':windows,'excluded':[],
            'train_targets':1,'validation_targets':1,'base_training_scope':'unknown','document_revision':payload['revision'],
            'tokeniser_revision':asset.tokeniser_revision,'policy_revision':module.policy_revision(),
            'block_size':asset.context_limit,'sample':{'ids':[1,0],'pieces':['a','<|endoftext|>'],'labels':[1,0]},'split_seed':42}
    return {**result,'revision':module.digest(result)}


def test_publish_open_exact_receipt_and_current_authorisation(tmp_path,inline):
    module=api();info,root=dataset(tmp_path);asset,authorize=authority_and_asset()
    with module.stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
        result=worker_result(receipt.payload(),asset)
        published=module.publish_preparation(tmp_path,receipt,asset,result,False,authorize_asset=authorize)
    assert published.asset_revision==asset.revision
    with module.open_preparation(tmp_path,published.preparation_id,published.revision,False,authorize_asset=authorize) as prepared:
        assert prepared.info==published
        assert prepared.payload()['preparation']['revision']==result['revision']
        prepared.recheck()
        def revoked(_):raise PermissionError('Access revoked')
        with pytest.raises(PermissionError):module.open_preparation(tmp_path,published.preparation_id,published.revision,False,authorize_asset=revoked)
        info.private=True;(root/'info.json').write_text(json.dumps(asdict(info)))
        with pytest.raises(Exception):prepared.payload()
    with pytest.raises(ValueError,match='closed'):prepared.payload()


@pytest.mark.parametrize('change',['ids','labels','document','split','base','policy','consent','authority'])
def test_publication_refuses_mismatched_evidence(tmp_path,inline,change):
    module=api();info,_=dataset(tmp_path);asset,authorize=authority_and_asset()
    with module.stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
        result=worker_result(receipt.payload(),asset);consent=False
        if change=='ids':result['windows'][0]['ids']=[2,0]
        elif change=='labels':result['windows'][0]['labels']=[2,0]
        elif change=='document':result['train'][0]['text']='different'
        elif change=='split':result['train'],result['validation']=result['validation'],result['train']
        elif change=='base':result['base_digest']='f'*64
        elif change=='policy':result['policy_revision']='f'*64
        elif change=='consent':consent=True
        else:authorize=lambda _:True
        # Even a self-consistent edited worker hash cannot alter source/split/base.
        if change not in {'ids','labels'}:result['revision']=module.digest({k:v for k,v in result.items() if k!='revision'})
        with pytest.raises(ValueError):module.publish_preparation(tmp_path,receipt,asset,result,consent,authorize_asset=authorize)
        assert not (tmp_path/'gpt2-preparations').exists()


def test_private_model_inheritance_and_prepared_file_replacement(tmp_path,inline):
    module=api();info,_=dataset(tmp_path);asset,authorize=authority_and_asset();asset=asset.model_copy(update={'effective_private':True})
    with module.stage_documents(tmp_path,ID,info.fingerprint,True,lambda:None) as receipt:
        result=worker_result(receipt.payload(),asset)
        published=module.publish_preparation(tmp_path,receipt,asset,result,True,authorize_asset=authorize)
    assert published.effective_private
    with pytest.raises(Exception):module.open_preparation(tmp_path,published.preparation_id,published.revision,False,authorize_asset=authorize)
    with module.open_preparation(tmp_path,published.preparation_id,published.revision,True,authorize_asset=authorize) as prepared:
        path=tmp_path/'gpt2-preparations'/published.preparation_id/'prepared.json'
        raw=path.read_bytes();path.unlink();path.write_bytes(raw)
        with pytest.raises(Exception):prepared.payload()


def test_midread_replacement_and_usage_guard(tmp_path,inline,monkeypatch):
    module=api();info,root=dataset(tmp_path)
    from modellab.datasets import builds
    original=builds.read_split_in_child
    def changed(*args,**kwargs):
        with pytest.raises(Exception,match='using dataset'):store.delete_dataset(tmp_path,ID)
        value=original(*args,**kwargs)
        (root/'info.json').write_text((root/'info.json').read_text()+' ')
        return value
    monkeypatch.setattr(builds,'read_split_in_child',changed)
    with pytest.raises(Exception):module.stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None)


def test_parent_import_does_not_load_optional_runtime():
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    code='''
import importlib.abc,sys
sys.path.insert(0,sys.argv[1])
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'torch','numpy','transformers','tokenizers','peft','safetensors','pyarrow'}:raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
from modellab.fine_tuning import gpt2_preparation
'''
    result=subprocess.run([sys.executable,'-I','-c',code,str(root)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_private_preview_not_stored_in_passive_metadata(tmp_path,inline):
    module=api();info,_=dataset(tmp_path,private=True);asset,authorize=authority_and_asset()
    with module.stage_documents(tmp_path,ID,info.fingerprint,True,lambda:None) as receipt:
        published=module.publish_preparation(tmp_path,receipt,asset,worker_result(receipt.payload(),asset),True,authorize_asset=authorize)
    marker=json.loads((tmp_path/'gpt2-preparations'/published.preparation_id/'info.json').read_text())
    assert 'sample' not in json.dumps(marker)
    assert 'Alpha' not in json.dumps(marker)


def test_invalid_catalogue_fingerprint_is_not_a_revision(tmp_path,inline):
    module=api();info,root=dataset(tmp_path)
    info.fingerprint='e'*64;(root/'info.json').write_text(json.dumps(asdict(info)))
    with pytest.raises(ValueError):module.stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None)


def test_preview_access_rechecks_current_asset_permission(tmp_path,inline):
    module=api();info,_=dataset(tmp_path);asset,authorize=authority_and_asset();revoked=False
    def current(a):
        if revoked:raise PermissionError('Revoked')
        return authorize(a)
    with module.stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
        published=module.publish_preparation(tmp_path,receipt,asset,worker_result(receipt.payload(),asset),False,authorize_asset=current)
    with module.open_preparation(tmp_path,published.preparation_id,published.revision,False,authorize_asset=current) as prepared:
        revoked=True
        with pytest.raises(PermissionError):_ = prepared.info


def test_post_preview_identical_dataset_replacement_refuses_fresh_open(tmp_path,inline):
    module=api();info,root=dataset(tmp_path);asset,authorize=authority_and_asset()
    with module.stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
        published=module.publish_preparation(tmp_path,receipt,asset,worker_result(receipt.payload(),asset),False,authorize_asset=authorize)
    path=next((root/'data').iterdir());raw=path.read_bytes();path.unlink();path.write_bytes(raw)
    with pytest.raises(ValueError,match='changed'):
        module.open_preparation(tmp_path,published.preparation_id,published.revision,False,authorize_asset=authorize)


@pytest.mark.parametrize('target',['dataset_metadata','marker','prepared'])
def test_parent_json_growth_is_bounded_before_decoding(tmp_path,inline,monkeypatch,target):
    from contextlib import contextmanager
    module=api();info,root=dataset(tmp_path);asset,authorize=authority_and_asset()
    if target=='dataset_metadata':
        path=root/'info.json';limit=path.stat().st_size
        monkeypatch.setattr(module,'MAX_METADATA_BYTES',limit)
        action=lambda:module.stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None)
    else:
        with module.stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
            published=module.publish_preparation(tmp_path,receipt,asset,worker_result(receipt.payload(),asset),False,authorize_asset=authorize)
        path=tmp_path/'gpt2-preparations'/published.preparation_id/('info.json' if target=='marker' else 'prepared.json')
        limit=65536 if target=='marker' else path.stat().st_size
        if target=='prepared':monkeypatch.setattr(module,'MAX_PREPARATION_BYTES',limit)
        action=lambda:module.open_preparation(tmp_path,published.preparation_id,published.revision,False,authorize_asset=authorize)
    original_open=module.CompletedFile.open;original_loads=json.loads
    requests=[];received=[];grown=False
    class Observed:
        def __init__(self,stream):self.stream=stream
        def read(self,size=-1):
            requests.append(size)
            raw=self.stream.read(size);received.append(len(raw));return raw
        def __getattr__(self,name):return getattr(self.stream,name)
    @contextmanager
    def grow_after_descriptor_check(handle):
        nonlocal grown
        with original_open(handle) as stream:
            if handle.directory/handle.name==path and not grown:
                grown=True
                with path.open('ab') as output:output.write(b' '*(limit-path.stat().st_size+128))
                yield Observed(stream)
            else:yield stream
    def bounded_decoder(raw,*args,**kwargs):
        if grown and isinstance(raw,bytes) and len(raw)>limit:
            pytest.fail('Oversized JSON reached decoding before the byte bound')
        return original_loads(raw,*args,**kwargs)
    monkeypatch.setattr(module.CompletedFile,'open',grow_after_descriptor_check)
    monkeypatch.setattr(json,'loads',bounded_decoder)
    with pytest.raises(ValueError,match='bound'):action()
    assert grown and requests==[limit+1] and received==[limit+1]


@pytest.mark.parametrize('steps',[[],[{'name':'whitespace'},{'name':'min_length','min_chars':4}]])
def test_real_dataset_builder_cleaning_funnel_reconstructs_documents(tmp_path,inline,steps):
    from modellab.datasets.sources import TextSource
    from modellab.datasets.cleaning import Cleaner,CleaningStep
    sources=[TextSource(type='text',title=f'Document {i}',text=text) for i,text in enumerate(
        ['Alpha   harbour. Café and lanterns.','Beta   boats. Water and sunlight.'])]
    info=store.create_dataset(tmp_path,'Actual builder',sources=sources,cleaning=steps)
    assert info.status=='ready' and isinstance(info.cleaning,dict)
    recorded=Cleaner([CleaningStep(**step) for step in steps]).recorded()
    hashes={name:info.splits[name]['text_sha256'] for name in records.FILE_SPLITS.values()}
    assert records.fingerprint(hashes,recorded,info.split_rule)==info.fingerprint
    with api().stage_documents(tmp_path,info.id,info.fingerprint,False,lambda:None) as receipt:
        body=receipt.payload();assert len(body['documents'])==2
        assert body['source']['cleaning']==info.cleaning
        receipt.recheck()


@pytest.mark.parametrize('bad',[None,[],{'steps':None,'passages_in':2,'passages_out':2},
    {'steps':[],'passages_in':True,'passages_out':1},{'steps':[],'passages_in':2,'passages_out':3},
    {'steps':[],'passages_in':2,'passages_out':2,'extra':1}])
def test_malformed_cleaning_funnel_refuses_before_document_reader(tmp_path,monkeypatch,bad):
    info,root=dataset(tmp_path);info.cleaning=bad;(root/'info.json').write_text(json.dumps(asdict(info)))
    from modellab.datasets import builds
    monkeypatch.setattr(builds,'read_split_in_child',lambda *a,**k:pytest.fail('Read malformed cleaning evidence'))
    with pytest.raises(ValueError):api().stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None)


@pytest.mark.parametrize('change',['name','options','boolean_option','step_shape','duplicate','stats'])
def test_real_built_cleaning_mutation_refuses(tmp_path,monkeypatch,change):
    from modellab.datasets.sources import TextSource
    info=store.create_dataset(tmp_path,'Actual cleaning',sources=[TextSource(type='text',title='one',text='An authored harbour has calm water.')],
                              cleaning=[{'name':'min_length','min_chars':4}])
    step=info.cleaning['steps'][0]
    if change=='name':step['name']='whitespace'
    elif change=='options':step['options']['min_chars']=5
    elif change=='boolean_option':step['options']['min_chars']=True
    elif change=='step_shape':info.cleaning['steps']=[None]
    elif change=='duplicate':info.cleaning['steps'].append(dict(step))
    else:step['passages_in']=True
    path=tmp_path/'datasets'/info.id/'info.json';path.write_text(json.dumps(asdict(info)))
    from modellab.datasets import builds
    monkeypatch.setattr(builds,'read_split_in_child',lambda *a,**k:pytest.fail('Read changed cleaning evidence'))
    with pytest.raises(ValueError):api().stage_documents(tmp_path,info.id,info.fingerprint,False,lambda:None)


def test_cleaning_metadata_mutation_after_capture_invalidates_receipt(tmp_path,inline):
    info,root=dataset(tmp_path)
    with api().stage_documents(tmp_path,ID,info.fingerprint,False,lambda:None) as receipt:
        current=json.loads((root/'info.json').read_text());current['cleaning']['passages_in']+=1
        (root/'info.json').write_text(json.dumps(current))
        with pytest.raises(ValueError,match='metadata changed'):receipt.recheck()
