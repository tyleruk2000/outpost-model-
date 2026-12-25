"""Arbitrary compatible content under separate bounded product structural policy."""
import hashlib,json,struct,sys
from pathlib import Path
import pytest
import torch
from safetensors.torch import load_file,save_file
from test_gpt2_tuning_inputs import bundle
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def api():
    from gpt2_product import admission
    return admission


def inspect(bundle):
    a=api();return a.inspect_product_base(bundle,policy=a.product_policy())


def test_arbitrary_development_weights_are_accepted_without_fixture_hashes(bundle):
    before={p.name:p.read_bytes() for p in bundle.iterdir()}
    first=inspect(bundle)
    assert first.hardware_readiness=='unavailable_requires_preflight_and_approval'
    assert before=={p.name:p.read_bytes() for p in bundle.iterdir()}
    state=load_file(bundle/'model.safetensors');state['transformer.ln_f.bias'][0]+=.125
    save_file(state,bundle/'model.safetensors')
    second=inspect(bundle)
    assert first.digest!=second.digest and first.parameter_count==second.parameter_count==3016
    assert second.tokeniser_sha256==first.tokeniser_sha256


def test_product_policy_cannot_be_overridden_and_proof_stays_unchanged(bundle):
    a=api();policy=a.product_policy();assert policy['version']=='gpt2-local-product-v1'
    assert 'available' not in policy and 'fixture' not in json.dumps(policy)
    bad={**policy,'max_bundle_bytes':2**60}
    with pytest.raises(ValueError):a.inspect_product_base(bundle,policy=bad)
    from gpt2_tuning import inputs
    assert inputs.MAX_WEIGHTS==67108864 and inputs.MAX_PARAMETERS==16000000


@pytest.mark.parametrize('change',['family','quantised','sharded','code','dtype','duplicate_config','duplicate_header','bool_offset','overlap','gap','trailing','nan','link','growth','extra_tensor','missing_tensor'])
def test_structural_refusals_before_any_model_constructor(bundle,monkeypatch,change):
    from transformers import GPT2LMHeadModel
    a=api()
    def forbidden(*args,**kwargs):pytest.fail('Structural admission attempted model allocation')
    monkeypatch.setattr(GPT2LMHeadModel,'__init__',forbidden)
    path=bundle/'model.safetensors'
    if change in {'family','quantised'}:
        data=json.loads((bundle/'config.json').read_text());data.update({'model_type':'llama'} if change=='family' else {'quantization_config':{}});(bundle/'config.json').write_text(json.dumps(data))
    elif change in {'sharded','code'}:(bundle/('model.safetensors.index.json' if change=='sharded' else 'model.py')).write_text('{}')
    elif change=='duplicate_config':
        raw=(bundle/'config.json').read_text();(bundle/'config.json').write_text(raw.replace('{','{"model_type":"gpt2",',1))
    elif change=='link':
        path.rename(bundle/'weights');path.symlink_to(bundle/'weights')
    elif change=='growth':
        original=a._read_regular
        def grow(directory,name,limit):
            value=original(directory,name,limit)
            if name=='model.safetensors':
                with path.open('ab') as f:f.write(b'x')
            return value
        monkeypatch.setattr(a,'_read_regular',grow)
    elif change in {'nan','extra_tensor','missing_tensor'}:
        state=load_file(path)
        if change=='nan':state['transformer.ln_f.bias'][0]=float('nan')
        elif change=='extra_tensor':state['extra']=torch.zeros(1)
        else:state.pop('transformer.ln_f.bias')
        save_file(state,path)
    else:
        raw=path.read_bytes();length=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+length]);payload=raw[8+length:];keys=[k for k in header if k!='__metadata__'];key=keys[0]
        if change=='dtype':header[key]['dtype']='F16'
        elif change=='bool_offset':header[key]['data_offsets'][0]=False
        elif change=='overlap':header[keys[1]]['data_offsets']=header[key]['data_offsets'][:]
        elif change=='gap':
            for k in keys:header[k]['data_offsets']=[v+4 for v in header[k]['data_offsets']]
            payload=b'0000'+payload
        elif change=='trailing':payload+=b'0000'
        encoded=json.dumps(header).encode()
        if change=='duplicate_header':encoded=encoded[:-1]+b',"'+key.encode()+b'":'+json.dumps(header[key]).encode()+b'}'
        encoded+=b' '*((-len(encoded))%8);path.write_bytes(struct.pack('<Q',len(encoded))+encoded+payload)
    with pytest.raises(ValueError):inspect(bundle)


def test_safe_reordered_payload_layout_is_accepted(bundle):
    a=api();first=inspect(bundle);path=bundle/'model.safetensors';raw=path.read_bytes();size=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+size]);payload=raw[8+size:]
    new={};chunks=[];position=0
    for key in reversed([k for k in header if k!='__metadata__']):
        record=header[key];start,end=record['data_offsets'];data=payload[start:end];chunks.append(data)
        new[key]={**record,'data_offsets':[position,position+len(data)]};position+=len(data)
    new['__metadata__']={'format':'pt','note':'arbitrary compatible content'}
    encoded=json.dumps(new).encode();encoded+=b' '*((-len(encoded))%8)
    path.write_bytes(struct.pack('<Q',len(encoded))+encoded+b''.join(chunks))
    second=inspect(bundle)
    assert first.digest!=second.digest and first.parameters==second.parameters


def test_exact_standard_shapes_accept_null_inner_and_noncanonical_order_without_model_allocation(monkeypatch):
    a=api()
    from gpt2_tuning.probe import FULL_CONFIG,fullsize_inventory
    from transformers import GPT2Config,GPT2LMHeadModel
    def forbidden(*args,**kwargs):pytest.fail('Full-size structural check allocated a model')
    monkeypatch.setattr(GPT2LMHeadModel,'__init__',forbidden)
    config=GPT2Config(**{**FULL_CONFIG,'n_inner':None})
    assert a.shape_class(config)=='standard124m'
    header={};position=0
    for name,shape in reversed(list(fullsize_inventory().items())):
        count=1
        for dim in shape:count*=dim
        header[name]={'dtype':'F32','shape':list(shape),'data_offsets':[position,position+count*4]};position+=count*4
    inventory,count=a.validate_header(json.dumps(header).encode(),position,config)
    assert count==124439808 and len(inventory)==148
    header['transformer.wte.weight']['shape']=[50258,768]
    with pytest.raises(ValueError):a.validate_header(json.dumps(header).encode(),position,config)


@pytest.mark.parametrize('field,value',[('activation_function','relu'),('attn_pdrop',0.),('bos_token_id',0),('eos_token_id',0),('n_inner',2048),('tie_word_embeddings',False),('add_cross_attention',True)])
def test_standard_configuration_is_exact(field,value):
    a=api();from gpt2_tuning.probe import FULL_CONFIG
    from transformers import GPT2Config
    with pytest.raises(ValueError):a.shape_class(GPT2Config(**{**FULL_CONFIG,field:value}))


def test_offset_postprocessor_keeps_original_bytes_and_ids(bundle):
    from tokenizers import processors
    from gpt2_tuning.inputs import inspect_base,open_tokeniser
    from train import tokeniser_identity
    a=api();original=open_tokeniser(inspect_base(bundle));original.backend_tokenizer.post_processor=processors.ByteLevel(trim_offsets=True)
    original.save_pretrained(bundle)
    config=json.loads((bundle/'config.json').read_text());config['standard_tools_tokeniser_sha256']=tokeniser_identity(original);(bundle/'config.json').write_text(json.dumps(config))
    before={p.name:p.read_bytes() for p in bundle.iterdir()};base=inspect(bundle);opened=a.open_product_tokeniser(base)
    without=a.open_product_tokeniser(base);without.backend_tokenizer.post_processor=None
    for text in ['café 🌙',' rain\twater\n','<|endoftext|>rain','aé中z','\r\n']:
        assert opened.encode(text,add_special_tokens=False)==without.encode(text,add_special_tokens=False)==original.encode(text,add_special_tokens=False)
    assert opened.get_vocab()==original.get_vocab()
    assert set(opened.get_vocab().values())==set(range(len(opened)))
    assert before=={p.name:p.read_bytes() for p in bundle.iterdir()}


@pytest.mark.parametrize('node',[{'type':'ByteLevel','trim_offsets':True}, {'type':'ByteLevel','add_prefix_space':True,'trim_offsets':True,'use_regex':True,'unknown':1}, {'type':'TemplateProcessing'}, {'type':'ByteLevel','add_prefix_space':1,'trim_offsets':True,'use_regex':True}])
def test_unsupported_postprocessors_refuse_before_rust(bundle,monkeypatch,node):
    a=api();data=json.loads((bundle/'tokenizer.json').read_text());data['post_processor']=node;(bundle/'tokenizer.json').write_text(json.dumps(data))
    def forbidden(*args,**kwargs):pytest.fail('Unchecked graph reached Rust')
    monkeypatch.setattr(a.Tokenizer,'from_str',forbidden)
    with pytest.raises(ValueError):inspect(bundle)


def test_expanding_graph_and_new_specials_refuse(bundle,monkeypatch):
    a=api();data=json.loads((bundle/'tokenizer.json').read_text());data['normalizer']={'type':'Replace','pattern':{'String':'x'},'content':'x'*1000};(bundle/'tokenizer.json').write_text(json.dumps(data))
    def forbidden(*args,**kwargs):pytest.fail('Expanding graph reached Rust')
    monkeypatch.setattr(a.Tokenizer,'from_str',forbidden)
    with pytest.raises(ValueError):inspect(bundle)


def test_growth_and_total_bundle_size_refuse_before_large_read(bundle,monkeypatch):
    a=api();path=bundle/'vocab.json'
    with path.open('wb') as stream:stream.truncate(512*1024*1024)
    def forbidden(*args,**kwargs):pytest.fail('Oversized inventory reached file read')
    monkeypatch.setattr(a,'_read_regular',forbidden)
    with pytest.raises(ValueError):inspect(bundle)


def test_missing_postprocessor_field_does_not_bypass_original_graph_schema(bundle,monkeypatch):
    a=api();data=json.loads((bundle/'tokenizer.json').read_text());del data['post_processor'];(bundle/'tokenizer.json').write_text(json.dumps(data))
    def forbidden(*args,**kwargs):pytest.fail('Incomplete graph reached Rust')
    monkeypatch.setattr(a.Tokenizer,'from_str',forbidden)
    with pytest.raises(ValueError):inspect(bundle)


def test_huge_config_is_bounded_before_inventory_construction(monkeypatch):
    a=api();from transformers import GPT2Config
    config=GPT2Config(n_layer=1000000)
    def forbidden(*args,**kwargs):pytest.fail('Unbounded config reached inventory construction')
    monkeypatch.setattr(a,'_development_inventory',forbidden)
    with pytest.raises(ValueError):a.shape_class(config)


@pytest.mark.parametrize('prefix,trim,regex',[(a,b,c) for a in (False,True) for b in (False,True) for c in (False,True)])
def test_all_offset_only_boolean_modes_preserve_ids(bundle,prefix,trim,regex):
    a=api();from gpt2_tuning.inputs import CheckedFile
    def checked(path):
        data=path.read_bytes();return CheckedFile(path.name,len(data),hashlib.sha256(data).hexdigest(),data)
    original_files=tuple(checked(bundle/name) for name in ('tokenizer.json','tokenizer_config.json'))
    reference=a._tokeniser(original_files)
    graph=json.loads(original_files[0].data);graph['post_processor']={'type':'ByteLevel','add_prefix_space':prefix,'trim_offsets':trim,'use_regex':regex}
    data=json.dumps(graph).encode();files=(CheckedFile('tokenizer.json',len(data),hashlib.sha256(data).hexdigest(),data),original_files[1])
    actual=a._tokeniser(files)
    corpus=['', ' a b\t\n','é🌙中','<|endoftext|> café','x\r\ny','é'*10]
    for value in corpus:
        assert actual.encode(value,add_special_tokens=False)==reference.encode(value,add_special_tokens=False)
    assert actual.get_vocab()==reference.get_vocab()


def test_actual_standard_metadata_dictionary_and_all_merge_ids():
    import os
    location=os.environ.get('MODELLAB_AUTHORED_GPT2')
    if not location:pytest.skip('Explicit local authored source required; no acquisition')
    a=api();from gpt2_tuning import inputs
    folder=Path(location)/'base';config=inputs._checked_config(json.loads((folder/'config.json').read_text()))
    with (folder/'model.safetensors').open('rb') as stream:
        size=struct.unpack('<Q',stream.read(8))[0];header=stream.read(size)
    records,count=a.validate_header(header,(folder/'model.safetensors').stat().st_size-8-size,config)
    assert count==124439808 and len(records)==148
    files=[]
    for name in ('tokenizer.json','tokenizer_config.json'):
        raw=(folder/name).read_bytes();files.append(inputs.CheckedFile(name,len(raw),hashlib.sha256(raw).hexdigest(),raw))
    tok=a._tokeniser(files);merged=sorted((index,piece) for piece,index in tok.get_vocab().items() if 256<=index<50256)
    assert len(tok)==50257 and len(merged)==50000
    encoded=tok.backend_tokenizer.encode_batch([piece for _,piece in merged],add_special_tokens=False)
    assert all(row.ids==[index] for (index,_),row in zip(merged,encoded))


def test_null_safetensors_metadata_refuses(bundle):
    path=bundle/'model.safetensors';raw=path.read_bytes();size=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+size]);header['__metadata__']=None
    encoded=json.dumps(header).encode();encoded+=b' '*((-len(encoded))%8)
    path.write_bytes(struct.pack('<Q',len(encoded))+encoded+raw[8+size:])
    with pytest.raises(ValueError):inspect(bundle)


def test_unknown_declared_dtype_refuses_cleanly_before_config_loader(bundle):
    config=json.loads((bundle/'config.json').read_text());config['torch_dtype']='not-a-dtype';(bundle/'config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError):inspect(bundle)


def test_source_lock_and_metadata_bounds_match_frozen_dependencies():
    a=api();root=Path(__file__).resolve().parents[3]
    lock=json.loads((root/'runtime/gpt2_product/source-hashes.json').read_text())
    required={'examples/standard_tools/gpt2_product/__init__.py','examples/standard_tools/gpt2_product/admission.py',
              'runtime/gpt2_product/policy.json','examples/standard_tools/gpt2_tuning/__init__.py',
              'examples/standard_tools/gpt2_tuning/inputs.py','examples/standard_tools/gpt2_tuning/probe.py',
              'examples/standard_tools/train.py'}
    required.update({'examples/standard_tools/gpt2_product/protocol.py',
        'examples/standard_tools/gpt2_product/supervision.py','examples/standard_tools/gpt2_product/worker.py',
        'server/modellab/fine_tuning/gpt2_contracts.py','server/modellab/fine_tuning/gpt2_assets.py','server/modellab/fine_tuning/gpt2_activation.py',
        'server/modellab/fine_tuning/gpt2_jobs.py','server/modellab/fine_tuning/gpt2_routes.py'})
    required.update({'server/modellab/fine_tuning/gpt2_services.py',
        'server/modellab/fine_tuning/gpt2_preparation.py',
        'examples/standard_tools/gpt2_product/preparation.py',
        'server/modellab/training/auxiliary.py','server/modellab/training/worker.py',
        'server/modellab/tuning/chat_ownership.py'})
    required.update({'examples/standard_tools/gpt2_product/execution.py',
        'examples/standard_tools/gpt2_product/training.py','examples/standard_tools/gpt2_product/comparison.py',
        'examples/standard_tools/gpt2_tuning/recipe.py',
        'examples/standard_tools/gpt2_tuning/checkpoint.py'})
    required.add('server/modellab/fine_tuning/gpt2_constructor.py')
    required.add('server/modellab/fine_tuning/gpt2_runtime.py')
    required.add('server/modellab/fine_tuning/gpt2_comparison.py')
    required.add('server/modellab/fine_tuning/gpt2_run_no_native.py')
    required.add('server/modellab/fine_tuning/gpt2_attempt_storage.py')
    required.update({'server/modellab/fine_tuning/gpt2_no_native.py', 'server/modellab/training/custody.py'})
    required.update({'server/modellab/fine_tuning/gpt2_publication.py', 'server/modellab/fine_tuning/gpt2_checkpoint.py', 'server/modellab/kinds/gpt2_kind.py', 'server/modellab/training/gpt2_ownership.py', 'server/modellab/fine_tuning/gpt2_training.py'})
    required.add('server/modellab/fine_tuning/gpt2_prepare_jobs.py')
    required.add('server/modellab/fine_tuning/gpt2_comparison_authority.py')
    # The shared prior-job guard's own-Qwen readers, and the Continue consent rule.
    required.update({'server/modellab/fine_tuning/qwen_admission.py', 'server/modellab/fine_tuning/qwen_constructor.py',
                     'server/modellab/fine_tuning/qwen_contracts.py', 'server/modellab/fine_tuning/qwen_launch.py',
                     'server/modellab/fine_tuning/qwen_ledger_io.py', 'server/modellab/training/continue_confirmation.py'})
    # The Hub half of the shared prior-job guard (chat_ownership.assert_jobs_settled calls it).
    required.add('server/modellab/hub_lesson/jobs.py')
    assert set(lock)==required
    from gpt2_product.supervision import checked_sources
    assert checked_sources() == hashlib.sha256(json.dumps(lock, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert all(hashlib.sha256((root/name).read_bytes()).hexdigest()==digest for name,digest in lock.items())
    assert a.product_policy()['file_limits']==a.FILE_LIMITS
    assert a.product_policy()['max_bundle_bytes']==a.MAX_BUNDLE_BYTES


@pytest.mark.parametrize('malformation', ['bom', 'utf16le', 'utf16be', 'utf32le', 'utf32be',
                                         'high_surrogate', 'low_surrogate', 'surrogate_key'])
def test_header_encoding_and_scalar_refusals_before_loading(bundle, monkeypatch, malformation):
    from gpt2_tuning import inputs
    from safetensors import SafetensorError
    from safetensors.torch import load
    path=bundle/'model.safetensors';raw=path.read_bytes();size=struct.unpack('<Q',raw[:8])[0]
    header=json.loads(raw[8:8+size]);header['__metadata__']={'note':'hello'}
    if malformation=='high_surrogate':header['__metadata__']['note']='\ud800'
    elif malformation=='low_surrogate':header['__metadata__']['note']='\udfff'
    elif malformation=='surrogate_key':header['__metadata__']['\ud800']='hello'
    text=json.dumps(header)
    codecs={'utf16le':'utf-16-le','utf16be':'utf-16-be','utf32le':'utf-32-le','utf32be':'utf-32-be'}
    encoded=text.encode(codecs.get(malformation,'utf-8'))
    if malformation=='bom':encoded=b'\xef\xbb\xbf'+encoded
    encoded+=b' '*((-len(encoded))%8)
    malformed=struct.pack('<Q',len(encoded))+encoded+raw[8+size:];path.write_bytes(malformed)
    # Establish the exact pinned loader incompatibility on this tiny container.
    with pytest.raises(SafetensorError):load(malformed)
    def forbidden(*args,**kwargs):pytest.fail('Structural refusal reached tensor/model loading')
    monkeypatch.setattr(inputs,'load',forbidden)
    monkeypatch.setattr(inputs.GPT2LMHeadModel,'__init__',forbidden)
    monkeypatch.setattr('safetensors.torch.load',forbidden)
    monkeypatch.setattr('safetensors.torch.load_file',forbidden)
    with pytest.raises(ValueError):inspect(bundle)
    assert path.read_bytes()==malformed


@pytest.mark.parametrize('escaped', [False, True])
def test_valid_non_ascii_header_metadata_preserved(bundle, monkeypatch, escaped):
    from gpt2_tuning import inputs
    from safetensors.torch import load
    path=bundle/'model.safetensors';raw=path.read_bytes();size=struct.unpack('<Q',raw[:8])[0]
    header=json.loads(raw[8:8+size]);header['__metadata__']={'café🌙':'中文 é 🌙'}
    encoded=json.dumps(header,ensure_ascii=escaped).encode('utf-8');encoded+=b' '*((-len(encoded))%8)
    valid=struct.pack('<Q',len(encoded))+encoded+raw[8+size:];path.write_bytes(valid)
    assert load(valid)  # Also checks a valid escaped supplementary scalar pair.
    def forbidden(*args,**kwargs):pytest.fail('Structural admission reached tensor/model loading')
    monkeypatch.setattr(inputs,'load',forbidden)
    monkeypatch.setattr(inputs.GPT2LMHeadModel,'__init__',forbidden)
    receipt=inspect(bundle)
    assert receipt.compatibility=='checked_product_development_structure'
    assert next(file.data for file in receipt.files if file.name=='model.safetensors')==valid
    assert path.read_bytes()==valid
