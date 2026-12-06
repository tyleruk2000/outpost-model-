"""Immutable local input evidence for the CPU GPT-2 adapter proof.

These conservative development limits bound parsing and tensor allocation, not
process RSS or product eligibility. Full-size GPT-2 resource proof is outstanding.
No loader executes source code or resolves a remote identifier.
"""
from dataclasses import dataclass, asdict, field
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import struct
import sys

import torch
from safetensors.torch import load
from tokenizers import Tokenizer
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
from train import tokeniser_identity

MAX_WEIGHTS = 64 * 1024 * 1024
MAX_PARAMETERS = 16_000_000
MAX_HEADER = 1024 * 1024
MAX_TEXT_BYTES = 1024 * 1024
MAX_TOTAL_TEXT_BYTES = 8 * 1024 * 1024
MAX_DOCUMENTS = 256
MAX_TOKENS = 262_144
LIMITS = {
    'config.json': 65536, 'model.safetensors': MAX_WEIGHTS,
    'tokenizer.json': 8 * 1024 * 1024, 'tokenizer_config.json': 65536,
    'special_tokens_map.json': 65536, 'generation_config.json': 65536,
    'vocab.json': 8 * 1024 * 1024, 'merges.txt': 4 * 1024 * 1024,
    'split.json': 1024 * 1024, 'metrics.json': 1024 * 1024,
}
REQUIRED = {'config.json','model.safetensors','tokenizer.json','tokenizer_config.json'}
# Explicitly freeze future Task 2 inputs; they are not yet an executed recipe.
RECIPE_JSON = json.dumps({
    'version':'gpt2-prose-cpu-v2', 'device':'cpu', 'dtype':'float32',
    'rank':4, 'alpha':8, 'target_modules':['c_attn'], 'fan_in_fan_out':True,
    'bias':'none', 'lora_dropout':0.0, 'model_dropout':'preserve_checked_config',
    'block_size_max':64, 'batch_size':4, 'split_seed':42,
    'seed_default':42, 'seed_min':0, 'seed_max':2147483647,
    'learning_rate_default':0.005, 'learning_rate_min':1e-6, 'learning_rate_max':0.01,
    'steps_min':1, 'steps_max':1000, 'optimiser':'AdamW',
    'betas':[0.9,0.999], 'eps':1e-8, 'weight_decay':0.01,
    'amsgrad':False, 'foreach':False, 'fused':False, 'maximize':False,
    'capturable':False, 'differentiable':False, 'cpu_threads':1,
    'gradient_clip_norm':1.0, 'learning_rate_schedule':'constant',
}, sort_keys=True, separators=(',',':'))


def _json(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _decode(data):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result: raise ValueError('Duplicate JSON key')
            result[key]=value
        return result
    try:
        return json.loads(data,object_pairs_hook=pairs,parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Non-finite JSON')))
    except (UnicodeError, RecursionError, TypeError) as error:
        raise ValueError('Invalid bounded JSON') from error


def _stamp(info):
    return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)


def _plain_ancestors(directory):
    ancestors=[]
    for path in (directory.absolute(), *directory.absolute().parents):
        info=path.lstat()
        if not stat.S_ISDIR(info.st_mode): raise ValueError('Directory links are unsupported')
        ancestors.append((str(path),info.st_dev,info.st_ino))
    return tuple(ancestors)


def _read_regular(directory, name, limit):
    path=directory/name
    before=path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or before.st_size>limit:
        raise ValueError('Expected bounded plain single-link file')
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as stream:
        opened=os.fstat(stream.fileno())
        if _stamp(opened)!=_stamp(before): raise ValueError('Source changed while opening')
        data=stream.read(limit+1)
        after=os.fstat(stream.fileno())
    if len(data)>limit or _stamp(after)!=_stamp(before) or _stamp(path.lstat())!=_stamp(before):
        raise ValueError('Source changed while reading')
    return data,_stamp(before)


@dataclass(frozen=True)
class CheckedFile:
    name: str
    length: int
    sha256: str
    data: bytes = field(repr=False)


@dataclass(frozen=True)
class TensorRecord:
    name: str
    shape: tuple[int,...]
    dtype: str
    elements: int


@dataclass(frozen=True)
class BaseReceipt:
    digest: str
    files: tuple[CheckedFile,...]
    config_json: str
    tokeniser_sha256: str
    tokeniser_provenance: str
    architecture: str
    parameters: tuple[TensorRecord,...]
    parameter_count: int
    runtime: tuple[tuple[str,str],...]
    eos_id: int
    pad_id: int
    block_size: int
    recipe_json: str = RECIPE_JSON
    compatibility: str = 'checked_local_gpt2_structure'
    hardware_readiness: str = 'unmeasured'
    refusal: str | None = None


def _file(base,name):
    return next(f.data for f in base.files if f.name==name)


# Only these configuration fields have a defined meaning in this initial recipe.
# Do not let arbitrary PretrainedConfig kwargs mutate structural attributes.
CONFIG_KEYS = frozenset({
    'activation_function', 'architectures', 'attn_pdrop', 'bos_token_id',
    'dtype', 'torch_dtype', 'embd_pdrop', 'eos_token_id', 'initializer_range',
    'layer_norm_epsilon', 'model_type', 'n_embd', 'n_head', 'n_inner', 'n_layer',
    'n_positions', 'pad_token_id', 'reorder_and_upcast_attn', 'resid_pdrop',
    'scale_attn_by_inverse_layer_idx', 'scale_attn_weights',
    'standard_tools_tokeniser_sha256', 'summary_activation',
    'summary_first_dropout', 'summary_proj_to_labels', 'summary_type',
    'summary_use_proj', 'transformers_version', 'use_cache', 'vocab_size',
    'tie_word_embeddings', 'add_cross_attention',
})
DIMENSION_ALIASES = {
    'num_hidden_layers': 'n_layer', 'hidden_size': 'n_embd',
    'max_position_embeddings': 'n_positions', 'num_attention_heads': 'n_head',
}
DIMENSION_LIMITS = (
    ('vocab_size', 2, 65536), ('n_positions', 2, 2048),
    ('n_embd', 1, 1024), ('n_layer', 1, 12), ('n_head', 1, 32),
)


def _dimensions(values):
    for key, low, high in DIMENSION_LIMITS:
        value = values.get(key)
        if type(value) != int or not low <= value <= high:
            raise ValueError('Excessive or missing architecture dimensions')
    if values['n_embd'] % values['n_head']:
        raise ValueError('Inconsistent attention dimensions')
    inner = values.get('n_inner')
    if inner is not None and (type(inner) != int or not 1 <= inner <= 4096):
        raise ValueError('Excessive feed-forward width')


def _checked_config(raw):
    if not isinstance(raw, dict):
        raise ValueError('Unsupported config: expected GPT-2 object')
    normalised = dict(raw)
    for alias, canonical in DIMENSION_ALIASES.items():
        if alias in normalised:
            value = normalised.pop(alias)
            if canonical in normalised and (type(value) != type(normalised[canonical]) or value != normalised[canonical]):
                raise ValueError(f'Contradictory config alias {alias} and {canonical}')
            normalised[canonical] = value
    unknown = set(normalised) - CONFIG_KEYS
    if unknown:
        raise ValueError(f'Unsupported config keys: {", ".join(sorted(unknown))}')
    if (normalised.get('model_type') != 'gpt2'
        or normalised.get('add_cross_attention', False) is not False
        or normalised.get('tie_word_embeddings', True) is not True):
        raise ValueError('Only standard tied unquantised GPT-2 admitted')
    _dimensions(normalised)
    if normalised.get('activation_function', 'gelu_new') not in {'gelu_new', 'gelu', 'relu', 'silu'}:
        raise ValueError('Unsupported activation')
    for key in ('attn_pdrop', 'embd_pdrop', 'resid_pdrop'):
        value = normalised.get(key, 0.1)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
            raise ValueError('Invalid dropout')
    config = GPT2Config.from_dict(normalised)
    # Validate the object actually consumed by GPT2LMHeadModel, not just its input.
    effective = {key: getattr(config, key) for key, _, _ in DIMENSION_LIMITS}
    effective['n_inner'] = config.n_inner
    _dimensions(effective)
    if config.add_cross_attention or not config.tie_word_embeddings:
        raise ValueError('Unsupported effective GPT-2 structure')
    return config


def _checked_tokeniser_graph(data):
    """Admit only a non-expanding byte-level BPE graph, before Rust construction.

    No normalisation or postprocessing, no padding/truncation, and no subword
    prefixes/suffixes or unknown/byte-fallback expansion. ByteLevel adds at most
    one prefix byte; BPE only joins existing byte pieces. Thus encoded length is
    at most UTF-8 source bytes + one, bounded before any encode call. Added
    specials are restricted to the multi-byte end-of-text/pad literals: their
    compression accounts for any extra prefix at the resulting text segments.
    """
    from tokenizers.pre_tokenizers import ByteLevel

    def unsupported():
        raise ValueError('Unsupported tokeniser graph: use original byte-level GPT-2 BPE with no normaliser, postprocessor, padding or truncation; no text was encoded')

    graph = _decode(data)
    if not isinstance(graph, dict) or set(graph) != {
        'version', 'truncation', 'padding', 'added_tokens', 'normalizer',
        'pre_tokenizer', 'post_processor', 'decoder', 'model',
    }:
        unsupported()
    if graph['version'] != '1.0' or any(graph[key] is not None for key in ('normalizer', 'post_processor', 'padding', 'truncation')):
        unsupported()
    for key in ('pre_tokenizer', 'decoder'):
        node = graph[key]
        if (not isinstance(node, dict) or set(node) != {'type', 'add_prefix_space', 'trim_offsets', 'use_regex'}
            or node['type'] != 'ByteLevel'
            or any(type(node[flag]) != bool for flag in ('add_prefix_space', 'trim_offsets', 'use_regex'))):
            unsupported()
    model = graph['model']
    if not isinstance(model, dict) or set(model) != {
        'type', 'dropout', 'unk_token', 'continuing_subword_prefix',
        'end_of_word_suffix', 'fuse_unk', 'byte_fallback', 'ignore_merges', 'vocab', 'merges',
    }:
        unsupported()
    if (model['type'] != 'BPE'
        or any(model[key] is not None for key in ('dropout', 'unk_token', 'continuing_subword_prefix', 'end_of_word_suffix'))
        or any(model[key] is not False for key in ('fuse_unk', 'byte_fallback', 'ignore_merges'))):
        unsupported()
    vocab = model['vocab']
    if (not isinstance(vocab, dict) or not 256 <= len(vocab) <= 65536
        or any(not isinstance(piece, str) or not piece or len(piece.encode('utf-8')) > 1024 or type(index) != int for piece, index in vocab.items())
        or set(vocab.values()) != set(range(len(vocab)))
        or not set(ByteLevel.alphabet()).issubset(vocab)):
        unsupported()
    merges = model['merges']
    if not isinstance(merges, list) or len(merges) > 65536:
        unsupported()
    for merge in merges:
        pair = merge.split(' ') if isinstance(merge, str) else merge
        if (not isinstance(pair, list) or len(pair) != 2
            or any(not isinstance(piece, str) or piece not in vocab for piece in pair)
            or ''.join(pair) not in vocab):
            unsupported()
    added = graph['added_tokens']
    if not isinstance(added, list) or len(added) > 256:
        unsupported()
    for token in added:
        if (not isinstance(token, dict) or set(token) != {'id', 'content', 'single_word', 'lstrip', 'rstrip', 'normalized', 'special'}
            or not isinstance(token['content'], str) or token['content'] not in {'<|endoftext|>', '<|pad|>'} or token['content'] not in vocab
            or type(token['id']) != int or vocab[token['content']] != token['id']
            or token['special'] is not True
            or any(token[key] is not False for key in ('single_word', 'lstrip', 'rstrip', 'normalized'))):
            unsupported()


def _tokeniser(files):
    content={f.name:f.data for f in files}
    _checked_tokeniser_graph(content['tokenizer.json'])
    config=_decode(content['tokenizer_config.json'])
    if config.get('auto_map') or config.get('tokenizer_class') not in {None,'PreTrainedTokenizerFast','GPT2Tokenizer','GPT2TokenizerFast'}:
        raise ValueError('Unsupported tokeniser class')
    kwargs={}
    for key in ('bos_token','eos_token','unk_token','pad_token'):
        token=config.get(key)
        if isinstance(token,dict): token=token.get('content')
        if token is not None and (not isinstance(token,str) or token not in {'<|endoftext|>', '<|pad|>'}):
            raise ValueError('Unsupported tokeniser special token: only original end-of-text and optional pad supported')
        kwargs[key]=token
    try:
        backend=Tokenizer.from_str(content['tokenizer.json'].decode('utf-8'))
        original=backend.get_vocab()
        tok=PreTrainedTokenizerFast(tokenizer_object=backend,**kwargs)
        if tok.get_vocab()!=original: raise ValueError('Special tokens would extend dictionary')
        return tok
    except Exception as error:
        raise ValueError('Invalid original fast tokeniser') from error


def open_tokeniser(base: BaseReceipt):
    """Open the owned, checked bytes; never reopen the original mutable path."""
    tok=_tokeniser(base.files)
    if tokeniser_identity(tok)!=base.tokeniser_sha256: raise ValueError('Tokeniser identity changed')
    return tok


def _inventory(config, weights):
    if len(weights)<8: raise ValueError('Truncated weights')
    length=struct.unpack('<Q',weights[:8])[0]
    if length>MAX_HEADER or length>len(weights)-8: raise ValueError('Excessive weights header')
    header=_decode(weights[8:8+length])
    if not isinstance(header,dict): raise ValueError('Invalid weights header')
    inventory=[]; count=0
    for name,record in header.items():
        if name=='__metadata__': continue
        if not isinstance(record,dict) or record.get('dtype')!='F32': raise ValueError('Only float32 weights admitted')
        shape=record.get('shape')
        if not isinstance(shape,list) or len(shape)>2 or any(type(x)!=int or x<=0 or x>65536 for x in shape):
            raise ValueError('Excessive tensor shape')
        elements=math.prod(shape); count+=elements
        if count>MAX_PARAMETERS: raise ValueError('Excessive parameter allocation')
        offsets=record.get('data_offsets')
        if (not isinstance(offsets,list) or len(offsets)!=2 or any(type(x)!=int for x in offsets)
            or offsets[0]<0 or offsets[1]-offsets[0]!=elements*4 or offsets[1]>len(weights)-8-length):
            raise ValueError('Invalid tensor offsets')
        inventory.append(TensorRecord(name,tuple(shape),'F32',elements))
    # Meta tensors establish exact architecture keys/shapes without allocating weights.
    with torch.device('meta'):
        expected=GPT2LMHeadModel(config).state_dict()
    actual={r.name:r.shape for r in inventory}
    wanted={name:tuple(t.shape) for name,t in expected.items() if name!='lm_head.weight'}
    if actual != wanted: raise ValueError('Missing, extra or mismatched base tensors')
    try: tensors=load(weights)
    except Exception as error: raise ValueError('Invalid safetensors container') from error
    if any(not torch.isfinite(t).all().item() for t in tensors.values()): raise ValueError('Non-finite weights')
    return tuple(sorted(inventory,key=lambda r:r.name)),count


def inspect_base(directory: Path) -> BaseReceipt:
    """Check one bounded local bundle and retain an immutable byte snapshot."""
    directory=Path(directory)
    ancestors=_plain_ancestors(directory)
    root=directory.lstat()
    if not stat.S_ISDIR(root.st_mode): raise ValueError('Expected plain directory')
    names=sorted(p.name for p in directory.iterdir())
    if not REQUIRED.issubset(names) or set(names)-LIMITS.keys(): raise ValueError('Unsupported or incomplete bundle files')
    checked=[]; stamps={}
    for name in names:
        data,stamps[name]=_read_regular(directory,name,LIMITS[name])
        checked.append(CheckedFile(name,len(data),_digest(data),data))
    content={f.name:f.data for f in checked}
    raw=_decode(content['config.json'])
    config=_checked_config(raw)
    inventory,count=_inventory(config,content['model.safetensors'])
    tok=_tokeniser(checked)
    vocab=tok.get_vocab()
    if len(vocab)!=config.vocab_size or set(vocab.values())!=set(range(config.vocab_size)) or tok.eos_token_id is None:
        raise ValueError('Inconsistent dictionary')
    for key in ('bos_token_id','eos_token_id','pad_token_id'):
        if raw.get(key) is not None and raw[key]!=getattr(tok,key): raise ValueError('Inconsistent special IDs')
    identity=tokeniser_identity(tok)
    recorded=raw.get('standard_tools_tokeniser_sha256')
    if recorded is not None and recorded!=identity: raise ValueError('Original dictionary identity mismatch')
    runtime=(('python',sys.version.split()[0]),)+tuple((name,importlib.metadata.version(name)) for name in ('torch','transformers','tokenizers','peft','safetensors'))
    manifest={'files':[(f.name,f.length,f.sha256) for f in checked], 'runtime':runtime,'recipe':RECIPE_JSON}
    result=BaseReceipt(_digest(_json(manifest).encode()),tuple(checked),_json(raw),identity,
        'matches_recorded_identity' if recorded else 'original_pairing_unknown', 'GPT2LMHeadModel',inventory,count,runtime,
        tok.eos_token_id,tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,min(64,config.n_positions))
    if _stamp(directory.lstat())!=_stamp(root) or names!=sorted(p.name for p in directory.iterdir()): raise ValueError('Source directory changed')
    for name,stamp in stamps.items():
        if _stamp((directory/name).lstat())!=stamp: raise ValueError('Source changed before receipt')
    if _plain_ancestors(directory)!=ancestors: raise ValueError('Source ancestors changed')
    return result


@dataclass(frozen=True)
class Document:
    path: str
    text: str = field(repr=False)
    sha256: str
    source_sha256: str
    source_length: int


@dataclass(frozen=True)
class Exclusion:
    path: str
    reason: str


@dataclass(frozen=True)
class Window:
    split: str
    document_sha256: str
    start: int
    stop: int
    ids: tuple[int,...]
    labels: tuple[int,...]
    targets: int


@dataclass(frozen=True)
class Preparation:
    digest: str
    base_digest: str
    train: tuple[Document,...]
    validation: tuple[Document,...]
    windows: tuple[Window,...]
    excluded: tuple[Exclusion,...]
    train_targets: int
    validation_targets: int
    base_training_scope: str
    split_seed: int = 42


def prepare_texts(directory: Path, base: BaseReceipt) -> Preparation:
    """Deduplicate stripped text, split whole documents, then encode original IDs.

    Window labels are unshifted. A batch consumer right-pads using attention-based
    -100 masking, then GPT-2 shifts exactly once. Every real EOS is scored.
    """
    directory=Path(directory)
    ancestors=_plain_ancestors(directory)
    root=directory.lstat()
    if not stat.S_ISDIR(root.st_mode): raise ValueError('Expected plain text directory')
    documents=[]; excluded=[]; seen=set(); stamps={}; total=0; visited=0; dirs={}
    # Walk without following links, with bounded entries, including ignored files.
    for parent,subdirs,files in os.walk(directory,followlinks=False):
        parent=Path(parent); dirs[parent]=_stamp(parent.lstat())
        for name in sorted(subdirs+files):
            path=parent/name; visited+=1
            if visited>1024: raise ValueError('Too many source entries')
            if path.is_symlink(): raise ValueError('Text source links are unsupported')
            if path.is_dir(): continue
            if path.suffix.lower() not in {'.txt','.md'}: continue
            if len(stamps)>=MAX_DOCUMENTS: raise ValueError('Too many text files')
            relative=path.relative_to(directory).as_posix()
            data,stamp=_read_regular(directory,relative,MAX_TEXT_BYTES); stamps[relative]=stamp
            total+=len(data)
            if total>MAX_TOTAL_TEXT_BYTES: raise ValueError('Excessive text bytes')
            text=data.decode('utf-8').strip(); digest=_digest(text.encode())
            documents.append(Document(relative,text,digest,_digest(data),len(data)))
    unique=[]
    for doc in sorted(documents,key=lambda d:d.path):
        reason='empty' if not doc.text else 'duplicate' if doc.sha256 in seen else None
        if reason: excluded.append(Exclusion(doc.path,reason))
        else: seen.add(doc.sha256); unique.append(doc)
    if len(unique)<2: raise ValueError('Need two distinct non-empty documents')
    random.Random(42).shuffle(unique); held=max(1,len(unique)//5)
    validation=tuple(unique[:held]); train=tuple(unique[held:])
    scope='unknown'; provenance=next((f.data for f in base.files if f.name=='split.json'),None)
    if provenance is not None:
        records=_decode(provenance)
        entries=records.get('train',[]) if isinstance(records,dict) else []
        hashes={r.get('sha256') for r in entries if isinstance(r,dict) and isinstance(r.get('sha256'),str) and re.fullmatch('[0-9a-f]{64}',r['sha256'])} if isinstance(entries,list) else set()
        if hashes & {d.sha256 for d in validation}: raise ValueError('Exact recorded base training overlap')
        if hashes: scope='no_exact_overlap_with_available_records; base_training_unknown'
    # Canonical byte-level BPE cannot emit more than one ID per source byte,
    # plus at most one prefix byte and the explicit EOS. Check the whole corpus
    # before opening/encoding any document, so the post-encode cap is defensive.
    if sum(len(doc.text.encode('utf-8')) + 2 for doc in train + validation) > MAX_TOKENS:
        raise ValueError('Text exceeds conservative pre-encoding byte budget; choose less text')
    tok=open_tokeniser(base); rows=[]; token_count=0
    for split,docs in [('train',train),('validation',validation)]:
        for doc in docs:
            ids=tok.encode(doc.text,add_special_tokens=False,verbose=False)
            if not ids: raise ValueError('Document too short for a scored target')
            token_count+=len(ids)+1
            if token_count>MAX_TOKENS: raise ValueError('Excessive encoded token count')
            if any(type(i)!=int or i<0 or i>=len(tok) for i in ids): raise ValueError('Invalid encoded IDs')
            ids.append(base.eos_id)
            for start in range(0,len(ids)-1,base.block_size-1):
                row=tuple(ids[start:start+base.block_size])
                rows.append(Window(split,doc.sha256,start,start+len(row),row,row,len(row)-1))
    train_targets=sum(w.targets for w in rows if w.split=='train')
    validation_targets=sum(w.targets for w in rows if w.split=='validation')
    manifest={'base':base.digest,'documents':[asdict(d) for d in train+validation], 'exclusions':[asdict(e) for e in excluded],
              'windows':[asdict(w) for w in rows],'scope':scope,'split_seed':42}
    for path,stamp in dirs.items():
        if _stamp(path.lstat())!=stamp: raise ValueError('Text directory changed')
    for name,stamp in stamps.items():
        if _stamp((directory/name).lstat())!=stamp: raise ValueError('Text source changed')
    if _stamp(directory.lstat())!=_stamp(root): raise ValueError('Text root changed')
    if _plain_ancestors(directory)!=ancestors: raise ValueError('Text ancestors changed')
    return Preparation(_digest(_json(manifest).encode()),base.digest,train,validation,tuple(rows),tuple(excluded),train_targets,validation_targets,scope)
