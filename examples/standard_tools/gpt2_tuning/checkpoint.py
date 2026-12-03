"""Bounded single-container named state, validated before exclusive publication.

Receipts bind exact saved bytes. No pickle or arbitrary object deserialisation.
These development bounds are not a process resource supervisor.
"""
from dataclasses import dataclass
import os
from pathlib import Path
import struct
import tempfile

import torch
from safetensors.torch import load, save

from .inputs import _decode, _digest, _json, _plain_ancestors, _read_regular
from .recipe import EXECUTION, open_recipe, validate_controls, validate_inputs, _cpu_float32

MAX_CHECKPOINT=16*1024*1024
MAX_HEADER=1024*1024
MAX_METADATA=65536


@dataclass(frozen=True)
class CheckpointReceipt:
    path: Path
    sha256: str
    length: int
    step: int


def _expected_manifest(base,preparation,seed,learning_rate,step):
    return {'base':base.digest,'preparation':preparation.digest,
            'runtime':list(map(list,base.runtime)), 'recipe':base.recipe_json,
            'execution':EXECUTION,'seed':seed,'learning_rate':float(learning_rate),
            'step':step,'samples_seen':step*4}


def _manifest(recipe):
    return _expected_manifest(recipe.base,recipe.preparation,recipe.seed,recipe.learning_rate,recipe.step)


def _adapter_shapes(config):
    # The frozen recipe targets each GPT-2 packed QKV projection only. This
    # schema needs no model/PEFT construction and cannot inherit saved shapes.
    shapes={}
    for layer in range(config.n_layer):
        prefix=f'base_model.model.transformer.h.{layer}.attn.c_attn.'
        shapes[prefix+'lora_A.default.weight']=(4,config.n_embd)
        shapes[prefix+'lora_B.default.weight']=(3*config.n_embd,4)
    return shapes


def _state(recipe):
    tensors={'adapter/'+n:p.detach().contiguous().clone() for n,p in recipe.parameters.items()}
    tensors['rng/cpu']=recipe.cpu_rng.clone()
    tensors['rng/sampler']=recipe.sampler.get_state().clone()
    for n,p in recipe.parameters.items():
        state=recipe.optimiser.state.get(p,{})
        if recipe.step==0 and state: raise ValueError('Step zero must have empty optimiser')
        if recipe.step>0 and set(state)!={'step','exp_avg','exp_avg_sq'}: raise ValueError('Incomplete named optimiser state')
        for key,value in state.items(): tensors['optim/'+n+'/'+key]=value.detach().contiguous().clone()
    return tensors


def _decode_container(data,base,preparation,seed,learning_rate,step):
    if len(data)<8 or len(data)>MAX_CHECKPOINT: raise ValueError('Invalid checkpoint size')
    size=struct.unpack('<Q',data[:8])[0]
    if not 1<=size<=MAX_HEADER or size>len(data)-8: raise ValueError('Invalid checkpoint header size')
    header=_decode(data[8:8+size])
    if not isinstance(header,dict): raise ValueError('Invalid checkpoint header')
    metadata=header.get('__metadata__')
    if not isinstance(metadata,dict) or set(metadata)!={'manifest'} or not isinstance(metadata['manifest'],str) or len(metadata['manifest'].encode())>MAX_METADATA:
        raise ValueError('Invalid bounded checkpoint metadata')
    manifest=_decode(metadata['manifest'])
    validate_controls(seed,learning_rate)
    if type(step)!=int or not 0<=step<=1000: raise ValueError('Invalid cursor')
    expected=_expected_manifest(base,preparation,seed,learning_rate,step)
    if _json(manifest)!=_json(expected): raise ValueError('Checkpoint identity or cursor differs')
    config=validate_inputs(base,preparation)
    shapes=_adapter_shapes(config)
    wanted={'adapter/'+n:(shape,'F32') for n,shape in shapes.items()}
    rng_shape=tuple(torch.Generator(device='cpu').get_state().shape)
    wanted.update({'rng/cpu':(rng_shape,'U8'),'rng/sampler':(rng_shape,'U8')})
    if step:
        for n,shape in shapes.items():
            wanted['optim/'+n+'/step']=((),'F32')
            for key in ('exp_avg','exp_avg_sq'): wanted['optim/'+n+'/'+key]=(shape,'F32')
    if set(header)-{'__metadata__'}!=set(wanted): raise ValueError('Missing or extra named tensors')
    for name,(shape,dtype) in wanted.items():
        record=header[name]
        if (not isinstance(record,dict) or set(record)!={'dtype','shape','data_offsets'}
            or record['dtype']!=dtype or record['shape']!=list(shape)):
            raise ValueError('Wrong tensor shape or dtype')
        offsets=record['data_offsets']; elements=1
        for dim in shape: elements*=dim
        if (not isinstance(offsets,list) or len(offsets)!=2 or any(type(i)!=int for i in offsets)
            or offsets[0]<0 or offsets[1]-offsets[0]!=elements*(4 if dtype=='F32' else 1)
            or offsets[1]>len(data)-8-size): raise ValueError('Invalid tensor offsets')
    try: tensors=load(data)
    except Exception as error: raise ValueError('Invalid safetensors checkpoint') from error
    for n,tensor in tensors.items():
        if not torch.isfinite(tensor).all(): raise ValueError('Non-finite saved tensor')
        if n.endswith('/step') and tensor.item()!=step: raise ValueError('Named optimiser cursor differs')
        if n.endswith('/exp_avg_sq') and (tensor<0).any(): raise ValueError('Negative second moment')
    try:
        torch.Generator(device='cpu').set_state(tensors['rng/cpu'])
        torch.Generator(device='cpu').set_state(tensors['rng/sampler'])
    except Exception as error: raise ValueError('Invalid saved RNG state') from error
    return tensors


@_cpu_float32()
def save_recipe(recipe,path):
    path=Path(path); ancestors=_plain_ancestors(path.parent)
    data=save(_state(recipe),metadata={'manifest':_json(_manifest(recipe))})
    _decode_container(data,recipe.base,recipe.preparation,recipe.seed,recipe.learning_rate,recipe.step)
    temporary=None
    try:
        fd,temporary=tempfile.mkstemp(prefix='.gpt2-',dir=path.parent)
        with os.fdopen(fd,'wb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        if _plain_ancestors(path.parent)!=ancestors: raise ValueError('Output ancestors changed')
        # Same-directory hard-link publication is atomic and refuses every existing
        # destination, including dangling links. Never replace an older checkpoint.
        os.link(temporary,path,follow_symlinks=False)
    finally:
        if temporary is not None: os.unlink(temporary)
    return CheckpointReceipt(path,_digest(data),len(data),recipe.step)


@_cpu_float32()
def restore_recipe(base,preparation,checkpoint):
    if not isinstance(checkpoint,CheckpointReceipt): raise ValueError('Exact checkpoint receipt required')
    path=Path(checkpoint.path); ancestors=_plain_ancestors(path.parent)
    data,stamp=_read_regular(path.parent,path.name,MAX_CHECKPOINT)
    if len(data)!=checkpoint.length or _digest(data)!=checkpoint.sha256: raise ValueError('Saved bytes changed')
    # Parse only bounded metadata first; expected named shapes derive exclusively
    # from admitted base, not attacker-declared checkpoint dimensions.
    if len(data)<8: raise ValueError('Truncated checkpoint')
    size=struct.unpack('<Q',data[:8])[0]
    if not 1<=size<=MAX_HEADER or size>len(data)-8: raise ValueError('Invalid checkpoint header')
    header=_decode(data[8:8+size])
    try:
        raw=header['__metadata__']['manifest']
        if not isinstance(raw,str) or len(raw.encode())>MAX_METADATA: raise ValueError('Metadata bound')
        manifest=_decode(raw)
        step=manifest['step']
        if type(step)!=int or not 0<=step<=1000 or step!=checkpoint.step: raise ValueError('Invalid cursor')
        tensors=_decode_container(data,base,preparation,manifest['seed'],manifest['learning_rate'],step)
    except (KeyError,TypeError,AttributeError) as error:
        raise ValueError('Malformed checkpoint metadata') from error
    # Only a fully validated checkpoint may allocate the GPT-2/PEFT model.
    recipe=open_recipe(base,preparation,manifest['seed'],manifest['learning_rate'])
    recipe.step=step
    with torch.no_grad():
        for name,p in recipe.parameters.items():
            p.copy_(tensors['adapter/'+name])
            if step:
                recipe.optimiser.state[p]={key:tensors['optim/'+name+'/'+key].clone() for key in ('step','exp_avg','exp_avg_sq')}
    recipe.cpu_rng=tensors['rng/cpu'].clone(); recipe.sampler.set_state(tensors['rng/sampler'])
    if _plain_ancestors(path.parent)!=ancestors: raise ValueError('Checkpoint ancestors changed')
    # Snapshot bytes are immutable; the final entry check prevents successful
    # restoration from a file replaced after its bounded read.
    from .inputs import _stamp
    if _stamp(path.lstat())!=stamp: raise ValueError('Checkpoint changed before restore')
    return recipe
