"""One bounded safetensors authority, with named optimiser and RNG state.

Native RNG and named-moment validation derives from the accepted pilot.
Read and validate the original header before materialising tensors.
"""
import hashlib
import json
import os
import stat
import struct
import torch
from safetensors.torch import load, save as serialise
from .common import canonical,file_identity,source_revision
MAX_STATE_BYTES=16*2**20
FIELDS=('step','exp_avg','exp_avg_sq')

def pairs(items):
    result={}
    for k,v in items:
        if k in result:raise ValueError('duplicate checkpoint key')
        result[k]=v
    return result

def validate_rng(device,state):
    generator=torch.Generator(device=device)
    try:generator.set_state(state)
    except RuntimeError as error:raise ValueError('invalid random state') from error
    if not torch.equal(generator.get_state(),state):raise ValueError('invalid random state round trip')
    if device=='mps':
        marker,*_,lo,hi,seed,_=struct.unpack('<7I2Q',bytes(state.tolist()))
        if marker!=1 or seed!=((hi<<32)|lo):raise ValueError('invalid MPS seed keys')

def save(path,step,named,optimizer,identity,evidence=None):
    if type(step)!=int or not 0<=step<=12:raise ValueError('invalid step')
    tensors={'rng.cpu':torch.get_rng_state().clone()}
    if identity['device']=='mps':tensors['rng.mps']=torch.mps.get_rng_state().cpu().clone()
    for name,p in named.items():
        tensors['adapter.'+name]=p.detach().cpu().contiguous()
        if step:
            for field in FIELDS:tensors[f'adam.{field}.{name}']=optimizer.state[p][field].detach().cpu().contiguous()
        elif optimizer.state.get(p):raise ValueError('step zero must have empty optimiser')
    if any(not v.isfinite().all().item() for v in tensors.values()):raise ValueError("nonfinite checkpoint tensor")
    manifest=dict(version=1,worker_revision=source_revision(),step=step,next_cursor=step,identity=identity,
                  named_shapes={name:list(p.shape) for name,p in named.items()},evidence=evidence)
    data=serialise(tensors,metadata={'manifest':canonical(manifest).decode()})
    if len(data)>MAX_STATE_BYTES:raise ValueError('checkpoint exceeds bound')
    # O_EXCL refuses overwriting a complete artifact; the caller owns this directory.
    temp=path.with_name('.'+path.name+'.writing')
    try:
        with temp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        # link is an exclusive atomic publication; unlink leaves one file name.
        os.link(temp,path);temp.unlink()
    finally:
        temp.unlink(missing_ok=True)
    return dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data),manifest=manifest)

def read_checked(path,step,named,identity,expected_digest=None):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
    with os.fdopen(fd,'rb') as f:
        before=os.fstat(f.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or not 8<before.st_size<=MAX_STATE_BYTES:
            raise ValueError('checkpoint type or size')
        raw=f.read(MAX_STATE_BYTES+1)
        if file_identity(before)!=file_identity(os.fstat(f.fileno())):raise ValueError('checkpoint changed during read')
    sha=hashlib.sha256(raw).hexdigest()
    if expected_digest is not None and sha!=expected_digest:raise ValueError('checkpoint digest mismatch')
    size=int.from_bytes(raw[:8],'little')
    if not 0<size<=262144 or size+8>=len(raw):raise ValueError('checkpoint header bound')
    header=json.loads(raw[8:8+size],object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
    metadata=header.pop('__metadata__',None)
    if not isinstance(metadata,dict) or set(metadata)!={'manifest'}:raise ValueError('strict manifest metadata required')
    manifest=json.loads(metadata['manifest'],object_pairs_hook=pairs)
    if (set(manifest)!={'version','worker_revision','step','next_cursor','identity','named_shapes','evidence'}
        or manifest['worker_revision']!=source_revision()
        or type(manifest['version'])!=int or manifest['version']!=1
        or type(manifest['step'])!=int or manifest['step']!=step
        or type(manifest['next_cursor'])!=int or manifest['next_cursor']!=step
        or manifest['identity']!=identity
        or manifest['named_shapes']!={name:list(p.shape) for name,p in named.items()}):
        raise ValueError('checkpoint step, cursor or identity mismatch')
    rng={'rng.cpu':torch.get_rng_state()}
    if identity['device']=='mps':rng['rng.mps']=torch.mps.get_rng_state()
    specs={k:('U8',list(v.shape)) for k,v in rng.items()}
    for name,p in named.items():
        specs['adapter.'+name]=('F32',list(p.shape))
        if step:
            specs.update({f'adam.{field}.{name}':('F32',[] if field=='step' else list(p.shape)) for field in FIELDS})
    if set(header)!=set(specs):raise ValueError('checkpoint tensor inventory')
    for k,(dtype,shape) in specs.items():
        h=header[k]
        if set(h)!={'dtype','shape','data_offsets'} or h['dtype']!=dtype or h['shape']!=shape:
            raise ValueError('checkpoint tensor header shape or dtype')
    tensors=load(raw) # Safetensors validates offsets/overlap against the bounded original bytes.
    for k,old in rng.items():
        validate_rng(k.split('.')[1],tensors[k])
    for name,p in named.items():
        keys=['adapter.'+name]+([f'adam.{f}.{name}' for f in FIELDS] if step else [])
        if any(not tensors[k].isfinite().all().item() for k in keys):raise ValueError('nonfinite tensor')
        if step and (tensors[f'adam.step.{name}'].item()!=step or (tensors[f'adam.exp_avg_sq.{name}']<0).any().item()):
            raise ValueError('invalid optimiser counter or moment')
    return tensors,manifest,sha,rng

def restore(path,step,named,optimizer,identity,expected_digest=None):
    tensors,manifest,sha,rng=read_checked(path,step,named,identity,expected_digest)
    prepared={p:(tensors['adapter.'+n].to(p.device),{f:tensors[f'adam.{f}.{n}'].to('cpu' if f=='step' else p.device) for f in FIELDS} if step else {}) for n,p in named.items()}
    try:
        torch.set_rng_state(tensors['rng.cpu'])
        if identity['device']=='mps':torch.mps.set_rng_state(tensors['rng.mps'])
    except RuntimeError as error:
        torch.set_rng_state(rng['rng.cpu'])
        if identity['device']=='mps':torch.mps.set_rng_state(rng['rng.mps'])
        raise ValueError('random state restore failed') from error
    with torch.no_grad():
        for p,(weight,moments) in prepared.items():p.copy_(weight);optimizer.state[p]=moments
    return dict(sha256=sha,manifest=manifest)
