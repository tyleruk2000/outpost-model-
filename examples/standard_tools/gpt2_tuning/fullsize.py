"""Explicit exact-authored-fixture admission, only inside the guarded proof.

Never changes default inputs.py limits and does not establish product readiness.
"""
import json
from pathlib import Path
import struct
import numpy as np
from . import inputs
from .probe import validate_fullsize_header,FULL_TENSOR_BYTES,FULL_PARAMETER_COUNT

POLICY='gpt2-authored-v3-supervised-proof-v1'


def inspect_proof_base(directory,*,policy,fixture_manifest):
    if policy!=POLICY:raise ValueError('explicit authored proof policy required')
    directory=Path(directory);ancestors=inputs._plain_ancestors(directory);before=inputs._stamp(directory.lstat())
    expected={f['name']:f for f in fixture_manifest['files']}
    if set(p.name for p in directory.iterdir())!=set(expected):raise ValueError('authored fixture inventory differs')
    files=[];stamps={}
    for name,record in sorted(expected.items()):
        data,stamps[name]=inputs._read_regular(directory,name,record['bytes'])
        if len(data)!=record['bytes'] or inputs._digest(data)!=record['sha256']:raise ValueError('exact authored fixture bytes differ')
        files.append(inputs.CheckedFile(name,len(data),record['sha256'],data))
    content={f.name:f.data for f in files};raw=inputs._decode(content['config.json']);config=inputs._checked_config(raw)
    if any(getattr(config,k)!=v for k,v in fixture_manifest['config'].items()):raise ValueError('exact architecture differs')
    weights=content['model.safetensors'];size=struct.unpack('<Q',weights[:8])[0]
    if size>65536:raise ValueError('full-size header bound')
    header=validate_fullsize_header(weights[8:8+size],len(weights)-8-size)
    view=memoryview(weights)[8+size:]
    for start in range(0,len(view),1024*1024):
        if not np.isfinite(np.frombuffer(view[start:start+1024*1024],dtype='<f4')).all():raise ValueError('nonfinite authored tensor')
    inventory=tuple(inputs.TensorRecord(n,tuple(r['shape']),'F32',int(np.prod(r['shape']))) for n,r in sorted(header.items()))
    tok=inputs._tokeniser(files);identity=inputs.tokeniser_identity(tok)
    if len(tok)!=50257 or tok.eos_token_id!=50256 or raw['standard_tools_tokeniser_sha256']!=identity:raise ValueError('authored dictionary differs')
    from .recipe import runtime
    versions=runtime();manifest={'files':[(f.name,f.length,f.sha256) for f in files],'runtime':versions,'recipe':inputs.RECIPE_JSON}
    result=inputs.BaseReceipt(inputs._digest(inputs._json(manifest).encode()),tuple(files),inputs._json(raw),identity,
        'locally_authored_original_dictionary','GPT2LMHeadModel',inventory,FULL_PARAMETER_COUNT,versions,50256,50256,64,
        compatibility='exact_authored_fullsize_proof_only',hardware_readiness='unavailable_pending_review')
    if inputs._stamp(directory.lstat())!=before or inputs._plain_ancestors(directory)!=ancestors:raise ValueError('authored source directory changed')
    for name,stamp in stamps.items():
        if inputs._stamp((directory/name).lstat())!=stamp:raise ValueError('authored source changed')
    return result
