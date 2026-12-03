import hashlib,json
from pathlib import Path
POLICY_ROOT=Path(__file__).resolve().parents[3]/'runtime'/'chat_tuning'
def canonical(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()
def policy():
    return json.loads((POLICY_ROOT/'policy.json').read_bytes())

def check_snapshot(base,weights=False):
    import os,stat
    expected={k:v for k,v in policy()['asset_files'].items() if weights or k!='model.safetensors'}
    present={p.name for p in base.iterdir()}
    if not set(expected)<=present or present-set(policy()['asset_files']):raise ValueError('snapshot inventory')
    for name,item in expected.items():
        fd=os.open(base/name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        with os.fdopen(fd,'rb') as f:
            before=os.fstat(f.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or before.st_size!=item['bytes']:raise ValueError('snapshot type or size')
            sha=hashlib.file_digest(f,'sha256').hexdigest()
            if file_identity(before)!=file_identity(os.fstat(f.fileno())) or sha!=item['sha256']:raise ValueError('snapshot identity')

def check_runtime():
    import importlib.metadata,sys
    frozen=policy()['runtime']
    observed={k:importlib.metadata.version(k) for k in frozen if k!='python'}
    observed['python']=f'{sys.version_info.major}.{sys.version_info.minor}'
    if observed!=frozen:raise ValueError('optional runtime version mismatch')

def file_identity(node):
    return (node.st_dev,node.st_ino,node.st_size,node.st_mtime_ns,node.st_ctime_ns,node.st_nlink)

def source_revision():
    return digest(json.loads((POLICY_ROOT/'source-hashes.json').read_bytes()))
