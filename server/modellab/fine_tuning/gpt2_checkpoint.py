"""Dependency-light named checkpoint schema and checked descriptor access.

No tensor library or optional interpreter is imported. Native restore separately
validates numerical values and RNG semantics before continuation can rewind.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct

from .gpt2_assets import HeldDirectory, digest, read_metadata, stamp, strict_json

RECIPE_JSON = '{"alpha":8,"amsgrad":false,"batch_size":4,"betas":[0.9,0.999],"bias":"none","block_size_max":64,"capturable":false,"cpu_threads":1,"device":"cpu","differentiable":false,"dtype":"float32","eps":1e-08,"fan_in_fan_out":true,"foreach":false,"fused":false,"gradient_clip_norm":1.0,"learning_rate_default":0.005,"learning_rate_max":0.01,"learning_rate_min":1e-06,"learning_rate_schedule":"constant","lora_dropout":0.0,"maximize":false,"model_dropout":"preserve_checked_config","optimiser":"AdamW","rank":4,"seed_default":42,"seed_max":2147483647,"seed_min":0,"split_seed":42,"steps_max":1000,"steps_min":1,"target_modules":["c_attn"],"version":"gpt2-prose-cpu-v2","weight_decay":0.01}'

MAX_CHECKPOINT = 16 * 1024 * 1024
MAX_HEADER = 1024 * 1024
RNG_BYTES = 5056  # Exact reviewed CPU runtime; never infer this from saved shapes.
IDENTITY_FIELDS = ('run_id','lineage_revision','asset_id','asset_revision','base_digest','preparation_revision',
                   'product_preparation_revision','goal','seed','learning_rate','runtime_revision','source_revision',
                   'guard_revision','policy_revision')
EXECUTION = {'version':'gpt2-checkpoint-v1','sampler':'torch-randint-with-replacement-v1',
             'attention':'eager','loss':'target-weighted-next-token-v1'}


def installed_policy():
    root = Path(__file__).resolve().parents[3] / 'runtime/gpt2_product'
    with HeldDirectory(root) as folder:
        raw = read_metadata(folder, 'policy.json', 65536)
    return strict_json(raw), hashlib.sha256(raw).hexdigest()


def frozen_runtime():
    values = installed_policy()[0]['runtime']
    return [[name, values[name]] for name in ('python','torch','transformers','tokenizers','peft','safetensors')]


def validate_identity(identity):
    if not isinstance(identity, dict) or set(identity) != set(IDENTITY_FIELDS):
        raise ValueError('Checkpoint identity fields differ')
    if not isinstance(identity['run_id'], str) or not re.fullmatch('[0-9a-f]{12}', identity['run_id']):
        raise ValueError('Invalid run identity')
    if not isinstance(identity['asset_id'], str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,127}', identity['asset_id']):
        raise ValueError('Invalid asset identity')
    for name in IDENTITY_FIELDS:
        if name.endswith(('revision','digest')) and (not isinstance(identity[name], str) or not re.fullmatch('[0-9a-f]{64}', identity[name])):
            raise ValueError('Invalid checkpoint digest')
    if type(identity['goal']) is not int or not 1 <= identity['goal'] <= 40:
        raise ValueError('Invalid original goal')
    if type(identity['seed']) is not int or not 0 <= identity['seed'] <= 2147483647:
        raise ValueError('Invalid seed')
    rate = identity['learning_rate']
    if type(rate) not in (int,float) or not math.isfinite(rate) or not 1e-6 <= rate <= .01:
        raise ValueError('Invalid learning rate')


def adapter_shapes(shape):
    if not isinstance(shape, dict) or set(shape) != {'n_layer','n_embd'} or any(type(v) is not int for v in shape.values()):
        raise ValueError('Invalid admitted shape')
    if not 1 <= shape['n_layer'] <= 12 or not 1 <= shape['n_embd'] <= 1024:
        raise ValueError('Unsupported admitted shape')
    result = {}
    for layer in range(shape['n_layer']):
        prefix = f'base_model.model.transformer.h.{layer}.attn.c_attn.'
        result[prefix+'lora_A.default.weight'] = (4,shape['n_embd'])
        result[prefix+'lora_B.default.weight'] = (3*shape['n_embd'],4)
    return result


def checkpoint_budget(shape, goal):
    if type(goal) is not int or not 1 <= goal <= 40:
        raise ValueError('Invalid checkpoint count')
    size = 8 + MAX_HEADER + sum(math.prod(s)*12+4 for s in adapter_shapes(shape).values()) + 2*RNG_BYTES
    if size > MAX_CHECKPOINT:
        raise ValueError('Checkpoint budget exceeds limit')
    return dict(checkpoint_bytes=size,retained_bytes=size*(goal+1),temporary_bytes=size*2,checkpoint_count=goal+1)


@dataclass(frozen=True)
class SavedGpt2Step:
    run_id: str
    operation_id: str
    step: int
    sha256: str
    length: int
    identity_revision: str
    revision: str


class CheckpointFile:
    """A held no-follow regular file, rechecked before and after every read."""
    def __init__(self, path):
        self.path = Path(path)
        self.folder = HeldDirectory(self.path.parent)
        self.fd = None
        try:
            self.fd = os.open(self.path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self.folder.fd)
            self.stat = os.fstat(self.fd)
            if not stat.S_ISREG(self.stat.st_mode) or self.stat.st_nlink != 1 or not 8 < self.stat.st_size <= MAX_CHECKPOINT:
                raise ValueError('Checkpoint file bound')
            self.length = self.stat.st_size
            self.sha256 = self.hash()
        except BaseException:
            self.close(); raise

    def recheck(self):
        if self.fd is None or stamp(os.fstat(self.fd)) != stamp(self.stat):
            raise ValueError('Checkpoint descriptor changed')
        self.folder.recheck()
        if stamp(os.stat(self.path.name,dir_fd=self.folder.fd,follow_symlinks=False)) != stamp(self.stat):
            raise ValueError('Checkpoint path changed')

    @contextmanager
    def open(self):
        self.recheck()
        fd = os.open(self.path.name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=self.folder.fd)
        try:
            if stamp(os.fstat(fd)) != stamp(self.stat):
                raise ValueError('Checkpoint changed while opening')
            with os.fdopen(fd,'rb',closefd=False) as stream:
                yield stream
            if stamp(os.fstat(fd)) != stamp(self.stat):
                raise ValueError('Checkpoint changed while reading')
            self.recheck()
        finally:
            os.close(fd)

    def hash(self):
        value = hashlib.sha256(); length = 0
        with self.open() as stream:
            while block := stream.read(1024*1024):
                length += len(block)
                if length > self.length:
                    raise ValueError('Checkpoint grew')
                value.update(block)
        if length != self.length:
            raise ValueError('Checkpoint truncated')
        return value.hexdigest()

    def close(self):
        if self.fd is not None:
            os.close(self.fd); self.fd = None
        self.folder.close()

    def __enter__(self):return self
    def __exit__(self,*_):self.close()


@dataclass(frozen=True)
class StagedGpt2Checkpoint:
    source: object
    saved_receipt: dict
    identity: dict
    shape: dict
    manifest: dict
    numerical_preparation_revision: str
    check_stop: object

    @property
    def length(self):return self.saved_receipt['length']
    @property
    def sha256(self):return self.saved_receipt['sha256']
    @property
    def step(self):return self.saved_receipt['step']
    def open(self):return self.source.open()
    def recheck(self):
        self.source.recheck()
        inspect_staged_checkpoint(self.source,self.saved_receipt,self.identity,shape=self.shape,check_stop=self.check_stop)


def inspect_staged_checkpoint(source_file, saved_receipt, identity, *, shape, check_stop=lambda:None):
    validate_identity(identity); shapes = adapter_shapes(shape); check_stop()
    saved = json.loads(json.dumps(saved_receipt,allow_nan=False))
    fields = {'name','length','sha256','step','base_digest','product_preparation_revision','numerical_preparation_revision','available'}
    timing = {'operation_cpu_seconds','operation_wall_seconds'}
    if set(saved) not in (fields,fields|timing):raise ValueError('Saved receipt fields differ')
    for name in timing & set(saved):
        value=saved.pop(name)
        if type(value) not in (int,float) or not math.isfinite(value) or not 0 <= value <= 900:
            raise ValueError('Saved duration bound')
    step=saved['step']
    if (type(step) is not int or not 0 <= step <= identity['goal'] or saved['available'] is not False
            or type(saved['length']) is not int or not 8 < saved['length'] <= MAX_CHECKPOINT
            or saved['name'] != f'step-{step}.safetensors' or saved['base_digest'] != identity['base_digest']
            or saved['product_preparation_revision'] != identity['product_preparation_revision']):
        raise ValueError('Saved receipt identity differs')
    for key in ('sha256','numerical_preparation_revision'):
        if not isinstance(saved[key],str) or not re.fullmatch('[0-9a-f]{64}',saved[key]):raise ValueError('Saved digest differs')
    policy, policy_sha = installed_policy()
    if identity['runtime_revision'] != digest(policy['runtime']) or identity['policy_revision'] != policy_sha:
        raise ValueError('Pinned checkpoint runtime differs')
    source_file.recheck(); length=0; sha=hashlib.sha256()
    with source_file.open() as stream:
        first=stream.read(8)
        if len(first)!=8:raise ValueError('Truncated checkpoint')
        header_size=struct.unpack('<Q',first)[0]
        if not 1 <= header_size <= MAX_HEADER or header_size > saved['length']-8:raise ValueError('Header byte bound')
        raw=stream.read(header_size)
        if len(raw)!=header_size:raise ValueError('Truncated checkpoint header')
        sha.update(first);sha.update(raw);length=8+len(raw)
        header=strict_json(raw)
        while block:=stream.read(1024*1024):
            check_stop();length+=len(block)
            if length>saved['length']:raise ValueError('Checkpoint grew')
            sha.update(block)
    if length!=saved['length'] or sha.hexdigest()!=saved['sha256']:raise ValueError('Checkpoint bytes differ')
    if not isinstance(header,dict):raise ValueError('Invalid header')
    metadata=header.get('__metadata__')
    if (not isinstance(metadata,dict) or set(metadata)!={'manifest','product'}
            or any(not isinstance(v,str) or len(v.encode())>65536 for v in metadata.values())):raise ValueError('Metadata bound')
    manifest=strict_json(metadata['manifest'].encode()); product=strict_json(metadata['product'].encode())
    numerical=saved['numerical_preparation_revision']
    expected=dict(base=identity['base_digest'],preparation=numerical,runtime=frozen_runtime(),recipe=RECIPE_JSON,
                  execution=EXECUTION,seed=identity['seed'],learning_rate=float(identity['learning_rate']),step=step,samples_seen=step*4)
    if digest(manifest)!=digest(expected) or digest(product)!=digest({'version':1,'identity':identity,'numerical_preparation_revision':numerical}):
        raise ValueError('Checkpoint manifest differs')
    wanted={'adapter/'+n:(s,'F32') for n,s in shapes.items()}
    wanted.update({'rng/cpu':((RNG_BYTES,),'U8'),'rng/sampler':((RNG_BYTES,),'U8')})
    if step:
        for name,s in shapes.items():
            wanted['optim/'+name+'/step']=((),'F32')
            for part in ('exp_avg','exp_avg_sq'):wanted['optim/'+name+'/'+part]=(s,'F32')
    if set(header)-{'__metadata__'}!=set(wanted):raise ValueError('Named tensor set differs')
    spans=[]
    for name,(dimensions,dtype) in wanted.items():
        entry=header[name]
        if not isinstance(entry,dict) or set(entry)!={'shape','dtype','data_offsets'} or entry['shape']!=list(dimensions) or any(type(d) is not int for d in entry['shape']) or entry['dtype']!=dtype:
            raise ValueError('Tensor shape or dtype differs')
        offsets=entry['data_offsets'];size=math.prod(dimensions)*(4 if dtype=='F32' else 1)
        if not isinstance(offsets,list) or len(offsets)!=2 or any(type(x)is not int for x in offsets) or offsets[0]<0 or offsets[1]-offsets[0]!=size:
            raise ValueError('Tensor byte offsets differ')
        spans.append(tuple(offsets))
    cursor=0
    for start,end in sorted(spans):
        if start!=cursor:raise ValueError('Tensor bytes overlap or have gaps')
        cursor=end
    if cursor!=length-8-header_size:raise ValueError('Tensor payload length differs')
    check_stop();source_file.recheck()
    return StagedGpt2Checkpoint(source_file,saved,json.loads(json.dumps(identity)),dict(shape),manifest,numerical,check_stop)
