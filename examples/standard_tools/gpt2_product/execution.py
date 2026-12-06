"""Trusted product launch metadata and bounded immutable file references.

Pure standard library: safe to import in the parent without optional packages.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time

MAX_JSON=128*1024**2
MAX_LAUNCH=16384
MAX_CHECKPOINT=16*1024**2


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate JSON key')
            result[key]=value
        return result
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def exact(value,keys):
    if not isinstance(value,dict) or set(value)!=set(keys):raise ValueError('Unexpected manifest fields')


def sha(value):
    if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):raise ValueError('Invalid digest')
    return value


def opaque(value):
    if not isinstance(value,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,127}',value):raise ValueError('Invalid opaque identity')
    return value


class SessionDeadline(TimeoutError):
    """The whole attempt's fixed time budget ran out; the app states its length."""
    def __init__(self,seconds):
        super().__init__('Product session deadline')
        self.gpt2_reason={'cause':'deadline','scope':'attempt','seconds':int(seconds)}


@dataclass(frozen=True)
class SessionBudget:
    session_id: str
    started_monotonic: float
    deadline_monotonic: float

    def __post_init__(self):
        if not isinstance(self.session_id,str) or not re.fullmatch('[0-9a-f]{32}',self.session_id):raise ValueError('Invalid session identity')
        if any(type(v) not in (float,int) or not math.isfinite(v) for v in (self.started_monotonic,self.deadline_monotonic)):
            raise ValueError('Invalid finite session times')
        if not 0<=self.started_monotonic<self.deadline_monotonic<=self.started_monotonic+900:
            raise ValueError('Invalid session duration')

    @classmethod
    def from_dict(cls,value,*,now=None):
        exact(value,('session_id','started_monotonic','deadline_monotonic'))
        result=cls(**value);result.check(now=now);return result

    def as_dict(self):return asdict(self)

    def check(self,*,now=None):
        now=time.monotonic() if now is None else now
        if self.started_monotonic>now:raise ValueError('Session start is in the future')
        if now>=self.deadline_monotonic:raise SessionDeadline(self.deadline_monotonic-self.started_monotonic)

    def stage_deadline(self,seconds,*,now=None):
        now=time.monotonic() if now is None else now
        self.check(now=now)
        return min(self.deadline_monotonic,now+seconds)


def stamp(node):return (node.st_dev,node.st_ino,node.st_size,node.st_mtime_ns,node.st_ctime_ns)


@contextmanager
def checked_file(path):
    path=Path(path)
    if not path.is_absolute() or '..' in path.parts:raise ValueError('Canonical absolute file required')
    # Search-only directory capabilities avoid requiring ancestor listing access.
    # Non-Darwin hosts retain their existing read-directory behaviour.
    directory_flags=getattr(os,'O_SEARCH',os.O_RDONLY)|os.O_DIRECTORY|os.O_NOFOLLOW
    held=[]
    try:
        fd=os.open('/',directory_flags);held.append(fd)
        for name in path.parts[1:-1]:
            fd=os.open(name,directory_flags,dir_fd=fd);held.append(fd)
        leaf=os.open(path.name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
        with os.fdopen(leaf,'rb') as stream:
            node=os.fstat(stream.fileno())
            if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1:raise ValueError('Single-link plain file required')
            before=stamp(node)
            yield stream,before
            if stamp(os.fstat(stream.fileno()))!=before or stamp(os.stat(path.name,dir_fd=fd,follow_symlinks=False))!=before:
                raise ValueError('Input file changed')
            # Reopen all canonical ancestors while the original descriptors are
            # held; a renamed/rebound directory must not silently become input.
            current=os.open('/',directory_flags)
            try:
                for name,original in zip(path.parts[1:-1],held[1:]):
                    child=os.open(name,directory_flags,dir_fd=current)
                    os.close(current);current=child
                    if (os.fstat(current).st_dev,os.fstat(current).st_ino)!=(os.fstat(original).st_dev,os.fstat(original).st_ino):
                        raise ValueError('Input directory changed')
            finally:os.close(current)
    finally:
        for fd in reversed(held):os.close(fd)


@dataclass(frozen=True)
class InputFile:
    path: Path
    length: int
    sha256: str
    identity: tuple
    limit: int

    @classmethod
    def capture(cls,path,*,limit):
        with checked_file(path) as (stream,identity):
            if identity[2]>limit:raise ValueError('Input byte bound')
            raw=stream.read(limit+1)
            if len(raw)>limit:raise ValueError('Input byte bound')
        return cls(Path(path),len(raw),hashlib.sha256(raw).hexdigest(),identity,limit)

    def read(self):
        with checked_file(self.path) as (stream,identity):
            if identity!=self.identity:raise ValueError('Input file replaced')
            raw=stream.read(self.limit+1)
            if len(raw)>self.limit:raise ValueError('Input byte bound')
            if len(raw)!=self.length or hashlib.sha256(raw).hexdigest()!=self.sha256:raise ValueError('Input file changed')
        return raw

    def recheck(self):
        with checked_file(self.path) as (_,identity):
            if identity!=self.identity:raise ValueError('Input file changed')

    def record(self,name):return {'name':name,'length':self.length,'sha256':self.sha256}


def read_json(path,*,limit):
    return strict_json(InputFile.capture(Path(path),limit=limit).read())


def read_reference(job,record,*,name,limit):
    exact(record,('name','length','sha256'))
    if record['name']!=name or type(record['length']) is not int or not 1<=record['length']<=limit:
        raise ValueError('Invalid fixed input reference')
    sha(record['sha256'])
    owned=InputFile.capture(Path(job)/name,limit=record['length'])
    if owned.record(name)!=record:raise ValueError('Input reference differs')
    return owned.read()


def validate_operation(value):
    comparing=isinstance(value,dict) and value.get('mode')=='compare'
    fields=('version','mode','asset_id','asset_revision','base_digest','files','training','restore_step')
    exact(value,fields+('observation',) if comparing else fields)
    if type(value['version']) is not int or value['version']!=1 or value['mode'] not in ('prepare','train','compare'):
        raise ValueError('Unsupported operation')
    opaque(value['asset_id']);sha(value['asset_revision']);sha(value['base_digest'])
    if value['mode']=='prepare':
        if value['training'] is not None or value['restore_step'] is not None:raise ValueError('Unexpected preparation controls')
        wanted={'documents':('documents.json',MAX_JSON)}
    else:
        controls=value['training']
        fields=('run_id','lineage_revision','asset_id','asset_revision','base_digest','preparation_revision','product_preparation_revision',
                'goal','seed','learning_rate','runtime_revision','source_revision','guard_revision','policy_revision')
        exact(controls,fields)
        if not isinstance(controls['run_id'],str) or not re.fullmatch('[0-9a-f]{12}',controls['run_id']):raise ValueError('Invalid run identity')
        if any(controls[k]!=value[k] for k in ('asset_id','asset_revision','base_digest')):raise ValueError('Training asset differs')
        for k in fields:
            if k.endswith(('revision','digest')):sha(controls[k])
        if type(controls['goal']) is not int or not 1<=controls['goal']<=40:raise ValueError('Invalid original goal')
        if type(controls['seed']) is not int or not 0<=controls['seed']<=2147483647:raise ValueError('Invalid seed')
        rate=controls['learning_rate']
        if type(rate) not in (int,float) or not math.isfinite(rate) or not 1e-6<=rate<=.01:raise ValueError('Invalid learning rate')
        wanted={'preparation':('preparation.json',MAX_JSON)}
        step=value['restore_step']
        if comparing:
            observation=value['observation'];exact(observation,('prompt','prompt_ids'))
            prompt=observation['prompt'];ids=observation['prompt_ids']
            if not isinstance(prompt,str) or not 1<=len(prompt.encode('utf-8'))<=256:raise ValueError('Invalid bounded prompt')
            if ids is not None and (not isinstance(ids,list) or not 1<=len(ids)<=64
                    or any(type(i) is not int or not 0<=i<65536 for i in ids)):
                raise ValueError('Invalid pinned prompt IDs')
            if step is None:raise ValueError('Exact observation state required')
        if step is not None:
            if type(step) is not int or not 0<=step<=(controls['goal'] if comparing else controls['goal']-1):raise ValueError('Invalid restore cursor')
            wanted['restore']=('restore.safetensors',MAX_CHECKPOINT)
    exact(value['files'],wanted)
    for key,(name,limit) in wanted.items():
        record=value['files'][key];exact(record,('name','length','sha256'));sha(record['sha256'])
        if record['name']!=name or type(record['length']) is not int or not 1<=record['length']<=limit:
            raise ValueError('Invalid fixed launch input')
    return strict_json(canonical(value))


def stage_operation(job,operation,files,check_stop):
    operation=validate_operation(operation)
    if not isinstance(files,dict) or set(files)!=set(operation['files']):raise ValueError('Owned input handles required')
    total=0
    for key,record in operation['files'].items():
        owned=files[key]
        limit=MAX_CHECKPOINT if key=='restore' else MAX_JSON
        if not isinstance(owned,InputFile) or owned.limit>limit or owned.record(record['name'])!=record:
            raise ValueError('Owned input differs from launch reference')
        check_stop();raw=owned.read()
        job.recheck();job.write(record['name'],raw);job.recheck()
        owned.recheck();check_stop();total+=len(raw)
    return total
