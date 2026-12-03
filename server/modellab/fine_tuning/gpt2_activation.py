"""Explicit operator acceptance authority confined to a disposable loopback lab.

This module does not approve execution, alter policy or bypass a model guard.
It only identifies the separate disposable app allowed to collect review evidence.
"""
from dataclasses import dataclass
import ipaddress
import os
from pathlib import Path
import re
import stat
import tempfile
from uuid import uuid4

from .gpt2_assets import HeldDirectory, read_metadata, write_metadata, strict_json, digest, stamp

_MARKER='acceptance.json'


def _directory(node):
    if not stat.S_ISDIR(node.st_mode) or node.st_uid!=os.getuid() or node.st_mode & 0o077:
        raise ValueError('Acceptance directories must be private and owned')
    return [node.st_dev,node.st_ino]


def _location(data_dir):
    path=Path(data_dir)
    if not path.is_absolute() or path!=path.resolve() or path.name!='data':
        raise ValueError('Canonical disposable acceptance data root required')
    roots={Path(tempfile.gettempdir()).resolve(),Path('/private/tmp')}
    if path.parent.parent not in roots or not re.fullmatch(r'modellab-gpt2-acceptance-[A-Za-z0-9_-]{8,64}',path.parent.name):
        raise ValueError('Acceptance is restricted to a separate temporary lab')
    return path


def _record(parent,data,path):
    node=os.stat(_MARKER,dir_fd=parent.fd,follow_symlinks=False)
    if not stat.S_ISREG(node.st_mode) or node.st_uid!=os.getuid() or node.st_nlink!=1 or node.st_mode & 0o077:
        raise ValueError('Private plain acceptance marker required')
    raw=read_metadata(parent,_MARKER,4096);value=strict_json(raw)
    expected={'version','mode','session','data_dir','parent_identity','data_identity','uid'}
    if (not isinstance(value,dict) or set(value)!=expected or type(value['version']) is not int or value['version']!=1
            or value['mode']!='isolated_acceptance' or value['data_dir']!=str(path)
            or not isinstance(value['session'],str) or not re.fullmatch('[0-9a-f]{32}',value['session'])
            or type(value['uid']) is not int or value['uid']!=os.getuid()
            or value['parent_identity']!=_directory(os.fstat(parent.fd))
            or value['data_identity']!=_directory(os.fstat(data.fd))):
        raise ValueError('Disposable acceptance identity differs')
    current=os.stat(_MARKER,dir_fd=parent.fd,follow_symlinks=False)
    if stamp(current)!=stamp(node):raise ValueError('Acceptance marker changed while reading')
    for key in ('parent_identity','data_identity'):
        if type(value[key]) is not list or len(value[key])!=2 or any(type(v) is not int for v in value[key]):
            raise ValueError('Literal directory identity required')
    parent.recheck();data.recheck()
    return value,stamp(node),digest(value)


@dataclass(frozen=True)
class IsolatedAcceptance:
    """Startup-captured authority; content and inode identities are rechecked."""
    data_dir: Path
    identity: str
    marker_identity: tuple
    activation_mode: str='isolated_acceptance'

    def recheck(self):
        """Refuse a replaced root or changed operator acceptance marker."""
        path=_location(self.data_dir)
        with HeldDirectory(path.parent) as parent,HeldDirectory(path) as data:
            _,node,identity=_record(parent,data,path)
            if node!=self.marker_identity or identity!=self.identity:
                raise ValueError('Acceptance authority changed')


def open_isolated_acceptance(data_dir,network,*,flag):
    """Recognise an explicit local operator flag before normal app writes begin."""
    if flag in ('','0'):return None
    if flag!='1':raise ValueError('Acceptance mode requires 0 or 1')
    try:loopback=network.bind=='localhost' or ipaddress.ip_address(network.bind).is_loopback
    except ValueError:loopback=False
    if network.enabled or not loopback:raise ValueError('Acceptance requires a separate loopback listener')
    path=_location(data_dir)
    with HeldDirectory(path.parent) as parent,HeldDirectory(path) as data:
        parent_id=_directory(os.fstat(parent.fd));data_id=_directory(os.fstat(data.fd))
        try:os.stat(_MARKER,dir_fd=parent.fd,follow_symlinks=False)
        except FileNotFoundError:
            with os.scandir(data.fd) as entries:
                if next(entries,None) is not None:raise ValueError('Initial acceptance data root must be empty')
            write_metadata(parent,_MARKER,dict(version=1,mode='isolated_acceptance',session=uuid4().hex,
                data_dir=str(path),parent_identity=parent_id,data_identity=data_id,uid=os.getuid()))
        _,node,identity=_record(parent,data,path)
        return IsolatedAcceptance(path,identity,node)


@dataclass(frozen=True)
class AcceptanceAuthority:
    """Shape scope for collecting evidence; deliberately not a review receipt."""
    accepted_shape_classes: tuple=('development','standard124m')


def execution_authority(session,identity):
    """Bind current frozen execution to the exact isolated startup root."""
    import json
    if type(session) is not IsolatedAcceptance:raise ValueError('Exact startup authority required')
    session.recheck()
    if set(identity)!={'source_revision','runtime_revision','policy_revision','guard_revision'}:
        raise ValueError('Execution identity differs')
    if any(not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value) for value in identity.values()):
        raise ValueError('Execution digest differs')
    raw=json.dumps(dict(version=1,activation_mode='isolated_acceptance',isolation_revision=session.identity,
        execution=identity,accepted_shape_classes=['development','standard124m'],maximum_start_steps=40),
        sort_keys=True,separators=(',',':')).encode()
    return raw,AcceptanceAuthority()


def matches_authority(session,raw,*,shape_class,policy_sha256,worker_source_revision,runtime_revision,guard_policy_revision):
    """Only the same checked isolated root may consume its execution authority."""
    expected,_=execution_authority(session,dict(policy_revision=policy_sha256,source_revision=worker_source_revision,
        runtime_revision=runtime_revision,guard_revision=guard_policy_revision))
    return raw==expected and shape_class in ('development','standard124m')


class AcceptanceLoopbackMiddleware:
    """Refuse non-loopback clients even if a caller misbinds the test listener."""
    def __init__(self,app,*,authority):
        self.app,self.authority=app,authority

    async def __call__(self,scope,receive,send):
        if scope['type'] in ('http','websocket'):
            client=scope.get('client')
            try:
                local=bool(client) and ipaddress.ip_address(client[0]).is_loopback
                self.authority.recheck()
            except (ValueError,OSError):local=False
            if not local:
                if scope['type']=='websocket':await send({'type':'websocket.close','code':1008})
                else:
                    from starlette.responses import JSONResponse
                    await JSONResponse({'detail':'This isolated acceptance lab is available only on loopback.'},
                        status_code=403,headers={'Cache-Control':'no-store'})(scope,receive,send)
                return
        await self.app(scope,receive,send)
