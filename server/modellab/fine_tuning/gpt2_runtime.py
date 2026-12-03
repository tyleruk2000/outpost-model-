"""Source-bound parent helpers for explicit, already-owned GPT-2 operations.

This verifies execution authority, not source/data permission. Callers retain
current owned asset and dataset readers separately. No model library or child
process is loaded by this module or by checked_runtime.
"""
import hashlib
import re
import sys
import threading
import types
from pathlib import Path

from . import gpt2_contracts as c
from .gpt2_assets import GuardedExecutor, HeldDirectory, digest, read_metadata, strict_json

_LOAD_LOCK=threading.Lock()
_PACKAGES={}
_HELPERS=('protocol','execution','supervision')


def _snapshot(executor, check_stop):
    check_stop()
    root=executor.root
    with HeldDirectory(root/'runtime/gpt2_product') as folder:
        lock=strict_json(read_metadata(folder,'source-hashes.json',65536))
        policy_raw=read_metadata(folder,'policy.json',65536)
    if not isinstance(lock,dict) or not 1<=len(lock)<=128:
        raise ValueError('Invalid execution source inventory')
    sources={};total=0
    for relative,expected in lock.items():
        check_stop()
        if (not isinstance(relative,str) or len(relative)>512 or Path(relative).is_absolute()
                or '..' in Path(relative).parts or str(Path(relative))!=relative
                or not relative.startswith(('examples/standard_tools/','server/modellab/','runtime/gpt2_product/'))
                or not isinstance(expected,str) or not re.fullmatch('[0-9a-f]{64}',expected)):
            raise ValueError('Invalid execution source member')
        path=root/relative
        with HeldDirectory(path.parent) as folder:
            raw=read_metadata(folder,path.name,1024*1024)
        total+=len(raw)
        if total>8*1024*1024 or hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError('Execution source changed or exceeds bound')
        sources[relative]=raw
    if sources.get('runtime/gpt2_product/policy.json')!=policy_raw:
        raise ValueError('Execution policy differs from its source inventory')
    policy=strict_json(policy_raw)
    identity={'source_revision':digest(lock),'runtime_revision':digest(policy['runtime']),
              'policy_revision':hashlib.sha256(policy_raw).hexdigest()}
    identity['guard_revision']=digest({'platform':policy['platform'],
        'source_revision':identity['source_revision'],'policy_revision':identity['policy_revision']})
    return sources,identity


def _helpers(root,sources,identity):
    # Compile only the already checked bytes. Relative imports resolve only to
    # these three preloaded helpers; no unverified optional package import path.
    key=(str(root),identity['source_revision'])
    with _LOAD_LOCK:
        if key in _PACKAGES:return _PACKAGES[key]
        if len(_PACKAGES)>=32:raise ValueError('Restart before loading further execution revisions')
        name='_modellab_gpt2_checked_'+digest(key)
        package=types.ModuleType(name);package.__path__=[]
        sys.modules[name]=package
        loaded=[]
        try:
            for helper in _HELPERS:
                relative=f'examples/standard_tools/gpt2_product/{helper}.py'
                module=types.ModuleType(name+'.'+helper)
                module.__file__=str(root/relative);module.__package__=name
                sys.modules[module.__name__]=module;loaded.append(module.__name__)
                setattr(package,helper,module)
                exec(compile(sources[relative],module.__file__,'exec'),module.__dict__)
            if (len(package.supervision.SOURCE_FILES)!=len(set(package.supervision.SOURCE_FILES))
                    or set(package.supervision.SOURCE_FILES)!=set(sources)):
                raise ValueError('Execution source allowlist differs')
            if digest(package.supervision.POLICY)!=digest(strict_json(sources['runtime/gpt2_product/policy.json'])):
                raise ValueError('Imported execution policy differs from checked bytes')
            _PACKAGES[key]=package
            return package
        except BaseException:
            for member in reversed(loaded):sys.modules.pop(member,None)
            sys.modules.pop(name,None)
            raise


class CheckedRuntime:
    """Verified parent helpers with explicit current-installation rechecks."""
    def __init__(self,executor,asset,lease,verifier,check_stop,raw,identity,helpers):
        self._executor,self._asset,self._lease=executor,asset,lease
        self._root=executor.root
        self._verifier,self._stop=verifier,check_stop
        self._approval,self._identity=raw,identity
        self.ProductWorker=helpers.supervision.ProductWorker
        self.InputFile=helpers.execution.InputFile
        self.SessionBudget=helpers.execution.SessionBudget

    @property
    def execution_identity(self):
        """Return a copy of the frozen execution digests for this operation."""
        return dict(self._identity)

    @property
    def approval_revision(self):
        """Identify the exact operator approval held by this execution."""
        return hashlib.sha256(self._approval).hexdigest()

    def approves_shape(self,shape):
        """Recheck current authority and match the actually inspected shape."""
        self.recheck()
        return self._executor.authority_matches(self._approval,shape_class=shape,
            policy_sha256=self._identity['policy_revision'],worker_source_revision=self._identity['source_revision'],
            runtime_revision=self._identity['runtime_revision'],guard_policy_revision=self._identity['guard_revision'])

    def polling(self):
        """Hold verified execution files for frequent identity/authority checks.

        Full content rechecks remain required at operation boundaries. The
        returned context owns all descriptors and refuses use after close.
        """
        return _PinnedSources(self)

    def recheck(self):
        """Refuse after cancellation, ownership loss, source change or revocation."""
        self._stop();_lease(self._lease,self._verifier)
        _isolation(self._executor,self._lease)
        if self._executor.root!=self._root:raise ValueError('Execution installation changed')
        raw,identity,_=_admit(self._executor,self._asset,self._stop)
        if raw!=self._approval or identity!=self._identity:
            raise ValueError('Execution authority changed')
        self._stop();_lease(self._lease,self._verifier)


def _isolation(executor,lease):
    if executor.acceptance is not None:
        executor.acceptance.recheck()
        if getattr(getattr(lease,'worker',None),'data_dir',None)!=executor.acceptance.data_dir:
            raise ValueError('Acceptance lease must belong to the disposable root')


def _lease(lease,verifier):
    if lease is None or not callable(verifier):raise ValueError('Concrete execution lease required')
    lease.assert_active()
    if verifier(lease) is not True:raise ValueError('Concrete execution lease refused')


def _admit(executor,asset,check_stop):
    if not isinstance(executor,GuardedExecutor) or (asset is not None and (not isinstance(asset,c.AssetInfo) or not asset.available)):
        raise ValueError('Ready owned asset and trusted executor required')
    raw,approval=executor._approval()
    sources,identity=_snapshot(executor,check_stop)
    shapes=approval.accepted_shape_classes if asset is None else [asset.shape_class]
    if ((asset is not None and (asset.runtime_revision!=identity['runtime_revision'] or asset.guard_revision!=identity['guard_revision']))
            or not any(executor.authority_matches(raw,shape_class=shape,
                policy_sha256=identity['policy_revision'],worker_source_revision=identity['source_revision'],
                runtime_revision=identity['runtime_revision'],guard_policy_revision=identity['guard_revision']) for shape in shapes)):
        raise ValueError('Current execution approval or asset identity differs')
    return raw,identity,sources


def checked_runtime(executor,asset_info,lease,*,lease_verifier,check_stop):
    """Verify the exact active scheduler authority before loading checked helpers."""
    if not isinstance(asset_info,c.AssetInfo):raise ValueError('Owned asset information required')
    check_stop();_lease(lease,lease_verifier)
    _isolation(executor,lease)
    raw,identity,sources=_admit(executor,asset_info,check_stop)
    helpers=_helpers(executor.root,sources,identity)
    result=CheckedRuntime(executor,asset_info,lease,lease_verifier,check_stop,raw,identity,helpers)
    result.recheck()
    return result


def checked_admission_runtime(executor,lease,*,check_stop):
    """Use the same checked helpers before an original has an admitted asset."""
    verifier=executor.production_lease_verifier
    check_stop();_lease(lease,verifier)
    _isolation(executor,lease)
    raw,identity,sources=_admit(executor,None,check_stop)
    helpers=_helpers(executor.root,sources,identity)
    result=CheckedRuntime(executor,None,lease,verifier,check_stop,raw,identity,helpers)
    result.recheck()
    return result


class _PinnedSources:
    """Pin exactly verified source bytes, inventory and policy without caching trust."""
    def __init__(self,runtime):
        from contextlib import ExitStack
        self.runtime=runtime;self.held=ExitStack();self.files=[];self.folders={};self.closed=True

    def __enter__(self):
        import os
        import stat
        from .gpt2_assets import stamp
        runtime=self.runtime
        try:
            runtime.recheck()
            sources,identity=_snapshot(runtime._executor,runtime._stop)
            if identity!=runtime._identity:raise ValueError('Execution identity changed')
            paths=dict(sources)
            paths['runtime/gpt2_product/source-hashes.json']=None
            for relative,expected in paths.items():
                runtime._stop()
                path=runtime._root/relative
                folder=self.folders.get(path.parent)
                if folder is None:
                    folder=self.held.enter_context(HeldDirectory(path.parent));self.folders[path.parent]=folder
                fd=os.open(path.name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=folder.fd)
                self.held.callback(os.close,fd)
                node=os.fstat(fd);before=stamp(node)
                limit=65536 if expected is None else 1024*1024
                if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1 or node.st_size>limit:
                    raise ValueError('Execution source file bound')
                raw=os.pread(fd,limit+1,0)
                if (len(raw)>limit or stamp(os.fstat(fd))!=before
                        or stamp(os.stat(path.name,dir_fd=folder.fd,follow_symlinks=False))!=before):
                    raise ValueError('Execution source changed while pinning')
                if expected is None:
                    if digest(strict_json(raw))!=identity['source_revision']:
                        raise ValueError('Execution source inventory changed')
                elif raw!=expected:raise ValueError('Execution source changed while pinning')
                self.files.append((folder,path.name,fd,before))
            self.closed=False
            runtime.recheck();self.check()
            return self.check
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def check(self):
        import os
        from .gpt2_assets import stamp
        if self.closed:raise ValueError('Execution source pins are closed')
        runtime=self.runtime
        runtime._stop();_lease(runtime._lease,runtime._verifier)
        _isolation(runtime._executor,runtime._lease)
        if runtime._executor.root!=runtime._root:raise ValueError('Execution installation changed')
        # Isolated authority is derived from the pinned execution identity.
        # Calling executor._approval there would rescan every source on each
        # chunk. Its startup marker/lease root still gets checked each time.
        if runtime._executor.acceptance is not None:
            from .gpt2_activation import execution_authority
            raw,_=execution_authority(runtime._executor.acceptance,runtime._identity)
        else:raw,_=runtime._executor._approval()
        if raw!=runtime._approval:raise ValueError('Execution approval changed')
        for folder in self.folders.values():folder.recheck()
        for folder,name,fd,before in self.files:
            if (stamp(os.fstat(fd))!=before
                    or stamp(os.stat(name,dir_fd=folder.fd,follow_symlinks=False))!=before):
                raise ValueError('Execution source changed')
        runtime._stop();_lease(runtime._lease,runtime._verifier)

    def __exit__(self,*_):
        self.closed=True
        self.held.close()
