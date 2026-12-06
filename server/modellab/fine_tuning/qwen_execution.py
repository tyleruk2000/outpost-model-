"""Private preparation acceptance intent and checked source descriptions.

No process launch, source approval or public readiness. Missing actual supervisor
sources deliberately prevent execution authority until the later reviewed slice.
"""
import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from uuid import uuid4
from .gpt2_assets import HeldDirectory,stamp
from .qwen_contracts import canonical,digest
from .qwen_constructor import OperationBinding,ROLES
from .qwen_ledger_io import require,decode

ROOT=Path(__file__).resolve().parents[3]
ASSET='78c18f2779924e2f9427fd085d00022d91d7865a660777f35a047de7069cfd8f'
IDENTITIES=frozenset(('source_revision','runtime_revision','guard_revision','asset_revision'))
ROOT_MODULES=('modellab.fine_tuning.qwen_execution','modellab.fine_tuning.qwen_admission','modellab.fine_tuning.qwen_custody',
 'modellab.fine_tuning.qwen_files','modellab.fine_tuning.qwen_preparation',
 'modellab.fine_tuning.qwen_process','qwen_examples.entrypoint','qwen_examples.execution','qwen_examples.supervision',
 'modellab.tuning.chat_assets')
DATA_SOURCES=('runtime/qwen_examples/policy.json','runtime/chat_tuning/policy.json',
 'server/modellab/tuning/chat_asset_manifest.json')


def _identity(value):
    require(type(value) is dict and set(value)==IDENTITIES)
    require(all(type(v) is str and re.fullmatch('[0-9a-f]{64}',v) for v in value.values()))
    require(value['asset_revision']==ASSET)
    return json.loads(canonical(value))


def source_paths(root=ROOT):
    """Conservative static local import closure, including lazy local imports.

    Explicit roots include not-yet-implemented supervisor modules. Listing paths
    is prospective; checking them refuses missing files. Runtime-generated local
    imports need explicit roots before a future inventory may be approved.
    """
    root=Path(root);pending=list(ROOT_MODULES);seen=set();paths=set(DATA_SOURCES)
    def locate(name):
        base='server' if name.startswith('modellab') else 'examples/standard_tools'
        p=Path(base)/name.replace('.','/')
        if (root/p).is_dir():return str(p/'__init__.py')
        return str(p.with_suffix('.py'))
    while pending:
        name=pending.pop()
        if name in seen:continue
        seen.add(name);relative=locate(name);paths.add(relative);path=root/relative
        parts=name.split('.')
        for i in range(1,len(parts)):
            init=locate('.'.join(parts[:i]))
            if (root/init).is_file():
                paths.add(init);pending.append('.'.join(parts[:i]))
        if not path.is_file():continue
        package=name if path.name=='__init__.py' else name.rpartition('.')[0]
        for node in ast.walk(ast.parse(path.read_bytes())):
            imports=[]
            if isinstance(node,ast.Import):imports=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                base=node.module or ''
                if node.level:
                    prefix=package.split('.')[:len(package.split('.'))-node.level+1]
                    base='.'.join(prefix+([base] if base else []))
                imports=[base]+[base+'.'+a.name for a in node.names]
            for target in imports:
                if target.startswith(('modellab.','qwen_examples.','chat_tuning.','gpt2_product.','gpt2_tuning.')) and (root/locate(target)).is_file():pending.append(target)
        require(len(seen)<=1024 and len(paths)<=2048)
    return tuple(sorted(paths))


class RetainedDirectory(HeldDirectory):
    """Keep existing held ancestry checks, but make close uncertainty sticky.

    The owner stores this instance before __init__. HeldDirectory's constructor
    calls this override on failure; failed close can therefore never be retried.
    """
    def __init__(self,path):
        self.cleanup_failed=False;self.handles=[]
        super().__init__(path)
    def close(self):
        if self.cleanup_failed:raise RuntimeError('Directory cleanup remains unconfirmed')
        try:super().close()
        except BaseException:
            self.cleanup_failed=True;raise


class Pins:
    """Owned readonly file pins; uncertain close is sticky, never retried."""
    def __init__(self):self.items=[];self.closed=False;self.failed=False
    def add(self,path,limit):
        require(not self.closed and not self.failed)
        folder=RetainedDirectory.__new__(RetainedDirectory)
        item=[folder,None,None,None];self.items.append(item)
        RetainedDirectory.__init__(folder,Path(path).parent)
        fd=os.open(Path(path).name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=folder.fd);item[1]=fd
        node=os.fstat(fd)
        # An empty package initialiser is legitimate source; its digest binds it.
        require(stat.S_ISREG(node.st_mode) and node.st_nlink==1 and 0<=node.st_size<=limit)
        before=stamp(node);raw=os.pread(fd,limit+1,0)
        require(len(raw)==node.st_size and stamp(os.fstat(fd))==before)
        item[2]=(Path(path).name,before);item[3]=hashlib.sha256(raw).hexdigest();self.recheck()
        return raw
    def recheck(self):
        require(not self.closed and not self.failed)
        for folder,fd,pin,sha in self.items:
            require(fd is not None and pin is not None);folder.recheck();name,before=pin
            require(stamp(os.fstat(fd))==before and stamp(os.stat(name,dir_fd=folder.fd,follow_symlinks=False))==before)
            require(hashlib.sha256(os.pread(fd,before[6]+1,0)).hexdigest()==sha)
    def close(self):
        if self.failed:raise RuntimeError('Execution pin cleanup remains unconfirmed')
        if self.closed:return
        error=None
        for item in tuple(self.items):
            folder,fd,_,_=item;confirmed=True
            item[1]=None  # Consume the numeric file handle before close.
            if fd is not None:
                try:os.close(fd)
                except BaseException as e:self.failed=True;confirmed=False;error=error or e
            try:folder.close()
            except BaseException as e:self.failed=True;confirmed=False;error=error or e
            if confirmed:self.items.remove(item)
        if error is not None:raise error
        self.closed=True


class QwenPreparationAcceptance:
    """Root-harness scoped opt-in intent; never transferable production approval."""
    production_ready=False
    def __init__(self):raise TypeError('Use explicit root acceptance issuer')
    @property
    def record(self):return json.loads(self._raw)
    def recheck(self):
        require(not self.closed and not self.failed and self.path==self.folder.path==Path(*self._context_parts))
        self.folder.recheck();self.pins.recheck()
        node=os.fstat(self.folder.fd)
        require(stat.S_IMODE(node.st_mode)==0o700 and node.st_uid==os.getuid())
        require(self.record['root']==dict(device=node.st_dev,inode=node.st_ino))
        require(set(os.listdir(self.folder.fd))=={'acceptance.json','data'})
        data=os.stat('data',dir_fd=self.folder.fd,follow_symlinks=False)
        require(stat.S_ISDIR(data.st_mode) and stat.S_IMODE(data.st_mode)==0o700 and data.st_uid==os.getuid()
                and self.record['data']==dict(device=data.st_dev,inode=data.st_ino))
    @property
    def data_root(self):
        self.recheck();return Path(*self._context_parts)/'data'
    def close(self):
        if self.failed:raise RuntimeError('Acceptance cleanup remains unconfirmed')
        if self.closed:return
        try:self.pins.close();self.folder.close()
        except BaseException:self.failed=True;raise
        self.closed=True


def issue_acceptance(parent,identity,*,root_opt_in=False):
    """Private harness entry only. Intent binds frozen identities, not their proof."""
    require(root_opt_in is True);identity=_identity(identity)
    a=QwenPreparationAcceptance.__new__(QwenPreparationAcceptance)
    a.closed=False;a.failed=False;a.pins=Pins();a.folder=None
    a.path=Path(os.path.abspath(tempfile.mkdtemp(prefix='qwen-prepare-acceptance-',dir=parent)))
    a._context_parts=a.path.parts
    try:
        a.folder=RetainedDirectory.__new__(RetainedDirectory)
        RetainedDirectory.__init__(a.folder,a.path);node=os.fstat(a.folder.fd)
        os.mkdir('data',mode=0o700,dir_fd=a.folder.fd)
        data=os.stat('data',dir_fd=a.folder.fd,follow_symlinks=False)
        a._raw=canonical(dict(version=1,kind='qwen_preparation_acceptance_intent',session=uuid4().hex,
            root=dict(device=node.st_dev,inode=node.st_ino),data=dict(device=data.st_dev,inode=data.st_ino),identity=identity,
            device='cpu',roles=list(ROLES),protocol='qwen-examples-v1',production_ready=False))
        fd=os.open('acceptance.json',os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400,dir_fd=a.folder.fd)
        try:
            require(os.write(fd,a._raw)==len(a._raw));os.fsync(fd)
        finally:
            try:os.close(fd)
            except BaseException:a.failed=True;raise
        os.fsync(a.folder.fd)
        require(a.pins.add(a.path/'acceptance.json',8192)==a._raw);a.recheck();return a
    except BaseException:
        # No process can exist here; caller receives retained uncertainty if any
        # owned descriptor cannot be confirmed closed.
        try:a.close()
        except BaseException as error:
            error.owner=a;raise
        raise


@dataclass(frozen=True)
class RuntimeInventory:
    """Root-frozen exact local interpreter/environment files; no version probe."""
    python:Path
    files:tuple
    revision:str


class CheckedExecution:
    production_ready=False
    def __init__(self):raise TypeError('Use checked_execution')
    def recheck(self):
        self.binding.recheck();self.acceptance.recheck();self.asset.recheck()
        self.pins.recheck()
        require(digest(self.binding.operation)==self.operation_revision)
    def close(self):self.pins.close()


def checked_execution(acceptance,binding,asset,runtime):
    from modellab.tuning.chat_assets import AssetReceipt,MANIFEST
    require(type(acceptance) is QwenPreparationAcceptance and type(binding) is OperationBinding
            and type(asset) is AssetReceipt and type(runtime) is RuntimeInventory)
    require(type(runtime.python) is type(ROOT) and type(runtime.files) is tuple and 7<=len(runtime.files)<=64)
    environment=ROOT/'examples/standard_tools/.venv'
    require(runtime.python==(environment/'bin/python').resolve(strict=True))
    expected=acceptance.record['identity'];op=binding.operation
    require(binding.worker.data_dir==acceptance.data_root)
    require(all(op[k]==expected[k] for k in IDENTITIES))
    require(asset.asset_revision==ASSET and set(asset.files)=={
        'LICENSE','README.md','config.json','generation_config.json','merges.txt',
        'model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json'})
    checked=CheckedExecution.__new__(CheckedExecution);checked.pins=Pins()
    checked.acceptance=acceptance;checked.binding=binding;checked.asset=asset
    checked.operation_revision=binding.operation_revision
    try:
        binding.recheck();acceptance.recheck();asset.recheck()
        # AssetReceipt.recheck only establishes unchanged metadata. Verify the
        # sole original manifest and all original bytes before source admission.
        manifest=json.loads(canonical({k:MANIFEST[k] for k in ('model','revision','licence','files')}))
        require(digest(manifest)==ASSET and set(manifest['files'])==set(asset.files))
        for name,expected_file in manifest['files'].items():
            require(asset.files[name].size==expected_file['bytes'])
        for name,expected_file in manifest['files'].items():
            binding.recheck();asset.recheck()
            observed=asset.files[name].sha256(65536,lambda _:binding.recheck())
            require(observed==expected_file['sha256'])
        binding.recheck();asset.recheck()
        inventory={};captured_policy=None
        for relative in source_paths():
            binding.recheck()
            raw=checked.pins.add(ROOT/relative,2*1024*1024)
            inventory[relative]=hashlib.sha256(raw).hexdigest()
            if relative=='runtime/chat_tuning/policy.json':captured_policy=raw
        require(digest(inventory)==expected['source_revision'])
        runtime_entries=[];seen=set()
        for entry in runtime.files:
            require(type(entry) is tuple and len(entry)==3)
            path,sha,size=entry
            require(type(path) is str and Path(path).is_absolute() and path not in seen
                    and type(size) is int and 0<size<=64*1024*1024
                    and type(sha) is str and re.fullmatch('[0-9a-f]{64}',sha))
            seen.add(path);raw=checked.pins.add(Path(path),size)
            require(len(raw)==size and hashlib.sha256(raw).hexdigest()==sha)
            runtime_entries.append(dict(path=path,sha256=sha,bytes=size))
        require(str(runtime.python) in seen and str(environment/'pyvenv.cfg') in seen
                and digest(runtime_entries)==runtime.revision==expected['runtime_revision'])
        require(captured_policy is not None)
        frozen=json.loads(captured_policy)['runtime']
        # The exact root-frozen environment evidence must include each pinned
        # distribution's metadata, not only the interpreter executable.
        for package,version in frozen.items():
            if package=='python':continue
            metadata=environment/'lib'/('python'+frozen['python'])/'site-packages'/(package+'-'+version+'.dist-info')/'METADATA'
            require(str(metadata) in seen)
            raw=checked.pins.add(metadata,2*1024*1024)
            require(('\nVersion: '+version+'\n').encode() in b'\n'+raw)
        # This is exact evidence identity, not empirical native runtime proof.
        # The separate root acceptance run will measure guard/runtime behaviour.
        # No placeholder guard approval: both later implementation files must
        # already exist in the checked closure and match the exact guard digest.
        guard_paths=('runtime/qwen_examples/policy.json',
                     'examples/standard_tools/qwen_examples/execution.py',
                     'examples/standard_tools/qwen_examples/supervision.py')
        require(digest({p:inventory[p] for p in guard_paths})==expected['guard_revision'])
        checked.runtime=runtime;checked.source_inventory=tuple(sorted(inventory.items()))
        checked.recheck();return checked
    except BaseException:
        try:checked.close()
        except BaseException as error:
            error.owner=checked;raise
        raise
