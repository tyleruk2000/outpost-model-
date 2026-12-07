"""Parent preparation-file custody, not a job/lease/source approval factory.

The future registered composite supplies an already private, staged, role-only
job root and owns this object before construction. Original asset verification,
current examples access and aggregate disk admission stay with that caller.
Only general held-directory/safefs primitives are reused from existing code.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
from uuid import UUID
from .gpt2_assets import HeldDirectory, stamp
from modellab.downloads.safefs import Folder
from .qwen_contracts import canonical

TOKENISER_FILES=frozenset(('LICENSE','README.md','config.json','generation_config.json',
                           'merges.txt','tokenizer.json','tokenizer_config.json','vocab.json'))
INPUT_FILES=frozenset(('receipt.json','rows.json'))
MAX_COMBINED_BYTES=16*1024*1024
WEIGHTS='model.safetensors'
WEIGHTS_BYTES=2*1024*1024*1024
SAVES=(0,1,4,8,12)
MAX_STATE_BYTES=16*1024*1024
MAX_PREPARED_BYTES=8*1024*1024
PREPARE_ROLES=('prepare-train','prepare-heldout')
EVALUATE_ROLES=('evaluate-base','evaluate-tuned')
# Probe, open, one generate per row and close within the frame sequence limit of 128.
MAX_CASES=125


def role_files(role):
    """(input names, model names) staged for a role; the child's owned_io mirrors this."""
    if role in PREPARE_ROLES:return INPUT_FILES,TOKENISER_FILES
    if role in ('train','evaluate-base'):return INPUT_FILES|{'identity.json'},TOKENISER_FILES|{WEIGHTS}
    if role=='evaluate-tuned':
        return INPUT_FILES|{'identity.json','adapter.json','adapter.safetensors'},TOKENISER_FILES|{WEIGHTS}
    raise ValueError('invalid_preparation_files')


def output_limits(role):
    """(per-name byte limits, total) for a role's outputs; mirrors the child."""
    if role in PREPARE_ROLES:return {'preparation.json':MAX_PREPARED_BYTES,'close.json':262144},MAX_PREPARED_BYTES
    if role=='train':
        limits={'open.json':262144,'close.json':262144}
        limits.update({f'update-{i}.json':262144 for i in range(1,13)})
        limits.update({f'step-{s}.safetensors':MAX_STATE_BYTES for s in SAVES})
        return limits,len(SAVES)*MAX_STATE_BYTES+14*262144
    if role in EVALUATE_ROLES:
        limits={'open.json':262144,'close.json':262144}
        limits.update({f'case-{i}.json':262144 for i in range(MAX_CASES)})
        return limits,64*1024*1024
    raise ValueError('invalid_preparation_files')


def _require(condition):
    if not condition:raise ValueError('invalid_preparation_files')


def _names(fd,limit):
    result=set()
    with os.scandir(fd) as entries:
        for entry in entries:
            _require(len(result)<limit);result.add(entry.name)
    return result


class PreparationFiles:
    def __init__(self,job_path,role,operation_id,check_stop):
        self.folders={};self.pins={};self.startup_fd=None;self.closed=False;self.cleanup_failed=False;self.check_stop=check_stop
        try:
            _require(type(role) is str and role in (*PREPARE_ROLES,'train',*EVALUATE_ROLES) and type(operation_id) is str
                     and str(UUID(operation_id))==operation_id and callable(check_stop))
            self.path=Path(job_path);self.role=role;inputs,models=role_files(role)
            for name in ('job','input','output','model'):
                folder=HeldDirectory(self.path if name=='job' else self.path/name)
                self.folders[name]=folder
                node=os.fstat(folder.fd)
                _require(node.st_uid==os.getuid() and stat.S_IMODE(node.st_mode)&0o077==0)
            _require(_names(self.folders['output'].fd,1)==set())
            files={}
            for group,names in (('input',inputs),('model',models)):
                folder=self.folders[group];_require(_names(folder.fd,len(names)+1)==names)
                files[group]={}
                for name in sorted(names):
                    self.check_stop();fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=folder.fd)
                    self.pins[(group,name)]=(fd,None)
                    node=os.fstat(fd)
                    limit=MAX_COMBINED_BYTES if group=='input' else WEIGHTS_BYTES if name==WEIGHTS else 64*1024*1024
                    _require(stat.S_ISREG(node.st_mode) and node.st_nlink==1 and node.st_uid==os.getuid()
                             and stat.S_IMODE(node.st_mode)==0o400 and node.st_size<=limit)
                    before=stamp(node);digest=hashlib.sha256();offset=0
                    while block:=os.pread(fd,min(1048576,limit+1-offset),offset):
                        if offset%(64*1048576)==0:self.check_stop()
                        offset+=len(block);_require(offset<=limit);digest.update(block)
                    _require(offset==node.st_size and stamp(os.fstat(fd))==before
                             and stamp(os.stat(name,dir_fd=folder.fd,follow_symlinks=False))==before)
                    self.pins[(group,name)]=(fd,before)
                    files[group][name]=dict(bytes=node.st_size,sha256=digest.hexdigest(),stamp=list(before))
            _require(sum(item['bytes'] for item in files['input'].values())<=MAX_COMBINED_BYTES)
            self.manifest=dict(version=1,role=role,operation_id=operation_id,
                fds={name:folder.fd for name,folder in self.folders.items()},
                directories={name:list(stamp(os.fstat(folder.fd)))[:5] for name,folder in self.folders.items()},files=files)
            raw=canonical(self.manifest);_require(len(raw)<=8192);self.recheck()
            with Folder(self.path,os.dup(self.folders['job'].fd)) as job:
                with job.open('startup.json','xb',permissions=0o600) as stream:
                    stream.write(raw);stream.flush();os.fchmod(stream.fileno(),0o400);os.fsync(stream.fileno())
                job.fsync(strict=True)
                self.startup_fd=os.open('startup.json',os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=job._fd)
                self.startup_stamp=stamp(os.fstat(self.startup_fd))
                _require(os.pread(self.startup_fd,8193,0)==raw)
            self.recheck()
        except BaseException:
            self.close();raise

    @property
    def pass_fds(self):
        self.recheck()
        return (self.startup_fd,*(folder.fd for folder in self.folders.values()))

    def recheck(self):
        _require(not self.closed and not self.cleanup_failed);self.check_stop()
        for folder in self.folders.values():folder.recheck()
        for (group,name),(fd,before) in self.pins.items():
            _require(before is not None and stamp(os.fstat(fd))==before
                     and stamp(os.stat(name,dir_fd=self.folders[group].fd,follow_symlinks=False))==before)
        if self.startup_fd is not None:
            _require(stamp(os.fstat(self.startup_fd))==self.startup_stamp
                     and stamp(os.stat('startup.json',dir_fd=self.folders['job'].fd,follow_symlinks=False))==self.startup_stamp)

    def _output_inventory(self):
        limits,total_limit=output_limits(self.role)
        folder=self.folders['output'];names=_names(folder.fd,len(limits)+1)
        _require(names<=set(limits))
        inventory={}
        for present in names:
            node=os.stat(present,dir_fd=folder.fd,follow_symlinks=False)
            _require(stat.S_ISREG(node.st_mode) and node.st_nlink==1 and node.st_uid==os.getuid()
                     and stat.S_IMODE(node.st_mode)==0o400 and 0<node.st_size<=limits[present])
            inventory[present]=stamp(node)
        total=sum(item[6] for item in inventory.values())
        _require(total<=total_limit)
        if self.role in PREPARE_ROLES:
            _require(total+sum(i['bytes'] for i in self.manifest['files']['input'].values())<=MAX_COMBINED_BYTES)
        return inventory

    def read_input(self,name,limit):
        """A staged input file through its pinned descriptor, checked against its recorded digest."""
        _require(type(name) is str and name in self.manifest['files']['input'] and type(limit) is int and 0<limit)
        self.recheck();fd,before=self.pins[('input',name)];record=self.manifest['files']['input'][name]
        _require(record['bytes']<=limit)
        raw=os.pread(fd,record['bytes']+1,0)
        _require(len(raw)==record['bytes'] and hashlib.sha256(raw).hexdigest()==record['sha256']
                 and stamp(os.fstat(fd))==before)
        self.recheck();return raw

    def read_output(self,name,limit):
        limits,_=output_limits(self.role)
        _require(type(name) is str and name in limits and type(limit) is int and 0<limit<=limits[name])
        self.recheck();folder=self.folders['output'];inventory=self._output_inventory()
        _require(name in inventory)
        with Folder(folder.path,os.dup(folder.fd)) as out, out.open(name,'rb') as stream:
            before=stamp(os.fstat(stream.fileno()))
            _require(before==inventory[name] and before[6]<=limit)
            chunks=[];size=0
            while block:=stream.read(min(65536,limit+1-size)):
                self.check_stop();size+=len(block);_require(size<=limit);chunks.append(block)
            _require(size==before[6] and stamp(os.fstat(stream.fileno()))==before
                     and stamp(out.lstat(name))==before)
        _require(self._output_inventory()==inventory)
        self.recheck()
        # Current authority may run arbitrary checks; retain the original output
        # evidence across that callback, with no callback after this last check.
        _require(self._output_inventory()==inventory)
        return b''.join(chunks)

    def close(self):
        if self.cleanup_failed:
            raise RuntimeError('Preparation I/O cleanup remains unconfirmed')
        if self.closed:return
        # Keep failed-close ownership visible to the outer registered custodian.
        first=None
        for key,(fd,_) in list(self.pins.items()):
            try:os.close(fd);del self.pins[key]
            except BaseException as error:
                if first is None:first=error
        if self.startup_fd is not None:
            try:os.close(self.startup_fd);self.startup_fd=None
            except BaseException as error:
                if first is None:first=error
        for name,folder in list(self.folders.items()):
            try:folder.close();del self.folders[name]
            except BaseException as error:
                if first is None:first=error
        if first is not None:
            self.cleanup_failed=True
            raise first
        self.closed=True

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
