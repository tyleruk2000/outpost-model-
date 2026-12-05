"""Preparation-only inherited-descriptor I/O; never opens model weights.

The parent retains full ancestor custody/current permission. This child duplicates
only explicitly listed FDs, independently checks linked names/stat/digest and
reopens its trusted cwd ancestry before/after operations. General safefs supplies
nofollow opens and exclusive publication. No path comes from protocol payloads.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
from modellab.downloads.safefs import Folder
from .common import MAX_PREPARED_BYTES, MAX_COMBINED_BYTES, canonical
from .protocol import operation, sha

TOKENISER_FILES = frozenset(('LICENSE','README.md','config.json','generation_config.json',
                            'merges.txt','tokenizer.json','tokenizer_config.json','vocab.json'))
INPUT_FILES = frozenset(('receipt.json','rows.json'))


def _require(condition):
    if not condition: raise ValueError('invalid_owned_preparation_io')


def stamp(node):
    return [node.st_dev,node.st_ino,node.st_mode,node.st_uid,node.st_gid,
            node.st_nlink,node.st_size,node.st_mtime_ns,node.st_ctime_ns]


def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            _require(key not in result);result[key]=value
        return result
    try:
        value=json.loads(raw.decode('utf-8'),object_pairs_hook=pairs,
                         parse_constant=lambda _: _require(False))
        canonical(value)
        return value
    except (ValueError,UnicodeError,RecursionError):
        raise ValueError('invalid_owned_json') from None


def _names(fd, limit):
    names=[]
    with os.scandir(fd) as entries:
        for entry in entries:
            _require(len(names)<limit);names.append(entry.name)
    return set(names)


class OwnedIO:
    def __init__(self, manifest, job_path, *, check_stop=lambda:None):
        self.folders={};self.outputs={};self.closed=False;self.cleanup_failed=False;self.check_stop=check_stop
        try:
            _require(type(manifest) is dict and set(manifest)=={'version','role','operation_id','fds','directories','files'})
            _require(type(manifest['version']) is int and manifest['version']==1
                     and manifest['role'] in ('prepare-train','prepare-heldout') and operation(manifest['operation_id']))
            fds=manifest['fds'];directories=manifest['directories'];files=manifest['files']
            _require(type(fds) is dict and set(fds)=={'job','input','output','model'}
                     and all(type(fd) is int and fd>=0 for fd in fds.values()) and len(set(fds.values()))==4)
            _require(type(directories) is dict and set(directories)==set(fds))
            _require(type(files) is dict and set(files)=={'input','model'}
                     and type(files['input']) is dict and set(files['input'])==INPUT_FILES
                     and type(files['model']) is dict and set(files['model'])==TOKENISER_FILES)
            self.path=Path(os.path.abspath(job_path));self.model_directory=self.path/'model'
            self.manifest=json.loads(canonical(manifest))
            for name,fd in fds.items():
                expected=directories[name]
                _require(type(expected) is list and len(expected)==5 and all(type(n) is int and n>=0 for n in expected))
                node=os.fstat(fd)
                _require(stat.S_ISDIR(node.st_mode) and node.st_uid==os.getuid()
                         and stat.S_IMODE(node.st_mode)&0o077==0 and stamp(node)[:5]==expected)
                self.folders[name]=Folder(self.path if name=='job' else self.path/name,os.dup(fd))
            _require(len({(v[0],v[1]) for v in directories.values()})==4)
            for group in files.values():
                for record in group.values():
                    _require(type(record) is dict and set(record)=={'sha256','bytes','stamp'} and sha(record['sha256'])
                             and type(record['bytes']) is int and 0<=record['bytes']<=64*1024*1024
                             and type(record['stamp']) is list and len(record['stamp'])==9
                             and all(type(n) is int and n>=0 for n in record['stamp']))
                    _require(record['stamp'][6]==record['bytes'])
            _require(sum(r['bytes'] for r in files['input'].values())<=MAX_COMBINED_BYTES)
            self.recheck()
        except BaseException:
            self.close();raise

    def _check_ancestry(self):
        # Search-only ancestor capabilities are sufficient for identity checks.
        # Darwin's strict guard denies ancestor directory reads/listing; never
        # broaden the profile to make an O_RDONLY walk work. Keep Folder for the
        # explicitly inherited leaf capabilities instead.
        flags=getattr(os,'O_SEARCH',os.O_RDONLY)|os.O_DIRECTORY|os.O_NOFOLLOW
        held=[];failure=None
        try:
            fd=os.open('/',flags);held.append((fd,None,'/',stamp(os.fstat(fd))[:5]))
            for name in self.path.parts[1:]:
                parent=fd;fd=os.open(name,flags,dir_fd=parent)
                held.append((fd,parent,name,stamp(os.fstat(fd))[:5]))
            _require(stamp(os.fstat(fd))[:5]==self.manifest['directories']['job'])
            for current,parent,name,before in held:
                _require(stamp(os.fstat(current))[:5]==before
                         and stamp(os.stat(name,dir_fd=parent,follow_symlinks=False))[:5]==before)
        finally:
            # Pop before attempting close: even an uncertain close is never
            # retried against a potentially recycled descriptor number.
            while held:
                current,*_=held.pop()
                try:os.close(current)
                except BaseException as error:
                    self.cleanup_failed=True
                    if failure is None:failure=error
            if failure is not None:raise failure

    def recheck(self):
        _require(not self.closed and not self.cleanup_failed);self.check_stop()
        self._check_ancestry()
        job=self.folders['job']
        for name,folder in self.folders.items():
            _require(stamp(folder.stat())[:5]==self.manifest['directories'][name])
            if name!='job':
                node=job.lstat(name)
                _require(node is not None and stamp(node)[:5]==self.manifest['directories'][name])
        for name,record in self.outputs.items():
            node=self.folders['output'].lstat(name)
            _require(node is not None and stamp(node)==record['stamp'])
        for group,records in self.manifest['files'].items():
            folder=self.folders[group]
            _require(_names(folder._fd,len(records)+1)==set(records))
            for name,record in records.items():
                node=folder.lstat(name)
                _require(node is not None and stat.S_ISREG(node.st_mode) and node.st_nlink==1
                         and node.st_uid==os.getuid() and stat.S_IMODE(node.st_mode)&0o377==0
                         and stamp(node)==record['stamp'])

    def _read(self, group, name, limit):
        _require(group in ('input','model') and name in self.manifest['files'][group])
        _require(type(limit) is int and 0<limit<=64*1024*1024)
        self.recheck();record=self.manifest['files'][group][name]
        _require(record['bytes']<=limit)
        with self.folders[group].open(name,'rb') as stream:
            _require(stamp(os.fstat(stream.fileno()))==record['stamp'])
            chunks=[];total=0;digest=hashlib.sha256()
            while block:=stream.read(min(65536,limit+1-total)):
                self.check_stop();total+=len(block);_require(total<=limit)
                chunks.append(block);digest.update(block)
            _require(total==record['bytes'] and digest.hexdigest()==record['sha256']
                     and stamp(os.fstat(stream.fileno()))==record['stamp'])
        self.recheck();return b''.join(chunks)

    def read_input(self,name,limit):return self._read('input',name,limit)

    def verify_snapshot(self):
        for name in sorted(TOKENISER_FILES):self._read('model',name,64*1024*1024)
        self.recheck()

    def write_output(self,name,raw):
        # This preparation component cannot write checkpoints or training output.
        limits={'preparation.json':MAX_PREPARED_BYTES,'close.json':262144}
        _require(type(name) is str and name in limits and name not in self.outputs
                 and type(raw) is bytes and 0<len(raw)<=limits[name])
        output_bytes=sum(item['bytes'] for item in self.outputs.values())+len(raw)
        _require(output_bytes<=MAX_PREPARED_BYTES)
        input_bytes=sum(r['bytes'] for r in self.manifest['files']['input'].values())
        _require(input_bytes+output_bytes<=MAX_COMBINED_BYTES)
        self.recheck();out=self.folders['output'];temporary='.'+name+'.writing'
        _require(_names(out._fd,3)==set(self.outputs))
        created=False
        try:
            with out.open(temporary,'xb',permissions=0o600) as stream:
                created=True
                for start in range(0,len(raw),65536):
                    self.check_stop();stream.write(raw[start:start+65536])
                stream.flush();os.fchmod(stream.fileno(),0o400)
                os.fsync(stream.fileno())
                before=stamp(os.fstat(stream.fileno()))
            self.recheck();self.check_stop()
            _require(stamp(out.lstat(temporary))==before)
            out.rename_exclusive(temporary,out,name);created=False;out.fsync(strict=True)
            with out.open(name,'rb') as stream:
                node=os.fstat(stream.fileno())
                _require(stamp(node)[:8]==before[:8])
            self.outputs[name]={'bytes':len(raw),'stamp':stamp(node)}
            self.recheck();self.check_stop()
        finally:
            if created:out.unlink(temporary)

    def close(self):
        if self.cleanup_failed:
            raise RuntimeError('Preparation I/O cleanup remains unconfirmed')
        if self.closed:return
        # Each descriptor is our duplicate; never close the caller's originals.
        first=None
        for folder in self.folders.values():
            try:folder.close()
            except BaseException as error:
                if first is None:first=error
        if first is not None:
            self.cleanup_failed=True
            raise first
        self.closed=True

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
