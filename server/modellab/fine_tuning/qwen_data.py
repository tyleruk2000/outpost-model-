"""Bounded own-example parsing and immutable owned inputs; no native imports."""
from dataclasses import dataclass
import hashlib
import json
from pydantic import ValidationError
from . import qwen_contracts as c


class ExamplesError(ValueError):
    """A private-safe location/code; never include raw values in errors."""
    def __init__(self,code,line=0,field=''):
        self.code,self.line,self.field=code,line,field
        super().__init__(f'{code} (line {line}, field {field})')


def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ExamplesError('duplicate_key')
            result[key]=value
        return result
    try:return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ExamplesError('nonfinite')))
    except (ValueError,UnicodeError,RecursionError):raise ExamplesError('invalid_json') from None


@dataclass(frozen=True)
class ExamplesDocument:
    rows:tuple
    content_revision:str
    split_revision:str
    order_revision:str
    @property
    def counts(self):return c.SplitCounts(**{split:sum(row.split==split for row in self.rows) for split in ('train','validation','final')})
    @property
    def recipe_compatible(self):return self.counts.train<=c.MAX_TRAIN_ROWS
    def require_recipe(self):
        if not self.recipe_compatible:raise ExamplesError('training_rows_exceed_recipe_edit_and_reimport_at_most_12')


def parse_examples(raw:bytes)->ExamplesDocument:
    if type(raw) is not bytes or not raw or len(raw)>c.MAX_UPLOAD:raise ExamplesError('upload_byte_limit')
    if raw.startswith(b'\xef\xbb\xbf'):raise ExamplesError('bom_refused')
    try:text=raw.decode('utf-8')
    except UnicodeError:raise ExamplesError('invalid_utf8') from None
    rows=[];ids=set();families={};prompts={}
    for line_number,line in enumerate(text.split('\n'),1):
        if not line.strip():continue
        if len(rows)==c.MAX_ROWS:raise ExamplesError('row_limit',line_number)
        try:row=c.ExampleRow.model_validate(strict_json(line))
        except (ValueError,UnicodeError,ValidationError):raise ExamplesError('invalid_row',line_number) from None
        if row.id in ids:raise ExamplesError('duplicate_id',line_number,'id')
        if row.family in families and families[row.family]!=row.split:raise ExamplesError('family_split_leak',line_number,'family')
        prompt=c.digest(row.messages()[:2])
        if prompt in prompts and prompts[prompt]!=row.split:raise ExamplesError('prompt_split_leak',line_number)
        ids.add(row.id);families[row.family]=row.split;prompts[prompt]=row.split;rows.append(row)
    if {row.split for row in rows}!={'train','validation','final'}:raise ExamplesError('three_nonempty_splits_required')
    return ExamplesDocument(tuple(rows),hashlib.sha256(raw).hexdigest(),c.digest([(r.id,r.family,r.split) for r in rows]),c.digest([r.id for r in rows]))


# All entry-point I/O belongs to the real shared worker's non-heavy lease.
# The writer stays strongly registered if closing any held handle fails.
from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import stat
import threading
from uuid import uuid4
from .gpt2_assets import HeldDirectory, stamp
from modellab.downloads.safefs import Folder

DATA_LOCK=threading.RLock()
MAX_IMPORTS=1024
# How many reads hold each set open now, by examples_id. A read is counted from when it
# opens the files under DATA_LOCK until it ends, so a deletion of one set, which checks this
# under DATA_LOCK, is refused only by a read of that set (lab-cr4).
_READING={}
_READING_LOCK=threading.Lock()


def reading(examples_id)->bool:
    """Whether a read holds this set open now."""
    with _READING_LOCK:return _READING.get(examples_id,0)>0


def _count_read(examples_id,step):
    with _READING_LOCK:
        left=_READING.get(examples_id,0)+step
        if left>0:_READING[examples_id]=left
        else:_READING.pop(examples_id,None)


class _Scope:
    def __init__(self,data_dir,lease,stop,worker,operation_id):
        self.data_dir=Path(data_dir);self.lease=lease;self.stop=stop
        self.worker=worker;self.operation_id=operation_id
        self.held=ExitStack();self.settled=False;self.root=None;self.cleanup_failed=False
    def __call__(self):
        if self.settled:raise ValueError('Import ownership ended')
        from modellab.training.auxiliary import AuxiliaryLease
        if (type(self.lease) is not AuxiliaryLease or self.lease.worker is not self.worker
                or self.lease.heavy is not False or self.lease.custody is not None
                or self.lease.operation_id!=self.operation_id
                or Path(self.worker.data_dir)!=self.data_dir):
            raise PermissionError('Exact active import ownership required')
        self.stop();self.lease.assert_active()
        if self.root is not None:self.root.recheck()
    def close(self):
        if self.cleanup_failed:raise RuntimeError('Import I/O cleanup remains unconfirmed')
        try:self.held.close()
        except BaseException:
            self.cleanup_failed=True
            raise
        self.settled=True


def _folder(scope,path):
    scope()
    return scope.held.enter_context(HeldDirectory(path))


def _roots(scope):
    parent=_folder(scope,scope.data_dir)
    result=[]
    for name in ('qwen-examples','qwen-examples-work'):
        try:os.mkdir(name,0o700,dir_fd=parent.fd)
        except FileExistsError:pass
        parent.recheck();result.append(_folder(scope,scope.data_dir/name))
    return result


def _names(folder,limit=MAX_IMPORTS):
    result=[]
    with os.scandir(folder.fd) as entries:
        for entry in entries:
            if len(result)==limit:raise ExamplesError('owned_import_inventory_limit')
            result.append(entry.name)
    folder.recheck();return result


class _Pinned:
    def __init__(self,scope,folder,name,limit):
        scope();self.scope,self.folder,self.name,self.limit=scope,folder,name,limit
        self.fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=folder.fd)
        scope.held.callback(os.close,self.fd)
        node=os.fstat(self.fd)
        if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1 or node.st_size>limit:raise ExamplesError('owned_file_bound')
        self.stamp=stamp(node);self.recheck()
    def recheck(self):
        self.scope();self.folder.recheck()
        if stamp(os.fstat(self.fd))!=self.stamp or stamp(os.stat(self.name,dir_fd=self.folder.fd,follow_symlinks=False))!=self.stamp:
            raise ExamplesError('owned_file_changed')
    def read(self,check=lambda:None):
        self.recheck();parts=[];offset=0
        while True:
            check();self.recheck()
            block=os.pread(self.fd,min(65536,self.limit+1-offset),offset)
            if not block:break
            parts.append(block);offset+=len(block)
            if offset>self.limit:raise ExamplesError('owned_file_grew')
        self.recheck();check()
        if offset!=self.stamp[6]:raise ExamplesError('owned_file_changed')
        return b''.join(parts)


def _write(scope,folder,name,raw,limit):
    scope();folder.recheck()
    if len(raw)>limit:raise ExamplesError('owned_write_bound')
    fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400,dir_fd=folder.fd)
    try:
        view=memoryview(raw)
        while view:
            scope();folder.recheck();view=view[os.write(fd,view[:65536]):]
        os.fsync(fd);scope();folder.recheck()
    finally:os.close(fd)


def _manifest(scope,examples_id):
    import re
    if not isinstance(examples_id,str) or not re.fullmatch(r'examples_[0-9a-f]{32}',examples_id):raise ExamplesError('examples_id')
    folder=_folder(scope,scope.data_dir/'qwen-examples'/examples_id)
    if set(_names(folder,4))!={'raw.jsonl','rows.json','manifest.json','permission.json'}:raise ExamplesError('owned_file_inventory')
    pin=_Pinned(scope,folder,'manifest.json',16384);value=strict_json(pin.read())
    keys={'version','examples_id','operation_id','request_revision','content_revision','rows_revision','split_revision','order_revision','effective_private','display_name','counts','total','revision'}
    if not isinstance(value,dict) or set(value)!=keys or type(value['version']) is not int or value['version']!=1 or value['examples_id']!=examples_id:
        raise ExamplesError('manifest_identity')
    if c.digest({k:v for k,v in value.items() if k!='revision'})!=value['revision']:raise ExamplesError('manifest_revision')
    c.SplitCounts.model_validate(value['counts'])
    if type(value['effective_private']) is not bool:raise ExamplesError('privacy_identity')
    return folder,pin,value


def _permission(scope,folder,manifest):
    pin=_Pinned(scope,folder,'permission.json',4096);value=strict_json(pin.read())
    if (not isinstance(value,dict) or set(value)!={'version','examples_id','revision','authorised','epoch'}
            or type(value['version']) is not int or value['version']!=1
            or value['examples_id']!=manifest['examples_id'] or value['revision']!=manifest['revision']
            or type(value['authorised']) is not bool or not isinstance(value['epoch'],str) or len(value['epoch'])!=32):
        raise ExamplesError('permission_identity')
    if not value['authorised']:raise PermissionError('Examples permission revoked')
    return pin,c.digest(value)


def _info(manifest,permission_revision):
    compatible=manifest['counts']['train']<=c.MAX_TRAIN_ROWS
    warnings=['unknown_base_training_overlap','family_labels_do_not_prove_independence']
    if not compatible:warnings.append('training_rows_exceed_recipe')
    return c.ExamplesInfo(examples_id=manifest['examples_id'],revision=manifest['revision'],content_revision=manifest['content_revision'],split_revision=manifest['split_revision'],order_revision=manifest['order_revision'],permission_revision=permission_revision,display_name='Private examples' if manifest['effective_private'] else manifest['display_name'],effective_private=manifest['effective_private'],counts=c.SplitCounts.model_validate(manifest['counts']),total=manifest['total'],recipe_compatible=compatible,warnings=tuple(warnings))


@dataclass(frozen=True)
class ExamplesAccess:
    scope:_Scope
    examples_id:str
    revision:str
    confirm_private:bool
    permission_revision:str
    manifest_pin:_Pinned
    permission_pin:_Pinned
    manifest:dict
    folder:HeldDirectory
    def recheck(self):
        self.scope();self.manifest_pin.recheck()
        try:self.permission_pin.recheck()
        except (ValueError,OSError):raise PermissionError('Examples permission changed') from None
        if self.manifest['effective_private'] and not self.confirm_private:raise PermissionError('Explicit private acknowledgement required')


def _access(scope,examples_id,revision,confirm_private):
    if type(confirm_private) is not bool:raise PermissionError('Explicit private acknowledgement required')
    folder,manifest_pin,manifest=_manifest(scope,examples_id)
    if manifest['revision']!=revision:raise ExamplesError('stale_examples_revision')
    if manifest['effective_private'] and not confirm_private:raise PermissionError('Explicit private acknowledgement required')
    permission_pin,permission_revision=_permission(scope,folder,manifest)
    value=ExamplesAccess(scope,examples_id,revision,confirm_private,permission_revision,manifest_pin,permission_pin,manifest,folder)
    value.recheck();return value


class OwnedExamples:
    """Held original/canonical evidence with current operation-scoped authority."""
    def __init__(self,access):
        access.recheck();self.access=access;self.closed=False
        self.raw=_Pinned(access.scope,access.folder,'raw.jsonl',c.MAX_UPLOAD)
        self.canonical=_Pinned(access.scope,access.folder,'rows.json',c.MAX_CANONICAL)
        raw=self.raw.read(access.recheck);encoded=self.canonical.read(access.recheck)
        document=parse_examples(raw);value=[r.model_dump(mode='json') for r in document.rows]
        if (document.content_revision!=access.manifest['content_revision'] or c.canonical(value)!=encoded
                or hashlib.sha256(encoded).hexdigest()!=access.manifest['rows_revision']
                or document.split_revision!=access.manifest['split_revision'] or document.order_revision!=access.manifest['order_revision']
                or document.counts.model_dump()!=access.manifest['counts'] or len(document.rows)!=access.manifest['total']):
            raise ExamplesError('owned_content_revision')
        self._document=document;self.recheck()
    @property
    def document(self):self.recheck();return self._document
    @property
    def info(self):self.recheck();return _info(self.access.manifest,self.access.permission_revision)
    def recheck(self):
        if self.closed:raise ExamplesError('owned_reader_closed')
        self.access.recheck();self.raw.recheck();self.canonical.recheck();self.access.recheck()
    def page(self,offset=0,limit=16):
        c.ReadRequest(expected_revision=self.access.revision,operation_id=self.access.scope.lease.operation_id,offset=offset,limit=limit)
        self.recheck();end=min(offset+limit,len(self._document.rows))
        value=c.ExamplesPage(info=self.info,offset=offset,rows=self._document.rows[offset:end],next_offset=end if end<len(self._document.rows) else None)
        if len(c.canonical(value.model_dump(mode='json')))>262144:raise ExamplesError('page_byte_limit')
        self.recheck();return value
    def close(self):self.closed=True
    def __enter__(self):self.recheck();return self
    def __exit__(self,*_):self.close()


def read_examples(data_dir,examples_id,expected_revision,access)->OwnedExamples:
    if type(access) is not ExamplesAccess or access.scope.data_dir!=Path(data_dir) or access.examples_id!=examples_id or access.revision!=expected_revision:
        raise PermissionError('Exact current examples authority required')
    access.recheck();return OwnedExamples(access)


def import_examples(data_dir,raw,request:c.ImportRequest,check_stop)->c.ExamplesInfo:
    if type(request) is not c.ImportRequest:raise ExamplesError('strict_import_request')
    request=c.ImportRequest.model_validate(request.model_dump())
    if request.private and not request.confirm_private:raise PermissionError('Explicit private acknowledgement required')
    if type(check_stop) is not _Scope or check_stop.data_dir!=Path(data_dir) or check_stop.lease.operation_id!=request.operation_id:
        raise PermissionError('Exact import ownership required')
    scope=check_stop;scope();document=parse_examples(raw)
    examples_id='examples_'+request.operation_id.replace('-','')
    fingerprint=c.digest(dict(request=request.model_dump(mode='json'),content=document.content_revision))
    with DATA_LOCK:
        owned,work=_roots(scope)
        existing_names=_names(owned)
        if examples_id in existing_names:
            access=_access(scope,examples_id,_manifest(scope,examples_id)[2]['revision'],request.confirm_private)
            if access.manifest['request_revision']!=fingerprint:raise ExamplesError('operation_conflict')
            with read_examples(data_dir,examples_id,access.revision,access) as existing:return existing.info
        if len(existing_names)>=MAX_IMPORTS:raise ExamplesError('owned_import_inventory_limit')
        if request.operation_id in _names(work):raise ExamplesError('interrupted_import_requires_new_operation')
        os.mkdir(request.operation_id,0o700,dir_fd=work.fd);work.recheck()
        staged=_folder(scope,scope.data_dir/'qwen-examples-work'/request.operation_id)
        encoded=c.canonical([r.model_dump(mode='json') for r in document.rows])
        manifest=dict(version=1,examples_id=examples_id,operation_id=request.operation_id,request_revision=fingerprint,content_revision=document.content_revision,rows_revision=hashlib.sha256(encoded).hexdigest(),split_revision=document.split_revision,order_revision=document.order_revision,effective_private=request.private,display_name='Private examples' if request.private else request.display_name,counts=document.counts.model_dump(),total=len(document.rows))
        manifest['revision']=c.digest(manifest)
        permission=dict(version=1,examples_id=examples_id,revision=manifest['revision'],authorised=True,epoch=uuid4().hex)
        _write(scope,staged,'raw.jsonl',raw,c.MAX_UPLOAD)
        _write(scope,staged,'rows.json',encoded,c.MAX_CANONICAL)
        _write(scope,staged,'permission.json',c.canonical(permission),4096)
        _write(scope,staged,'manifest.json',c.canonical(manifest),16384)
        scope();staged.recheck();work.recheck();owned.recheck();os.fsync(staged.fd)
        # Exclusive rename publishes the complete immutable directory only.
        with Folder(work.path,os.dup(work.fd)) as source,Folder(owned.path,os.dup(owned.fd)) as target:
            scope();source.rename_exclusive(request.operation_id,target,examples_id);os.fsync(owned.fd)
        scope();owned.recheck()
        access=_access(scope,examples_id,manifest['revision'],request.confirm_private)
        with read_examples(data_dir,examples_id,manifest['revision'],access) as result:return result.info


class ExamplesService:
    """Explicit import/read ownership using the existing TrainingWorker factory."""
    def __init__(self,worker):
        from modellab.training.worker import TrainingWorker
        if type(worker) is not TrainingWorker:
            raise TypeError('Concrete TrainingWorker required')
        self.worker=worker;self.data_dir=Path(worker.data_dir)
        self._worker=worker;self._data_dir=self.data_dir
    @contextmanager
    def operation(self,operation_id,check_stop=lambda:None):
        # No pending native ticket or heavy model slot: import owns only I/O.
        from modellab.training.auxiliary import job
        if (self.worker is not self._worker or Path(self.data_dir)!=self._data_dir
                or Path(self.worker.data_dir)!=self._data_dir):
            raise PermissionError('Import worker or data root changed')
        with job(self.worker,operation_id=operation_id,kind='import',check_stop=check_stop) as lease:
            scope=_Scope(self._data_dir,lease,check_stop,self._worker,operation_id)
            try:
                scope()
                lease.register_owner(scope,lambda:scope.settled)
                scope.root=scope.held.enter_context(HeldDirectory(self.data_dir))
                yield scope
            finally:
                scope.close();lease.confirm_teardown()
    def import_bytes(self,raw,request,*,check_stop=lambda:None):
        if request.private and not request.confirm_private:raise PermissionError('Explicit private acknowledgement required')
        with self.operation(request.operation_id,check_stop) as scope:return import_examples(self.data_dir,raw,request,scope)
    @contextmanager
    def read(self,examples_id,expected_revision,*,confirm_private,operation_id,check_stop=lambda:None):
        # The scan lease is registered first, then the files are opened under DATA_LOCK, the
        # lock a deletion of one set holds while it checks `reading` and removes
        # (deletion_model_kinds.py qwen-example-set). A read that started first makes the
        # deletion refuse; one that starts during a removal waits, then finds the set gone.
        # The lock is not held while the caller reads: a job keeps its reader open on
        # another thread, and its count keeps this set's deletion refused until it ends.
        with self.operation(operation_id,check_stop) as scope:
            with DATA_LOCK:
                _count_read(examples_id,1)
                try:
                    access=_access(scope,examples_id,expected_revision,confirm_private)
                    owned=read_examples(self.data_dir,examples_id,expected_revision,access)
                except BaseException:
                    _count_read(examples_id,-1);raise
            try:
                with owned:yield owned
            finally:_count_read(examples_id,-1)
    def list_examples(self):
        result=[]
        # Under DATA_LOCK, so the listing never reads a set a deletion is removing; a hidden name
        # is a removal cut short (deletion.STAGED), finished at the next start, not a set.
        with self.operation(str(uuid4())) as scope,DATA_LOCK:
            root=Path(self.data_dir)/'qwen-examples'
            if not root.exists():return []
            owned=_folder(scope,root)
            for name in sorted(_names(owned)):
                if name.startswith('.'):continue
                folder,_,manifest=_manifest(scope,name)
                try:_,revision=_permission(scope,folder,manifest)
                except PermissionError:continue
                result.append(_info(manifest,revision))
            return result
    def revoke(self,examples_id):
        with self.operation(str(uuid4())) as scope,DATA_LOCK:
            folder,_,manifest=_manifest(scope,examples_id)
            value=dict(version=1,examples_id=examples_id,revision=manifest['revision'],authorised=False,epoch=uuid4().hex)
            name='.permission-'+uuid4().hex
            _write(scope,folder,name,c.canonical(value),4096)
            scope();folder.recheck();os.replace(name,'permission.json',src_dir_fd=folder.fd,dst_dir_fd=folder.fd);os.fsync(folder.fd)
