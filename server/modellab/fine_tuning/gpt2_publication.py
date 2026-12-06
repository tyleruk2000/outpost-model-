"""Exclusive per-step GPT-2 publication and exact process-interruption recovery.

Adapted from the reviewed OwnedPublication descriptor/journal/link algorithm in
examples/standard_tools/gpt2_tuning/publication.py; that proof remains unchanged.
This module grants neither permission nor process ownership. The live run lease
must attest real settlement; callers retain it through the final index commit.
"""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

from modellab import retention_runtime, storage
from modellab.downloads.safefs import CompletedFile, Folder
from . import gpt2_checkpoint as checkpoint
from modellab.training.gpt2_ownership import SegmentSettlement

MAX_RECORD=65536
MAX_INDEX=65536
MAX_CONFIG=262144
_INDEX='index.json'
_OP=re.compile('[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}')
_ACTIVE=set()


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
def digest(value):return hashlib.sha256(canonical(value)).hexdigest()
def _exact(value,keys):
    if not isinstance(value,dict) or set(value)!=set(keys):raise ValueError('Publication record fields differ')
def _sha(value):
    if not isinstance(value,str) or not re.fullmatch('[0-9a-f]{64}',value):raise ValueError('Invalid publication digest')
def _operation(value):
    if not isinstance(value,str) or not _OP.fullmatch(value):raise ValueError('Invalid publication operation')
def _id(folder):
    node=folder.stat();return [node.st_dev,node.st_ino]
def _stamp(node):return [node.st_dev,node.st_ino,node.st_size,node.st_mtime_ns,node.st_ctime_ns]


def _json(raw):
    def pairs(items):
        result={}
        for k,v in items:
            if k in result:raise ValueError('Duplicate publication key')
            result[k]=v
        return result
    try:value=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite publication value')))
    except (RecursionError,UnicodeError,json.JSONDecodeError) as error:raise ValueError('Invalid publication JSON') from error
    pending=[(value,0)];count=0
    while pending:
        item,depth=pending.pop();count+=1
        if depth>16 or count>10000:raise ValueError('Publication metadata structure bound')
        if isinstance(item,dict):pending.extend((v,depth+1) for v in item.values())
        elif isinstance(item,list):pending.extend((v,depth+1) for v in item)
    return value


def _read_record(folder,name,limit=MAX_RECORD,*,require_canonical=True):
    pin=CompletedFile.capture(folder,name)
    if pin.size>limit:raise ValueError('Publication record byte bound')
    with pin.open() as stream:
        raw=stream.read(limit+1)
        if len(raw)>limit:raise ValueError('Publication record byte bound')
    if len(raw)!=pin.size:raise ValueError('Publication record changed')
    value=_json(raw)
    if require_canonical and canonical(value)!=raw:raise ValueError('Publication record bytes changed')
    return value,pin


def _exclusive_record(folder,name,value):
    raw=canonical(value)
    if len(raw)>MAX_RECORD:raise ValueError('Publication journal byte bound')
    with folder.open(name,'xb',permissions=0o600) as stream:
        stream.write(raw);stream.flush();os.fsync(stream.fileno())
    folder.fsync(strict=True)


def _pin_written_record(scope,folder,name,expected):
    # A final index references these exact journal bytes, not whichever bytes
    # happen to exist after the write. Retain their identities through commit.
    value,pin=_read_record(folder,name)
    if canonical(value)!=canonical(expected):raise ValueError('Publication journal changed after write')
    scope.file_pins.append((folder,name,pin))
    scope.recheck()


def _write_index(folder,value,*,previous,before_commit=lambda:None):
    raw=canonical(value)
    if len(raw)>MAX_INDEX:raise ValueError('Checkpoint index byte bound')
    name='.index-'+uuid4().hex+'.tmp';created=None
    try:
        with folder.open(name,'xb',permissions=0o600) as stream:
            created=_stamp(os.fstat(stream.fileno()))[:2]
            stream.write(raw);stream.flush();os.fsync(stream.fileno())
        if previous is None:
            if folder.lstat(_INDEX) is not None:raise ValueError('Checkpoint index appeared')
        else:previous.check(folder.lstat(_INDEX))
        before_commit()
        os.replace(name,_INDEX,src_dir_fd=folder._fd,dst_dir_fd=folder._fd)
        folder.fsync(strict=True)
        return CompletedFile.capture(folder,_INDEX)
    finally:
        node=folder.lstat(name)
        if node is not None and _stamp(node)[:2]==created:folder.unlink(name)


def _names(folder):
    names=[]
    with os.scandir(folder._fd) as entries:
        for entry in entries:
            names.append(entry.name)
            if len(names)>128:raise ValueError('Checkpoint directory entry bound')
    return names


def _record(value,identity):
    fields=('run_id','operation_id','step','sha256','length','identity_revision','revision')
    _exact(value,fields);_operation(value['operation_id'])
    if value['run_id']!=identity['run_id'] or value['identity_revision']!=digest(identity):raise ValueError('Saved state identity differs')
    if type(value['step']) is not int or not 0<=value['step']<=identity['goal']:raise ValueError('Saved cursor differs')
    if type(value['length']) is not int or not 8<value['length']<=checkpoint.MAX_CHECKPOINT:raise ValueError('Saved byte bound')
    _sha(value['sha256']);_sha(value['revision'])
    if value['revision']!=digest({k:v for k,v in value.items() if k!='revision'}):raise ValueError('Saved receipt revision differs')
    return checkpoint.SavedGpt2Step(**value)


def _index(identity,committed=(),pending=None):
    body={'version':1,'run_id':identity['run_id'],'identity_revision':digest(identity),'committed':list(committed),'pending':pending}
    return {**body,'revision':digest(body)}


def _validate_index(value,identity):
    _exact(value,('version','run_id','identity_revision','committed','pending','revision'))
    if type(value['version']) is not int or value['version']!=1 or value['run_id']!=identity['run_id'] or value['identity_revision']!=digest(identity):
        raise ValueError('Checkpoint index identity differs')
    if value['revision']!=digest({k:v for k,v in value.items() if k!='revision'}):raise ValueError('Checkpoint index revision differs')
    records=value['committed']
    if not isinstance(records,list) or len(records)>identity['goal']+1:raise ValueError('Checkpoint count bound')
    operations=set()
    for step,record in enumerate(records):
        item=_record(record,identity)
        if item.step!=step or item.operation_id in operations:raise ValueError('Checkpoint sequence differs')
        operations.add(item.operation_id)
    pending=value['pending']
    if pending is not None:
        _exact(pending,('step','operation_id','begin_revision'))
        _operation(pending['operation_id']);_sha(pending['begin_revision'])
        if type(pending['step']) is not int or pending['step']!=len(records) or pending['step']>identity['goal'] or pending['operation_id'] in operations:
            raise ValueError('Pending checkpoint sequence differs')
    return value


_GUARD_KEYS=('outside_read_refused','outside_write_refused','network_refused')


def _evidence(value,identity,operation_id,*,fresh=False):
    """Version 2 records the child's confirmed sandbox check (`guard`); version 1,
    written before that was recorded, is still read back but never newly published."""
    fields=('version','run_id','operation_id','source_revision','guard_revision','profile_revision','pid','process_created_at',
            'child_exit_confirmed','return_code','lock_released','watchdog_joined','constructor_complete','stop_reason','session_budget','supervisor_revision')
    version=value.get('version') if isinstance(value,dict) else None
    if type(version) is not int or version not in ((2,) if fresh else (1,2)):raise ValueError('Settlement operation differs')
    _exact(value,fields+(('guard',) if version==2 else ()))
    if version==2:
        guard=value['guard'];_exact(guard,_GUARD_KEYS)
        if any(guard[key] is not True for key in _GUARD_KEYS):raise ValueError('Segment sandbox check differs')
    if value['run_id']!=identity['run_id'] or value['operation_id']!=operation_id:
        raise ValueError('Settlement operation differs')
    if value['source_revision']!=identity['source_revision'] or value['guard_revision']!=identity['guard_revision']:
        raise ValueError('Settlement execution differs')
    for field in ('profile_revision','supervisor_revision'):_sha(value[field])
    if type(value['pid']) is not int or value['pid']<=0:raise ValueError('Settlement process differs')
    created=value['process_created_at']
    if type(created) not in (int,float) or not math.isfinite(created) or created<=0:raise ValueError('Settlement process identity differs')
    if any(value[k] is not True for k in ('child_exit_confirmed','lock_released','watchdog_joined','constructor_complete')):
        raise ValueError('Segment cleanup is unconfirmed')
    if type(value['return_code']) is not int or value['return_code']!=0 or value['stop_reason'] is not None:
        raise ValueError('Segment did not finish cleanly')
    budget=value['session_budget'];_exact(budget,('session_id','started_monotonic','deadline_monotonic'))
    if not isinstance(budget['session_id'],str) or not re.fullmatch('[0-9a-f]{32}',budget['session_id']):raise ValueError('Session identity differs')
    start,end=budget['started_monotonic'],budget['deadline_monotonic']
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in (start,end)) or not 0<=start<end<=start+900:
        raise ValueError('Settlement session bound')
    if len(canonical(value))>MAX_RECORD:raise ValueError('Settlement evidence bound')
    return value


@contextmanager
def _run_folder(store,run_id):
    with retention_runtime.reader_folder(store.root.parent,'runs',run_id) as held:
        if held is not None:yield held
        else:
            with Folder.anchored(store.root.parent.resolve()/'runs'/run_id) as folder:yield folder


class _Scope:
    def __init__(self,store,run,identity=None,*,create=False):
        self.held=ExitStack();self.step_folders=[];self.file_pins=[]
        try:
            if not isinstance(run.id,str) or not re.fullmatch('[0-9a-f]{12}',run.id):raise ValueError('Invalid run')
            self.run=self.held.enter_context(_run_folder(store,run.id))
            raw,self.config_pin=_read_record(self.run,'config.json',MAX_CONFIG,require_canonical=False)
            if (not isinstance(raw,dict) or not isinstance(raw.get('config'),dict)
                    or not isinstance(getattr(run,'config',None),dict) or getattr(run,'kind',None)!='gpt2_lora'
                    or canonical(raw['config'])!=canonical(run.config)):
                raise ValueError('Authorised immutable run config changed')
            product=raw['config']['gpt2_product'];_exact(product,('version','identity','effective_private','start_operation_id'))
            checkpoint.validate_identity(product['identity']);_operation(product['start_operation_id'])
            if (type(product['version']) is not int or product['version']!=1 or type(product['effective_private']) is not bool
                    or raw['id']!=run.id or raw['kind']!='gpt2_lora' or product['identity']['run_id']!=run.id
                    or raw['config']['steps']!=product['identity']['goal']
                    or raw['config'].get('checkpoint_location_id','local')!='local'):
                raise ValueError('Immutable GPT-2 run differs')
            self.identity=product['identity']
            if identity is not None and canonical(identity)!=canonical(self.identity):raise ValueError('Run lineage changed')
            self.config_version=_stamp(self.run.lstat('config.json'))
            self.config_sha=self.config_pin.sha256(65536,lambda _:None)
            self.gpt2=self.held.enter_context(self.run.folder('gpt2'));self.gpt2_id=_id(self.gpt2)
            self.folder=None;self.folder_id=None;self.index_pin=None
            if self.gpt2.lstat('checkpoints') is None:
                if create:self.gpt2.mkdir('checkpoints')
                else:self.index=_index(self.identity);return
            self.folder=self.held.enter_context(self.gpt2.folder('checkpoints'));self.folder_id=_id(self.folder)
            if self.folder.lstat(_INDEX) is None:self.index=_index(self.identity)
            else:
                self.index,self.index_pin=_read_record(self.folder,_INDEX,MAX_INDEX)
                _validate_index(self.index,self.identity)
            self.recheck()
        except BaseException:self.close();raise

    def step(self,step):
        folder=self.held.enter_context(self.folder.folder(f'step_{step}'))
        self.step_folders.append((step,folder,_id(folder)))
        return folder

    def recheck(self):
        self.config_pin.check(self.run.lstat('config.json'))
        with self.config_pin.open():pass
        if _stamp(self.run.lstat('gpt2'))[:2]!=self.gpt2_id:raise ValueError('GPT-2 directory replaced')
        if self.folder is not None:
            if _stamp(self.gpt2.lstat('checkpoints'))[:2]!=self.folder_id:raise ValueError('Checkpoints directory replaced')
            if self.index_pin is not None:self.index_pin.check(self.folder.lstat(_INDEX))
            elif self.folder.lstat(_INDEX) is not None:raise ValueError('Checkpoint index appeared')
            for folder,name,pin in self.file_pins:pin.check(folder.lstat(name))
            for step,folder,identity in self.step_folders:
                node=self.folder.lstat(f'step_{step}')
                if node is None or not stat.S_ISDIR(node.st_mode) or _stamp(node)[:2]!=identity or _id(folder)!=identity:
                    raise ValueError('Checkpoint step directory replaced')

    def write_index(self,value,*,check_stop=lambda:None):
        def before_commit():
            check_stop();self.recheck()
        before_commit()
        self.index_pin=_write_index(self.folder,value,previous=self.index_pin,before_commit=before_commit)
        self.index=value;self.recheck();check_stop()

    def layout(self):
        if self.folder is None:return []
        expected={f'step_{r["step"]}' for r in self.index['committed']}
        if self.index['pending'] is not None:expected.add(f'step_{self.index["pending"]["step"]}')
        extra=[]
        for name in _names(self.folder):
            if name==_INDEX:continue
            if re.fullmatch(r'\.index-[0-9a-f]{32}\.tmp',name):
                node=self.folder.lstat(name)
                if not stat.S_ISREG(node.st_mode) or node.st_nlink!=1 or node.st_size>MAX_INDEX:raise ValueError('Index scratch file differs')
                continue
            if name not in expected:extra.append(name)
        return extra

    def close(self):self.held.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def _space(folder,length):
    policy,_=checkpoint.installed_policy()
    reserve=policy['minimum_disk_free_bytes']-policy['job_bytes']
    if folder.free_bytes()<reserve+length:raise ValueError('Checkpoint publication disk bound')


def _copy(source,folder,name,length,sha256,check):
    _space(folder,length*2);check();source.recheck()
    temporary='.pending-checkpoint';hash_value=hashlib.sha256();left=length
    with source.open() as incoming,folder.open(temporary,'xb',permissions=0o600) as target:
        while left:
            check();block=incoming.read(min(left,1024*1024))
            if not block:raise ValueError('Checkpoint truncated')
            hash_value.update(block);target.write(block);left-=len(block)
        if incoming.read(1) or hash_value.hexdigest()!=sha256:raise ValueError('Checkpoint source changed')
        target.flush();os.fsync(target.fileno())
    source.recheck();check()
    os.link(temporary,name,src_dir_fd=folder._fd,dst_dir_fd=folder._fd,follow_symlinks=False)
    folder.unlink(temporary);folder.fsync(strict=True);check()


def _checked_step(scope,record,*,complete=True,retain=False):
    item=_record(record,scope.identity);folder=scope.step(item.step)
    begin,begin_pin=_read_record(folder,'.operation.json')
    scope.file_pins.append((folder,'.operation.json',begin_pin))
    _exact(begin,('version','phase','operation_id','identity','step','directory','config_version','config_sha256','saved_receipt','shape'))
    if (type(begin['version']) is not int or begin['version']!=1 or begin['phase']!='started'
            or canonical(begin['identity'])!=canonical(scope.identity) or begin['operation_id']!=item.operation_id
            or type(begin['step']) is not int or begin['step']!=item.step
            or canonical(begin['directory'])!=canonical(_id(folder)) or canonical(begin['config_version'])!=canonical(scope.config_version) or begin['config_sha256']!=scope.config_sha):
        raise ValueError('Publication journal identity differs')
    saved=begin['saved_receipt']
    if saved['name']!=f'step-{item.step}.safetensors' or saved['length']!=item.length or saved['sha256']!=item.sha256:
        raise ValueError('Journal checkpoint differs')
    if complete:
        done,done_pin=_read_record(folder,'.complete.json')
        scope.file_pins.append((folder,'.complete.json',done_pin))
        _exact(done,('version','phase','begin_revision','record','exit'))
        if type(done['version']) is not int or done['version']!=1 or done['phase']!='complete' or done['begin_revision']!=digest(begin) or done['record']!=record:
            raise ValueError('Incomplete or changed publication')
        _evidence(done['exit'],scope.identity,item.operation_id)
    source=checkpoint.CheckpointFile(folder.path/saved['name']);retained=False
    try:
        checked=checkpoint.inspect_staged_checkpoint(source,saved,scope.identity,shape=begin['shape'])
        if checked.length!=item.length or checked.sha256!=item.sha256:raise ValueError('Committed checkpoint changed')
        pin=CompletedFile.capture(folder,saved['name']);pin.check(source.stat)
        scope.file_pins.append((folder,saved['name'],pin));scope.recheck()
        if retain:
            scope.held.enter_context(source);retained=True;return source,begin
        return None,begin
    finally:
        if not retained:source.close()


def publish_checkpoint(store,run,*,operation_id,source_file,saved_receipt,exit_receipt,identity,check_stop):
    """Only actual clean settlement may publish; authoritative index is last."""
    _operation(operation_id);checkpoint.validate_identity(identity)
    if type(source_file) is not checkpoint.StagedGpt2Checkpoint or type(exit_receipt) is not SegmentSettlement:
        raise ValueError('Checked checkpoint and concrete settlement required')
    if canonical(source_file.identity)!=canonical(identity) or source_file.saved_receipt!=saved_receipt:raise ValueError('Staged identity differs')
    if set(saved_receipt)!={'name','length','sha256','step','base_digest','product_preparation_revision','numerical_preparation_revision','available'}:
        raise ValueError('Normalised checkpoint receipt required')
    if type(source_file.source) is not checkpoint.CheckpointFile or source_file.source.path!=Path(exit_receipt.owner.job)/'output'/saved_receipt['name']:
        raise ValueError('Checkpoint is not this settled segment output')
    from .gpt2_attempt_storage import AttemptStorage
    attempt=getattr(exit_receipt.lease,'attempt_storage',None)
    if (type(attempt) is not AttemptStorage or attempt.lease is not exit_receipt.lease
            or Path(exit_receipt.owner.job).parent!=attempt.operation.path
            or attempt.run.path!=Path(store.root)/run.id/'gpt2'):
        raise ValueError('Concrete attempt publication budget required')
    attempt.check(extra_saved=source_file.length+2*MAX_RECORD+MAX_INDEX)
    def settled():
        attempt.check()
        checkpoint.validate_identity(exit_receipt.identity)
        if canonical(exit_receipt.identity)!=canonical(identity):raise ValueError('Settlement training identity differs')
        evidence=exit_receipt.require_clean(run.id,operation_id,identity['source_revision'],identity['guard_revision'])
        if canonical(exit_receipt.identity)!=canonical(identity):raise ValueError('Settlement training identity changed')
        return _evidence(evidence,identity,operation_id,fresh=True)
    body={'run_id':run.id,'operation_id':operation_id,'step':source_file.step,'sha256':source_file.sha256,
          'length':source_file.length,'identity_revision':digest(identity)}
    record={**body,'revision':digest(body)};item=_record(record,identity)
    key=(str(store.root.resolve()),run.id)
    with storage.transfer_lock:
        if key in _ACTIVE:raise ValueError('Publication already pending')
        _ACTIVE.add(key)
        try:
            store.require_local(run.id)
            with _Scope(store,run,identity,create=False) as initial:
                def authority():
                    check_stop();initial.recheck();source_file.recheck()
                    return settled()
                authority()
                for existing in initial.index['committed']:_checked_step(initial,existing)
                for existing in initial.index['committed']:
                    if existing['operation_id']==operation_id:
                        if existing!=record:raise ValueError('Publication retry conflicts')
                        _checked_step(initial,existing);authority();return item
                if initial.index['pending'] is not None or initial.layout():raise ValueError('Previous publication is unavailable; recover exactly')
                if item.step!=len(initial.index['committed']):raise ValueError('Checkpoint gap or overwrite refused')
                if initial.folder is None:initial.gpt2.mkdir('checkpoints')
            with _Scope(store,run,identity) as scope:
                # Retain the committed prefix in the scope that performs the
                # append, so its final index check covers every earlier state.
                for existing in scope.index['committed']:_checked_step(scope,existing)
                def check():
                    check_stop();scope.recheck();source_file.recheck()
                    return settled()
                check();_space(scope.folder,item.length*2+2*MAX_RECORD)
                scope.folder.mkdir(f'step_{item.step}');folder=scope.step(item.step)
                begin={'version':1,'phase':'started','operation_id':operation_id,'identity':identity,'step':item.step,
                       'directory':_id(folder),'config_version':scope.config_version,'config_sha256':scope.config_sha,
                       'saved_receipt':saved_receipt,'shape':source_file.shape}
                _exclusive_record(folder,'.operation.json',begin)
                _pin_written_record(scope,folder,'.operation.json',begin)
                pending={'operation_id':operation_id,'step':item.step,'begin_revision':digest(begin)}
                scope.write_index(_index(identity,scope.index['committed'],pending))
                _copy(source_file,folder,saved_receipt['name'],item.length,item.sha256,check)
                # Re-parse the exclusively linked destination before the final
                # authority/cancellation check. No model work follows that check.
                with checkpoint.CheckpointFile(folder.path/saved_receipt['name']) as copied:
                    checkpoint.inspect_staged_checkpoint(copied,saved_receipt,identity,shape=source_file.shape,check_stop=check_stop)
                    copied.recheck();scope.file_pins.append((folder,saved_receipt['name'],CompletedFile.capture(folder,saved_receipt['name'])))
                    scope.recheck()
                    evidence=check()
                    done={'version':1,'phase':'complete','begin_revision':digest(begin),'record':record,'exit':evidence}
                    _exclusive_record(folder,'.complete.json',done)
                    _pin_written_record(scope,folder,'.complete.json',done)
                    def final_check():
                        check();copied.recheck()
                        if copied.hash()!=item.sha256:raise ValueError('Checkpoint bytes changed before commit')
                    scope.write_index(_index(identity,scope.index['committed']+[record]),check_stop=final_check)
                return item
        finally:_ACTIVE.discard(key)


def recorded_steps(store,run):
    """Catalogue metadata only; does not verify saved-byte availability.

    Parse the recorded committed prefix without opening checkpoint payloads or
    step journals. Explicit authorised readers must use committed_steps and
    open_checkpoint; a pending publication does not turn into a recorded step.
    """
    with storage.transfer_lock,_Scope(store,run) as scope:
        result=tuple(_record(record,scope.identity) for record in scope.index['committed'])
        scope.recheck()
        return result


def committed_steps(store,run):
    """No directory glob fallback. A damaged committed state refuses the list."""
    with storage.transfer_lock,_Scope(store,run) as scope:
        if scope.layout():raise ValueError('Unindexed checkpoint directory requires review')
        result=[]
        for record in scope.index['committed']:
            _checked_step(scope,record);result.append(_record(record,scope.identity))
        return tuple(result)


def pending_publication(store,run):
    with storage.transfer_lock,_Scope(store,run) as scope:
        return ((str(store.root.resolve()),run.id) in _ACTIVE or scope.index['pending'] is not None or bool(scope.layout()))


class OpenCheckpoint:
    def __init__(self,scope,source,record,check_stop):
        self._scope,self._source,self.record,self._stop=scope,source,record,check_stop;self._closed=False
        self.length,self.sha256=record.length,record.sha256
    @property
    def path(self):
        self.recheck();return self._source.path
    def check_identity(self):
        """Check held index, descriptor and linked file stamps without rehashing.

        Full recheck remains required before use and publication boundaries.
        """
        if self._closed:raise ValueError('Checkpoint handle is closed')
        self._stop();self._scope.recheck();self._source.recheck();self._stop()
    def recheck(self):
        self.check_identity()
        if self._source.hash()!=self.sha256:raise ValueError('Checkpoint bytes changed')
        self.check_identity()
    @contextmanager
    def open(self):
        self.recheck()
        with self._source.open() as stream:yield stream
        self.recheck()
    def close(self):
        if not self._closed:self._closed=True;self._scope.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def open_checkpoint(store,run,step,expected_revision,*,identity,check_stop=lambda:None):
    checkpoint.validate_identity(identity);_sha(expected_revision)
    if type(step) is not int or not 0<=step<=identity['goal']:raise ValueError('Invalid selected step')
    with storage.transfer_lock:
        scope=_Scope(store,run,identity)
        try:
            check_stop()
            if scope.layout() or step>=len(scope.index['committed']):raise ValueError('Exact saved state unavailable')
            record=scope.index['committed'][step]
            if record['revision']!=expected_revision:raise ValueError('Saved state revision differs')
            source,_=_checked_step(scope,record,retain=True)
            result=OpenCheckpoint(scope,source,_record(record,identity),check_stop);result.recheck();return result
        except BaseException:scope.close();raise


def publication_state(store,run,*,identity):
    """Read only, for a preview: what an interrupted publication left. Writes nothing.

    'recoverable': the pending step's journal is complete and its checkpoint checks,
    so recover_operation can add exactly that step to the index; 'incomplete': the
    journal never completed, so nothing can be finished; 'review': unexpected
    entries; 'busy': a publication is running now; 'none': nothing is pending."""
    checkpoint.validate_identity(identity)
    with storage.transfer_lock:
        if (str(store.root.resolve()),run.id) in _ACTIVE:return dict(state='busy',step=None,operation_id=None)
        with _Scope(store,run,identity) as scope:
            if scope.layout():return dict(state='review',step=None,operation_id=None)
            pending=scope.index['pending']
            if pending is None:return dict(state='none',step=None,operation_id=None)
            found=dict(step=pending['step'],operation_id=pending['operation_id'])
            try:
                folder=scope.step(pending['step'])
                done,_=_read_record(folder,'.complete.json')
                _exact(done,('version','phase','begin_revision','record','exit'))
                item=_record(done['record'],identity)
                if (done['begin_revision']!=pending['begin_revision'] or item.step!=pending['step']
                        or item.operation_id!=pending['operation_id']):raise ValueError('Pending operation identity differs')
                _checked_step(scope,done['record']);scope.recheck()
            except (OSError,ValueError):return dict(state='incomplete',**found)
            return dict(state='recoverable',**found)


def recover_operation(store,run,*,operation_id,identity,check_stop=lambda:None):
    """Only a complete matching journal may append the exact next state."""
    _operation(operation_id);checkpoint.validate_identity(identity)
    with storage.transfer_lock:
        store.require_local(run.id)
        with _Scope(store,run,identity) as scope:
            check_stop()
            if scope.layout():raise ValueError('Unindexed publication requires review')
            for record in scope.index['committed']:_checked_step(scope,record)
            for record in scope.index['committed']:
                if record['operation_id']==operation_id:
                    _checked_step(scope,record);check_stop();return _record(record,identity)
            pending=scope.index['pending']
            if pending is None or pending['operation_id']!=operation_id:raise ValueError('Exact pending operation unavailable')
            folder=scope.step(pending['step'])
            try:done,_=_read_record(folder,'.complete.json')
            except (OSError,ValueError) as error:raise ValueError('Incomplete publication remains unavailable') from error
            _exact(done,('version','phase','begin_revision','record','exit'))
            if done['begin_revision']!=pending['begin_revision']:raise ValueError('Pending operation identity differs')
            item=_record(done['record'],identity)
            if item.step!=pending['step'] or item.operation_id!=operation_id:raise ValueError('Recovered cursor differs')
            _checked_step(scope,done['record']);check_stop();scope.recheck()
            scope.write_index(_index(identity,scope.index['committed']+[done['record']]),check_stop=check_stop)
            return item
