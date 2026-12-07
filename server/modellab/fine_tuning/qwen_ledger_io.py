"""Bounded durable custom custody records through held private directory FDs.

No lease/source approval is created here. The registered composite owns this
object before construction and keeps it after uncertain I/O or close outcomes.
"""
import hashlib
import json
import os
import re
import stat
from uuid import uuid4
from .gpt2_assets import HeldDirectory,stamp
from .qwen_contracts import canonical
from .qwen_constructor import validate_operation,MAX_RECORD_BYTES
from .qwen_launch import ROLES
from modellab.downloads.safefs import Folder


# Every kind's role records; the constructor validator then requires exactly the
# operation's own roles, so another kind's record name in a ledger refuses there.
NAMES=frozenset(('operation.json','composite.json','composite-terminal.json','registration-failure.json',
    *[f'{role}-{suffix}.json' for role in ROLES for suffix in ('intent','binding','launch','terminal')]))
# Admission records written by the job service beside the constructor ledger.
# They are validated separately (qwen_admission) and never passed to the pure
# constructor validator.
ADMISSION=frozenset(('queued.json','admission-closed.json','no-composite-terminal.json','reconciled-without-composite.json'))
NAMES=NAMES|ADMISSION


def require(condition):
    if not condition:raise ValueError('invalid_qwen_custody_files')


def decode(raw):
    def pairs(items):
        value={}
        for key,item in items:
            require(key not in value);value[key]=item
        return value
    try:
        value=json.loads(raw.decode('utf-8'),object_pairs_hook=pairs,parse_constant=lambda _:require(False))
        require(type(value) is dict and canonical(value)==raw);return value
    except (ValueError,TypeError,UnicodeError,RecursionError):
        raise ValueError('invalid_qwen_custody_record') from None


class LedgerFiles:
    def __init__(self,path,operation):
        self.folder=None;self.pins={};self.closed=False;self.cleanup_failed=False
        self.operation=validate_operation(operation);self.writing=False
        try:
            self.folder=HeldDirectory(path)
            node=os.fstat(self.folder.fd)
            require(node.st_uid==os.getuid() and stat.S_IMODE(node.st_mode)==0o700)
            observed=validate_operation(self.read('operation.json'))
            require(canonical(observed)==canonical(self.operation))
        except BaseException:
            self.close();raise

    def _folder(self):
        require(not self.closed and not self.cleanup_failed and self.folder is not None)
        self.folder.recheck()

    def recheck(self):
        self._folder()
        for name,(fd,before,_) in self.pins.items():
            require(before is not None and stamp(os.fstat(fd))==before
                    and stamp(os.stat(name,dir_fd=self.folder.fd,follow_symlinks=False))==before)

    def names(self):
        self.recheck();names=[]
        with os.scandir(self.folder.fd) as entries:
            for entry in entries:
                require(len(names)<32);names.append(entry.name)
        self.recheck();return set(names)

    def read(self,name):
        require(type(name) is str and name in NAMES);self.recheck()
        if name not in self.pins:
            fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=self.folder.fd)
            self.pins[name]=(fd,None,None)
            node=os.fstat(fd)
            require(stat.S_ISREG(node.st_mode) and node.st_nlink==1 and node.st_uid==os.getuid()
                    and stat.S_IMODE(node.st_mode)==0o400 and 0<node.st_size<=MAX_RECORD_BYTES)
            before=stamp(node);raw=os.pread(fd,MAX_RECORD_BYTES+1,0)
            require(len(raw)==node.st_size and stamp(os.fstat(fd))==before
                    and stamp(os.stat(name,dir_fd=self.folder.fd,follow_symlinks=False))==before)
            self.pins[name]=(fd,before,hashlib.sha256(raw).hexdigest())
        fd,before,expected=self.pins[name]
        raw=os.pread(fd,MAX_RECORD_BYTES+1,0)
        require(len(raw)==before[6] and hashlib.sha256(raw).hexdigest()==expected)
        result=decode(raw);self.recheck();return result

    def write(self,name,value,*,check=lambda:None):
        require(type(name) is str and name in NAMES and name!='operation.json' and type(value) is dict)
        raw=canonical(value);require(0<len(raw)<=MAX_RECORD_BYTES)
        check();self.recheck();require(name not in self.names() and not self.writing)
        self.writing=True;temporary='.ledger-'+uuid4().hex;fd=None;created=False
        try:
            fd=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400,dir_fd=self.folder.fd)
            created=True;view=memoryview(raw)
            while view:
                written=os.write(fd,view);require(written>0);view=view[written:]
            os.fsync(fd);before=stamp(os.fstat(fd))
            closing=fd;fd=None
            try:os.close(closing)
            except BaseException:
                self.cleanup_failed=True;raise
            check();self.recheck()
            require(stamp(os.stat(temporary,dir_fd=self.folder.fd,follow_symlinks=False))==before)
            # Borrow the held capability; this adapter never closes it.
            folder=Folder(self.folder.path,self.folder.fd)
            folder.rename_exclusive(temporary,folder,name);created=False;folder.fsync(strict=True)
            check();self.recheck();require(canonical(self.read(name))==raw)
            self.writing=False
        finally:
            if fd is not None:
                closing=fd;fd=None
                try:os.close(closing)
                except BaseException:
                    self.cleanup_failed=True;raise
            if created and not self.cleanup_failed:
                os.unlink(temporary,dir_fd=self.folder.fd)
                os.fsync(self.folder.fd)
                self.writing=False

    def close(self):
        if self.cleanup_failed:raise RuntimeError('Custody file cleanup remains unconfirmed')
        if self.closed:return
        failure=None
        for name,(fd,_,_) in list(self.pins.items()):
            # Forget the numeric descriptor before attempting close. Its outcome
            # can be unknown; no subsequent cleanup may touch a recycled number.
            del self.pins[name]
            try:os.close(fd)
            except BaseException as error:
                self.cleanup_failed=True
                if failure is None:failure=error
        if self.folder is not None:
            try:self.folder.close();self.folder=None
            except BaseException as error:
                self.cleanup_failed=True
                if failure is None:failure=error
        if failure is not None:raise failure
        self.closed=True

    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def read_ledger(path,operation,check_stop=lambda:None,*,account=None,entry=None,require_admission=False):
    """Bounded restart reader; structural result is not live process authority.

    Caller still owns aggregate prior-job/lock checks and current access. Unknown
    entries, partial writes or missing terminals refuse rather than prove absence.
    Admission records, when present (always, for job-service operations; the
    aggregate guard passes require_admission), must be exactly the queued and
    closed pair; they are validated apart from the constructor records.
    ``account(size, limit)`` and ``entry()`` charge a caller's shared budget.
    """
    from .qwen_constructor import validate_ledger
    account=account or (lambda size,limit:None);entry=entry or (lambda:None)
    check_stop();files=LedgerFiles(path,operation);children={};held=[];pins=[];directory_pins=[];child_inventories={};failure=None
    try:
        names=files.names()
        for _ in names:entry()
        wrappers=names&ADMISSION
        record_names=(names&NAMES)-{'operation.json'}-ADMISSION
        child_names=names-NAMES
        require(len(child_names)<=2 and all(re.fullmatch('qwen-worker-[0-9a-f]{32}',name) for name in child_names))
        require(wrappers=={'queued.json','admission-closed.json'} or (not wrappers and not require_admission))
        if wrappers:
            from .qwen_admission import validate_wrappers
            admitted={}
            for name in sorted(wrappers):
                admitted[name]=files.read(name);account(len(canonical(admitted[name])),MAX_RECORD_BYTES)
            require(validate_wrappers(admitted,operation,composite=True)=='composite')
        records={}
        for name in sorted(record_names):
            records[name]=files.read(name);account(len(canonical(records[name])),MAX_RECORD_BYTES)
        for name in sorted(child_names):
            check_stop();folder=HeldDirectory(files.folder.path/name);held.append(folder)
            node=os.fstat(folder.fd);require(node.st_uid==os.getuid() and stat.S_IMODE(node.st_mode)==0o700)
            identity=dict(name=name,device=node.st_dev,inode=node.st_ino)
            entries=[]
            with os.scandir(folder.fd) as stream:
                for item in stream:require(len(entries)<16);entry();entries.append(item.name)
            require(set(entries)<={'input','output','model','cache','startup.json','profile.sb','supervisor.json','launch-plan.json','stderr.log'})
            child_inventories[name]=set(entries)
            child_records={'supervisor.json':None,'launch-plan.json':None}
            for record_name in child_records:
                if record_name not in entries:continue
                fd=os.open(record_name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=folder.fd)
                pins.append((fd,folder,record_name,None))
                observed=os.fstat(fd);before=stamp(observed)
                require(stat.S_ISREG(observed.st_mode) and observed.st_nlink==1 and observed.st_uid==os.getuid()
                        and stat.S_IMODE(observed.st_mode)==0o400 and 0<observed.st_size<=MAX_RECORD_BYTES)
                account(observed.st_size,MAX_RECORD_BYTES)
                raw=os.pread(fd,MAX_RECORD_BYTES+1,0);require(len(raw)==observed.st_size)
                child_records[record_name]=decode(raw);pins[-1]=(fd,folder,record_name,before)
            plan=child_records['launch-plan.json']
            if plan is not None:
                from .qwen_launch import LaunchDescription
                LaunchDescription.from_record(plan)
                descriptors={item['role']:item for item in plan['inherited']}
                for directory in ('input','output','model'):
                    observed=os.stat(directory,dir_fd=folder.fd,follow_symlinks=False)
                    expected=descriptors[directory]
                    require(stat.S_ISDIR(observed.st_mode) and observed.st_uid==os.getuid()
                            and observed.st_mode==expected['mode'] and observed.st_dev==expected['device']
                            and observed.st_ino==expected['inode'])
                    directory_pins.append((folder,directory,stamp(observed)))
                for record_name,key,limit in (('profile.sb','profile_revision',65536),('startup.json','startup_sha256',8192)):
                    require(record_name in entries)
                    fd=os.open(record_name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=folder.fd)
                    pins.append((fd,folder,record_name,None));observed=os.fstat(fd);before=stamp(observed)
                    require(stat.S_ISREG(observed.st_mode) and observed.st_nlink==1 and observed.st_uid==os.getuid()
                            and stat.S_IMODE(observed.st_mode)==0o400 and 0<observed.st_size<=limit)
                    if record_name=='startup.json':
                        expected=descriptors['startup']
                        require(observed.st_dev==expected['device'] and observed.st_ino==expected['inode']
                                and observed.st_mode==expected['mode'])
                    account(observed.st_size,limit)
                    raw=os.pread(fd,limit+1,0)
                    require(len(raw)==observed.st_size and hashlib.sha256(raw).hexdigest()==plan.get(key))
                    pins[-1]=(fd,folder,record_name,before)
            children[name]=dict(identity=identity,supervisor=child_records['supervisor.json'],plan=plan)
        result=validate_ledger(operation,records,children)
        check_stop();files.recheck();require(files.names()==names)
        for folder in held:
            folder.recheck();current=set()
            with os.scandir(folder.fd) as entries:
                for item in entries:
                    require(len(current)<16);current.add(item.name)
            require(current==child_inventories[folder.path.name])
        for folder,directory,before in directory_pins:
            require(stamp(os.stat(directory,dir_fd=folder.fd,follow_symlinks=False))==before)
        for fd,folder,record_name,before in pins:
            require(before is not None and stamp(os.fstat(fd))==before
                    and stamp(os.stat(record_name,dir_fd=folder.fd,follow_symlinks=False))==before)
        return result
    finally:
        while pins:
            fd,_,_,_=pins.pop()
            try:os.close(fd)
            except BaseException as error:
                if failure is None:failure=error
        for folder in reversed(held):
            try:folder.close()
            except BaseException as error:
                if failure is None:failure=error
        try:files.close()
        except BaseException as error:
            if failure is None:failure=error
        if failure is not None:raise failure
