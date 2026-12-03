"""Exclusive parent-owned publication; incomplete operations require refusal.

This is process-interruption recovery, not a platform power-loss guarantee.
"""
import hashlib,json,os,re,stat
from pathlib import Path

MAX_ARTIFACT=16*1024*1024
MAX_RECORD=65536


def _identity(node):return node.st_dev,node.st_ino

def _stamp(node):return node.st_dev,node.st_ino,node.st_size,node.st_mtime_ns,node.st_ctime_ns

def _safe_name(name):
    if not isinstance(name,str) or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,100}',name):raise ValueError('unsafe owned name')

def _json(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def _read_at(fd,name,limit):
    opened=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
    try:
        before=os.fstat(opened)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or before.st_size>limit:raise ValueError('owned file bound')
        with os.fdopen(os.dup(opened),'rb') as stream:data=stream.read(limit+1)
        if len(data)>limit or _stamp(os.fstat(opened))!=_stamp(before):raise ValueError('owned file changed')
        return data
    finally:os.close(opened)


class OwnedPublication:
    def __init__(self,directory,operation,identity,check_stop=lambda:None):
        self.check_stop=check_stop
        _safe_name(operation);self.path=Path(directory);self.fd=os.open(self.path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        self.directory_identity=_identity(os.fstat(self.fd));self.operation=operation;self.identity=identity
        try:
            self.check();self._record('.operation.json',{'operation':operation,'identity':identity,'directory':self.directory_identity,'phase':'started'})
        except BaseException:self.close();raise
    def check(self):
        if _identity(self.path.lstat())!=self.directory_identity or not stat.S_ISDIR(self.path.lstat().st_mode):raise ValueError('owned output directory replaced')
    def _record(self,name,value):
        raw=_json(value)
        if len(raw)>MAX_RECORD:raise ValueError('journal byte bound')
        self.check();fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.fd)
        with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        os.fsync(self.fd);self.check()
    def publish(self,source,name,sha256,length,exit_receipt):
        self.check_stop();_safe_name(name);self.check()
        if (exit_receipt.get('child_exit_confirmed') is not True or type(exit_receipt.get('return_code')) is not int or exit_receipt.get('return_code')!=0 or exit_receipt.get('stop_reason') is not None):raise ValueError('worker success/exit unconfirmed')
        if type(length)!=int or not 0<length<=MAX_ARTIFACT:raise ValueError('artifact byte bound')
        source_fd=os.open(source,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        temporary='.pending-checkpoint';digest=hashlib.sha256();count=0
        try:
            before=os.fstat(source_fd)
            if not stat.S_ISREG(before.st_mode) or before.st_nlink!=1 or before.st_size!=length:raise ValueError('source artifact bound')
            out=os.open(temporary,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=self.fd)
            with os.fdopen(out,'wb') as stream:
                while block:=os.read(source_fd,1024*1024):
                    self.check_stop();self.check();count+=len(block)
                    if count>length:raise ValueError('source grew')
                    digest.update(block);stream.write(block)
                stream.flush();os.fsync(stream.fileno())
            if count!=length or digest.hexdigest()!=sha256 or _stamp(os.fstat(source_fd))!=_stamp(before):raise ValueError('source bytes changed')
            self.check_stop();self.check();os.link(temporary,name,src_dir_fd=self.fd,dst_dir_fd=self.fd,follow_symlinks=False)
            os.unlink(temporary,dir_fd=self.fd);os.fsync(self.fd);self.check()
            result={'operation':self.operation,'identity':self.identity,'directory':self.directory_identity,'phase':'complete',
                    'name':name,'sha256':sha256,'length':length,'exit':{k:exit_receipt.get(k) for k in ('child_exit_confirmed','return_code','stop_reason')}}
            self.check_stop();self._record('.complete.json',result)
            return json.loads(_json(result))
        finally:os.close(source_fd)
    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def recover(directory,operation,identity):
    path=Path(directory);fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        try:
            begin=json.loads(_read_at(fd,'.operation.json',MAX_RECORD));done=json.loads(_read_at(fd,'.complete.json',MAX_RECORD))
        except (OSError,ValueError) as error:raise ValueError('uncertain previous publication; do not overwrite') from error
        actual=list(_identity(os.fstat(fd)))
        if (begin.get('operation')!=operation or done.get('operation')!=operation or begin.get('identity')!=identity or done.get('identity')!=identity
            or begin.get('directory')!=actual or done.get('directory')!=actual or done.get('phase')!='complete'
            or _json(done.get('exit'))!=_json({'child_exit_confirmed':True,'return_code':0,'stop_reason':None})):raise ValueError('publication identity differs')
        _safe_name(done['name']);raw=_read_at(fd,done['name'],MAX_ARTIFACT)
        if len(raw)!=done['length'] or hashlib.sha256(raw).hexdigest()!=done['sha256']:raise ValueError('published bytes changed')
        if list(_identity(path.lstat()))!=actual:raise ValueError('publication directory replaced')
        return done
    finally:os.close(fd)
