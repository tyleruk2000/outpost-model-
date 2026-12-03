"""Bounded terminal evidence from an actually sealed scheduler owner ledger."""
import hashlib
import json
import os
import re
from uuid import uuid4

NAME='no-native-owner.json'
MAX_BYTES=4096
TERMINAL={'failed','cancelled','interrupted'}


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def job_identity(record):
    info=record['info']
    value={'job_id':info['job_id'],'kind':info['kind'],'operation_id':info['operation_id'],
           'request':record['request'],'source_id':record['source_id'],'effective_private':record['effective_private']}
    return hashlib.sha256(canonical(value)).hexdigest()


def validate(record,job):
    expected={'version','kind','operation_id','record_kind','record_identity_sha256','generation',
              'outcome','ever_registered','registration_closed','issuer'}
    if not isinstance(record,dict) or set(record)!=expected:raise ValueError('No-native receipt fields differ')
    if (type(record['version']) is not int or record['version']!=1
            or record['kind']!=job['info']['kind'] or record['operation_id']!=job['info']['operation_id']
            or record['record_kind']!='job' or record['record_identity_sha256']!=job_identity(job)
            or not isinstance(record['generation'],str) or not re.fullmatch('[0-9a-f]{32}',record['generation'])
            or record['outcome']!='sealed_without_native_owner' or record['issuer']!='modellab-scheduler-custody-v1'
            or type(record['ever_registered']) is not int or record['ever_registered']!=0
            or record['registration_closed'] is not True or job['info']['status'] not in TERMINAL):
        raise ValueError('No-native terminal identity differs')


def publish_no_native(data_dir,job,witness):
    from modellab.training.custody import NoNativeWitness
    from .gpt2_assets import HeldDirectory,read_metadata,strict_json
    if type(witness) is not NoNativeWitness:raise ValueError('Concrete no-native witness required')
    info=job['info'];identity=job_identity(job)
    value=witness.record(operation_id=info['operation_id'],kind=info['kind'],job_id=info['job_id'],request_digest=identity)
    validate(value,job);raw=canonical(value)
    if len(raw)>MAX_BYTES:raise ValueError('No-native receipt bound')
    with HeldDirectory(data_dir/'gpt2-work'/info['operation_id']) as folder:
        if strict_json(read_metadata(folder,'job.json',65536))!=job:raise ValueError('Terminal job changed')
        try:
            old=read_metadata(folder,NAME,MAX_BYTES)
        except FileNotFoundError:pass
        else:
            if old!=raw:raise ValueError('Conflicting no-native receipt')
            os.fsync(folder.fd);folder.recheck()
            if read_metadata(folder,NAME,MAX_BYTES)!=raw:raise ValueError('No-native receipt changed')
            return
        name='.no-native-'+uuid4().hex
        fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400,dir_fd=folder.fd)
        original=os.fstat(fd)
        try:
            with os.fdopen(fd,'wb') as stream:
                stream.write(raw);stream.flush();os.fsync(stream.fileno())
            folder.recheck()
            if strict_json(read_metadata(folder,'job.json',65536))!=job:raise ValueError('Terminal job changed')
            witness.record(operation_id=info['operation_id'],kind=info['kind'],job_id=info['job_id'],request_digest=identity)
            os.link(name,NAME,src_dir_fd=folder.fd,dst_dir_fd=folder.fd,follow_symlinks=False)
            os.unlink(name,dir_fd=folder.fd);os.fsync(folder.fd);folder.recheck()
            if read_metadata(folder,NAME,MAX_BYTES)!=raw:raise ValueError('No-native receipt changed')
        finally:
            try:node=os.stat(name,dir_fd=folder.fd,follow_symlinks=False)
            except FileNotFoundError:pass
            else:
                if (node.st_dev,node.st_ino)==(original.st_dev,original.st_ino):os.unlink(name,dir_fd=folder.fd)
