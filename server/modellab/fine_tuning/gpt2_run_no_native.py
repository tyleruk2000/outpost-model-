"""Affirmative terminal run evidence from an exact sealed scheduler generation."""
import os
import re
from uuid import uuid4
from .gpt2_no_native import canonical, NAME, MAX_BYTES
from .gpt2_assets import digest


def run_identity(record):
    """Hash immutable run lineage and operation fields, excluding lifecycle phase."""
    return digest({key:record[key] for key in ('version','kind','run_id','lineage_revision','operation_id')})


def validate_run(value, record):
    """Check bounded terminal proof fields against the strict run operation."""
    keys={'version','kind','operation_id','record_kind','record_identity_sha256','generation',
          'outcome','ever_registered','registration_closed','issuer'}
    if not isinstance(value,dict) or set(value)!=keys:
        raise ValueError('No-native run receipt fields differ')
    if (type(value['version']) is not int or value['version']!=1 or value['kind']!='train'
            or value['operation_id']!=record['operation_id'] or value['record_kind']!='run'
            or value['record_identity_sha256']!=run_identity(record)
            or not isinstance(value['generation'],str) or not re.fullmatch('[0-9a-f]{32}',value['generation'])
            or value['outcome']!='sealed_without_native_owner' or value['issuer']!='modellab-scheduler-custody-v1'
            or type(value['ever_registered']) is not int or value['ever_registered']!=0
            or value['registration_closed'] is not True or record['phase']!='interrupted'):
        raise ValueError('No-native run terminal identity differs')


class RunNoNativeWitness:
    """An attestation usable only while its exact zero-owner run remains held."""
    def __init__(self, lease):
        self.lease=lease

    def record(self, record):
        """Bind this registered witness to the operation pinned before disk writes."""
        from modellab.training.gpt2_ownership import Gpt2RunLease
        from modellab.training.worker import TrainingWorker
        from .gpt2_training import Gpt2Training
        lease=self.lease
        if type(lease) is not Gpt2RunLease or type(lease.worker) is not TrainingWorker:
            raise ValueError('Concrete run scheduler custody required')
        with lease._registration_lock:
            execution=getattr(lease,'execution',None)
            bound=lease._operation_identity
            expected=None if bound is None else {**bound,'phase':'interrupted'}
            if (lease._no_native_witness is not self or not lease.registered()
                    or not lease._registration_closed or lease._ever_registered or lease.owners
                    or type(execution) is not Gpt2Training or execution.lease is not lease
                    or execution.run.id!=lease.run_id or execution._record('interrupted')!=record
                    or expected!=record):
                raise ValueError('Sealed run identity differs')
            value=dict(version=1,kind='train',operation_id=record['operation_id'],record_kind='run',
                       record_identity_sha256=run_identity(record),generation=lease._receipt_generation,
                       outcome='sealed_without_native_owner',ever_registered=0,registration_closed=True,
                       issuer='modellab-scheduler-custody-v1')
            validate_run(value,record)
            return value


def publish_no_native_run(operation_path,record,witness):
    """Publish exclusive durable evidence before the run releases its custody."""
    from .gpt2_assets import HeldDirectory,read_metadata,strict_json
    if type(witness) is not RunNoNativeWitness:raise ValueError('Concrete no-native witness required')
    value=witness.record(record)
    from pathlib import Path
    expected_path=Path(witness.lease.worker.data_dir)/'gpt2-work'/record['operation_id']
    if Path(operation_path)!=expected_path:raise ValueError('Run operation path differs')
    validate_run(value,record);raw=canonical(value)
    if len(raw)>MAX_BYTES:raise ValueError('No-native receipt bound')
    with HeldDirectory(operation_path) as folder:
        if strict_json(read_metadata(folder,'run.json',65536))!=record:raise ValueError('Terminal run changed')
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
            if strict_json(read_metadata(folder,'run.json',65536))!=record:raise ValueError('Terminal run changed')
            witness.record(record)
            os.link(name,NAME,src_dir_fd=folder.fd,dst_dir_fd=folder.fd,follow_symlinks=False)
            os.unlink(name,dir_fd=folder.fd);os.fsync(folder.fd);folder.recheck()
            if read_metadata(folder,NAME,MAX_BYTES)!=raw:raise ValueError('No-native receipt changed')
        finally:
            try:node=os.stat(name,dir_fd=folder.fd,follow_symlinks=False)
            except FileNotFoundError:pass
            else:
                if (node.st_dev,node.st_ino)==(original.st_dev,original.st_ino):os.unlink(name,dir_fd=folder.fd)
