"""Explicit lightweight training-device evidence; no live admission or model open.

Reuse the independently accepted lifetime watchdog without changing its source.
Task 3 owns the app-instance registry, route, cancellation ownership and invalidation.
"""
from __future__ import annotations
import errno
import csv
import ctypes
import io
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile
import time
import uuid
import psutil
from . import chat_lesson_contract as c
from . import chat_process as process
from .chat_custody import construct_owned,cleanup_owned

ROOT=Path(__file__).resolve().parents[3]
HISTORY_SHA256='44be950ab249a5c4cd4cb50e45562378b1bf9575c9c543597c3ab79680ac4a37'
HISTORY_PATH='runtime/chat_tuning/numerical-history.json'
PROBE_PATH='examples/standard_tools/chat_tuning_device/probe.py'
LOCK_PATH='runtime/chat_tuning_device/source-hashes.json'
LOCK_MEMBERS=frozenset((PROBE_PATH,HISTORY_PATH,'server/modellab/tuning/chat_device_probe.py',
    'server/modellab/tuning/chat_process.py','server/modellab/tuning/chat_protocol.py',
    'server/modellab/tuning/chat_custody.py'))


def _bounded_file(path,limit):
    if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=limit:raise ValueError('missing or invalid trusted probe file')
    raw=path.read_bytes()
    if len(raw)>limit:raise ValueError('trusted probe file bound')
    return raw


def verified_probe_sources():
    manifest=json.loads(_bounded_file(ROOT/LOCK_PATH,16384))
    if set(manifest)!=LOCK_MEMBERS:raise ValueError('unexpected probe source inventory')
    for relative,expected in manifest.items():
        if hashlib.sha256(_bounded_file(ROOT/relative,262144)).hexdigest()!=expected:
            raise ValueError('trusted probe source changed')
    return c.digest(manifest)


def verified_numerical_history(device):
    if device not in ('cpu','mps'):raise ValueError('unsupported device')
    raw=_bounded_file(ROOT/HISTORY_PATH,32768)
    if hashlib.sha256(raw).hexdigest()!=HISTORY_SHA256:raise ValueError('numerical history digest mismatch')
    history=json.loads(raw)
    expected=dict(source_revision=process.checked_sources(),runtime=c.RUNTIME,runtime_revision=c.RUNTIME_SHA256,
        asset_revision=c.ASSET_REVISION,recipe_revision=c.RECIPE_SHA256,guard_policy_revision=c.GUARD_POLICY_SHA256,
        platform=dict(system='Darwin',machine='arm64',macos_version='15.6.1',hardware='Apple M2 Max'))
    if any(history.get(key)!=value for key,value in expected.items()):raise ValueError('numerical history binding mismatch')
    selected=history['devices'][device]
    if (selected['updates'],selected['restored_from'],selected['subsequent_losses_identical'])!=(12,4,True):
        raise ValueError('numerical restart history missing')
    for item,step in zip(selected['checkpoints'],(8,12),strict=True):
        if (item['step']!=step or item['tensor_count']!=(449 if device=='cpu' else 450)
            or not item['all_tensors_bitwise_equal']
            or item['uninterrupted_tensors_sha256']!=item['restored_tensors_sha256']):
            raise ValueError('numerical checkpoint history inconsistent')
    # Saving on Stop: a fresh child restored from every step Stop can save reached every later
    # scheduled save bit for bit, and those saves are the uninterrupted run's steps 8 and 12.
    stops,count=selected['stop_restarts'],(449 if device=='cpu' else 450)
    reference={item['step']:item['tensors_sha256'] for item in stops['reference_saves']
               if item['tensor_count']==(count if item['step'] else count-336)}  # step 0 has no AdamW state
    # Every field is one this check reads (no unchecked claim), one reference save per step, and the
    # run through the lab stopped between scheduled saves, saved there and matched bit for bit.
    end=stops.get('end_to_end') if set(stops)=={'all_bitwise_equal','control_saves_bitwise_equal','end_to_end','reference_saves','restarts'} else None
    if (sorted(reference)!=list(range(13)) or stops['all_bitwise_equal'] is not True or stops['control_saves_bitwise_equal'] is not True
        or len(stops['reference_saves'])!=13 or any(set(item)!={'step','tensor_count','tensors_sha256'} for item in stops['reference_saves'])
        or not isinstance(end,dict) or set(end)!={'bitwise_equal','saved_steps','stopped_at'} or end['bitwise_equal'] is not True
        or end['stopped_at'] not in c.STOP_SAVE_STEPS or end['saved_steps']!=sorted({*c.RECIPE['save_steps'],end['stopped_at']})
        or [reference[8],reference[12]]!=[item['uninterrupted_tensors_sha256'] for item in selected['checkpoints']]
        or tuple(item['restored_from'] for item in stops['restarts'])!=c.STOP_SAVE_STEPS):
        raise ValueError('stop-save restart history missing')
    for item in stops['restarts']:
        saves=[(s['step'],s['tensors_sha256'],s['tensor_count'],s['all_tensors_bitwise_equal'] is True,set(s)) for s in item['saves']]
        if (item['all_tensors_bitwise_equal'] is not True or item['subsequent_losses_identical'] is not True
            or set(item)!={'all_tensors_bitwise_equal','restored_file_sha256','restored_from','saves','subsequent_losses_identical'}
            or saves!=[(step,reference[step],count,True,{'all_tensors_bitwise_equal','file_sha256','step','tensor_count','tensors_sha256'})
                       for step in c.RECIPE['save_steps'] if step>item['restored_from']]):
            raise ValueError('stop-save restart history inconsistent')
    return {**expected,'device_history':selected},HISTORY_SHA256


def platform_fingerprint():
    """Read native platform facts without starting any subprocess."""
    values=dict(system=platform.system(),machine=platform.machine(),macos_version=platform.mac_ver()[0])
    if values!={'system':'Darwin','machine':'arm64','macos_version':'15.6.1'}:
        raise ValueError('unmeasured platform')
    native=ctypes.CDLL('/usr/lib/libSystem.B.dylib',use_errno=True)
    size=ctypes.c_size_t(256);buffer=ctypes.create_string_buffer(size.value)
    if native.sysctlbyname(b'machdep.cpu.brand_string',buffer,ctypes.byref(size),None,0)!=0:
        raise ValueError('native hardware identity unavailable')
    values['hardware']=buffer.value.decode('utf-8')
    if values['hardware']!='Apple M2 Max':raise ValueError('unmeasured hardware')
    return c.digest(values)


def _stat_identity(path):
    node=path.stat()
    return [node.st_dev,node.st_ino,node.st_size,node.st_mtime_ns,node.st_ctime_ns,node.st_mode]


def runtime_install_fingerprint(python):
    """Bounded passive install identity; versions are also observed in the child.

    Hash pinned distribution METADATA/RECORD and stat their recorded source and
    binary files, excluding disposable bytecode. No package import or execution.
    """
    venv=python.parent.parent.resolve();site=venv/'lib/python3.13/site-packages'
    config=_bounded_file(venv/'pyvenv.cfg',16384)
    records=[['interpreter',str(python.resolve()),_stat_identity(python)],
             ['configuration',hashlib.sha256(config).hexdigest(),_stat_identity(venv/'pyvenv.cfg')]]
    count=0
    for name,version in c.RUNTIME.items():
        if name=='python':continue
        dist=site/f'{name}-{version}.dist-info'
        metadata=_bounded_file(dist/'METADATA',4*2**20)
        header={}
        for line in metadata.decode('utf-8').splitlines():
            if not line:break
            if line.startswith(('Name: ','Version: ')):
                key,value=line.split(': ',1);header[key]=value
        if header!={'Name':name,'Version':version}:raise ValueError('installed runtime metadata differs')
        record=_bounded_file(dist/'RECORD',4*2**20)
        records.append([name,hashlib.sha256(metadata).hexdigest(),hashlib.sha256(record).hexdigest()])
        for row in csv.reader(io.StringIO(record.decode('utf-8'))):
            if len(row)!=3:raise ValueError('invalid runtime RECORD')
            relative=Path(row[0])
            if relative.suffix=='.pyc' or '__pycache__' in relative.parts:continue
            count+=1
            if count>50000:raise ValueError('runtime inventory exceeds bound')
            path=(site/relative).resolve(strict=True)
            if not path.is_relative_to(venv) or not path.is_file():raise ValueError('runtime file escapes installed tools')
            records.append([name,str(path.relative_to(venv)),_stat_identity(path)])
    return c.digest(records)


def dependency_fingerprint(receipt,device):
    """Passive registry binding: no helper, model, package import or download."""
    receipt.recheck(lambda:None)
    if receipt.asset_revision!=c.ASSET_REVISION:raise ValueError('asset revision mismatch')
    history,revision=verified_numerical_history(device)
    return dict(source_revision=history['source_revision'],probe_revision=verified_probe_sources(),
        numerical_history_revision=revision,runtime_revision=c.RUNTIME_SHA256,
        guard_policy_revision=c.GUARD_POLICY_SHA256,asset_revision=receipt.asset_revision,
        platform_revision=platform_fingerprint(),
        runtime_install_revision=runtime_install_fingerprint(ROOT/'examples/standard_tools/.venv/bin/python'),
        asset_handles_revision=c.digest({'files':{name:handle.identity for name,handle in receipt.files.items()},
                                        'receipt':receipt.receipt_file.identity}))


def validate_probe_observation(value,device):
    expected={'mps','device','dtype','result','runtime','system','machine','macos_version','hardware',
        'network_errno','outside_read_errno','outside_write_errno','model_opened','training_performed','inference_available'}
    if not isinstance(value,dict) or set(value)!=expected:raise ValueError('probe observation fields')
    if (value['device']!=device or value['dtype']!='float32' or type(value['result']) is not float
        or not math.isfinite(value['result']) or value['result']!=4.0 or value['runtime']!=c.RUNTIME
        or (value['system'],value['machine'],value['macos_version'],value['hardware'])!=('Darwin','arm64','15.6.1','Apple M2 Max')):
        raise ValueError('probe runtime, platform or arithmetic mismatch')
    if any(type(value[key]) is not int or value[key] not in (errno.EACCES,errno.EPERM)
           for key in ('network_errno','outside_read_errno','outside_write_errno')):
        raise ValueError('native boundary evidence missing')
    if any(value[key] is not False for key in ('model_opened','training_performed','inference_available')):
        raise ValueError('probe scope differs')
    memory=value['mps']
    if device=='cpu':
        if memory is not None:raise ValueError('CPU probe cannot report MPS allocation')
    elif (not isinstance(memory,dict) or set(memory)!={'driver_bytes','active_bytes','recommended_bytes','sample_count','peak_driver_bytes'}
          or any(type(v) is not int or v<0 for v in memory.values()) or memory['sample_count']<1
          or not memory['driver_bytes']<=memory['peak_driver_bytes']<=c.STAGE_LIMITS['sampled_mps_driver_bytes']):
        raise ValueError('native MPS resource evidence missing or over limit')
    return value


class DeviceProbe(process.NativeWorker):
    """Same reviewed lifetime supervisor; fixed helper, no assets in its read fence."""
    def __init__(self,receipt,device,check_stop=lambda:None,*,job_parent=None):
        self.process=None;self.creation_time=None;self.lock_fd=None;self.sequence=0;self.buffer=b'';self.stderr=b''
        self.samples=[];self.checkpoint_observations=[];self._caller_check_stop=check_stop;self.receipt=receipt;self.closed=False
        self.started=time.monotonic();self.signal_outcome=None;self.stop_reason=None;self.profile_revision=None
        self._probe_deadline=self.started+c.STAGE_LIMITS['verify_seconds']
        self.stage_deadline=self._probe_deadline;self._ensure_lifetime()
        self.history,self.history_revision=verified_numerical_history(device)
        self.source_revision=self.history['source_revision'];self.probe_revision=verified_probe_sources()
        if receipt.asset_revision!=c.ASSET_REVISION:raise ValueError('asset revision mismatch')
        if (platform.system(),platform.machine(),platform.mac_ver()[0])!=('Darwin','arm64','15.6.1'):
            raise ValueError('probe unavailable on this platform')
        self.hardware=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],
            env={'PATH':'/usr/bin:/bin:/usr/sbin:/sbin'},text=True,timeout=2).strip()
        if self.hardware!='Apple M2 Max':raise ValueError('unmeasured hardware')
        self.python=ROOT/'examples/standard_tools/.venv/bin/python'
        if not self.python.is_file():raise ValueError('optional runtime missing')
        if psutil.virtual_memory().available<c.RESOURCE_POLICY['minimum_parent_available_bytes_before_open']:
            raise ValueError('insufficient parent available memory')
        self.check_stop();receipt.recheck(self.check_stop)
        parent=Path(job_parent) if job_parent else Path(tempfile.mkdtemp(prefix='modellab-device-check-'))
        parent.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(parent).free<c.STAGE_LIMITS['cleanup_reserve_bytes']:raise ValueError('insufficient probe volume space')
        self.job=Path(tempfile.mkdtemp(prefix='probe-',dir=parent)).resolve()
        (self.job/'output').mkdir();(parent/'outside-sentinel').write_bytes(b'disposable boundary sentinel')
        self.session_revision=c.digest({'job':self.job.name,'nonce':uuid.uuid4().hex})
        try:
            roots=[self.job,ROOT/PROBE_PATH,ROOT/'runtime/chat_tuning/policy.json',
                   self.python.parent.parent.resolve(),self.python.resolve().parent.parent]
            # Exec only of the interpreter and /usr/sbin/sysctl, which probe.py
            # runs to read the CPU name; signals only to itself. A real probe
            # child runs on cpu and mps under these (test_native_pilot_profile).
            self.profile=process.seatbelt_profile(roots,self.job,executables=[
                *process.interpreter_executables(self.python),Path('/usr/sbin/sysctl')])
            self.profile_revision=hashlib.sha256(self.profile.encode()).hexdigest()
            # Recorded; passed inline (-p) so nothing is re-read from disk.
            (self.job/'profile.sb').write_text(self.profile)
            self.process=subprocess.Popen(['/usr/bin/sandbox-exec','-p',self.profile,str(self.python),'-I',
                str(ROOT/PROBE_PATH),str(self.job),device],cwd=self.job,env=process.runtime_environment(self.job),
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True,bufsize=0)
            self.creation_time=psutil.Process(self.process.pid).create_time();self._start_watchdog()
            self.observation=validate_probe_observation(self.command('probe',{}),device)
        except BaseException:
            self.abort();raise

    def check_stop(self):
        super().check_stop()
        if time.monotonic()>=self._probe_deadline:raise TimeoutError('device verification lifetime deadline')


def check_training_device(receipt,device,app_instance_revision,check_stop=lambda:None,*,job_parent=None,worker_factory=None):
    """Return reaped historical evidence; registry publication remains Task 3's job."""
    if not isinstance(app_instance_revision,str) or re.fullmatch('[0-9a-f]{64}',app_instance_revision) is None:
        raise ValueError('server app-instance identity required')
    check_stop()
    dependencies=dependency_fingerprint(receipt,device)
    worker=(construct_owned(DeviceProbe,receipt,device,check_stop,job_parent=job_parent)
            if worker_factory is None else worker_factory(receipt,device,check_stop,job_parent=job_parent))
    try:
        observation=worker.observation
        close_observation=worker.close()
        validate_probe_observation({**observation,'mps':close_observation['mps']},device)
        check_stop();receipt.recheck(check_stop)
        history,revision=verified_numerical_history(device)
        if (history,revision)!=(worker.history,worker.history_revision) or dependency_fingerprint(receipt,device)!=dependencies:
            raise ValueError('probe dependencies changed before publication')
        supervisor_bytes=_bounded_file(worker.job/'supervisor.json',2**20)
        supervisor=json.loads(supervisor_bytes)
        if (supervisor['return_code']!=0 or not supervisor['child_exit_confirmed'] or supervisor['stop_reason'] is not None
            or supervisor['source_revision']!=worker.source_revision or supervisor['profile_revision']!=worker.profile_revision
            or supervisor['rss_sample_count']<1 or worker._watchdog_thread.is_alive()):
            raise ValueError('probe lifetime receipt incomplete')
        proof={'dependencies':dependencies,'observation':observation,'close_observation':close_observation,
            'supervisor':{k:v for k,v in supervisor.items() if k not in ('samples','checkpoint_observations')},
            'supervisor_sha256':hashlib.sha256(supervisor_bytes).hexdigest(),'history_revision':revision,
            'source_revision':worker.source_revision,'probe_revision':worker.probe_revision,
            'app_instance_revision':app_instance_revision,'session_revision':worker.session_revision,
            'asset_revision':receipt.asset_revision,'guard_policy_revision':c.GUARD_POLICY_SHA256}
        evidence=c.digest(proof)
        result=c.DeviceCheck(scope='queue-eligibility-only',device=device,observed_device=observation['device'],
            dtype=observation['dtype'],probe_result=observation['result'],app_instance_revision=app_instance_revision,
            source_revision=worker.source_revision,probe_revision=worker.probe_revision,numerical_history_revision=revision,
            runtime_revision=c.RUNTIME_SHA256,guard_policy_revision=c.GUARD_POLICY_SHA256,
            profile_revision=worker.profile_revision,session_revision=worker.session_revision,evidence_revision=evidence,
            asset_revision=receipt.asset_revision,native_device_verified=True,guard_boundary_verified=True,
            parent_backstop_verified=True,resource_checks_verified=True,model_opened=False,training_performed=False,
            inference_available=False,**{key:observation[key] for key in ('system','machine','macos_version','hardware')})
        raw=json.dumps({'proof':proof,'check':result.model_dump(mode='json')},allow_nan=False).encode()
        if len(raw)>c.MAX_RECEIPT_BYTES:raise ValueError('completed probe evidence bound')
        with (worker.job/'completed-evidence.json').open('xb') as out:
            out.write(raw);out.flush();os.fsync(out.fileno())
        return result
    finally:
        cleanup_owned(worker)
