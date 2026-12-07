"""Trusted own-examples executable for the preparation, training and held-back evaluation roles;
launch/source authority belongs to the parent.

Startup is one bounded inherited readonly descriptor, never an HTTP-selected
path. The later custom supervisor must approve exact sources/runtime/guard and
retain actual lease/access custody before launch. This file grants no readiness.
"""
import hashlib
import os
from pathlib import Path
import stat
import sys

# Only fixed adjacent installation roots, not cwd or ambient PYTHONPATH.
_ROOT=Path(__file__).resolve().parents[3]
if __package__ in (None,''):
    sys.path.insert(0,str(_ROOT/'server'))
    sys.path.insert(0,str(_ROOT/'examples/standard_tools'))

from qwen_examples.common import canonical, digest, MAX_COMBINED_BYTES
from qwen_examples.identity import validate_identity, validate_input_receipt
from qwen_examples.owned_io import OwnedIO, strict_json, stamp, _require
from qwen_examples.protocol import MAX_REQUEST, decode_request, encode_reply
from qwen_examples.worker import RecipeBackend, Worker


def read_startup(fd):
    import fcntl
    _require(type(fd) is int and fd>=0)
    node=os.fstat(fd)
    _require(stat.S_ISREG(node.st_mode) and node.st_nlink==1 and node.st_uid==os.getuid()
             and stat.S_IMODE(node.st_mode)==0o400 and 0<node.st_size<=8192
             and fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_ACCMODE==os.O_RDONLY)
    # pread never changes the parent's inherited open-file-description offset.
    raw=os.pread(fd,8193,0)
    _require(len(raw)==node.st_size and stamp(node)==stamp(os.fstat(fd)))
    return strict_json(raw)


def validate_inputs(receipt_bytes,rows_bytes,role,operation_id):
    receipt=validate_input_receipt(strict_json(receipt_bytes));rows=strict_json(rows_bytes)
    _require(role in ('prepare-train','prepare-heldout')
             and receipt['operation_id']==operation_id
             and receipt['group']==('train' if role=='prepare-train' else 'heldout')
             and receipt['input_bytes']==len(rows_bytes)
             and receipt['input_sha256']==hashlib.sha256(rows_bytes).hexdigest())
    _require(type(rows) is list and len(rows)==len(receipt['rows']))
    for row,record in zip(rows,receipt['rows']):
        _require(type(row) is dict and row.get('id')==record['id'] and row.get('split')==record['split']
                 and digest(row)==record['source_sha256'])
    return receipt,rows


def validate_training_inputs(receipt_bytes,rows_bytes,identity_bytes,operation_id):
    """The training role's staged receipt, prepared train rows and identity.

    Row-level checks (labels, bounds, the source digests) are RecipeBackend's.
    """
    receipt=validate_input_receipt(strict_json(receipt_bytes));rows=strict_json(rows_bytes)
    identity=validate_identity(strict_json(identity_bytes))
    _require(receipt['operation_id']==operation_id and receipt['group']=='train'
             and receipt['input_bytes']==len(rows_bytes)
             and receipt['input_sha256']==hashlib.sha256(rows_bytes).hexdigest()
             and type(rows) is list and len(rows)==len(receipt['rows']))
    return receipt,rows,identity


def sandboxed():
    """Affirmative kernel report that this process runs under a macOS sandbox.

    False on any other platform or if the check is unavailable, so every caller
    refuses rather than assumes a guard.
    """
    if sys.platform!='darwin':return False
    import ctypes
    try:check=ctypes.CDLL('/usr/lib/libSystem.B.dylib').sandbox_check
    except (OSError,AttributeError):return False
    check.restype=ctypes.c_int;check.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.c_int)
    return check(os.getpid(),None,0)==1


def guard_probe(owned):
    """Show the sandbox refuses the network and the sentinel beside the job folder."""
    import errno,socket
    # The probes below must never run unguarded: refuse before touching the
    # network or any path unless the kernel reports this process sandboxed.
    if not sandboxed():raise ValueError('guard_probe_failed')
    def denied(fn):
        try:fn()
        except OSError as error:
            if error.errno in (errno.EACCES,errno.EPERM):return error.errno
            raise ValueError('guard_probe_failed') from None
        raise ValueError('guard_probe_failed')
    with socket.socket() as connection:
        network=denied(lambda:connection.connect(('127.0.0.1',9)))
    # The parent places this sentinel beside the job folder. Both probes only
    # open it: nothing is ever created, truncated or written, even if a
    # broken guard let an open succeed (the descriptor is closed at once).
    sentinel=str(owned.path.parent/'outside-sentinel')
    def opened(flags):os.close(os.open(sentinel,flags|os.O_NOFOLLOW|os.O_NONBLOCK))
    return dict(network_errno=network,outside_read_errno=denied(lambda:opened(os.O_RDONLY)),
                outside_write_errno=denied(lambda:opened(os.O_WRONLY)))


class TrainingBackend(RecipeBackend):
    """The lesson's recipe on the person's prepared train rows (worker.RecipeBackend)."""
    def probe(self):
        return guard_probe(self.owned)


class PreparationBackend:
    def __init__(self,owned,rows):
        self.owned=owned;self.rows=rows
    def probe(self):
        return guard_probe(self.owned)
    def _publish(self,name,value):
        raw=canonical(value);self.owned.write_output(name,raw)
        return dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
    def prepare(self,group):
        self.owned.verify_snapshot()
        # No recipe/maths/model import: both roles are tokeniser-only.
        from chat_tuning.common import check_runtime,check_snapshot,policy
        check_runtime();check_snapshot(self.owned.model_directory,weights=False)
        from transformers import AutoTokenizer
        from qwen_examples.prepare import prepare_rows
        tokenizer=AutoTokenizer.from_pretrained(self.owned.model_directory,local_files_only=True,trust_remote_code=False)
        _require((tokenizer.eos_token_id,tokenizer.pad_token_id)==(151645,151643))
        config=strict_json(self.owned._read('model','tokenizer_config.json',64*1024*1024))
        _require(hashlib.sha256(config['chat_template'].encode('utf-8')).hexdigest()==policy()['template_revision'])
        outcomes=prepare_rows(tokenizer,self.rows)
        self.owned.recheck()
        return {**self._publish('preparation.json',outcomes),'row_count':len(outcomes)}
    def close(self):
        return self._publish('close.json',{'status':'closed'})


def evaluation_worker(owned,manifest):
    """An arm of the held-back comparison: the staged held-back rows, identity and (tuned) save."""
    from qwen_examples.evaluate import EvaluationBackend,EvaluationWorker
    receipt_raw=owned.read_input('receipt.json',262144);rows_raw=owned.read_input('rows.json',MAX_COMBINED_BYTES)
    identity_raw=owned.read_input('identity.json',65536)
    receipt=validate_input_receipt(strict_json(receipt_raw));rows=strict_json(rows_raw)
    identity=validate_identity(strict_json(identity_raw))
    _require(receipt['operation_id']==manifest['operation_id'] and receipt['group']=='heldout'
             and receipt['input_bytes']==len(rows_raw)
             and receipt['input_sha256']==hashlib.sha256(rows_raw).hexdigest())
    adapter=None
    if manifest['role']=='evaluate-tuned':
        described=strict_json(owned.read_input('adapter.json',4096))
        _require(type(described) is dict and set(described)=={'step','sha256'} and described['step'] in (0,1,4,8,12))
        raw=owned.read_input('adapter.safetensors',16*1024*1024)
        _require(hashlib.sha256(raw).hexdigest()==described['sha256'])
        adapter=(raw,described['sha256'],described['step'])
    backend=EvaluationBackend(owned,manifest['role'],receipt,identity,rows,adapter,probe=lambda:guard_probe(owned))
    return EvaluationWorker(backend,rows,manifest['operation_id'],receipt['input_sha256'],digest(identity),
                            identity['preparation_revision'])


def main(argv=None,*,stdin=None,stdout=None):
    argv=sys.argv[1:] if argv is None else argv
    stdin=sys.stdin.buffer if stdin is None else stdin
    stdout=sys.stdout.buffer if stdout is None else stdout
    owned=None;request=None;status=70
    try:
        _require(len(argv)==1 and type(argv[0]) is str and argv[0].isascii() and argv[0].isdigit())
        manifest=read_startup(int(argv[0]))
        owned=OwnedIO(manifest,Path.cwd())
        if manifest['role'] in ('evaluate-base','evaluate-tuned'):
            worker=evaluation_worker(owned,manifest)
        elif manifest['role']=='train':
            receipt,rows,identity=validate_training_inputs(owned.read_input('receipt.json',262144),
                owned.read_input('rows.json',MAX_COMBINED_BYTES),owned.read_input('identity.json',65536),
                manifest['operation_id'])
            worker=Worker('train',TrainingBackend(owned,receipt,identity,rows),receipt,identity=identity)
        else:
            receipt,rows=validate_inputs(owned.read_input('receipt.json',262144),
                owned.read_input('rows.json',MAX_COMBINED_BYTES),manifest['role'],manifest['operation_id'])
            worker=Worker(manifest['role'],PreparationBackend(owned,rows),receipt)
        while True:
            request=None
            raw=stdin.readline(MAX_REQUEST+1)
            if not raw:
                status=0 if worker.closed else 70
                break
            request=decode_request(raw)
            response=worker.dispatch(raw)
            stdout.write(response);stdout.flush()
            if worker.closed:
                status=0
                break
    except BaseException:
        # No traceback, exception text or private input is emitted. The parent
        # handles an incomplete frame as failure and retains process custody.
        if request is not None:
            try:
                stdout.write(encode_reply(request['command'],{'error':'worker_failed'},request['sequence']))
                stdout.flush()
            except BaseException:pass
        status=70
    finally:
        if owned is not None:
            try:owned.close()
            except BaseException:status=70
    return status


def cli():
    # The trusted supervisor must launch the pinned interpreter with -I under
    # its sandbox. Refuse ambient PYTHONPATH/user-site execution, and any
    # unsandboxed execution, before reading any input.
    if sys.flags.isolated != 1 or not sandboxed():return 70
    return main()


if __name__=='__main__':raise SystemExit(cli())
