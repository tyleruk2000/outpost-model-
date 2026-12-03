"""Fixed product child: exact supplied base, inert inspection and finite forward.

No training data is opened by preflight. Training and saved observation use
separate strict launch modes; an observation cannot update or save a state.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2_product.protocol import encode, decode, validate_request
from gpt2_product.execution import (read_json, read_reference, strict_json, canonical, digest,
    MAX_JSON, MAX_LAUNCH, MAX_CHECKPOINT, SessionBudget, validate_operation)
from gpt2_product.supervision import POLICY, checked_sources

PREFLIGHT_PROMPT = 'Rain falls on the garden. A small bird rests beside the stone wall.'
PREFLIGHT_VERSION = 'public-authored-prose-preflight-v1'


def exact(payload, keys=()):
    if set(payload) != set(keys):
        raise ValueError('Unexpected product command fields')


def runtime_versions():
    return {'python':sys.version.split()[0], **{name:importlib.metadata.version(name)
            for name in POLICY['runtime'] if name != 'python'}}


def probe(job):
    result = {}
    try:
        (job.parent / ('outside-sentinel-' + job.name)).read_bytes()
    except PermissionError:
        result['outside_read_refused'] = True
    else:
        raise ValueError('Read fence failed')
    try:
        (job / 'outside-output').write_bytes(b'forbidden')
    except PermissionError:
        result['outside_write_refused'] = True
    else:
        raise ValueError('Write fence failed')
    try:
        with socket.socket() as stream:
            stream.connect(('127.0.0.1', 9))
    except PermissionError:
        result['network_refused'] = True
    else:
        raise ValueError('Network fence failed')
    return result


def preflight(base):
    """Load every exact FP32 tensor, freeze it, and score a fixed public prompt."""
    import torch
    from safetensors.torch import load
    from transformers import GPT2LMHeadModel
    from gpt2_product.admission import open_product_tokeniser
    from gpt2_tuning.inputs import _checked_config, _decode, _file

    torch.set_num_threads(1)
    config = _checked_config(_decode(_file(base, 'config.json')))
    config._attn_implementation = 'eager'
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        model = GPT2LMHeadModel(config).float().eval()
    weights = load(_file(base, 'model.safetensors'))
    weights['lm_head.weight'] = weights['transformer.wte.weight']
    model.load_state_dict(weights, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if (sum(p.numel() for p in model.parameters()) != base.parameter_count
        or any(p.dtype != torch.float32 or p.device.type != 'cpu' for p in model.parameters())):
        raise ValueError('Loaded dtype, device or parameter count differs')
    if any(not torch.equal(value, weights[name]) for name, value in model.state_dict().items()):
        raise ValueError('Loaded parameter identity differs')
    tokenizer = open_product_tokeniser(base)
    ids = tokenizer.encode(PREFLIGHT_PROMPT, add_special_tokens=False)[:base.block_size]
    if len(ids) < 2:
        ids = [base.eos_id, base.eos_id]
    tokens = torch.tensor([ids], dtype=torch.long, device='cpu')
    with torch.inference_mode():
        result = model(input_ids=tokens, labels=tokens, use_cache=False)
    if not torch.isfinite(result.logits).all().item() or not torch.isfinite(result.loss).item():
        raise ValueError('Exact base preflight produced non-finite values')
    if any(not torch.equal(value, weights[name]) for name, value in model.state_dict().items()):
        raise ValueError('Preflight changed a base parameter')
    prompt_digest = hashlib.sha256(json.dumps({'version':PREFLIGHT_VERSION, 'ids':ids},
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'base_digest':base.digest, 'loaded_weights_sha256':next(f.sha256 for f in base.files if f.name == 'model.safetensors'),
            'prompt_version':PREFLIGHT_VERSION, 'prompt_sha256':prompt_digest, 'prompt_tokens':len(ids),
            'finite_logits':True, 'finite_loss':True, 'loss':float(result.loss.item()),
            'parameter_count':base.parameter_count, 'device':'cpu', 'dtype':'float32', 'updates':0}


def check_write_budget(job,extra):
    import os,stat,shutil
    total=0;temporary=0;entries=0
    for parent,dirs,files in os.walk(job,followlinks=False):
        for name in dirs+files:
            entries+=1
            if entries>1024:raise ValueError('Job entry bound')
            path=Path(parent)/name;node=path.lstat()
            if stat.S_ISLNK(node.st_mode):raise ValueError('Job link refused')
            if stat.S_ISREG(node.st_mode):
                total+=node.st_size
                if name.startswith('.') or 'cache' in path.relative_to(job).parts:temporary+=node.st_size
    if total+extra>POLICY['job_bytes'] or temporary+extra>POLICY['temporary_bytes']:raise ValueError('Job write bound')
    if shutil.disk_usage(job).free<POLICY['minimum_disk_free_bytes']-POLICY['job_bytes']+extra:raise ValueError('Write disk bound')


def write_output(job,name,raw,limit):
    import os
    limits={'preparation.json':MAX_JSON,'probabilities.f32':262144}
    if name not in limits or len(raw)>min(limit,limits[name]):raise ValueError('Fixed output byte bound')
    from gpt2_tuning.inputs import _plain_ancestors
    ancestors=_plain_ancestors(job/'output')
    check_write_budget(job,len(raw))
    # Only this fixed name, exclusive descriptor publication, no links followed.
    directory=os.open(job/'output',os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        node=os.fstat(directory)
        fd=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600,dir_fd=directory)
        with os.fdopen(fd,'wb') as stream:stream.write(raw);stream.flush();os.fsync(stream.fileno())
        current=(job/'output').lstat()
        if ((current.st_dev,current.st_ino)!=(node.st_dev,node.st_ino)
                or _plain_ancestors(job/'output')!=ancestors):raise ValueError('Output directory changed')
    finally:os.close(directory)
    return {'name':name,'length':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}


def main(job):
    runtime = runtime_versions()
    if runtime != POLICY['runtime']:
        raise ValueError('Fixed optional runtime differs')
    launch = read_json(job / 'launch.json',limit=MAX_LAUNCH)
    if launch['source_revision'] != checked_sources() or launch['policy'] != POLICY:
        raise ValueError('Launch source/policy identity differs')
    operation=validate_operation(launch['operation']) if launch.get('operation') is not None else None
    budget=SessionBudget.from_dict(launch['session_budget']) if operation is not None else None
    training=None
    prepared_once=False
    compared_once=False
    sequence = 0
    base = None
    for raw in iter(lambda: sys.stdin.buffer.readline(8193), b''):
        if len(raw) > 8192:
            raise ValueError('Request byte bound')
        message = decode(raw)
        sequence += 1
        if message['sequence'] != sequence:
            raise ValueError('Sequence differs')
        command, payload = message['command'], message['payload']
        validate_request(command,payload)
        if budget is not None:budget.check()
        cpu, wall = time.process_time(), time.monotonic()
        if checked_sources() != launch['source_revision'] or runtime_versions() != runtime:
            raise ValueError('Execution source or runtime changed')
        if command == 'probe':
            result = {'guard':probe(job), 'runtime':runtime, 'source_revision':launch['source_revision'], 'available':False}
        elif command == 'inspect':
            if base is not None:
                raise ValueError('Base already inspected')
            from gpt2_product.admission import inspect_product_base, shape_class
            from gpt2_tuning.inputs import _checked_config, _decode
            try:
                base = inspect_product_base(job / 'model', policy=POLICY)
                result = {'base_digest':base.digest, 'parameter_count':base.parameter_count,
                          'tokeniser_revision':base.tokeniser_sha256, 'context_limit':base.block_size,
                          'shape_class':shape_class(_checked_config(_decode(base.config_json))), 'available':False}
            except ValueError:
                result = {'error':{'code':'unsupported_bundle'}}
        elif command == 'preflight':
            if operation is not None:raise ValueError('Preflight is a separate admission operation')
            if base is None:
                raise ValueError('Inspect exact base before preflight')
            try:
                result = preflight(base)
            except (ValueError, RuntimeError):
                result = {'error':{'code':'preflight_failed'}}
        elif command == 'compare':
            if operation is None or operation['mode']!='compare' or base is None or compared_once:
                raise ValueError('Compare one explicitly selected state per observation segment')
            if base.digest!=operation['base_digest']:raise ValueError('Inspected base differs from launch')
            body=strict_json(read_reference(job,operation['files']['preparation'],name='preparation.json',limit=MAX_JSON))
            record=operation['files']['restore']
            read_reference(job,record,name='restore.safetensors',limit=MAX_CHECKPOINT)
            from gpt2_tuning.checkpoint import CheckpointReceipt
            from gpt2_product.comparison import observe_saved,MAX_PROBABILITY_BYTES
            saved=CheckpointReceipt(job/'restore.safetensors',record['sha256'],record['length'],operation['restore_step'])
            observation=operation['observation']
            result,probabilities=observe_saved(base,body,operation['training'],saved,prompt=observation['prompt'],
                expected_prompt_ids=observation['prompt_ids'],source_revision=launch['source_revision'])
            vector=write_output(job,'probabilities.f32',probabilities,MAX_PROBABILITY_BYTES)
            result['probability_vector']={**vector,'vocab_size':len(probabilities)//4,'dtype':'float32-le'}
            compared_once=True
        elif command in ('prepare','open','restore','update','save'):
            if operation is None or base is None:raise ValueError('Inspect an explicitly owned operation first')
            if base.digest!=operation['base_digest']:raise ValueError('Inspected base differs from launch')
            if command=='prepare':
                if operation['mode']!='prepare' or prepared_once:raise ValueError('Prepare once in a preparation operation')
                from gpt2_product.preparation import prepare_documents
                document=strict_json(read_reference(job,operation['files']['documents'],name='documents.json',limit=MAX_JSON))
                prepared=prepare_documents(document,base)
                raw=canonical(prepared.payload())
                result=write_output(job,'preparation.json',raw,MAX_JSON)
                result.update(preparation_revision=prepared.digest,base_digest=base.digest,
                    train_targets=prepared.train_targets,validation_targets=prepared.validation_targets,available=False)
                prepared_once=True
            elif command in ('open','restore'):
                if operation['mode']!='train' or training is not None:raise ValueError('Open one training state per segment')
                if (command=='restore')!=(operation['restore_step'] is not None):raise ValueError('Exact restore intent required')
                body=strict_json(read_reference(job,operation['files']['preparation'],name='preparation.json',limit=MAX_JSON))
                from gpt2_product.training import Training
                if command=='open':training=Training(base,body,operation['training'],source_revision=launch['source_revision'])
                else:
                    record=operation['files']['restore']
                    read_reference(job,record,name='restore.safetensors',limit=MAX_CHECKPOINT)
                    from gpt2_tuning.checkpoint import CheckpointReceipt
                    saved=CheckpointReceipt(job/'restore.safetensors',record['sha256'],record['length'],operation['restore_step'])
                    training=Training.restore(base,body,operation['training'],saved,source_revision=launch['source_revision'])
                result={'step':training.recipe.step,'base_digest':base.digest,
                    'product_preparation_revision':operation['training']['product_preparation_revision'],
                    'numerical_preparation_revision':training.numerical.digest,'goal':operation['training']['goal'],
                    'checkpoint_budget':training.budget,'cpu_threads':1,'device':'cpu','dtype':'float32','available':False}
            elif command=='update':
                if training is None:raise ValueError('Training state required')
                from dataclasses import asdict
                result=asdict(training.update())
            else:
                if training is None:raise ValueError('Training state required')
                check_write_budget(job,2*training.budget['checkpoint_bytes'])
                saved=training.save(job/'output'/payload['name'])
                result={'name':saved.path.name,'length':saved.length,'sha256':saved.sha256,'step':saved.step,
                    'base_digest':base.digest,'product_preparation_revision':operation['training']['product_preparation_revision'],
                    'numerical_preparation_revision':training.numerical.digest,'available':False}
        elif command == 'close':
            result = {'closed':True,'step':training.recipe.step if training else None}
        else:
            raise ValueError('Product command is not implemented')
        if budget is not None:
            budget.check()
            if time.monotonic()-wall>POLICY['stages'][{'inspect':'verify','preflight':'open'}.get(command,command)]:
                raise TimeoutError('Product operation deadline')
        result['operation_cpu_seconds'] = time.process_time() - cpu
        result['operation_wall_seconds'] = time.monotonic() - wall
        sys.stdout.buffer.write(encode(command, result, sequence, request=False))
        sys.stdout.buffer.flush()
        if command == 'close':
            return


if __name__ == '__main__':
    main(Path(sys.argv[1]))
