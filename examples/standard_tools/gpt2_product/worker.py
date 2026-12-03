"""Fixed product child: exact supplied base, inert inspection and finite forward.

No training data is opened by preflight and no optimiser is created. Later
product commands are reserved by the protocol and fail closed until implemented.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpt2_product.protocol import encode, decode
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


def main(job):
    runtime = runtime_versions()
    if runtime != POLICY['runtime']:
        raise ValueError('Fixed optional runtime differs')
    launch = json.loads((job / 'launch.json').read_text())
    if launch['source_revision'] != checked_sources() or launch['policy'] != POLICY:
        raise ValueError('Launch source/policy identity differs')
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
        exact(payload)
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
            if base is None:
                raise ValueError('Inspect exact base before preflight')
            try:
                result = preflight(base)
            except (ValueError, RuntimeError):
                result = {'error':{'code':'preflight_failed'}}
        elif command == 'close':
            result = {'closed':True}
        else:
            raise ValueError('Product command is not implemented')
        result['operation_cpu_seconds'] = time.process_time() - cpu
        result['operation_wall_seconds'] = time.monotonic() - wall
        sys.stdout.buffer.write(encode(command, result, sequence, request=False))
        sys.stdout.buffer.flush()
        if command == 'close':
            return


if __name__ == '__main__':
    main(Path(sys.argv[1]))
