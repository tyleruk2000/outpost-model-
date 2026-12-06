"""Make the two FP32 copies an export starts from, and check they agree.

Step one of the export plan (docs/superpowers/plans/2026-12-03-chat-model-fine-tuning.md,
Task 7). A LoRA adapter keeps the base weights W fixed and learns two small matrices
A (r x in) and B (out x r). The model uses W x + scale * B (A x), with scale =
alpha / r. Merging stores W' = W + scale * (B @ A) once, so a runtime that knows
nothing about adapters (llama.cpp, Ollama) can read the tuned model. This module:

1. opens the original base in FP32 and saves an untouched copy ("base-fp32"),
2. adds the saved adapter and records its outputs on fixed token IDs (unmerged),
3. merges it, saves "merged-fp32", reopens that copy fresh and records it again,
4. compares the two with tolerances declared here before any run.

It reads the base folder and the adapter file and writes only a new output
folder. It downloads nothing and changes nothing else. The adapter can be a chat
lesson step or an own-examples save (qwen_examples/checkpoint.py): both keep the
same adapter.* tensor names and a manifest with the step. Conversion to GGUF is
convert.py, the second check is reference.py, and the Ollama import is the app's.
"""
import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import torch

# Declared before the first measurement (plan Task 7). max_abs and mean_abs are
# limits on |unmerged - merged| over every logit of every position. The margin is
# twice max_abs: if no logit moves by more than max_abs, the best two can only
# swap when they were already within 2 * max_abs of each other.
TOLERANCES = {'max_abs': 1e-3, 'mean_abs': 1e-4, 'tie_margin': 2e-3}
MAX_ADAPTER_BYTES = 16 * 2**20
# Copied byte for byte into both copies: a GGUF converter reads the tokeniser
# and chat template from these, and Apache-2.0 (section 4) asks that the licence
# travel with modified weights.
CARRIED_FILES = ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'LICENSE')
_NAME = re.compile(r'base_model\.model\.model\.layers\.(\d+)\.self_attn\.([qv])_proj\.lora_([AB])\.default\.weight')


def _sha256(path):
    """Return the SHA-256 of one file, read in blocks."""
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _folder_hashes(folder):
    """Return {name: sha256} for every file directly in a folder."""
    return {p.name: _sha256(p) for p in sorted(Path(folder).iterdir()) if p.is_file()}


def read_adapter(path, layers, *, expected_sha256=None):
    """Read the adapter tensors from one saved lesson step.

    Returns (tensors, manifest, sha256). Only adapter.* tensors are used; the
    optimiser and random state in the same file are left alone. Refuses a file
    whose identity, names or values are not those of a q/v adapter on every layer.
    """
    from safetensors import safe_open
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_ADAPTER_BYTES:
        raise ValueError('adapter file missing, linked or too large')
    sha = _sha256(path)
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError('adapter identity differs from the expected saved step')
    with safe_open(str(path), 'pt') as stream:
        manifest = json.loads((stream.metadata() or {}).get('manifest', 'null'))
        tensors = {k[len('adapter.'):]: stream.get_tensor(k) for k in stream.keys() if k.startswith('adapter.')}
    expected = {f'base_model.model.model.layers.{layer}.self_attn.{p}_proj.lora_{arm}.default.weight'
                for layer in range(layers) for p in 'qv' for arm in 'AB'}
    if set(tensors) != expected or not all(_NAME.fullmatch(n) for n in tensors):
        raise ValueError('adapter names are not one q/v pair per layer')
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError('adapter values must be finite FP32')
    if not isinstance(manifest, dict) or type(manifest.get('step')) is not int:
        raise ValueError('adapter manifest missing its step')
    return tensors, manifest, sha


def compare_logits(reference, candidate, tolerances=TOLERANCES):
    """Compare two {case: logits (T, V)} maps position by position.

    Returns the largest and mean absolute difference, how many positions changed
    their highest-scoring token, how many of those were not near-ties in the
    reference, and whether every declared limit held.
    """
    if set(reference) != set(candidate):
        raise ValueError('cases differ between the two sets of logits')
    diffs, positions, top, outside = [], 0, 0, 0
    for case in sorted(reference):
        a, b = reference[case].double(), candidate[case].double()
        if a.shape != b.shape or a.ndim != 2:
            raise ValueError('logit shape differs for ' + case)
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError('logits must be finite')
        diffs.append((a - b).abs().reshape(-1))
        positions += a.shape[0]
        best_a, best_b = a.argmax(-1), b.argmax(-1)
        for t in torch.nonzero(best_a != best_b).reshape(-1).tolist():
            top += 1
            # (V) at one position: the gap between the reference's top two.
            two = a[t].topk(2).values
            if float(two[0] - two[1]) > tolerances['tie_margin']:
                outside += 1
    every = torch.cat(diffs)
    max_abs, mean_abs = float(every.max()), float(every.mean())
    return {'positions': positions, 'values': int(every.numel()), 'max_abs': max_abs, 'mean_abs': mean_abs,
            'top_id_differences': top, 'top_id_differences_outside_tie_margin': outside,
            'tolerances': dict(tolerances),
            'passed': max_abs <= tolerances['max_abs'] and mean_abs <= tolerances['mean_abs'] and outside == 0}


def _open(folder):
    """Open one local Qwen3 folder in FP32 on the CPU, with no remote code."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, trust_remote_code=False,
                                                 use_safetensors=True, attn_implementation='eager',
                                                 dtype=torch.float32)
    if type(model).__name__ != 'Qwen3ForCausalLM':
        raise ValueError('only the supported Qwen3 architecture is merged here')
    model.config.use_cache = False
    return model.eval()


@torch.no_grad()
def _logits(model, prompts):
    """Return {case: logits (T, V)} for each fixed list of token IDs."""
    out = {}
    for case, ids in sorted(prompts.items()):
        x = torch.tensor([ids], dtype=torch.long)  # (1, T)
        out[case] = model(input_ids=x).logits[0].float().clone()  # (T, V)
    return out


def _reload_logits(folder, prompts):
    """Open a saved copy fresh, as another program would, and return its logits."""
    model = _open(folder)
    try:
        return _logits(model, prompts)
    finally:
        del model
        gc.collect()


def _carry(base_dir, folder):
    """Copy the tokeniser and licence files that exist in the base, unchanged."""
    for name in CARRIED_FILES:
        source = base_dir / name
        if source.is_file() and not source.is_symlink():
            shutil.copyfile(source, folder / name)


def _variant(folder):
    """Describe one saved FP32 copy: file hashes, dtype and whether the output matrix is tied."""
    from safetensors import safe_open
    weights = folder / 'model.safetensors'
    with safe_open(str(weights), 'pt') as stream:
        names = set(stream.keys())
        dtypes = {str(stream.get_slice(n).get_dtype()) for n in names}
    config = json.loads((folder / 'config.json').read_text())
    return {'sha256': _sha256(weights), 'bytes': weights.stat().st_size, 'tensors': len(names),
            'dtype': 'float32' if dtypes == {'F32'} else sorted(dtypes),
            'tie_word_embeddings': config.get('tie_word_embeddings'), 'stores_lm_head': 'lm_head.weight' in names,
            'carried_files': {n: _sha256(folder / n) for n in CARRIED_FILES if (folder / n).is_file()}}


def _coordinate(adapter, scale, base_folder, merged_folder):
    """Record one real weight before and after merging, with the numbers that join them.

    Picks the entry of layer 0's q_proj where scale * (B @ A) is largest, so the
    change is easy to see, and reads both values back from the saved files.
    """
    from safetensors import safe_open
    a = adapter['base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight']  # (r, in)
    b = adapter['base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight']  # (out, r)
    delta = b @ a  # (out, in)
    row, column = divmod(int(delta.abs().argmax()), delta.shape[1])
    name = 'model.layers.0.self_attn.q_proj.weight'
    values = {}
    for key, folder in (('base', base_folder), ('merged', merged_folder)):
        with safe_open(str(folder / 'model.safetensors'), 'pt') as stream:
            values[key] = float(stream.get_slice(name)[row:row + 1, column:column + 1].reshape(()))
    return {'parameter': name, 'row': row, 'column': column, 'scale': scale,
            'b_row': b[row].tolist(), 'a_column': a[:, column].tolist(),
            'b_times_a': float(delta[row, column]), **values}


def build_variants(base_dir, adapter_path, out_dir, prompts, *, adapter_config, expected_adapter_sha256=None):
    """Write base-fp32 and merged-fp32 into a new out_dir and return the receipt.

    prompts maps a case name to fixed token IDs. Everything is written into a
    hidden temporary folder beside out_dir and renamed into place only when every
    step has finished, so a failure leaves no partial output.
    """
    from peft import LoraConfig, TaskType, get_peft_model
    base_dir, out_dir = Path(base_dir).resolve(strict=True), Path(out_dir).absolute()
    if out_dir.exists() or out_dir.is_symlink():
        raise ValueError('output folder already exists')
    if out_dir.resolve() == base_dir or base_dir in out_dir.resolve().parents:
        raise ValueError('output folder must be outside the base folder')
    config = json.loads((base_dir / 'config.json').read_text())
    adapter, manifest, adapter_sha = read_adapter(adapter_path, config['num_hidden_layers'],
                                                  expected_sha256=expected_adapter_sha256)
    before = _folder_hashes(base_dir)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    stage = Path(tempfile.mkdtemp(prefix='.' + out_dir.name + '-', dir=out_dir.parent))
    try:
        model = _open(base_dir)
        base_logits = _logits(model, prompts)
        model.save_pretrained(stage / 'base-fp32', safe_serialization=True)
        peft_model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, **adapter_config))
        named = {n: p for n, p in peft_model.named_parameters() if p.requires_grad}
        if set(named) != set(adapter):
            raise ValueError('adapter does not fit this base')
        with torch.no_grad():
            for n, p in named.items():
                if p.shape != adapter[n].shape:
                    raise ValueError('adapter shape does not fit this base: ' + n)
                p.copy_(adapter[n])
        unmerged = _logits(peft_model.eval(), prompts)
        merged_model = peft_model.merge_and_unload()
        merged_model.save_pretrained(stage / 'merged-fp32', safe_serialization=True)
        del model, peft_model, merged_model, named
        gc.collect()
        merged = _reload_logits(stage / 'merged-fp32', prompts)
        base_again = _reload_logits(stage / 'base-fp32', prompts)
        for variant in ('base-fp32', 'merged-fp32'):
            _carry(base_dir, stage / variant)
        scale = adapter_config['lora_alpha'] / adapter_config['r']
        receipt = {
            'version': 1, 'step': manifest['step'], 'adapter_sha256': adapter_sha,
            'adapter_config': adapter_config, 'base_files': before,
            'prompts': {case: list(ids) for case, ids in sorted(prompts.items())},
            'merge_parity': compare_logits(unmerged, merged),
            'base_round_trip': compare_logits(base_logits, base_again),
            'tuned_versus_base': compare_logits(base_logits, merged),
            'variants': {v: _variant(stage / v) for v in ('base-fp32', 'merged-fp32')},
            'coordinate': _coordinate(adapter, scale, stage / 'base-fp32', stage / 'merged-fp32'),
            'runtime': {'python': sys.version.split()[0], 'torch': torch.__version__,
                        'threads': torch.get_num_threads()},
        }
        # tuned_versus_base is a measurement of the update, not a pass or fail.
        receipt['tuned_versus_base'].pop('passed')
        receipt['tuned_versus_base'].pop('tolerances')
        receipt['base_unchanged'] = _folder_hashes(base_dir) == before
        if not receipt['base_unchanged']:
            raise ValueError('base folder changed while it was read')
        (stage / 'receipt.json').write_text(json.dumps(receipt, indent=1, sort_keys=True, allow_nan=False))
        os.rename(stage, out_dir)
        return receipt
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    """Command line: merge one saved lesson step and print the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--base', required=True, help='verified Qwen3-0.6B folder (read only)')
    parser.add_argument('--adapter', required=True, help='a saved lesson step (step_<n>.pt) or own-examples save (step-<n>.safetensors)')
    parser.add_argument('--adapter-sha256', help='refuse the adapter unless it has this hash')
    parser.add_argument('--out', required=True, help='new folder to create')
    parser.add_argument('--inputs', required=True, help='JSON with cases: {name: {input_ids: [...]}}')
    parser.add_argument('--cases', nargs='+', required=True, help='case names to measure')
    parser.add_argument('--policy', required=True, help='runtime/chat_tuning/policy.json, for the adapter recipe')
    args = parser.parse_args()
    cases = json.loads(Path(args.inputs).read_text())['cases']
    prompts = {name: cases[name]['input_ids'] for name in args.cases}
    adapter_config = json.loads(Path(args.policy).read_text())['recipe']['adapter']
    torch.set_num_threads(4)
    receipt = build_variants(args.base, args.adapter, args.out, prompts, adapter_config=adapter_config,
                             expected_adapter_sha256=args.adapter_sha256)
    print(json.dumps({k: receipt[k] for k in ('merge_parity', 'base_round_trip', 'tuned_versus_base',
                                               'base_unchanged')}, indent=1))


if __name__ == '__main__':
    main()
