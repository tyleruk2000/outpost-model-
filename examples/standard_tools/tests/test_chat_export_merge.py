"""Float variants for a saved chat adapter: merge parity, fences and evidence.

These tests build a tiny random Qwen3 model in a temporary folder, so they need
no model files. The real 0.6B run is described in docs/export-for-ollama.md.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')
from safetensors.torch import save as serialise  # noqa: E402

from chat_export import merge  # noqa: E402

ADAPTER = {'bias': 'none', 'lora_alpha': 16, 'lora_dropout': 0.0, 'r': 8,
           'target_modules': ['q_proj', 'v_proj']}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def base(tmp_path):
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
        max_position_embeddings=64)
    model = transformers.Qwen3ForCausalLM(config).to(torch.float32)
    folder = tmp_path / 'base'
    model.save_pretrained(folder, safe_serialization=True)
    for name in merge.CARRIED_FILES:
        (folder / name).write_text('stand-in ' + name)
    return folder


def _adapter(tmp_path, base, *, zero_b=False, extra=None, nonfinite=False, name='step_12.pt'):
    config = json.loads((base / 'config.json').read_text())
    hidden = config['hidden_size']
    outs = {'q_proj': config['num_attention_heads'] * config['head_dim'],
            'v_proj': config['num_key_value_heads'] * config['head_dim']}
    generator = torch.Generator().manual_seed(1)
    tensors = {'rng.cpu': torch.get_rng_state().clone()}
    for layer in range(config['num_hidden_layers']):
        for projection, out in outs.items():
            stem = f'base_model.model.model.layers.{layer}.self_attn.{projection}'
            tensors[f'adapter.{stem}.lora_A.default.weight'] = torch.randn(8, hidden, generator=generator) * 0.1
            b = torch.zeros(out, 8) if zero_b else torch.randn(out, 8, generator=generator) * 0.1
            tensors[f'adapter.{stem}.lora_B.default.weight'] = b
            tensors[f'adam.exp_avg.{stem}.lora_A.default.weight'] = torch.zeros(8, hidden)
    if nonfinite:
        key = next(k for k in tensors if k.endswith('lora_B.default.weight'))
        tensors[key][0, 0] = float('nan')
    if extra:
        tensors['adapter.' + extra] = torch.zeros(2, 2)
    manifest = {'version': 1, 'step': 12, 'identity': {'device': 'cpu'}}
    path = tmp_path / name
    path.write_bytes(serialise(tensors, metadata={'manifest': json.dumps(manifest)}))
    return path


PROMPTS = {'case-a': [1, 5, 9, 2, 7, 3], 'case-b': [4, 4, 8, 1]}


def test_merged_copy_matches_the_unmerged_adapter_and_keeps_the_base(tmp_path, base):
    adapter = _adapter(tmp_path, base)
    before = {p.name: _sha(p) for p in base.iterdir()}
    receipt = merge.build_variants(base, adapter, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER)

    assert receipt['merge_parity']['passed'] is True
    assert receipt['merge_parity']['max_abs'] <= merge.TOLERANCES['max_abs']
    assert receipt['merge_parity']['mean_abs'] <= merge.TOLERANCES['mean_abs']
    assert receipt['merge_parity']['positions'] == 10
    # The canonical base copy gives exactly the original base's numbers.
    assert receipt['base_round_trip']['max_abs'] == 0.0
    # The adapter really changes the outputs: a separate measurement, not a tolerance.
    assert receipt['tuned_versus_base']['max_abs'] > 0
    assert {p.name: _sha(p) for p in base.iterdir()} == before
    assert receipt['base_unchanged'] is True
    for variant in ('base-fp32', 'merged-fp32'):
        assert (tmp_path / 'out' / variant / 'model.safetensors').is_file()
        assert receipt['variants'][variant]['sha256'] == _sha(tmp_path / 'out' / variant / 'model.safetensors')
    assert json.loads((tmp_path / 'out' / 'receipt.json').read_text()) == receipt


def test_tokeniser_and_licence_files_travel_with_both_copies_unchanged(tmp_path, base):
    adapter = _adapter(tmp_path, base)
    receipt = merge.build_variants(base, adapter, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER)
    for variant in ('base-fp32', 'merged-fp32'):
        for name in merge.CARRIED_FILES:
            assert _sha(tmp_path / 'out' / variant / name) == _sha(base / name)
        assert receipt['variants'][variant]['carried_files'] == {n: _sha(base / n) for n in merge.CARRIED_FILES}


def test_one_coordinate_is_base_plus_scaled_b_times_a(tmp_path, base):
    adapter = _adapter(tmp_path, base)
    receipt = merge.build_variants(base, adapter, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER)
    c = receipt['coordinate']
    assert c['scale'] == 2.0
    assert c['parameter'] == 'model.layers.0.self_attn.q_proj.weight'
    assert len(c['b_row']) == len(c['a_column']) == 8
    dot = sum(b * a for b, a in zip(c['b_row'], c['a_column']))
    assert c['b_times_a'] == pytest.approx(dot, abs=1e-6)
    assert c['merged'] == pytest.approx(c['base'] + c['scale'] * dot, abs=1e-6)
    assert c['merged'] != c['base']


def test_zero_update_merges_to_the_same_numbers_as_the_base(tmp_path, base):
    adapter = _adapter(tmp_path, base, zero_b=True)
    receipt = merge.build_variants(base, adapter, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER)
    assert receipt['tuned_versus_base']['max_abs'] == 0.0
    assert receipt['merge_parity']['passed'] is True


def test_the_tied_output_matrix_stays_tied(tmp_path, base):
    adapter = _adapter(tmp_path, base)
    receipt = merge.build_variants(base, adapter, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER)
    for variant in ('base-fp32', 'merged-fp32'):
        assert receipt['variants'][variant]['tie_word_embeddings'] is True
        assert receipt['variants'][variant]['stores_lm_head'] is False
        assert receipt['variants'][variant]['dtype'] == 'float32'


def test_changed_adapter_identity_is_refused(tmp_path, base):
    adapter = _adapter(tmp_path, base)
    with pytest.raises(ValueError, match='adapter identity'):
        merge.build_variants(base, adapter, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER,
                             expected_adapter_sha256='0' * 64)
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('kind', ['extra', 'nonfinite'])
def test_unexpected_or_nonfinite_adapter_tensors_are_refused(tmp_path, base, kind):
    adapter = _adapter(tmp_path, base, extra='base_model.model.lm_head.weight' if kind == 'extra' else None,
                       nonfinite=kind == 'nonfinite')
    with pytest.raises(ValueError, match='adapter'):
        merge.build_variants(base, adapter, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER)
    assert not (tmp_path / 'out').exists()


def test_output_folder_must_be_new_and_outside_the_base(tmp_path, base):
    adapter = _adapter(tmp_path, base)
    (tmp_path / 'taken').mkdir()
    with pytest.raises(ValueError, match='output'):
        merge.build_variants(base, adapter, tmp_path / 'taken', PROMPTS, adapter_config=ADAPTER)
    with pytest.raises(ValueError, match='output'):
        merge.build_variants(base, adapter, base / 'inside', PROMPTS, adapter_config=ADAPTER)
    assert not (base / 'inside').exists()


def test_a_failure_part_way_leaves_no_output(tmp_path, base, monkeypatch):
    adapter = _adapter(tmp_path, base)

    def fail(*args, **kwargs):
        raise RuntimeError('disk full')
    monkeypatch.setattr(merge, '_reload_logits', fail)
    with pytest.raises(RuntimeError):
        merge.build_variants(base, adapter, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER)
    assert not (tmp_path / 'out').exists()
    assert not any(p.name.startswith('.out') for p in tmp_path.iterdir())


def _logits(rows):
    return {'case': torch.tensor(rows, dtype=torch.float32)}


def test_comparison_counts_a_swap_inside_the_tie_margin_as_a_tie():
    # Eighteen unchanged logits keep the mean difference under its own limit.
    reference = _logits([[1.0, 1.0005] + [0.0] * 18])
    candidate = _logits([[1.0004, 1.0] + [0.0] * 18])
    result = merge.compare_logits(reference, candidate)
    assert result['top_id_differences'] == 1
    assert result['top_id_differences_outside_tie_margin'] == 0
    assert result['passed'] is True


def test_comparison_fails_a_clear_top_change_or_a_large_difference():
    swapped = merge.compare_logits(_logits([[1.0, 0.0, 0.0]]), _logits([[0.0, 1.0, 0.0]]))
    assert swapped['top_id_differences_outside_tie_margin'] == 1
    assert swapped['passed'] is False
    large = merge.compare_logits(_logits([[5.0, 0.0]]), _logits([[5.0, 0.01]]))
    assert large['max_abs'] == pytest.approx(0.01)
    assert large['passed'] is False


def test_comparison_refuses_non_finite_numbers_and_mismatched_shapes():
    with pytest.raises(ValueError, match='finite'):
        merge.compare_logits(_logits([[1.0, float('inf')]]), _logits([[1.0, 0.0]]))
    with pytest.raises(ValueError, match='shape'):
        merge.compare_logits(_logits([[1.0, 0.0]]), _logits([[1.0, 0.0, 0.0]]))


def _own_example_save(tmp_path, base):
    """A save written by the own-examples child's own code (qwen_examples/checkpoint.py)."""
    from peft import LoraConfig, TaskType, get_peft_model
    from qwen_examples.checkpoint import save_bytes
    from qwen_examples.identity import REVISIONS
    model = transformers.AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    peft_model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, **ADAPTER))
    named = {n: p for n, p in peft_model.named_parameters() if p.requires_grad}
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for n, p in named.items():
            if 'lora_B' in n:
                p.copy_(torch.randn(p.shape, generator=generator) * 0.1)
    optimiser = torch.optim.AdamW(named.values())
    identity = dict(version=1, kind='qwen_examples', device='cpu', optimiser_start='fresh', effective_private=True,
                    **{key: f'{i:064x}' for i, key in enumerate(REVISIONS)})
    raw, result = save_bytes(0, named, optimiser, identity)
    path = tmp_path / 'step-0.safetensors'
    path.write_bytes(raw)
    return path, result['sha256'], {n: p.detach().clone() for n, p in named.items()}


def test_an_own_examples_save_is_read_and_merged_like_a_lesson_step(tmp_path, base):
    path, sha, named = _own_example_save(tmp_path, base)
    tensors, manifest, found = merge.read_adapter(path, 2, expected_sha256=sha)
    assert manifest['kind'] == 'qwen_examples' and manifest['step'] == 0 and found == sha
    assert set(tensors) == set(named) and all(torch.equal(tensors[n], named[n]) for n in named)
    receipt = merge.build_variants(base, path, tmp_path / 'out', PROMPTS, adapter_config=ADAPTER,
                                   expected_adapter_sha256=sha)
    assert receipt['merge_parity']['passed'] is True and receipt['step'] == 0
    assert receipt['tuned_versus_base']['max_abs'] > 0
