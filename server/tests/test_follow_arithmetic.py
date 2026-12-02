"""The lesson's selected attention arithmetic comes from the training forward."""
import math
import pytest
import torch
from test_model_debugger_capture import native_runs, fixture  # noqa: F401
from modellab.inspect.model_debugger_capture import capture_cpu
from modellab.inspect.model_debugger_frames import CapturePacket


def test_real_attention_products_and_mlp_sum(native_runs):
    _, blob, original = fixture(native_runs, 0, 0, "tok_emb.weight")
    packet = CapturePacket.model_validate({**original.model_dump(), "include_arithmetic": True})
    record = capture_cpu(packet, blob)
    trace = record.arithmetic
    assert trace is not None
    q, keys, values = torch.tensor(trace.query), torch.tensor(trace.keys), torch.tensor(trace.values)
    products = keys @ q
    assert torch.allclose(products, torch.tensor(trace.dot_products), atol=1e-6)
    assert torch.allclose(products / math.sqrt(len(q)), torch.tensor(trace.scaled_scores), atol=1e-6)
    scores = products / math.sqrt(len(q))
    scores[torch.tensor(trace.excluded)] = -torch.inf
    assert torch.allclose(scores.softmax(-1), torch.tensor(trace.probabilities), atol=1e-6)
    mixed = torch.tensor(trace.used_weights) @ values
    assert torch.allclose(mixed, torch.tensor(trace.mixed_values), atol=1e-6)
    assert trace.mlp is not None
    neuron = trace.mlp
    assert sum(a*b for a,b in zip(neuron.inputs, neuron.weights)) + neuron.bias == pytest.approx(neuron.before_gelu, abs=1e-6)
    assert len(record.model_dump_json()) < 1024 * 1024


def test_old_capture_omits_optional_arithmetic(native_runs):
    _, blob, packet = fixture(native_runs, 1, 0, "tok_emb.weight")
    record = capture_cpu(packet, blob)
    assert record.arithmetic is None
    assert '"arithmetic"' not in record.model_dump_json().split('"optimiser"')[0]


def test_chosen_window_is_explicit_single_row_experiment_without_weakening_batch(native_runs):
    from modellab.errors import LabError
    _, blob, original = fixture(native_runs, 0, 0, "tok_emb.weight")
    body = original.model_dump()
    body['probe']['batch_row'] = 0
    body['probe']['position'] = 2
    body['batch']['starts'] = (body['batch']['starts'][0],)
    body['batch']['inputs'] = (body['batch']['inputs'][0][:8],)
    body['batch']['targets'] = (body['batch']['targets'][0][:8],)
    with pytest.raises(LabError):
        capture_cpu(CapturePacket.model_validate(body), blob)
    chosen = {'version': 1, 'start': body['batch']['starts'][0], 'width': 8}
    body['chosen_window'] = chosen
    record = capture_cpu(CapturePacket.model_validate(body), blob)
    assert record.chosen_window.model_dump() == chosen
    assert record.prepare.tokens == (1, 8)
    assert record.training.batch_size == 2  # original saved setting remains explicit


def test_window_route_derives_ids_and_preserves_original_start_contract(native_runs):
    import time
    from conftest import running_lab
    folder, run_id, *_ = native_runs
    with running_lab(folder) as lab:
        manifest = lab.client.post(f'/api/runs/{run_id}/model-state', json={'step': 0, 'confirm_private': True}).json()
        source = {'run_id': run_id, 'step': 0, 'expected_revision': manifest['revision'], 'confirm_private': True}
        probe = {'name': 'tok_emb.weight', 'row': 0, 'column': 0, 'rows': 1, 'columns': 4,
                 'batch_row': 0, 'position': 2, 'layer': 0, 'head': 0}
        request = {'source': source, 'probe': probe, 'include_arithmetic': True,
                   'chosen_window': {'version': 1, 'start': 5, 'width': 8}}
        assert lab.client.post('/api/model-debugger/start', json=request).status_code == 422
        started = lab.client.post('/api/model-debugger/start-window', json=request)
        assert started.status_code == 202, started.text
        for _ in range(200):
            status = lab.client.post('/api/model-debugger/status', json={'source': source, 'token': started.json()['token']})
            result = status.json()
            if result['phase'] not in ('preparing', 'running', 'verifying'):
                break
            time.sleep(.025)
        assert result['phase'] == 'ready', result
        captured = result['capture']['record']
        targets = lab.client.post('/api/model-targets/read', json={'source': source, 'selection': {
            'mode': 'stream_window', 'split': 'train', 'start': 5, 'width': 8}}).json()
        assert captured['prepare']['batch']['inputs'][0] == targets['rows'][0]['inputs']
        assert captured['chosen_window'] == request['chosen_window']
        assert captured['arithmetic']['query']
