"""The held-back comparison child (qwen_examples/evaluate.py), with stand-in models.

No model files, Ollama or network: generation runs against a scripted stand-in model,
the adapter is attached to a tiny random Qwen3, and the command order is checked with
a stand-in backend. The real arms run in server/tests/test_qwen_examples_train_real.py
when MODELLAB_TEST_QWEN_TRAIN=1.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')

from qwen_examples import evaluate  # noqa: E402
from qwen_examples.common import canonical, digest  # noqa: E402
from qwen_examples.identity import REVISIONS  # noqa: E402
from qwen_examples.protocol import decode_reply, encode_request  # noqa: E402

EOS = 151645
OPERATION = '6c1a3c7e-1f7e-4f43-8d0a-2d6f5a1b9c00'


def _identity():
    return dict(version=1, kind='qwen_examples', device='cpu', optimiser_start='fresh', effective_private=True,
                **{key: f'{i:064x}' for i, key in enumerate(REVISIONS)})


def _row(name, answer, split='validation'):
    prefix = [10, 11, 12, 13]
    ids = prefix + answer + [EOS, 198]
    start, end = len(prefix), len(prefix) + len(answer) + 1
    return dict(id=name, split=split, source_sha256=hashlib.sha256(name.encode()).hexdigest(), input_ids=ids,
                labels=[-100] * start + ids[start:end] + [-100] * (len(ids) - end), assistant_start=start,
                assistant_end=end, generation_prefix_ids=prefix, generation_prefix_sha256='a' * 64,
                pieces=[], token_bytes=[], spans=[])


def _receipt(rows, identity):
    raw = canonical(rows)
    return dict(version=1, operation_id=OPERATION, group='heldout', examples_revision=identity['examples_revision'],
                permission_revision=identity['permission_revision'], effective_private=True,
                input_sha256=hashlib.sha256(raw).hexdigest(), input_bytes=len(raw),
                rows=[dict(id=r['id'], split=r['split'], source_sha256=r['source_sha256']) for r in rows])


class Owned:
    def __init__(self):
        self.outputs = {}
    def recheck(self):
        pass
    def write_output(self, name, raw):
        assert name not in self.outputs
        self.outputs[name] = raw


class Scripted(torch.nn.Module):
    """Greedy picks the next scripted token; the loss is a fixed number."""
    def __init__(self, script):
        super().__init__()
        self.script = list(script)
        self.calls = 0
    def forward(self, input_ids, past_key_values=None, use_cache=False, labels=None):
        if labels is not None:
            return type('Out', (), {'loss': torch.tensor(0.75)})()
        token = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        logits = torch.zeros(1, input_ids.shape[1], 151669)
        logits[0, -1, token] = 1.0
        return type('Out', (), {'logits': logits, 'past_key_values': None})()


class Tokeniser:
    def decode(self, ids, **_):
        return ' '.join(map(str, ids))


def _backend(rows, script):
    identity = _identity()
    backend = evaluate.EvaluationBackend(Owned(), 'evaluate-base', _receipt(rows, identity), identity, rows,
                                         probe=lambda: {'network_errno': 1, 'outside_read_errno': 1,
                                                        'outside_write_errno': 1})
    backend.model, backend.tokenizer = Scripted(script), Tokeniser()
    return backend


def _case(backend, index):
    reply = backend.generate(index)
    return json.loads(backend.owned.outputs[f'case-{index}.json']), reply


def test_an_exact_reply_is_a_literal_match_ending_at_the_end_of_turn():
    backend = _backend([_row('a', [20, 21])], [20, 21, EOS])
    case, reply = _case(backend, 0)
    assert reply['index'] == 0 and reply['sha256'] == hashlib.sha256(backend.owned.outputs['case-0.json']).hexdigest()
    assert case['prompt_ids'] == [10, 11, 12, 13] and case['prompt_sha256'] == digest([10, 11, 12, 13])
    assert case['output_ids'] == [20, 21, EOS] and case['finish'] == 'end_of_turn' and case['literal_match'] is True
    assert case['reference_ids'] == [20, 21] and case['reference_positions'] == 3
    assert case['reference_mean_nll'] == pytest.approx(0.75)


def test_a_different_reply_is_not_a_literal_match_and_the_record_says_no_more():
    backend = _backend([_row('a', [20, 21])], [22, 21, EOS])
    case, _ = _case(backend, 0)
    assert case['literal_match'] is False
    assert not {'correct', 'wrong', 'grade', 'score'} & set(case)


def test_a_reply_that_never_ends_stops_at_64_new_tokens():
    backend = _backend([_row('a', [20])], [30])
    case, _ = _case(backend, 0)
    assert case['finish'] == 'max_new_tokens' and case['output_tokens'] == 64 and case['literal_match'] is False


def test_an_end_of_text_token_ends_a_reply_too():
    backend = _backend([_row('a', [20])], [20, 151643])
    case, _ = _case(backend, 0)
    assert case['finish'] == 'end_of_text' and case['literal_match'] is True


def test_rows_must_match_their_receipt_and_be_held_back():
    identity = _identity()
    rows = [_row('a', [20])]
    receipt = _receipt(rows, identity)
    with pytest.raises(ValueError):
        evaluate.check_rows({**receipt, 'group': 'train'}, identity, rows)
    with pytest.raises(ValueError):
        evaluate.check_rows(receipt, identity, [_row('b', [20])])
    bad = _row('a', [20])
    bad['generation_prefix_ids'] = bad['input_ids'][:5]  # the reference would leak into the prompt
    with pytest.raises(ValueError):
        evaluate.check_rows(receipt, identity, [bad])
    with pytest.raises(ValueError):
        evaluate.check_rows(receipt, {**identity, 'examples_revision': 'f' * 64}, rows)


class Stand:
    def __init__(self):
        self.calls = []
    def probe(self):
        self.calls.append('probe'); return dict(network_errno=1, outside_read_errno=13, outside_write_errno=1)
    def open(self):
        self.calls.append('open'); return dict(sha256='a' * 64, bytes=10)
    def generate(self, index):
        self.calls.append(index); return dict(sha256='b' * 64, bytes=10, index=index)
    def close(self):
        self.calls.append('close'); return dict(sha256='c' * 64, bytes=10)


def _worker(count=2):
    payload = dict(operation_id=OPERATION, input_sha256='d' * 64, preparation_revision='e' * 64, identity_sha256='f' * 64)
    return evaluate.EvaluationWorker(Stand(), [None] * count, OPERATION, 'd' * 64, 'f' * 64, 'e' * 64), payload


def test_commands_run_in_order_one_row_at_a_time():
    worker, payload = _worker()
    for seq, (command, body) in enumerate((('probe', {}), ('open', payload), ('generate', {'index': 0}),
                                           ('generate', {'index': 1}), ('close', {})), 1):
        decode_reply(worker.dispatch(encode_request(command, body, seq)))
    assert worker.backend.calls == ['probe', 'open', 0, 1, 'close'] and worker.closed


@pytest.mark.parametrize('steps', [
    [('generate', {'index': 0})],
    [('probe', {}), ('generate', {'index': 0})],
    [('probe', {}), ('open', 'payload'), ('generate', {'index': 1})],
    [('probe', {}), ('open', {'operation_id': OPERATION, 'input_sha256': 'd' * 64,
                              'preparation_revision': 'e' * 64, 'identity_sha256': '0' * 64})],
    [('probe', {}), ('open', 'payload'), ('generate', {'index': 0}), ('generate', {'index': 1}),
     ('generate', {'index': 2})],
])
def test_out_of_order_or_mismatched_commands_poison_the_worker(steps):
    worker, payload = _worker()
    with pytest.raises(ValueError):
        for seq, (command, body) in enumerate(steps, 1):
            worker.dispatch(encode_request(command, payload if body == 'payload' else body, seq))
    assert worker.failed
    with pytest.raises(ValueError):
        worker.dispatch(encode_request('close', {}, len(steps) + 1))


def test_the_tuned_arm_loads_exactly_the_saved_adapter_and_refuses_another(tmp_path):
    from peft import LoraConfig, TaskType, get_peft_model
    from qwen_examples.checkpoint import save_bytes
    torch.manual_seed(0)
    config = transformers.Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                      tie_word_embeddings=True, max_position_embeddings=64)
    recipe = {'adapter': {'bias': 'none', 'lora_alpha': 16, 'lora_dropout': 0.0, 'r': 8,
                          'target_modules': ['q_proj', 'v_proj']}}
    trained = get_peft_model(transformers.Qwen3ForCausalLM(config), LoraConfig(task_type=TaskType.CAUSAL_LM,
                                                                               **recipe['adapter']))
    named = {n: p for n, p in trained.named_parameters() if p.requires_grad}
    with torch.no_grad():
        for p in named.values():
            p.add_(torch.randn(p.shape) * 0.1)
    identity = _identity()
    raw, saved = save_bytes(0, named, torch.optim.AdamW(named.values()), identity)
    rows = [_row('a', [20])]
    base = transformers.Qwen3ForCausalLM(config)
    backend = evaluate.EvaluationBackend(Owned(), 'evaluate-tuned', _receipt(rows, identity), identity, rows,
                                         (raw, saved['sha256'], 0), probe=dict)
    attached = backend._attach(base, recipe)
    assert attached['step'] == 0 and attached['save_sha256'] == saved['sha256'] and attached['tensors'] == len(named)
    loaded = {n: p for n, p in backend.model.named_parameters() if 'lora_' in n}
    assert all(torch.equal(loaded[n], named[n]) for n in named)
    other = evaluate.EvaluationBackend(Owned(), 'evaluate-tuned', _receipt(rows, identity), identity, rows,
                                       (raw, 'f' * 64, 0), probe=dict)
    with pytest.raises(ValueError):
        other._attach(transformers.Qwen3ForCausalLM(config), recipe)
    with pytest.raises(ValueError):
        evaluate.EvaluationBackend(Owned(), 'evaluate-base', _receipt(rows, identity), identity, rows,
                                   (raw, saved['sha256'], 0), probe=dict)
