"""Held-back replies for own examples: the base alone, or the base with a run's adapter.

One child per arm (roles ``evaluate-base`` and ``evaluate-tuned``). Each gets the same
prepared held-back rows (validation and final) and answers them in the same order,
one ``generate`` command per row:

- the input is the row's own generation prefix: the rendered system and user turns
  and the opened assistant turn with thinking off (``<think>\\n\\n</think>\\n\\n``),
  exactly the token IDs the preparation made. The reference answer never enters it;
- decoding is the chat lesson's (runtime/chat_tuning/policy.json ``decoding``):
  greedy, at most 64 new tokens, stopping at the end-of-turn or end-of-text token;
- the row's reference is then scored teacher-forced: the mean negative log-likelihood
  of its answer tokens and end-of-turn marker (the training labels), with the count
  of positions it averages over;
- a literal match is the generated token IDs, end marker removed, equal to the
  reference's. It is not a judgement of meaning: a correct paraphrase is not a match.

The tuned arm reads the adapter from one save the parent staged (checked against the
run's identity and the save's SHA-256) into the recipe's LoRA layers. The base arm
opens the base alone, with no adapter layers at all. Both check the frozen base
weights' digest at open and again at close.

Every row's exact inputs and outputs are published as ``case-<n>.json``. Nothing here
downloads or writes anywhere but the child's own output folder.
"""
from .common import EOS, IGNORED, canonical, digest
from .identity import validate_identity, validate_input_receipt
from .protocol import MAX_CASES, MAX_FRAME, decode_request, encode_reply

ROLES = ('evaluate-base', 'evaluate-tuned')
MAX_NEW_TOKENS = 64
STOPS = (151645, 151643)
MAX_ROWS = MAX_CASES


def _require(condition):
    if not condition:
        raise ValueError('invalid_custom_evaluation')


def check_rows(receipt, identity, rows):
    """The prepared held-back rows, checked against the text-free receipt."""
    receipt = validate_input_receipt(receipt)
    identity = validate_identity(identity)
    _require(receipt['group'] == 'heldout')
    for key in ('examples_revision', 'permission_revision', 'effective_private'):
        _require(receipt[key] == identity[key])
    _require(type(rows) is list and len(rows) == len(receipt['rows']) and 0 < len(rows) <= MAX_ROWS)
    for row, record in zip(rows, receipt['rows']):
        _require(type(row) is dict and row.get('id') == record['id'] and row.get('split') == record['split']
                 and row.get('source_sha256') == record['source_sha256'])
        ids, labels = row['input_ids'], row['labels']
        start, end = row['assistant_start'], row['assistant_end']
        _require(type(ids) is list and 1 <= len(ids) <= 128 and all(type(i) is int and 0 <= i < 151669 for i in ids))
        _require(type(start) is int and type(end) is int and 0 < start < end - 1 < len(ids) - 1)
        _require(labels == [IGNORED] * start + ids[start:end] + [IGNORED] * (len(ids) - end))
        _require(ids[end - 1] == EOS and row['generation_prefix_ids'] == ids[:start])
    return receipt, identity


class EvaluationBackend:
    """The numerical side: open one arm, answer one row at a time, close."""

    def __init__(self, owned, role, receipt, identity, rows, adapter=None, *, probe=None):
        _require(role in ROLES and (adapter is None) == (role == 'evaluate-base') and callable(probe))
        self._probe = probe
        self.receipt, self.identity = check_rows(receipt, identity, rows)
        self.owned, self.role, self.rows, self.adapter = owned, role, rows, adapter
        self.model = self.tokenizer = None

    def _publish(self, name, value):
        import hashlib
        raw = canonical(value)
        _require(0 < len(raw) <= MAX_FRAME)
        self.owned.recheck()
        self.owned.write_output(name, raw)
        self.owned.recheck()
        return dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))

    def probe(self):
        # The entry point's sandbox probe: network and the outside sentinel refused.
        return self._probe()

    def open(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from chat_tuning.common import check_runtime, check_snapshot, policy
        from chat_tuning.maths import tensor_digest
        _require(self.model is None)
        self.owned.recheck()
        frozen = policy()
        for key in ('asset_revision', 'tokeniser_revision', 'template_revision'):
            _require(self.identity[key] == frozen[key])
        _require(self.identity['recipe_revision'] == digest(frozen['recipe'])
                 and self.identity['runtime_revision'] == digest(frozen['runtime']))
        decoding = frozen['decoding']
        _require(decoding['do_sample'] is False and decoding['enable_thinking'] is False
                 and decoding['max_new_tokens'] == MAX_NEW_TOKENS and tuple(decoding['eos_token_ids']) == STOPS)
        check_runtime()
        check_snapshot(self.owned.model_directory, weights=True)
        torch.set_num_threads(frozen['recipe']['cpu_threads'])
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(0)
        directory = self.owned.model_directory
        self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
        _require((self.tokenizer.eos_token_id, self.tokenizer.pad_token_id) == (151645, 151643))
        base = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                                    use_safetensors=True, attn_implementation='eager',
                                                    dtype=torch.float32)
        _require(type(base).__name__ == 'Qwen3ForCausalLM')
        base.requires_grad_(False)
        self.frozen = dict(base.named_parameters())
        self.base_digest = tensor_digest(self.frozen)
        adapter = None
        if self.adapter is not None:
            adapter = self._attach(base, frozen['recipe'])
        else:
            self.model = base.eval()
        return self._publish('open.json', dict(role=self.role, frozen_parameters_digest=self.base_digest,
                                               adapter=adapter, decoding=decoding, rows=len(self.rows)))

    def _attach(self, base, recipe):
        """The recipe's LoRA layers on the base, holding the staged save's adapter tensors."""
        import hashlib
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from safetensors.torch import load
        from chat_tuning.maths import tensor_digest
        from .checkpoint import validate_bytes
        raw, sha256, step = self.adapter
        model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, **recipe['adapter']))
        named = {n: p for n, p in model.named_parameters() if 'lora_' in n}
        shapes = {n: list(p.shape) for n, p in named.items()}
        manifest = validate_bytes(raw, step, shapes, self.identity, sha256, rng_bytes=torch.get_rng_state().numel())
        tensors = load(raw)
        with torch.no_grad():
            for name, parameter in named.items():
                value = tensors['adapter.' + name]
                _require(value.isfinite().all().item())
                parameter.copy_(value)
                parameter.requires_grad_(False)
        self.model = model.eval()
        return dict(step=manifest['step'], save_sha256=hashlib.sha256(raw).hexdigest(),
                    adapter_digest=tensor_digest(named), tensors=len(named))

    def generate(self, index):
        import time
        import torch
        _require(self.model is not None and type(index) is int and 0 <= index < len(self.rows))
        self.owned.recheck()
        row = self.rows[index]
        prefix = row['generation_prefix_ids']
        start, end = row['assistant_start'], row['assistant_end']
        reference = row['input_ids'][start:end - 1]
        started = time.perf_counter()
        generated, stop, past = [], None, None
        with torch.inference_mode():
            inputs = torch.tensor([prefix])
            for _ in range(MAX_NEW_TOKENS):
                out = self.model(input_ids=inputs, past_key_values=past, use_cache=True)
                past = out.past_key_values
                token = int(out.logits[0, -1].argmax().item())
                generated.append(token)
                if token in STOPS:
                    stop = token
                    break
                inputs = torch.tensor([[token]])
            seconds = time.perf_counter() - started
            ids = torch.tensor([row['input_ids']])
            labels = torch.tensor([row['labels']])
            loss = self.model(input_ids=ids, labels=labels, use_cache=False).loss
        answer = generated[:-1] if stop is not None else generated
        text = self.tokenizer.decode(answer, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        record = dict(index=index, id=row['id'], split=row['split'], source_sha256=row['source_sha256'],
                      prompt_ids=prefix, prompt_sha256=digest(prefix),
                      generation_prefix_sha256=row['generation_prefix_sha256'],
                      reference_ids=reference,
                      reference_text=self.tokenizer.decode(reference, skip_special_tokens=False,
                                                           clean_up_tokenization_spaces=False),
                      output_ids=generated, output_text=text,
                      finish='end_of_turn' if stop == 151645 else 'end_of_text' if stop == 151643 else 'max_new_tokens',
                      output_tokens=len(generated), literal_match=answer == reference,
                      reference_mean_nll=float(loss.item()),
                      reference_positions=sum(1 for label in row['labels'][1:] if label != IGNORED),
                      seconds=round(seconds, 3))
        _require(record['reference_positions'] == end - start and record['reference_mean_nll'] >= 0)
        return {**self._publish(f'case-{index}.json', record), 'index': index}

    def close(self):
        from chat_tuning.maths import tensor_digest
        if self.model is None:
            return self._publish('close.json', {'status': 'closed_before_open'})
        after = tensor_digest(self.frozen)
        _require(after == self.base_digest)
        return self._publish('close.json', dict(status='closed', frozen_parameters_digest=after))


class EvaluationWorker:
    """Strict command order: probe, open, generate 0..n-1 in order, close. A failure poisons it."""

    def __init__(self, backend, rows, operation_id, input_sha256, identity_sha256, preparation_revision):
        self.backend, self.count = backend, len(rows)
        self.open_payload = dict(operation_id=operation_id, input_sha256=input_sha256,
                                 preparation_revision=preparation_revision, identity_sha256=identity_sha256)
        self.sequence = 0
        self.next = 0
        self.probed = self.opened = self.closed = self.failed = False

    def dispatch(self, raw):
        try:
            _require(not self.failed and not self.closed)
            request = decode_request(raw)
            _require(request['sequence'] == self.sequence + 1)
            command, payload = request['command'], request['payload']
            if command == 'probe':
                _require(not self.probed)
                result = self.backend.probe()
            elif command == 'close':
                _require(self.probed)
                result = self.backend.close()
            elif command == 'open':
                _require(self.probed and not self.opened and payload == self.open_payload)
                result = self.backend.open()
            elif command == 'generate':
                _require(self.opened and payload == {'index': self.next} and self.next < self.count)
                result = self.backend.generate(self.next)
            else:
                raise ValueError('invalid_custom_evaluation')
            encoded = encode_reply(command, result, request['sequence'])
            if command == 'probe':
                self.probed = True
            elif command == 'open':
                self.opened = True
            elif command == 'generate':
                self.next += 1
            elif command == 'close':
                self.closed = True
            self.sequence = request['sequence']
            return encoded
        except BaseException:
            self.failed = True
            raise
