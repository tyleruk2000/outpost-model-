"""The float Qwen3-0.6B base for the learn-or-look-up lesson: answer, and learn notes.

Two operations on one base, kept in this process for the whole job:

- `answer`: the question text goes through the model's own chat template as one user
  message, with thinking off, and the model continues greedily (the most likely token
  each time) until it ends its turn or reaches the token limit. Optionally the current
  adapter is switched on.
- `learn`: continued next-token training on prose. A fresh LoRA adapter (RECIPE) is
  trained on the notes text itself, with no chat template, no questions and no
  answers: each update reads every note once, in an order drawn from the seed, and
  learns to predict each next token. The base's weights are frozen; `close` checks
  their hash is unchanged.

Nothing here downloads, writes files or reads anything but the job's model folder.
"""
import hashlib
import random
import time

import torch

# The adapter recipe. Chosen on separate made-up notes (the Bittern notes in
# server/modellab/learn_lookup/recipe_notes.json), never on the lesson's questions;
# docs/concepts/learn-or-look-up.md records how.
RECIPE = {'version': 'qwen-notes-lora-v1', 'r': 8, 'lora_alpha': 16, 'lora_dropout': 0.0,
          'target_modules': ['q_proj', 'v_proj'],
          'updates': 60, 'learning_rate': 2e-4, 'weight_decay': 0.0, 'clip_norm': 1.0,
          'separator': '\n\n', 'cpu_threads': 4}
MAX_NEW_TOKENS = 48
MAX_TEXT_CHARS = 4096
MAX_NOTES = 32
EOS = (151645, 151643)


def tensor_digest(named):
    digest = hashlib.sha256()
    for name in sorted(named):
        tensor = named[name].detach().to('cpu').contiguous()
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


class Notes:
    """One float base on the processor, at most one adapter at a time."""

    def __init__(self, base_dir):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(RECIPE['cpu_threads'])
        torch.use_deterministic_algorithms(True)
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
        if (self.tokenizer.eos_token_id, self.tokenizer.pad_token_id) != EOS:
            raise ValueError('tokeniser stops')
        self.base = AutoModelForCausalLM.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, attn_implementation='eager', dtype=torch.float32).eval()
        if type(self.base).__name__ != 'Qwen3ForCausalLM':
            raise ValueError('unexpected model class')
        self.base.requires_grad_(False)
        self.base_digest = tensor_digest(dict(self.base.named_parameters()))
        self.parameters = sum(p.numel() for p in self.base.parameters())
        self.peft = None
        self.adapter = None
        self.open_ms = (time.perf_counter() - started) * 1000

    def model(self, adapter):
        if adapter:
            if self.peft is None:
                raise ValueError('no adapter has been trained')
            return self.peft
        return self.base if self.peft is None else None

    def answer(self, user_text, *, adapter, max_new_tokens):
        if not isinstance(user_text, str) or not 0 < len(user_text) <= MAX_TEXT_CHARS:
            raise ValueError('question text bound')
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
            raise ValueError('token bound')
        rendered = self.tokenizer.apply_chat_template([{'role': 'user', 'content': user_text}], tokenize=False,
                                                      add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer(rendered, add_special_tokens=False)['input_ids']
        model = self.model(adapter)
        if model is None:
            # The base alone while an adapter is attached: switch the adapter off.
            with self.peft.disable_adapter():
                return self._generate(self.peft, rendered, ids, max_new_tokens, adapter=False)
        return self._generate(model, rendered, ids, max_new_tokens, adapter=adapter)

    @torch.inference_mode()
    def _generate(self, model, rendered, ids, max_new_tokens, *, adapter):
        started = time.perf_counter()
        past = None
        generated = []
        stop = None
        inputs = torch.tensor([ids])
        for _ in range(max_new_tokens):
            out = model(input_ids=inputs, past_key_values=past, use_cache=True)
            past = out.past_key_values
            token = int(out.logits[0, -1].argmax().item())
            generated.append(token)
            if token in EOS:
                stop = token
                break
            inputs = torch.tensor([[token]])
        text = self.tokenizer.decode(generated[:-1] if stop is not None else generated, skip_special_tokens=False,
                                     clean_up_tokenization_spaces=False)
        return {'rendered_input': rendered, 'input_tokens': len(ids), 'output_ids': generated, 'output': text,
                'output_tokens': len(generated), 'stopped': 'end_of_turn' if stop is not None else 'length',
                'adapter': self.adapter['digest'] if adapter else None,
                'wall_ms': (time.perf_counter() - started) * 1000}

    def learn(self, notes, seed):
        from peft import LoraConfig, TaskType, get_peft_model
        if (not isinstance(notes, list) or not 0 < len(notes) <= MAX_NOTES
                or any(not isinstance(n, str) or not n for n in notes)
                or sum(len(n) for n in notes) > MAX_TEXT_CHARS):
            raise ValueError('notes bound')
        if type(seed) is not int or not 0 <= seed <= 999:
            raise ValueError('seed bound')
        self.drop()
        started = time.perf_counter()
        torch.manual_seed(seed)
        config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=RECIPE['r'], lora_alpha=RECIPE['lora_alpha'],
                            lora_dropout=RECIPE['lora_dropout'], target_modules=list(RECIPE['target_modules']), bias='none')
        self.peft = get_peft_model(self.base, config)
        named = {n: p for n, p in self.peft.named_parameters() if p.requires_grad}
        if not named or any('lora_' not in n for n in named):
            raise ValueError('adapter inventory')
        optimiser = torch.optim.AdamW(named.values(), lr=RECIPE['learning_rate'], weight_decay=RECIPE['weight_decay'],
                                      foreach=False)
        order = random.Random(seed)
        self.peft.train()
        losses, tokens = [], 0
        for step in range(1, RECIPE['updates'] + 1):
            shuffled = list(notes)
            order.shuffle(shuffled)
            text = RECIPE['separator'].join(shuffled)
            ids = torch.tensor([self.tokenizer(text, add_special_tokens=False)['input_ids']])
            tokens += ids.shape[1]
            loss = self.peft(input_ids=ids, labels=ids, use_cache=False).loss
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(list(named.values()), RECIPE['clip_norm'])
            optimiser.step()
            losses.append({'step': step, 'loss': float(loss.item()), 'grad_norm': float(norm.item())})
        self.peft.eval()
        elements = sum(p.numel() for p in named.values())
        self.adapter = {'digest': tensor_digest(named), 'tensors': len(named), 'elements': elements,
                        'float32_bytes': elements * 4}
        return {'recipe': RECIPE, 'seed': seed, 'losses': losses, 'tokens_seen': tokens,
                'adapter': self.adapter, 'wall_ms': (time.perf_counter() - started) * 1000}

    def drop(self):
        """Remove the adapter's layers so the base is as it was opened."""
        if self.peft is not None:
            self.base = self.peft.unload()
            # unload() leaves PEFT's config attribute behind; remove it so the next
            # adapter starts on the plain base, not beside a stale record.
            if hasattr(self.base, 'peft_config'):
                del self.base.peft_config
            self.peft = None
            self.adapter = None
            if tensor_digest(dict(self.base.named_parameters())) != self.base_digest:
                raise ValueError('frozen base changed')

    def close(self):
        self.drop()
        return {'frozen_parameters_digest': self.base_digest}
