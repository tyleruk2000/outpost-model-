"""The fixed recipe: Mistral's weights frozen in bfloat16, a float32 rank-8 LoRA adapter on
`q_proj` and `v_proj` of every layer, AdamW, one authored example per update, the loss on
the answer's tokens only.

Memory is watched while it runs (`Watch`): the process's resident memory, the MPS
driver's allocation, the system's available memory and swap in use, every quarter of a
second. On Apple silicon the GPU's memory is the system's memory, so a resident-memory
reading and an MPS reading overlap and are never added. When available memory falls
below the policy's floor, or swap grows by more than its allowance, the watcher prints
why and ends the process at once, so a run that does not fit stops instead of pushing the
machine into heavy swapping.
"""
import json
import math
import os
from pathlib import Path
import threading
import time

import psutil
import torch

from .common import event

ADAPTER_PREFIX = "adapter."
IGNORE = -100


class Watch:
    """Samples memory on a thread; `limits` may hold `min_available_bytes` and `max_swap_growth_bytes`."""

    def __init__(self, limits: dict, *, period: float = 0.25, mps: bool = False, stop=lambda reason: os._exit(3)):
        self.limits, self.period, self.mps, self._stop = limits, period, mps, stop
        self.process = psutil.Process()
        self.swap_at_start = psutil.swap_memory().used
        self.peak_rss = self.peak_driver = self.peak_swap_growth = 0
        self.least_available = psutil.virtual_memory().available
        self.available_at_start = self.least_available
        self.samples = 0
        self.stopped = None
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self):
        self.sample()
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._done.set()
        self._thread.join()
        self.sample()

    def sample(self):
        rss = self.process.memory_info().rss
        available = psutil.virtual_memory().available
        growth = max(0, psutil.swap_memory().used - self.swap_at_start)
        driver = torch.mps.driver_allocated_memory() if self.mps else 0
        self.peak_rss, self.peak_driver = max(self.peak_rss, rss), max(self.peak_driver, driver)
        self.least_available = min(self.least_available, available)
        self.peak_swap_growth = max(self.peak_swap_growth, growth)
        self.samples += 1
        reason = None
        if available < self.limits.get("min_available_bytes", 0):
            reason = f"available memory fell to {available:,} bytes, under the floor of {self.limits['min_available_bytes']:,}"
        elif growth > self.limits.get("max_swap_growth_bytes", math.inf):
            reason = f"swap in use grew by {growth:,} bytes, over the allowance of {self.limits['max_swap_growth_bytes']:,}"
        if reason and self.stopped is None:
            self.stopped = reason
            event("stopped", reason=reason, **self.report())
            self._stop(reason)

    def _loop(self):
        while not self._done.wait(self.period):
            self.sample()

    def report(self) -> dict:
        return dict(peak_process_resident_bytes=self.peak_rss, peak_mps_driver_bytes=self.peak_driver if self.mps else None,
                    least_available_bytes=self.least_available, available_at_start_bytes=self.available_at_start,
                    peak_swap_growth_bytes=self.peak_swap_growth, samples=self.samples, period_seconds=self.period,
                    note="Resident memory and the MPS driver's allocation overlap on unified memory; they are not added.")


def rows(tokenizer, examples: list[dict], max_positions: int) -> list[dict]:
    """Each example as token IDs with the chat template applied once, and labels that are the
    answer's tokens (and the closing end-of-sequence token) only."""
    made = []
    for example in examples:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": example["user"]}], tokenize=False,
                                               add_generation_prompt=True)
        whole = tokenizer.apply_chat_template([{"role": "user", "content": example["user"]},
                                               {"role": "assistant", "content": example["assistant"]}], tokenize=False)
        if not whole.startswith(prompt):
            raise ValueError("the chat template does not extend the prompt with the answer")
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids = tokenizer(whole, add_special_tokens=False)["input_ids"]
        if ids[:len(prompt_ids)] != prompt_ids or len(ids) > max_positions or len(ids) == len(prompt_ids):
            raise ValueError(f"example {example['id']}: {len(ids)} tokens, or its prompt's tokens are not a prefix")
        labels = [IGNORE] * len(prompt_ids) + ids[len(prompt_ids):]
        made.append(dict(id=example["id"], prompt=prompt, input_ids=ids, labels=labels,
                         answer_tokens=len(ids) - len(prompt_ids)))
    return made


def load_base(folder: Path, *, dtype: torch.dtype, device: str):
    from transformers import AutoModelForCausalLM

    began = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                                                 dtype=dtype, device_map=device, attn_implementation="eager")
    if type(model).__name__ != "MistralForCausalLM":
        raise ValueError(f"unexpected model class {type(model).__name__}")
    model.config.use_cache = False
    if device == "mps":
        torch.mps.synchronize()
    return model, time.perf_counter() - began


def shapes(model) -> dict:
    """The base's real shapes, read from the loaded model (not worked out)."""
    config = model.config
    layer = model.model.layers[0].self_attn
    return dict(layers=config.num_hidden_layers, hidden_size=config.hidden_size, attention_heads=config.num_attention_heads,
                key_value_heads=config.num_key_value_heads, head_dim=getattr(config, "head_dim", None) or
                config.hidden_size // config.num_attention_heads, vocab_size=config.vocab_size,
                q_proj=list(layer.q_proj.weight.shape), v_proj=list(layer.v_proj.weight.shape),
                parameters=sum(p.numel() for p in model.parameters()),
                weight_dtypes=sorted({str(p.dtype) for p in model.parameters()}))


class Adapted:
    """The base with the recipe's adapter, its trainable tensors and its optimiser."""

    def __init__(self, base, recipe: dict, device: str):
        from peft import LoraConfig, TaskType, get_peft_model

        torch.manual_seed(recipe["seed"])
        if device == "mps":
            torch.mps.manual_seed(recipe["seed"])
        self.model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, **recipe["adapter"]),
                                    autocast_adapter_dtype=True)
        self.model.train()
        self.named = {name: p for name, p in self.model.named_parameters() if p.requires_grad}
        layers = base.config.num_hidden_layers
        expected = {f"base_model.model.model.layers.{i}.self_attn.{m}.lora_{h}.default.weight"
                    for i in range(layers) for m in recipe["adapter"]["target_modules"] for h in ("A", "B")}
        if set(self.named) != expected:
            raise ValueError("the trainable tensors are not exactly the recipe's adapter")
        if any(p.dtype != torch.float32 for p in self.named.values()):
            raise ValueError("the adapter is not float32")
        adamw = dict(recipe["adamw"], betas=tuple(recipe["adamw"]["betas"]))
        self.optimizer = torch.optim.AdamW(self.named.values(), **adamw)
        self.recipe, self.device, self.step = recipe, device, 0

    def inventory(self) -> dict:
        return dict(tensors=len(self.named), elements=sum(p.numel() for p in self.named.values()),
                    bytes_float32=sum(p.numel() * 4 for p in self.named.values()), dtype="float32",
                    shapes={name: list(p.shape) for name, p in sorted(self.named.items())[:4]})

    def _sync(self):
        if self.device == "mps":
            torch.mps.synchronize()

    def update(self, row: dict) -> dict:
        began = time.perf_counter()
        ids = torch.tensor([row["input_ids"]], device=self.device)
        labels = torch.tensor([row["labels"]], device=self.device)
        loss = self.model(input_ids=ids, labels=labels).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.named.values(), self.recipe["clip_norm"])
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._sync()
        self.step += 1
        value = float(loss.detach())
        if not math.isfinite(value):
            raise ValueError(f"the loss at update {self.step} is not finite")
        return dict(step=self.step, example=row["id"], loss=value, gradient_norm=float(norm), positions=len(row["input_ids"]),
                    seconds=round(time.perf_counter() - began, 3))

    @torch.no_grad()
    def loss(self, batch: list[dict]) -> float:
        """The mean answer-token loss over `batch`, the adapter applied, nothing updated."""
        self.model.eval()
        try:
            total = 0.0
            for row in batch:
                ids = torch.tensor([row["input_ids"]], device=self.device)
                labels = torch.tensor([row["labels"]], device=self.device)
                total += float(self.model(input_ids=ids, labels=labels).loss)
            return total / len(batch)
        finally:
            self.model.train()

    def save(self, path: Path, manifest: dict) -> dict:
        """The adapter in the lab's own format: float32 tensors under `adapter.<PEFT's in-memory
        name>`, the manifest in the header (as `tuning/chat_saved.py` reads such files)."""
        from safetensors.torch import save_file
        import hashlib

        tensors = {ADAPTER_PREFIX + name: p.detach().to("cpu", torch.float32).contiguous() for name, p in self.named.items()}
        temporary = path.with_name("." + path.name + ".part")
        save_file(tensors, str(temporary), metadata={"manifest": json.dumps(manifest, sort_keys=True)})
        os.replace(temporary, path)
        raw = path.read_bytes()
        return dict(file=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), step=self.step)
