"""Measure the fixed 12-update authored Qwen3 recipe and exact step-four restore."""

import argparse
from collections import Counter, deque
import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import resource
import threading
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .common import canonical, policy

from .resources import DeviceLimit
from .targets import EOS, MAX_POSITIONS, admit, positions

RECIPE = policy()['recipe']
ADAM=RECIPE['adamw']
VERSIONS={k:v for k,v in policy()['runtime'].items() if k!='python'}


def event(stage, **details):
    print(json.dumps({"stage": stage, **details}, allow_nan=False), flush=True)


def source_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_digest(named):
    """Hash tensors in stable order with no model-sized CPU copy."""
    result = hashlib.sha256()
    for name, value in sorted(named.items()):
        result.update(canonical([name, list(value.shape), str(value.dtype)]))
        flat = value.detach().view(-1)
        for chunk in flat.split(2**20):
            values = chunk.to("cpu").view(torch.uint8).numpy()
            result.update(memoryview(values))
    return result.hexdigest()


def architecture(base, path):
    """Read source tensor metadata and distinguish tied live tensor names."""
    with path.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 0 < header_size <= 2**20:
            raise ValueError("unexpected model header size")
        header = json.loads(stream.read(header_size))
    stored = {name: entry for name, entry in header.items() if name != "__metadata__"}
    dtype_elements = Counter()
    for name, entry in stored.items():
        dtype_elements[entry["dtype"]] += math.prod(entry["shape"])
    embedded = base.get_input_embeddings().weight
    head = base.get_output_embeddings().weight
    named_all = dict(base.named_parameters(remove_duplicate=False))
    named_unique = dict(base.named_parameters())
    tied = embedded is head and embedded.data_ptr() == head.data_ptr()
    tied_names = [name for name, value in named_all.items() if value is embedded]
    if not tied or tied_names != ["model.embed_tokens.weight", "lm_head.weight"] or not set(tied_names) <= stored.keys():
        raise ValueError("unexpected tied embedding or output head inventory")
    return {
        "architecture": type(base).__name__, "layers": base.config.num_hidden_layers,
        "hidden_size": base.config.hidden_size, "vocab_size": base.config.vocab_size,
        "head_dim": base.config.head_dim,
        "query_heads": base.config.num_attention_heads, "key_value_heads": base.config.num_key_value_heads,
        "stored_dtype_elements": dtype_elements, "stored_tensor_count": len(stored),
        "unique_live_elements": sum(value.numel() for value in named_unique.values()),
        "live_named_elements_including_alias": sum(value.numel() for value in named_all.values()),
        "unique_live_tensors": len(named_unique),
        "tied_live_names": tied_names, "tied_live_object_and_storage": tied,
        "stored_tied_aliases": {name: stored[name] for name in tied_names},
    }


class AcceleratorSamples:
    """Observe allocator memory inside the worker that has the live MPS tensors."""

    def __init__(self, active):
        self.active = active
        self.stop = threading.Event()
        self.samples = deque(maxlen=15000)
        self.total_count = 0
        self.peak_driver_bytes = 0
        self.peak_active_bytes = 0
        self.lock = threading.Lock()
        self.started = time.perf_counter()

    def read(self, stage):
        if self.active:
            allocated = torch.mps.current_allocated_memory()
            driver = torch.mps.driver_allocated_memory()
            recommended = torch.mps.recommended_max_memory()
            sample = {"stage": stage, "seconds": time.perf_counter() - self.started,
                      "allocated_bytes": allocated, "driver_bytes": driver,
                      "recommended_max_bytes": recommended}
            with self.lock:
                self.samples.append(sample)
                self.total_count += 1
                self.peak_driver_bytes = max(self.peak_driver_bytes, driver)
                self.peak_active_bytes = max(self.peak_active_bytes, allocated)
            if DeviceLimit().stop_reason(0, driver):
                event("guard_stopped", reason="child_mps_driver_limit", allocator_sample=sample)
                os._exit(73)

    def polling(self):
        try:
            while not self.stop.wait(DeviceLimit().sample_seconds):
                self.read("interval")
        except Exception as error:
            event("guard_stopped", reason="child_mps_telemetry_failed", error_type=type(error).__name__)
            os._exit(74)

    def __enter__(self):
        if self.active:
            self.read("process_ready")
            self.thread = threading.Thread(target=self.polling, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.active:
            self.thread.join(2)
            if self.thread.is_alive():
                raise RuntimeError("MPS sampler did not stop")


def target_measurements(logits,example,native_loss):
    """Explicit causal j−1 log-softmax on the actual device, with no extra shift.

    CPU recomputation of MPS logits is a separate cross-device measurement;
    it does not describe the probabilities used by the native MPS objective.
    """
    rows=positions(example)
    detached=logits.detach()[0]
    for row in rows:
        nll=-F.log_softmax(detached[row['predicted_by']],dim=-1)[row['token_id']].item()
        row.update(nll=nll,probability=math.exp(-nll))
    mean=math.fsum(row['nll'] for row in rows)/len(rows)
    if not math.isclose(native_loss,mean,abs_tol=2e-5,rel_tol=0):
        raise ValueError('native loss disagrees with explicit native-device shifted target mean')
    return rows,mean


def step_model(model, named, optimizer, example, ordinal, device, sample):
    """Train on one verified answer row and record the actual observed update."""
    def sync():
        if device == "mps":
            torch.mps.synchronize()

    input_ids = torch.tensor([example["input_ids"]], dtype=torch.long, device=device)
    labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
    optimizer.zero_grad(set_to_none=True)
    sync()
    start = time.perf_counter()
    with torch.enable_grad():
        result = model(input_ids=input_ids, labels=labels, attention_mask=torch.ones_like(input_ids), use_cache=False)
        sync()
        forward_done = time.perf_counter()
        sample.read("after_forward")
        if (result.logits.device.type, result.logits.dtype, result.loss.device.type) != (device, torch.float32, device):
            raise ValueError("logits or loss are not in the admitted FP32 device")
        result.loss.backward()
        sync()
        backward_done = time.perf_counter()
        sample.read("after_backward")
    if any(weight.grad is None or weight.grad.dtype != torch.float32 or weight.grad.device.type != device
           for weight in named.values()):
        raise ValueError("adapter gradient missing or on an unexpected device")
    loss = result.loss.item()
    if not math.isfinite(loss):
        raise ValueError("nonfinite training loss")
    rows,exact_mean=target_measurements(result.logits,example,loss)
    capture = None
    if ordinal == 1:
        name = next(name for name in named if ".q_proj.lora_B." in name)
        weight = named[name]
        index = weight.grad.detach().abs().view(-1).argmax().item()
        capture = {
            "parameter": name, "shape": list(weight.shape), "row": index // weight.shape[-1],
            "column": index % weight.shape[-1], "before": weight.detach().view(-1)[index].item(),
            "gradient": weight.grad.detach().view(-1)[index].item(),
            "teacher_forced_actual_targets": rows, "independent_mean_nll": exact_mean,
        }
    before_update = time.perf_counter()
    norm = torch.nn.utils.clip_grad_norm_(tuple(named.values()), RECIPE["clip_norm"],
                                          error_if_nonfinite=True, foreach=False).item()
    if capture:
        capture["gradient_after_clip"] = weight.grad.detach().view(-1)[index].item()
    optimizer.step()
    sync()
    end = time.perf_counter()
    sample.read("after_optimizer")
    if capture:
        capture["after"] = weight.detach().view(-1)[index].item()
        if capture["before"] == capture["after"] or capture["gradient"] == 0:
            raise ValueError("selected adapter coordinate did not receive a measurable update")
    if capture:
        moment=optimizer.state[weight]
        capture.update(first_moment=moment['exp_avg'].view(-1)[index].item(),
                       second_moment=moment['exp_avg_sq'].view(-1)[index].item(),
                       optimiser_step=int(moment['step'].item()),
                       clip_scale=min(1.0,RECIPE['clip_norm']/(norm+1e-6)))
        with torch.no_grad():
            after_logits=model(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),use_cache=False).logits
            target=rows[0]
            after_nll=-F.log_softmax(after_logits[0,target['predicted_by']],dim=-1)[target['token_id']].item()
        capture.update(target_position=target['target_position'],target_token_id=target['token_id'],
                       probability_before=target['probability'],probability_after=math.exp(-after_nll))
    return {
        "targets": rows,
        "step": ordinal, "example_id": example["id"], "positions_sha256": example["positions_sha256"],
        "input_tokens": len(example["input_ids"]), "target_tokens": len(rows), "loss": loss,
        "gradient_norm_before_clip": norm,
        "forward_seconds": forward_done - start, "backward_seconds": backward_done - forward_done,
        "clip_and_optimizer_seconds": end - before_update, "forward_through_optimizer_seconds": end - start,
        "capture": capture,
    }

