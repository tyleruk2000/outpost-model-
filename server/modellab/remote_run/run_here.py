"""The "Run here" side of a comparison, on a tiny model (lab-4gh.10, phase 3).

Mistral 7B's weights are not on this machine (they come in phase 4, by the owner's decision),
so the lab runs the exported adapter on a **tiny model with Mistral's layout and random
weights**: the same kinds of layer (RMS normalisation, rotary positions, attention whose
keys and values have fewer heads than its queries, a gated feed-forward layer), sized from
the adapter's own tensors, with weights drawn from a fixed seed. Its tokens are the prompt's
UTF-8 bytes. It is not a language model and its reply means nothing: it is here so that
the steps and the measurements of a comparison can be seen and checked without the real base.

The adapter is read back from the export's own `adapter_model.safetensors` (refused unless
the export's files still have their recorded SHA-256) and applied as the export's
`adapter_config.json` states it: W' = W + (lora_alpha / r) B A on each adapted layer. The
reply is greedy (the likeliest next byte each time), so the seed changes nothing here.
Everything is written out with PyTorch tensors; no ready-made model is used.
"""
import hashlib
import json
import math
import statistics
import time

import torch

from modellab.errors import LabError

from . import export, peft_format, plan as plans

HEAD_DIM = 16
VOCAB = 256
SEED = 0
RUNS = 3
# The largest adapter this tiny stand-in is built for; a real Mistral adapter is far larger
# and needs the real base, which is phase 4.
MAX_WIDTH = 512
MAX_LAYERS = 8
TINY = ("A tiny model with Mistral's layout and random weights, sized from the adapter, with the prompt's bytes as its "
        "tokens: not Mistral, and not a language model, so its reply means nothing. Mistral 7B's weights are not on this machine.")


def _refuse(message):
    return LabError("remote_run_here_unavailable", message, "Nothing was run.", status=409)


def _adapter(data_dir, export_id):
    report = export.read_export(data_dir, export_id)
    if not report["intact"]:
        raise _refuse("The export's files are not the ones it recorded, so the lab will not run them.")
    with export._folder(data_dir) as root, root.folder(export_id) as one, one.folder(export.FILES) as folder:
        item = next(entry for entry in report["files"] if entry["name"] == "adapter_model.safetensors")
        raw = export._read_bounded(folder, item["name"], item["bytes"])
        config = json.loads(export._read_bounded(folder, "adapter_config.json", 64 * 1024))
    if hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise _refuse("The export's weights file changed while it was read.")
    tensors, _ = peft_format.read_safetensors(raw)
    layers: dict[int, dict] = {}
    for name, (dtype, shape, data) in tensors.items():
        parts = peft_format.parts(name)
        if parts is None or dtype != "F16":
            raise _refuse(f"{name} is not an adapter tensor the lab exports.")
        layer, module, half = parts
        layers.setdefault(layer, {})[(module, half)] = torch.frombuffer(bytearray(data), dtype=torch.float16).reshape(shape).float()
    return report, config, layers


def _sizes(layers):
    first = layers[0]
    width = first[("q_proj", "A")].shape[1]
    value = first[("v_proj", "B")].shape[0]
    if sorted(layers) != list(range(len(layers))) or len(layers) > MAX_LAYERS or width > MAX_WIDTH \
            or width % HEAD_DIM or value % HEAD_DIM or (width // HEAD_DIM) % (value // HEAD_DIM):
        raise _refuse("This adapter is for a model larger than the tiny stand-in; running it here needs the real base "
                      "model, whose weights are not on this machine.")
    return width, value


class Tiny:
    def __init__(self, width, value, count, generator):
        def weight(*shape):
            return torch.randn(shape, generator=generator) / math.sqrt(shape[-1])
        self.heads, self.kv_heads = width // HEAD_DIM, value // HEAD_DIM
        self.embed = torch.randn((VOCAB, width), generator=generator) * 0.5
        self.layers = [dict(q=weight(width, width), k=weight(value, width), v=weight(value, width), o=weight(width, width),
                            gate=weight(2 * width, width), up=weight(2 * width, width), down=weight(width, 2 * width))
                       for _ in range(count)]
        self.head = weight(VOCAB, width)

    def apply(self, layers, scale):
        for index, adapted in layers.items():
            for module, key in (("q_proj", "q"), ("v_proj", "v"), ("k_proj", "k"), ("o_proj", "o")):
                if (module, "A") in adapted:
                    self.layers[index][key] = self.layers[index][key] + scale * adapted[(module, "B")] @ adapted[(module, "A")]

    @staticmethod
    def _norm(x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

    @staticmethod
    def _rotate(x, positions):
        half = HEAD_DIM // 2
        frequencies = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
        angles = positions[:, None].float() * frequencies[None, :]
        cos, sin = angles.cos(), angles.sin()
        first, second = x[..., :half], x[..., half:]
        return torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)

    def logits(self, ids):
        count = len(ids)
        x = self.embed[torch.tensor(ids)]
        positions = torch.arange(count)
        mask = torch.full((count, count), float("-inf")).triu(1)
        for layer in self.layers:
            h = self._norm(x)
            q = (h @ layer["q"].T).view(count, self.heads, HEAD_DIM).transpose(0, 1)
            k = (h @ layer["k"].T).view(count, self.kv_heads, HEAD_DIM).transpose(0, 1)
            v = (h @ layer["v"].T).view(count, self.kv_heads, HEAD_DIM).transpose(0, 1)
            q, k = self._rotate(q, positions), self._rotate(k, positions)
            repeat = self.heads // self.kv_heads
            k, v = k.repeat_interleave(repeat, 0), v.repeat_interleave(repeat, 0)
            weights = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(HEAD_DIM) + mask, dim=-1)
            x = x + (weights @ v).transpose(0, 1).reshape(count, -1) @ layer["o"].T
            h = self._norm(x)
            x = x + (torch.nn.functional.silu(h @ layer["gate"].T) * (h @ layer["up"].T)) @ layer["down"].T
        return self._norm(x)[-1] @ self.head.T


def run_here(data_dir, export_id: str, prompt: str, *, clock=time.perf_counter) -> dict:
    encoded = prompt.encode("utf-8")
    if not encoded or len(encoded) > plans.MAX_PROMPT_BYTES:
        raise LabError("remote_run_prompt", f"A prompt is 1 to {plans.MAX_PROMPT_BYTES:,} bytes of text.", "Shorten it.", status=422)
    began = clock()
    report, config, layers = _adapter(data_dir, export_id)
    width, value = _sizes(layers)
    scale = config["lora_alpha"] / config["r"]
    with torch.no_grad():
        model = Tiny(width, value, len(layers), torch.Generator().manual_seed(SEED))
        model.apply(layers, scale)
        loaded = (clock() - began) * 1000
        runs = []
        for n in range(1, RUNS + 1):
            start = clock()
            ids, made, first = list(encoded), [], None
            for _ in range(plans.MAX_TOKENS):
                made.append(int(model.logits(ids + made).argmax()))
                if first is None:
                    first = (clock() - start) * 1000
            total = (clock() - start) * 1000
            runs.append(dict(n=n, milliseconds=round(total, 3), first_token_milliseconds=round(first, 3),
                             text=bytes(made).decode("utf-8", errors="replace"), reply_tokens=len(made)))
    return dict(
        side="here", model=TINY, export_id=export_id, adapter=dict(layers=len(layers), width=width, value_outputs=value,
                                                                   scale=scale, rank=config["r"]),
        prompt_sha256=hashlib.sha256(encoded).hexdigest(), prompt_tokens=len(encoded), tokens="UTF-8 bytes",
        settings=dict(max_tokens=plans.MAX_TOKENS, decoding="greedy: the likeliest next byte each time; the seed changes nothing"),
        load_milliseconds=round(loaded, 3), runs=runs,
        median_milliseconds=round(statistics.median(run["milliseconds"] for run in runs), 3),
        sent_anywhere=False, base_model=report["base"]["name"])
