"""Load an exported adapter with PEFT into a tiny Mistral model and check it gives the same
logits as the lab's own adapter applied by hand (lab-4gh.10, phase 2).

The export (`server/modellab/remote_run/export.py`) writes `adapter_config.json` and
`adapter_model.safetensors` in PEFT's format, with tensor names and a number type that
Cloudflare's pages do not state. This script is the check that PEFT itself reads those
files onto the right layers. Mistral 7B's weights are not on this machine, so it builds a
tiny Mistral model from a config, with random weights from a fixed seed, shaped to fit the
adapter (width and value-projection size are read from the adapter's own tensors). Nothing
is downloaded and nothing connects out.

1. The lab's adapter (float32, the lab's own names `adapter.base_model...default.weight`)
   is merged by hand into one copy of the model: W' = W + (alpha / r) B A on every adapted
   layer, with alpha from the lab's own recipe (`--alpha`) and r the rows of the lab's own
   A. That is the reference, and it uses neither PEFT, the exported names nor the exported
   config, so a config that misstates alpha or r fails.
2. A second copy of the same model loads the exported folder with
   `PeftModel.from_pretrained`. Every tensor in the file must land on a PEFT parameter
   (none missing, none left over). A file PEFT refuses to load (a matrix of the wrong
   shape) does not hold, and the reason is reported.
3. Both run the same fixed token IDs, and so does the model without the adapter. The
   largest logit difference must be within `TOLERANCE` of the adapter's own effect, and
   the likeliest next token must agree at every position.

Usage: python roundtrip.py --export <folder holding the two files> --lab <lab save file> --alpha <the lab's alpha>
Prints one JSON object and exits 0 when the round trip holds, 1 when it does not.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

# Before transformers is imported: never look for anything on the Hub.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from peft.utils import get_peft_model_state_dict  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import MistralConfig, MistralForCausalLM  # noqa: E402

FILES = ("adapter_config.json", "adapter_model.safetensors")
HEAD_DIM = 16
VOCAB = 97
PROMPTS, POSITIONS = 3, 12
SEED = 0
# The tolerance is a share of the adapter's own effect on the logits (the largest change
# it makes to the base model's logits on the same tokens). Rounding to float16 moves each of
# the adapter's numbers by at most 2^-11 of itself, and a product B A by about twice that;
# four times 2^-11 of the adapter's whole effect allows for that with room to spare. A
# tensor on the wrong layer, or one left unloaded, moves the logits by about the whole
# effect, 500 times past it. Measured 26 December 2026 on this Mac on the tests' adapter
# (scale 0.3): largest difference 2.99e-4 against an effect of 0.870, a share of 3.4e-4
# against the 1.95e-3 allowed.
TOLERANCE = {"share_of_adapter_effect": 4 * 2 ** -11}


def _lab_adapter(path: Path) -> dict[str, torch.Tensor]:
    found = {}
    with safe_open(str(path), "pt") as stream:
        for name in stream.keys():
            if name.startswith("adapter."):
                found[name.removeprefix("adapter.")] = stream.get_tensor(name).to(torch.float32)
    if not found:
        raise SystemExit("the lab file holds no adapter tensors")
    return found


def _model_for(lab: dict[str, torch.Tensor]) -> MistralForCausalLM:
    layers = 1 + max(int(name.split(".layers.")[1].split(".")[0]) for name in lab)
    hidden = next(t.shape[1] for n, t in lab.items() if ".q_proj.lora_A." in n)
    kv = next(t.shape[0] for n, t in lab.items() if ".v_proj.lora_B." in n)
    config = MistralConfig(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden,
                           num_hidden_layers=layers, num_attention_heads=hidden // HEAD_DIM,
                           num_key_value_heads=kv // HEAD_DIM, head_dim=HEAD_DIM,
                           max_position_embeddings=4 * POSITIONS, sliding_window=None)
    torch.manual_seed(SEED)
    return MistralForCausalLM(config).eval()


def _merged(base: MistralForCausalLM, lab: dict[str, torch.Tensor], scale: float) -> MistralForCausalLM:
    model = copy.deepcopy(base)
    modules = dict(model.named_modules())
    with torch.no_grad():
        for name, a in lab.items():
            if ".lora_A." not in name:
                continue
            b = lab[name.replace(".lora_A.", ".lora_B.")]
            target = name.removeprefix("base_model.model.").split(".lora_A.")[0]
            modules[target].weight += scale * (b @ a)
    return model


def run(export: Path, lab_path: Path, *, alpha: float) -> dict:
    names = tuple(sorted(path.name for path in export.iterdir()))
    lab = _lab_adapter(lab_path)
    ranks = {t.shape[0] for n, t in lab.items() if ".lora_A." in n}
    if len(ranks) != 1:
        raise SystemExit("the lab file's A matrices do not share one rank")
    scale = alpha / ranks.pop()
    base = _model_for(lab)
    reference = _merged(base, lab, scale)
    try:
        loaded = PeftModel.from_pretrained(copy.deepcopy(base), str(export)).eval()
    except (RuntimeError, ValueError, KeyError) as error:
        return dict(holds=False, files=list(names), load_error=f"{type(error).__name__}: {str(error)[:500]}")
    with safe_open(str(export / "adapter_model.safetensors"), "pt") as stream:
        in_file = set(stream.keys())
        file_dtypes = sorted({str(stream.get_tensor(name).dtype) for name in in_file})
    taken = set(get_peft_model_state_dict(loaded).keys())
    read = loaded.peft_config["default"]
    tokens = torch.randint(0, VOCAB, (PROMPTS, POSITIONS), generator=torch.Generator().manual_seed(SEED))
    with torch.no_grad():
        want = reference(tokens).logits
        got = loaded(tokens).logits
        effect = float((want - base(tokens).logits).abs().max())
    difference = (got - want).abs()
    agree = int((got.argmax(-1) == want.argmax(-1)).sum())
    allowed = TOLERANCE["share_of_adapter_effect"] * effect
    holds = (names == FILES and in_file == taken and effect > 0 and float(difference.max()) <= allowed
             and agree == PROMPTS * POSITIONS)
    return dict(
        holds=holds, files=list(names), tensors_in_file=len(in_file), file_dtypes=file_dtypes,
        missing=sorted(taken - in_file)[:10], left_over=sorted(in_file - taken)[:10],
        peft_read=dict(r=read.r, lora_alpha=read.lora_alpha, target_modules=sorted(read.target_modules),
                       base_model_name_or_path=read.base_model_name_or_path),
        model=dict(kind="MistralForCausalLM, random weights (seed 0), built from a config",
                   layers=base.config.num_hidden_layers, hidden=base.config.hidden_size,
                   attention_heads=base.config.num_attention_heads, key_value_heads=base.config.num_key_value_heads),
        prompts=PROMPTS, positions=POSITIONS, max_abs=float(difference.max()), mean_abs=float(difference.mean()),
        largest_logit=float(want.abs().max()), adapter_effect=effect, allowed=allowed, tolerance=TOLERANCE, top_token_agreement=f"{agree} of {PROMPTS * POSITIONS}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True, help="the lab's own lora_alpha for this adapter")
    arguments = parser.parse_args(argv)
    result = run(arguments.export, arguments.lab, alpha=arguments.alpha)
    print(json.dumps(result))
    return 0 if result["holds"] else 1


if __name__ == "__main__":
    sys.exit(main())
