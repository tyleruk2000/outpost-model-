"""The "Run here" side on the real base: an exported adapter on Mistral 7B, one prompt, timed.

    python -I generate.py --model <folder> --export <folder with the two files> --prompt-file <file>
                          --max-tokens <n> [--runs 3]

The prompt file holds the exact text the comparison sends to both sides, with the chat
template already applied once by the lab (`[INST] ... [/INST]`). Here the tokeniser adds
the start token `<s>` before it, as its own config says (`add_bos_token`); nothing else is
added. The adapter is read from the export's own two files with PEFT, the files a deploy
would send. Decoding is greedy (the likeliest next token each time), so every run gives
the same text and the seed changes nothing; it stops at the end-of-sequence token or at
`--max-tokens`. Each run is timed from just before the prompt's first forward pass to the
last token, with the time to the first token beside it; the base's load is timed apart.
Prints one JSON object. Nothing is downloaded and nothing connects out.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mistral_lora.common import check_files, policy  # noqa: E402

MAX_PROMPT_BYTES = 8000


def _sync(device):
    import torch
    if device == "mps":
        torch.mps.synchronize()


def generate(model, tokenizer, prompt: str, *, max_tokens: int, device: str) -> dict:
    import torch

    ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
    eos = tokenizer.eos_token_id
    made, first = [], None
    _sync(device)
    began = time.perf_counter()
    with torch.no_grad():
        output = model(input_ids=torch.tensor([ids], device=device), use_cache=True)
        for _ in range(max_tokens):
            token = int(output.logits[0, -1].argmax())
            if first is None:
                first = time.perf_counter() - began
            if token == eos:
                break
            made.append(token)
            output = model(input_ids=torch.tensor([[token]], device=device), past_key_values=output.past_key_values,
                           use_cache=True)
    _sync(device)
    total = time.perf_counter() - began
    return dict(text=tokenizer.decode(made, skip_special_tokens=True), reply_tokens=len(made),
                stopped="end of sequence" if len(made) < max_tokens else "max_tokens",
                milliseconds=round(total * 1000, 1), first_token_milliseconds=round(first * 1000, 1),
                prompt_tokens=len(ids))


def run(model_dir: Path, export: Path, prompt: str, *, max_tokens: int, runs: int, device: str, dtype: str,
        files: dict | None) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    from mistral_lora.recipe import Watch, load_base

    if not prompt or len(prompt.encode()) > MAX_PROMPT_BYTES:
        raise SystemExit(f"a prompt is 1 to {MAX_PROMPT_BYTES} bytes")
    if files is not None:
        check_files(model_dir, files, weights=False)
    if sorted(path.name for path in export.iterdir()) != ["adapter_config.json", "adapter_model.safetensors"]:
        raise SystemExit("the export folder must hold exactly the two files")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    with Watch(policy()["limits"] if files is not None else {}, mps=device == "mps") as watch:
        base, load_seconds = load_base(model_dir, dtype={"bfloat16": torch.bfloat16, "float32": torch.float32}[dtype],
                                       device=device)
        began = time.perf_counter()
        model = PeftModel.from_pretrained(base, str(export)).eval()
        model.config.use_cache = True
        adapter_seconds = time.perf_counter() - began
        results = [dict(n=n, **generate(model, tokenizer, prompt, max_tokens=max_tokens, device=device))
                   for n in range(1, runs + 1)]
    return dict(load_seconds=round(load_seconds, 1), adapter_load_seconds=round(adapter_seconds, 2), runs=results,
                device=device, dtype=dtype, max_tokens=max_tokens, decoding="greedy", memory=watch.report())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--runs", type=int, default=3)
    arguments = parser.parse_args(argv)
    if not 1 <= arguments.max_tokens <= 512 or not 1 <= arguments.runs <= 5:
        raise SystemExit("max-tokens is 1 to 512 and runs 1 to 5")
    frozen = policy()
    result = run(arguments.model, arguments.export, arguments.prompt_file.read_text(encoding="utf-8"),
                 max_tokens=arguments.max_tokens, runs=arguments.runs, device=frozen["recipe"]["device"],
                 dtype=frozen["recipe"]["dtype"], files=frozen["asset_files"])
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
