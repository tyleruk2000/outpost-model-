# Standalone training and adaptation examples

Run these optional scripts in their own Python 3.13 environment. The
[step-by-step guide](../../docs/standard-tools.md) includes a small corpus you
can create, commands you can copy and results from a real CPU run. Start with
that guide if you are new to training.

## Set up

From the repository root, run:

```sh
cd examples/standard_tools
uv sync --locked --python 3.13
uv run --locked --offline pytest -q
```

The first installation can download the locked Python packages. The tests
exercise the scripts in new processes with local text and models, with network
calls and imports from the lab blocked. The tests were run on Apple Silicon
macOS. The lock also declares Linux CPU installations for x86-64 and AArch64.

## Run on your own text

| Script | Inputs | Result |
| --- | --- | --- |
| [train.py](train.py) | `--texts DIR --output DIR --steps N` | Trains byte-level BPE and a small GPT-2 from scratch. Saves config, tokeniser, model weights and records. |
| [adapt.py](adapt.py) | `--model DIR --texts DIR --output DIR --steps N` | Trains a LoRA adapter for local GPT-2. Saves the original tokeniser, adapter files and records. |
| [inspect_saved.py](inspect_saved.py) | `--model DIR --prompt TEXT`, optionally `--adapter DIR` and `--new-tokens N` | Opens the saved base (and adapter) in a new process. Prints prompt IDs, next-token probabilities and a greedy continuation. |

Prefix a command with `uv run --locked --offline python`. Both training
scripts accept `--learning-rate`. Supply at least two distinct non-empty UTF-8
`.txt` or `.md` documents and choose a new output directory on a local
filesystem. `split.json` identifies source files by relative path and content
hash. `metrics.json` gives training settings and the mean held-out loss over
valid next-token targets before and after updates. Output is published only
after all files have been saved.

For an explicit compatible pretrained base, supply its local GPT-2 config,
single safetensors weights file and original fast tokeniser. Keep the base at
the same revision you adapted. The adapter metrics describe whether the
base’s original training provenance was available. Training requires enough
memory to load that base in float32 on the CPU. These scripts are small
single-device examples and keep their documents and token windows in memory.
They are separate from the app’s checkpoint, Docker and serving routes.
