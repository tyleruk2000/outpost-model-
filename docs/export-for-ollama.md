# Use a trained checkpoint outside the lab

You can open your checkpoint in Python and ask it what comes next. The checkpoint
contains the weights learned during training. Its tokeniser turns your text into
the numbered entries those weights learned to read.

The lab offers Python access for both character and byte-pair checkpoints. The
Ollama export experiment found input differences for both, so neither has an
export action.

## Try your own checkpoint

Finish a training run and find its saved step on **Runs**. From the repository's
top folder, run the following in a terminal. It opens the most recently created
GPT run with an accessible saved step and prints its run ID and step so you can
compare it with the app. If your lab uses a custom data folder, use the same
`MODELLAB_DATA` setting in this terminal.

```bash
cd server
uv run python - <<'PY'
from modellab.lab import open_lab

lab = open_lab()
runs = [r for r in lab.runs() if r.kind == "gpt" and r.steps_available
        and not r.archived and r.checkpoint_location_connected is not False]
if not runs:
    raise SystemExit("Train a GPT and save a step, or reconnect or restore its weights.")
model = lab.load(runs[0].id)
print("Run", model.run.id, "step", model.step, "tokeniser", model.tokeniser.type)

for prompt in ("seal.", " seal."):
    ids = model.encode(prompt)
    print("Text", repr(prompt), "token IDs", ids)
    if len(ids) > model.config.block_size:
        print("Try a shorter prompt for this checkpoint.")
        continue
    logits, _ = model.forward(ids, capture=False)
    probabilities = logits[0, -1].softmax(dim=-1)
    for token in probabilities.argsort(descending=True)[:5].tolist():
        print(token, repr(model.decode([token])), f"{probabilities[token]:.2%}")
PY
```

To inspect a particular saved step, replace `lab.load(runs[0].id)` with
`lab.load("your run ID", step=your_step_number)`, using the ID and number from
Runs. The five percentages are your checkpoint's probabilities for its five
most likely next tokens. They can add up to less than 100% because the model
also assigns probability to the rest of its vocabulary. A byte-pair token can
hold part of a UTF-8 character, so displaying it in isolation can show `�`.

Compare the two lines of token IDs. Did adding the space produce a new first
token, change an existing token or change the number of tokens? Which next
token gained probability? Try the same text with a character run and a byte-pair
run. Each run has its own vocabulary, so read the text alongside each ID.

## What happened in the Ollama experiment

GGUF is a file format that can hold weights and the instructions for reading a
model. A runtime is the program that executes them. We trained two GPTs on the
CPU, saved each at step 12 and opened their converted weights in llama.cpp
through its Python package. With identical input IDs, both implementations ranked
the same five next tokens in the same order for all 20 prompts. The largest
probability difference was under 0.000008 for both checkpoints.

Reading the original text exposed a separate problem. These results came from
the test checkpoints, so your own vocabulary and probabilities can differ.

| Input | Lab token IDs | Closest tested conversion | Effect on the prediction |
| --- | --- | --- | --- |
| `🦔🦊` with the character checkpoint | `[0, 0]` | `[0]` | The lab used one unknown ID per unseen character. The runtime joined the two unknowns. Token 15 went from 6.37% in the lab to 7.93% in the runtime. |
| `" seal."` with the byte-pair checkpoint, including its leading space | `[299]` | `[293, 46]` | Training learned a single token containing the space, letters and full stop. The runtime split off the full stop. Token 289 went from 2.95% to 0.63%. |

The closest encoding for each type passed 19 of the 20 prompts. The acceptance
rule required all 20. Training on a larger dataset can change which pairs merge. It
does not guarantee that two text-splitting rules will give the same IDs. Replacing a trained model's tokeniser
can change which learned weights it reads for a prompt.

The experiment ran llama.cpp on the CPU. Ollama itself was not tested. The
**Fine-tune a chat model** lesson takes a different starting point: a supported
pretrained model, Qwen3-0.6B, with its original tokeniser. Exporting that tuned
model is described [below](#use-a-tuned-chat-model-in-ollama): the first step is
measured, the rest is not built. You can run the Python example above with a
scratch-lab checkpoint today.

[Comparison report and instructions for repeating the experiment](superpowers/handoff/2026-11-29-deeper-look/task-27-report.md)

## Use a tuned chat model in Ollama

The [chat lesson](chat-model-fine-tuning.md) saves a small
[LoRA](glossary.md#lora-low-rank-adaptation) adapter, not a whole model. The plan
(`docs/superpowers/plans/2026-12-03-chat-model-fine-tuning.md`, Tasks 7 and 8) has
four steps before the lab may call a tuned model **Verified for Ollama**:

1. **Merge.** Add the adapter into a full copy of the model and check the copy gives
   the same numbers. *Built as a command-line step; measured below.*
2. **Convert.** Turn the base copy and the merged copy into
   [GGUF](glossary.md#gguf) files with the same converter, then check the token IDs,
   settings and [logits](glossary.md#logit) a separate reference program reads from
   them. *Not built: the tools are not on this Mac.*
3. **Import into a separate Ollama.** Load the GGUF files into a second, temporary
   Ollama model folder, never your usual one, and chat with them. *Not built.*
4. **Show it in the app**, with the licence and a note of what was changed. *Not built.*

### Step one: a merged copy of the tuned chat model

The adapter changes each targeted weight matrix W by adding scale × (B × A), where
A and B are the two small adapter matrices and scale = alpha ÷ rank = 16 ÷ 8 = 2.
A runtime such as Ollama does not know about adapters, so the change has to be
stored in the weights once: W′ = W + 2 × (B × A), a
[merged adapter](glossary.md#merged-adapter-folded-adapter).
`examples/standard_tools/chat_export/merge.py` does this. It opens the base in
[FP32](glossary.md#fp32-float32), saves an untouched copy (`base-fp32`), adds the
saved adapter and records the model's logits on fixed token IDs, merges, saves
`merged-fp32`, opens that copy again from disk as another program would, and
compares. It also copies the tokeniser and licence files into both copies
unchanged. It reads the model folder and the saved step and writes only one new
folder; it downloads nothing.

The limits were written down before the first run: no logit may differ by more than
0.001, the average difference must stay under 0.0001, and the highest-scoring token
may change only where the top two were already within 0.002 of each other.

**Measured on 6 December 2026**, on this lab's development Mac (Apple M2 Max,
32 GiB, macOS 15.6.1, CPU, 4 threads, torch 2.15.0), with the verified Qwen3-0.6B
bundle and step 12 of an earlier lesson run, using the six held-back prompts
(338 positions, 51,354,368 logits):

- **Merged copy against the unmerged adapter:** largest difference 0.000186, average
  0.0000126; the top token changed at 0 of 338 positions.
- **Saved base copy against the original base:** largest and average difference 0;
  no top token changed.
- **Tuned against base** (the update itself, not a check): largest difference 7.51,
  average 0.367; the top token changed at 45 of 338 positions.

So merging passed its limits: the merged copy behaves like the adapter it came
from, up to rounding. The last item shows the training did change the model: the
most likely next token differs at 45 positions. One weight shows the arithmetic:
layer 0's query matrix, row 1351, column 9, was 0.021484375; B × A there is
−0.000254835; the merged weight is 0.021484375 + 2 × (−0.000254835) = 0.020974705.
The model folder's file hashes were the same before and after. A run took between
23 and 32 seconds and used up to about 5.3 GB of memory. Each copy is 2,384,234,968
bytes, about 1.6 times the original's 1,503,300,328. FP32 uses four bytes a number
where the original file uses two, but the original also stores the output matrix
as a separate copy of the embedding table, and the FP32 copies leave it out because
the model reuses that table ([weight tying](glossary.md#weight-tying-no-weight-tying-tie_weights),
`tie_word_embeddings` in its settings). Three runs, one of them by a reviewer, gave
the same merged file, byte for byte. The full receipt is
`docs/superpowers/handoff/2026-12-06-qwen-train-export/merge-parity-receipt.json`.

To repeat it, find the verified bundle folder (`chat-tuning-assets/78c18f…` in the
lab's data folder) and a finished lesson run's `checkpoints/step_12.pt`, then from
the repository's top folder:

```bash
examples/standard_tools/.venv/bin/python -I examples/standard_tools/chat_export/merge.py \
  --base "$bundle" --adapter "$run/checkpoints/step_12.pt" --out "$(mktemp -d)/variants" \
  --inputs server/modellab/tuning/authored_chat_inputs.json --policy runtime/chat_tuning/policy.json \
  --cases alder-crates hazel-colour rowan-lamps aspen-paraphrase spruce-absent larch-citation
```

It needs about 5 GB of free disk space for the two copies. The tests use a tiny
random model instead (`examples/standard_tools/tests/test_chat_export_merge.py`).

### What the rest of the export needs

Nothing below is installed on this Mac (checked 6 December 2026). Each needs your
approval before anything is downloaded:

- **llama.cpp's `convert_hf_to_gguf.py`** and its `conversion` package, for step 2:
  it writes the GGUF files. Source: [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
  Licence MIT. Version: to be pinned to one release. Download size not measured.
- **The `gguf` Python package**, version 0.19.0 as in the earlier experiment, for step 2:
  the converter writes with it, and it can read the files back independently.
  Licence MIT. A 118,475-byte wheel, plus numpy, PyYAML, requests and tqdm
  ([PyPI](https://pypi.org/project/gguf/0.19.0/)).
- **`llama-cpp-python`**, version 0.3.38 as in the earlier experiment, for step 2: the
  reference program that reads token IDs and logits from a GGUF file. Licence MIT. A
  79,441,646-byte source archive, built here with a C++ compiler and CMake
  ([PyPI](https://pypi.org/project/llama-cpp-python/0.3.38/)).

Sizes and licences were read from those pages on 6 December 2026.

Whether that converter supports Qwen3 was not checked: the script looks up each
model type in its `conversion` package, which was not read. Ollama 0.40.16 is
already installed. The two Qwen3 models in your Ollama, `qwen3:0.6b` and
`qwen3:1.7b`, are stored as Q4_K_M (about four bits a weight, `ollama show`) and are
inference files; they cannot stand in for the training bundle or for the export.

**The separate Ollama (step 3), not run.** Ollama reads its model folder from
`OLLAMA_MODELS` and its address from `OLLAMA_HOST`
([Ollama FAQ](https://docs.ollama.com/faq), read 6 December 2026), so a second
server can use an empty temporary folder on another loopback port:

1. Record your usual store: `ollama list` and a listing with hashes of
   `~/.ollama/models/manifests`.
2. `OLLAMA_MODELS="$(mktemp -d)" OLLAMA_HOST=127.0.0.1:11500 ollama serve`, then
   `OLLAMA_HOST=127.0.0.1:11500 ollama create …` from the checked GGUF file.
3. Chat with it through that port only, stop it, and repeat step 1: both listings
   must be unchanged.

This was not started, because there is no checked GGUF file to import yet and the
plan asks for the reference check first.

## Repeat the CPU compatibility check

For development, the following commands create a separate temporary environment
and download the pinned verification tools. Start in the repository's `server`
folder with a C++ compiler, CMake, uv and Python 3.13 available. On this Mac,
release 0.3.38 of the Python binding forcibly enabled Metal even when given a
CPU build flag. The small edit below changes that build setting in the temporary
source copy. The tokeniser and model code in llama.cpp are the released code.

```bash
(
set -e
work=$(mktemp -d)
printf 'Working folder: %s\n' "$work"
UV_PROJECT_ENVIRONMENT="$work/env" uv sync --frozen --python 3.13
py="$work/env/bin/python"
uv pip install --python "$py" pip gguf==0.19.0
"$py" -m pip download --no-deps --no-binary llama-cpp-python -d "$work" llama-cpp-python==0.3.38
tar -xzf "$work/llama_cpp_python-0.3.38.tar.gz" -C "$work"
"$py" - "$work/llama_cpp_python-0.3.38/CMakeLists.txt" <<'PY'
from pathlib import Path
import sys

if sys.platform == "darwin":
    path = Path(sys.argv[1])
    source = path.read_text()
    setting = 'set(GGML_METAL "ON" CACHE'
    assert source.count(setting) == 1
    path.write_text(source.replace(setting, 'set(GGML_METAL "OFF" CACHE'))
PY
CMAKE_ARGS="-DGGML_METAL=OFF" CMAKE_BUILD_PARALLEL_LEVEL=6 "$py" -m pip install "$work/llama_cpp_python-0.3.38"
"$py" -c 'import gguf, llama_cpp; print(llama_cpp.llama_print_system_info().decode())'
MODELLAB_THREADS=1 OMP_NUM_THREADS=1 "$py" -m pytest tests/test_export.py -n0 -m slow --basetemp="$work/results"
)
```

On the measured run, five weight checks passed and five complete prompt
comparisons had expected failures, shown as `xfailed`. An unexpected complete
match would fail the test suite so the export decision could be revisited.
The command prints its working folder. Its `results` directory holds one
`comparison.json` per candidate with all 20 rows.
Add `--runxfail` to see the original acceptance failures directly.
