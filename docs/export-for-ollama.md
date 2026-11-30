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
planned **Tuning lab** takes a different starting point: a supported
pretrained model with its original tokeniser. Fine-tuning adjusts that model's
weights on chosen examples. Exporting and testing that adapted model is future
work. You can run the Python example above with a scratch-lab checkpoint today.

[Comparison report and instructions for repeating the experiment](superpowers/handoff/2026-11-29-deeper-look/task-27-report.md)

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
