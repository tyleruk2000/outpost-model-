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
model is described [below](#use-a-tuned-chat-model-in-ollama): all three steps were
run on one real lesson run, and its replies in a separate Ollama matched the lab's
own. You can run the Python example above with a scratch-lab checkpoint today.

[Comparison report and instructions for repeating the experiment](superpowers/handoff/2026-11-29-deeper-look/task-27-report.md)

## Use a tuned chat model in Ollama

The [chat lesson](chat-model-fine-tuning.md) saves a small
[LoRA](glossary.md#lora-low-rank-adaptation) adapter, not a whole model. Ollama runs
one [GGUF](glossary.md#gguf) file and knows nothing about adapters, so the export has
three steps. Each writes into one folder for the saved step,
`<lab data folder>/chat-export/<run>/step-<n>/`:

1. **Merge** (`variants/`): add the adapter into a full copy of the model, and check
   the copy gives the same numbers.
2. **Convert** (`gguf/`): turn the untouched base copy and the merged copy into GGUF
   files with the same pinned converter, then read them back two ways.
3. **Import** (`ollama/`): add the merged file to Ollama as one model.

Open a finished lesson run, choose a saved step and scroll to **Export step n to
Ollama**: the page draws the three steps with what each produced, its sizes and its
checks. Reading the page runs nothing. Steps 1 and 2 are buttons: **Merge**,
**Convert to GGUF** and **Run the reference check** each start one guarded process
(below), show its seconds and bytes written while it runs, and have a **Stop**. Where
the app cannot run a step (no examples environment, no `sandbox-exec`, the Qwen copy
not verified, the converter missing or its reference reader not built) the page says
why and shows the exact command to run in Terminal instead. Step 3 is the **Import into
Ollama** button, and it changes nothing until you press it. An own-examples training
run's save has the same export on its own page
([Your own chat examples](own-qwen-examples.md)), in `qwen-export/<run>/step-<n>/`.

### How a step runs from the app

`server/modellab/tuning/chat_export_jobs.py` runs one step at a time. For each:

- it holds the lab's shared model slot for the whole step, after checking that every
  earlier native job recorded that its process ended;
- it checks the export's source lock (`runtime/chat_export/source-hashes.json`), and
  for Merge hashes the lab's Qwen copy against its manifest, before it writes the
  job's launch record and starts the process;
- the process is the same program as the Terminal command (`merge.py`, `convert.py`
  or `reference.py`), run with the examples' Python under `sandbox-exec`
  (`chat_export/guard.py`): no network, reads only its job folder and the named
  folders, writes only to its job's `output` and `cache`, runs only the named
  programs, signals only itself. Convert's and the reference check's own children run
  inside that same fence and process group;
- it inherits the lab's shared native lock, has a time and output limit, and Stop ends
  it. At the end the guard sees the process's exit without collecting it
  (`waitid` with `WNOWAIT`), kills its group and every descendant it saw, waits until
  none is alive, collects it, checks the shared lock is free, and only then writes
  `supervisor.json`. Until that record exists the lab starts no other native job;
- on success the output moves into the export folder; nothing a failed or stopped
  step wrote is kept. The job folder,
  `<lab data folder>/chat-export-jobs/export-<id>/`, keeps its launch and ending
  records. Merge hashes the Qwen copy again after.

The page says **Verified for Ollama** only when the reference check of step 2 passed
and the separate Ollama check below passed on the same files.

### Status on 6 December 2026

All of the following was run once, for real, on this lab's development Mac (Apple M2
Max, 32 GiB, macOS 15.6.1), with the verified Qwen3-0.6B bundle and step 12 of lesson
run `477ead963295`, writing into a scratch folder:

- **Merge:** ran (measured above).
- **Convert and the file checks:** ran; both files passed all 16 checks.
- **Reference check through llama.cpp:** ran; passed its limits.
- **Separate Ollama check:** ran in a temporary store on a spare port; 12 of 12
  replies matched the lab's, and your usual Ollama store was unchanged.
- **Import into your own Ollama:** not run. It runs only when you press the button.
  The screen, the routes and the refusal to overwrite are tested with a fake Ollama;
  the same import code ran for real only against the temporary Ollama.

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
23 and 51 seconds and used up to about 5.3 GB of memory. Each copy is 2,384,234,968
bytes, about 1.6 times the original's 1,503,300,328. FP32 uses four bytes a number
where the original file uses two, but the original also stores the output matrix
as a separate copy of the embedding table, and the FP32 copies leave it out because
the model reuses that table ([weight tying](glossary.md#weight-tying-no-weight-tying-tie_weights),
`tie_word_embeddings` in its settings). Four runs, one of them by a reviewer and
one for the export below, gave the same merged file, byte for byte (SHA-256
`cd199ae3…8354`). The full receipt is
`docs/superpowers/handoff/2026-12-06-qwen-train-export/merge-parity-receipt.json`.

To repeat it, find the verified bundle folder (`chat-tuning-assets/78c18f…` in the
lab's data folder) and a finished lesson run's `checkpoints/step_12.pt`, then from
the repository's top folder (the export screen shows this command with your run's
paths filled in, writing to `chat-export/<run>/step-12/variants`):

```bash
examples/standard_tools/.venv/bin/python -I examples/standard_tools/chat_export/merge.py \
  --base "$bundle" --adapter "$run/checkpoints/step_12.pt" --out "$(mktemp -d)/variants" \
  --inputs server/modellab/tuning/authored_chat_inputs.json --policy runtime/chat_tuning/policy.json \
  --cases alder-crates hazel-colour rowan-lamps aspen-paraphrase spruce-absent larch-citation
```

It needs about 5 GB of free disk space for the two copies. The tests use a tiny
random model instead (`examples/standard_tools/tests/test_chat_export_merge.py`).

### The converter: one approved download

The owner approved one download on 6 December 2026: llama.cpp's source, which holds
the GGUF converter, at one release, kept in the git-ignored folder `tools/llama.cpp`
at the top of the repository. Nothing is installed system-wide or into the lab's
Python environments.

- **Source:** [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp),
  release [v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1)
  (published 4 December 2026), commit `1579b02545274244eb159d204218d8dfab37baf0`.
- **Licence:** MIT (the checkout's `LICENSE`).
- **Size:** 249,256 KiB on disk after a shallow clone, 40,972 KiB of it in `.git`.
- **Fetched with:**
  `git clone --depth 1 --branch v1.1.1 https://github.com/ggml-org/llama.cpp tools/llama.cpp`

`runtime/chat_export/toolchain.json` records the tag, the commit, the licence file's
SHA-256, one digest over the 154 files the converter runs (its script, its
`conversion` package and the `gguf-py` package, version 0.19.0, that writes the
file), and the names Python could import from the two folders the converter's import
path starts with, so that a file such as `torch.py` added there cannot run in place of
the real one. Before converting, `chat_export/toolchain.py` checks all of them and
refuses a checkout that differs. The converter is started with its own empty bytecode
folder, so cached `__pycache__` files in the checkout are never read. The converter runs with the examples environment's own
Python, which already has torch, transformers, numpy and PyYAML; `gguf` is read from
the checkout's `gguf-py` folder, so nothing was installed.

One import is missing, and is not needed: the converter imports `sentencepiece`
before it checks for a `tokenizer.model` file. Qwen3 has none, so the converter then
reads the byte-pair tokeniser (`tokenizer.json`) instead. `chat_export/convert_child.py`
replaces that one method with the same file check and no import, and refuses any
model that does have a `tokenizer.model`. Nothing else in the converter is changed.

**Moving the checkout.** The converter checks above do not depend on where the
checkout is, but the reference reader built by `chat_export/reference.py --build`
does: its build folder (`build-cpu`) records the checkout's full path in CMake's cache
and in the reader's library search path. On 6 December 2026 the checkout was moved from
a temporary folder to `tools/llama.cpp`; afterwards `toolchain.py` still found it ready,
but `build-cpu/bin/reference_logits` stopped at start with "Library not loaded:
@rpath/libllama.1.dylib", because it looked in the old folder. A moved checkout needs
its `build-cpu` folder removed and `reference.py --build` run again before the
reference check can run; that build is offline, as above. The toolchain check
`reference` value only says the reader file is there, not that it starts.

### Step two: GGUF files and two checks

`examples/standard_tools/chat_export/convert.py` converts `base-fp32` and
`merged-fp32` with `--outtype f16`, so both files hold their 2-D weights in
[F16](glossary.md#f16-float16-half-precision) and their norms in FP32, and any
difference between the two files comes from the adapter. The plan asks for F16 and no
quantised branch. Each conversion is a guarded child, as the lab's other native
children are ([architecture](architecture.md#guarded-native-children)): macOS
`sandbox-exec` with no network, no reads in your home, `/Volumes` or temporary
folders except the folders it needs, writes only to its job folder, at most 15 minutes and at most the expected size plus 64 MiB. A test runs a
stand-in converter under the same rules and shows that a write outside the job folder
and a network connection are both refused. A failed check leaves no output folder.
On a computer without `sandbox-exec` the step refuses unless you pass `--no-sandbox`.

**Check one, by hand.** `chat_export/gguf_check.py` reads each file's header with the
standard library only, sharing no code with the converter, and compares it with the
FP32 copy it came from:

- every tensor's name (after llama.cpp's renaming), shape and number type;
- the first 256 numbers of every tensor, which must equal the FP32 value rounded to
  F16, and the one weight the merge recorded;
- the model settings that decide the arithmetic (layers, widths, heads, rope base,
  norm epsilon, context length) and the file type;
- every token's text and type, the merge list, the end-of-turn and padding IDs, that
  no beginning-of-text token is added, and the chat template, byte for byte.

One rule of the converter's showed up here: six added tokens that `tokenizer.json`
marks as ordinary (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`,
`<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`) become control tokens in the GGUF,
because their text looks like `<|…|>`. The check expects that rule, by name.

**Check two, through llama.cpp.** `chat_export/reference.py --build` builds llama.cpp's
library for the CPU with this Mac's own compiler and CMake (configure and build run
under `sandbox-exec` with the network denied, and the options in the receipt turn off
everything that would download), then compiles a small reader,
`chat_export/reference_logits.c`. Reading each GGUF file through llama.cpp, it
compares with the FP32 copies in PyTorch on the six held-back prompts:

- the token IDs of each rendered prompt must equal the lesson's IDs exactly, and the
  text of those tokens must rebuild the prompt's bytes;
- the chat template llama.cpp reads must equal the original;
- every logit at every position, within limits written down before the first F16
  run: largest difference 0.5, average 0.02, and the top token may change only where
  the top two were within 1.0 (twice the largest difference, as in step one).

**Measured on 6 December 2026** (the Mac above, CPU, 4 threads):

- **Files:** `base-f16.gguf` and `merged-f16.gguf`, 1,198,182,240 bytes each, 310
  tensors, about half the FP32 copies' 2,384,234,968. Converting took 15.2 s and
  12.9 s, 32.4 s for the whole command. Both passed all 16 checks.
- **The recorded weight:** 0.020974705 in the merged FP32 copy is 0.0209808349609375
  in the merged F16 file, the nearest F16 value.
- **Base file through llama.cpp:** prompt IDs identical for all six prompts; largest
  logit difference 0.0389, average 0.00217; top token changed at 0 of 338 positions.
- **Merged file through llama.cpp:** prompt IDs identical; largest difference 0.0356,
  average 0.00229; top token changed at 0 of 338 positions.
- **The update survives conversion:** training changed the top token at 45 positions
  in PyTorch and at 45 in llama.cpp, the same 45 positions.
- **Time:** configuring and first building llama.cpp's library took 42 s; the reference command
  took 33.0 s and used up to 4.8 GB of memory.

### Step three: import into Ollama

**Import into Ollama** on the export screen adds the merged GGUF file to your Ollama
as one model. It runs `ollama create` with a [Modelfile](glossary.md#modelfile) the
lab writes into the step's `ollama/` folder: `FROM ../gguf/merged-f16.gguf` (a path
relative to the Modelfile, which Ollama's
[Modelfile reference](https://docs.ollama.com/modelfile) allows), the stop tokens
`<|im_end|>`, `<|im_start|>` and `<|endoftext|>`, temperature 0, at most 64 new tokens
and a 4,096-token context (the lesson's own decoding), Qwen's Apache-2.0 licence text,
and a comment saying what was changed and with which converter. Ollama's
[import guide](https://docs.ollama.com/import) describes this route for a GGUF file
and says Ollama does not quantise it. Both pages were read on 6 December 2026.

- **Preview import** first runs `ollama list` and shows the name it would create
  (`modellab-chat-<run>-step<n>:f16`), the size it copies into your Ollama store, the
  Modelfile and the command to remove it: `ollama rm <name>`.
- **Import into Ollama** must repeat the previewed name and the file's SHA-256. It
  hashes the file again, refuses a name that already exists (it never replaces a
  model), runs `ollama create` with a 10-minute limit and checks `ollama list` now
  names the model.

An imported model is Ollama's copy, not the lab's: deleting the step's export on
Storage (under Other saved records, Chat model exports) or resetting the lab's data
deletes the export folder but leaves the model in Ollama. `ollama rm <name>` removes it.

There is no `TEMPLATE` line. In the separate check below, Ollama 0.40.16 used the
chat template inside the GGUF file (its log: `selected=gguf_chat_template`) even when
an earlier Modelfile gave a Go template, and that template is the original, checked
byte for byte. It turns thinking on unless the request asks otherwise. With thinking
on, every reply in that first attempt went to Ollama's thinking field and stopped at
the 64-token limit with no answer. Ask with thinking off, as the lesson does:
`"think": false` in a chat request, or `ollama run --think=false <name>`.

### The separate Ollama check

`cd server && uv run python -m modellab.tuning.chat_export_check --data <data folder>
--run <id> --step <n>` checks a step's files without touching your Ollama store. It
records your store (every file under `~/.ollama`, with size and modification time,
the SHA-256 of every manifest, and `ollama list`), starts a second `ollama serve` on
a free loopback port with an empty temporary store and cloud features off
(`OLLAMA_MODELS`, `OLLAMA_HOST`, `OLLAMA_NO_CLOUD=1`, from Ollama's
[FAQ](https://docs.ollama.com/faq), read 6 December 2026), imports the merged and the
base file there with the app's own import code, asks each for the six held-back
replies with thinking off, stops that server, deletes its store and records your
store again.

**Measured on 6 December 2026**, the Mac above, Ollama 0.40.16 (Homebrew), which ran
the model on the Mac's GPU (Metal):

- **Replies:** 12 of 12 identical, word for word, to the replies the lab's own
  evaluator saved for this run: six from the tuned model ("Alder station has six
  crates [1].") and six from the base ("Alder station has six crates. [1]").
- **Your store:** 18 files, 1,881,957,007 bytes, the same before and after, with the
  same manifests and the same `ollama list` (`qwen3:0.6b` and `qwen3:1.7b`).
- **The temporary store** held 2,396,390,683 bytes before it was deleted. The check
  took 10.5 s.
- **Prompt length:** Ollama counted the same number of prompt tokens as the lesson's
  IDs for each prompt (for example 55). That is a count only: the token IDs Ollama
  used and its rendered prompt bytes were not captured, because its debug log at
  `OLLAMA_DEBUG=2` did not show them.

### What was not done

- **Building the reference reader from the app.** `reference.py --build` stays a
  Terminal command: it configures and compiles llama.cpp with this computer's compiler.
- **Quantised files** such as [Q4_K_M](glossary.md#q4_k_m-k-quant-quantisation-type).
  The plan keeps this export to F16; a quantised file would need its own checks.
- **A real import into your own Ollama.** Only you start that, with the button.
- **Linux.** The converter's sandbox uses macOS `sandbox-exec`; elsewhere the step
  refuses unless you pass `--no-sandbox`, which leaves the converter unfenced.
- **Ollama's token IDs.** Compared by count only, as above.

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
