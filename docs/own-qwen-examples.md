# Your own chat examples for Qwen

This guide goes with **Train → Fine-tune → Own chat examples for Qwen**. It explains
what happens to a question-and-answer example before a chat model could be trained on
it, using your own rows. The page checks and saves examples on every computer. The
later steps, preparation with Qwen's real tokeniser, a short training, a comparison on
your held-back rows and an export for Ollama, run only in a separate practice lab that
the owner turns on (below).

## The idea in one picture

A chat model such as [Qwen3-0.6B](glossary.md#qwen-qwen3-06b) never sees your
fields separately. Its [chat template](glossary.md#chat-template) joins them into one
text with fixed markers, and its [tokeniser](glossary.md#tokeniser-tokeniser_id) turns
that text into [token IDs](glossary.md#token-id-id). For one row the lab builds exactly
this text (`server/modellab/fine_tuning/qwen_preparation.py`, `_render`):

```text
<|im_start|>system
Answer from the passage only.<|im_end|>
<|im_start|>user
[1] Green tea is steeped for two to three minutes.
How long is green tea steeped?<|im_end|>
<|im_start|>assistant
<think>

</think>

Two to three minutes.<|im_end|>
```

Everything up to and including the empty `<think>` block is the **prompt**: what the
model reads. The reference answer and the `<|im_end|>` end marker are the **answer**:
what it is trained to write. The page colours the two parts differently.

## Answer-only labels and the one shift

Each token gets a label. Prompt tokens get −100, a value the training loss skips
([answer-only labels](glossary.md#answer-only-labels-loss-mask)); answer tokens get
their own token ID as the label. The labels are not shifted. The shift happens once,
inside the loss: position *t* is scored on the label at *t* + 1. So the last prompt
token is trained to predict the first answer token, and the token before the end
marker is trained to predict the end marker. No prompt token is ever a target.

The real-tokeniser test checks this for every admitted row
(`server/tests/test_qwen_examples_tokeniser.py` and
`server/tests/test_qwen_examples_prepare_real.py`): the input IDs equal a separate
re-tokenisation of the template, the prompt IDs equal the template's generation
prefix, and the trained positions are exactly the last prompt position to the
position before the end marker.

## The file format

One JSON object per line ([JSON Lines](glossary.md#json-lines-jsonl)), at most 1 MiB
and 256 rows (`server/modellab/fine_tuning/qwen_contracts.py`):

| Field | What it holds |
|---|---|
| `id` | A name for the row: lower-case letters, digits and hyphens, starting with a letter. |
| `family` | Rows that come from the same source share a family. |
| `split` | `train`, `validation` or `final`; each needs at least one row. |
| `system` | The instruction line, at most 2,048 characters. |
| `passages` | One or two passages, `{"marker": "1", "text": …}` and marker `"2"`. |
| `question` | The question, at most 2,048 characters. |
| `reference` | The answer you want, at most 256 characters, with no space at either end. |

Press **Use the worked example** on the page for three valid rows.

## What the check refuses, and why

**Check examples** (`server/modellab/fine_tuning/qwen_check.py`) lists every line the
save would refuse, with the field and a reason, never your text. The save itself stops
at the first problem; the check is there so you can fix them all at once. The check
accepts a file exactly when the save would.

- **Control markers.** Text containing `<|`, `|>`, `<think>`, `<tool_call>` and the
  other markers in `RESERVED` is refused, because the template uses those markers
  itself and the model could not tell your text from the template's.
- **Cross-split leaks.** A family must stay in one split, and the same passages and
  question may not appear in two splits. Otherwise the held-back rows would test text
  the model trained on (see [source family](glossary.md#source-family)).
- **Too long.** Texts over their character limits are refused here. How many tokens a
  row becomes is measured only by the real tokeniser, during preparation: a row over
  128 tokens with its template is then left out, with the reason
  `positions_exceed_128`, and the rest are still shown.
- Missing or unknown fields, duplicate ids, a byte-order mark, invalid UTF-8 or JSON.

More than 12 training rows can be saved, but the fixed recipe uses at most 12, so
preparation refuses that file.

## Saving and privacy

Saved examples go into the lab's `qwen-examples` folder: the original bytes, the
checked rows, a manifest and a permission record. They are private by default; a
private file is listed only as "Private examples", and each later reading or
preparation asks again with its own checkbox. Ticking "I have reviewed every
reference answer" is required: the lab cannot check that an answer is true. The lab
also cannot tell whether Qwen saw your texts when it was first trained, and the
families are your own labels, so they do not prove rows are independent.

## Preparation with the real tokeniser

Preparation (`server/modellab/fine_tuning/qwen_activation.py`, `preparation_body`)
runs Qwen's tokeniser twice, in two separate processes inside the macOS
[sandbox](glossary.md#sandbox-sandbox-exec): one sees only the training rows, the
other only the validation and final rows. Each process gets a copy of the eight
tokeniser files and never the model weights. The lab checks every prepared row's
token bytes against the template text, then saves the record in
`qwen-preparations`, marked unavailable. Only after the job writes its completed
ending, naming that record's revision, does the page call it completed
(`server/modellab/fine_tuning/qwen_store.py`, `read_joined`). A crash between the two
leaves it "unconfirmed", never completed. Every reading of the prepared rows takes
current permission again and rebuilds the record against the saved examples.

Measured on this lab's development Mac (Apple silicon, macOS 15.6.1) on 6 December
2026: `server/tests/test_qwen_examples_prepare_real.py`, which starts the app, saves
six rows and prepares them through the page's own routes, took 8.8 seconds in all on one run
and 15.4 seconds on a second run the same day (with 12 GiB of memory free); the time varies from run to run.
A preparation does not wait for the shared training slot: if another job holds it, the
preparation fails at once with the reason `training_busy`.

### Turn preparation on

Preparation starts processes, so it is off unless the owner turns it on, and then only
in a separate, disposable practice lab on this computer. It needs macOS with
`sandbox-exec`, the optional standard-tools environment
(`examples/standard_tools/.venv`) and a Qwen3-0.6B copy you already have.

1. Make the practice lab (from `server/`):
   `uv run python -m modellab.fine_tuning.qwen_activation create`.
   It prints a new data folder under the system's temporary folder. The folder records
   the current code and environment; after either changes, make a new one.
2. Start the lab in it:
   `MODELLAB_DATA=<that data folder> MODELLAB_QWEN_PREPARATION=1 MODELLAB_QWEN3_SOURCE=<your Qwen3-0.6B folder> scripts/start.sh`.
   It listens on port 8321 unless `PORT` names another; use another port (for example
   `PORT=8322`) if your usual lab is running.
3. On **Train → Fine-tune a chat model**, verify the copy you already have. Nothing is downloaded.

Anywhere else the page says why preparation is unavailable: the switch is off, the
lab is not a practice lab, the lab listens on a network, the sandbox or the
environment is missing, the code changed since the practice lab was made, or the model
copy is not verified yet. `MODELLAB_QWEN_PREPARATION` must be `0` or `1`; any other
value stops the lab from starting.

## Training a small adapter on your examples

Once a preparation is completed, **Start short training** (step 5 on the page) trains
a new adapter on its training rows (`server/modellab/fine_tuning/qwen_training.py`).
It uses the chat lesson's recipe unchanged (`runtime/chat_tuning/policy.json`): a
[LoRA](glossary.md#lora-low-rank-adaptation) adapter of rank 8, alpha 16, no
dropout, on the query and value matrices of all 28 layers (1,146,880 trainable
numbers), 32-bit floats on the CPU, the base model frozen;
[AdamW](glossary.md#adamw) at learning rate 0.0002 with weight decay 0.01 and no
learning-rate schedule, the gradient norm clipped to 1.0, seed 0, batch size 1. It makes
12 updates, one row each, cycling through the training rows in file order, and
saves the adapter (with the optimiser's state from update 1 on) after updates 0, 1,
4, 8 and 12. Each update's [loss](glossary.md#loss) is the mean over the answer
tokens and the end marker only.

The training runs as one more process inside the same sandbox as preparation. It
gets the receipt of its rows, the prepared rows, an identity record and a copy of the
verified weights, and may write only its fixed output names. The lab hashes its own
copy of the weights (`model.safetensors`) before and after; the process checks that
the frozen base weights are unchanged when it closes. Every update's loss appears on
the page as it arrives. **Stop training** ends the run after the update under way,
keeps the saves already made and records the run as stopped. When the run is saved,
the page reads each save again from its bytes alone: the file's header, the run
identity it names and its tensor list. That check does not run the model.

The same switch and practice lab turn training on as preparation (below); there is
no second switch.

Measured on this lab's development Mac (Apple M2 Max, 32 GiB, macOS 15.6.1, CPU) on
6 December 2026 with `server/tests/test_qwen_examples_train_real.py`
(`MODELLAB_TEST_QWEN_TRAIN=1`), which prepares five authored rows (two training
rows) and trains through the page's own routes, twice:

- From Start to a saved run: 507.9 seconds on the first run, when the lab checked
  the whole operation (current permission and inputs) after every block it hashed of
  the 1.5 GB weights file (64 KiB or 1 MiB); 42.6 seconds once those checks ran every
  64 MiB. Each update took 0.52 to 0.69 seconds.
- Loss at updates 1 to 12: 0.3966, 0.1914, 0.0334, 0.0260, 0.0053, 0.0037, 0.0013,
  0.0017, 0.0003, 0.0011, 0.0001, 0.0008. Near zero means the adapter now gives the
  two training answers a very high probability, token by token; with two rows this
  shows the training runs, not that replies to other questions changed.
- Gradient norm before clipping at update 1: 6.906 (clipped to 1.0).
- Saves: 4,620,152 bytes at update 0 (adapter only); about 13.8 MB at the others
  (adapter and optimiser state).
- The weights file's SHA-256 equalled the recorded one before and after both runs,
  and both runs gave the same adapter digest.

A stopped run cannot be continued: start a new run from the beginning. Continuing
would need a save at the update reached, and the saves are fixed at updates 0, 1, 4, 8
and 12 because they are part of the chat lesson's recipe, whose identity its recorded
measurements name.

One training run, with its saves, or one preparation can be deleted on Storage, under
Other saved records; a preparation is kept while a training run made from it is kept,
and a run is kept while a comparison names it. Delete lab data removes them all.

## Comparing replies on your held-back rows

After a run is saved, **Compare on held-back rows** (step 6) runs two more sandboxed
processes, one after the other (`server/modellab/fine_tuning/qwen_evaluation.py`,
`examples/standard_tools/qwen_examples/evaluate.py`):

1. the base model alone, with no adapter layers at all;
2. the base with the run's last save (update 12, or the last one a stopped run made),
   read from the save and checked against the run's identity and the save's SHA-256.

Both answer the same rows: every held-back row (validation and final) the preparation
kept, in file order, at most 125. Each reply starts from the row's own prompt as the
preparation tokenised it, with thinking off and the reference answer left out, and is
decoded greedily (the most likely token each time) until the end-of-turn token or 64
new tokens, as the chat lesson decodes. For each row the lab saves the exact prompt
token IDs, the reply's token IDs and text, why it ended, and the reference answer's
mean loss under teacher forcing: the training loss on that row, over the answer tokens
and the end marker. Each arm has 600 seconds; a row not reached in time, or after
**Stop comparing**, is listed as not compared. The lab hashes its weights file before
and after, and each process checks the frozen weights are unchanged when it closes.

The page shows the two replies side by side with whether they differ. "Exactly the
reference" means the reply's tokens are the reference's tokens; it is not a judgement
of meaning, and a correct reply in other words does not count. Nothing grades the
replies. A few rows show what these two models wrote for these prompts with this
decoding, nothing more: not whether the adapter helps in general, and not whether the
base met similar text before you wrote it. The rows' text can come from a private
file, so the page reads them only with current access to the same examples (and the
private confirmation).

## Exporting a save for Ollama

Below the comparison, the same export as the chat lesson's
([Export for Ollama](export-for-ollama.md)) works on the run's last save: **Merge**,
**Convert to GGUF** and **Run the reference check**, each one guarded process started
from the page with its progress and a **Stop**, then the same previewed **Import into
Ollama**. The export folder is `qwen-export/<run>/step-<n>` in the lab's data folder,
and the model name Import would create is `modellab-own-<run>-step<n>:f16`. Convert and
the reference check need the pinned llama.cpp checkout in `tools/llama.cpp` (or the
folder `MODELLAB_LLAMA_CPP` names) with its reference reader built once, as the export
guide says; without it the page says so and shows the exact commands. An export is
deleted on Storage, under Own-examples exports, and never while a step writes into it.

## Measured from authoring to a checked GGUF file

On this lab's development Mac (Apple M2 Max, 32 GiB, macOS 15.6.1, CPU) on
6 December 2026, `server/tests/test_qwen_examples_end_to_end_real.py`
(`MODELLAB_TEST_QWEN_TRAIN=1`, with `MODELLAB_TEST_QWEN_BUNDLE` and the llama.cpp
checkout) ran the whole path through the page's own routes in a temporary practice lab,
twice, with the five authored rows above (two training rows, three held-back rows).
Import was not pressed. Both runs gave the same numbers except the times:

| Step | Seconds (first run, second run) | Result |
|---|---|---|
| Preparation | 6.1, 8.1 | 5 rows prepared |
| Training | 42.7, 42.7 | the 12 losses listed above, the same to four places |
| Comparison | 59.9, 45.5 | 3 of 3 rows answered by both arms; 3 replies changed |
| Merge | 28.7, 26.7 | merged against unmerged adapter: largest logit difference 0.000291 (limit 0.001), top token changed at 0 of 338 positions |
| Convert | 49.4, 34.8 | two F16 GGUF files of 1,198,182,240 bytes, 16 of 16 file checks passed each |
| Reference check | 20.5, 18.5 | llama.cpp against FP32: largest logit difference 0.0389 (base) and 0.0368 (merged), prompt token IDs and chat template identical, passed |

In the comparison, every reply ended at the end-of-turn token. Neither arm's reply was
exactly the reference's tokens in any of the three rows. The reference's loss was lower
with the adapter in all three: 0.800 to 0.227 (river-length), 0.627 to 0.268
(bridge-year) and 1.519 to 0.367 (bell-count). With three rows this shows the adapter
changed what the model writes and how likely it finds these answers; it does not show
that the replies got better. Training changed the top token at 27 of 338 positions of the
six fixed lesson prompts, in PyTorch and in llama.cpp alike. The weights file's SHA-256
equalled the recorded one before and after every step, every export process has its
confirmed ending record, and `ollama list` printed the same before and after.

### What the sandbox does not stop

`sandbox-exec` is marked deprecated in its own manual page on macOS 15.6.1. The
profile refuses running other programs, signalling other processes and writing
outside the job's `output` and `cache` folders. It still allows: a child process
that forks and leaves its group between two checks (every 125 ms); talking to system
services over XPC; reading files outside the protected folders, such as system files;
and code that is not hash-checked (the environment's installed packages and the
standard library). See the continuation report in
`docs/superpowers/handoff/2026-12-03-backlog-continuation/qwen-own-examples/` for
the reasoning and the manual steps for a preparation the lab refuses to settle.

## Where this differs from real practice

The two standard pieces used here are named and sourced in the glossary: the chat
template is the model's own (Hugging Face Transformers renders the same text, which
the real-tokeniser test compares against), and −100 is the default value PyTorch's
cross-entropy loss ignores. What is the lab's own choice, and small on purpose: one
fixed model (Qwen3-0.6B), single-turn rows with one or two passages, at most 128
positions per row and 12 training rows, CPU only, two sandboxed processes per
preparation, one per training run and two per comparison, 12 updates whatever the
number of rows, at most 125 held-back rows compared, and every row checked and shown. How large pipelines elsewhere tokenise
and batch their data was not measured here.
