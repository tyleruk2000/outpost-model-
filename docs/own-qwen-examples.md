# Your own chat examples for Qwen

This guide goes with **Train → Fine-tune → Own chat examples for Qwen**. It explains
what happens to a question-and-answer example before a chat model could be trained on
it, using your own rows. The page checks and saves examples on every computer. The
last step, preparation with Qwen's real tokeniser, runs only in a separate practice
lab that the owner turns on (below). Training on own examples is not built yet.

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
preparation, and every row checked and shown. How large pipelines elsewhere tokenise
and batch their data was not measured here.
