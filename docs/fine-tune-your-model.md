# Fine-tune a saved lab model

Fine-tuning starts with weights a model already has and trains them on selected
examples. Here, you choose a saved lab GPT and new text. The lab creates a
separate learning run. The original model, its saved steps and its optimiser
history remain unchanged.

This native recipe practises predicting the next piece of prose. Notes alone
do not teach a model a particular question-and-answer format. Supported local
GPT-2 adaptation and Qwen labelled-reply training have separate recipes. The
[Qwen chat lesson](chat-model-fine-tuning.md) is available with its fixed teaching
examples; custom chat examples and the local GPT-2 browser workflow are still
being developed. An Ollama tag or GGUF file is not a supported training bundle
for this flow.

```mermaid
flowchart LR
  accTitle: A new learning run starts from an exact saved model
  accDescr: The lab copies the selected model weights and keeps its dictionary. New text is encoded with that dictionary. A new optimiser changes only the child run, which saves its own starting and later steps.
  P["Selected saved GPT weights"] --> Z["Child step zero: exact copied weights"]
  D["Original dictionary"] --> I["Your new text as original token IDs"]
  I --> U["Fresh optimiser updates child weights"]
  Z --> U
  U --> S["Child's own later saved steps"]
  Z --> C["Compare the same new validation targets"]
  S --> C
```

## What carries over, and what starts again?

| Part | What this flow does | Why it matters |
| --- | --- | --- |
| Selected weights | Copies the exact saved step into the new run. | Child step zero may already contain many updates from the parent. It is not random initialisation. |
| Architecture and dictionary | Keeps the original dimensions, vocabulary and token IDs. | Changing what an ID means would change the meaning of the model's existing rows. |
| New text | Encodes the selected dataset with that dictionary. | The preview reports real coverage and unavailable inputs before training. |
| Optimiser | Starts fresh AdamW state and a new step counter. | This is a new experiment, unlike resuming the old run with Continue. |
| Saved files | Writes a new child's state and history. | The original model stays available for separate inspection. |

The initial native recipe runs on CPU. It accepts supported bounded lab GPT
checkpoints or weight snapshots; it does not import arbitrary Python model
files. A missing or changed original dictionary, changed selected save or
unsupported model gets an explanation before training can start.

## Read the preview before starting

Open **Train → Fine-tune a saved model**, or use **Fine-tune from step N** beside
a saved checkpoint in Runs. The latter keeps that exact step selected.

Choose an exact saved model step and a ready dataset. Preparing the preview
encodes the new text and reads the selected saved identity. It does not update
weights or generate a reply. Check the input/next-token pairs, training and
validation token counts, and unknown-token count.

Use **Preview new text** to make this preparation. Merely opening the page or
changing the selectors does not train the model.

![Actual original-dictionary coverage and next-token IDs before a new child run](screenshots/native-fine-tuning-preview.png)

This disposable example has 270 unknown IDs among 2,700 training tokens. The
table shows the actual original dictionary's unknown token instead of silently
adding the new characters.

A character dictionary trained on a narrow alphabet cannot suddenly represent
every character in new notes. Unknown tokens use the original dictionary's
unknown ID and remain in the training objective. A high unknown count can make
the experiment less useful; it is not silently corrected by fitting a new
dictionary. Unusable text is refused with a reason.

Private status is inherited from either the source model or the new dataset.
Confirm private use for the selected action. Changing the selection requires a
new preparation; an old preview cannot authorise a different model or dataset.

Choose the bounded update count, learning rate and seed, then use **Start new
learning run**. Follow its own saved steps in Runs. Stop and Continue operate on the
child's state. Once admission has committed its separate starting weights, the
child does not need to read the parent's weights again; its selected dataset
and matching ready dictionary still need to remain available for training.

## Check what changed

**Verify before and after** checks the child's starting and later saved
identities. **Compare this input** and **Score the matched validation prefix**
are separate explicit calculations.

Compare child zero against a later child save on the same new validation
targets. Zero contains the original selected weights, so this measures before
and after this adaptation while keeping the new validation identity fixed.
The original parent run may record a different validation split, which the
matched reader correctly refuses to compare as if it were the same test.

Recorded training losses and historical sample text have their own scopes.
An explicit matched calculation is a fresh read of the selected model saves;
it does not update them. A fixed written prompt can also be inspected before
and after. Better next-token loss does not by itself establish factual answers
or useful instruction-following behaviour.

The new validation text is excluded from this child's training updates. The
lab cannot generally prove that the parent never saw it. The preview reports
that earlier training overlap as unknown.

In one disposable CPU acceptance run, the 3,568-parameter parent's arrays
exactly matched child zero, and four updates changed the child's weights while
the parent files remained byte-identical. On eight matched validation targets,
mean loss changed from 2.0831648391 to 2.0862431674 nats per target: a small
increase, not an improvement. These are recorded fixture results, not a promise
about your model or data.

A separate browser fixture produced a lower measured loss. Its
[narrow dark comparison](screenshots/native-fine-tuning-comparison-390-dark.png)
shows the actual targets and both calculations. Different fixtures can improve
or worsen; inspect your own result.

See [training measurements](read-training-measurements.md) for loss boundaries
and [the standalone standard-tools workflow](standard-tools.md) for the existing
local GPT-2 command-line example.

## Use a supported local GPT-2 model

Local GPT-2 fine-tuning stays off until the owner activates it. On 25 December
2026 the lab passed the local checks for source identity
`c1575a7db6735a10539c0a3927f53e6e1209c58bb4fa041703a11fffd1c75dfb`.
The acceptance report (`docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-25-batch-4.md`)
and its independent review (`docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-25-batch-4-independent-review.md`)
explain what was measured on the authored models.
On 26 December 2026 the GPT-2 product's exit wait went from 2 to 5 seconds, which
made the source identity
`95ea89d35591cc7cbeec77aa37ebfa5597446c9c42db0ecefabc0c5fcc103a91`. Its acceptance
run (`docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-26-exit-grace.md`)
passed without the older-copy stage and has not yet had an independent review.
The same evening the lab's shutdown wait for a GPT-2 job went from 3 to 15 seconds,
which made the source identity
`1a91366a77ce7597636b762b16496a9aa1d960ab03f2d0e5d4e6ee824f85642a`. No acceptance
run passed for it. On 29 December 2026 the supervisor, once its child has exited,
reads what is left in the pipe before it calls a reply incomplete, which made the
current source identity
`a618ab06fde66a3cdd1752641f419a23ff8bddc9073ef22376f4e809176f0c93`. No acceptance
run has passed for it yet.
The earlier reports of 25 December, of 22 December and before cover older code. Model execution remains
unavailable without an approval matching the installed execution code, runtime,
policy and guard in the reviewed environment. A GPT-2 copy admitted by the older code
is shown as made by other GPT-2 code and can no longer be opened; **Delete this older
copy** on the fine-tune page (or its row on Storage, under Other saved records) removes
it after the usual preview, and the model can then be admitted again. An isolated acceptance lab is labelled separately and does
not grant approval to your usual lab.

Choose **Supported local pretrained model** in Fine-tune. The original
must already exist in an operator-configured folder: GPT-2 configuration, one
unquantised `model.safetensors` file and its matching fast tokeniser. The initial
recipe accepts bounded development models and the specific standard 124-million
parameter GPT-2 shape. It does not load arbitrary Python, sharded weights, GGUF
files or an Ollama tag. A familiar model name alone does not establish compatibility.

| Action | Reads and calculates | Saved result |
| --- | --- | --- |
| Scan local model | Inventories the permitted local files after any private acknowledgement. | A short-lived inventory; no training readiness claim. |
| Admit this model | Checks the exact bytes, original dictionary, shape and guarded runtime. | A separate lab-owned base copy and its identity. |
| Prepare prose targets | Reads complete documents and encodes them with the original dictionary. | Exact training and held-back targets, exclusions and preparation identity. |
| Start new GPT-2 run | Creates a fresh adapter and optimiser, then performs the chosen updates. | A new child with step zero and each committed update. |
| Compare saved states | Reopens child zero and the chosen saved step on matching inputs. | Measured held-back loss and next-token probabilities for one fixed prompt. |

Use at least two distinct non-empty complete documents. A Hugging Face Hub split
is one complete document, however many rows it holds. Preparation strips
outer whitespace, excludes empty and duplicate documents, then shuffles documents
with split seed 42. It holds back `max(1, floor(document_count / 5))` whole
documents before creating token windows. This is a new split, separate from the
catalogue's passage split. Inspect the actual counts and exclusions in the preview.
A known exact match between a held-back document and available base-training
records is refused. Missing earlier training records mean overlap is unknown.

The dictionary and token IDs stay fixed. Each document ends with the original
end-of-sequence ID. Windows contain at most 64 positions; adjacent windows share
one boundary token so next-token targets are not lost at the boundary. Padding
positions are excluded from the training targets. The displayed input and label
rows show what the next-token objective actually uses.

This recipe uses CPU FP32, four windows per batch and rank-4 LoRA on the GPT-2
attention projection named `c_attn`. The original weights stay frozen. Step zero
has no adapter effect; the fresh AdamW optimiser has not updated anything yet.
Before each update the adapter's gradients are scaled down together if their
combined size (norm) is over 1.0, the same gradient clipping limit as Train's
default. The learning rate is the same for every update, with no warm-up and no
decay. It is a prose-learning experiment, not labelled question-and-answer training.

Choose 1–40 updates, learning rate 0.000001–0.01 and seed 0–2147483647. Defaults
are three updates, 0.005 and 42. The 900-second attempt includes reopening saved
states, and does not guarantee that 40 updates fit every dataset. Resource
refusal or Stop can leave a smaller set of committed saves. Use **Read saved
states** to see the last committed step, rather than treating transient progress
as a saved checkpoint.

If the lab stopped while a save was being written, the child shows **Check the
interrupted save** instead of its saved states. The check only reads. When the
save's file and its record were both written in full and still check, **Finish
saving step N** adds that one step to the saved states; it is refused if anything
changed since the check, and it removes nothing. A save whose record never
completed cannot be finished, and the lab leaves it as it is.

For a stopped, failed or interrupted child with a verified saved state below its
original goal, **Continue towards N updates** restores its latest
committed adapter, optimiser, random state and data position. It keeps the
original goal, dataset and settings. Selecting an earlier save for comparison
does not change where Continue resumes. A new dataset requires a new child.

A comparison measures the same held-back next-token targets in both saves. Its
probability table uses the union of the two states' top eight next-token IDs;
each row compares the same original token. The probability calculation uses
64-bit softmax on the measured 32-bit scores and stores 32-bit probabilities.
Probabilities for other tokens still
exist, so the displayed rows need not sum to one. The fixed prompt is bounded
by the original context and this recipe; an oversized prompt is refused rather
than silently truncated. No reply is generated by this comparison.

The adapter still needs its exact admitted base. Once the child has been
admitted, its saved owned inputs support reopen without rereading the original
folder. Current configured permission and private acknowledgement remain required.
Deleting or replacing the lab-owned base is not a way to select another model.

### Supported environment and limits

The initial product policy is pinned to macOS 15.6.1 on an Apple M2 Max,
using one CPU thread. Its separate model interpreter uses Python 3.13.5,
PyTorch 2.15.0, Transformers 4.57.6, tokenizers 0.22.2, PEFT 0.18.1,
safetensors 0.8.0, NumPy 2.5.5 and psutil 7.2.2. These identify the measured
installation; another Mac, operating system, package version or GPU is not
implicitly approved. The full installed contract is in
[`runtime/gpt2_product/policy.json`](../runtime/gpt2_product/policy.json).

| Check | Initial policy |
| --- | --- |
| Model bundle | At most 512 MiB; each file also has its own limit. |
| Available memory to start or continue | At least 8 GiB when Start or Continue opens the model. |
| Available memory while running | Stop below 4 GiB, checked before every update and save and every 125 ms. |
| Model child memory | 4 GiB sampled resident-memory limit. |
| Free disk before work | At least 6 GiB. |
| Job and temporary files | At most 2 GiB per job and 1 GiB of temporary files. |
| One saved checkpoint | At most 16 MiB. |
| One attempt | At most 900 seconds, including pauses; individual stages have shorter limits. |

Memory is sampled every 125 ms. A sample is an observation, not a guarantee that
an allocation cannot briefly exceed it. Passing admission does not reserve
memory or disk space for later work. The lab rechecks availability and can refuse
or stop an operation while preserving already committed saves.

Each Start or Continue is one attempt. Its first step opens the model, and that
needs 8 GiB of free memory. After that, the attempt carries on while at least 4 GiB
is free, so other apps can use memory while it runs without stopping it.

### When a limit stops a run

The run's page then shows which limit it met, with the real numbers. Every saved
state up to the step it names is kept; nothing from the unfinished update is saved.

| What happened | What the page says (example numbers) |
| --- | --- |
| Too little free memory to open the model | Not started: this needs 8 GiB of free memory and 6.4 GiB is free now. Saved states up to step 3 are kept. Close other apps, then Continue. |
| Free memory fell while it ran | Stopped: free memory fell below 4 GiB. Saved states up to step 21 are kept. Close other apps, then Continue. |
| Free disk space ran low | Stopped: free disk space fell below 4 GiB (3.2 GiB free). Saved states up to step 5 are kept. Free some space, then Continue. |
| The attempt's working files reached their limit | Stopped: this attempt’s working files would take 1.5 GiB, over their 1 GiB limit. Saved states up to step 5 are kept. Continue starts a new attempt with its own working files. |
| The attempt's time ran out | Stopped: this attempt reached its 15-minute time limit. Saved states up to step 12 are kept. Continue starts a new attempt with a new time limit. |
| One step took too long | Stopped: one update took longer than its 90-second limit. Saved states up to step 8 are kept. A busy computer can slow a step. Close other apps, then Continue. |

When the limit is met while Continue is still opening the model, the Continue request
itself is refused, and the same words appear as an error below the Continue button.
If the run had saved nothing yet, the page says "No state has been saved yet." Any
other failure shows "The checked GPT-2 attempt could not finish." with what to check.

### Keep a child's dependencies together

A GPT-2 adapter is not a standalone model file. Back up the lab data together,
including its admitted base copies, prepared inputs, child runs and job records.
The lab stores these under `gpt2-assets`, `gpt2-preparations`, `runs` and
`gpt2-work`. Different children can refer to the same admitted base. Manually
removing or replacing these folders can make their saved evidence unavailable;
it does not switch a child to a different model.

Use the app's run and storage actions. Queued or active runs cannot be deleted
or moved, and unresolved checkpoint publication blocks those actions too. One
admitted copy or one preparation can be deleted on Storage, under Other saved
records: the lab refuses while a GPT-2 job or any training run is using the model
slot, and while a preparation or run made from it is kept. A copy made by an
earlier version of the lab's GPT-2 code can no longer be opened; the fine-tune page
says so and offers its deletion.
Restore an archived child or reconnect its storage before trying to read its
saved weights. Moving a child's checkpoints is not a self-contained model export:
its exact base and recorded inputs are still required.

**Settings → Delete lab data → Preview deletion** is a separate whole-lab action.
Its preview lists the owned GPT-2 copies, prepared inputs and work records.
Deletion requires settled work and confirmed cleanup; an unknown process outcome
must be resolved before reset. This action does not delete the original model
folder outside the lab's data root.

### Read a recorded GPT-2 comparison

In the isolated acceptance lab, an authored 124-million-parameter model completed
40 updates and saved its starting state plus all 40 updates. Its recorded mean
held-back loss changed from 10.9130009309 at step 0 to 5.6635230264 at step 40.
The original files stayed unchanged. These weights started randomly: this checks
the learning and saving machinery, not the quality of a pretrained model or its
ability to answer questions.

The browser example below uses a separate, much smaller authored model with
3,480 parameters and three updates. Its two loss values are close; the screen
shows the actual measurements without presenting them as a general improvement
in writing. The probability rows describe the next token after the fixed prompt,
not a generated answer.

![Actual saved-state comparison in the isolated local GPT-2 lab](screenshots/local-gpt2-comparison-light.png)

[The same comparison on a narrow screen in Dark](screenshots/local-gpt2-comparison-390-dark.png)
keeps long IDs inside the page. Wide numerical tables scroll within their own
labelled boxes. These screenshots show acceptance evidence; production execution
still requires the matching reviewed approval described above.

### Configure an existing local source

This is done once by the person who starts the lab, on the computer it runs on. Create a JSON file owned by the
account running Model lab, without group or other write permission. Use an
absolute path for both this file and the existing model directory. For example,
save the following as `gpt2-sources.json`, replacing the example directory and
recording the actual licence and provenance:

```json
[
  {
    "id": "my-gpt2",
    "label": "My local GPT-2",
    "path": "/absolute/path/to/existing-gpt2",
    "private": true,
    "licence": "Record the model's actual licence",
    "provenance": "Record where these weights and their dictionary came from"
  }
]
```

Set `MODELLAB_GPT2_SOURCES_FILE` to that file's absolute path when starting the
server. This lists a permitted source; it does not download, scan, admit or train
it. The browser receives an opaque source ID, not an unrestricted file picker.
At most 32 sources are accepted, and the configuration is bounded to 64 KiB.
The separate `MODELLAB_GPT2_APPROVAL_FILE` must identify an independently reviewed
execution receipt for the installed environment. Editing the source list cannot
bypass an unavailable runtime or missing approval.

The source list must be a JSON list of at most 32 objects, each with exactly the
keys `id`, `label`, `path` (absolute), `private`, `licence` and `provenance`, in a
file of at most 65,536 bytes that has one name only (no hard link), is owned by the
lab's account and is not writable by group or others.

### Turn local GPT-2 training on

This is for the owner, once an acceptance run and its independent review have
passed for one source identity. For `c1575a7d…` use
`reacceptance-2026-12-25-batch-4.md` and `reacceptance-2026-12-25-batch-4-independent-review.md`
in `docs/superpowers/handoff/2026-12-03-local-gpt2/`. The reports from 6, 7 and 22 December and
`reacceptance-2026-12-25.md` name earlier source identities and cannot be used for
this receipt. The current code is `a618ab06…`, not `c1575a7d…`: no acceptance run
has passed for it yet, nor for `1a91366a…` before it. The report for `95ea89d3…`,
`reacceptance-2026-12-26-exit-grace.md`, needs an independent review before it can
be used, and that code can be installed only from a commit from adfa50c7 up to,
not including, 8ca65b02. `c1575a7d…` can be installed only from a commit before b3460a5d.

1. Unpack the accepted commit into a folder that survives a restart and has no
   symbolic link anywhere in its path (not `/tmp` or `/private/tmp`):
   `git archive <commit> | tar -x -C <installation>`. The lab finds its files from
   its own code, so it must run from this folder.
2. Install the two environments exactly: `uv sync --locked --python 3.13` in
   `<installation>/examples/standard_tools`, then `uv sync --locked` in
   `<installation>/server`.
3. Print the four identity values:
   `cd <installation>/server && .venv/bin/python -c "from modellab.fine_tuning.gpt2_assets import GuardedExecutor; from modellab.fine_tuning.gpt2_runtime import _snapshot; print(_snapshot(GuardedExecutor(), lambda: None)[1])"`.
   The source identity must be the one the acceptance ran against. Use the values
   this command prints, not ones copied from a report or from these notes.
4. Write the approval receipt: JSON with exactly the keys `schema_version` (the
   number 1, not a string), `policy_sha256`, `worker_source_revision`,
   `runtime_revision`, `guard_policy_revision` (the four values above),
   `accepted_shape_classes` (`["development","standard124m"]`), `maximum_start_steps`
   (the number 40), `acceptance_report_sha256` and `independent_review_sha256`. It
   must be at most 16,384 bytes, have no repeated key, have one name only (no hard
   link), be owned by the lab's account, and not be writable by group or others:
   run `chmod 600` on it. The command in step 3 prints different names for the
   same four values; put each under the receipt's name
   (`gpt2_activation.py matches_authority`):

   | The command prints | The receipt's key |
   |---|---|
   | `policy_revision` | `policy_sha256` |
   | `source_revision` | `worker_source_revision` |
   | `runtime_revision` | `runtime_revision` |
   | `guard_revision` | `guard_policy_revision` |

5. Stop the lab that is running (the usual one on port 8321), then start it from the
   installation:
   `MODELLAB_DATA=<data> MODELLAB_GPT2_APPROVAL_FILE=<receipt> MODELLAB_GPT2_SOURCES_FILE=<sources> <installation>/scripts/start.sh`.
   Do not set `MODELLAB_GPT2_ACCEPTANCE`.

What the lab checks, and what it does not: it compares the four identity values and
the model's shape class with the installed files before any model work, and records
the receipt's SHA-256 with each admission. It checks only that the two report digests
are 64 hexadecimal characters; it never opens those reports, so keeping them tied to
the right report and review is up to you. If anything differs, GPT-2 training stays
unavailable and Continue is refused (HTTP 409).

The policy pins macOS 15.6.1 on an Apple M2 Max. Any macOS update, even a minor one,
turns GPT-2 training off until the policy names the new version and the acceptance
has been run again and reviewed for it.

## Repeat the native request in Terminal

First finish the [separate Terminal training lesson](run-a-training-lesson.md).
Keep its practice server running in Terminal 1. In Terminal 2, work from the
Model lab checkout, with `practice` pointing to that server's folder containing
`lesson.json`. The prerequisites are that lesson's installed server environment
and Python 3; this exercise installs nothing.

Save the following as `fine_tune_request.py` in the practice folder (the path
in `$practice`, outside your checkout), so it leaves no stray file in the
checkout. Running it explicitly creates a new dataset and starts a four-update child in the practice
lab. It checks the listener's data folder before creating anything. It uses the
existing lesson's local HTTP client and does not contact your usual lab.

```python
import json
import sys
import time
from pathlib import Path

from lab_lifecycle import LocalLab, require

practice = Path(sys.argv[1]).resolve(strict=True)
port = int(sys.argv[2]) if len(sys.argv) > 2 else 18321
lab = LocalLab(port)
system = lab.request("/api/system")
require(system["network"] is False, "Use the separate local practice lab.")
require(Path(system["data_dir"]).resolve() == practice,
        "The listener does not match the practice folder.")
evidence = json.loads((practice / "lesson.json").read_text())

def wait(path, ready, pending):
    while True:
        value = lab.request(path)
        if value["status"] == ready:
            return value
        require(value["status"] in pending, str(value))
        time.sleep(min(0.1, lab.remaining()))

dataset = lab.request("/api/datasets", {
    "name": "New water notes",
    "sources": [{"type": "text", "title": "Water notes",
                 "text": "Water falls on the leaves. Rain fills the river.\n" * 100}],
}, admission=True)
wait("/api/datasets/" + dataset["id"], "ready", {"building", "pending"})
source = {"step": 24, "format": "checkpoint", "confirm_private": False}
state = lab.request("/api/runs/" + evidence["run_id"] + "/model-state", source)
selection = dict(source, run_id=evidence["run_id"], dataset_id=dataset["id"],
                 expected_revision=state["revision"])
preview = lab.request("/api/fine-tuning/native/preview", selection)
print(json.dumps(preview["split_preview"], indent=2))
require(preview["available"], str(preview["unavailable"]))
child = lab.request("/api/fine-tuning/native/runs", dict(
    selection, preparation_id=preview["preparation_id"],
    steps=4, learning_rate=0.001, seed=42,
), admission=True)
print("New child:", child["id"], flush=True)
child = wait("/api/runs/" + child["id"], "finished", {"queued", "running"})
print("Status:", child["status"], "saved checkpoints:", child["checkpoints"])
```

Run it from that same checkout:

```sh
PYTHONPATH=examples python3 "$practice/fine_tune_request.py" "$practice" 18321
```

If you selected another practice port, pass it instead of `18321`. The output
contains actual split counts and input/target pairs, a new child ID, then
`Status: finished` and saved checkpoints including `0` and `4`. Open that child
in the practice browser to inspect its real result. A refusal prints the
server's reason; a connection failure after Start can leave an admitted run,
so check Runs before repeating that action.
