# Follow a chat model through a small update

Open **Train → Fine-tune a chat model**. This lesson asks whether a small existing
model can learn to answer from a supplied passage. It uses public, authored
examples and the fixed Qwen3-0.6B training bundle. The passage, question and
reference answer are teaching inputs. They are not observations of what the
model knows.

For your own saved lab GPT and new prose, use [Fine-tune a saved model](fine-tune-your-model.md).
Importing your own supported GPT-2 bundle is separate work. An Ollama tag or a GGUF
inference file is not a substitute for the original training bundle.

## What works today, and what does not

Checked on 6 December 2026 by reading the code named in each item.

- **This lesson** (12 updates on the four authored rows, saved steps, held-back
  replies): works once the Qwen3-0.6B training bundle is verified. See below.
- **Checking and saving [your own chat examples](own-qwen-examples.md):** works on
  every computer, on **Train → Fine-tune → Own chat examples for Qwen**.
- **Preparing your own examples with Qwen's real tokeniser:** off by default. It runs
  only in a separate practice lab started with `MODELLAB_QWEN_PREPARATION=1`
  ([how](own-qwen-examples.md#turn-preparation-on)).
- **Training on your own examples:** in the same practice lab and behind the same
  switch as preparation: **Start short training** on the page, once a preparation is
  completed ([what it does and what was measured](own-qwen-examples.md#training-a-small-adapter-on-your-examples)).
  Comparing held-back replies before and after, for your own examples, is not built.
- **Merging a saved adapter into a full copy, and converting both copies to GGUF:**
  commands you run in Terminal, not buttons. The converter is llama.cpp's, at one
  pinned release, kept in `tools/llama.cpp` (an approved download). The export screen
  under a saved step shows each step's results and the exact commands
  ([Export for Ollama](export-for-ollama.md#use-a-tuned-chat-model-in-ollama)).
- **Importing into Ollama:** the **Import into Ollama** button, after a preview. It
  was tested with a fake Ollama and ran for real only in a separate, temporary Ollama,
  where 12 of 12 replies matched the lab's own; nobody has pressed it on a real store
  ([what was checked](export-for-ollama.md#the-separate-ollama-check)).

### Why your own examples have a trainer of their own

This lesson's trainer accepts only its own four training rows. When it prepares its
data it reads those rows from its fixed policy file and refuses any row whose prompt
token IDs differ from the frozen authored ones (`examples/standard_tools/chat_tuning/worker.py`,
command `prepare`; `chat_tuning/prepare.py`), then trains on them in a fixed order of
four. That is deliberate and stays so: the lesson's measured evidence was taken with
exactly these files.

Your examples get a trainer of their own
(`examples/standard_tools/qwen_examples/worker.py`, started by
`server/modellab/fine_tuning/qwen_training.py`). It checks each prepared row's
labels, follows a schedule of 12 updates that uses every training row at least once,
reuses the lesson's recipe and its code unchanged, and saves at steps 0, 1, 4, 8 and
12 in its own checkpoint format. It is started only through the same sandboxed launch
as preparation, which now admits a training role, and the check that no earlier
native job is still running counts these runs (`server/modellab/fine_tuning/qwen_launch.py`,
`qwen_constructor.py`, `tuning/chat_ownership.py`). Those files are locked by the
GPT-2 fine-tune's source lock, so its measured evidence has to be taken again.

![Actual chat lesson setup with no model admitted](screenshots/chat-tuning-setup.png)

This screenshot is the real empty setup state in a disposable lab. It shows
authored text and unavailable measurements, not a trained result.

## Follow the evidence in order

1. **Source passage.** Read the supplied text and its source marker. The lesson
   is about answering from that text, not recalling a fact from memory.
2. **Chat messages.** The system instruction, passage and question become the
   input. The reference answer supplies the desired reply during training.
3. **Answer targets.** Explicit preparation runs the original tokeniser and
   records actual tokens, IDs, message roles and byte sources. Only the answer
   positions are scored. At target position `j`, the prediction from `j − 1`
   is compared with the target ID. Masked input positions still provide context.
4. **Adapter update.** The original base weights remain fixed. Small LoRA
   matrices receive the update. Inspect shows recorded gradient, clipping and
   AdamW operands for a selected coordinate; a single coordinate is not the
   whole model's update.
5. **Saved model.** A saved adapter needs its exact original base. A checkpoint
   also retains the optimiser and continuation state. Its file size is different
   from the memory needed to open and train the model.
6. **Held-back reply.** The evaluator separately opens the original and tuned
   model on the same held-back inputs. Read their actual replies and completion
   states, including wrong or incomplete answers.

**Learn**, **Explore** and **Inspect** retain the selected run, saved step and
case. Changing these selections reads evidence; it does not train or generate.

## Prepare deliberately

Opening the page reads local readiness. **Use a verified local copy** checks the
operator-configured training bundle. **Download the training model** is a separate
explicit action with a byte count, licence and confirmation; progress appears in
**Downloads and tasks**. Neither action substitutes an Ollama model.

The separate optional environment is described in [Standard tools](standard-tools.md#set-up-the-separate-environment).
Having packages installed is only one prerequisite. This guarded recipe also
checks its exact supported runtime, platform, files and source identities. An
unavailable device receives a reason; the lesson does not silently fall back to
another device or relax its resource limits.

**Check training device** performs a small explicit device calculation. It does
not load the model or train it. Its receipt records eligibility to join the queue
in this app session. A fresh check at the actual model opening still verifies
live conditions; an earlier receipt is not a promise that memory remains free.

**Prepare authored examples** records the four training rows with the original
tokeniser. The two validation and four final cases stay held back. **Start
training** appears as soon as preparation has finished, so check the prepared
labels first: **Inspect** shows each row's exact tokens, IDs and labels.

## Read the saved update honestly

The fixed recipe performs 12 updates in FP32, with LoRA rank 8, alpha 16, no
adapter dropout and AdamW learning rate 0.0002. It saves steps 0, 1, 4, 8 and 12.
Step 1 contains the detailed update capture. Later losses describe their own
batches; they are not additional captures of the same coordinate calculation.

**Stop** takes effect at a completed update boundary. If the run stops at a step
the schedule does not save, it saves that step first, with its adapter, AdamW
state and random state, so no completed update is lost. Such a save is listed as
saved at Stop. It is not the recipe's result: the held-back comparison runs only
after all 12 updates, and only the scheduled saves can be exported. If the lab has
to end the run while it saves, or the save fails, nothing partial is kept and the
earlier saves remain. **Continue from latest save** restores the latest verified saved state,
scheduled or saved at Stop, and carries on towards the original goal. Selecting
an earlier step for reading does not change the state that Continue will use.

Stored tensor bytes, checkpoint file bytes, sampled process memory and sampled
accelerator memory have different scopes. A memory sample is not a hard
allocator limit. An unavailable measurement stays unavailable rather than being
filled with an estimate from the file size.

[See the actual saved-step screen](screenshots/chat-tuning-saved.png), including
the recorded operands, target probabilities and held-back replies. This is the
same disposable run as the verified Terminal exercise.

## Read a comparison, including failure

A lower held-back loss means the reference tokens received higher average
probability on those measured targets. It does not prove general understanding,
factual correctness or that a free reply will be right.

Literal checks can recognise a sentence shape or a source marker from the supplied
set. They do not establish that the answer is supported by the passage. Semantic
correctness, citation support and appropriate abstention remain separate judgements.
A reply may pass a formatting check and still name the wrong place.

Comparison evidence can be available while an arm is incomplete. Inspect each
case's operational status, raw reply and reason. An arm can also end early after
its replies were saved, so every case reads complete; the screen then says
**Comparison incomplete** above the cases, with the reason. The measured CPU comparison
completed. On MPS, macOS writes warnings to the child's error output that it has
no permission to save `mpsgraph` files in the folder
`com.apple.MetalPerformanceShadersGraph`. Until 25 December 2026 the lab ended a
child whose error output passed 64 KiB, so the measured MPS base arm lost its last
case. The lab now keeps the first 64 KiB of that output and counts the rest it
reads in the child's receipt (`stderr_discarded_bytes`). Measured twice on the
owner's Mac on 25 December 2026: the lab read 66,516 and 66,529 bytes of the base
arm's error output and 57,764 and 57,756 of the tuned arm's, and every case of both
arms completed both times.

Export to Ollama has a separate verification gate. This lesson's saved adapter
and native comparison do not themselves establish a verified Ollama export. Under a
selected saved step, **Export step n to Ollama** draws the three export steps (merge,
convert, import) with what each produced. It says **Verified for Ollama** only after
the GGUF files passed a reference check through llama.cpp and a separate Ollama gave
the same replies as the lab. On 6 December 2026 that held for step 12 of one real run
([Export for Ollama](export-for-ollama.md#use-a-tuned-chat-model-in-ollama)).

## Repeat the lesson in Terminal

Use the separate practice server described in [Run a training lesson](run-a-training-lesson.md#1-terminal-1-prepare-and-start-the-practice-lab).
Before starting that server, run `export MODELLAB_QWEN3_SOURCE=/path/to/bundle`
in Terminal 1, with the folder containing your exact supported local training
bundle in place of `/path/to/bundle`. `export` passes it to the server the block
starts; without it the server does not see the bundle. The bundle and optional
tools must already be present. This exercise downloads nothing and
refuses unsupported files or environments.

In Terminal 2, work from the Model lab checkout. Set `practice` to the physical
practice-folder path printed by Terminal 1, as
[that lesson's Terminal 2 does](run-a-training-lesson.md#2-terminal-2-run-the-complete-sequence):
run `IFS= read -r practice` and paste the path. Save the following as
`chat_tuning_request.py` in the practice folder (the path in `$practice`, outside
your checkout), so it leaves no stray file in the checkout. It checks the
listener's data folder before admitting a model or starting a run. Running it explicitly
copies the verified bundle into that practice lab, prepares the authored data,
checks CPU eligibility and starts the fixed 12-update lesson.

```python
import sys
import time
from pathlib import Path

from lab_lifecycle import LocalLab, require

practice = Path(sys.argv[1]).resolve(strict=True)
port = int(sys.argv[2]) if len(sys.argv) > 2 else 18321
lab = LocalLab(port)
# A client wait limit, not a change to the server's resource or stage limits.
lab.deadline = time.monotonic() + 1800
system = lab.request("/api/system")
require(system["network"] is False, "Use the separate local practice lab.")
require(Path(system["data_dir"]).resolve() == practice,
        "The listener does not match the practice folder.")
assets = lab.request("/api/chat-tuning/assets/use-local", {}, admission=True)
require(assets["status"] == "ready", str(assets))
revision = assets["asset_revision"]
check = lab.request("/api/chat-tuning/devices/check", {
    "asset_revision": revision, "device": "cpu",
})
print("Device check:", check["observed_device"], check["dtype"],
      "probe result", check["probe_result"], flush=True)
prepared = lab.request("/api/chat-tuning/prepare", {"asset_revision": revision})
print("Preparation:", prepared["preparation_revision"], flush=True)
print("Training row IDs:", [row["id"] for row in prepared["rows"]], flush=True)
run = lab.request("/api/chat-tuning/runs", {
    "preparation_revision": prepared["preparation_revision"], "device": "cpu",
}, admission=True)
print("New run:", run["id"], flush=True)
while True:
    run = lab.request("/api/runs/" + run["id"])
    if run["status"] == "finished":
        break
    require(run["status"] in {"queued", "running"}, str(run))
    time.sleep(min(0.2, lab.remaining()))
evidence = lab.request("/api/chat-tuning/runs/" + run["id"])
print("Saved steps:", evidence["saved_steps"])
print("Comparison:", evidence["comparison_status"], evidence["comparison_reason"])
comparison = lab.request("/api/chat-tuning/runs/" + run["id"] + "/comparison")
print("Saved comparison response:", comparison["status"], comparison["reason"])
if comparison["result"] is not None:
    print("Exact comparison receipt:", comparison["result"]["receipt_revision"])
print("Read this run:", f"http://127.0.0.1:{port}/train/chat-tuning?run={run['id']}")
```

Run it in Terminal 2:

```sh
PYTHONPATH=examples python3 "$practice/chat_tuning_request.py" "$practice" 18321
```

Successful training prints the actual run ID and saved steps `0, 1, 4, 8, 12`.
Read the separately printed comparison status; finished training alone does not
establish that every inference case completed. The browser link opens the same
saved evidence. If a request is refused, read its reason before retrying. A
connection failure after Start may leave an admitted run: inspect Runs in this
practice lab before starting another one.
