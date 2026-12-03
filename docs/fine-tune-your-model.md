# Fine-tune a saved lab model

Fine-tuning starts with weights a model already has and trains them on selected
examples. Here, you choose a saved lab GPT and new text. The lab creates a
separate learning run. The original model, its saved steps and its optimiser
history remain unchanged.

This native recipe practises predicting the next piece of prose. Notes alone
do not teach a model a particular question-and-answer format. Supported local
GPT-2 adaptation and Qwen labelled-reply training have separate recipes; their
browser workflows are still being developed. An Ollama tag or GGUF file is not
a supported training bundle for this flow.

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
weights or generate a reply. Check the input/next-piece pairs, training and
validation token counts, and unknown-piece count.

Use **Preview new text** to make this preparation. Merely opening the page or
changing the selectors does not train the model.

![Actual original-dictionary coverage and next-piece IDs before a new child run](screenshots/native-fine-tuning-preview.png)

This disposable example has 270 unknown IDs among 2,700 training tokens. The
table shows the actual original dictionary's unknown piece instead of silently
adding the new characters.

A character dictionary trained on a narrow alphabet cannot suddenly represent
every character in new notes. Unknown pieces use the original dictionary's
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

## Repeat the native request in Terminal

First finish the [separate Terminal training lesson](run-a-training-lesson.md).
Keep its practice server running in Terminal 1. In Terminal 2, work from the
Model lab checkout, with `practice` pointing to that server's folder containing
`lesson.json`. The prerequisites are that lesson's installed server environment
and Python 3; this exercise installs nothing.

Save the following as `fine_tune_request.py` in the checkout root. Running it
explicitly creates a new dataset and starts a four-update child in the practice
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
PYTHONPATH=examples python3 fine_tune_request.py "$practice" 18321
```

If you selected another practice port, pass it instead of `18321`. The output
contains actual split counts and input/target pairs, a new child ID, then
`Status: finished` and saved checkpoints including `0` and `4`. Open that child
in the practice browser to inspect its real result. A refusal prints the
server's reason; a connection failure after Start can leave an admitted run,
so check Runs before repeating that action.
