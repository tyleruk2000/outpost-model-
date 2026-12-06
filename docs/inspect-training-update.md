# Watch one real training update

**Model microscope → Training debugger** shows one update from a supported saved
CPU model. Start with its real initial save to see the first change to its
weights. Choose a later supported save to see another update.

**Capture next update** runs an experiment in a separate process. It reads the
saved model and its next training batch, performs one update on that separate
model, and records the results. It leaves the run's saved weights unchanged.
**Replay** moves through the recording. It does not train again.

```mermaid
flowchart TD
  accTitle: Capture once, then inspect the recorded update
  accDescr: A saved model and verified training batch enter an isolated calculation. It predicts, measures loss, calculates gradients and updates its own weights. The recorded values can be replayed without running another update. The original saved model remains unchanged.
  S["Your saved model at step N"] --> C["Separate CPU model"]
  D["Verified next input and target batch"] --> C
  C --> P["Predict every next piece"]
  P --> L["Measure prediction errors"]
  L --> G["Calculate gradients"]
  G --> U["AdamW changes the separate model's weights"]
  U --> R["Keep the captured values"]
  R --> V["Previous / Next / Replay: inspect those values"]
```

## Read a captured example

Open **Learning path → Follow one example** and choose a saved GPT. The default example is a window of its verified training IDs. Select a numbered occurrence in the passage, guess the following piece and reveal the answer. A repeated piece has the same dictionary ID at each occurrence. Its position identifies which prediction you are following. A byte fragment can have an ID even when it cannot be highlighted as a complete character.

**Learn** follows the question for this occurrence. **Explore** shows where its row travels through the configured blocks. **Inspect** exposes the source identity and recorded values. The lesson player advances the reading position. To obtain measurements, choose **Calculate this prediction** for an evaluation or **Capture one isolated update** for a training experiment on a copy. A chosen window and the next scheduled batch are different experiments.

In **Tiny laboratory**, open a captured update and use **Lesson** to move directly to any of the twenty operations. Select a query, a contributing key and a value feature, then open the weighted-sum calculation. At **Loss**, compare the chance of the actual following piece with its penalty. At **Optimisation**, follow one parameter from its pre-update value through its clipped gradient and AdamW moments to the saved result. A pin keeps the original position and cell while you select a second reading. Clearing or expiring the evidence clears the pin.

The **Model microscope** can also start from a regular save. **Open a verified training example** carries the named run, step and revision into Follow. An explicit prompt observation reports what that save calculated for supplied IDs. A training target requires a verified source window. The three reading modes reuse the open evidence, and the advanced prompt, tensor, metrics and training debugger readers remain available from the microscope.

## What does “learning” change?

Before training, a model already has a shape and numerical weights. Many weights
start as small random numbers; some biases and normalisation values have fixed
starting defaults. It can already perform calculations and produce predictions.
Those predictions have not yet been adjusted using training examples.

The tokeniser is fitted separately. Its vocabulary tells the model which row to
look up for each input ID. During this training update the vocabulary and IDs
stay fixed. The model's trainable numbers can change.

Text does not travel into the model as a stored document. A batch supplies
examples, their next pieces supply the answers, and the prediction errors guide
small numerical changes. Repeating this process can make patterns in the data
more likely in the model's output. The captured update lets you examine the
actual numbers involved rather than infer learning from fluent-looking text.

## Follow the nine stages

| Stage | What to inspect | Why it exists |
| --- | --- | --- |
| Prepare the batch | Input IDs and target IDs, shifted by one position. | The programme needs examples and answers to check. The answers come from the same text. |
| Read the embeddings | The actual vector selected by an input ID, plus its position vector when enabled. | The network operates on arrays of numbers, rather than spelling or token ID magnitude. |
| Run the transformer | Attention and the selected block's input/output values. | The model combines information from the permitted input positions. |
| Score the next token | One score and probability for each vocabulary entry. | The model must express how plausible each possible next piece is. |
| Measure the loss | The target's probability, each position's penalty and the batch average. | A numerical objective lets training compare predictions with the known answers. |
| Backpropagate gradients | Signed gradient values and any clipping. | Gradients describe how small changes to parameters affect this loss. |
| Apply AdamW | Learning rate, running averages, counters and decay. | The optimiser uses gradients and its retained state to choose parameter changes. |
| Compare the weights | Before, after and after-minus-before at matching coordinates. | This is the actual numerical change produced by the captured update. |
| Check the same input | A separate evaluation with the updated weights and identical input/target IDs. | This shows the updated model's predictions without performing another update. |

The selected cell or small rectangle is a window into the calculation. It is not
the entire model. The raw recording states its indices, full shapes and displayed
scope. Some parameters can receive no gradient when the saved configuration
does not use their operation; missing gradients are not fabricated as measured
zero values.

## Understand the loss without starting with the formula

At one input position, the target is the actual next token from the text. Find
the probability assigned to that target. A high probability receives a small
penalty; a very low probability receives a large penalty. Confidently preferring
a different token therefore costs the model more.

Training repeats this check at every position in every batch row, then averages
the penalties. It does not pick a random reply and judge that reply as a whole.
This is why the batch already contains target IDs before the model predicts.

<details>
<summary>The arithmetic, and how to connect it to the recorded values</summary>

For one position with target probability `p`, cross-entropy is `-ln(p)`. `ln` is
the natural logarithm. The result is measured in **nats**. For illustration,
`p = 0.5` gives about `0.693`; `p = 0.01` gives about `4.605`. Those example
numbers are not measurements of your model.

Use the capture's actual target probability to interpret its selected position.
PyTorch calculates cross-entropy directly from logits using a numerically stable
operation. Converting probabilities back to logarithms can differ slightly due
to rounding, or fail when an extremely small float probability rounds to zero.
The captured native per-position loss is the authoritative result.

For `B` batch rows of `T` positions, the mean is the sum of the `B × T`
per-position losses divided by `B × T`. The input/target view shows which known
answer belongs to every position. A lower training loss on this batch does not
establish that held-back text or real questions improved.

</details>

## Gradients, learning rate and the actual update

A gradient is a local sensitivity: how the loss would change if one parameter
changed slightly while considering the current computation. Backpropagation
calculates these sensitivities through the network. Gradient clipping can scale
all gradients together when their combined size exceeds the configured limit.

The learning rate controls the scale of the optimiser's proposed adjustment.
This app uses **AdamW**, which also tracks running averages of gradients and
squared gradients. Its update is not simply “subtract learning rate times the
current gradient”. The captured optimiser values expose those averages, their
bias correction, the scheduled rate and any decay applied to this parameter
group. The formula disclosure and stored float32 value can differ slightly
because real arithmetic rounds.

At step 0, AdamW has not accumulated moment arrays yet. It starts those running
averages from zero when the first gradient arrives. Later full saves retain
them; a weights-only snapshot does not provide all the state for this experiment.

## Training and the last evaluation are different operations

```mermaid
flowchart LR
  accTitle: Training updates weights; evaluation only reads them
  accDescr: Training uses a batch, calculates gradients and changes weights. Evaluation runs the same batch through the updated weights with dropout disabled and does not calculate another update.
  X["Same input and target IDs"] --> T["Training forward: dropout active if configured"]
  T --> U["Backward calculation and one AdamW update"]
  U --> E["Evaluation forward: updated weights, dropout disabled"]
  X --> E
  E --> R["Recorded predictions and loss; no further update"]
```

If dropout is enabled, the training and evaluation predictions differ in two
ways: the weights changed, and evaluation disabled dropout. This minimum capture
does not contain a separate evaluation-before pass. Do not attribute the whole
difference to learning. It also does not guarantee that one update makes every
individual target more likely.

## Run the capture from a terminal

Complete the [two-Terminal training lesson](run-a-training-lesson.md) first.
Keep its separate practice server running in Terminal 1. That lesson creates a
private sample dataset and a small CPU model, with actual saves at 0, 12 and 24.
Its starting save fits this debugger's limits.

Run this in **Terminal 2**, from the checkout folder. `$practice` is the separate
practice folder from that lesson. This Python client sends local HTTP requests.
The lab server verifies the save and batch; its separate Python process performs
the actual native PyTorch update. The client polls until the recording is ready,
then writes it into your practice folder. The saved recording contains the
selected practice input and numerical data.

```sh
python3 - "$practice" <<'PY'
import http.client
import json
import sys
import time
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
evidence = json.loads((practice / "lesson.json").read_text())
run_id = evidence["run_id"]

def request(path, body=None, expected=200):
    connection = http.client.HTTPConnection("127.0.0.1", 18321, timeout=10)
    try:
        connection.request(
            "GET" if body is None else "POST", path,
            body=None if body is None else json.dumps(body),
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        response = connection.getresponse()
        raw = response.read(1024 * 1024 + 1)
        assert len(raw) <= 1024 * 1024, "Unexpected response size"
        value = json.loads(raw)
        assert response.status == expected, (response.status, value)
        return value
    finally:
        connection.close()

system = request("/api/system")
assert system["network"] is False, "Use the separate local practice lab"
assert Path(system["data_dir"]).resolve() == practice, "Wrong practice folder"
state = request(f"/api/runs/{run_id}/model-state", {
    "step": 0, "confirm_private": True,
})
source = {
    "run_id": run_id, "step": 0,
    "expected_revision": state["revision"], "confirm_private": True,
}
probe = {
    "name": "tok_emb.weight", "row": 0, "column": 0, "rows": 1, "columns": 4,
    "batch_row": 0, "position": 0, "layer": 0, "head": 0,
}
ticket = request("/api/model-debugger/start", {"source": source, "probe": probe}, 202)
claim = {"source": source, "token": ticket["token"]}
deadline = time.monotonic() + 60
capture = None
try:
    while time.monotonic() < deadline:
        result = request("/api/model-debugger/status", claim)
        if result["phase"] == "ready":
            capture = result["capture"]
            break
        assert result["phase"] not in {"failed", "cancelled"}, result
        time.sleep(0.35)
    assert capture is not None, "Capture did not finish before the deadline"
finally:
    if capture is None:
        request("/api/model-debugger/cancel", claim)

record = capture["record"]
assert record["source"]["revision"] == state["revision"]
assert record["source"]["step"] == 0 and record["update"] == 1
assert record["probe"] == probe
print("Batch input IDs:", record["prepare"]["batch"]["inputs"][0])
print("Batch target IDs:", record["prepare"]["batch"]["targets"][0])
print("Actual target probability:", record["prediction"]["target_probability"])
print("Native training loss:", record["loss"]["mean_nats"])
print("Gradient before clipping:", record["gradient"]["before"])
print("Learning rate:", record["optimiser"]["learning_rate"])
print("Weights before:", record["weights"]["before"])
print("Weights after:", record["weights"]["after"])
print("Same-input evaluation loss:", record["evaluation"]["mean_nats"])
output = practice / "captured-training-step.json"
output.write_text(json.dumps(capture, indent=2), encoding="utf-8")
print("Recording:", output)
print("Capture checksum:", capture["checksum"])
PY
```

The ready response is consumed once. Keep the returned recording instead of
polling for it again. `confirm_private: True` explicitly permits this practice
run's private evidence; it is not an instruction to accept future source changes.

You can stop Terminal 1 with **Ctrl-C**, then inspect the recording without a
server or model process:

```sh
python3 - "$practice" <<'PY'
import json
import sys
from pathlib import Path

capture = json.loads((Path(sys.argv[1]) / "captured-training-step.json").read_text())
record = capture["record"]
for stage in ["prepare", "embedding", "forward", "prediction", "loss",
              "gradient", "optimiser", "weights", "evaluation"]:
    print("\nStage:", stage)
    print(json.dumps(record[stage], indent=2))
print("Same recorded checksum:", capture["checksum"])
PY
```

This second script only reads JSON. Reading, scrolling or replaying saved values
cannot apply another optimiser update. To build a standalone training programme
instead, use [the standard-tools project](standard-tools.md) and the
[single-step lesson](concepts/one-training-step.md).

## Supported scope and missing evidence

This interactive capture uses small full CPU checkpoints: at most 262,144 unique
float32 parameters, 512 vocabulary entries, four layers and heads, width 128,
four batch rows and context 64. The checkpoint file is limited to 8 MiB. Input
verification also has bounded dataset and token-file limits. The exact run
reader allows up to 4 MiB for saved settings and 256 KiB for saved status, both
when starting and when releasing a completed capture. If either record cannot
be read safely, the debugger reports that problem and withholds the capture.
These limits apply to this inspection experiment. Total process memory also
includes the decoder, training calculation and temporary copies.

A terminal save has no next scheduled update. This experiment uses CPU saves.
New ordinary full CPU saves made after an update carry the position of the
dropout stream when dropout is active. Supported initial and guided full saves
can also provide that state. The capture uses it separately from the saved batch
selection state. Older ordinary saves without CPU dropout state still allow
Continue with a fresh dropout stream. For an exact capture from such a save,
the debugger reports the missing historical state. A step number and seed alone
cannot identify that earlier position.

The separate process still uses CPU time and memory. It isolates the experiment's
weights, optimiser and random state; it does not make the calculation free.
Browser recordings expire and clear when their source selection or access
changes. Terminal exports are files you deliberately keep.

## Find the implementation

- [Capture calculation](../server/modellab/inspect/model_debugger_capture.py)
  calls the native training and evaluation operations and collects their values.
- [Process supervisor](../server/modellab/inspect/model_debugger_process.py)
  starts the separate calculation through the shared
  [bounded child exchange](../server/modellab/child_exchange.py), which bounds
  communication and stops its child.
- [Temporary job service](../server/modellab/inspect/model_debugger_jobs.py)
  manages preparation, cancellation and the consume-once result.
- [HTTP routes](../server/modellab/inspect/model_debugger_routes.py) are used by
  the browser and the first terminal script.
