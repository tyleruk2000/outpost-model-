# Follow a prediction through a saved model

Open **Model microscope → Prompt inspector**. Choose an actual saved step,
enter a short piece of text and calculate a readout. Start with **Next-token prediction**,
then examine **Attention** and **Activations** for that same input.

The question is: **what numbers did this model calculate when it read this
text?** Reading a prompt does not train it. The saved weights stay unchanged.
The inspector uses a temporary CPU copy and displays actual results.

```mermaid
flowchart LR
  accTitle: From text to a possible next piece
  accDescr: The frozen tokeniser chooses IDs. IDs look up rows in the saved model. Layers calculate temporary representations. The output layer scores every vocabulary entry. Softmax converts scores to chances; a separate choice generates a token.
  T["Your text"] --> I["Frozen tokeniser: IDs"]
  I --> E["Embedding lookup: saved numerical rows"]
  E --> L["Layers: calculate temporary representations"]
  L --> S["Output scores: one per vocabulary entry"]
  S --> P["Softmax: turn scores into chances"]
  P --> C["Explicit generation: choose one piece"]
```

## Start with the untrained model

A saved **step 0** contains real initial weights. Most are randomly initialised;
normalisation scales and some biases have their own initial values. The model
can already calculate a prediction because its structure and numbers exist.
Those numbers have not yet been adjusted by training on your examples.

Its chances need not be equal. A random network can favour one piece over
another. Compare the same input with a later save to see the actual change.
An older run with no saved zero cannot reconstruct its original initial state.

The dataset enters training through repeated input-and-answer examples.
Predictions are compared with the real next pieces, producing a loss. Gradients
and the optimiser then change weights. Inference follows the forward route
using the weights that already exist; it does not repeat that learning update.

```mermaid
flowchart TD
  accTitle: Training changes weights; inference uses them
  accDescr: Training compares a prediction with the expected next token, then changes weights. Inference calculates with the selected saved weights and does not run this update.
  D["Training text: inputs and real next pieces"] --> F["Forward calculation"]
  W["Current weights"] --> F
  F --> P["Predictions"]
  P --> L["Compare with answers: loss"]
  L --> G["Backward calculation: gradients"]
  G --> U["Optimiser updates weights"]
  U --> W
  W --> I["Saved weights used for inference"]
  I --> O["Prompt inspector: read-only calculations"]
```

Try [training data and targets](inspect-training-inputs.md) to see where the
answers come from, and the [single-update debugger](inspect-training-update.md)
to inspect one captured weight update.

## What each view answers

| View | What are the numbers? | Why inspect it? | What it cannot establish |
| --- | --- | --- | --- |
| Predictions | One score and normalised chance per vocabulary entry, at the selected input position. | See which piece the model expects next, before choosing it. | A high chance does not make a statement true. |
| Attention | How strongly one selected head mixes each visible position's value into a query position. | See which earlier positions contribute to that mixing operation. | Attention alone does not explain the model's reasoning or prove a cause. |
| Activations | Temporary values calculated from this input and these weights. | Follow how a token's numerical representation changes through layers. | A large activation is not automatically a human-readable concept. |
| Embedding lookup | The saved token row, optional position row and their combined input. | Connect an ID to the actual numbers entering the layers. | The ID number itself is not a meaning or an importance score. |

### Predictions: score, chance and choice are different

A **logit** is a raw output score. It can be positive or negative and is not a
percentage. **Softmax** converts all vocabulary scores together into non-negative
chances that sum to about one. A displayed top list shows only part of that total;
the omitted mass tells you how much chance belongs to entries outside the list.

When comparing two saves, the bars use the same candidate IDs on both sides.
An entry outside one side's top list can still have a nonzero chance there.
The raw view retains the complete numerical arrays.

**Follow the input** inspects chances. It has not generated a reply. Explicit generation
then chooses pieces: greedy chooses a highest-scoring piece; sampling makes a
seeded draw from the adjusted distribution. Temperature and top-k change that
choice distribution, not the stored weights. Inspect the base and adjusted
chances separately.

Each generated piece is appended to the IDs already present. The next forward
calculation reads that sequence. Once it exceeds the model's context window,
the calculation retains its last window and reports which positions were kept.
The model does not read an unlimited conversation at once.

### Attention: read a row before interpreting the picture

Choose a layer and head. A matrix row is the token position doing the reading;
a column is the position being read. Hover or focus a cell to see its exact
weight. The connection diagram draws the same values, with stronger connections
more visible. Its table supplies the numerical alternative.

For a causal model, a position can read itself and earlier positions. It cannot
read future tokens. An experimental model with that mask switched off must be
interpreted differently; the inspector reports the actual setting.

These inference weights are measured with dropout inactive. Training can apply
dropout to the attention calculation, so this view is not a recording of an
arbitrary earlier training iteration. Use the debugger for captured training.

### Activations: follow the same position through the layers

Start at the token embedding. Each active block mixes information from positions
and transforms the resulting vector. The residual stream is the running vector
passed between blocks; where residual connections are enabled, the block adds
its contribution to that running vector.

The selected layer's detailed view exposes normalisation and feed-forward values
where those operations exist. **Before GELU** contains the linear transformation's
output; **after GELU** contains values after the nonlinear function. The output
projection then returns that wider internal vector to the model's main width.
Disabled operations are absent rather than drawn as if they ran.

A heatmap shows sign and magnitude. A histogram groups the inspected values into
ranges. Check the scope: a displayed feature window can be a slice of a larger
array. Exact shape, starting coordinate and raw values identify that slice.

Changing the input can change activations immediately. Changing weights requires
training or another explicit model-editing operation. This is why activations
and parameters are separate views.

## Repeat it from your own terminal

First complete the [two-Terminal training lesson](run-a-training-lesson.md).
Leave its separate practice server running in Terminal 1. The following Python
client runs in **Terminal 2**, from the checkout. It calls the same local API
used by the browser. The server opens saved weights and runs the model on CPU;
the client prints and saves the returned evidence. It does not train anything.

It compares actual steps 0 and 24, reads one attention head and one activation
window, then explicitly generates two greedy pieces. It writes
`saved-prompt-evidence.json` in the practice folder, replacing that file if it
already exists. Private practice text and numerical evidence stay in that folder.

```sh
python3 - "$practice" <<'PY'
import http.client
import json
import sys
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
lesson = json.loads((practice / "lesson.json").read_text())
run_id = lesson["run_id"]

def request(path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", 18321, timeout=60)
    try:
        connection.request("GET" if body is None else "POST", path,
            body=None if body is None else json.dumps(body),
            headers={"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        raw = response.read(3 * 1024 * 1024 + 1)
        if len(raw) > 3 * 1024 * 1024:
            raise RuntimeError("Unexpected response size")
        value = json.loads(raw)
        if response.status != 200:
            raise RuntimeError((response.status, value))
        return value
    finally:
        connection.close()

system = request("/api/system")
if system["network"] is not False or Path(system["data_dir"]).resolve() != practice:
    raise RuntimeError("Use the separate local practice lab and its data folder")
sources = []
for step in (0, 24):
    state = request(f"/api/runs/{run_id}/model-state", {
        "step": step, "confirm_private": True,
    })
    sources.append({"run_id": run_id, "step": step,
        "expected_revision": state["revision"], "confirm_private": True})
body = {"primary": sources[0], "comparison": sources[1],
    "input": {"kind": "text", "text": "The"}, "window_policy": "require_fit"}
prediction = request("/api/model-prompt/observe", {
    **body, "view": {"kind": "prediction"},
})
print("Actual input pieces and IDs:", prediction["input"]["pieces"])
print("Prediction position:", prediction["input"]["position"])
for side in ("primary", "comparison"):
    arm = prediction[side]
    print("Saved step:", arm["source"]["step"])
    for piece in prediction["candidates"]["pieces"]:
        token_id = piece["id"]
        print(repr(piece["text"]), token_id,
              arm["evidence"]["probabilities"][token_id])
# Retain the actual IDs, without decoding them and tokenising again.
body["input"] = {"kind": "ids", "ids": prediction["input"]["ids"],
    "tokeniser_sha256": prediction["primary"]["source"]["tokeniser"]["sha256"]}
attention = request("/api/model-prompt/observe", {
    **body, "view": {"kind": "attention", "layer": 0, "head": 0},
})
activations = request("/api/model-prompt/observe", {
    **body, "view": {"kind": "activations", "layer": 0,
                     "feature_start": 0, "feature_count": 8},
})
position = prediction["input"]["position"]
print("Initial head's selected row:",
      attention["primary"]["evidence"]["weights"][position])
print("Later selected activation sites:",
      activations["comparison"]["evidence"]["sites"])
generation = request("/api/model-prompt/generate", {
    "primary": sources[1], "input": body["input"],
    "window_policy": "require_fit", "settings": {"mode": "greedy", "steps": 2},
})
for decision in generation["steps"]:
    print("Read IDs:", decision["ids"], "then chose:", decision["token"])
result = {"prediction": prediction, "attention": attention,
          "activations": activations, "generation": generation}
(practice / "saved-prompt-evidence.json").write_text(json.dumps(result, indent=2) + "\n")
PY
```

### Recalculate the chances without the server

Stop the separate practice server in Terminal 1. This programme runs in
Terminal 2 and reads only the exported JSON. It uses Python's standard maths
library to reproduce softmax from the raw logits, check the causal attention
mask and verify the recorded greedy choices. It does not load model weights.

```sh
python3 - "$practice" <<'PY'
import json
import math
import sys
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
evidence = json.loads((practice / "saved-prompt-evidence.json").read_text())
for side in ("primary", "comparison"):
    arm = evidence["prediction"][side]
    logits = arm["evidence"]["logits"]
    # Subtracting the largest score avoids unnecessary overflow.
    shifted = [math.exp(score - max(logits)) for score in logits]
    total = math.fsum(shifted)
    calculated = [value / total for value in shifted]
    measured = arm["evidence"]["probabilities"]
    largest_error = max(abs(a - b) for a, b in zip(calculated, measured, strict=True))
    assert largest_error < 1e-6
    assert math.isclose(math.fsum(measured), 1.0, abs_tol=1e-6)
    print("Step", arm["source"]["step"], "softmax maximum difference:", largest_error)
    attention = evidence["attention"][side]
    for query, row in enumerate(attention["evidence"]["weights"]):
        assert math.isclose(math.fsum(row), 1.0, abs_tol=1e-6)
        if attention["source"]["architecture"]["use_causal_mask"]:
            assert all(weight == 0 for weight in row[query + 1:])
for decision in evidence["generation"]["steps"]:
    chosen = decision["token"]["id"]
    scores = decision["logits"]
    assert scores[chosen] == max(scores)
    print("Recorded greedy choice:", chosen, "from", len(scores), "scores")
print("Checked complete chances, causal rows and actual greedy decisions.")
PY
```

Small differences are expected because the model calculation uses float32 and
this script's arithmetic uses Python floats. The tolerance checks that numeric
reconstruction; it is not an accuracy score for the model.

## How this fits a separate real project

In a Python training project, load the saved architecture and its matching
weights, tokenise with the exact matching vocabulary, switch to evaluation mode
and run the forward calculation without recording gradients. Module hooks can
copy selected intermediate values. Remove hooks afterwards and bound what is
retained. Use the actual implementation's attention path rather than assuming
every framework exposes the same arrays.

The lab uses its own small GPT implementation to make the steps readable.
[Standard-tools training](standard-tools.md) explains separate environments using
common model libraries. [Model files and raw weights](inspect-model-numbers.md)
explains how arrays are saved and loaded. Neither a new tokeniser nor a different
model can interpret these IDs or weights interchangeably.

## Limits and source changes

This inspector supports bounded native GPT models, short inputs and a selected
layer/head or feature window. Each explicit generation request is limited to
eight pieces so it can retain full per-piece evidence; this is a microscope
work limit, not a rule that ordinary chat answers must contain eight tokens.
Larger or unsupported sources explain why they cannot be inspected here.

Calculations use CPU evaluation of the selected saved weights. For a save trained
on an accelerator, these are CPU reconstructions; exact accelerator arithmetic
is not promised. Observations require the selected sources to remain readable
and authorised. A removed or changed save requires an explicit new selection;
the app does not silently use another model. Captured numbers describe the
source at their measurement time, not an eternal guarantee about files on disk.

## Find the implementation

- [Native forward capture](../server/modellab/inspect/model_prompt_forward.py).
- [Bounded prompt routes](../server/modellab/inspect/model_prompt_routes.py).
- [The model and its layers](../server/modellab/model/gpt.py).
- [Actual generation and token selection](../server/modellab/model/sampling.py).
