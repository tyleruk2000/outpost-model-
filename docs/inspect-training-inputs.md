# Follow text into a training batch

**Model microscope → Training data and targets** opens the examples supplied to
a saved GPT. It answers a question that a weight grid alone cannot answer:
**what does the model practise on, and where does the correct answer come from?**

The model does not receive a document as a new row in its weights. Training
prepares short input sequences, predicts what comes next, checks those predictions
against the real next pieces and changes the weights. First follow the
[visual explanation of input and target rows](concepts/one-training-step.md#where-the-expected-next-piece-comes-from).

```mermaid
flowchart TD
  accTitle: Text and weights take different paths through training
  accDescr: Prepared text is encoded using the fixed tokeniser and divided into input and target rows. Inputs pass through the current weights to make predictions. Targets check those predictions. The resulting loss leads to an update of the weights.
  D["Prepared text"] --> T["Saved tokeniser"]
  T --> I["Numbered pieces in reading order"]
  I --> X["Input row: a short window"]
  I --> Y["Target row: start one piece later"]
  X --> P["Current model: predict the next pieces"]
  Y --> L["Check each prediction against its target"]
  P --> L
  L --> U["Use loss and gradients to update weights"]
  U --> P
```

## Choose the evidence you want to inspect

| View | What its numbers mean | Why the distinction matters |
| --- | --- | --- |
| Prepared-text excerpt | The selected current text is encoded with the saved tokeniser for this demonstration. | A useful readable example is not automatically a batch from the training run. |
| Saved input-stream window | A window from the verified token files associated with the saved run. | These are the actual stored IDs, including boundaries introduced by the original encoding process. |
| Next batch from the save | The batch selected by the saved sampling state for the next scheduled update, when that state is available. | It reproduces a next input; it is not a recording of every earlier batch. Inspecting it does not train the model. |

A short BPE excerpt can be split differently from the same characters inside a
longer original stream. Do not substitute its newly encoded IDs for a verified
saved-stream window. The view labels the input source, saved tokeniser, split,
shown rows and columns, and whether the current text matches the saved evidence.
Original source text is available only when it was retained. Prepared text and
decoded token text are identified separately.

A **training** split supplies practice examples for updates. A **validation**
split supplies held-back examples for measurement. Both can contain shifted
input/target pairs. The difference is what the training programme does with
them: validation does not update the weights.

## Read the same evidence from a terminal

First complete the [two-Terminal training lesson](run-a-training-lesson.md).
It creates a separate practice server, a private sample dataset, a fitted
Character tokeniser, saved steps 0, 12 and 24, and `lesson.json`. Keep that
practice server running in Terminal 1.

Run the following in **Terminal 2**, from the checkout folder. It is a Python
client using the standard library and the lesson's `LocalLab` helper. The client
sends local HTTP requests; the server reads the saved evidence. Neither part
runs an optimiser update. These requests explicitly read and verify the practice
split, so this is work you start by running the script.

```sh
python3 - "$practice" <<'PY'
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "examples"))
from lab_lifecycle import LocalLab

practice = Path(sys.argv[1]).resolve(strict=True)
evidence = json.loads((practice / "lesson.json").read_text())
run_id = evidence["run_id"]
assert re.fullmatch(r"[0-9a-f]{12}", run_id), "Expected a saved run ID"
lab = LocalLab(18321)
system = lab.request("/api/system")
assert system["network"] is False, "Use the separate local practice lab"
assert Path(system["data_dir"]).resolve() == practice, "Wrong practice folder"
state = lab.request(f"/api/runs/{run_id}/model-state", {
    "step": 0, "confirm_private": True,
})
source = {
    "run_id": run_id, "step": 0,
    "expected_revision": state["revision"], "confirm_private": True,
}

def inspect(selection):
    return lab.request("/api/model-targets/read", {
        "source": source, "selection": selection,
    })

excerpt = inspect({
    "mode": "excerpt", "split": "train", "start": 0,
    "count": 24, "width": 8,
})
print("Prepared excerpt:", repr(excerpt["excerpt"]["text"]))
print("Excerpt input IDs:", excerpt["rows"][0]["inputs"])
print("Excerpt target IDs:", excerpt["rows"][0]["targets"])

batch = inspect({"mode": "next_batch", "split": "train", "row": 0, "column": 0})
assert batch["next_batch"]["status"] == "reproduced", batch["next_batch"]
print("Next scheduled update:", batch["next_batch"]["update"])
print("Whole batch shape:", batch["saved_shape"])
print("Shown rectangle:", batch["shown_shape"])
for row in batch["rows"]:
    print("Batch row:", row["batch_row"], "Stream start:", row["stream_start"])
    print("Inputs:", row["inputs"])
    print("Targets:", row["targets"])
    assert row["inputs"][1:] == row["targets"][:-1]
print("Mask enabled:", batch["mask"]["enabled"])
print("Visible pieces per shown position:", batch["mask"]["visible_counts"])
print("Input identity:", json.dumps(batch["dataset"], indent=2))

validation = inspect({
    "mode": "stream_window", "split": "val", "start": 0, "width": 8,
})
print("Validation window inputs:", validation["rows"][0]["inputs"])
print("Validation window targets:", validation["rows"][0]["targets"])
print("Source save:", json.dumps(validation["source"], indent=2))
PY
```

**What to look for:** each target row starts one token later than its input row.
The final target comes from the extra piece after the input window. The same
shift appears in the validation window, even though validation does not train.
A row of IDs is not a row of weights. Each ID selects a token embedding row when
the model processes the batch.

The whole saved batch can be larger than the displayed rectangle. The script
prints both shapes so a small inspection is not mistaken for all the work an
update performs. A causal mask permits a position to use itself and earlier
positions; without it, later input positions become visible too. The returned
mask describes the actual saved setting.

`confirm_private: True` explicitly acknowledges inspecting this practice run's
private data. A changed private dataset can require a separate confirmation;
the script does not automatically grant it. A missing input file, mismatched
stream, unavailable next update or unsupported saved random state is a reason
to stop and inspect the message, rather than silently construct a different
batch. A weights-only snapshot has no saved batch-generator history.

## Connect this to a real training programme

The client above observes the lab's work. In a standalone training programme,
the data loader provides token windows directly to the model. It makes input
and target arrays, then calls a forward calculation and a loss function. An
optimiser update follows during training; it is omitted during validation.

For runnable code in a separate project, see [standard tools](standard-tools.md).
Keep the same distinctions there: source text, a compatible tokeniser, input
and target arrays, learned weights, and the state needed to resume training.
The [single-step explanation](concepts/one-training-step.md) follows the update
itself. The [saved-number inspector](inspect-model-numbers.md) reads the resulting
weights without performing another update.

## Find the implementation

- [Native batch construction](../server/modellab/training/loop.py): `get_batch`
  cuts inputs and one-position-shifted targets from the token stream.
- [Target inspection](../server/modellab/inspect/model_targets.py): selects and
  verifies the evidence, prepares bounded rows and describes causal visibility.
- [HTTP route](../server/modellab/inspect/model_target_routes.py): the request
  used by the terminal client and browser.
