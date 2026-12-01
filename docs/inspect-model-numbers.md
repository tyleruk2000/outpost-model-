# Read the model's actual numbers

A model's parameters are arrays of numbers. Open **Model microscope → Saved tensors**
to choose one array, inspect a small section and compare saved versions. The
colours help locate patterns; the numerical values and coordinates tell you
precisely what was saved.

```mermaid
flowchart LR
  accTitle: A saved array becomes a small inspectable window
  accDescr: Select an exact saved model, choose a named parameter array, read a bounded set of rows and columns, then display those values or export them with their source details.
  C["Saved model: run, step and verified revision"] --> T["Named tensor: shape and data type"]
  T --> W["Selected rows and columns"]
  W --> H["Heatmap and exact numbers"]
  W --> E["JSON, CSV or NumPy export"]
```

## Start with the architecture map

Open **Model microscope → Architecture** to see how the selected saved model
connects its components. This map uses the saved build and its verified array
catalogue. Its layer count, widths, heads and switched-off parts can differ
between models. Selecting a component opens its purpose, input/output sizes,
parameter count and links to the arrays that belong to it.

A **layer** is a group of calculations. A transformer layer contains attention
and, when enabled, a feed-forward branch. **Attention heads** process different
sets of coordinates in parallel within that layer. They are not separate models.
An input sequence passes through the layers in order; the layer layout stays
fixed while training changes the numbers inside its active parameter arrays.

| Figure in the map | What is counted | What it is not |
| --- | --- | --- |
| Values per token | The width of each temporary token representation. | The number of tokens in the input. |
| Unique parameters | Stored adjustable numbers, counting a shared array once. | Words, facts or training examples. |
| Weight data | Bytes occupied by those parameter arrays in their saved data type. | The whole memory required by training or inference. |
| Array shape | The size along each axis, such as vocabulary rows by embedding columns. | A measurement of how useful those values are. |

The output projection can share the input embedding table. Both roles then link
to the same saved array; they do not double its storage. Some deliberate
**Break it** configurations keep a stored array whose operation is skipped.
The map labels that state instead of drawing an active path through it.

Use **Fit map** after zooming or panning, or open **Expand map**. The component
list gives the same relationships without needing to drag a diagram. The
terminal programme below prints the saved build and array catalogue that underlie
these figures. Opening the map does not run a prompt through the model;
input-dependent attention and hidden values are separate observations.

## What the grid means

A **tensor** is an array. A matrix has rows and columns. For example, an embedding
table has one row per token ID and one column per embedding component. A cell is
one actual parameter. Its sign and size affect calculations with other parameters;
a red cell is not a better cell than a blue one.

The inspector identifies both the complete tensor shape and the displayed window.
A window of two rows and four columns contains eight values. **Row-major order**
means reading all four values in its first row, then all four in its second row.
The coordinates locate that window within the complete array.

**Before training:** the embedding and linear arrays already contain starting
values. **During training:** optimiser updates change many of those values.
**At inference:** input-dependent calculations read the saved arrays. Their
parameter count can stay constant while their numerical values change.

A histogram groups values into numerical ranges and counts how many fall in each.
Read the statistics scope: a full-tensor distribution describes more values than
a small visible window. Non-finite cells such as NaN are identified separately.
A distribution describes these numbers; it does not measure answer quality.

## Compare two saves

Choose an earlier and a later saved state. The inspector checks that the compared
model builds and frozen tokenisers are compatible. The same coordinate must refer
to the same parameter role before its difference is meaningful.

The difference is **B minus A**. Positive means that number increased; negative
means it decreased. If A and B are twelve updates apart, this is the net change
across those updates. It does not show each individual adjustment in between.
The difference view has its own labelled scale, because changes can be much smaller
than the weights themselves.

A full checkpoint can also contain AdamW's running gradient averages and counters.
These histories help the optimiser choose later updates. A genuine step 0 may
have no moment arrays yet. A weights-only snapshot omits the optimiser history.
Missing or unverified mapping stays unavailable. See
[the optimiser calculation](concepts/optimiser-and-learning-rate.md).

## Run the requests from a terminal

First complete the [two-Terminal training lesson](run-a-training-lesson.md).
It creates a **separate practice lab**, a `lesson.json` evidence file and actual
saved steps 0, 12 and 24. Keep its server running in Terminal 1.

**Where this code runs:** Terminal 2, from the Model lab checkout folder, on
macOS or Linux. **Application:** Python 3. **Input:** the practice folder you
already saved as `$practice`. **Output:** actual numbers printed in Terminal 2.
The small Python client sends requests; the running lab server reads and inspects
the checkpoint on its CPU. These requests do not perform a training update.

```mermaid
flowchart LR
  accTitle: The terminal client and the server do different work
  accDescr: Python in Terminal Two sends a request to the separate practice server in Terminal One. The server verifies and reads the chosen saved file and sends numerical values back for Python to print.
  A["Terminal 2: Python client"] -->|"HTTP request"| B["Terminal 1: practice lab server"]
  B --> C["Verify and read the saved checkpoint"]
  C -->|"Selected values and their source"| A
```

The commands below use port `18321`, as in the complete lesson. If you deliberately
chose a different practice port, change it in the Python client. The existing
`LocalLab` helper makes direct local HTTP requests with time and response-size
bounds. The script checks the server's data folder before inspecting a model.

Run this complete block in Terminal 2:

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

def source(step):
    state = lab.request(f"/api/runs/{run_id}/model-state", {
        "step": step, "confirm_private": True,
    })
    assert state["run_id"] == run_id and state["step"] == step
    return {
        "run_id": run_id, "step": step,
        "expected_revision": state["revision"], "confirm_private": True,
    }

start = source(0)
later = source(12)
catalogue = lab.request("/api/model-tensors/catalogue", {"primary": start})
print("Saved architecture:", json.dumps(catalogue["manifest"]["architecture"], indent=2))
print("Named parameter arrays:")
for tensor in catalogue["tensors"]:
    print(tensor["name"], "shape", tensor["shape"],
          "values", tensor["elements"], "bytes", tensor["payload_bytes"],
          "shared names", tensor["aliases"])
entry = next(t for t in catalogue["tensors"] if t["name"] == "tok_emb.weight")
print("Tensor:", entry["name"], "Shape:", entry["shape"])

request = {
    "primary": start, "comparison": later,
    "name": "tok_emb.weight", "array": "weight",
    "row": 0, "column": 0, "rows": 2, "columns": 4,
}
result = lab.request("/api/model-tensors/window", request)
for label, values in [
    ("A: saved step 0", result["primary"]["values"]),
    ("B: saved step 12", result["comparison"]["values"]),
    ("B minus A", result["difference"]["values"]),
]:
    print(label)
    print(values[:4])
    print(values[4:])
print("Source A:", result["primary"]["source"])
print("Source B:", result["comparison"]["source"])
PY
```

`confirm_private: True` explicitly acknowledges inspecting the practice run's
private inputs and saved model. The revision binds subsequent requests to the
selected file version. If that file is missing, replaced or unavailable, correct
the selection rather than treating another file as the same observation.

The first row is token ID 0's embedding row. Its meaning depends on the frozen
tokeniser; a row number does not identify a word by itself. Only eight cells are
printed. The complete table has the shape reported by the actual catalogue.
Keep the source identifiers with the numbers if you save your terminal output.

## Open an exported array without the server

In the inspector, choose the window and **NPZ** export. Save that file, then return
to a terminal in the checkout folder. The server environment already includes
NumPy. Replace the filename below with the actual exported file:

```sh
server/.venv/bin/python - /path/to/your-window.npz <<'PY'
import json
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as saved:
    print("Named arrays:", saved.files)
    print("A shape:", saved["a"].shape)
    print("A values:", saved["a"])
    if "b" in saved:
        print("B values:", saved["b"])
        print("B minus A:", saved["delta_b_minus_a"])
    print("Provenance:", json.loads(str(saved["metadata"])))
PY
```

This second programme reads the local export directly. It needs no running lab
server. The export contains the selected window plus its coordinates and source
metadata. Training or running a complete model needs its full weights, model
configuration and matching tokeniser. For a separate PyTorch and Transformers
project, follow [standard tools](standard-tools.md) and its saved-model inspector.

## Find the implementation

- [Tensor calculations](../server/modellab/inspect/checkpoint_tensors.py): shapes,
  windows, values, distributions and statistics.
- [HTTP routes and exports](../server/modellab/inspect/model_tensor_routes.py):
  the requests used above and the JSON, CSV and NPZ output.
- [Parameters and model shape](concepts/parameters.md): why these arrays exist.
- [One training step](concepts/one-training-step.md): how the numbers are updated.
