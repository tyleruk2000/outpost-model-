# Watch saved embedding rows change

**Model microscope → Embedding maps** draws actual token embedding rows from the
saved model. Choose real saved steps, choose a reference step and explicitly
calculate the map. You can then examine those saved frames in two or three
dimensions, select a token and inspect its original numbers.

An **embedding** is a row of numbers that the model looks up for a token ID.
The vocabulary gives the ID its piece of text or bytes. The model's embedding
table gives that ID its current numerical vector. They are different objects.

```mermaid
flowchart LR
  accTitle: The vocabulary names a piece; the model stores its numerical row
  accDescr: The fitted tokeniser turns text into an ID. That ID selects a row in the saved model's token embedding table. The row enters the network. The visualiser separately projects the row to a point for inspection.
  T["Text"] --> V["Frozen tokeniser: choose pieces and IDs"]
  V --> I["One token ID"]
  I --> R["Look up that row in tok_emb.weight"]
  R --> M["Actual vector: input to the network"]
  R --> P["PCA: show a reduced view"]
  P --> D["One point on the map"]
```

## Start before any training

A genuinely saved step 0 contains a model before its first weight update. Its
embedding rows already contain numbers, generally from random initialisation.
It can look up rows and calculate predictions, but training has not adjusted
those numbers to the dataset yet.

During training, prediction errors lead to gradients and optimiser updates.
Some embedding values change as part of that process. The words are not copied
into the table as documents: training changes numerical parameters. Later
saved steps let you compare the rows that actually existed at those moments.

The map shows **token embedding parameters**. It does not show the final
context-dependent representation of a token inside a sentence. Those temporary
activations also depend on nearby input tokens and the network's other weights.

| Object | What fixes its identity? | What can change? |
| --- | --- | --- |
| Vocabulary entry and ID | The run's frozen tokeniser. | They stay fixed during this model's training. |
| Embedding row | That ID selects the same row index. | The row's numerical parameters can be updated. |
| Contextual activation | A particular input position and model calculation. | It can change when the input changes, even without training. |
| Projected point | A saved row and the selected projection reference. | Its coordinates can change as the row changes, or if you deliberately calculate a different reference. |

Older runs can lack a saved step 0. The earliest remaining save is not a
reconstruction of the original random model. Gaps between saves contain no
recorded intermediate rows in this view.

## Why does the map need PCA?

A row may have dozens or hundreds of coordinates. A screen can show two axes,
or a rotatable view of three axes. **Principal component analysis (PCA)** chooses
directions that show variation in the reference table and projects the rows
onto those directions.

Think of it as a measured view of a larger numerical object. Two distant objects
can overlap in a photograph; similarly, two different embedding rows can appear
close after projection. The map reports how much of each frame's variation the
displayed directions retain. That fraction is not model accuracy or a measure
of how much the model understands.

```mermaid
flowchart TD
  accTitle: Keep the same projection directions while comparing saved states
  accDescr: The reference embedding table determines one mean and one set of PCA directions. All selected saved embedding tables are projected through these same directions. The display moves only between actual saved frames.
  R["Chosen reference save: all accepted vocabulary rows"] --> B["Calculate reference mean and PCA directions once"]
  A["Saved step A rows"] --> P["Project using that same mean and directions"]
  C["Saved step B rows"] --> P
  B --> P
  P --> F["Actual frame A and actual frame B"]
  F --> V["Select or play those discrete frames"]
```

Using the same reference prevents a fresh rotation of the axes at every frame
from masquerading as movement of the weights. The 2D view uses the first two
directions of the same 3D calculation. Shared bounds keep the scale comparable.
The map does not invent intermediate coordinates between saved frames.

Some tables have too little variation for three independent directions. Missing
directions contribute zero displayed coordinates. An entirely constant table
has no total variation from which to calculate a retained fraction; that case
is reported explicitly.

<details>
<summary>The coordinate calculation and what its percentage measures</summary>

For the reference matrix, each row is a token and each column is one embedding
coordinate. Compute the column mean and centre the reference rows. PCA finds
orthogonal directions from this centred table. The inspection calculation uses
float64 arithmetic on the saved float32 values.

For a later row `w`, a displayed coordinate is the dot product of
`w - reference_mean` with one reference direction. The reference stays fixed
across the accepted saved cohort. Choosing a different reference intentionally
defines a different map, so do not compare coordinates across separately fitted
maps as if their axes were identical.

The displayed fraction compares squared deviations around each frame's own
mean with the part captured by the reference directions. A frame translating
as a whole can therefore move on the map without that translation being counted
as within-frame spread. The raw coordinates and original vectors remain
inspectable separately.

</details>

## Explore one point

Select a token by its text or ID. Check its exact piece, including raw bytes for
an incomplete UTF-8 fragment. Inspect the vector in two saved frames and the
neighbours measured using **cosine similarity in the original dimensions**.
The neighbour calculation does not use distances in the drawn map.

Cosine compares the direction of two vectors. Values near 1 mean similar
directions, values near 0 mean roughly perpendicular directions, and values
near -1 mean opposite directions. It is undefined for a zero-length vector.
These numerical relations are not guarantees of synonymy, truth or usefulness.

Characters and byte fragments need not form whole-word concept clusters. A
small practice model may not develop the relationships you expected. That is
a result worth investigating, not a reason to substitute an invented animal
cluster. Try changing the training data and measuring another real run.

For readability, the graph may draw a limited subset of points. The scope label
distinguishes that drawn subset from the complete accepted vocabulary used to
fit the projection. Search, selected groups and the numerical views help you
inspect entries that are not among the default drawn points.

## Reproduce the calculation from a terminal

Complete the [two-Terminal training lesson](run-a-training-lesson.md) first and
leave its separate practice server running in Terminal 1. It creates real saves
at 0, 12 and 24. Run the following **Python client in Terminal 2**, from the
checkout folder. The local lab reads verified saved weights on the CPU and runs
the projection calculation separately. This client requests that work; it does
not implement a second model or train anything.

The script writes `saved-embedding-map.json` and `saved-embedding-token.json`
inside the practice folder, replacing earlier files with those names. These
contain actual numerical evidence from the private practice model.

```sh
python3 - "$practice" <<'PY'
import http.client
import json
import math
import sys
import time
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
evidence = json.loads((practice / "lesson.json").read_text())
run_id = evidence["run_id"]

def request(path, body=None, expected=200):
    connection = http.client.HTTPConnection("127.0.0.1", 18321, timeout=60)
    try:
        connection.request(
            "GET" if body is None else "POST", path,
            body=None if body is None else json.dumps(body),
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        response = connection.getresponse()
        raw = response.read(9 * 1024 * 1024 + 1)
        if len(raw) > 9 * 1024 * 1024:
            raise RuntimeError("Unexpected response size")
        value = json.loads(raw)
        if response.status != expected:
            raise RuntimeError((response.status, value))
        return value
    finally:
        connection.close()

system = request("/api/system")
if system["network"] is not False or Path(system["data_dir"]).resolve() != practice:
    raise RuntimeError("Use the separate local practice lab and its data folder")
sources = []
for step in (0, 12, 24):
    state = request(f"/api/runs/{run_id}/model-state", {
        "step": step, "confirm_private": True,
    })
    sources.append({
        "run_id": run_id, "step": step,
        "expected_revision": state["revision"], "confirm_private": True,
    })
started = request("/api/model-projections/start", {
    "sources": sources, "reference_step": 0,
}, 202)
claim = {"ticket": started["ticket"], "confirm_private": True}
try:
    deadline = time.monotonic() + 90
    receipt = None
    while time.monotonic() < deadline:
        status = request("/api/model-projections/status", claim)
        if status["phase"] == "ready":
            receipt = status["receipt"]
            break
        if status["phase"] in {"failed", "cancelled"}:
            raise RuntimeError(status)
        time.sleep(0.1)
    if receipt is None:
        raise TimeoutError("The practice projection did not finish")
    print("Embedding table shape:", receipt["shape"])
    print("Fixed reference step:", receipt["reference"]["step"])
    print("Available real frames:", [f["source"]["step"] for f in receipt["frames"]])
    for frame in receipt["frames"]:
        print(frame["source"]["step"], "3D spread fraction:", frame["spread_3d"]["fraction"])
    token_id = next(p["id"] for p in receipt["pieces"] if p["kind"] == "piece")
    token = request("/api/model-projections/token", {
        **claim, "token_id": token_id, "steps": [0, 24],
    })
    print("Selected token:", receipt["pieces"][token_id])
    for frame in token["frames"]:
        print(frame["source"]["step"], "first four original coordinates:", frame["row"][:4])
        print("Full-space neighbours:", frame["neighbours"])
    before, after = (frame["row"] for frame in token["frames"])
    displacement = math.sqrt(sum((b - a) ** 2 for a, b in zip(before, after, strict=True)))
    print("Original-space row displacement:", displacement)
    exported = request("/api/model-projections/export", claim)
    assert exported == receipt
    (practice / "saved-embedding-map.json").write_text(json.dumps(exported, indent=2) + "\n")
    (practice / "saved-embedding-token.json").write_text(json.dumps(token, indent=2) + "\n")
finally:
    try:
        request("/api/model-projections/cancel", {"ticket": started["ticket"]})
    except Exception:
        pass
PY
```

The displacement calculation uses the selected token's complete original row.
It measures the change between those two saved states, not one optimiser update
or a score for improvement. To observe one actual update, use the
[captured training debugger](inspect-training-update.md).

### Calculate the point yourself, with the lab stopped

Stop the separate practice server in Terminal 1. This second programme reads
only the two exported JSON files. It runs in your terminal, without a browser,
server, model runtime or extra Python package. The saved reference directions
and the original embedding row are enough to reproduce that token's coordinates.

```sh
python3 - "$practice" <<'PY'
import json
import math
import sys
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
mapping = json.loads((practice / "saved-embedding-map.json").read_text())
token = json.loads((practice / "saved-embedding-token.json").read_text())
token_id = token["token_id"]
mean = mapping["basis"]["mean"]
axes = mapping["basis"]["axes"]
for observation in token["frames"]:
    step = observation["source"]["step"]
    saved_frame = next(f for f in mapping["frames"] if f["source"] == observation["source"])
    row = observation["row"]
    centred = [value - centre for value, centre in zip(row, mean, strict=True)]
    coordinates = [
        math.fsum(value * direction for value, direction in zip(centred, axis, strict=True))
        for axis in axes
    ]
    coordinates += [0.0] * (3 - len(coordinates))
    expected = saved_frame["coordinates"][token_id]
    assert all(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
               for a, b in zip(coordinates, expected, strict=True))
    length = math.sqrt(math.fsum(value * value for value in row))
    assert math.isclose(length, observation["norm"], rel_tol=1e-10, abs_tol=1e-10)
    print("Step", step, "recalculated XYZ:", coordinates)
    print("Original vector length:", length)
print("Both original rows reproduce their saved map coordinates.")
PY
```

These are ordinary array operations. In a separate training project, you would
obtain the embedding matrix from that project's model and fit a projection to
its rows. The layer name and vocabulary mapping depend on the architecture.
Do not assume every model stores a parameter called `tok_emb.weight` or shares
this lab's token IDs. The [standard-tools guide](standard-tools.md) and
[raw model inspection guide](inspect-model-numbers.md) explain those file and
runtime boundaries.

## Evidence, expiry and limits

Maps use bounded CPU observations and a short-lived calculation record. New
frame claims, raw rows and exports require fresh source checks. A changed,
removed or no-longer-authorised save makes that observation unavailable.
Reopening explicitly can calculate a new map from currently verified sources.
No missing state is replaced with the latest available model.

This first view accepts up to four saved states and bounded embedding tables.
The graphical subset, projection and full-dimensional numbers are identified
separately. If the source is too large or lacks a supported native token table,
the app explains that limitation instead of labelling fabricated values as real.

## Find the implementation

- [Fixed-reference PCA and cosine calculations](../server/modellab/inspect/model_projections_math.py).
- [Explicit calculation and evidence routes](../server/modellab/inspect/model_projections_routes.py).
- [How embeddings enter the model](concepts/embeddings.md).
- [Read original weight slices and numerical exports](inspect-model-numbers.md).
