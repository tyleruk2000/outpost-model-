# Replay actual saved models

The **Saved-step playback** controls in Model microscope move between models
that really exist on disk. **Previous**, **Next** and the slider select an
actual save. **Play** advances through those saved states and **Pause** stops.
The comparison save is an independent reference.

Think of checkpoints as photographs of the model's numbers at different times.
A photograph can show a real change between two moments. It cannot reveal every
moment in between if nobody saved it.

```mermaid
flowchart LR
  accTitle: Training updates are more frequent than saved files
  accDescr: A real initial state is saved at zero. Training can make many updates before the next saved state. Playback shows only those files and does not invent the missing weights.
  A["Saved step 0: initial numbers"] --> G["Updates happen; intermediate weights may not be saved"]
  G --> B["Next actual saved state"]
  B --> H["More training updates"]
  H --> C["Final or latest actual save"]
```

## What does a saved state contain?

| Save | What is kept? | What can you do with it? |
| --- | --- | --- |
| Initial state | Real model numbers before its first update, if the run saved it. | See the actual starting point; it is not an empty file. |
| Snapshot | Weights and the metadata needed to interpret them. | Inspect the model and calculate predictions. |
| Full checkpoint | Weights plus training state such as optimiser and batch-generator state. | Inspect it; continue training when the saved state and required inputs are compatible and available. |
| Final state | A save whose run evidence identifies the completed scheduled endpoint. | Compare the completed run with earlier saved states. |

A full file alone does not guarantee that Continue is currently possible.
Its inputs or storage may be missing. A paused or interrupted save is useful
but is not automatically the scheduled final model. An old run's earliest
remaining positive step is not its initial random model.

## What happens when playback advances?

The workspace verifies the selected file, then the visible view obtains the
numbers it needs. Playback waits for that observation before moving again.
Only the active view is calculated; the app does not load every graph at once.

```mermaid
flowchart TD
  accTitle: One real frame at a time
  accDescr: Explicit Play records the intended saved-file identities. Each visible frame is verified and read before the display waits and advances. Failure stops playback rather than substituting a newer file.
  P["Choose Play"] --> C["Fix the intended saved-file versions"]
  C --> V["Verify the next actual save"]
  V --> R["Read the visible view's values"]
  R --> D["Display this real frame"]
  D --> N["Advance to the next selected save"]
  N --> V
  V --> E["Unavailable or changed source: stop and explain"]
```

Some views need another explicit operation. The training debugger never captures
another update just because playback moved. Token-frequency counting does not
start itself. A blank prompt is not replaced with an invented input.

After you have explicitly followed an input, prompt playback can repeat that
bounded read-only calculation for the visible saved frames. It keeps the same
retained IDs and position; it does not generate more tokens. An incompatible
model, expired input or unavailable source stops that comparison rather than
silently shortening the input or changing its meaning.

Embedding maps keep the projection reference and the actual analysed cohort.
A point moves because a saved row changed under those fixed directions, not
because an animation invented an intermediate embedding. Choosing a save outside
that analysed cohort requires a deliberate new analysis.

## Why the file version matters

A run and step identify a catalogue location. The file at that location can
later be replaced, deleted, moved or superseded by a full checkpoint. The
microscope therefore binds observations to a particular verified version.

Retry means trying to read that selected version again. **Reopen** deliberately
chooses a currently available version. Browser Back should return to the old
selection's identity; it must not quietly adopt whatever file now occupies the
same step. A plain bookmarked URL without retained in-tab identity is a new
selection, not a historical guarantee.

The manual picker lists actual saves without thinning them. A single playback
request is bounded to a cohort of up to 120 saves. When that cohort ends, choose
the next deliberately. New saves produced by a live run can appear as choices
without joining an already running playback sequence.

Saving more often gives finer historical detail but uses more disk. It does not
reduce training memory or move the live weights out of RAM. The
[model-file guide](inspect-model-numbers.md) explains saved arrays, optimiser
state and their memory scopes.

## Read the same saved frames from a terminal

Complete the [two-Terminal practice lesson](run-a-training-lesson.md) and leave
its local practice server running in Terminal 1. Run this Python client in
Terminal 2 from the checkout. It asks for the actual 0/12/24 file inventory,
then reads each model manifest and the first four coordinates of embedding
row 0 through the exact saved-version checks.

The inventory records which files are intended before decoding model tensors.
The subsequent manifest verifies the model and frozen tokeniser. These are two
separate checks. This programme performs inspection only; it does not train,
generate text, delete a save or change a storage policy.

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
        raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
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
inventory = request(f"/api/runs/{run_id}/model-frames", {
    "steps": [0, 12, 24], "confirm_private": True,
})
observations = []
previous = None
for frame in inventory["frames"]:
    step = frame["step"]
    state = request(f"/api/runs/{run_id}/model-state", {
        "step": step, "expected_frame": frame["stamp"], "confirm_private": True,
    })
    assert state["step"] == step and state["format"] == frame["format"]
    exact = {"run_id": run_id, "step": step,
        "expected_revision": state["revision"], "confirm_private": True}
    window = request("/api/model-tensors/window", {
        "primary": exact, "name": "tok_emb.weight", "array": "weight",
        "row": 0, "column": 0, "rows": 1, "columns": 4,
    })
    values = window["primary"]["values"]
    assert window["primary"]["source"]["revision"] == state["revision"]
    print("Step", step, state["format"], "actual file bytes:", state["file_bytes"])
    print("Token ID 0 embedding coordinates 0 to 3:", values)
    if previous is not None:
        print("Unsaved intervening steps:", step - previous - 1)
    observations.append({"manifest": state, "window": window})
    previous = step
(practice / "saved-playback-frames.json").write_text(
    json.dumps({"inventory": inventory, "observations": observations}, indent=2) + "\n")
PY
```

The row is selected by its ID, not by assuming it means a word. Look that ID up
in the run's frozen vocabulary to identify its piece. The programme prints only
four coordinates, and makes no claim that they represent the whole model.

Stop the practice server when finished. The exported JSON is a record of the
observed frames; it cannot reconstruct weights for the missing updates. Use
[the captured training debugger](inspect-training-update.md) to inspect one
actual isolated update in detail, and
[the prediction guide](follow-a-prediction.md) for input-dependent calculations.

## Find the implementation

- [Saved file-version inventory](../server/modellab/inspect/checkpoint_frames.py).
- [Exact saved-state reader](../server/modellab/inspect/checkpoint.py).
- [Snapshots, full saves and actual training](../server/modellab/training/loop.py).
