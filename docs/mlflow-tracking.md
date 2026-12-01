# Compare real training results in MLflow

**Try this:** take two completed practice runs, copy their selected settings
and final losses into local MLflow, then compare them in its browser interface.

**Why:** after several experiments, it is easy to forget which text, settings
and measurements belong together. Experiment tracking keeps that evidence
organised. This exercise uses the open-source MLflow software on your computer.
It needs no Databricks account.

## 1. Separate the model from its experiment record

```mermaid
flowchart TD
  accTitle: Training creates a model; tracking records what happened
  accDescr: Model lab trains two models using the same saved text and tokeniser. One chosen setting differs. The recorder reads the completed runs and copies selected settings and measured losses into a separate local tracking database. The models remain in Model lab.
  D["Same saved text + tokeniser"] --> A["Train A: feed-forward block on"]
  D --> B["Train B: feed-forward block off"]
  A --> R["Completed run summaries"]
  B --> R
  R --> C["Explicitly run record.py"]
  C --> M["MLflow: settings + final losses"]
```

The **feed-forward block** is a part of the model that transforms each
position's values. The [paired training lesson](manual-training-requests.md)
switches it off in one run so you can measure what happens. The run with the
block is the baseline: the reference for the comparison. Neither outcome is
assumed to be better.

| Word in the interface | What it means here | Example |
| --- | --- | --- |
| Parameter in MLflow | A chosen setting recorded for a run | `use_mlp=True`, learning rate |
| Parameter in a model | A learned number changed by training | One saved weight |
| Metric | A measured result | Final validation loss |
| Run | One recorded experiment attempt | Baseline or variant |
| Artifact | A saved output file | This exercise logs no model files |

These two meanings of “parameter” are easy to confuse. Changing a learning-rate
setting changes how the optimiser updates the model's learned parameters.
Recording either result in MLflow does not perform another update.

## 2. Know which program runs where

```mermaid
flowchart LR
  accTitle: Three terminals have three separate jobs
  accDescr: Terminal one runs the disposable Model lab server. Terminal two explicitly reads completed public practice runs and records selected evidence in a local SQLite store. Terminal three starts the local MLflow interface for the browser. No hosted tracking service is used.
  T1["Terminal 1: practice Model lab"] --> T2["Terminal 2: record.py"]
  T2 --> S["Separate tracking folder: SQLite"]
  S --> T3["Terminal 3: serve.py"]
  T3 --> B["Browser on this computer: compare"]
```

**SQLite** stores database records in a local file. Here, the tracking folder
is separate from Model lab's practice data folder. The browser displays the
records; the Python commands perform the recording and start the viewer.

Begin with [Run a training lesson in Terminal](run-a-training-lesson.md).
Keep its practice lab running in Terminal 1 and use the same practice folder
in Terminal 2 at the checkout root.

1. Complete [step 2 of the Terminal lesson](run-a-training-lesson.md#2-terminal-2-run-the-complete-sequence).
   It prepares the built-in sample and its saved tokeniser and writes `lesson.json`.
2. In [step 1 of the manual requests guide](manual-training-requests.md#1-make-the-request-files),
   save and run `practice_requests.py` to turn `lesson.json` into request
   files, including `paired-run.json`.
3. Submit [the paired request in step 4](manual-training-requests.md#4-explicitly-start-a-pair-with-one-difference).
   The estimate and ordinary single-run request in steps 2 and 3 are optional.

Wait for both runs to show **Finished**. Keep the printed practice-folder path
and the two run IDs.

In Terminal 2, start at the Model lab checkout root and install the optional
environment:

```sh
cd examples/data_tools/mlflow
uv sync --locked --python 3.13
```

Setup can download dependencies. It leaves the core lab environment separate.
Read the [complete MLflow exercise](../examples/data_tools/mlflow/README.md)
for the exact recording block: it prompts for your real folder and run IDs,
creates a fresh tracking folder, then runs `record.py`. Keep its printed
**Tracking folder** for Terminal 3. No placeholder run ID needs to be invented.

The recording command checks the selected lab's folder, local mode, completed
runs and recorded public inputs before writing. It compares two reads of the
selected evidence. If the run is missing, unfinished, private or changed,
follow its message; a refusal is not a successful export.

In Terminal 3, start at the checkout root:

```sh
cd examples/data_tools/mlflow
printf 'Paste the Tracking folder from Terminal 2, then press Return: '
IFS= read -r tracking
.venv/bin/python -E -s serve.py --store "$tracking" --port 18500
```

After startup, open [local MLflow](http://127.0.0.1:18500) on that same computer.
If that port is occupied, select another unused port in both the command and
the browser address. The regular MLflow interface can edit or delete its
tracking records. The original Model lab runs remain separate.

## 3. Read the comparison before drawing a conclusion

1. Choose **Model training** in MLflow's sidebar, then **Model lab practice
   runs → Runs**. Select the rows containing your two source run IDs.
2. Choose **Compare**. Find `use_mlp` in the parameters: `True` belongs to the
   baseline and `False` to the variant.
3. Compare `last_train_loss` between the two runs, then compare
   `last_val_loss` between them. Check the values against Model lab.

Under **Parameters**, **Show diff only** makes the changed `use_mlp` setting
easier to find. **Run details** identifies which run belongs to each column.
The tested MLflow version rounds the metric table to three decimal places;
the stored API values keep their precision.

![Two real sample-data runs in local MLflow, with the changed feed-forward setting and their measured final losses](screenshots/mlflow-comparison.png)

This screenshot records one actual pair of 24-update practice runs. The left
column kept the feed-forward block; the right switched it off. Your results
belong to your own inputs and runs.

```mermaid
flowchart TD
  accTitle: A useful comparison needs both controlled inputs and measured results
  accDescr: First check the two runs used the same recorded input and intended single change. Compare the same measured split at the completed update. A lower loss means the actual next pieces received better probabilities on that measurement. It does not establish factual accuracy or general usefulness.
  I["Check: same input, one intended change"] --> S["Select the same measurement"]
  S --> L["Compare final validation loss"]
  L --> P["Lower: better next-piece probabilities on this text"]
  P --> Q["Next: inspect answers and test the intended job"]
```

Loss is a penalty for the probability given to the next piece that actually
appeared. Lower loss means less penalty on the measured text. It is not a
percentage of correct answers. The [loss lesson](concepts/loss-and-gradients.md)
starts with a worked prediction before introducing the formula.

This recorder copies the available **final** training and validation losses,
each at the completed update. It does not create a loss curve from one point.
Missing measurements stay absent. Model lab retains the full run history.
Prompts, source text, source names and paths, model weights and credentials
are excluded from this tracking copy.

MLflow's **Start Time**, **End Time** and **Duration** describe making this
tracking copy. They are not the original training time. Use Model lab's
recorded training measurements when you want to compare training speed.

## 4. Repeat, stop and keep the evidence

Stop Terminal 3 with **Ctrl-C** before recording again. Repeating the same
recording command with identical completed evidence returns the same MLflow
run IDs. It does not create another experiment attempt. Changed, incomplete,
deleted or altered evidence is reported rather than silently replaced.

Keep the tracking folder if you want the comparison later. To discard it,
stop the viewer and remove only that separate folder in your file manager.
Keep the practice lab folder to retain its datasets, tokenisers and models.
Stop Terminal 1 with **Ctrl-C** when you finish using that lab.

## 5. Carry the idea into a larger system

A training program can record settings and metrics during its own run using
MLflow's API. This lesson records completed results so the original lab remains
the source of truth. A team may host tracking centrally and add permissions,
retention and model promotion rules. Those operational choices are separate
from whether a model's measurements are useful.
[MLflow self-hosting](https://mlflow.org/docs/latest/self-hosting/index.html)

Read [where the data-platform tools fit](real-world/data-platforms.md) for
the relationship to managed Databricks services. Read
[record.py](../examples/data_tools/mlflow/record.py) to follow the exact allowed
fields, and [serve.py](../examples/data_tools/mlflow/serve.py) for the local
viewer command. These are complete Python scripts in the optional project;
run them with that project's installed interpreter as the exercise explains.
The supplied viewer exposes local experiment tracking. Its Assistant, AI
gateway, job execution and artifact proxy are disabled; those features are
outside this exercise.
