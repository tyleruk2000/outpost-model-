# Compare two practice runs in local MLflow

**Fixed text and tokeniser → one changed setting → measured loss → saved comparison**

Use the [manual training requests lesson](../../../docs/manual-training-requests.md)
to make two GPT runs on the built-in sample. One keeps the feed-forward block
enabled and the other switches it off. Then copy the completed runs’ selected
settings and measured losses into MLflow and compare the records in your browser.
Model lab keeps the original runs and their saved models. The recorder starts
no training and deploys no model. The exercise uses the open-source MLflow
software on your computer and needs no account.

In MLflow, **parameters** in this exercise are chosen settings such as the
learning rate and the `use_mlp` switch. In the model, **parameters** are the
learned numbers the optimiser changes during training. The settings help you
remember what you tried. Loss tells you how much probability the models gave
to the actual next tokens in the measured text. A lower loss means the
predictions scored better on that measurement. Check actual answers separately
if you want to measure factual correctness.

## 1. Terminal 1 keeps the practice lab running

Start from your Model lab checkout. Use the [Terminal training lesson](../../../docs/run-a-training-lesson.md)
to start the separate practice lab on port `18321` with network mode off.
Keep the absolute **Practice folder** path it prints. Leave Terminal 1 running
while you record. If you chose a different unused port, use it consistently in
the training lesson and the recording command below.

In Terminal 2, at the checkout root, follow these steps with the same
practice folder.

1. Complete [step 2 of the Terminal training lesson](../../../docs/run-a-training-lesson.md#2-terminal-2-run-the-complete-sequence).
   It prepares the built-in sample and its saved tokeniser and writes `lesson.json`.
2. Complete [step 1 of the manual requests guide](../../../docs/manual-training-requests.md#1-make-the-request-files).
   Save and run `practice_requests.py`. It reads `lesson.json` and writes
   `paired-run.json` in the practice folder.
3. Submit [the paired request in step 4](../../../docs/manual-training-requests.md#4-explicitly-start-a-pair-with-one-difference).
   The estimate and ordinary single-run request in steps 2 and 3 are optional.

Open the experiment in the **Model lab** browser and wait until the baseline
and variant both show **Finished**. Take each run ID
from the paired response’s `run_ids` or open the two runs and copy the 12
characters after `/runs/` from their addresses. Write down which ID belongs to
the baseline and which belongs to the variant. This gives you two real runs with
the same input and one deliberate change.

## 2. Terminal 2 installs and runs the recorder

Open Terminal 2 at the checkout root on macOS or Linux. If you used this window
for the paired training request, change from that checkout root into the lesson
directory now.

```sh
cd examples/data_tools/mlflow
uv sync --locked --python 3.13
```

The setup command can download Python and the pinned packages. It creates
`.venv` in this lesson directory. The tested Apple Silicon macOS setup used
Python 3.13.5 and MLflow 3.18.0 and occupied about 514 MiB in `.venv`. MLflow is
licensed under Apache 2.0. [MLflow 3.18.0 release](https://github.com/mlflow/mlflow/releases/tag/v3.18.0) · [MLflow licence](https://github.com/mlflow/mlflow/blob/v3.18.0/LICENSE.txt)

Run the following in the lesson directory. Answer the prompts with the paths or
IDs alone. The command creates a new temporary folder for the tracking database,
separate from the practice lab’s data. Copy the printed **Tracking folder** path
for Terminal 3.

```sh
printf 'Paste the Practice folder from Terminal 1, then press Return: '
IFS= read -r practice
printf 'Paste the baseline run ID, then press Return: '
IFS= read -r baseline
printf 'Paste the variant run ID, then press Return: '
IFS= read -r variant
if tracking_parent="$(mktemp -d "${TMPDIR:-/tmp}/modellab-mlflow.XXXXXX")" &&
   [ -n "$tracking_parent" ] &&
   tracking_parent="$(CDPATH= cd -P -- "$tracking_parent" > /dev/null && pwd -P)" &&
   [ -n "$tracking_parent" ]; then
  tracking="$tracking_parent/MLflow tracking"
  printf 'Tracking folder: %s\n' "$tracking"
  .venv/bin/python -E -s record.py --port 18321 --data-dir "$practice" \
    --store "$tracking" --run "$baseline" --run "$variant"
else
  printf '%s\n' 'Could not make a fresh folder for MLflow.' >&2
  false
fi
```

`record.py` uses the installed environment directly. It makes bounded requests
to the practice lab on the same computer without using a proxy. It checks the data
folder, local mode, completion and recorded public inputs for the named runs. It
uses the lab’s read-only run catalogue to avoid triggering checkpoint recovery.
When two reads agree, it writes to `tracking.sqlite3` in your tracking folder.
SQLite stores the experiment records in a local file. The `artifacts` folder is
reserved for file outputs and is empty after this exercise.

The JSON receipt gives the tracking folder, MLflow experiment ID and, for each
source run, its Model lab ID, MLflow ID, evidence hash, update, parameter count
and metric count. The hash identifies the exact allowed settings and measurements
plus the saved input identity. Each run typically has 19 settings and two
measurements. You can use the Model lab run ID to find the original.

| In MLflow | Where the value comes from |
| --- | --- |
| Model shape | `n_layer`, `n_head`, `n_embd` and `block_size` |
| Training settings | `dropout`, `batch_size`, `steps`, `learning_rate`, `warmup_steps`, `weight_decay`, `grad_clip` and `seed` |
| Architecture switches | `use_position`, `use_causal_mask`, `use_residual`, `use_layer_norm`, `use_mlp` and `tie_weights` |
| Device | The actual device recorded by the lab, when available |
| Measurements | `last_train_loss` and `last_val_loss` at the final update, when measured |
| Tags | Source run ID, evidence hash, dataset fingerprint and tokeniser digest, plus MLflow’s run name |

Each available loss contributes one point at the completed update. A missing
loss stays absent. The recorder requires at least one measured loss. The lab’s
Runs page has the full loss curves and other measurements. Start Time, End
Time and Duration in MLflow describe recording the copy. For the training
duration, use Model lab. This copy contains no prompts, samples, source labels
or paths, source text, model weights or credentials. The commands use local
tracking and disable telemetry.

## 3. Terminal 3 opens the MLflow viewer

Open Terminal 3 at the Model lab checkout root. Use the already installed
environment and the tracking folder from Terminal 2.

```sh
cd examples/data_tools/mlflow
printf 'Paste the Tracking folder from Terminal 2, then press Return: '
IFS= read -r tracking
.venv/bin/python -E -s serve.py --store "$tracking" --port 18500
```

After the server starts, open [MLflow](http://127.0.0.1:18500) in your browser on
the same computer. Use that address, including the numeric host. If port
`18500` is already in use, choose another unused port in the command and
browser. The MLflow viewer can edit or delete records in this tracking store.
Changes here affect only the tracking copy. The lesson turns off MLflow’s
Assistant, gateway, background jobs and artifact proxy. If the Assistant
panel is visible, close it to make room for the comparison.

1. Choose **Model training** in the sidebar, then open **Model lab practice
   runs**. In **Runs**, select the rows called **Model lab** followed by
   your baseline and variant IDs.
2. Choose **Compare**. Under **Parameters**, turn on **Show diff only** to
   see `use_mlp`. Its values are `True` for the baseline and `False` for the
   variant. The **Run details** section identifies the run in each column.
3. Under **Metrics**, compare `last_train_loss` and `last_val_loss`. The
   comparison table rounds the display. Check the final values against the
   two original Model lab runs and use the same split for each comparison.
   The saved values show what happened with your inputs and settings.

## 4. Repeat and clean up

Stop Terminal 3 with **Ctrl-C** to release the tracking folder. With the
practice lab still running, repeat only the recorder command in Terminal 2,
using the variables you already set there.

```sh
.venv/bin/python -E -s record.py --port 18321 --data-dir "$practice" \
  --store "$tracking" --run "$baseline" --run "$variant"
```

Identical completed evidence returns the same MLflow IDs without adding rows.
The recorder refuses to replace changed evidence or an incomplete, deleted or
altered record. If the experiment has been renamed or deleted, restore its
original name and active state to use that folder again. You can reopen the
viewer to inspect the tracking copy. To start with a clean comparison, rerun
the recording block in step 2 so it creates a new tracking folder.

When finished, stop the viewer first. In Terminal 2, use `printf '%s\n'
"$tracking_parent"` to identify the temporary folder that you created for
MLflow and remove that folder using your file manager. It contains the
tracking copy only. Keep the practice lab folder if you want the two original
runs for another lesson. Stop Terminal 1 with **Ctrl-C** when done with Model
lab. Keep `.venv` to rerun the exercise without installation, or remove that
lesson environment separately.
