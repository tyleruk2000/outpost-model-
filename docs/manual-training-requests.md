# Choose training settings and send the requests yourself

The [complete Terminal lesson](run-a-training-lesson.md) uses a fixed recipe.
This next exercise opens up the request that the Train screen sends: you will
prepare settings, ask for an estimate, then explicitly request either one run
or a pair with one difference. Use the same separate practice server and its
saved dataset and tokeniser. Your usual lab is not part of this exercise.

```mermaid
flowchart TD
  accTitle: Settings become a request, then a real training run
  accDescr: Combine the explicit model settings with saved practice input IDs. Write a request file. Ask for an estimate without training, then explicitly submit the run request. The lab admits or queues it and the browser shows its actual progress and saved results.
  S["Saved input IDs + explicit settings"] --> F["JSON request file"]
  F --> E["Ask for an estimate: no training"]
  F --> R["Request training: starts or queues work"]
  R --> O["Runs: progress, saved weights and measurements"]
```

## What are you running?

**Application:** Terminal 2, on the same computer as the practice server.
**Working folder:** your Model lab checkout. **Server:** the separate lab on
`127.0.0.1:18321`, still running in Terminal 1. **Inputs:** its `lesson.json`
and saved dataset/tokeniser. If you chose another port, replace `18321` in
every command here. Keep `practice` set to that server's folder.

The small Python programme below writes three request files. It does not train
a model. The subsequent `curl` commands send those files to the server.
`curl` is a command-line HTTP client: it plays the browser's role of sending
a request and printing the response. `--noproxy '*'` makes these requests
directly to the local server. A request file contains JSON data, not executable
Python code.

Beside **Start training**, the browser shows the current shape of one practice
batch. `batch_size` windows each hold `block_size` positions. Each position
gets a row of `n_embd` features and the model produces one score per token in
the saved vocabulary. These are the configured dimensions of the calculation.
The estimates and the recorded Runs measurements describe different things.

## 1. Make the request files

In a text editor, save this Python code as `practice_requests.py` in the
practice folder (the path in `$practice`, outside your checkout), so it leaves no
stray file in the checkout. It reads only the practice evidence you created. It uses a
small CPU model with 24 updates so the exercise finishes quickly.

```python
import json
import sys
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
evidence = json.loads((practice / "lesson.json").read_text())
config = {
    "dataset_id": evidence["dataset_id"],
    "tokeniser_id": evidence["tokeniser_id"],
    "n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 64,
    "dropout": 0.0, "batch_size": 4, "steps": 24,
    "learning_rate": 0.003, "warmup_steps": 4, "weight_decay": 0.1,
    "grad_clip": 1.0, "seed": 0, "sampling": "random",
    "eval_interval": 12, "checkpoint_interval": 12,
    "snapshot_interval": 0, "sample_prompt": "\n", "device": "cpu",
    "measure_phases": False,
    "token_location_id": "local", "checkpoint_location_id": "local",
    "use_position": True, "use_causal_mask": True, "use_residual": True,
    "use_layer_norm": True, "use_mlp": True, "tie_weights": True,
}
requests = {
    "estimate.json": {"config": config},
    "normal-run.json": {"kind": "gpt", "config": config},
    "paired-run.json": {
        "catalogue_id": "no_mlp",
        "dataset_id": evidence["dataset_id"],
        "tokeniser_id": evidence["tokeniser_id"],
        "overrides": {
            "device": "cpu", "steps": 24, "batch_size": 4,
            "warmup_steps": 4, "eval_interval": 12,
            "checkpoint_interval": 12, "snapshot_interval": 0,
        },
    },
}
for name, body in requests.items():
    with (practice / name).open("x", encoding="utf-8") as output:
        json.dump(body, output, indent=2, allow_nan=False)
        output.write("\n")
    print("Wrote", practice / name)
```

Now run the saved file in Terminal 2:

```sh
python3 "$practice/practice_requests.py" "$practice"
python3 -m json.tool "$practice/normal-run.json"
```

It refuses to overwrite an existing request file. If you want to change the
recipe, edit a copy deliberately rather than assuming rerunning the writer
will replace previous choices. The dataset and tokeniser IDs come from your
actual lesson file; the other values are the explicit recipe above.

| Settings | What they control | Where to learn the calculation |
| --- | --- | --- |
| `n_layer`, `n_head`, `n_embd` | Number of blocks, attention heads and vector width. | [Parameters and model shape](concepts/parameters.md). |
| `block_size`, `batch_size` | Tokens in each input window and windows in one batch. | [One training step](concepts/one-training-step.md). |
| `steps`, `learning_rate` | Number of updates and the optimiser's update scale. | [Optimiser and learning rate](concepts/optimiser-and-learning-rate.md). |
| `eval_interval`, `checkpoint_interval` | When to measure held-back text and save a full state. | [Training data versus checks](data-pipeline.md). |
| `seed` | Starting random-state choice. | [Evaluation](real-world/evaluation.md). |

The remaining switches are visible in Train's detailed settings. Keep them
fixed in this exercise. A parameter **count** means the number of learned
adjustable numbers in the model; the JSON above is its configuration, not a
list of those learned numbers.

## 2. Check the server, then ask for an estimate

```sh
curl --noproxy '*' --fail-with-body --max-time 10 http://127.0.0.1:18321/api/system
```

Check that `network` is false and `data_dir` is your practice folder before
sending the next requests. In Terminal 2, run
`[ -n "$practice" ] && (CDPATH= cd -P -- "$practice" > /dev/null && pwd -P)`
and compare the printed path to `data_dir`. This shows the same physical
path the server reports, even if you pasted a path starting with `/var` or
`/tmp` on macOS. If the check prints no path, copy the practice folder from
Terminal 1 and set `practice` again as in the complete lesson. If the paths
differ or `network` is true, stop and find the correct practice server.
These manual `curl` commands leave that check to you.

```sh
curl --noproxy '*' --fail-with-body --max-time 30 -H 'Content-Type: application/json' --data-binary "@$practice/estimate.json" http://127.0.0.1:18321/api/kinds/gpt/estimate
```

The response includes the parameter count, selected device and estimated
storage. This does not train. An estimate is not a measurement of CPU, GPU or
memory use during a completed run. An unavailable field can be `null`.

## 3. Explicitly start one ordinary run

```sh
curl --noproxy '*' --fail-with-body --max-time 30 -H 'Content-Type: application/json' --data-binary "@$practice/normal-run.json" http://127.0.0.1:18321/api/runs
```

This request does start or queue real training. Record the returned `id` and
open `http://127.0.0.1:18321/runs/RUN_ID` in your browser, replacing `RUN_ID`
with that actual ID. A successful admission
response is not a completed run. Watch its actual status and saved checkpoints.
This ordinary recipe saves at updates 12 and 24; the fixed introductory
lesson additionally keeps the initial step 0 for its before/after comparison.

If the command times out or its response is lost, inspect Runs before deciding
whether to send anything again. The server may already have accepted it.
Repeating a POST can create another run.

## 4. Explicitly start a pair with one difference

```mermaid
flowchart LR
  accTitle: A paired experiment fixes the inputs and changes one feature
  accDescr: The same saved dataset and tokeniser feed a baseline with the feed-forward block enabled and a variant with it disabled. Compare their actual recorded results. This short recipe is not the five-hundred-update calibration recorded in the experiments guide.
  I["Same saved dataset and tokeniser"] --> A["Baseline: MLP enabled"]
  I --> B["Variant: MLP disabled"]
  A --> E["Compare actual results"]
  B --> E
```

The MLP is the feed-forward part of a transformer block: it transforms each
position's vector after attention has mixed information between positions.
This pair asks what changes when that part is removed.

```sh
curl --noproxy '*' --fail-with-body --max-time 30 -H 'Content-Type: application/json' --data-binary "@$practice/paired-run.json" http://127.0.0.1:18321/api/experiments
```

Record the returned experiment `id` and its `run_ids`. Open
`http://127.0.0.1:18321/experiments/EXPERIMENT_ID`, replacing `EXPERIMENT_ID`
with that returned experiment ID. The server runs its baseline and variant through the
normal queue. Keep the dataset, tokeniser and common overrides fixed; inspect
each run's saved settings to see the `use_mlp` difference.

These are 24-update runs. The [measured experiments guide](experiments.md)
records a longer calibration with its own settings and seeds. Its historical
numbers are not predictions for this short run. Compare your actual outputs,
including regressions and incomplete runs, before drawing a conclusion.

## 5. Score both saves on the same held-back targets

When both runs have finished, open the Runs list, select the pair and choose
**Compare selected**. Each model reads the written prompt with its own saved
tokeniser. Try “Three red boats” and use **Compare this input** after verifying
both saved sources. A common probability chart appears when the frozen
vocabulary and retained occurrence match.

Choose **Check the same held-back targets** for a different question. Both models
score the actual next tokens in a short prefix of the verified validation split.
At each position they get the same earlier tokens and the same expected next
token. Their ordinary run charts use the evaluation windows measured during
training. A different seed can choose different windows for those charts.

For the terminal equivalent, copy the two run IDs from the paired experiment
above. Replace the two arguments with those actual IDs. Run in Terminal 2 while
the separate practice server remains open.

```sh
python3 - "$practice" RUN_ID_A RUN_ID_B <<'PY'
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "examples"))
from lab_lifecycle import LocalLab

practice = Path(sys.argv[1]).resolve(strict=True)
a, b = sys.argv[2:4]
assert a != b and all(re.fullmatch(r"[0-9a-f]{12}", value) for value in (a, b))
lab = LocalLab(18321)
status = lab.request("/api/system")
assert status["network"] is False
assert Path(status["data_dir"]).resolve() == practice

def verified(run_id):
    selection = {"step": 24, "format": "checkpoint", "confirm_private": True}
    manifest = lab.request(f"/api/runs/{run_id}/model-state", selection)
    assert (manifest["run_id"], manifest["step"], manifest["format"]) == (run_id, 24, "checkpoint")
    return dict(selection, run_id=run_id, expected_revision=manifest["revision"])

receipt = lab.request("/api/model-prompt/score-matched", {
    "primary": verified(a), "comparison": verified(b),
    "history": 4, "targets": 8,
})
print("Common validation evidence", receipt["population"])
for side in ("primary", "comparison"):
    arm = receipt[side]
    print(side, arm["source"], arm["mean_nats_per_target"], "nats per target")
print("First measured target", receipt["examples"][0])
PY
```

The output identifies both revisions, the shared validation text and prepared-ID
fingerprints, and the exact measured targets. A lower mean penalty describes
this named prefix. Questions about answer quality, other passages or passage
retrieval use their own checks. The request uses fixed saved weights and updates
neither run.

## Stop and keep your work

When the runs have settled, stop this practice server with Ctrl-C in Terminal
1. The request files describe what you asked for; the practice lab's saved
runs show what actually happened. Keep both if you want to inspect the result
again. The temporary-folder and cleanup guidance from
[the first lesson](run-a-training-lesson.md#4-failure-repetition-and-stopping)
still applies.
