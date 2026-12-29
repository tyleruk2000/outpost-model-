# Read what training actually measured

Open **Model microscope → Training measurements** for a saved model. Choose a
save, then open the charts you want. The selected-save markers tell you where
that model sits on the training history. The chart points remain at the steps
where their measurements were recorded.

Start with three questions: **did next-token predictions improve, what changes
did the optimiser make, and what work did the computer do?** These are different
measurements. A faster run is not necessarily a better model.

```mermaid
flowchart LR
  accTitle: Three things to measure during learning
  accDescr: A training update makes predictions, calculates gradients and changes weights. Prediction quality, optimiser movement and computer resources are separate measurements with different scopes.
  I["Actual input batch and expected next tokens"] --> P["Predict: measure batch loss"]
  P --> G["Backward: measure gradients"]
  G --> U["Optimiser: update weights"]
  U --> M["Optionally measure actual weight movement"]
  U --> E["At evaluation steps: check held-back text"]
  C["Computer activity"] --> R["Separate processor, memory and timing readings"]
```

## What is a measurement attached to?

An **update** is one learning iteration. A **saved step** is a file containing
the model at an update boundary. An **evaluation** is a separate check of
predictions. They do not have to happen at the same frequency.

For an update ending at step 12, the practice-batch loss describes predictions
made before that update changed the weights. An evaluation recorded at 12
checks the weights after that update. Both can be valid numbers labelled 12,
but they answer different questions. The panel states the source.

A saved step without an evaluation does not acquire a made-up loss. The panel
can show the nearest earlier and later evaluation, labelled with their actual
steps. An initial model at step 0 has no training update, gradient or weight
movement yet. It has an evaluation only if one was actually recorded.

For a fine-tuning child, step 0 is before the child's first update and contains
the selected parent's existing weights. It does not mean the weights have never
been trained. See [fine-tuning a saved model](fine-tune-your-model.md).

## Prediction quality: learning from mistakes

Loss measures how much chance the model gave to the expected next token. Giving
the real answer a very small chance costs more than giving it a large chance.
Training tries to reduce the average cost on practice examples.

| Reading | What text was checked? | Did this calculation update the weights? | Why look at it? |
| --- | --- | --- | --- |
| Batch loss | The batch used for one training update. | Its gradients were used by that update. | Follow the actual practice work; individual batches can differ. |
| Sampled training loss | Separate sampled windows from the training split. | No. | Check practice-text predictions with evaluation behaviour. |
| Validation loss | Sampled windows from held-back text. | No. | Check predictions on text excluded from the weight-update batches. |
| Perplexity | Derived from a compatible GPT loss in nats per token. | No additional model operation. | Express that loss on an equivalent-choice scale. |

A training/validation gap can suggest that practice-text improvement is not
carrying over to held-back examples. One noisy reading does not establish
memorisation or overfitting. Inspect repeated measurements, the split, data
leakage and how representative the examples are.

<details>
<summary>Why loss uses logarithms, and what perplexity means</summary>

For one target with chance `p`, the cost is `-ln(p)`. Average that cost across
the relevant token positions. The natural logarithm gives units called **nats**.
Near-certain correct predictions have a cost close to zero; a confident wrong
prediction is expensive.

Perplexity is `exp(mean loss)`. If a model always assigned equal chances to
exactly ten choices and the answer was among them, its perplexity would be ten.
A real model's distribution is usually uneven; perplexity is an equivalent
uncertainty scale, not a count of words that the model considered or an accuracy
percentage. Lower is better only for a meaningful matched evaluation.

Changing the tokeniser changes the units: a character token and a multi-letter
token are not equal amounts of text. Do not rank two differently tokenised
models just by their per-token loss. Encoder contrastive loss is a different
objective and does not receive GPT perplexity here. Invalid or overflowing
calculations remain unavailable.

</details>

## Read saved samples beside the losses

**Compare runs → Samples** shows each run’s stored continuation from the
nearest evaluation, labelled with its actual step. Moving the slider reads
those records; it does not generate new text or update weights. **Open run
details** leads to the run’s sample reader, where recorded generation settings
are shown when available. Older records may not include them.

The compact comparison records contain the sample text and losses, but omit
the generation settings. Do not assume those settings were identical across
all saved runs. Even the same written prompt can become different token IDs
with different tokenisers, or fit different context lengths. These samples do
not isolate the effect of changing weights.

![Saved samples from two actual small runs, with per-run evidence links](screenshots/saved-sample-comparison.png)

This recorded example uses character and word dictionaries with different
context lengths. Both models trained for two updates on disposable Cedar notes.
Their awkward continuations are the actual saved text; the two loss values do
not rank quality across those different tokenisers.

For a matched numerical check, use **Check the same held-back targets** after
verifying compatible saved models. It calculates each selected model’s loss
on the same admitted target IDs. That explicit calculation is separate from
reading historical sample text, and still does not measure factual-answer
quality.

## Learning controls and actual weight movement

**Learning rate** is the recorded update-scale setting. **Gradients** describe
how the loss would change with small parameter changes. Their combined norm
measures their overall size before clipping. If clipping is enabled, a norm
over the recorded threshold triggers scaling before the optimiser uses it.

The layer statistics have a different scope: each parameter's latest gradient
is inspected **after clipping**, when the evaluation record is made. That is
the previous training update's gradient, not a gradient calculated from the
held-back evaluation. Before any backward calculation there may be no gradient
to display. For old rows, a configured clipping limit is labelled as a saved
setting rather than a newly recorded per-update measurement.

A gradient norm is not how far the weights actually moved. AdamW also uses its
running estimates, the learning rate and weight decay. To observe the final
change, enable **Measure weight updates** under **Where it runs** on Train for
a new supported GPT run on the CPU or on Apple's graphics processor (MPS).

```mermaid
flowchart TD
  accTitle: Measure the real update rather than infer it from gradients
  accDescr: Optional measurement copies unique parameter values before the normal optimiser operation, then compares the actual after-values. It records a distance and the time spent measuring. It does not replace the optimiser.
  A["Before: copy each unique parameter once"] --> U["Normal AdamW update"]
  U --> B["After: read the actual changed numbers"]
  A --> D["Subtract matching after and before values"]
  B --> D
  D --> N["Square, sum and square-root: one L2 distance"]
```

The measurement is off by default. On the CPU it needs an extra float32 copy of
the unique parameters plus a reusable 64 KiB arithmetic buffer, and adds them up
in 64-bit numbers (FP64). On MPS the copy stays on the graphics processor, padded
with zeros to whole groups of 1,024 values; the changes are squared and added there
in 32-bit numbers (FP32), one sum per group, and only those sums are copied to the
CPU and added in FP64. Rounding can then make an MPS reading differ from an exact
64-bit calculation of the same weights by at most 0.0031% of its value (worked out
from how FP32 rounds, assuming each operation rounds to nearest, which the lab's
tests check on MPS); a change below about 10⁻¹⁹ in one weight counts as zero, and
one above about 1.8 × 10¹⁹, or large changes whose squares in one group of 1,024 add
up past the largest FP32 number, make the reading unavailable. Training's estimate
includes the arrays, and on MPS an allowance for the blocks PyTorch's MPS memory
allocator reserves around them. Other process memory is separate. It supports
dense float32 GPT parameters on the CPU and on MPS, with a 64 MiB extra-payload
limit; it has not been checked on an NVIDIA graphics processor (CUDA), so a run
there is refused. Unsupported devices or layouts explain the limit; turning this
on does not silently move your training to another device. Each step's row names
the device it was measured on; a row from before MPS was supported was measured
on the CPU. How long the MPS measurement takes, and how much memory it really
adds, have not been measured on a quiet machine yet.

Tied weights share one parameter and are counted once. A real zero change stays
zero. A non-finite optional result is unavailable. The measure includes whatever
change AdamW actually made, including weight decay. The recorded measurement
time covers copying and reduction, and that work also takes time inside the
update interval; on MPS the interval also holds the waits the measurement adds
for the graphics processor to finish its queued work. With **Measure training
phases** on, the measurement has its own phase, so its time is no longer counted
as the optimiser's (intervals recorded before that change still count it there).

### Gradients by layer, live

The layer table records each parameter's gradient only at each evaluation. To see the
gradients layer by layer at every step while a run trains, turn on **Record gradients by
layer** under **Where it runs** on Train. After each update the loop adds, for the
embeddings (with tied weights, the default, the output layer shares the token table, so
its gradient is counted there), each block, the final layer norm, and the output layer
when its weights are untied, the square root of the sum of every gradient number squared
(`layer_gradient_norms` in `server/modellab/training/loop.py`), as the optimiser used
them, after clipping. Clipping scales every gradient by one factor, so the ratios between
layers are unchanged and only the absolute sizes are capped. The run's page draws them
beside the loss.

The run's step time and tokens per second leave this cost out: the loop takes a step's
duration (`step_duration_s`) when the update finishes, before it records the norms.

How much it costs was measured on 5 December 2026 on the owner's Mac (Apple M2 Max,
macOS 15.6, PyTorch 2.15.0, the CPU, six PyTorch threads), with a batch of 32 windows of
random token ids from a vocabulary of 100. Other agents were using the machine at the
same time (load average about 5 to 6), so the times are rough. The command, run from the
`server` folder:

    uv run python ../scripts/measure_layer_gradients.py

`scripts/measure_layer_gradients.py` times whole steps with a wall clock: cutting the
batch, the forward and backward passes, clipping, the AdamW update, the check for
non-finite values and, when on, recording the norms. It trains a fresh model for 10
untimed and 100 timed steps per block, seven repeats, alternating which setting goes
first. Each figure is the median over the seven repeats of each repeat's median step,
with the lowest and highest repeat in brackets. Its temporary data folder is removed
afterwards.

| Model | Parameters | Whole step, off | Whole step, on | Norms alone |
| --- | --- | --- | --- | --- |
| Tiny (2 layers, width 64, context 64) | 110,592 | 13.44 ms (13.22 to 15.10) | 13.67 ms (13.15 to 13.88) | 0.188 ms (0.182 to 0.192) |
| Small (4 layers, width 128, context 128) | 822,528 | 97.04 ms (90.07 to 103.71) | 97.37 ms (91.96 to 101.44) | 1.710 ms (1.354 to 1.756) |

Recording the norms alone took about 1.4 per cent of a Tiny step and 1.8 per cent of a
Small one. The whole-step medians differ by 1.7 and 0.3 per cent, less than the spread
between repeats, so on this machine the cost was too small to separate from the noise. A
graphics processor was not measured: there, reading the norms makes the CPU wait for the
GPU once per step.

An earlier version of this table (12.16 and 12.21 ms for Tiny, 95.85 and 96.19 ms for
Small) was produced without a committed script, and how its steps were timed was not
recorded, so it has been replaced.

A difference between two saved files can span many updates. It is displacement
between those endpoints, not a sum of all movement along the route. A large
movement does not prove that the model improved: compare actual predictions and
held-back checks.

## Work and resources

| Reading | Meaning | A common mistaken interpretation |
| --- | --- | --- |
| Input positions processed | Sum of recorded batch positions for retained updates. | These are not unique characters or documents; windows can repeat. |
| Tokens per second | Batch input positions divided by that update's measured duration. | It does not include every preparation, evaluation or saving delay. |
| Epoch progress | Recorded passes through data when that sampling mode supports it. | Random-window updates do not necessarily make one orderly pass. |
| CPU/GPU activity | A hardware sample taken while the lab runs. | It is not an exact reading for every operation at that step. |
| Process memory | Memory used by the process under the stated measurement. | It is not solely model weights; libraries, buffers and data also use memory. |
| Saved model bytes | File space occupied by a saved artifact. | This is not the RAM needed to run or train it. |

Historical rows without input counts cannot supply an exact total. The panel
labels a retained subtotal and its coverage instead of multiplying an old step
number by today's settings.

The remaining-time estimate covers **remaining update work**. It uses two to
five fresh consecutive update durations observed while this view watches an
active run. It excludes queueing, evaluation and saving. It expires after
15 seconds without a fresh advancing reading and clears on a pause or restart.
No estimate appears when the measurements cannot support one.

On Apple Silicon, CPU and GPU share physical memory. Read each counter's scope;
adding overlapping counters can double-count memory. An absent GPU counter is
unavailable, not zero utilisation. The timing view explains which intervals
were measured and where separate readings overlap.

## Measure a small run from the terminal

Complete the [two-Terminal practice lesson](run-a-training-lesson.md), leaving
its separate local server running in Terminal 1. Run the following client in
Terminal 2 from the checkout. It checks that server's practice folder, submits
one new 12-update CPU run with weight measurement enabled, waits for completion
and writes `saved-training-measurements.json` in the practice folder.

This command **does start real training**. It does not change your usual lab.
If admission fails or its reply is lost, inspect the practice Runs page before
retrying: a repeated start request could create another run.

```sh
python3 - "$practice" <<'PY'
import http.client
import json
import math
import sys
import time
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
lesson = json.loads((practice / "lesson.json").read_text())

def request(path, body=None, expected=(200,)):
    connection = http.client.HTTPConnection("127.0.0.1", 18321, timeout=60)
    try:
        connection.request("GET" if body is None else "POST", path,
            body=None if body is None else json.dumps(body),
            headers={"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        raw = response.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise RuntimeError("Unexpected response size")
        value = json.loads(raw)
        if response.status not in expected:
            raise RuntimeError((response.status, value))
        return value
    finally:
        connection.close()

system = request("/api/system")
if system["network"] is not False or Path(system["data_dir"]).resolve() != practice:
    raise RuntimeError("Use the separate local practice lab and its data folder")
config = {
    "dataset_id": lesson["dataset_id"], "tokeniser_id": lesson["tokeniser_id"],
    "n_layer": 2, "n_head": 2, "n_embd": 64, "block_size": 32,
    "dropout": 0.0, "batch_size": 4, "steps": 12,
    "learning_rate": 0.003, "warmup_steps": 2, "weight_decay": 0.1,
    "grad_clip": 1.0, "seed": 71, "sampling": "random",
    "eval_interval": 6, "checkpoint_interval": 6, "snapshot_interval": 0,
    "sample_prompt": "\n", "device": "cpu", "save_initial": True,
    "measure_weight_updates": True, "measure_phases": False,
    "token_location_id": "local", "checkpoint_location_id": "local",
    "use_position": True, "use_causal_mask": True, "use_residual": True,
    "use_layer_norm": True, "use_mlp": True, "tie_weights": True,
}
estimate = request("/api/kinds/gpt/estimate", {"config": config})
print("Estimate, before starting:", estimate)
started = request("/api/runs", {"kind": "gpt", "config": config}, (200, 201, 202))
run_id = started["id"]
print("Admitted run:", run_id)
deadline = time.monotonic() + 90
while True:
    run = request(f"/api/runs/{run_id}")
    if run["status"] == "finished":
        break
    if run["status"] not in {"queued", "running"}:
        raise RuntimeError((run_id, run["status"]))
    if time.monotonic() > deadline:
        raise TimeoutError(f"Inspect practice run {run_id}; it may still be running")
    time.sleep(0.2)
metrics = request(f"/api/runs/{run_id}/metrics")
steps = metrics["steps"]
assert [row["step"] for row in steps] == list(range(1, 13))
assert all(row["input_tokens"] == 4 * 32 for row in steps)
assert all(math.isfinite(row["weight_update_norm"]) for row in steps)
print("Actual input positions processed:", sum(row["input_tokens"] for row in steps))
for row in steps:
    print(row["step"], "loss:", row["loss"],
          "movement:", row["weight_update_norm"],
          "measurement seconds:", row["weight_update_measure_s"])
for row in metrics["evals"]:
    print("Evaluation", row["step"], "validation loss:", row["val_loss"])
(practice / "saved-training-measurements.json").write_text(
    json.dumps({"run_id": run_id, "config": config, "metrics": metrics}, indent=2) + "\n")
PY
```

### Read the record with the server stopped

Stop the separate practice server. This programme reads the exported record
and calculates equivalent perplexities. It also verifies that the saved speed
matches the recorded input count and duration. These calculations use actual
recorded fields; they do not rerun the model.

```sh
python3 - "$practice" <<'PY'
import json
import math
import sys
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
evidence = json.loads((practice / "saved-training-measurements.json").read_text())
metrics = evidence["metrics"]
for row in metrics["steps"]:
    rate = row["input_tokens"] / row["step_duration_s"]
    assert math.isclose(rate, row["tokens_per_s"], rel_tol=1e-12)
    assert row["weight_update_measure_s"] >= 0
for row in metrics["evals"]:
    for scope in ("train_loss", "val_loss"):
        loss = row[scope]
        value = math.exp(loss) if math.isfinite(loss) and 0 <= loss < 709 else None
        print("Step", row["step"], scope, loss, "perplexity:", value)
print("Verified measured rates from actual input counts and durations.")
PY
```

## Relate this to other training systems

Other training loops also produce step records, evaluation results and resource
samples. Their field names and timing boundaries differ. Ask whether a reported
loss is a batch mean, a token-weighted evaluation or a mean across batches;
whether speed includes synchronisation; and which process/device memory the
counter measures. Preserve the run configuration and dataset/tokeniser identity
with the results so comparisons are reproducible.

The optional [MLflow lesson](mlflow-tracking.md) explains recording experiment
metadata and observations in an external experiment tracker. A tracker stores
and displays what the training code logs; it does not make unrelated metrics
comparable automatically.

## Find the implementation

- [Native training loop and recorded fields](../server/modellab/training/loop.py).
- [Actual optional before/after measurement](../server/modellab/training/weight_updates.py).
- [Training settings and shape estimates](../server/modellab/kinds/gpt_kind.py).
- [Loss and evaluation](concepts/loss-and-gradients.md).
- [Memory and storage](concepts/parameters.md).
