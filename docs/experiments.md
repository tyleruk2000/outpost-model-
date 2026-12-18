# The guided experiments, measured

**Run a small pair yourself:** [the manual request lesson](manual-training-requests.md)
shows the exact JSON and Terminal command for a 24-update pair. It explains
where the request runs, what stays fixed and how to find the two saved runs.
Those short runs produce their own measurements; the longer calibration
results below belong to the recipes described here.

Each guided experiment on the Train screen trains two runs that differ in one thing
and tells the learner what to look for. This page records what actually happened when
every experiment was run, so that what the lab says is what a learner will see. The
wording in `server/modellab/training/experiments.py` (and the "Break it" switches in
`server/modellab/kinds/gpt_kind.py`) was written from these numbers. Where the textbook
effect did not appear at this size, the wording says what did.

## How the numbers were made

`scripts/calibrate_experiments.py` trains each experiment's baseline and variant with
the lab's own training loop (`train_gpt`), with exactly the settings the experiment
gives them: the Tiny preset (two layers, two heads, width 64, a context of 64), 500
steps, batch size 32, learning rate 0.003 with 50 warm-up steps, unless the experiment
changes them. The text is the built-in sample, split as the lab splits it (17,802
characters to train on, 1,977 held back for validation), with a character tokeniser
trained on the training split (57 characters). Each experiment was run with seeds 0, 1
and 2. Tables give the mean over the three seeds and, in brackets, the lowest and
highest. Losses are in nats per token, as the lab shows them.

The numbers came from this machine (each run in the results file records its own):

| | |
|---|---|
| CPU | Intel Xeon Processor @ 2.30GHz (a shared virtual machine) |
| Cores | 4 |
| PyTorch threads | 2 (the lab's default: half the CPUs; `MODELLAB_THREADS` unset) |
| PyTorch | 2.15.0+cpu |
| Python | 3.13 |

The losses are reproducible by seed on a CPU with the same PyTorch and thread count.
The times are from this machine, which was doing other light work at the same time, so
treat them as rough: a Tiny run of 500 steps took about 14 seconds, and the slowest run
(the overfitting experiment's dropout run, 1,500 steps) about a minute.

Some numbers used below, besides the losses:

- **Share of sample words that are real words.** The run's last evaluation writes a
  200-character sample; this is the share of its words (two letters or more) that
  occur somewhere in the training text. A rough measure of whether a sample reads like
  the text.
- **Largest one-step jump.** The most a single step's loss rose above the lowest loss
  before it. Every run has some, since each step's loss is measured on one random batch.
- **Validation loss per character.** The loss per token times the number of tokens per
  character in the validation text, so that runs with different tokenisers compare.
- **The level of 3.0.** A model that guesses each character only from how common it is
  in the training text scores 3.00 on the validation text. Several variants stall here.

An effect is kept only if it held in all three seeds with a margin large enough to
assert on one seed. The slow test `server/tests/test_experiment_effects.py` trains both
runs of every experiment on seed 0 and asserts each entry's check (`measured["check"]`
in the catalogue). It is left out of the default suite; run it with
`cd server && uv run pytest -m slow tests/test_experiment_effects.py`.

Throughout, what was measured is said as measured; an explanation the runs did not
test is marked as such ("the usual explanation is…", "was not tested").

## Running it again

Open [Train → Guided experiments](http://127.0.0.1:8321/train/experiments) to
choose a paired run. After both have saved results, open Compare to check
the declared differences, evaluated losses and samples. The **Break it**
switches on the regular Train form let you set up your own architectural
comparison. Change one factor at a time unless a preset describes other
changes as part of the experiment.

For either route, keep the source, tokeniser and seeds aligned when they
are outside the question you are testing. Read validation loss and sample
text together. A changed tokeniser changes the unit of per-token loss.
The per-character values below come from this calibration procedure.


The raw numbers of every run are in [experiments-results.json](experiments-results.json),
each run with the machine it was trained on. The default suite checks that every number
in the catalogue is the mean, lowest and highest of the runs saved there.

```bash
cd server
uv run python ../scripts/calibrate_experiments.py --out /tmp/experiments.json   # everything, about 25 minutes here
uv run python ../scripts/calibrate_experiments.py --only tiny_context --out /tmp/experiments.json
uv run python ../scripts/calibrate_experiments.py --report                      # print the saved numbers and checks
```

Without `--out` the script updates `docs/experiments-results.json` itself: it replaces
the runs of the experiments it trains (with `--resume`, it keeps any already there) and
leaves every other run as it was. Do that only to recalibrate the catalogue, and then
update the catalogue's numbers to match.

## In short

| Experiment | What the lab promised before | What happened (validation loss: the variant's against the baseline's, unless the row names them) |
|---|---|---|
| No position embeddings | Loss levels off higher | As promised: 2.26 against 1.89 |
| No causal mask | Training loss far lower, samples worse | Both losses near zero (validation too) except at each window's last place; samples are blank lines |
| No residual connections | Loss falls more slowly | Loss stalls at 3.0, as if blind to the input; first layers' gradients vanish |
| No layer norm | Less steady, may break down | Did not break down; learns more slowly (2.23 against 1.78) |
| Attention only (no MLP) | Higher loss, far fewer parameters | As promised: 2.34 against 1.89 |
| No weight tying | Little difference | As promised: 1.90 against 1.89 |
| No warm-up | A bump in the first steps | Both runs jump early; the variant stalls near 3.0 and ends higher (2.38 against 1.78) |
| No gradient clipping | Occasional jumps; clipping seldom acts | Clipping acts on three steps in four; the variant ended higher in two seeds of three |
| Learning rate too high | Jumps about, stays higher, or breaks down | Stalls near 3.0, stays higher (2.44 against 1.89); never broke down |
| Learning rate too low | Smooth, slow, ends higher | As promised: 2.75 against 1.89 |
| One head against four | Close, four a little lower | As promised: 1.90 with four heads against 1.92 with one |
| Wide against deep | (No promise: compare) | Wide wins at 500 steps: 1.79 for the wide baseline against 2.03 for the deep variant |
| A tiny context | Higher loss, samples lose the thread | With equal tokens a step (batch 256 against 32): about the same, slightly lower (1.86 against 1.89) |
| Characters against byte pairs | Compare samples | At its best, byte pairs beat characters per character (byte pairs 1.68 against characters 1.89); then the byte-pair run learns the small sample by heart |
| Overfitting a tiny dataset | Validation turns; dropout turns later | As promised, on the built-in sample itself |

## No position embeddings

`no_position`. How much does the model rely on knowing where each token is?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `use_position = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 2.26 (2.25–2.27) |
| Share of sample words that are real words | 46% (37%–54%) | 9% (3%–14%) |

**What happened.** Validation loss 2.26 for the variant against 1.89 for the baseline in every seed; 9% of the variant's sample words were real words, against 46% for the baseline.

**What the lab tells the learner to look for.** The variant's validation loss levels off early while the baseline's is still falling, and its samples are mostly not words. On the built-in sample: 2.26 for the variant against 1.89 for the baseline after 500 steps, still well below the 3.0 that knowing only how common each letter is would score.

**Why.** Attention weighs earlier tokens by what they are, not where they are, so without position vectors, from the letters alone, attention cannot tell "spot" from "post" when the model chooses what follows the t: the same letters come before it in both. It still has some indirect hints of order, because the causal mask lets each token see only the tokens before it, so a token's place changes what it can see. That is the usual explanation of why it gets as far as it does; this run does not measure the hints themselves.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 1.1 times the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.268.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_position --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## No causal mask

`no_causal_mask`. What happens if every token can see the tokens after it while training?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `use_causal_mask = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Training loss at the end | 1.79 (1.78–1.80) | 0.06 (0.06–0.06) |
| Validation loss at the end | 1.89 (1.89–1.90) | 0.06 (0.06–0.06) |
| Validation loss at the last place of each window | 1.94 (1.90–1.99) | 2.64 (2.57–2.71) |
| Validation loss at every other place | 1.89 (1.88–1.90) | 0.02 (0.02–0.02) |
| Share of sample words that are real words | 46% (37%–54%) | 0% (0%–0%) |

**What happened.** The variant's training loss and validation loss were both 0.06, against the baseline's 1.79 and 1.89, in every seed. At the last place of each window the variant's validation loss was 2.64, worse than the baseline's 1.94 there; at every other place, 0.02. Every sample was 199 new lines and one other character.

**What the lab tells the learner to look for.** Both of the variant's losses, training and validation, fall to almost nothing, most of the way between steps 200 and 300, yet its sample is almost all blank lines. On the built-in sample: a validation loss of 0.06 for the variant against 1.89 for the baseline. About two-thirds of what is left comes from the last place in each window: 2.64 there, against 0.02 everywhere else.

**Why.** Each target is the next token, so a model that can see the next token learns to copy it instead of predicting it. The validation loss is measured the same way, so it can copy there too, except at the last place of each window, where the next token is not in the window. When it writes, the last token it reads never has a next one beside it; in training that happened only at the last place of each window, where it predicted poorly.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is less than 0.2 times the baseline's; and the variant's share of sample words that are real words is more than 0.2 below the baseline's; and the variant's validation loss at the last place of each window is more than 0.3 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 0.061; share of sample words that are real words 0.463 against 0.000; validation loss at the last place of each window 1.994 against 2.712.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_causal_mask --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## No residual connections

`no_residual`. What do the residual connections do for a deeper model?

- **Baseline:** Tiny preset; changes: `n_layer = 6`.
- **Variant:** Tiny preset; changes: `n_layer = 6`, `use_residual = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.92 (1.91–1.93) | 3.00 (3.00–3.00) |
| First block's gradient at step 50 | 0.47465 (0.28876–0.61393) | 0.00000 (0.00000–0.00000) |
| Last block's gradient at step 50 | 0.07606 (0.06962–0.08279) | 0.04911 (0.04510–0.05571) |

**What happened.** Validation loss 3.00 for the variant against 1.92 for the baseline in every seed. At step 50 the first block's gradient was below 0.00001 without the connections, against 0.29 to 0.61 with them, while the last block's was 0.045 to 0.056 (0.070 to 0.083 with them).

**What the lab tells the learner to look for.** The variant's loss falls to about 3.0 in its first 50 steps and stays there: what guessing each letter from how common it is would score, as if it could not see the text at all. The baseline's goes on to 1.92. In the variant's "Weights and gradients" view, the first blocks' gradients are almost zero. Both runs use six layers, because with Tiny's two there is little depth for the connections to help with.

**Why.** Two things go wrong, and this experiment cannot tell how much each matters. Going forwards, each layer replaces the stream instead of adding to it. Each attention layer averages positions together; stacked without the connections, they blur every position towards the same vector, so the output stops depending on the input (this is known as rank collapse; it was not measured here, but a loss of exactly 3.0 is what it would give). Going backwards, the gradient has no direct path to the first layers and shrinks at each layer it passes, so the early layers hardly learn (this was measured).

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.5 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.908 against 2.999.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_residual --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## No layer norm

`no_layer_norm`. Does the model still train steadily without layer norm?

- **Baseline:** Tiny preset; changes: `learning_rate = 0.006`.
- **Variant:** Tiny preset; changes: `learning_rate = 0.006`, `use_layer_norm = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.78 (1.77–1.79) | 2.23 (2.22–2.24) |
| Validation loss at step 50 | 2.53 (2.52–2.53) | 3.00 (3.00–3.01) |
| Largest one-step jump in the loss | 0.61 (0.15–0.86) | 0.81 (0.52–1.28) |

**What happened.** Validation loss 2.23 for the variant against 1.78 for the baseline in every seed, and 3.00 against 2.53 at step 50, in the same order. Both runs had sudden one-step jumps near step 20 (0.52 to 1.28 in the variant; 0.81 and 0.86 in two of the baseline's seeds), so steadiness did not reliably differ.

**What the lab tells the learner to look for.** At this size the variant does not break down, but it learns more slowly: it is still near 3.0 at step 50, when the baseline is at 2.5, and it ends higher. On the built-in sample: 2.23 for the variant against 1.78 for the baseline. Both runs use twice Tiny's learning rate, a harder test; neither broke down in three tries.

**Why.** Layer norm keeps each token's vector at a steady size, so every layer sees inputs of the size it is used to. Without it the sizes drift as the weights change, and each layer must keep adjusting to them; that is the usual explanation of why learning is slower. Why it did not break down was not tested: the warm-up and the gradient clipping, both on in these runs, may be what keeps it in hand.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.2 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.789 against 2.222.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_layer_norm --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## Attention only (no MLP)

`no_mlp`. What does the feed-forward layer in each block add?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `use_mlp = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 2.34 (2.27–2.40) |

**What happened.** Validation loss 2.34 (2.27 to 2.40) for the variant against 1.89 for the baseline in every seed; 41,664 parameters against 107,840, in the same order.

**What the lab tells the learner to look for.** The variant still learns, with a higher final loss and far fewer parameters, and each step takes about half as long. On the built-in sample: 2.34 for the variant against 1.89 for the baseline, with about 42,000 parameters against 108,000.

**Why.** Attention moves information between tokens; the feed-forward layer is where each token works on what it has gathered.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.2 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.354.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_mlp --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## No weight tying

`no_weight_tying`. Does sharing the embedding table with the output layer matter at this size?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `tie_weights = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 1.90 (1.88–1.92) |

**What happened.** Validation loss 1.90 (1.88 to 1.92) for the variant against 1.89 (1.89 to 1.90) for the baseline; the difference was 0.03 at most, and in one seed the variant was lower.

**What the lab tells the learner to look for.** The variant has more parameters, and its loss differs little from the baseline's: no more than the runs differ from seed to seed. On the built-in sample: 1.90 for the variant against 1.89 for the baseline.

**Why.** Tying lets one table both read a token and score it as the next token. It saves a vocabulary's worth of weights, a modest share of a small model: here 3,648 (57 characters times a width of 64) of about 108,000.

**Asserted by the slow test (seed 0):** the two runs' validation loss at the end are within 0.1 of each other. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 1.918.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_weight_tying --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## No learning-rate warm-up

`no_warmup`. Why does the learning rate start small?

- **Baseline:** Tiny preset; changes: `learning_rate = 0.006`.
- **Variant:** Tiny preset; changes: `learning_rate = 0.006`, `warmup_steps = 0`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.78 (1.77–1.79) | 2.38 (2.34–2.42) |
| Validation loss at step 50 | 2.53 (2.52–2.53) | 2.97 (2.90–3.01) |
| Largest one-step jump in the first 100 steps | 0.59 (0.11–0.86) | 0.62 (0.29–0.87) |
| First block's gradient at step 50 | 0.34735 (0.33041–0.38091) | 0.02169 (0.00896–0.04631) |

**What happened.** Validation loss 2.38 for the variant against 1.78 for the baseline, and 2.97 against 2.53 at step 50 in the same order, in every seed. The largest one-step jump in the first 100 steps was 0.29 to 0.87 without warm-up and 0.11 to 0.86 with it: no reliable difference. At step 50 the first block's gradient was 0.009 to 0.046 without warm-up, against 0.33 to 0.38 with it.

**What the lab tells the learner to look for.** Either run may have a sudden one-step jump in its first 20 steps, so a jump alone is no sign. The difference is what follows: the variant soon stalls near 3.0 for much of its first 100 steps, and ends well above the baseline. On the built-in sample: 2.38 for the variant against 1.78 for the baseline. Both runs use twice Tiny's learning rate, where the start matters more.

**Why.** AdamW moves every weight by about the learning rate at each step, whatever the size of its gradient, and at the start its running averages rest on only a batch or two. At the full rate from step 1, every weight jumps at once, on very little evidence. Here that left the model where it only knows how common each letter is, with its gradients almost gone by step 50 (the first block's 0.009 to 0.046, against 0.33 to 0.38 with warm-up), and it took many steps to get going again. Warming up keeps those first steps small.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.3 above the baseline's; and the variant's validation loss at step 50 is more than 0.2 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.789 against 2.379; validation loss at step 50 2.528 against 3.002.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_warmup --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## No gradient clipping

`no_grad_clip`. What does clipping the gradient protect against?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `grad_clip = 0.0`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 2.03 (1.89–2.12) |
| Share of steps with a gradient over 1.0 | 74% (73%–74%) | 59% (45%–69%) |
| Largest one-step jump in the loss | 0.22 (0.14–0.37) | 0.38 (0.14–0.72) |

**What happened.** The baseline's gradient was over 1.0 on 73% to 74% of its steps. Validation loss without clipping: 2.09, 1.89 and 2.12, against 1.89, 1.90 and 1.89 with clipping (the baseline).

**What the lab tells the learner to look for.** At this size clipping is not rare: the baseline's gradient is over the limit on about three steps in four (see each run's "Gradient norm" chart). Without it, expect the variant to end a little higher, but not every time. On the built-in sample two seeds of three ended about 0.2 higher, and one matched the baseline.

**Why.** Clipping scales a large gradient down before the optimiser sees it, so one unusual batch cannot swamp the optimiser's running averages. Why only some seeds ended higher without it was not tested.

**Asserted by the slow test (seed 0):** the baseline's share of steps with a gradient over 1.0 is above 0.5. This held in all three seeds; seed 0 measured (baseline against variant) share of steps with a gradient over 1.0 0.738 against 0.446.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_grad_clip --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## Learning rate too high

`learning_rate_too_high`. What happens when each step is far too big?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `learning_rate = 0.05`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 2.44 (2.10–2.61) |
| Validation loss at step 50 | 2.59 (2.56–2.60) | 2.84 (2.69–2.98) |
| Largest one-step jump in the loss | 0.22 (0.14–0.37) | 1.14 (0.12–2.98) |

**What happened.** Validation loss 2.61, 2.10 and 2.60 for the variant against 1.89, 1.90 and 1.89 for the baseline. The largest one-step jump was 0.12 to 2.98 (the baseline's 0.14 to 0.37).

**What the lab tells the learner to look for.** The variant's loss falls fast at first, then stalls near 3.0 for a while, then creeps down, ending well above the baseline's; a step's loss may jump up on the way. On the built-in sample: 2.44 (2.10 to 2.61) for the variant against 1.89 for the baseline, and in one seed of three a single step jumped to 6.1. None broke down.

**Why.** Too big a step overshoots the low ground the gradient points to, so each step can undo the last. The model gets as far as what is easy, how common each letter is, and makes slow progress beyond it.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.1 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.606.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only learning_rate_too_high --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## Learning rate too low

`learning_rate_too_low`. What happens when each step is far too small?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `learning_rate = 0.0001`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 2.75 (2.74–2.76) |
| Largest one-step jump in the loss | 0.22 (0.14–0.37) | 0.09 (0.08–0.09) |

**What happened.** Validation loss 2.75 for the variant against 1.89 for the baseline in every seed, with no step's loss in the variant more than 0.09 above the lowest before it.

**What the lab tells the learner to look for.** The variant's loss falls smoothly but slowly, ending well above the baseline's. On the built-in sample: 2.75 for the variant against 1.89 for the baseline.

**Why.** Each step moves the weights only a little, so the run ends before they have got far.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.5 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.744.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only learning_rate_too_low --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## One head against four

`one_head_or_four`. Do several narrow attention heads beat one wide one?

- **Baseline:** Tiny preset; changes: `n_head = 4`.
- **Variant:** Tiny preset; changes: `n_head = 1`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Training loss at the end | 1.77 (1.76–1.78) | 1.85 (1.84–1.87) |
| Validation loss at the end | 1.90 (1.89–1.91) | 1.92 (1.91–1.93) |

**What happened.** Validation loss 1.90 with four heads against 1.92 with one; four heads were lower in every seed, by 0.02 to 0.04.

**What the lab tells the learner to look for.** The two losses are close; the four-head baseline ends a little lower. On the built-in sample: 1.90 with four heads against 1.92 with one.

**Why.** Every head shares out the same width. Several heads can each follow a different pattern at once, but each is narrower.

**Asserted by the slow test (seed 0):** the two runs' validation loss at the end are within 0.1 of each other. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.910 against 1.931.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only one_head_or_four --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## Wide and shallow against narrow and deep

`wide_or_deep`. With about the same number of parameters, is it better to be wide or deep?

- **Baseline:** Tiny preset; changes: `n_layer = 1`, `n_embd = 128`, `n_head = 4`.
- **Variant:** Tiny preset; changes: `n_layer = 8`, `n_embd = 48`, `n_head = 4`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Training loss at the end | 1.28 (1.27–1.29) | 1.94 (1.90–1.98) |
| Validation loss at the end | 1.79 (1.79–1.80) | 2.03 (2.01–2.07) |
| Seconds for the whole run (this machine; rough) | 18 (17–18) | 42 (39–44) |

**What happened.** Validation loss 1.79 for the wide baseline against 2.03 for the deep variant in every seed (training loss 1.28 against 1.94); 214,016 parameters against 232,080, in the same order; the deep run took about 2.4 times as long on the machine these were measured on.

**What the lab tells the learner to look for.** The baseline (one layer, width 128) and the variant (eight layers, width 48) have similar sizes. Here the wide one's loss falls further: on the built-in sample, 1.79 for the wide baseline against 2.03 for the deep variant after 500 steps. On the machine these were measured on, the wide run also took a little under half as long. Whether the deep one catches up with more steps was not tested.

**Why.** Width gives each token more room to carry information; depth gives more rounds of gathering and working on it. A deep narrow model also takes more, smaller sums per step, which a computer does less efficiently than fewer, bigger ones.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.1 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.790 against 2.071.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only wide_or_deep --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## A tiny context

`tiny_context`. What does a model lose when it can only see eight tokens back?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `block_size = 8`, `batch_size = 256`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 1.86 (1.85–1.88) |
| Training loss at the end | 1.79 (1.78–1.80) | 1.74 (1.73–1.75) |
| Share of sample words that are real words | 46% (37%–54%) | 64% (58%–69%) |

**What happened.** Validation loss 1.86 (1.85 to 1.88) for the variant against 1.89 (1.89 to 1.90) for the baseline, lower in every seed by 0.01 to 0.05; 64% of the variant's sample words were real words, against 46%. With Tiny's batch of 32 windows, so an eighth as much text, the variant ended higher instead: 2.10 (2.06 to 2.13).

**What the lab tells the learner to look for.** At this size, very little. Both runs learn from the same number of tokens a step (the variant reads 256 windows of 8 characters, the baseline 32 of 64), and the variant's loss ends about the same or slightly lower. On the built-in sample: 1.86 for the variant against 1.89 for the baseline. In these runs 64% of the variant's sample words were real words, against 46%; a single 200-character sample per run is a rough measure.

**Why.** A model can only use what is in its window. With eight characters it sees part of a word or two, which is enough for spelling. The usual reading is that a model this small, trained for 500 steps, learns mostly spelling, so the longer window goes largely unused; that was not measured. The textbook benefit of a longer context, keeping track of a sentence, is expected with more text, a bigger model or longer training; that was not tested here. Why the variant is a little better was not tested; one possibility is that 256 short windows come from more places in the text than 32 long ones, so each step's batch is more varied.

**Asserted by the slow test (seed 0):** the two runs' validation loss at the end are within 0.1 of each other; and the variant's share of sample words that are real words is more than -0.1 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 1.876; share of sample words that are real words 0.463 against 0.643.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only tiny_context --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## Characters against byte-pair tokens

`characters_or_byte_pairs`. How does the way the text is cut into tokens change what the model learns?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: none.
- **Measured on:** The built-in sample; the baseline with the character tokeniser, the variant with a 1,024-token byte-pair tokeniser trained on the training split; seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Training loss at the end | 1.79 (1.78–1.80) | 0.38 (0.37–0.39) |
| Validation loss at the end | 1.89 (1.89–1.90) | 7.33 (7.27–7.45) |
| Validation loss per character | 1.89 (1.89–1.90) | 2.45 (2.43–2.49) |
| Lowest validation loss per character | 1.89 (1.89–1.90) | 1.68 (1.67–1.70) |
| Validation loss above its lowest, at the end | 0.00 (0.00–0.00) | 2.30 (2.19–2.44) |
| Share of sample words that are real words | 46% (37%–54%) | 76% (69%–83%) |

**What happened.** Byte-pair run, per character: lowest validation loss 1.68 (1.67 to 1.70, at step 100 in every seed), against the character run's 1.89 at the end; 2.45 at its own end. Per token: training loss 0.38, validation loss 7.33. 76% of its sample words were real words, against 46%.

**What the lab tells the learner to look for.** A loss per byte-pair token and a loss per character are not on the same scale; to compare them, multiply the byte-pair loss by the tokens per character (about a third on the built-in sample). At its best, near step 100, the byte-pair run does better per character than the character run ever does: 1.68 against 1.89. Then it learns its training text by heart: its training loss falls to 0.38 while its validation loss rises, ending at 2.45 per character. Its samples are mostly real words, with short phrases from the text.

**Why.** A byte-pair token is often a whole word or part of one, so each prediction covers more text. But the training part of the built-in sample is only about 5,600 byte-pair tokens long, so in 500 steps the byte-pair run goes through its training text about 180 times (the character run about 57 times), and its 1,024-token vocabulary adds about 62,000 parameters of embeddings. Both give it the means to learn the sample by heart. With a dataset many times larger the comparison would be fairer.

**Asserted by the slow test (seed 0):** the variant's lowest validation loss per character is more than 0.1 below the baseline's; and the variant's validation loss per character is more than 0.25 above the baseline's; and the variant's validation loss above its lowest, at the end is above 1.0. This held in all three seeds; seed 0 measured (baseline against variant) lowest validation loss per character 1.885 against 1.697; validation loss per character 1.885 against 2.431; validation loss above its lowest, at the end 0.000 against 2.194.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only characters_or_byte_pairs --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

## Overfitting a tiny dataset

`overfitting`. What happens when a model trains too long on too little text, and does dropout help?

- **Baseline:** Tiny preset; changes: `steps = 1500`, `dropout = 0.0`.
- **Variant:** Tiny preset; changes: `steps = 1500`, `dropout = 0.2`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Training loss at the end | 0.71 (0.68–0.74) | 1.69 (1.67–1.72) |
| Validation loss at the end | 2.23 (2.20–2.26) | 1.80 (1.77–1.82) |
| Lowest validation loss | 1.80 (1.79–1.81) | 1.80 (1.77–1.82) |
| Validation loss above its lowest, at the end | 0.43 (0.40–0.47) | 0.00 (0.00–0.00) |

**What happened.** Baseline: training loss 0.71, validation loss lowest at 1.80 (steps 700 to 750), then 2.23 at the end, in every seed. With dropout: 1.69 and 1.80, still at or near its lowest at the end. Dropout reached about the same lowest point, later, without the turn.

**What the lab tells the learner to look for.** Choose a small dataset: the built-in sample is small enough. The baseline's training loss keeps falling while its validation loss turns and rises; with dropout the validation loss is at or near its lowest when the run ends. On the built-in sample the baseline's validation loss is lowest, about 1.80, near step 700, and rises to 2.23 by step 1,500; with dropout it ends at 1.80.

**Why.** A model with more room than the text needs can learn the training text by heart, which does not help with text it has not seen. Dropout makes learning it by heart harder, so the model learns more slowly but keeps improving on unseen text for longer.

**Asserted by the slow test (seed 0):** the baseline's validation loss above its lowest, at the end is above 0.2; and the variant's validation loss at the end is more than 0.2 below the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss above its lowest, at the end 0.470 against 0.000; validation loss at the end 2.262 against 1.824.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only overfitting --out /tmp/experiments.json` (see Running it again, below the summary, for what the default file keeps)

