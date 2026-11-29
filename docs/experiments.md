# The guided experiments, measured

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

The numbers came from this machine:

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

The raw numbers of every run are in [experiments-results.json](experiments-results.json).
To run everything again: `cd server && uv run python ../scripts/calibrate_experiments.py`
(about 25 minutes here). `--only <id>[,<id>…]` runs some, `--resume` keeps runs already
in the file, and `--report` prints the table and each check without training.

## In short

| Experiment | What the lab promised before | What happened |
|---|---|---|
| No position embeddings | Loss levels off higher | As promised: 2.26 against 1.89 |
| No causal mask | Training loss far lower, samples worse | Both losses near zero (validation too); samples are blank lines |
| No residual connections | Loss falls more slowly | Loss stalls at 3.0; first layers' gradients vanish |
| No layer norm | Less steady, may break down | Did not break down; learns more slowly (2.23 against 1.78) |
| Attention only (no MLP) | Higher loss, far fewer parameters | As promised: 2.34 against 1.89 |
| No weight tying | Little difference | As promised: 1.90 against 1.89 |
| No warm-up | A bump in the first steps | Both runs jump early; the variant stalls near 3.0 and ends higher (2.38 against 1.78) |
| No gradient clipping | Occasional jumps; clipping seldom acts | Clipping acts on three steps in four; the variant ended higher in two seeds of three |
| Learning rate too high | Jumps about, stays higher, or breaks down | Stalls near 3.0, stays higher (2.44 against 1.89); never broke down |
| Learning rate too low | Smooth, slow, ends higher | As promised: 2.75 against 1.89 |
| One head against four | Close, four a little lower | As promised: 1.90 against 1.92 |
| Wide against deep | (No promise: compare) | Wide wins: 1.79 against 2.03, in under half the time |
| A tiny context | Higher loss, samples lose the thread | Higher loss (2.10 against 1.89); samples differ little |
| Characters against byte pairs | Compare samples | On the small sample the byte-pair run learns the text by heart |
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

**What happened.** Validation loss 2.26 against 1.89 in every seed; 9% of the variant's sample words were real words, against 46% for the baseline.

**What the lab tells the learner to look for.** The variant's validation loss levels off early while the baseline's is still falling, and its samples are mostly not words. On the built-in sample: 2.26 against 1.89 after 500 steps.

**Why.** Attention weighs earlier tokens by what they are, not where they are. Without position vectors each token knows itself and a jumble of the letters before it, so the model cannot tell "eat" from "tea", and spelling depends on order.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 1.1 times the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.268.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_position`

## No causal mask

`no_causal_mask`. What happens if every token can see the tokens after it while training?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `use_causal_mask = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Training loss at the end | 1.79 (1.78–1.80) | 0.06 (0.06–0.06) |
| Validation loss at the end | 1.89 (1.89–1.90) | 0.06 (0.06–0.06) |
| Share of sample words that are real words | 46% (37%–54%) | 0% (0%–0%) |

**What happened.** Training loss 0.06 and validation loss 0.06, against 1.79 and 1.89, in every seed; every sample was 199 new lines and one other character.

**What the lab tells the learner to look for.** Both of the variant's losses, training and validation, fall to almost nothing, most of the way between steps 200 and 300, yet its sample is almost all blank lines. On the built-in sample: a validation loss of 0.06 against 1.89.

**Why.** Each target is the next token, so a model that can see the next token learns to copy it instead of predicting it. The validation loss is measured the same way, so it can copy there too. When it writes, there is no next token to copy.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is less than 0.2 times the baseline's; and the variant's share of sample words that are real words is more than 0.2 below the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 0.061; share of sample words that are real words 0.463 against 0.000.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_causal_mask`

## No residual connections

`no_residual`. What do the residual connections do for a deeper model?

- **Baseline:** Tiny preset; changes: `n_layer = 6`.
- **Variant:** Tiny preset; changes: `n_layer = 6`, `use_residual = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.92 (1.91–1.93) | 3.00 (3.00–3.00) |

**What happened.** Validation loss 3.00 against 1.92 in every seed. At step 50 the first block's gradient was below 0.00001 without the connections, against 0.29 to 0.61 with them.

**What the lab tells the learner to look for.** The variant's loss falls to about 3.0 in its first 50 steps and stays there: about what guessing each letter from how common it is would score. The baseline's goes on to 1.92. In the variant's "Weights and gradients" view, the first blocks' gradients are almost zero. Both runs use six layers, because with Tiny's two there is little depth for the connections to help with.

**Why.** With the connections each layer adds a correction, and the gradient has a direct path back to the first layers. Without them it must pass back through every layer, and it shrinks at each one: by the first block almost nothing is left, so the early layers hardly learn.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.5 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.908 against 2.999.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_residual`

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

**What happened.** Validation loss 2.23 against 1.78 in every seed, and 3.00 against 2.53 at step 50. Both runs had sudden one-step jumps near step 20 (0.52 to 1.28 in the variant; 0.81 and 0.86 in two of the baseline's seeds), so steadiness did not reliably differ.

**What the lab tells the learner to look for.** At this size the variant does not break down, but it learns more slowly: it is still near 3.0 at step 50, when the baseline is at 2.5, and it ends higher. On the built-in sample: 2.23 against 1.78. Both runs use twice Tiny's learning rate, a harder test; neither broke down in three tries.

**Why.** Layer norm keeps each token's vector at a steady size, so every layer sees inputs of the size it is used to. Without it the sizes drift as the weights change, and each layer must keep adjusting to them, so learning is slower. In a model this small the drift is not enough to make it break down.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.2 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.789 against 2.222.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_layer_norm`

## Attention only (no MLP)

`no_mlp`. What does the feed-forward layer in each block add?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `use_mlp = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 2.34 (2.27–2.40) |

**What happened.** Validation loss 2.34 (2.27 to 2.40) against 1.89 in every seed; 41,664 parameters against 107,840.

**What the lab tells the learner to look for.** The variant still learns, with a higher final loss and far fewer parameters, and each step takes about half as long. On the built-in sample: 2.34 against 1.89, with about 42,000 parameters against 108,000.

**Why.** Attention moves information between tokens; the feed-forward layer is where each token works on what it has gathered.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.2 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.354.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_mlp`

## No weight tying

`no_weight_tying`. Does sharing the embedding table with the output layer matter at this size?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `tie_weights = False`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 1.90 (1.88–1.92) |

**What happened.** Validation loss 1.90 (1.88 to 1.92) against 1.89 (1.89 to 1.90); the difference was 0.03 at most, and in one seed the variant was lower.

**What the lab tells the learner to look for.** The variant has more parameters, and its loss differs little from the baseline's: no more than the runs differ from seed to seed. On the built-in sample: 1.90 against 1.89.

**Why.** Tying lets one table both read a token and score it as the next token. It saves a vocabulary's worth of weights, a modest share of a small model: here 3,648 (57 characters times a width of 64) of about 108,000.

**Asserted by the slow test (seed 0):** the two runs' validation loss at the end are within 0.1 of each other. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 1.918.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_weight_tying`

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

**What happened.** Validation loss 2.38 against 1.78, and 2.97 against 2.53 at step 50, in every seed. The largest one-step jump in the first 100 steps was 0.29 to 0.87 without warm-up and 0.11 to 0.86 with it: no reliable difference.

**What the lab tells the learner to look for.** Either run may have a sudden one-step jump in its first 20 steps, so a jump alone is no sign. The difference is what follows: the variant soon stalls near 3.0 for much of its first 100 steps, and ends well above the baseline. On the built-in sample: 2.38 against 1.78. Both runs use twice Tiny's learning rate, where the start matters more.

**Why.** An untrained model's first gradients point in unreliable directions. Full-size steps on them push the weights to where the model only knows how common each letter is, and it takes many steps to get going again. Small steps at first let it find its way.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.3 above the baseline's; and the variant's validation loss at step 50 is more than 0.2 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.789 against 2.379; validation loss at step 50 2.528 against 3.002.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_warmup`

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

**What happened.** The baseline's gradient was over 1.0 on 73% to 74% of its steps. Validation loss without clipping: 2.09, 1.89 and 2.12, against 1.89, 1.90 and 1.89.

**What the lab tells the learner to look for.** At this size clipping is not rare: the baseline's gradient is over the limit on about three steps in four (see each run's "Speed and gradient norm" chart). Without it, expect the variant to end a little higher, but not every time. On the built-in sample two seeds of three ended about 0.2 higher, and one matched the baseline.

**Why.** Clipping scales a large gradient down before the optimiser sees it, so one unusual batch cannot swamp the optimiser's running averages. The first steps have the largest gradients; without clipping they can knock a run off course early, and some runs recover better than others.

**Asserted by the slow test (seed 0):** the baseline's share of steps with a gradient over 1.0 is above 0.5. This held in all three seeds; seed 0 measured (baseline against variant) share of steps with a gradient over 1.0 0.738 against 0.446.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only no_grad_clip`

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

**What happened.** Validation loss 2.61, 2.10 and 2.60 against 1.89, 1.90 and 1.89. The largest one-step jump was 0.12 to 2.98 (the baseline's 0.14 to 0.37).

**What the lab tells the learner to look for.** The variant's loss falls fast at first, then stalls near 3.0 and stays well above the baseline's; a step's loss may jump up on the way. On the built-in sample: 2.44 (2.10 to 2.61) against 1.89, and in one seed of three a single step jumped to 6.1. None broke down.

**Why.** Too big a step overshoots the low ground the gradient points to, so each step can undo the last. The model gets as far as what is easy, how common each letter is, and makes slow progress beyond it.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.1 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.606.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only learning_rate_too_high`

## Learning rate too low

`learning_rate_too_low`. What happens when each step is far too small?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `learning_rate = 0.0001`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 2.75 (2.74–2.76) |
| Largest one-step jump in the loss | 0.22 (0.14–0.37) | 0.09 (0.08–0.09) |

**What happened.** Validation loss 2.75 against 1.89 in every seed, with no step's loss more than 0.09 above the lowest before it.

**What the lab tells the learner to look for.** The variant's loss falls smoothly but slowly, ending well above the baseline's. On the built-in sample: 2.75 against 1.89.

**Why.** Each step moves the weights only a little, so the run ends before they have got far.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.5 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.744.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only learning_rate_too_low`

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

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only one_head_or_four`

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

**What happened.** Validation loss 1.79 against 2.03 in every seed (training loss 1.29 against 1.94); 214,016 parameters against 232,080; the deep run took about 2.4 times as long.

**What the lab tells the learner to look for.** The baseline (one layer, width 128) and the variant (eight layers, width 48) have similar sizes. Here the wide one wins on both counts: its loss falls further, and its steps take well under half as long. On the built-in sample: 1.79 against 2.03.

**Why.** Width gives each token more room to carry information; depth gives more rounds of gathering and working on it. A deep narrow model also takes more, smaller sums per step, which a computer does less efficiently than fewer, bigger ones.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.1 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.790 against 2.071.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only wide_or_deep`

## A tiny context

`tiny_context`. What does a model lose when it can only see eight tokens back?

- **Baseline:** Tiny preset; changes: none.
- **Variant:** Tiny preset; changes: `block_size = 8`.
- **Measured on:** The built-in sample with the character tokeniser (57 characters), each run as the experiment sets it, seeds 0, 1 and 2.

| | Baseline | Variant |
|---|---|---|
| Validation loss at the end | 1.89 (1.89–1.90) | 2.10 (2.06–2.13) |
| Share of sample words that are real words | 46% (37%–54%) | 33% (24%–39%) |
| Seconds for the whole run (this machine; rough) | 14 (13–15) | 4 (4–4) |

**What happened.** Validation loss 2.10 (2.06 to 2.13) against 1.89 in every seed. Real words in the samples overlapped: 24% to 39% against 37% to 54%.

**What the lab tells the learner to look for.** The variant's loss ends higher, and it trains about three times as fast. Its samples differ less than the loss suggests: at this size neither run keeps a sentence going. On the built-in sample: 2.10 against 1.89.

**Why.** A model can only use what is in its window. With eight characters it sees part of a word or two, so it can learn spelling but little beyond.

**Asserted by the slow test (seed 0):** the variant's validation loss at the end is more than 0.08 above the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss at the end 1.885 against 2.134.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only tiny_context`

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
| Validation loss above its lowest, at the end | 0.00 (0.00–0.00) | 2.30 (2.19–2.44) |
| Share of sample words that are real words | 46% (37%–54%) | 76% (69%–83%) |

**What happened.** Byte-pair run: training loss 0.38, validation loss 7.33, 2.30 above its lowest (at step 100), per token. Per character (the loss per token times tokens per character) its validation loss was 2.45 against the character run's 1.89. 76% of its sample words were real words, against 46%.

**What the lab tells the learner to look for.** A loss per byte-pair token and a loss per character are not on the same scale, so compare the samples, and the training against the validation loss. On a text as small as the built-in sample the byte-pair run learns its training text by heart: its training loss falls to 0.38 while its validation loss turns upward after step 100 and ends at 7.3. Its samples are mostly real words, with short phrases from the text. With a dataset many times larger the comparison is fairer.

**Why.** A byte-pair token is often a whole word or part of one, so each prediction covers more text; but there are many more tokens to learn, each seen less often. The built-in sample is only about 5,600 tokens long in the lab's 1,024 byte-pair tokens, so most are seen a handful of times: easy to learn by heart, hard to generalise from.

**Asserted by the slow test (seed 0):** the variant's validation loss per character is more than 0.25 above the baseline's; and the variant's validation loss above its lowest, at the end is above 1.0. This held in all three seeds; seed 0 measured (baseline against variant) validation loss per character 1.885 against 2.431; validation loss above its lowest, at the end 0.000 against 2.194.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only characters_or_byte_pairs`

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

**What the lab tells the learner to look for.** Choose a small dataset: the built-in sample is small enough. The baseline's training loss keeps falling while its validation loss turns and rises; with dropout the validation loss is still falling when the run ends. On the built-in sample the baseline's validation loss is lowest, about 1.80, near step 700, and rises to 2.23 by step 1,500; with dropout it ends at 1.80.

**Why.** A model with more room than the text needs can learn the training text by heart, which does not help with text it has not seen. Dropout makes learning it by heart harder, so the model learns more slowly but keeps improving on unseen text for longer.

**Asserted by the slow test (seed 0):** the baseline's validation loss above its lowest, at the end is above 0.2; and the variant's validation loss at the end is more than 0.2 below the baseline's. This held in all three seeds; seed 0 measured (baseline against variant) validation loss above its lowest, at the end 0.470 against 0.000; validation loss at the end 2.262 against 1.824.

**Rerun:** `cd server && uv run python ../scripts/calibrate_experiments.py --only overfitting`

