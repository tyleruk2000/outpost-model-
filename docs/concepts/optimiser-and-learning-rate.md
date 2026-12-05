# The optimiser and the learning rate: from gradient to step

A gradient says which way each weight should move to make the loss smaller. It does
not say how far. The **optimiser** calculates the update, and the **learning rate**
scales it. The lab uses PyTorch's **AdamW** (`torch.optim.AdamW`) and implements its own
schedule for changing the learning rate over a run.

## The idea

The simplest optimiser, plain gradient descent, moves every weight by
`learning rate × gradient`, against the gradient. Its trouble is that gradients differ
wildly in size between weights and from batch to batch, so one learning rate is too big
for some weights and too small for others.

**AdamW** keeps two running averages for every weight: of its gradients (which way it
has tended to want to move) and of its squared gradients (how big those gradients
tend to be). AdamW corrects both averages for their zero start, then divides the first
by the square root of the second plus a small constant. When gradients have a steady
size and sign and that size is large beside the constant, the adaptive part of the
update can approach the learning rate. Changes in sign or size can change that ratio.

**Weight decay** (the "W") multiplies each affected parameter by `1 − learning rate ×
weight_decay`. It applies to parameters with two or more dimensions, including the
linear layers' weight matrices and the embedding tables. Biases and layer-norm scales
and shifts get zero decay in this lab.

**The schedule** changes the learning rate over the run, in two parts:

- **Warm-up** uses a smaller learning rate for early updates and rises in a straight
  line to the configured rate at `warmup_steps`.
- **Decay** follows half a cosine to a tenth of the configured rate when there are
  steps left after warm-up.

## The arithmetic

AdamW, for one weight `w` with gradient `g` at update number `t`, with PyTorch's
defaults `β₁ = 0.9`, `β₂ = 0.999`, `ε = 1e-8`, learning rate `η` and weight decay `λ`:

```
w = w - η λ w                            decoupled weight decay (λ = 0 for 1-D parameters)
m = β₁ m + (1 - β₁) g                    running average of gradients
v = β₂ v + (1 - β₂) g²                   running average of squared gradients
m̂ = m / (1 - β₁ᵗ),   v̂ = v / (1 - β₂ᵗ)   correct for both starting at zero
w = w - η m̂ / (√v̂ + ε)
```

`m` and `v` have the same shape as the weight: AdamW keeps two extra numbers for every
number in the model, which is why a checkpoint saves the optimiser's state too. A run
carried on without them would behave as if training had just begun.

`make_optimiser` builds two parameter groups: every parameter with `p.dim() >= 2` gets
`weight_decay` (0.1 by default), the rest 0.

The schedule, `lr_at(step, base_lr, warmup_steps, total_steps)`:

```
if step < warmup_steps:
    lr = base_lr × step / warmup_steps
else:
    progress = min(1, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    shape    = 0.5 × (1 + cos(π × progress))             from 1 down to 0
    lr       = 0.1 × base_lr + 0.9 × base_lr × shape     from base_lr down to base_lr / 10
```

The loop sets each parameter group's `lr` to `lr_at(step, …)` just before
`optimiser.step()`. Steps are numbered from 1, so step 1 already moves a little and
the full rate is reached at step `warmup_steps`.

The presets pair each size with a learning rate: Tiny `3e-3`, Small `1e-3`, Medium
`6e-4`.

## See it

- **Runs**, a run's page, **Learning rate**: the schedule as the run used it, step by
  step: the ramp, then the cosine fall to a tenth.
- **Train**: the learning rate, warm-up steps and weight decay fields, each with what
  happens when it is too low or too high.
- **Train**, **Learning-rate schedule, calculated from these settings**: the schedule a
  run with the form's current learning rate, warm-up steps and training steps would
  follow, drawn before Start. The lab server calculates every point with the same
  `lr_at` the loop calls (`GET /api/schedule/preview`), so the preview and the run
  cannot disagree. Try warm-up 0, warm-up equal to the steps (the peak comes only at the
  last step and there is no decay) and warm-up longer than the steps (the peak is never
  reached).

Try the guided experiments that vary the learning rate. Look at the loss for both
runs and compare it with the result measured in the lab's reference experiment. A run
that ended because its loss stopped being finite offers a smaller-rate retry.

![The Train screen: the settings form with each setting's explanation](../screenshots/train.png)

## Read it

- [`server/modellab/training/schedule.py`](../../server/modellab/training/schedule.py), excerpt `lr_schedule`: the warm-up and cosine decay.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `training_step`: where the learning rate is set and the optimiser steps.

`make_optimiser`, with the two parameter groups, is just above `training_step` in
[`training/loop.py`](../../server/modellab/training/loop.py). AdamW itself is
PyTorch's: the one ready-made piece of training the lab allows, alongside autograd.

## Common misunderstandings

- **"Each weight moves by the learning rate."** The learning rate scales the
  adaptive term and decay. The actual change depends on the two gradient averages,
  the denominator's small constant and the weight's decay setting.
- **"Weight decay is the same as an L2 penalty in the loss."** With Adam those differ:
  an L2 penalty's gradient would be rescaled along with the rest. AdamW applies the
  decay directly to the weights, separately ("decoupled"), which is the point of the W.
- **"Warm-up is to save time."** It is for stability. It spends a few steps going
  slowly so that the optimiser's running averages are meaningful before steps get big.
- **"The learning rate should decay to zero."** It can; the lab stops at a tenth, so
  the last steps still make some progress.
- **"A run can be carried on from just the weights."** Without the optimiser's `m` and
  `v`, the next steps would be badly scaled. Checkpoints keep both, and where the random
  batches had got to.

Next: [Sampling](sampling.md), how a trained model writes.
