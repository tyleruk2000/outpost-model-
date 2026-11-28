# The optimiser and the learning rate: from gradient to step

A gradient says which way each weight should move to make the loss smaller. It does
not say how far. The **optimiser** decides the step, and the **learning rate** sets its
size. The lab uses **AdamW**, the optimiser most transformer training uses, from
PyTorch (`torch.optim.AdamW`); the schedule that changes the learning rate over a run
is written out in the lab.

## The idea

The simplest optimiser, plain gradient descent, moves every weight by
`learning rate × gradient`, against the gradient. Its trouble is that gradients differ
wildly in size between weights and from batch to batch, so one learning rate is too big
for some weights and too small for others.

**AdamW** keeps two running averages for every weight: of its gradients (which way it
has tended to want to move) and of its squared gradients (how big those gradients
tend to be). It steps by the first divided by the square root of the second. A weight
whose gradient is consistently large and a weight whose gradient is consistently tiny
both move by about the learning rate per step. So the learning rate is close to how far
a weight moves in one step, whatever the size of its gradient.

**Weight decay** (the "W") also pulls every matrix a little towards zero at each step,
so the model keeps only the large weights it really needs. In the lab it applies to the
parameters with two or more dimensions: the linear layers' weight matrices and the
embedding tables. Biases and layer-norm scales and shifts only move or scale values;
pulling them to zero would fight their job (a layer-norm scale of zero wipes its output
out), so they are left alone.

**The schedule** changes the learning rate over the run, in two parts:

- **Warm-up**: for the first `warmup_steps` steps it climbs in a straight line from 0 to
  the rate you set. At the start the weights are random, the gradients large and
  inconsistent, and AdamW has seen too few of them to scale its steps well; big steps
  then can throw the model somewhere it never recovers from.
- **Decay**: from there to the last step it falls along half a cosine wave to a tenth
  of the rate: flat at first, steepest in the middle, flat again at the end. Big steps
  make quick progress early; small steps near the end let the weights settle into a low
  point instead of bouncing around it.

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
`6e-4`. A bigger model is knocked off course by a step that a small one takes in its
stride.

## See it

- **Runs**, a run's page, **Learning rate**: the schedule as the run used it, step by
  step: the ramp, then the cosine fall to a tenth.
- **Train**: the learning rate, warm-up steps and weight decay fields, each with what
  happens when it is too low or too high.

Try a run with ten times the learning rate: the loss falls faster at first, then jumps
about or shoots up. A tenth of it: the loss falls very slowly. A run that broke down
because its loss stopped being a finite number offers a button to start a copy with a
tenth of the learning rate.

![The Train screen: the settings form with each setting's explanation](../screenshots/train.png)

## Read it

- [`server/modellab/training/schedule.py`](../../server/modellab/training/schedule.py), excerpt `lr_schedule`: the warm-up and cosine decay.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `training_step`: where the learning rate is set and the optimiser steps.

`make_optimiser`, with the two parameter groups, is just above `training_step` in
[`training/loop.py`](../../server/modellab/training/loop.py). AdamW itself is
PyTorch's: the one ready-made piece of training the lab allows, alongside autograd.

## Common misunderstandings

- **"The learning rate is the step size for the gradient."** Under plain gradient
  descent, yes. Under AdamW the step is roughly the learning rate itself, per weight,
  because the gradient is divided by its own running size.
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
