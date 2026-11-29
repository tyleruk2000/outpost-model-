# Loss and gradients: how a model learns

A new model's weights are random numbers, so its guesses are noise. Training is one
small correction repeated thousands of times: show the model some real text, measure
how wrong its guesses at the next token were (the **loss**), work out which way every
weight should move to make that a little less wrong (its **gradient**), and move it a
little. No rule about spelling or words is ever given to the model; everything it ends
up knowing comes from repeating those steps.

## The idea

**A batch.** Each **step** takes `batch_size` random windows of `block_size` tokens
from the training text. The *targets* are the same windows moved one token along, so at
every position the target is the token that really came next. One window of 64 tokens
is 64 guesses to learn from, all made at once.

**The loss** is **cross-entropy**: at every position, minus the natural log of the
probability the model gave to the right next token, averaged over every position of the
batch. A model that is sure and right scores 0. Giving the right token a probability of
0.5 costs `-ln 0.5 ≈ 0.69`; a probability of 0.01 costs `4.6`. A model that knows
nothing spreads its probability evenly, `1 / V` per token, and scores `ln V`. That is
where training starts: about 4.0 for the built-in sample's 57 characters, 5.2 for the
174 of Outpost's guides. `e` to the power of the loss is how many tokens the model is,
in effect, still choosing between: a loss of 1.5 is like a fair choice among about 4.5.

**The gradient.** `loss.backward()` works out, for every one of the model's numbers,
how much the loss would change if that number changed a little: which way to move it
and how strongly. PyTorch's autograd does this by running the chain rule backwards
through every operation of the forward pass; nothing in the lab's code computes a
derivative by hand.

**Clipping.** The size of all the gradients together, the **gradient norm**, is the
square root of the sum of every gradient number squared. If it is above the limit
(`grad_clip`, 1.0 by default), every gradient is scaled by `grad_clip / norm` before
the optimiser sees it, so one unusual batch cannot swamp the optimiser's running
averages. (Clipping shrinks the gradient, not the step: see
[the optimiser](optimiser-and-learning-rate.md) for why.)

**Two splits.** The loss on one random batch jumps about, and the loss on text the
model trains on always falls with enough steps, even if it only memorises. So every
`eval_interval` steps the lab **evaluates**: it averages the loss over 20 batches of the
training split and 20 of the validation split, text from the same documents the model
never trains on. Validation loss falls only while the model learns something that
carries over. When training loss keeps falling and validation loss turns upwards, the
model has started learning its text by heart (**overfitting**).

## The arithmetic

`get_batch`:

```
starts  = randint(0, N - T, (B,))                          (B,)
inputs  = stack(ids[s     : s + T]     for s in starts)    (B, T)
targets = stack(ids[s + 1 : s + 1 + T] for s in starts)    (B, T)
```

At the end of `GPT.forward`, `next_token_loss` scores the batch.

```
logits                                  (B, T, V)
flat_logits  = logits.flatten(0, 1)     (B*T, V)
flat_targets = targets.flatten()        (B*T,)
loss = cross_entropy(flat_logits, flat_targets)     one number
     = mean over the B*T rows of  -log softmax(row)[target]
```

`F.cross_entropy` applies the softmax itself, so it is given the raw scores.

One training step, `training_step`, in its two halves, `compute_gradients` and
`update_weights`:

```
# first half: compute_gradients
optimiser.zero_grad(set_to_none=True)   forget last step's gradients (backward adds to them)
logits, loss = model(inputs, targets)   forward
loss.backward()                         every parameter's .grad now holds its gradient
# second half: update_weights
grad_norm = clip_gradients(model, grad_clip)
optimiser.step()                        AdamW moves every weight, at this step's learning rate
```

`clip_gradients`: `norm = sqrt(Σ grad²)` over every gradient tensor; if
`norm > max_norm`, multiply every gradient by `max_norm / (norm + 1e-6)`. It returns the
norm *before* clipping, which is what the run's chart shows.

`estimate_loss` makes its own random generator from the `seed` it is given, and
`evaluate` always gives it the run's seed plus 1, so every evaluation measures the very
same windows and the points are fair to compare,
and the training batches are not disturbed. It runs under `torch.no_grad()` with the
model in evaluation mode (dropout off).

If the loss or the gradient norm stops being a finite number (the weights overshot so
far that the arithmetic overflowed), `check_finite` stops the run with a message
suggesting a lower learning rate or a longer warm-up.

## See it

**Runs**, a run's page:

- **Loss**: the faint line is each step's loss on its own batch; the two lines with dots
  are the evaluations, training and validation. The dashed line is `ln V`, the loss of
  a model that knows nothing. Try the log scale: late changes are easier to see.
- **Gradient norm before clipping**, with the clipping limit dashed. Early in training
  the norm is usually large and falls; spikes later show batches the model found
  surprising.
- **Weights and gradients, layer by layer**: each parameter tensor's weight and gradient
  norm at every evaluation, and histograms of its numbers.
- **Samples**: the text written at each evaluation, 200 tokens at temperature 0.8 from
  the same seed, so samples differ only because the model has changed.

How to read the two loss lines together:

- both falling: the model is learning patterns that hold beyond its training text;
- training falling, validation flat or rising: overfitting; more text, more dropout or a
  smaller model help;
- both flat and high: steps too small, model too small, or run too short;
- jumping about or shooting up: the learning rate is too high.

![A run's page: the loss curves and the gradient norm](../screenshots/run.png)

## Read it

- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `get_batch`: random windows and their targets.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `loss`: cross-entropy over every position.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `training_step`: forward, backward, clip, step.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `evaluate`: both splits' losses, the sample and the layer statistics.

The loop that calls them, with pause, stop and checkpoints, is `train_gpt` at the end of
the same file.

## Common misunderstandings

- **"The model learns one next token per window."** It learns from every position at
  once: a batch of 32 windows of 64 tokens is 2,048 guesses, all scored in one forward
  pass. The causal mask is what makes this honest.
- **"Lower training loss means a better model."** Only the validation loss says whether
  what was learned carries over. A small model on a small text can drive training loss
  down by memorising.
- **"The gradient says how big a step to take."** It says which way, and how sensitive
  the loss is; the optimiser decides the step, and AdamW in particular rescales it.
- **"Clipping makes training steps smaller."** It shrinks the gradient. Under AdamW the
  step is about the learning rate's size either way; clipping caps one outlier batch so
  it cannot dominate the running averages.
- **"A loss of 2 means two mistakes."** It is an average of `-ln p`: a loss of 2 means
  the right token got, in a geometric-average sense, a probability of `e⁻² ≈ 0.14`.

Next: [The optimiser and learning rate](optimiser-and-learning-rate.md), how a gradient
becomes a step.
