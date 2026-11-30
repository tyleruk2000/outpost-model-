# Loss and gradients: how a model learns

A new model starts with untrained weights. Training shows it some real text and
measures its next-token guesses using the **loss**. The **gradient** measures how that
loss would change with a small change to each weight. The optimiser uses the
gradients to adjust the weights and the run repeats the process.

## The idea

**A batch.** Each **step** takes `batch_size` random windows of `block_size` tokens
from the training text. The *targets* are the same windows moved one token along, so at
every position the target is the token that really came next. One window of 64 tokens
is 64 guesses to learn from, all made at once.

**The loss** is **cross-entropy**: at every position, minus the natural log of the
probability the model gave to the right next token, averaged over every position of the
batch. A model that is sure and right scores 0. Giving the right token a probability of
0.5 costs `-ln 0.5 ≈ 0.69`. A probability of 0.01 costs about `4.6`. The uniform
reference gives every token `1 / V` and scores `ln V`. Fresh weights can produce
unequal probabilities. A loss below the uniform reference means better predictions
than equal probabilities on the examples measured. A loss of 1.5 is equivalent to
the loss of a uniform choice among about 4.5 tokens.

**The gradient.** `loss.backward()` works out, for every one of the model's numbers,
how much the loss would change if that number changed a little: which way to move it
and how strongly. PyTorch's autograd does this by running the chain rule backwards
through every operation of the forward pass; nothing in the lab's code computes a
derivative by hand.

**Clipping.** The size of all the gradients together, the **gradient norm**, is the
square root of the sum of every gradient number squared. If the limit is positive
(`grad_clip`, 1.0 by default) and the norm is above it, every gradient is scaled by
`grad_clip / (norm + 1e-6)` before the optimiser sees it. This limits how much a large
gradient can influence the running averages. Set `grad_clip` to 0 to switch clipping
off. The actual weight update also depends
on past gradients and weight decay. See [the optimiser](optimiser-and-learning-rate.md).

**Two splits.** The per-step loss can vary because each batch contains different
examples. Evaluations reuse 20 batches each from the training and held-back
validation splits. Repeated phrases may occur in both. A falling training loss with a
rising validation loss is a reason to check for **overfitting**, where the model's
improvements on practice examples carry over poorly to new examples.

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

`clip_gradients` computes `norm = sqrt(Σ grad²)` over every gradient tensor. If
`max_norm > 0` and `norm > max_norm`, it multiplies every gradient by
`max_norm / (norm + 1e-6)`. It returns the norm *before* clipping for the run's chart.

`estimate_loss` makes its own random generator from the `seed` it is given, and
`evaluate` always gives it the run's seed plus 1, so every evaluation measures the very
same windows and the points are fair to compare,
and the training batches are not disturbed. It runs under `torch.no_grad()` with the
model in evaluation mode (dropout off).

If the loss or the gradient norm stops being a finite number, `check_finite` stops the
run with a message suggesting a lower learning rate or a longer warm-up.

## See it

**Runs**, a run's page:

- **Loss** shows each step's batch as a faint line and the two split evaluations as
  lines with dots. The dashed `ln V` line gives the uniform reference. Try the log
  scale to read changes at low losses.
- **Gradient norm before clipping** uses a dashed line for a positive clipping limit.
  A spike records a larger norm. Use the batch and loss readings to investigate why.
- **Weights and gradients, layer by layer**: each parameter tensor's weight and gradient
  norm at every evaluation, and histograms of its numbers.
- **Samples**: the text written at each evaluation, 200 tokens at temperature 0.8 from
  the same seed, so samples differ only because the model has changed.

Compare the loss lines on the measured windows.

- Both falling shows improvement on both sets of windows.
- If training loss falls while validation loss rises, test against more held-back
  text to investigate overfitting.
- If loss stalls or jumps, change one setting in another run and compare across
  several evaluations.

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
- **"Lower training loss means a better model."** That result measures predictions on
  practice text. Use held-back text and a test suited to your application to measure
  what carries over.
- **"The gradient says how big a step to take."** It says which way, and how sensitive
  the loss is; the optimiser decides the step, and AdamW in particular rescales it.
- **"Clipping makes every AdamW update smaller by the clipping factor."** Clipping
  scales the current gradients. AdamW uses the resulting gradients alongside its
  previous averages and a separate weight decay term.
- **"A loss of 2 means two mistakes."** It is an average of `-ln p`: a loss of 2 means
  the right token got, in a geometric-average sense, a probability of `e⁻² ≈ 0.14`.

Next: [The optimiser and learning rate](optimiser-and-learning-rate.md), how a gradient
becomes a step.
