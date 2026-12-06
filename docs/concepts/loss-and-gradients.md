# Loss and gradients: how a model learns

Suppose the training text is **cat** and the model reads one letter at a time.
Cover the **t**. After **ca**, the model gives each possible next letter a chance.
Uncover the **t** and look at the chance it gave the letter that actually followed.

| Two possible guesses | What happens when the text reveals **t** |
| --- | --- |
| Give **t** a 50% chance | A smaller penalty, about 0.69. |
| Give **t** a 1% chance | A larger penalty, about 4.61. Almost all the confidence went elsewhere. |

Giving the actual letter a 100% chance would earn zero penalty. **Loss** is the
average penalty for many guesses. It measures how much chance the model gave the
next pieces of the supplied text. To check whether a generated answer is true,
you would need to check its claims separately.

## The idea

After **c**, the next letter in **cat** is **a**. After **ca**, it is **t**.
Each place in a stretch of text has its own answer, called the **target**.
A **batch** is a group of these stretches. In one training **step**, the lab
makes all the guesses for the batch and measures their average loss.

To improve its guesses, the model has numbers it can change, its **weights**.
For each weight, the lab works out how much a tiny change would affect this
batch’s loss. This sensitivity is its **gradient**. The optimiser uses the
gradients and its history to adjust the weights, then training tries the next batch.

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

The rule for the penalty is called **cross-entropy**. For the probability `p` given
to the actual next token, it uses `−ln(p)`, where `ln` is the natural logarithm.
For the two guesses above, `−ln(0.5) ≈ 0.69` and `−ln(0.01) ≈ 4.61`.
With `V` possible tokens, equal chances give a loss of `ln(V)`.
Fresh weights can give unequal chances. A loss of 1.5 corresponds to a uniform
choice among about 4.5 possibilities.

In the code below, `B` is the number of stretches in a batch (`batch_size`),
`T` is the number of token positions per stretch (`block_size`), and `N` is
the number of tokens in the training split. The targets are shifted along one
token. This example shows random starts.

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

In Runs, choose a step in the loss table or use the chart's arrow keys. **See the
weights and gradients for that step** opens the matching layer readings. The
gradient came from the preceding training update. An update can have a recorded
batch loss without a layer evaluation. At that step, the layer table is
unavailable. Try two recorded steps for one parameter and check the loss on the
held-back split alongside its weight and gradient readings.

Under a GPT run's loss chart, **What this loss measures** puts ln V for the run's own
vocabulary (the loss of a uniform guess, calculated) beside the first losses the run
recorded, and points to the [embedding lab](../embedding-training.md), which trains
with a different loss: a contrastive loss over cosine scores divided by a temperature.
Below it, **Turn the loss back into a chance** takes the latest validation loss `L` and
works out `e^−L`, the geometric mean of the probabilities the model gave the true next
tokens on the held-back windows, and `e^L`, the perplexity.

**Runs**, a run's page:

- **Loss** shows each step's batch as a faint line and the two split evaluations as
  lines with dots. The dashed `ln V` line gives the uniform reference. Try the log
  scale to read changes at low losses.
- **Gradient norm before clipping** uses a dashed line for a positive clipping limit.
  A spike records a larger norm. Use the batch and loss readings to investigate why.
- **Weights and gradients, layer by layer**: each parameter tensor's weight and gradient
  norm at every evaluation, and histograms of its numbers.
- **Gradients by layer**, only for a run started with **Record gradients by layer** on
  (it is off by default): the size of each layer's gradient after every update, drawn
  beside the loss. [What it records and what it costs](../read-training-measurements.md#gradients-by-layer-live).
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
