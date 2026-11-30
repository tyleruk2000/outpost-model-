# One training step

## The idea

Training is a loop. The model reads a batch, guesses the next token at every
position and computes a loss from the true next tokens. Backpropagation works out
how changing each weight would affect that loss near its present value. The
optimiser uses those gradients, its running averages and a learning rate to move
the weights. The next batch gets the changed model.

```mermaid
flowchart TD
  accTitle: One optimiser update
  A[Input windows and next-token targets] --> B[Forward pass]
  B --> C[Cross-entropy loss]
  C --> D[Backward pass and gradient clipping]
  D --> E[AdamW update]
  E --> F[Updated weights]
  F --> G[Measure the same batch again]
```

**One step** runs the lab’s training functions on a copy in memory. It also scores
the same batch after the update so you can see the change from that update.

## The arithmetic

`B` is the number of windows in a batch, `T` the tokens in each input window and
`V` the vocabulary size. `get_batch` returns `inputs (B, T)` and `targets (B, T)`.
Each target is the token one place to the right in the source window. See the
input and target rows side by side in the app.

1. The forward pass returns `logits (B, T, V)`. Cross-entropy reads the target
   probability in each row and takes its negative natural logarithm. It averages
   those `(B, T)` losses into one number for the batch.
2. `loss.backward()` uses the chain rule to send the effects of the loss backwards
   through the operations. A weight array stores a gradient of the same shape.
   For a single weight, the gradient says how steep the local change is.
3. The global gradient norm is the square root of the sum of squared gradient
   entries across all parameters. If clipping is enabled and the norm exceeds
   its limit, the lab scales the gradients together before the update.
4. AdamW updates a running average of gradients and one of squared gradients.
   For a selected weight, the displayed bias-corrected averages determine the
   gradient update, scaled by the learning rate. Where the weight’s group has
   weight decay, a separate term reduces the old weight in proportion to its
   value. The view shows both terms and the new weight.
5. The before and after comparison uses the same batch. If the training run uses
   dropout, the lab measures both sides of this particular comparison with dropout
   turned off. The backpropagation calculation still uses training-mode dropout.

See [loss and gradients](loss-and-gradients.md) and
[the optimiser and learning rate](optimiser-and-learning-rate.md) for the separate
sums.

## See it

Open a [run](http://127.0.0.1:8321/runs) and choose **One step**. Start from **Fresh
weights** or choose a full checkpoint. A snapshot carries the weights for
inspection and lacks the optimiser state needed to resume that saved step. The
view also needs the run’s dataset and tokeniser. Restore an archived run before
stepping it.

Move through the batch, forward pass, gradients, update and after panes. Pick a
weight and check the update with the numbers shown. Then press **Step again**.
Does the step number advance? Are the next batch’s positions the same? Try
**New batch** to reset the lesson’s start with a new batch seed and compare
the gradients. Use **Reproduce this** to get the current calculation as code.

## Read it

- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `get_batch`, builds a shifted set of target IDs.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `training_step`, clears gradients, computes new ones, clips them and updates weights.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `optimiser`, defines the AdamW weight groups.
- [`one_step`](../../server/modellab/training/one_step.py) reuses those operations and keeps the session in memory.

## Common misunderstandings

- One step updates on a batch of windows. An epoch is a pass through a dataset.
- A lower loss on the just-updated batch measures that batch. Use held-out
  validation data and task examples to check whether a change helps elsewhere.
- A large gradient and a large weight update can differ because of clipping,
  the optimiser’s running averages and weight decay.
- **Step again** changes the lesson’s working copy. To continue the saved training
  run, use the run’s **Carry on** control.
