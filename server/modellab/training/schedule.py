"""The learning-rate schedule: how big a step the optimiser takes at each point in training."""

import math

# Where the cosine decay ends, as a fraction of the base learning rate. Decaying to a
# tenth rather than to zero lets the last steps still make some progress.
FINAL_FRACTION = 0.1


# [excerpt: lr_schedule]
def lr_at(step: int, *, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    """The learning rate after `step` optimiser updates: a linear warm-up, then cosine decay.

    - Warm-up: from 0 up to `base_lr` over the first `warmup_steps` updates. At the
      start the weights are random and the gradients large and inconsistent, and
      AdamW has not yet seen enough of them to scale its steps well. Big steps then
      can throw the model somewhere it never recovers from, so it starts gently.
    - Decay: from `base_lr` down to `base_lr * 0.1` by `total_steps`, along half a
      cosine wave. Large steps make fast progress early on; near the end, smaller
      steps let the weights settle into a low point instead of bouncing around it.
    """
    if step < warmup_steps:
        return base_lr * step / warmup_steps

    final_lr = base_lr * FINAL_FRACTION
    # How far through the decay we are, from 0 at the end of warm-up to 1 at the end.
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(progress, 1.0)
    # cos goes from 1 to -1 as progress goes from 0 to 1, so `shape` goes from 1 to 0:
    # flat at first, steepest in the middle, flat again at the end.
    shape = 0.5 * (1 + math.cos(math.pi * progress))
    return final_lr + (base_lr - final_lr) * shape


# [/excerpt]
