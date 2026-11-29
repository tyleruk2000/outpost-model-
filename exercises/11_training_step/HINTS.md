# One training step

1. The optimiser holds the weights it will update. What does it need to know about this batch before it can move them?
2. PyTorch adds new gradients to any already stored. Clear them at the start of the step, run the model on the inputs and call the supplied loss function with the scores and targets.
3. Call `backward()` on that scalar tensor and then `step()` on the optimiser. The loss from the forward pass is the value to report. Use `.item()` to return it as a Python number.

On **Runs**, open **One step** from a GPT checkpoint. Follow one weight through the backward pass and update, then compare the two measurements of the same batch. [Runs screen](../../docs/walkthrough.md#4-runs-watching-it-learn) · [Concept guide on the optimiser and learning rate](../../docs/concepts/optimiser-and-learning-rate.md)

Read `compute_gradients` and `update_weights`. The exercise uses the learning rate already set on its optimiser and leaves out the lab's gradient clipping. [Training loop source](../../server/modellab/training/loop.py)
