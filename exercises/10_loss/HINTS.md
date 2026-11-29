# Next-token loss

1. Imagine the model gave the correct token probability 1/2. The penalty for that prediction is −ln(1/2), about 0.693. A larger probability gives a smaller penalty.
2. Each row of V scores has exactly one target id. The training batch has already paired each row with the id that followed its input token.
3. Combine the batch and time dimensions into B × T rows and flatten the targets in the same order. PyTorch's `cross_entropy` accepts raw scores, computes the log probabilities stably and averages the target penalties.

On **Runs**, open **One step** from a GPT checkpoint. Under **Forward**, compare the losses at individual positions with the loss over the batch. [Runs screen](../../docs/walkthrough.md#4-runs-watching-it-learn) · [Concept guide on loss and gradients](../../docs/concepts/loss-and-gradients.md)

Read `next_token_loss`, called at the end of `GPT.forward`. [GPT source](../../server/modellab/model/gpt.py)
