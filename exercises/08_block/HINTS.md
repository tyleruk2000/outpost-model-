# One block

1. Imagine the attention and feed-forward functions both return zeros. Which path could carry the input all the way to the output in that case?
2. Normalise a copy of the stream for attention to read. Add the attention result back to the original stream.
3. After the first addition, use the **updated** stream twice. Its normalised values go into the feed-forward layer, and its original values at this stage receive the second addition.

In **Explore → Walkthrough**, open a block on a GPT checkpoint with residual connections. Follow the attention addition and then the MLP addition for the same token. [Residual stream guide](../../docs/concepts/residual-stream.md) · [Explore screen guide](../../docs/walkthrough.md#5-explore-inside-one-checkpoint)

For the lab's answer, follow `Block.forward` with the residual connections and MLP switched on and dropout set to zero. [Model source](../../server/modellab/model/gpt.py)
