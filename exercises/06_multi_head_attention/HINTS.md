# Multi-head attention

1. Apply the supplied `qkv` layer once per token. Its first C outputs are queries for **all** heads, its next C are keys and its final C are values.
2. With C = 6 and three heads, head zero takes numbers 0 and 1 of each group. Head one takes 2 and 3. Keep all the positions and batches when you take these slices.
3. The supplied head returns two things. Take its gathered values, put each head's D numbers beside the previous head's values along the last axis, then use the supplied projection to mix those C numbers.

In **Explore → Attention**, choose one position and open two heads in the same layer. Each has its own pattern for gathering values. [Attention guide](../../docs/concepts/attention.md) · [Explore screen guide](../../docs/walkthrough.md#5-explore-inside-one-checkpoint)

For the lab's answer, read `CausalSelfAttention.forward`. It computes all heads together along an extra head axis, then joins them in head order. [Model source](../../server/modellab/model/gpt.py)
