# Causal mask

1. Draw a square with query tokens down the side and key tokens across the top. In row zero, which key can the first token read? In row one, which two keys can it read?
2. Compare column numbers with row numbers. The boundary includes the diagonal because the token at the current position is already known.
3. A zero score would still get some weight under softmax. Fill each forbidden score with minus infinity. One square of true/false values works across every batch and head.

In **Explore → Attention**, open one head on a checkpoint trained with the causal mask. Find the diagonal and the holes above it. [Attention guide](../../docs/concepts/attention.md) · [Explore screen guide](../../docs/walkthrough.md#5-explore-inside-one-checkpoint)

For the lab's answer, read the causal mask inside `CausalSelfAttention.forward`. Its offset is zero for this exercise. [Model source](../../server/modellab/model/gpt.py)
