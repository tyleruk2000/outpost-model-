# Add token and position embeddings

1. Imagine the same token appearing twice in one sequence. Which row would you take from each table at the first occurrence? What changes at the second?
2. Call the token table with all the ids at once. PyTorch looks up one row per id, turning a `(B, T)` batch into `(B, T, C)` vectors.
3. Make the positions with `torch.arange(T, device=ids.device)`. Looking them up gives a `(T, C)` result whose rows can be added to every sequence by broadcasting.

In **Explore → Embeddings**, put the same token at two positions and compare the token vector, position vector and sum. [Explore walkthrough](../../docs/walkthrough.md#5-explore-inside-one-checkpoint) · [Concept guide on embeddings](../../docs/concepts/embeddings.md)

For the lab's answer, read `embed_tokens`, which `GPT.forward` calls before applying dropout. [GPT source](../../server/modellab/model/gpt.py)
