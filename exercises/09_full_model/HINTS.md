# The full model

1. What information belongs to each token before the first block runs? Your embedding function already supplies a vector for each id and its position.
2. Think of two blocks. If the second receives the original embeddings, it will miss everything the first block added. Keep the latest stream as you walk through the blocks.
3. After the last block, apply the final norm to each vector. The readout then turns its C numbers into V scores. Return a row for every position so training can use every prediction.

Open a GPT checkpoint in **Explore** and follow **Walkthrough** from the embeddings through the blocks to the vocabulary scores. [Explore screen](../../docs/walkthrough.md#5-explore-inside-one-checkpoint) · [Concept guide on the residual stream](../../docs/concepts/residual-stream.md)

Read the loop over blocks in `GPT.forward` and the two operations in `GPT.unembed`. [GPT source](../../server/modellab/model/gpt.py)
