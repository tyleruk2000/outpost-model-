# One attention head

1. Make one row for each token asking a question, and one column for each token it might look at. Each cell compares the row's query with the column's key. Keep the sequences in the batch separate.
2. Transpose the last two dimensions of the keys for the matrix product with the queries. Divide by the square root of the head width. If the caller supplied a mask, apply it to these scores.
3. Softmax over the last dimension makes each query's row sum to one. Multiplying those rows by the values gives one weighted sum per query. Return the sums and the weights, in that order.

In **Explore → Attention**, open one head to see its rows and columns. When the forward pass applies the causal mask, every future token receives zero weight, even with freshly initialised weights. You supply that mask in exercise 5. [Explore walkthrough](../../docs/walkthrough.md#5-explore-inside-one-checkpoint) · [Concept guide on attention](../../docs/concepts/attention.md)

For the lab's answer, read `attention_scores`, then follow `pattern` and `out` in `CausalSelfAttention.forward`. The lab adds a head dimension to do the same calculation for several heads at once. [GPT source](../../server/modellab/model/gpt.py)
