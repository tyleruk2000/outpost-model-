# Attention in plain NumPy

Run this from the repository root to see which characters a small model scores highest after
`"The "`. The example trains on the built-in text in a temporary folder, opens its saved
checkpoint, and reads the prompt using one block with two attention heads.

```bash
cd server
uv run python ../examples/attention_numpy.py
```

Read `numpy_logits` alongside the lab's GPT. Both compute one score for every possible
next token at every position. The example reads a single prompt, so its arrays leave out
the batch dimension that appears first in the model. [NumPy example](../../examples/attention_numpy.py) · [PyTorch model](../../server/modellab/model/gpt.py)

The forward pass uses evaluation mode, with dropout off. It reads the saved output
weights whether they are tied to the token table or trained separately. Choose a
one-block GPT with position embeddings, the causal mask, residual connections, layer
norms and the MLP enabled. The script names the setting to change if a checkpoint
omits one of these parts.

## Follow one token through the block

Here `T` is the number of prompt tokens, `C` the width of a token's vector, `H` the
number of heads, `D = C / H` the width of a head, and `V` the vocabulary size.

| Stage in the GPT | What the NumPy arrays do |
| --- | --- |
| Token and position embeddings | Look up a row in the token table for each id and add the position rows in order. Row `i` of the resulting `(T, C)` residual stream now describes the token at position `i`. |
| `Block.ln_1` | For each row separately, subtract its mean and divide by the square root of its variance plus `1e-5`. That small addition keeps the division defined even if the row is constant. Multiply each feature by its learned scale and add its learned bias. |
| `CausalSelfAttention.qkv` | Multiply by the transposed weight matrix and add the bias to produce `(T, 3C)`. Split it into queries, keys and values, then split each token's features across heads. Each of the three arrays now has shape `(H, T, D)`. |
| Scores and mask in `CausalSelfAttention.forward` | For each head, row `i` scores its query against every key. Divide each dot product by `√D` to account for head width. Set columns after `i` to minus infinity so future tokens receive zero weight. |
| Softmax and value mix | Subtract the largest score in each row before taking exponentials to prevent overflow. Divide by the row sum of those exponentials. The weights now sum to one across keys. Multiply by the values to gather one weighted sum of shape `(D,)` for each head and query. |
| Attention projection and first residual add | Put the heads side by side to get `(T, C)`. Apply the learned projection that mixes their outputs and add the result to the stream that entered the block. |
| `Block.ln_2` and `MLP.forward` | Normalise the updated stream, then widen each row to `4C` features. GELU bends each value `z` using `0.5 × z × (1 + erf(z / √2))`. The script applies Python's error function to each array element. Project back to width `C` and add the result to the stream. |
| `GPT.unembed` | Normalise the final stream and multiply by the transposed output weights. Each row of the resulting `(T, V)` array holds the vocabulary scores for the token following that position. |

The script takes the last row and prints its five highest scores as logits beside the
characters they belong to. The largest logit also gives the largest next-token probability,
because softmax preserves their order.

## Try a different prompt

Change a character near the end of `prompt` and print `pattern[0]` inside `numpy_logits`.
Read across a row to see where the first head gathered its values. The first row must
give weight one to the first token, its only allowed key. Later rows can spread their
weight over more positions. Changing a later character leaves the earlier rows alone
when you use the same weights. Explore's **Attention** panel shows this same pattern
for the run and prompt you select. Its **Layer 0, head 0** is the first block’s array at head index 0 (the screen counts layers and heads from 0, as the code does). [Attention guide](attention.md)

The parity test passes the same ids and trained weights to both versions and compares
every logit with an absolute tolerance of `0.0001`. On a CPU run with the prompt
`the cat`, the largest difference across the 7 positions and 57 vocabulary entries was
about `0.00000095`. [Example tests](../../server/tests/test_examples.py)
