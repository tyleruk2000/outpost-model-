# Following one token

## The idea

A saved checkpoint holds the model’s learned tables. Give it a prompt and it runs a
**forward pass**, using those tables to calculate a list of possible next tokens at
each position. The **Walkthrough** pauses at each operation so you can see the actual
inputs and output for a selected position. It uses the saved weights on the CPU in
evaluation mode, with dropout disabled.

There are two positions to keep straight. Select a token to see what the model
computes **at** that position. The final scores there are for the token that would
come **after** it.

```mermaid
flowchart TD
  accTitle: One forward pass
  A[Token IDs and their positions] --> B[Embedding vectors]
  B --> C[Attention mixes values from visible positions]
  C --> D[MLP transforms each position]
  D --> E[Repeat through the blocks]
  E --> F[One score per vocabulary token]
  F --> G[Next-token probabilities]
```

The token and position tables start one stream per position. Attention draws on
other visible positions. The MLP works on each position separately. The last block’s
output is read out as scores and softmax turns the scores into probabilities.

## The arithmetic

For a single prompt, `B = 1`, `T` is the number of retained tokens, `C` is model width,
`H` is the number of attention heads, `D = C / H`, and `V` is vocabulary size. The
shapes are the lengths along each axis of the arrays.

| Operation | Actual array | What to follow at position `p` |
| --- | --- | --- |
| Look up and add embeddings | `tok (1, T, C)`, `pos (T, C)`, `x (1, T, C)` | The row for the token ID, the row for its position if enabled, then their sum. |
| Normalise for attention | `h (1, T, C)` | The position’s mean and spread, then the learned scale and bias, when layer normalisation is on. |
| Make queries, keys and values | `q, k, v`, each `(1, H, T, D)` | One query, key and value, each of length `D`, for the selected head. |
| Score and mix | `scores, pattern (1, H, T, T)`, `out (1, H, T, D)` | Compare the selected query with every key, divide by `√D`, mask later positions if enabled, and take a weighted sum of values. |
| Join heads and project | `joined, attn_out (1, T, C)` | Join all head outputs side by side before the projection, even though the previous view focused on one head. |
| Run the MLP if enabled | `up, active (1, T, 4C)`, `down (1, T, C)` | Widen this position’s vector, apply GELU, then project back. |
| Read out | `logits, probs (V,)` at this position | Apply the final normalisation if enabled, the output projection, then softmax at temperature 1 over the whole vocabulary. |

The attention and MLP outputs normally add to the running stream. The experiment
that switches off residual connections replaces the stream at those points. The
Walkthrough follows the saved model’s architecture and omits operations that are
disabled.

## See it

Open [Explore](http://127.0.0.1:8321/explore), select a saved GPT step, enter a short
prompt with several tokens and open **Walkthrough**. Press **Next step** to follow
the embedding, attention and readout. Inspect **In** and **Out** to see the values.
If the prompt was shortened to the context, use the displayed token strip to see
which positions the model received. In the final panels, the listed candidates are
the leading entries of a distribution over all `V` tokens.

![Walkthrough step 4 of 32 from a saved Tiny run, showing the input and output of the first block's layer normalisation.](../screenshots/walkthrough-desktop.png)

Keep the checkpoint and selected position fixed. Change the head, then compare
the attention weights for that position. How much changes in the selected head’s
view, and why do the final whole-model odds stay the same? Try **Reproduce this**
for the same selected values in a local Python example.

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `embeddings`, looks up the token and position rows.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `attention`, computes all heads.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `block`, combines attention, the MLP and the stream.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `unembed`, makes vocabulary scores.
- [`trace` and `walkthrough`](../../server/modellab/inspect/trace.py) arrange real intermediate values in operation order.

## Common misunderstandings

- The selected head is a view of the calculation. Use [ablation](attribution-and-ablation.md)
  to switch a component off and make a different forward pass.
- With the causal mask on, a position can use only itself and earlier tokens.
  Changing a later token in a prompt that still fits the context leaves the earlier
  position’s calculation unchanged up to numerical precision.
- An embedding coordinate is one learned number. Its size alone cannot tell you
  which fact, word or grammatical rule the model will use.
