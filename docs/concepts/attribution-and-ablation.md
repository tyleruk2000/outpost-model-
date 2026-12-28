# Attribution and ablation

## The idea

A transformer block normally adds its attention and MLP output to a running
vector called the [residual stream](residual-stream.md). **Direct attribution**
splits a particular next-token score into the contributions of those additions.
**Ablation** runs the same prompt with a head, MLP or block switched off. It
measures how that change affects the output, including changes it causes in
later layers.

```mermaid
flowchart TD
  accTitle: Two ways to inspect one prompt
  A[Saved checkpoint and chosen prompt] --> B[Usual forward pass]
  A --> C[Forward pass with a part switched off]
  B --> D[Split the final scores into direct contributions]
  B --> E[Compare original and changed odds]
  C --> E
```

Attribution reads out additions from the usual forward pass. Ablation asks the
model to do the full calculation again with the selected change.

## The arithmetic

At one token position, write the contributions as rows of `vectors (N, C)`, where
`N` counts the embedding, the projected heads, the attention biases and the MLPs in
the decomposition. The final residual stream is their sum. First apply the
linear part of the final normalisation to each row, using the **same measured
scale** from the whole residual vector. With layer normalisation on, subtract
each row’s mean, divide by the saved forward pass’s final spread and multiply by
the learned normalisation weights. Then multiply by the transposed unembedding
`(C, V)` for vocabulary size `V`.

```text
normalised parts (N, C) @ unembedding transpose (C, V) -> scores (N, V)
scores[:, candidate].sum() + bias_logits[candidate] -> whole-model candidate score
```

The final norm’s bias is projected once. The total agrees with the original
logit up to floating-point precision. The **Push less the average token’s**
view subtracts each row’s mean over `V` from that part’s push on the candidate.
It highlights pushes away from a common shift. Softmax gives the same odds if
you add exactly the same amount to every logit.

During ablation the edited forward pass recomputes normalisation and the later
blocks. Its odds come from the new logits. Subtracting a head’s direct bar from
the original candidate logit skips these changes.

## See it

Open [Explore](http://127.0.0.1:8321/explore), pick a saved checkpoint and prompt
and find **Which parts made the answer**. Choose a candidate, try **Push on its
score**, and compare the sum of the signed bars and bias with the reported score.

Keep the prompt, position and checkpoint fixed. Switch off one head under
**Switch parts off** and compare the original and changed odds. Turn the head
back on and repeat for another head. Try both head modes if you selected heads.
**Zero** removes the selected head’s output before projection. **Mean** replaces
its output at every position with its own average over the prompt. This edit can
use information from later positions, so it serves as an inspection experiment.
Look at the active mode in the panel before comparing. Which head has
a bigger direct bar? Which one changes your chosen token’s probability more?
**Reproduce this** can replay the original attribution or the edited pass.

## Patching, the next step

The direct bars are a reading of one forward pass: what a part adds straight to a
score, not whether the answer depends on it. Ablation asks whether a part is needed
at all on this prompt. [Activation patching](activation-patching.md) asks a third
question: run the model on two prompts that differ in one fact, copy one vector from
the first run into the second, and measure how much of the first answer's margin
comes back. A head can be needed (switching it off lowers the margin) and still carry
none of what differs between the two prompts (copying it restores nothing).
**Swap one activation** (`/intervene`), linked from **Switch parts off**, sets the two
side by side for every head.

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `block`, shows where branch outputs add to the stream.
- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `unembed`, maps the final stream to logits.
- [`attribute`](../../server/modellab/inspect/attribution.py) assembles the raw and mean-centred contributions.
- [`Ablation`](../../server/modellab/model/edits.py) carries the switches into a forward pass.

## Common misunderstandings

- A strong attention weight says where the head gathered values. The values,
  output projection and later blocks all affect the result.
- Direct bars add to a logit after including the bias. Probabilities depend on
  the whole vocabulary, so there is no matching sum of independent probabilities.
- An ablation measures an intervention on this prompt and checkpoint. It can have
  a different effect on another prompt. The saved weights stay intact.
