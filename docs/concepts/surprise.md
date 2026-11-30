# Surprise

## The idea

Surprise asks how much probability a checkpoint assigned to the tokens that
actually came next in a text. A common continuation may receive high probability
and low surprise. A different spelling, unusual wording or a longer prefix may
change it. The screen scores the text you supplied, including tokens the model
would seldom generate on its own.

```mermaid
flowchart TD
  accTitle: Scoring a supplied continuation
  A[Tokenise the text] --> B[Form overlapping context windows]
  B --> C[Predict the next token at each position]
  C --> D[Look up the actual following token]
  D --> E[Show its probability and surprise]
```

The model’s prediction comes from the available prefix. The following token
supplies the ID to look up in that prediction. With the causal mask on, the
prediction cannot look ahead to that ID.

## The arithmetic

Each window gives `logits (T, V)`, with `T` positions in the window and `V` vocabulary
tokens. For each scored position `i`, take the row one step before it, in the
window chosen for that position. Then look up the actual ID.

```text
log_probs = log_softmax(logits_for_targets, axis = vocabulary)  (n, V)
surprise  = -log_probs[row, actual_next_token_id]                (n,)
prob      = exp(-surprise)                                      (n,)
```

Here `n` is the number of scored targets. The first token has no previous position
in this text, so it has no score. For long texts the lab opens windows of the
model’s context length with about half overlap, and a final window ending at the
end of the text. Each target is scored once, using the earliest window that holds
it so it gets the most available left context among those windows. The table
reports how many earlier tokens that window supplied.

The resulting negative log probability is in **nats** because the logarithm is
natural. Less probability means more surprise. Equal odds across `V` tokens give
`ln(V)` nats per target. The mean over the scored tokens is the same kind of
cross-entropy used in training, with this screen’s text and windows.

## See it

Open [Explore → Surprise](http://127.0.0.1:8321/explore?panel=surprise).
The default is the opening of the stored validation split, up to 512
characters. When the run’s dataset is unavailable because it is missing,
the screen selects the prompt and explains why. Use the training opening,
the prompt or **Score this text** for a passage of your own. Select a high
bar and read its actual token, probability, rank and the model’s first guess.
Change the prefix while keeping the ending intact, then score again. Did the
tokeniser keep the same pieces at the end? If it did, how did the changed
context affect the same target?

![Measured surprise after the first token of a short passage, with the mean and uniform reference marked.](../screenshots/surprise-desktop.png)

Compare two saved steps of one run on exactly the same text. Which targets become
less surprising? Use the same tokeniser for a token-by-token comparison. A
training opening measures familiar text. Compare it with the validation opening
under the same checkpoint, then try a separate passage for a broader check.
**Reproduce this** scores the chosen
text outside the interface using the same lab calculation.

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `loss`, contains the training counterpart to this lookup and mean.
- [`score_text` and `surprise`](../../server/modellab/inspect/surprise.py) assign windows, compute log probabilities and record ranks.

## Common misunderstandings

- A high bar means the actual token had low probability in that context. It
  cannot tell you whether the text is true, original or well written.
- A rank tells you how many candidates were ahead. It gives no size for the
  difference in odds.
- Different tokenisers can assign very different numbers of targets to the same
  passage. Their losses per token have different denominators.
- The uniform line is a reference distribution. A result below it on one passage
  tells you how that passage scored against the reference. Use several held-out
  passages and an appropriate task evaluation to test a broader claim.
