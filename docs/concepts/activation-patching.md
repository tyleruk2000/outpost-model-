# Activation patching: swap one activation and watch the answer

Readings of a model, such as how different two runs are at one place or what a probe can
read there, line up with an answer. They do not show that the answer depends on that place.
**Activation patching** is an intervention. In the form this lab uses: run the model on two
prompts that differ in one fact, then run the second prompt again with one vector copied in
from the first run, at one place, and measure how much of the first answer comes back. The
method grew out of causal mediation analysis (Vig and others, 2020); it is also called causal
tracing (Meng and others, 2022) and, in work on causal abstraction, an interchange
intervention (Geiger and others, 2021). The outside work is listed at the end, with the date it was read. This guide
follows what **Swap one activation** (`/intervene`, under Look closer) does, and what the
lab's own runs showed.

## What the lab's own runs showed

On 28 December 2026 the lab trained its copying task through Train on the processor of a
computer with 12 cores, three seeds of each form, all on the Tiny preset (2 layers, 2
heads, 64 wide) with the lesson's suggestion, and averaged each run over 50 pairs it
writes. These are six runs of one task at one size; another seed, another size or another
computer may give other maps.

| Form | Seed | Validation loss | Written pairs usable | Head restoring most on average |
| --- | --- | --- | --- | --- |
| Fixed | 0 | 1.676 | 50 of 50 | block 0 head 1, 1.003 |
| Fixed | 1 | 1.714 | 50 of 50 | block 1 head 1, 1.052 |
| Fixed | 2 | 1.672 | 50 of 50 | block 1 head 1, 1.066 |
| Varying | 0 | 1.924 | 50 of 50 | block 1 head 1, 1.004 |
| Varying | 1 | 1.902 | 50 of 50 | block 1 head 1, 0.996 |
| Varying | 2 | 1.916 | 50 of 50 | block 1 head 1, 1.003 |

Fixed form, seeds 0, 1 and 2 (50, 50 and 50 of 50 written pairs usable), averaged over the usable pairs: in seed 0 the one position where copying the residual stream restores 0.5 or more moved from 4 to 12 inside block 0; in seeds 1 and 2 no block has one such position before it and a different one after it.
In fixed seeds 1 and 2, after block 0 the largest mean share is 0.243 and 0.289, spread
over letter 8, the bar and the first two copied letters; after block 1 the last position
restores 1.000.

Varying form, seeds 0, 1 and 2 (50, 50 and 50 of 50 written pairs usable), averaged over the usable pairs: in seeds 0, 1 and 2 the one position where copying the residual stream restores 0.5 or more moved from 4 to 12 inside block 1.

In the fixed form, the head whose output, copied at every position, restores most on average: seed 0, block 0 head 1 (1.003); seed 1, block 1 head 1 (1.052); seed 2, block 1 head 1 (1.066).

In the varying form, the head whose output, copied at every position, restores most on average: seed 0, block 1 head 1 (1.004); seed 1, block 1 head 1 (0.996); seed 2, block 1 head 1 (1.003).

So, on these written pairs, copying worked at different places in different seeds of the
fixed form, and at the same places in all three seeds of the varying form. That is where
these six runs needed the clean vector on these pairs; it is not a description of how a
model copies, and it names no part of the model as the one that does.

On fixed form seed 0's map of the pair the lab writes, switching off block 0 head 0 by mean ablation takes the clean margin from 9.521 to −0.073, yet copying that head's output from the clean run restores −0.004. Switching a head off and copying its output answer different questions.

In every run a linear probe named the changed letter in every test pair at the letter's own
position, after the embeddings and after each block, and after the last block at the last
position. Its control, the same probe trained on shuffled
labels, read at most 0.058.
Chance is 1 in 26 (0.038). A probe that names the letter shows it can be read there by a
straight cut through the vectors, not that the model uses it there.

## The idea

A **clean prompt** gives the answer being studied; a **corrupted prompt** differs from it
in one fact and gives another answer. Both must have the same number of tokens, because a
patch copies a vector from one position to the same position of the other run. Not every
study writes a second prompt: some corrupt the first by adding noise to some of its token
embeddings (Meng and others, 2022), and one comparison found that the choice of corruption,
and of score, can change where an effect is found (Zhang and Nanda, 2023).

```mermaid
flowchart LR
  accTitle: Three runs of one saved model
  A[Clean prompt] --> B[Clean run: every vector kept]
  C[Corrupted prompt] --> D[Corrupted run]
  C --> E[Corrupted run again]
  B -- one vector at one place --> E
  E --> F[How much of the clean answer came back]
```

A **site** is one place a vector can be read or replaced: the residual stream after the
embeddings or after a block, what a block's attention or MLP added, or one head's output,
at one position. Each map on the page is one patched run per site.

## The arithmetic

The score of an answer is its logit at the last position of the prompt. The **logit
difference** (margin) of a run is the clean answer's score minus the corrupted answer's.
For a patched run, the **restored share** is

```text
(margin(patched) − margin(corrupted)) ÷ (margin(clean) − margin(corrupted))
```

The margin is the score that Wang and others (2022) used on GPT-2 small, and the one
Heimersheim and Nanda (2024) say they trust most.
0 means the patch changed nothing; 1 means the clean answer's margin came back in full.
Above 1, the patched run's margin is larger than the clean run's; below 0, it is further
from the clean answer than the corrupted run's. The page prints three decimals and marks a
share above 1 or below −1 with a symbol, because the colour stops at the end of the scale.

The denominator is the margin gap. When the model barely tells the two answers apart it is
a tiny number, and every share becomes a ratio of two tiny numbers that looks like
structure. So the lab refuses a pair whose gap is under 1.0: a gap of 1.0 means the ratio of
the two answers' probabilities changes by a factor of e (about 2.7) between the prompts.
It also refuses a pair whose clean answer is not the model's top token, and two prompts of
different lengths, and it allows 2 to 32 positions. More than 3 changed tokens is a caution,
not a refusal: the map then mixes their effects.

Shares do not add up. Patching two places together can restore more or less than their two
shares added, so the page never sums a row.

## It differs here, but does it matter here?

Beside the residual stream's map the page draws how different the two runs' vectors are at
each site, ‖clean − corrupted‖ ÷ ‖clean‖. A site can differ by 0.05 or more and still restore
under 0.05 when copied. Copying clean into corrupted shows whether one vector is enough to
bring the answer back, not whether anything reads it, so for at most two such sites the lab
also copies the corrupted vector into the clean run. Only when both directions move the
margin by less than 0.05 of the gap does the page say the answer does not depend on that
vector, for this pair. Heimersheim and Nanda (2024) call the first direction denoising and the
second noising: denoising shows whether a vector is enough to bring the answer back, noising
whether it is needed to keep it. One vector at a time, denoising misses parts that only work
together and noising misses parts that back each other up, so each direction can miss a part
the other finds; and both say something about the prompts used, nothing outside them.

On a run trained on the lab's copying task, for a pair of the written pairs' shape, a third
map is a **linear probe** at every site: a small classifier trained on 1,500 other written
pairs to name the changed letter, scored on 400 more, beside the same probe trained on
shuffled labels (the control). A probe that names the letter at a site shows the letter is
linearly readable there. It does not show that the model uses it there (Belinkov, 2021);
copying the vector is what tests that. Hewitt and Liang (2019) proposed a control for a
narrower question, whether a probe's accuracy comes from the vectors or from what the probe
itself can memorise: a control task that gives each word type a fixed random label. The lab's
control is a different one, the same probe trained on its own pairs with their labels
shuffled. At the changed position itself the letter's own embedding is still in the residual
stream, carried by the residual connection, so a probe reads it there in any
model with residual connections, trained or not.

## Switching off is a different question

For each head the page also shows the clean run's margin with that head switched off by the
lab's own ablation, zero and mean, as Explore's **Switch parts off** does. Ablation asks
whether a part is needed at all; patching asks whether it carries what differs between the
two prompts. A head can be needed and carry none of the difference. The mean is over the
prompt's own positions, so a mean ablation can use later positions' outputs. Wang and others
(2022) used a mean in place of zeros, taken over a set of other prompts, and call zero an
arbitrary value; Heimersheim and Nanda (2024) call a dataset's mean slightly more principled
than zeros, since zero has no special meaning. The lab's mean over one prompt's own positions
is not that.

## The copying task

The lab writes a text whose second half can be predicted only from the first: each line is
some different random letters, a bar, and the same letters again, 20,000 lines. In the
fixed form every line has 8 letters; in the varying form 4 to 12. **Make the copying
dataset** makes the dataset and a character tokeniser of it, and links to Train with the
lesson's suggestion filled in: 2,000 updates for the fixed form and 6,000 for the varying
form, both at a learning rate of 0.001, every other setting Train's default (the Tiny
preset). The written pairs are a newline, 8 different letters, the bar and the first 3
again, 13 tokens, with the fourth letter changed; they begin with a newline because every
line the model trained on follows one.

## On a model trained on prose

The same day, the lab trained its Small preset (4 layers, 4 heads,
128 wide) on the built-in sample with a character tokeniser and Train's
defaults (500 updates at 0.001), to validation loss
1.984. Three pairs were written by hand, each with
one letter changed.

| Clean | Corrupted | Margin gap | Checks failed | Offered by the search |
| --- | --- | --- | --- | --- |
| the kettle full | the kettle fill | not measured | Two answers | “the kettle ful ”, gap 10.707 |
| You write the important number | You write the important nimber | 0.877 | The two answers are told apart | “You write the important numbev”, gap 8.388 |
| Being ready is not the same as | Being ready is not the sane as | 0.837 | The two answers are told apart | “Being ready is not the same ab”, gap 8.953 |

Of the 3 hand-written pairs, 0 passed every check; the search offered a corrupted prompt for 3 of their 3 clean prompts. “the kettle full” and “the kettle fill” both led to the same next
token, so there was nothing to restore; in the other two the model barely told the answers
apart. The search keeps a change only when it changes the model's top token at the last
position, and offers the one with the largest gap; all three changes it offered here were
of the last token itself. Mapped, the first of them (margin gap
10.707) restores 1.000 at the last position on every row of the residual stream and 0
elsewhere, which is true by construction: the last position is the only one that differs,
and it is where the scores are read. That map shows nothing about how the model reaches its
answer; it is here because it is what the search offered.

The search offers only its largest gap, which here was always a change of the last token. So the lab also checked every one-letter change of each clean prompt (a lower-case letter for another) at least 3 positions before its last: 101 of 1,325 passed every check (15 of 250 for “the kettle full”, 44 of 550 for “You write the important number” and 42 of 525 for “Being ready is not the same as”).

Mapped, the passing change with the largest gap, “the kettle full” against “the kettle qull” (position 11, margin gap 6.422): copying the residual stream restored 0.5 or more only at these sites: after embeddings, position 11 (1.000); after block 0, position 14 (0.904); after block 1, position 14 (0.938); after block 2, position 14 (1.010); after block 3, position 14 (1.000). So, for this one pair, inside block 0 the one position where copying restores 0.5 or more moved from 11 to 14. That is one pair on one run, chosen by its checks and not by its map; it is not a description of how the model reads prose.

## Where the method comes from

Where a sentence of this guide rests on outside work rather than on the lab's own runs, this is the work: each page was opened and the part named read on 29 December 2026. What each says is put in plain words, with at most a short phrase quoted; its results are its own, on its own models and tasks, not this lab's. The lab never opens these addresses itself.

- Vig, Gehrmann, Belinkov and others, [Causal Mediation Analysis for Interpreting Neural NLP: The Case of Gender Bias](https://arxiv.org/abs/2004.12265), 2020, arXiv 2004.12265 (expanded version); abstract, read 29 December 2026. Proposes causal mediation analysis to find which parts of a pretrained language model cause a behaviour (gender bias), looking at single neurons and attention heads, and splits the effect into a direct one and one that passes through those parts. Cited here for what activation patching is, and where the method comes from.
- Geiger, Lu, Icard and Potts, [Causal Abstractions of Neural Networks](https://arxiv.org/abs/2106.02997), 2021, NeurIPS 2021 (arXiv 2106.02997); abstract, read 29 December 2026. Uses “interchange interventions” to test whether a network's internal vectors play the causal part of the variables in a model of the task. Cited here for what activation patching is, and where the method comes from.
- Meng, Bau, Andonian and Belinkov, [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262), 2022, NeurIPS 2022 (arXiv 2202.05262); section 2.1, read 29 December 2026. Calls its method causal tracing and credits causal mediation analysis (Pearl; Vig and others). It makes three runs: a clean run of a factual prompt, a corrupted run with noise added to the subject's token embeddings, and the corrupted run again with one hidden state, at one token and one layer, set back to its clean value. It measures the correct answer's probability, mainly on GPT-2 XL. The corruption is noise, not a second prompt as on this page. Cited here for what activation patching is, and where the method comes from; a clean run, a corrupted run and a run of the corrupted prompt with one vector restored, on prompts of the same length.
- Zhang and Nanda, [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042), 2023, ICLR 2024 (arXiv 2309.16042); abstract, sections 1, 2.1 and 6, read 29 December 2026. Compares two ways of corrupting: noise added to the key tokens' embeddings, and replacing those tokens with similar ones of the same sequence length. It finds that the choice of corruption and of score can give different answers about where something happens, recommends replacing tokens where possible because noise puts the model off distribution, advises against probability as the score, and finds the logit difference convincing for locating. Cited here for a clean run, a corrupted run and a run of the corrupted prompt with one vector restored, on prompts of the same length; the margin (logit difference) as the score.
- Heimersheim and Nanda, [How to use and interpret activation patching](https://arxiv.org/abs/2404.15255), 2024, arXiv 2404.15255; sections 2.3 to 2.5, 3.2, 4 and 5, read 29 December 2026. Calls a clean-into-corrupted patch denoising and a corrupted-into-clean patch noising: denoising shows whether the patched activations were sufficient to restore the behaviour, noising whether they were necessary to keep it. Patched one at a time, denoising misses parts that only work together and noising misses parts that back each other up. Patching is “always based on prompt distributions” and says nothing outside them. The authors trust the logit difference most. Replacing activations with a dataset mean is “slightly more principled than zero ablating”, since zero has no special meaning, and patching tends to take the model less far from what it saw in training than ablation does. Cited here for what one patch in each direction shows, and that it shows it for these prompts only; the margin (logit difference) as the score; switching parts off, and a mean in place of zeros.
- Wang, Variengien, Conmy, Shlegeris and Steinhardt, [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](https://arxiv.org/abs/2211.00593), 2022, arXiv 2211.00593; sections 2 and 2.1, and its closing discussion, read 29 December 2026. Scores GPT-2 small by the logit difference between two names. To switch a part off it uses its mean over a reference set of prompts with the names replaced, not zeros, which it calls “an arbitrary value”: later parts may rely on a part's average output, and zeros gave noisy results. It leaves scaling the approach to larger models as a future challenge. Cited here for the margin (logit difference) as the score; switching parts off, and a mean in place of zeros.
- Hewitt and Liang, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368), 2019, EMNLP 2019 (arXiv 1909.03368); abstract, sections 1 and 2.3, read 29 December 2026. Asks whether a probe's high accuracy shows what the representation holds or that the probe has learnt the task itself. Its control task gives each word type a fixed random label; selectivity is the probe's accuracy on the real task minus its accuracy on the control. The lab's control is not that task: it shuffles the labels of its own training pairs. Cited here for a probe shows a fact can be read, not that the model uses it; its control.
- Belinkov, [Probing Classifiers: Promises, Shortcomings, and Advances](https://arxiv.org/abs/2102.12452), 2021, accepted to Computational Linguistics (arXiv 2102.12452); sections 4.1, 4.3 and 5, read 29 December 2026. A probe can show that a property lines up with a model's representations, not whether the model relies on it; interventions that change the representations are proposed to test use, and the studies that tried them reached different conclusions about whether probes find what the model uses. Cited here for a probe shows a fact can be read, not that the model uses it; its control.

## See it

Open [Swap one activation](http://127.0.0.1:8321/intervene) and choose a saved GPT. Write a
clean and a corrupted prompt, press **Check the pair**, and read each check with its
numbers. If the pair is refused for its gap, try **Suggest a corrupted prompt**: it tries
the 20 tokens the model scores highest at each position and offers the change with the
largest gap, if one reaches 1.0. Press **Patch every place** and choose cells by keyboard;
**Three runs** follows the chosen cell. Section 8 makes the copying dataset; on a run
trained on it, **Check a pair the lab writes** and **Average over 50 pairs**. Section 9
holds the lab's own recorded runs, saved maps and the code.

## Read it

- [`server/modellab/interventions/pairs.py`](../../server/modellab/interventions/pairs.py), excerpt `pair_checks`, refuses a pair a map would mislead on.
- [`server/modellab/interventions/hooks.py`](../../server/modellab/interventions/hooks.py), excerpt `patch_hooks`, copies one vector into a forward pass with PyTorch hooks on the model's own modules.
- [`server/modellab/interventions/metric.py`](../../server/modellab/interventions/metric.py), excerpt `restored_share`, works out the margin and the share.
- [`server/modellab/interventions/copying.py`](../../server/modellab/interventions/copying.py), excerpt `linear_probe`, trains the probe and its control.

## Common misunderstandings

- A patch that restores the answer shows what this run needs on these pairs. It is not a
  property of the model on every input, and another seed of the same training may need
  another place.
- A high probe accuracy shows the letter can be read at a site, not that the model uses it.
- A share of 1.000 at the embeddings of the only changed position, and at the last block's
  last position, is true by construction: the first makes the corrupted run the clean run,
  and the second copies the vector the scores are read from.
- A restored share is not a probability, and shares at different places do not add up.
