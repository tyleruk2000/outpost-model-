# Classic models: learning that is not a neural network

Not every model is a neural network. Logistic regression, decision trees, gradient
boosting, k-means and least squares learn from a table of numbers, are quick to fit on
one CPU and can be read box by box or weight by weight. This guide follows them through
the lab's **Classic models** screen, where they answer one question about your own text
beside the lab's count model and a GPT you trained.

[Open Classic models](http://127.0.0.1:8321/classic).

## The question

At each position in the text: **will the next piece start a new word?** A piece starts a
word when its text begins with a space, a tab or a new line. A character or whole-word
tokeniser has the space as a piece of its own; a byte-pair tokeniser usually joins it to
the front of the word (" the"). Either way the answer is the same for the same text, so
every model, whatever its tokeniser, can be asked it and scored on it.

```mermaid
flowchart LR
  A[Saved count model's token IDs] --> B[Table: five numbers and a 0 or 1 per position]
  B --> C[Logistic regression]
  B --> D[Decision trees]
  B --> E[Gradient boosting]
  A --> F[Count model: sum of word-start chances]
  A --> G[GPT: sum of word-start chances]
  C & D & E & F & G --> H[Same 128 held-back rows, same log loss]
```

The picture: the count model's IDs become a table; three models learn from the table;
the count model and the GPT answer the same question from their own next-piece chances;
all are scored on the same held-back rows.

## The table

**Supervised learning** means learning from examples whose answers are known. Here an
example is a position in the training text, the answer (the **target**) is 1 if the next
piece starts a word and 0 if not, and the **features** are five numbers about the pieces
*before* the position (`server/modellab/classic/table.py`):

| Column | What it counts |
|---|---|
| Pieces since the last word start | Counting the previous piece; stops at 20 |
| Characters in the previous piece | Its length |
| Previous piece starts a word | 1 or 0 |
| Previous piece ends in a letter | 1 or 0 |
| Previous piece ends in punctuation | One of `. , ; : ! ? ) " '` |

A token ID is not used as a number: ID 40 is not "more" than ID 3, and a weight times
an ID would be meaningless. No column looks at the piece being asked about; a test
changes that piece and checks the features do not move.

Worked example from the authored fixture `the cat sat. a hat on a mat`, a character per
piece. Position 3 is the space after `the`: no word start has been seen yet, so three
pieces count; the previous piece `e` is one character, does not start a word, ends in a
letter, is not punctuation. Its row is `3, 1, 0, 1, 0` and its target is 1. Position 4
(`c`) follows the space, which starts a word, so its first column resets to 1.

The rows come from a saved count model: the screen reopens its original training and
held-back IDs and checks them against its fingerprints, exactly as **Score N-gram**
does. At most the first 50,000 training positions become rows. The held-back rows are
positions 1 to 128 of the validation split, the positions Score N-gram uses.

## Logistic regression

Score = bias + Σ weight × standardised value; chance of yes = 1 ÷ (1 + e^(−score)), the
**sigmoid**. Each column is **standardised** first (its training mean subtracted,
divided by its spread) so every weight is "what one typical step in this column adds to
the score". Training starts every weight at 0, so every chance is 50% and the log loss
is ln 2 ≈ 0.693, then takes 400 full-batch gradient descent steps at learning rate 1:
the gradient of a row's log loss with respect to its score is (chance − answer), so a
weight moves by −1 × the average of (chance − answer) × its standardised column.

Worked by hand (a test checks it): two rows with values 0 and 2 (mean 1, spread 1, so
standardised −1 and +1) and answers 0 and 1. Both chances start at 0.5; the weight's
gradient is (−1 × 0.5 + 1 × −0.5) ÷ 2 = −0.5, so one step sets it to 0.5, and the loss
falls from ln 2 to ln(1 + e^(−0.5)) ≈ 0.474.

On a character tokeniser every piece is one character, so "characters in the previous
piece" never varies: its standardised value is always 0 and its weight stays exactly 0.
The screen shows that. A logistic regression's score is a straight-line sum, so it
cannot say "a short word if the last word start was a space, a long one otherwise" in
one weight; trees can.

scikit-learn calls it "a linear model for classification rather than regression" and
applies regularisation by default; the lab's version has none. Source: scikit-learn user
guide, [linear models](https://scikit-learn.org/stable/modules/linear_model.html).

## Decision trees

A tree asks a yes-or-no question about one column ("pieces since the last word start ≤
2.5?"), sends rows left on yes and right on no, and asks again on each side
(`server/modellab/classic/tree.py`). At each box it tries every column and every cut
halfway between two neighbouring values seen in training, and keeps the cut that lowers
the training log loss most: a box of n rows with share s of yes costs n × H(s) nats,
H(s) = −(s ln s + (1 − s) ln(1 − s)). It stops at the depth limit, at a box whose rows
all agree, or when no cut helps. scikit-learn's trees are CART, and with the entropy
criterion they minimise the same log loss. Source: scikit-learn user guide,
[decision trees](https://scikit-learn.org/stable/modules/tree.html).

A **leaf** answers (yes rows + 1) ÷ (rows + 2): one imagined yes and one imagined no, as
the count model adds a smoothing amount, so a leaf that saw only "no" never calls a
"yes" impossible (which would make the held-back log loss infinite). scikit-learn's
leaves answer the plain share; this is one way the lab's version differs.

Worked by hand (a test checks it): values 1, 2, 3, 4 with answers 0, 0, 1, 1. Before,
4 × ln 2 ≈ 2.773 nats; the cut at 2.5 leaves two pure sides costing 0, a gain of all
2.773. The leaves answer (0 + 1) ÷ (2 + 2) = 25% and (2 + 1) ÷ (2 + 2) = 75%.

The screen fits depths 1 to 6 at once, so changing the depth only redraws. The keyboard
outline beside the drawing follows the tree pattern: up and down move box by box, left
to the parent, right to the yes side.

## Gradient boosting

Every row starts at the log-odds of the training share of yes. Each round turns scores
into chances, computes answer − chance for each row (the negative gradient of the log
loss), grows a small regression tree that groups rows with similar misses (cut by
squared error), and adds 0.1 × the tree's leaf number to every row's score
(`server/modellab/classic/boosting.py`). A leaf's number is Σ(answer − chance) ÷
Σ chance × (1 − chance), one Newton step; scikit-learn computes the same ratio for the
log loss, with the same guard that a leaf with no curvature gets 0. Source:
scikit-learn 1.5.2 source, `sklearn/ensemble/_gb.py`, the log-loss leaf update ("Make a
single Newton-Raphson step").

Worked by hand (a test checks it): answers 0, 0, 0, 1 for values 1 to 4. Start: share
1/4, score ln(1/3), every chance 0.25, misses −0.25, −0.25, −0.25, 0.75. The best cut is
3.5. Left leaf: −0.75 ÷ (3 × 0.1875) = −4/3; right leaf: 0.75 ÷ 0.1875 = 4. After the
round, the last row's score is ln(1/3) + 0.1 × 4.

The learning rate 0.1 and the default depth 3 are scikit-learn's defaults for
`GradientBoostingClassifier`, whose default is 100 trees; the lab defaults to 50.
Source: [scikit-learn API reference](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html)
(version 1.9.1 when opened). Gradient boosting is Friedman's method; the scikit-learn
guide calls gradient-boosted trees "an excellent model for both regression and
classification, in particular for tabular data". Source: scikit-learn user guide,
[ensembles](https://scikit-learn.org/stable/modules/ensemble.html), citing Friedman,
"Greedy function approximation: a gradient boosting machine" (2001), which was not
opened for this guide.

## Comparing them

Each model gives each held-back position a chance of yes and a chance of no. The count
model and the GPT predict a whole next piece; their chance of yes is the sum of the
chances they give every vocabulary entry that starts a word, and their chance of no the
sum over the others (each summed directly, so neither rounds to zero). For the count
model that sum is (Σ counts of word-start IDs + α × S) ÷ (row total + α × V), with S
word-start IDs out of V (`server/modellab/classic/scoring.py`). A test checks it equals
adding up the model's own probabilities one ID at a time.

Every model is then scored with the **log loss**, −ln(chance given to what happened),
averaged over the same rows: cross-entropy with two outcomes. These numbers compare with
each other, not with a GPT's training loss over the whole vocabulary. "Training share
only" gives every row the training share of yes; a model that does not beat it has
learned nothing useful for this question. 128 rows is a small test: one row more or less
right moves accuracy by 0.8 points.

## K-means clustering

Clustering has no answers: it groups rows that lie close together. The Clusters view
groups a saved GPT step's token embedding rows (one row of learned numbers per
vocabulary piece) (`server/modellab/classic/kmeans.py`). Starting centres are chosen by
k-means++ from seed 0 (the first at random, each next with chance in proportion to its
squared distance from those already chosen); then every row goes to its nearest centre
and every centre moves to its rows' mean, until no row changes. **Inertia**, the sum of
squared distances to the centres, never rises within a run, so the loop ends, but at a
local best that depends on the start. Worked by hand (a test checks it): rows 0, 1, 10,
11 with k = 2 settle on centres 0.5 and 10.5, inertia 4 × 0.25 = 1.

The view also groups the run's step 0 rows, the random numbers training started from,
when the run kept them. Whatever a cluster seems to mean is your reading, not a
measurement: the random rows form clusters too. The map squashes the rows onto their two
directions of widest spread (principal component analysis); dots close on the map can be
far apart in the full space. scikit-learn describes the same algorithm and notes that
inertia "is not a normalized metric" and that k-means may converge to a local minimum.
Source: scikit-learn user guide, [clustering](https://scikit-learn.org/stable/modules/clustering.html),
citing Arthur and Vassilvitskii, "k-means++: the advantages of careful seeding" (2007).

## Linear regression on run timings

The Run timings view predicts a number: milliseconds per training step, the median of
every step time a GPT run recorded. Least squares fits time ≈ b + w₁ × millions of
parameters + w₂ × thousands of tokens per batch by solving the normal equations
XᵀX w = Xᵀy (`server/modellab/classic/linear.py`). Every fourth run, in the order made,
is held back. The view waits for eight runs on one device, and refuses a fit when a
column never varies or copies another (there is then no single answer). Worked by hand
(a test checks it): points (0, 1), (1, 2), (2, 2) give [[3, 3], [3, 5]] (b, w) = (5, 6),
so b = 7/6 and w = 0.5. scikit-learn's `LinearRegression` minimises the same residual
sum of squares and warns that correlated features make the estimate "highly sensitive to
random errors". Source: scikit-learn user guide, [linear models](https://scikit-learn.org/stable/modules/linear_model.html).

## Measured on this computer

Single measurements on 6 December 2026, on an arm64 Mac running macOS 15.6.1 with
Python 3.15.2 and NumPy 2.5.5, through the lab's own API on a review data folder seeded
with the authored "Review hen story" text. One CPU thread (`MODELLAB_THREADS=1`).

**Character tokeniser, trigram count model, GPT run of 120 steps (2 layers, 32 wide,
context 64).** 6,128 training rows, 1,269 of them yes; 128 held-back rows, 29 yes. The
whole fit job, GPT included, took 0.3 s.

| Model | Held-back log loss (nats per row) | Right |
|---|---|---|
| Training share only | 0.536 | 77.3% |
| Logistic regression | 0.365 | 80.5% |
| Decision tree, depth 3 | 0.315 | 84.4% |
| Decision tree, depth 6 | 0.304 | 84.4% |
| Gradient boosting, 50 trees of depth 3 | 0.307 | 84.4% |
| Trigram count model | 0.209 | 93.0% |
| GPT, step 120 | 0.322 | 84.4% |

The trigram sees the last two characters by name, and in this repetitive story they
nearly decide whether a space follows; the five columns cannot name a character. The
small GPT, after 120 steps, did no better than the trees here.

**Byte-pair tokeniser (300 entries), bigram count model, no GPT.** 2,753 training rows,
1,269 yes; 128 held-back rows, 60 yes; 41 of the 300 entries start a word. The fit job took 0.14 s.

| Model | Held-back log loss | Right |
|---|---|---|
| Training share only | 0.691 | 53.1% |
| Logistic regression | 0.501 | 77.3% |
| Decision tree, depth 6 | 0.430 | 79.7% |
| Gradient boosting, 50 trees of depth 3 | 0.422 | 81.3% |
| Bigram count model | 0.710 | 53.1% |

A poor result, explained: the bigram is worse than the training share. Its smoothing
amount 1 is added to all 300 entries in every row, and most rows of this 2,754-token
text were seen only a few times, so the smoothing outweighs the counts; it answered "no"
for every held-back row.

**k-means** on that GPT's 30 embedding rows (32 numbers each) at step 120, k from 2 to
12: inertia fell from 5.68 to 2.34 overall but rose from k = 9 (3.11) to k = 10 (3.16),
one start per k having settled in a worse grouping. The step 0 rows, being small random
numbers, had inertia 0.38 at k = 2.

**Run timings.** Ten GPT runs on the CPU (the two seeded runs, the Tiny laboratory run
and seven 40-step runs of 1 to 4 layers, widths 32 to 96, batches of 2 to 16 windows),
8 used to fit and 2 held back. Fitted: 0.579 ms + 9.08 ms per million parameters +
6.99 ms per thousand tokens per batch. On the held-back runs it missed by 1.59 ms on
average, against 1.62 ms for always guessing the mean: almost no better. A 4-layer run
with few parameters was slower than its size predicts; the layer count, which this
surface leaves out, matters on its own at these sizes.

**Speed of the hand-written code.** On 50,000 rows of a character table (README text):
logistic regression 0.42 s, the six trees together 0.13 s, 200 boosting rounds of depth
4 5.72 s, in one Python process.

## How it is done in real work, and how the lab differs

Production libraries bin each column into at most a few hundred bins before searching
for cuts, use many threads and handle missing values; scikit-learn says its
histogram-based estimators "can be orders of magnitude faster" than the exact ones when
there are tens of thousands of samples or more (source: scikit-learn user guide,
[ensembles](https://scikit-learn.org/stable/modules/ensemble.html)). XGBoost, which
describes itself as "used widely by data scientists to achieve state-of-the-art results
on many machine learning challenges", adds a sparsity-aware split search and an
approximate one (source: Chen and Guestrin, [XGBoost: A Scalable Tree Boosting
System](https://arxiv.org/abs/1603.02754), 2016). The lab's code is exact, single-threaded,
has no regularisation and caps the table at 50,000 rows, so that every step can be read.

Grinsztajn, Oyallon and Varoquaux found that "tree-based models remain state-of-the-art
on medium-sized data" (about 10,000 samples) on their tabular benchmarks (source: "Why do
tree-based models still outperform deep learning on typical tabular data?",
[arXiv:2207.08815](https://arxiv.org/abs/2207.08815), 2022). Text is different: its
meaning is in long sequences of pieces, which a table of five hand-chosen columns cannot
hold and a sequence model can learn.

## Check it outside the app

[`examples/classic_models/`](../../examples/classic_models/README.md) runs the same
fixtures through scikit-learn and compares the results with the lab's code. scikit-learn
is not installed on this computer, so its test skips and says so.

## See it

[Classic models](http://127.0.0.1:8321/classic): fit on a saved count model, follow one
held-back row through every model. [Clusters](http://127.0.0.1:8321/classic/clusters)
and [Run timings](http://127.0.0.1:8321/classic/timings) are the other two views.

## Read it

- [`server/modellab/classic/table.py`](../../server/modellab/classic/table.py), excerpt `classic_table`: the five columns and the target.
- [`server/modellab/classic/logistic.py`](../../server/modellab/classic/logistic.py), excerpt `classic_logistic`: gradient descent on the log loss.
- [`server/modellab/classic/tree.py`](../../server/modellab/classic/tree.py), excerpt `classic_split`: every cut of a column scored at once.
- [`server/modellab/classic/tree.py`](../../server/modellab/classic/tree.py), excerpt `classic_tree`: growing the tree.
- [`server/modellab/classic/boosting.py`](../../server/modellab/classic/boosting.py), excerpt `classic_boosting`: the rounds and their Newton leaves.
- [`server/modellab/classic/scoring.py`](../../server/modellab/classic/scoring.py), excerpt `classic_ngram_word_start`: the count model's chance of a word start.
- [`server/modellab/classic/kmeans.py`](../../server/modellab/classic/kmeans.py), excerpt `classic_kmeans`: assign, move, repeat.
- [`server/modellab/classic/linear.py`](../../server/modellab/classic/linear.py), excerpt `classic_linear`: the normal equations.
