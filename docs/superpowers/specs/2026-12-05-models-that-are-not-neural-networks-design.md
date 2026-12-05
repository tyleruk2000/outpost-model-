# Models that are not neural networks

Ticket `lab-4gh.1` (parent `lab-4gh`). Proposed 5 December 2026; needs the owner's agreement before building. The n-gram slice (`lab-4gh.1.1`) is shipped and is reused, not rebuilt.

## What the person will see and do

A new **Classic models** screen (`/classic`) with one question running through it: **will the next piece of text start a new word?** A piece "starts a word" when its decoded text begins with a space or newline, so the question works for character and byte-pair tokenisers alike.

1. Choose a prepared dataset and tokeniser (the same pickers as the N-gram lab). Choose **Build the table**. The lab shows the real table: one row per training position, columns `previous piece`, `piece before that`, `pieces since the last word start`, target `starts a word (0/1)`. The first 20 rows are shown with their source text.
2. **Logistic regression**: choose **Fit**. A loss curve, the learned weights as a bar chart and a confusion table on held-back rows.
3. **Decision tree**: choose a depth (1 to 6). The drawn tree shows each split, its row count and its share of positives; select a held-back row to follow its path.
4. **Gradient boosting**: choose rounds and depth. A chart shows training and held-back log loss after each added tree; select a round to see that tree and how it changed one row's score.
5. **Compare**: the same held-back positions scored by all three, by a saved n-gram model (its probability of a word-start piece, summed over those IDs) and by a saved GPT with the same tokeniser. One table: log loss, accuracy, fit time, model size in bytes.
6. **Clustering** (separate tab, no shared score): k-means on a saved GPT checkpoint's token embedding rows. Choose k; see each cluster's pieces, the within-cluster sum of squares for k = 2 to 12, and the same run on the step-0 (untrained) rows for contrast.
7. **Regression** (separate tab): predict milliseconds per training step from model size and tokens per batch, using the lab's own saved runs on this machine. A scatter of predicted against measured, residuals, and held-back runs.

## What they will learn

Supervised learning on a table; features and targets; logistic regression and least-squares linear regression; log loss (binary cross-entropy), the same loss the GPT uses restricted to two outcomes; decision trees (CART-style greedy splits); gradient boosting (each tree fits the gradient of the loss); k-means clustering and inertia; held-back evaluation; why trees remain common on tabular data and why a sequence model wins on text.

## What is real and measured

All fits, losses, accuracies, times and sizes are measured on this machine by the new server code. The n-gram and GPT probabilities come from the existing scorers in `server/modellab/ngram/evaluation.py` (`score_targets`, `score_gpt_targets`). Regression rows come from saved runs' recorded timings (`server/modellab/training/timing.py`); with fewer than eight runs the tab says so and offers no fit. Cluster meaning is interpretation and is labelled as such. Nothing is fixed teaching data except an authored 27-letter fixture used in tests.

## How it is done in real work, and where the lab's small version differs

scikit-learn's user guide sections on linear models, decision trees, ensembles and k-means; XGBoost ("XGBoost: A Scalable Tree Boosting System", Chen and Guestrin, 2016); Friedman, "Greedy function approximation: a gradient boosting machine" (2001); Grinsztajn et al., "Why do tree-based models still outperform deep learning on typical tabular data?" (2022). All four: to verify before building. The lab's versions are hand-written in NumPy, exact rather than histogram-based, single-threaded and capped in size; production libraries bin features, use many threads and handle missing values.

## What exists already

`server/modellab/ngram/` (fit, store, held-back scoring, limits), `web/src/features/ngram/` (`NgramLab.tsx`, `HeldBackScores.tsx`), `server/modellab/inspect/checkpoint_tensors.py` (reading checkpoint rows), `docs/concepts/ngram-baseline.md`, `examples/ngram_baseline.py`, `docs/adding-a-model-kind.md` (these are not `ModelKind`s: they do not train through the run worker).

## What will be built

1. Server `server/modellab/classic/`: `table.py` (build the table from encoded IDs; limits like `ngram/limits.py`), `logistic.py`, `tree.py`, `boosting.py`, `kmeans.py`, `linear.py`, all NumPy with docstrings and shape comments, added to the no-black-boxes check. Tests: each against hand-calculated values on the authored fixture.
2. Routes under `/api/classic` as cancellable tasks with progress events; comparison reuses the n-gram scorers. Tests with the `lab` fixture.
3. Web `web/src/features/classic/`: one component per step above, loading, empty and error states, keyboard tree navigation, 390 px layout. Vitest per component.
4. `examples/classic_models/`: its own uv project with scikit-learn, reading a table the lab exports as CSV, printing the same metrics; a test that both agree within a stated tolerance.
5. Concept guide, glossary entries, Guides catalogue entry.

## Out of scope

Random forests, support vector machines, neural network on the table, GPU, hyperparameter search, any dataset download.

## Risks and decisions for the owner

- **Hand-written NumPy in the lab, libraries only in `examples/`?** Recommended: yes; this keeps the no-black-boxes rule and the library run proves the hand-written one.
- **Add XGBoost as well as scikit-learn to the examples?** Recommended: scikit-learn only at first (one download, licence to verify); XGBoost later if wanted.
- **The word-start question as the shared target?** Recommended: yes; it gives every model the same objective on the same positions, so the comparison is fair.
- **Regression on the owner's own run timings?** Recommended: yes, with an honest "not enough runs" state rather than an authored table.

## Needs the Mac's model files?

No. It uses datasets, tokenisers and GPT checkpoints the lab trains itself.
