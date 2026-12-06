# Classic models checked against scikit-learn

The lab's [Classic models](../../docs/concepts/classic-models.md) are written by hand in
NumPy (`server/modellab/classic/`), so every step can be read. This folder checks them
against [scikit-learn](https://scikit-learn.org/stable/), an open-source library
that implements the same models, on the same tables. scikit-learn is a dependency of this folder
only; the lab's server never imports it (a test refuses it in the teaching code).

## Run it

From this folder (`uv sync` downloads scikit-learn and NumPy into a `.venv` here):

```bash
uv sync
uv run python compare.py            # uses the lab's README as the text
uv run python compare.py notes.txt  # or any UTF-8 text file
uv run pytest test_agreement.py
```

`compare.py` reads the text one character per piece, builds the same five-column table
as the Classic models screen (the first 90% for training, the next 128 positions held
back), and fits each model twice: once with the lab's code and once with scikit-learn.

## What must agree, and why not exactly

| Model | scikit-learn | Tolerance |
|---|---|---|
| Logistic regression | `LogisticRegression(penalty=None)` on the same standardised columns | 0.01 nats: the lab stops after 400 gradient steps, scikit-learn solves to convergence |
| Decision tree, depth 3 | `DecisionTreeClassifier(criterion="entropy")` | mean gap in leaf share under 0.02: equally good cuts may be chosen differently; the lab's leaves also add one yes and one no, so raw shares are compared |
| Gradient boosting, 50 trees of depth 3 | `GradientBoostingClassifier(learning_rate=0.1)` | 0.01 nats |
| k-means, k = 4 | `KMeans(init=<the lab's k-means++ centres>, n_init=1)` | the same inertia: both run Lloyd's algorithm from the same start |
| Least squares, on seeded random points | `LinearRegression` | the same intercept to one part in a million |

## Status on this computer

scikit-learn was not installed anywhere on this Mac when this folder was written
(6 December 2026), and nothing was downloaded, so `test_agreement.py` skips with that
reason and the tolerances above have not yet been run. Run `uv sync` once to check them.
There is no `uv.lock` yet for the same reason.
