# Terminal encoder walkthrough and architecture review

**Terminal walkthrough approved.** All original corrections are resolved. The README now distinguishes the inspected question and its coordinate from the checkpoint sampler's independently chosen training batch. It accurately says the exported file contains both calculations. Evaluation, passage inspection and replay are shown as separate actions. The batch, run storage and full-rank versus displayed rows descriptions remain correct. The rendered chapter now links directly to the whitelisted `scratch.py` source.

**Architecture.** The checkpoint contents and verification, saved observations and refresh event, GPT measurement separation, capped inspection slot, per-request private evidence acknowledgement, exact-revision rechecks, clone replay, explicit final evaluation and manual-text catalogue exception match the current API and implementation. Three small wording refinements follow.

- `docs/architecture.md:85`–`:86` says the tokeniser is fitted on “eligible training text only.” The eligibility filter applies to questions. Every train-split passage contributes its full text to fitting, including passages never used for weight updates. Use “Its character table is fitted on full training passages and eligible training questions.” This matches `server/modellab/training/embedding.py:128`–`:151`.
- `docs/architecture.md:110`–`:111` can narrow “standalone callers” to “standalone train and resume calls in the same process.” The in-process guard wraps worker ownership for both operations and uses the canonical root. It is separate from the requirement to keep another process out of the working folder. See `server/modellab/lab.py:219`–`:255` and `:279`–`:300`.
- Optional precision for the same paragraph group is “Available train and validation rank observations are saved with the weights,” since a saved bundle can lack a validation split. The next paragraph already states that missing observations stay unavailable.

The scoped Git whitespace check passed. This was a source and prose review. No CLI recipe, owner data or product edits were involved.
