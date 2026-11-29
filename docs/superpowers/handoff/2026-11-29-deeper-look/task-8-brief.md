### Task 8: Surprise

**Files:** Create `inspect/surprise.py`; modify `inspect/routes.py`; tests `test_surprise.py`.

**Interfaces — produces:** `POST /api/inspect/surprise {run_id, step, text | ids, step2: int | null, run2: str | null}` → `{"tokens": [{"token": Token, "loss": float | null, "prob", "rank", "expected": Token}], "mean_loss", "windows": int, "stride": int, "truncated": bool, "second": [...same per token...] | null}`. The first token has `loss: null` (nothing to predict it from). Texts longer than the context are read in windows of `block_size` with stride `block_size // 2`, each token scored from the window that gives it the most context; limit 20,000 tokens (`text_too_long`, naming the limit). A second checkpoint must share the tokeniser (`tokeniser_mismatch`). Ability `surprise`.

- [ ] **Step 1: Failing tests:** `mean_loss` over a validation passage shorter than the context equals `F.cross_entropy` on it (1e-4); windowed scoring gives each token at least `block_size // 2` tokens of context once available; an unseen-character token has high loss and is reported, not an error; 20,001 tokens is refused; `second` differences are finite; a model's own greedy continuation scores lower mean loss than shuffled text.
- [ ] **Step 2:** Run, fail, implement, pass. Commit.

