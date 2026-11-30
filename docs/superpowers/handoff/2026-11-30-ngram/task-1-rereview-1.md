# Task 1 correction 1 independent review

## Finding verdicts

1. **Greedy continuation can pick the less probable token. Addressed.** `server/modellab/ngram/core.py:295` computes the scores in float64. For alpha at least 1, `:299` uses `log1p(count / alpha)`, an equivalent score shifted by the same constant for each token. It preserves the ordering in the original `alpha=1e15` reproduction. The branch at `:302` avoids overflow from dividing by tiny alpha. `server/tests/test_ngram_core.py:191` checks the winning ID and both probabilities with the full vocabulary and with top-k 1.
2. **The shared sampler uses a float32 random draw for float64 n-gram probabilities. Addressed.** `server/modellab/ngram/core.py:308` opts into a float64 draw. `server/modellab/model/sampling.py:117` makes that control keyword-only and defaults to `None`, which preserves the GPT call at `:266`. `server/tests/test_ngram_core.py:202` exercises a real seeded n-gram draw. `server/tests/test_sampling.py:87` checks the default draw and `:95` verifies a real float64 draw can land in a probability interval about `1e-9` wide between float32 grid points. An independent probe compared the previous expression and the new default under float32 and float64 PyTorch defaults. The selected IDs and generator state matched for both defaults.

## New breakage in the fix diff

None. All five workspace file hashes matched the frozen manifest. The implementer reports the expected three failing cases before the fix and 78 passing cases in the final focused run. The corrected benchmark table matches the three local generation logs. Its largest measured stream was 689,466 framed bytes and its slowest 4,096-draw case took 0.893460 seconds. [Correction evidence](task-1-report.md#review-correction-1)

## Out-of-scope observations

None.

## Verdict

**Fix round approved.** Both findings are addressed. The fix introduces no new issues.
