# Task 23 — Examples and attention in plain NumPy

Status: implemented, UNREVIEWED.

The eight scripts in `examples/` run with the server's Python environment and no arguments. Each uses built-in sample text and a temporary folder. The examples train a one-block character model, sample text, read an attention row, apply the logit lens, take one optimiser step, train a byte-pair tokeniser and score a text. The last example reads a saved checkpoint and computes the complete one-block forward pass in arrays. The guide follows each operation alongside its counterpart in the GPT.

## Evidence

- Before implementation the example smoke tests failed because the scripts and README were absent. The numerical comparison and source-boundary tests failed because the NumPy module was absent.
- `cd server && uv run pytest tests/test_examples.py --durations=12 -q`: 11 passed in 23.94 seconds. The eight fresh interpreter runs took 1.80 to 4.54 seconds each. The tests require output, enforce the 30-second limit and verify the README lists the scripts.
- Compared all 399 logits for seven positions and a vocabulary of 57, using the same trained weights and token ids. The largest absolute difference was 0.000000954 against a tolerance of 0.0001. An additional manual check with three heads, untied output weights and nonzero biases gave a maximum difference below 0.00000018.
- The example explicitly requires one complete block with position embeddings, layer norms, causal masking, residual connections and an MLP. The calculation and measurements are for a CPU model. No open design questions.

## Full gates

- `cd server && uv run pytest`: 1,282 passed, 15 slow tests deselected in 254.78 seconds, above the 240-second target. The eight interpreter starts add real wall-clock time. Documentation tests were also rerun after the glossary edits (21 passed).
- `cd web && pnpm test && pnpm typecheck && pnpm build`: 682 tests passed in 61 files (91.13 seconds), type check and build passed.
- `pnpm --dir e2e exec playwright test --trace off`: 3 passed in 23.6 seconds.
