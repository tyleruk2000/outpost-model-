### Task 23: Examples and attention in plain NumPy

**Files:** Create `examples/{README.md,train_tiny.py,sample.py,read_attention.py,logit_lens.py,one_training_step.py,train_bpe.py,score_text.py,attention_numpy.py}`, `docs/concepts/attention-in-numpy.md`, `server/tests/test_examples.py`.

- Each script: under about 60 lines with comments, runnable as `cd server && uv run python ../examples/<name>.py` with no arguments (it uses the built-in sample text and a temporary data folder, and takes seconds), printing what it did. `train_tiny.py` trains in about 30 lines of its own using the lab's `GPT`, tokeniser and `training_step`.
- `attention_numpy.py`: loads a checkpoint's weights into NumPy arrays and computes one whole block (layer norm, attention with the causal mask, MLP with GELU written out, residual adds) and the final unembedding with arrays only, printing the top next tokens; no `torch` import after the weights are exported. The concept guide walks through it beside the PyTorch code.

- [ ] **Step 1: Failing tests:** every example runs with exit code 0 in under 30 s and prints non-empty output; `attention_numpy`'s logits match the PyTorch model's (1e-4) and the module's source contains no `torch.` use after the export function; the examples README lists every script.
- [ ] **Step 2:** Run, fail, write, pass. Commit.

