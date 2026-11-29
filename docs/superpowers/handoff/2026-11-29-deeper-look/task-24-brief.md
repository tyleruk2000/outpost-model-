### Task 24: Build-it-yourself exercises

**Files:** Create `exercises/{README.md,conftest.py}`, `exercises/NN_<name>/{exercise.py,test_exercise.py,HINTS.md}` for: `01_char_tokeniser`, `02_bpe_merge_step`, `03_embeddings`, `04_one_attention_head`, `05_causal_mask`, `06_multi_head_attention`, `07_mlp`, `08_block`, `09_full_model`, `10_loss`, `11_training_step`, `12_sampling`; `docs/build-your-own.md`; `server/tests/test_exercises.py`.

- Each `exercise.py` has the function or class to write with its signature, a docstring stating exactly what it must do with shapes, and `raise NotImplementedError`. Each `test_exercise.py` tests behaviour (shapes, a worked small example with known numbers, properties such as "rows sum to 1" and "an earlier output does not change when a later token changes"), not the lab's internals. `HINTS.md` gives graded hints and names the concept guide, the app screen and the lab file that is the answer.
- Run as `cd server && uv run pytest ../exercises/04_one_attention_head`. `conftest.py` lets `EXERCISE_SOLUTIONS=lab` substitute the lab's own implementation (through a small adapter per exercise in `exercises/solutions.py`).
- `docs/build-your-own.md`: the route through the twelve, what each teaches, and what to do afterwards (train your own model with your own pieces: a final script that assembles the person's twelve answers and trains on the sample text).

- [ ] **Step 1: Failing tests** (`test_exercises.py`): with the stubs every exercise's tests fail with `NotImplementedError` (not an import or collection error); with `EXERCISE_SOLUTIONS=lab` every exercise's tests pass; every exercise has a HINTS file naming a concept guide that exists; the final assembly script trains for 20 steps using the lab solutions.
- [ ] **Step 2:** Run, fail, write, pass. Commit.

