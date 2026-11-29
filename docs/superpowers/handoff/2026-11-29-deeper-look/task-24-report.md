# Task 24 — Build-it-yourself exercises

Status: implemented, UNREVIEWED.

The twelve numbered lessons in `exercises/` each have a starter function, a behaviour test file, and graded hints linking to a concept guide, an app screen and the relevant lab source. The local pytest configuration lets the learner run one lesson or collect all twelve identically named test files together. The default mode loads the learner's functions. `EXERCISE_SOLUTIONS=lab` loads the reference adapters.

The assembly script calls all twelve answers. It applies one pair merge to the character IDs, trains a two-block model with two heads per block for twenty CPU updates on the bundled text, samples from the trained model, then expands the merged ID before decoding. The guide distinguishes that single merge from the byte-first BPE used by the app. Where GPT performs an operation inline, the reference adapter expresses it as an exercise function. A comparison checks the assembled forward pass, loss and every parameter gradient against GPT on the same weights.

## Evidence

- Before integration, `test_exercises.py` failed on duplicate test filenames, missing hints and a missing answer loader. The original failure was captured before adding the exercise-local pytest configuration.
- `cd server && uv run pytest tests/test_exercises.py tests/test_docs.py -q`: 26 passed in 7.50 seconds. All 33 learner checks failed at their intended `NotImplementedError` with the supplied stubs. All 33 passed in lab mode. The tests verify hints link to concept guides and instrument the final script to check that every supplied answer runs.
- `cd server && EXERCISE_SOLUTIONS=lab uv run python ../exercises/train_model.py`: completed all 20 steps and sampled a continuation. The measured batch losses were 4.0878 at step 1 and 3.0007 at step 20. Those steps used different batches.
- No open design questions.

## Full gates

- `cd server && uv run pytest`: 1,287 passed, 15 slow tests deselected in 255.81 seconds, above the 240-second target. The tightened five exercise integration cases also passed in 8.51 seconds.
- `cd web && pnpm test && pnpm typecheck && pnpm build`: 682 tests passed in 61 files, type check and production build passed.
- `pnpm --dir e2e exec playwright test --trace off`: 3 passed in 27.4 seconds.
