# Build a language model in twelve exercises

Start with [the character tokeniser](01_char_tokeniser/exercise.py). Each numbered folder
contains a function to write in `exercise.py`, worked examples in `test_exercise.py`
and three progressively more specific hints in `HINTS.md`. Each exercise runs on its own.
The [build-your-own guide](../docs/build-your-own.md) follows all twelve and points to
the matching screens and concept guides.

Run these commands from the repository root to try one exercise.

```bash
cd server
uv run pytest ../exercises/01_char_tokeniser
```

The starter raises `NotImplementedError`. Replace that line with your answer, keeping
the function name and arguments, then run the same command again. To see how the lab
performs on the same checks, run a single command with the reference answers enabled.

```bash
EXERCISE_SOLUTIONS=lab uv run pytest ../exercises/01_char_tokeniser
```

The setting applies only to that command. Once you have completed the twelve,
check them together and train on the bundled text, still from `server/`.

```bash
uv run pytest ../exercises
uv run python ../exercises/train_model.py
```

## Check the distributed starters

To check a fresh checkout or unpacked source archive before distributing it, run
this from `server/`. It verifies all twelve supplied function names and signatures
against the lab answers, then checks that every learner test reaches its own
unfinished function.

```bash
EXERCISE_CHECK_STARTERS=1 uv run pytest 'tests/test_exercises.py::test_exercise_suite[learner]'
```
