# Task 13 report: Calibrate the experiments

Commit: `fd1b4a6` Experiments: calibrate every guided experiment against real runs

## What I implemented

- `scripts/calibrate_experiments.py`: trains each catalogue entry's baseline and variant with the
  lab's own `train_gpt`, using exactly `experiments.build_configs(entry, ...)` (Tiny + the entry's
  changes, 500 steps unless the entry says otherwise), on the built-in sample split as the lab
  splits it (`split_texts`), character tokeniser trained on the training split (57 chars), a
  1,024-token BPE for the byte-pair variant. Threads via `apply_torch_threads(torch_threads())`
  as the app does. Seeds 0, 1, 2. Runs shared between experiments (same config + seed) are
  trained once. Every run is saved to `docs/experiments-results.json` straight after it finishes
  (212 KB). Flags: `--only id[,id]`, `--resume`, `--report` (prints mean/range and each entry's
  check over the seeds, trains nothing), `--seeds`.
  Run as `cd server && uv run python ../scripts/calibrate_experiments.py ...`. I put it in the
  root `scripts/` directory next to `dev.sh`. That means the command needs `../scripts/` from
  `server/`, not the brief's literal `scripts/...`, because uv only finds the project from `server/`.
- Per-run numbers: final train/val loss, val loss per character, best val loss and step, rise from
  best, first-eval val loss, largest one-step rise (and its step) overall and in the first 100
  steps, gradient-norm max/median, share of steps over 1.0, share clipped, per-block gradient
  norms at the first and last eval, the eval curve, the first 100 step losses, the final sample and
  "word share" (share of sample words of 2+ letters that occur in the training text).
- `training/experiments.py`: every entry's `look_for` / `why` rewritten from the numbers. Each now
  has `measured = {"summary", "settings", "numbers": {metric: {"baseline": [mean, lo, hi],
  "variant": [...]}}, "check"}`. `check` is the effect that held in 3/3 seeds, in a small
  vocabulary the script and the test share (`ratio_above`, `diff_above`, `diff_below`, `close`,
  `baseline_above`, ...). I updated the module docstring and the `Experiment` type. `_entry` now
  takes `measured`.
- `kinds/gpt_kind.py`: the six Break it switches' `look_for` (and four `why`s) now match what was
  measured, with numbers.
- `server/tests/test_experiment_effects.py` (all `slow`): trains both runs of every entry on seed 0
  and asserts its `measured["check"]`. The test imports the script, so the metric definitions are
  the same. It also asserts that every entry has a check.
- `server/pyproject.toml`: registered the `slow` marker and set `addopts = "-m 'not slow'"`. A `-m`
  given on the command line replaces it.
- `server/tests/test_experiments.py`: `assert entry["measured"] is None` replaced by a structure
  check (keys, low ≤ mean ≤ high, known check ops).
- `docs/experiments.md`: how the numbers were made, the machine, a summary table of before and
  after, and one section per experiment (settings, numbers table, what happened, what the lab now
  says, why, the asserted threshold with the seed-0 values, rerun command). README links to it.

Machine: Intel Xeon Processor @ 2.30GHz (KVM, shared), 4 cores, 2 PyTorch threads (lab default,
`MODELLAB_THREADS` unset), torch 2.15.0+cpu, Python 3.13.18. A Tiny 500-step run takes about 14 s.
The longest run took about 60 s. The full calibration has 63 unique runs and took about 22 minutes
of training. I only checked that the losses are reproducible by seed. I made no claims about timings.

Note: on the sample's validation text, a model that knows only character frequencies scores 3.00. I
computed this and used it in the wording, because several variants stall exactly there.

## Per experiment (val loss = final validation loss, mean (lowest–highest) over seeds 0–2; B = baseline, V = variant)

1. **no_position: kept as specified, numbers added.** B 1.89 (1.89–1.90), V 2.26 (2.25–2.27). V levels off from step 250. Sample real-word share is 46% for B and 9% for V. Check: V > B × 1.1 (seed 0: 1.885 vs 2.268).
2. **no_causal_mask: reworded.** Old: "training loss expected to fall well below the baseline's, while its samples are worse". New: *both* training and validation losses fall to almost nothing (V val 0.06 (0.06–0.06) vs 1.89), mostly between steps 200 and 300, and the sample is almost all blank lines (199 newlines and one other character, in every seed). The why now says that validation is measured the same way, so the model can copy there too. Check: V val < B × 0.2 and V word share < B − 0.2 (seed 0: 1.885 vs 0.061; 0.463 vs 0.000).
3. **no_residual (6 layers): reworded.** Old: "loss expected to fall more slowly". New: V falls to about 3.0 by step 50 and stays there (3.00 (3.00–3.00) vs 1.92 (1.91–1.93)). At step 50 the first block's gradient is below 0.00001 without residuals and 0.29–0.61 with them. The new wording points to the run's "Weights and gradients" view. Switch wording dropped "more so the more layers there are", which I did not measure. Check: V > B + 0.5 (seed 0: 1.908 vs 2.999).
4. **no_layer_norm (lr 6e-3): reworded.** Old: "less steady, may break down". New: V did not break down in any seed. It learns more slowly: 3.00 vs 2.53 at step 50, ending 2.23 (2.22–2.24) vs 1.78 (1.77–1.79). Steadiness did not reliably differ: the largest one-step jumps were 0.52–1.28 for V and 0.15–0.86 for B. Check: V > B + 0.2 (seed 0: 1.789 vs 2.222).
5. **no_mlp: kept as specified, numbers added.** 2.34 (2.27–2.40) vs 1.89, with 41,664 vs 107,840 parameters. Each step takes about half the time. Check: V > B + 0.2 (seed 0: 1.885 vs 2.354).
6. **no_weight_tying: kept as specified, numbers added.** 1.90 (1.88–1.92) vs 1.89 (1.89–1.90). The largest difference across seeds was 0.03, and V was lower in one seed. V has 3,648 extra parameters (57 × 64). Check: |V − B| < 0.1 (seed 0: 1.885 vs 1.918).
7. **no_warmup (lr 6e-3): reworded.** Old: "a bump in the loss in its first steps that the baseline does not". The bump is not distinctive. The largest early jump was 0.29–0.87 without warm-up and 0.11–0.86 with it, because the warm-up baseline also jumps about 0.8 at step 18–19 in two seeds. What does hold: V stalls near 3.0 for much of its first 100 steps (val at step 50: 2.97 vs 2.53) and ends at 2.38 (2.34–2.42) vs 1.78. Check: V > B + 0.3 at the end and V > B + 0.2 at step 50 (seed 0: 1.789 vs 2.379; 2.528 vs 3.002).
8. **no_grad_clip: reworded.** Old: "may show occasional jumps … clipping may seldom act". Clipping acts on 73–74% of the baseline's steps, so "seldom" was false. On the loss, V was 2.09 / 1.89 / 2.12 against B 1.89 / 1.90 / 1.89: higher in two seeds out of three. The wording says "expect a little higher, but not every time". The loss effect does not hold 3/3, so the check asserts what does hold reliably: B's share of steps with gradient > 1.0 is above 0.5 (seed 0: 0.738).
9. **learning_rate_too_high (0.05): reworded.** Old: "jump about and stay well above, or break down". New: V falls fast, stalls near 3.0, and stays well above at 2.44 (2.10–2.61) vs 1.89. One seed had a single-step jump to 6.1. None broke down. Check: V > B + 0.1 (seed 0: 1.885 vs 2.606; the lowest seed's margin was 0.196).
10. **learning_rate_too_low: kept as specified, numbers added.** 2.75 (2.74–2.76) vs 1.89. Smooth: no rise larger than 0.09. Check: V > B + 0.5.
11. **one_head_or_four: kept as specified, numbers added.** One head 1.92 (1.91–1.93) vs four heads 1.90 (1.89–1.91). Four heads were lower in every seed, by 0.02–0.04. Check: |V − B| < 0.1. I did not assert that four is lower, because a 0.02 margin is too thin to assert.
12. **wide_or_deep: reworded.** The old text made no prediction. New: the wide model wins on loss (1.79 (1.79–1.80) vs 2.03 (2.01–2.07)) and on time (about 18 s vs 42 s here). Parameters: 214,016 vs 232,080. Check: V > B + 0.1 (seed 0: 1.790 vs 2.071).
13. **tiny_context: reworded.** Old: "loss ends higher, and samples lose the thread sooner". The loss part holds: 2.10 (2.06–2.13) vs 1.89. The samples part does not reliably show: real-word share was 24–39% for V and 37–54% for B, which overlap. The text now says the samples differ less than the loss suggests, and that the run is about 3× faster. `where` changed from samples to the loss chart. Check: V > B + 0.08 (seed 0: 1.885 vs 2.134).
14. **characters_or_byte_pairs: reworded.** Old: "compare samples; BPE run sees more text per step". New: on a text as small as the built-in sample (about 5,600 BPE tokens for a 1,024-token vocabulary), the BPE run learns the text by heart. Its training loss is 0.38, while its validation loss turns after step 100 and ends at 7.33 per token. Per character it is 2.45 (2.43–2.49) vs 1.89. Its samples are mostly real words (76%) with short phrases from the text, such as "Remember the tin opener." The text says a much larger dataset would make the comparison fairer. I did not generate a synthetic text, because the effect that does appear on the sample is clear and worth showing. Check: V per-char val > B + 0.25 and V val rise-from-best > 1.0 (seed 0: 1.885 vs 2.430; 2.302).
15. **overfitting: kept, reworded for the dataset.** Old: "choose a small dataset (a few paragraphs)". The built-in sample itself overfits. B's val loss reaches its lowest point of about 1.80 at steps 700–750, then rises to 2.23 (2.20–2.26) by 1,500. With dropout, val loss is still falling at 1,500 and ends at 1.80. Dropout reaches about the same lowest point, later, without the turn. I did not claim that dropout beats B's best. Check: B's val rise from its lowest > 0.2 and V < B − 0.2 at the end (seed 0: rise 0.432; 2.262 vs 1.824).

Dropped: none. No entry has `check: None`. no_grad_clip's loss effect is the one that did not hold 3/3, and its wording says so.

## Tests

- `cd server && uv run pytest -m slow tests/test_experiment_effects.py -q` → **16 passed in 449.79 s (7 m 30 s)**.
  After that run I made two small cosmetic edits to the test: I renamed the meta-test and made the
  failure message show only the checked metrics. I then re-ran
  `-m slow -k "has_a_check or no_mlp"` → 2 passed in 23.6 s.
- `cd server && uv run pytest -q` (full default suite, once, at the end) → **900 passed, 16 deselected in 127.22 s**.
  This is under the 180 s budget, and the slow tests are deselected. The controller's note said 859
  tests. The difference does not come from me: my only change to default-suite tests is an edited
  assertion in `test_experiments.py`. It probably comes from other tasks merged since.
- `uv run pytest -q tests/test_experiments.py tests/test_switches.py tests/test_docs.py` → 58 passed.
  The docs links check covers the new doc and the README link.
- `--report` confirms that every check holds in 3 of 3 seeds.

## Files changed

- `scripts/calibrate_experiments.py` (new)
- `docs/experiments.md` (new), `docs/experiments-results.json` (new, raw results)
- `server/tests/test_experiment_effects.py` (new, slow)
- `server/modellab/training/experiments.py`, `server/modellab/kinds/gpt_kind.py`
- `server/pyproject.toml`, `server/tests/test_experiments.py`, `README.md` (one doc link)

## Concerns

- `grad_clip`'s field text in `gpt_kind.py` (a normal field, not a switch, so outside this task's
  wording scope) says that clipping on almost every step is the "too low" case, and that "set high,
  clipping never happens". At the default of 1.0, Tiny clips about 74% of steps. Someone should
  revisit it, and perhaps the default.
- The `use_position` switch's why still uses "dog bites man" (a word-order example). It is
  conceptually true, but the measurements are at character level. I left it unchanged.
- The numbers are for the built-in sample and Tiny size. Every `look_for` says "On the built-in
  sample: …" so it stays honest when a learner chooses another dataset.
- The test imports the script from `scripts/` via `sys.path`. This keeps one definition of the
  metrics, but it is unusual.
- I did not push. CLAUDE.md's push rule is the other project's. The controller manages the branch
  and beads.

---

## Fix report, round 1 (commit `2d28398`)

Files touched, all by explicit path: `training/experiments.py`, `kinds/gpt_kind.py`,
`scripts/calibrate_experiments.py`, `docs/experiments.md`, `docs/experiments-results.json`, and
`server/tests/test_experiment{s,_effects}.py`. I did not touch `pyproject.toml`; another agent had
uncommitted edits in it.

**Reruns.** I added two recorded fields to the script. `val_loss_last_position` and
`val_loss_other_positions` are computed from the final checkpoint on the evaluation's own windows.
`grad_norm_max_step` is also recorded. I also added derived metrics: `best_val_loss_per_char`,
`first_block_grad_first_eval` and `last_block_grad_first_eval`. I reran
`--only no_causal_mask,tiny_context` (9 runs). The losses of the reused runs reproduced exactly:
1.8854 / 1.9021 / 1.8929 and 0.0608 / 0.0627 / 0.0598. tiny_context was recalibrated with 3 seeds.
I added the machine to every existing run in the results file; all of them came from this machine.

1. **no_residual why.** Old: only the gradient shrinks. New: two things go wrong, and this
   experiment cannot tell how much each matters. Going forwards, layers that replace the stream
   tend to blur every position towards the same vector, so the output stops depending on the input.
   This is known as rank collapse; it was not measured, but a loss of exactly 3.0 is what it would
   give. Going backwards, the gradient shrinks at each layer, and this was measured. New numbers:
   first block's gradient at step 50 is 0.0 against 0.29–0.61; last block's is 0.045–0.056 against
   0.070–0.083. The same change is in the `use_residual` switch.
2. **no_position why.** "eat"/"tea" became "spot"/"post", deciding what follows the t. Added: the
   causal mask gives indirect order hints ("the usual explanation" of why it reaches 2.26, against
   the 3.0 level). The `use_position` switch had "dog bites man"; it now uses the same pair and nuance.
3. **tiny_context.** Variant is now `{"block_size": 8, "batch_size": 256}`, so both runs learn from
   2,048 tokens per step. New numbers: val 1.86 (1.85–1.88) against 1.89 (1.89–1.90), lower in every
   seed by 0.01–0.05. Real-word share is 64% (58–69%) against 46% (37–54%). Train 1.74 against 1.79.
   Time is about equal (14.6 s against 14.7 s), so I dropped "three times as fast". I dropped
   "neither keeps a sentence going". Old look_for ("loss ends higher; samples differ less") → new
   ("At this size, very little … ends about the same or a little lower, with samples that have more
   real words"). One sentence keeps the old measurement: with batch 32 (an eighth of the text) it
   ended at 2.10. Those runs stay in the results file. The why marks "learns mostly spelling" as the
   usual reading, not measured, and "more varied batches" as one untested possibility. The old check
   (V > B + 0.08) now fails 0/3, as expected. New check: |V − B| val < 0.1 and V word share > B + 0.1.
   Seed 0: 1.885 against 1.876; 0.463 against 0.643.
4. **characters_or_byte_pairs.** Added best-per-character: 1.68 (1.67–1.70) at step 100 in every
   seed, against the character run's final 1.89. It is in the numbers, the look_for, the doc and the
   check (`best_val_loss_per_char` diff_below −0.1; smallest margin 0.19). I verified the figures:
   500 × 32 × 64 / 5,559 training tokens = 184 passes, against 1,024,000 / 17,802 = 57.5 for
   characters. Embedding parameters: 169,728 − 107,840 = 61,888 = (1,024 − 57) × 64. Tokens per
   character: 661 / 1,977 = 0.334. The why now cites about 180 passes and about 62,000 parameters;
   I removed "seen a handful of times".
5. **no_warmup why.** Old: "first gradients point in unreliable directions". New: AdamW moves every
   weight by about the learning rate whatever the gradient's size, and its running averages rest on
   a batch or two at first, so at full rate every weight jumps at once. The observed outcome is kept,
   with the first block's gradient at step 50 at 0.009–0.046 against 0.33–0.38, now added to the
   numbers.
6. **Untested causes.** no_layer_norm: "In a model this small the drift is not enough…" → "Why it
   did not break down was not tested: the warm-up and the gradient clipping, both on in these runs,
   may be what keeps it in hand." The slower learning is labelled "the usual explanation".
   no_grad_clip: I dropped "The first steps have the largest gradients…" and added "Why only some
   seeds ended higher without it was not tested."
7. **grad_clip field text.** It now uses the wording given, with the numbers: about 3 steps in 4
   clipped at 1.0; clipping off ended about 0.2 higher in 2 of 3 seeds. The default stays 1.0.

Minors:
- The machine is stored in each run, and the results file no longer has a top-level machine.
  `--out PATH` was added. The doc's rerun commands write to `/tmp/experiments.json`, and a "Running
  it again" section says what the default file replaces.
- wide_or_deep: "well under half" → "a little under half as long, on the machine these were measured
  on". Training loss is now 1.28 in both places. Added "Whether the deep one catches up with more
  steps was not tested."
- learning_rate_too_high: "stalls near 3.0 for a while, then creeps down, ending well above".
- overfitting: "at or near its lowest when the run ends".
- no_causal_mask: added, as measured, the variant's loss of 2.64 (2.57–2.71) at the last place of
  each window against 0.02 elsewhere; the baseline's last place is 1.94. Tied to generation, which
  always predicts at the last place. Also added to the check (last place V > B + 0.3).
- `test_every_entry_has_a_check` moved to `test_experiments.py` (default suite). New default test
  `test_every_measured_number_is_the_saved_runs` recomputes every `measured["numbers"]` from
  `docs/experiments-results.json` with the script's `measured_numbers` and checks they are equal.

**Tests.**
- `uv run pytest -q tests/test_experiments.py tests/test_switches.py tests/test_docs.py`: 60 passed.
- `--report`: every check holds in 3 of 3 seeds.
- `uv run pytest -m slow tests/test_experiment_effects.py -q`: **15 passed in 518.86 s**. That is 15
  rather than 16, because the meta-test moved to the default suite.
- `uv run pytest -q` (default suite, once): **973 passed, 2 failed, 15 deselected in 148.30 s**.
  The two failures are `test_source.py::test_every_required_name_resolves_to_code` and
  `test_dataset_builds.py::test_a_failed_dataset_can_be_retried_from_what_was_asked`. Both pass
  when re-run on their own (`tests/test_source.py tests/test_dataset_builds.py`: 42 passed). They
  are in code other agents were editing at the time, which was uncommitted (`source/excerpts.py`,
  `datasets/`), and I touched neither. Times are rough because other work was running.

---

## Fix report, round 2 (commit `94f9f2c`): wording only, no new runs

1. **no_causal_mask look_for.** "Nearly all of what is left" → "About two-thirds of what is left comes
   from the last place". The arithmetic: 2.636 / 64 = 0.041 of 0.061.
2. **no_causal_mask why.** "writes from the one place it never learnt to predict" → "When it writes,
   the last token it reads never has a next one beside it; in training that happened only at the
   last place of each window, where it predicted poorly."
3. **tiny_context look_for.** The real-words result is now worded as one rough measurement: "In these
   runs 64% of the variant's sample words were real words, against 46%; a single 200-character
   sample per run is a rough measure." The check is loosened to val loss close (< 0.1) and word share
   not lower by more than 0.1 (`diff_above` −0.1). It holds in 3 of 3 seeds.
4. **docs table cell.** "no loss, a little gain" → "about the same, slightly lower (1.86 against 1.89)".
5. **tiny_context why.** Added: "The textbook benefit of a longer context, keeping track of a
   sentence, is expected with more text, a bigger model or longer training; that was not tested
   here." I skipped the optional per-place measurement. `loss_by_position` only records the last
   place against the rest, so splitting places below 8 from places 8 and beyond would need new runs.
   "Largely unused" stays marked as not measured.
6. **grad_clip too_low.** "This seldom does harm" → "The usual expectation is that this does little
   harm …; lower values were not measured. At the default of 1.0 a Tiny model … is clipped on about
   three steps in four, and ended about the same as or lower than with clipping off." I checked the
   per-seed numbers: with clipping, 1.885 / 1.902 / 1.893; with it off, 2.094 / 1.888 / 2.120.
7. **no_position and use_position.** "the model cannot tell" → "from the letters alone, attention
   cannot tell \"spot\" from \"post\"".
8. **no_residual and use_residual.** "stacked attention and feed-forward layers tend to blur" → "each
   attention layer averages positions together; stacked without the connections, they blur every
   position towards the same vector".
9. **BPE why.** "the built-in sample is only about 5,600 byte-pair tokens long" → "the training part
   of the built-in sample is only about 5,600 byte-pair tokens long" (5,559 tokens).
10. **block_size too_low.** "samples lose track of a sentence half-way through it" → "A short context
    means the model cannot see far back. At Tiny size on the built-in sample a context of 8 cost
    nothing measurable (with the same tokens a step, 1.86 against 1.89 for 64); the usual
    expectation is that with more text, a bigger model or longer training, samples then lose track
    of a sentence half-way through it."

I regenerated `docs/experiments.md` from the catalogue.

**Tests, all with `--basetemp` under my scratchpad:**
- `uv run pytest -q tests/test_experiments.py tests/test_switches.py tests/test_docs.py`: 60 passed,
  including `test_every_measured_number_is_the_saved_runs`.
- `uv run pytest -m slow tests/test_experiment_effects.py -k tiny_context`: 1 passed (28 s), for the
  loosened check.
- `--report --only tiny_context`: the check holds in 3 of 3 seeds.
