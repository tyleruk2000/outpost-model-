# Local GPT-2 Task 2 — fix round 1/5

Addresses both P2 findings in `/private/tmp/gpt2-task2-independent-review.md`. Private directory only. The initial patch, hashes, report, evidence and test logs remain unchanged. No shared-checkout changes, commits, installs, downloads, owner input, live services, subagents or full server/web runs.

## P2: validation before model allocation

The checkpoint schema no longer depends on an instantiated Recipe. Exact adapter names and shapes derive directly from the checked GPT-2 layer count and embedding width: each packed c_attn has rank-4 A `[4, n_embd]` and B `[3*n_embd, 4]`. Named optimiser shapes/counters and CPU RNG byte-state shape derive from that fixed contract and a CPU generator. No GPT-2/PEFT model is constructed to discover those dimensions.

Before `open_recipe`, restore now validates the bounded manifest's entire identity/key schema, controls/cursor, admitted base/preparation evidence, exact complete named tensor header, offsets, safely decoded tensor contents, finite arrays, nonnegative second moments, actual counters and usable RNG states. Only after all these checks does it allocate/load the model and attach the validated state. Save uses the same schema, so any disagreement with actual PEFT naming or shapes also refuses publication.

Twelve new regressions replace `checkpoint.open_recipe` with a forbidden-construction sentinel. They cover incorrect runtime, recipe, base, preparation, execution identity, extra manifest key, missing/extra adapter, malformed dimensions, nonfinite adapter, wrong actual counter and invalid internal RNG bytes. Every case now refuses before construction, even with recomputed outer file hashes. Each also verifies that the caller's two-thread policy survives refusal.

## P2: thread-policy ownership

The existing scoped CPU/FP32 context now also saves/restores `torch.get_num_threads()` in `finally`. Construction, the whole update (including recorded observation maths), comparison, checkpoint save and restore run within it. The unscoped constructor mutation was removed. Successful and failed operations leave caller thread count and dtype unchanged. The existing RNG fork still protects the caller's CPU random state during model initialisation and updates.

Regressions start from caller thread count two, open/update/compare/save/restore, and check two afterwards. A real forward hook observes that training/comparison actually run with exactly one thread, even after returning to the caller's policy between operations. Existing-destination save failure preserves the thread policy. Four interrupted-operation tests cover constructor, update, comparison and restore failures, checking thread count, float64 caller dtype and CPU RNG restoration. No concurrency claim is added: this remains one recipe operation at a time in its worker.

## Evidence

RED: `/private/tmp/gpt2-task2-fix1-red.log` — **17 failed, 28 deselected**, for the intended construction/thread-boundary failures before production changes.

Focused GREEN: `/private/tmp/gpt2-task2-fix1-green.log` — **45 passed in 10.74 seconds**, including exact fresh-process restart under nonzero model dropout. Follow-up assertions add rejected-restore and failed-publication thread checks to those same tests.

Original independent reproduction rerun: `/private/tmp/gpt2-task2-fix1-review-probes.log` now reports `THREADS after open: expected caller 2; actual 2`, invalid runtime gives `ValueError Checkpoint identity or cursor differs` without reaching the construction sentinel, and refused restore leaves caller threads at two.

Fresh actual evidence: `/private/tmp/gpt2-task2-evidence-fix1/receipt.json`; script `/private/tmp/gpt2-task2-evidence-fix1.py`. Original evidence remains under `gpt2-task2-evidence-final`. Same CPU nonzero-dropout restart still matches all saved tensors and the subsequent update exactly. Source base/tokeniser bytes remain unchanged. Zero/final same-target losses and fixed-prompt observations remain the original measured values; no outcome was tuned or claimed as general improvement.

## Package

- Incremental patch after original Task 2: `/private/tmp/gpt2-task2-fix1.patch`.
- Full replacement Task 2 patch: `/private/tmp/gpt2-task2-fix1-full.patch`.
- Before/after SHA-256: `/private/tmp/gpt2-task2-source-hashes-fix1.json`.
- Both patches pass `git apply --check --whitespace=error` against the appropriate disposable trees.
- Task 1 `inputs.py` and tests remain exactly the independently approved fix1 hashes.

Independent re-review is required before integration. Full-size GPT-2 eligibility, process CPU/RSS/time limits and actual Task 3/product-guard readiness remain unmet. No app-readiness or combined own-model acceptance claim is made.

Final combined verification: **95 passed in 81.92 seconds** (45 Task 2, 37 Task 1, 13 existing workflow), `/private/tmp/gpt2-task2-fix1-final.log`. Command: `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false /Users/tylerallen/Documents/projects/outpost-model-/examples/standard_tools/.venv/bin/python -m pytest /private/tmp/modellab-gpt2-adapter-proof/examples/standard_tools/tests/test_gpt2_tuning_checkpoint.py /private/tmp/modellab-gpt2-adapter-proof/examples/standard_tools/tests/test_gpt2_tuning_inputs.py /private/tmp/modellab-gpt2-adapter-proof/examples/standard_tools/tests/test_workflow.py -q -p no:cacheprovider`.

Receipt comparison additionally verified exact equality with the original evidence for both comparison records, first actual update, restart booleans, and all original-source hashes. Source-hash continuity was checked: every fix1 `before` equals the original frozen package's `after`.
