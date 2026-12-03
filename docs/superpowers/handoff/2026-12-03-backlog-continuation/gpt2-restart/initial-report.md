# Local GPT-2 Task 2 — private implementation, awaiting independent review

Scope: Task 2 of `docs/superpowers/plans/2026-12-03-local-gpt2-admission-proof.md`. Private implementation in `/private/tmp/modellab-gpt2-adapter-proof`. Root checkout was read only. No commits, downloads, package installation, owner inputs, live services, app edits or full server/web gates. The already installed optional interpreter was reused directly, avoiding environment resolution or installation.

Prerequisite: applied only the independently approved Task 1 fix1 full replacement patch. `inputs.py` and its tests remain byte-identical to `/private/tmp/gpt2-inputs-source-hashes-fix1.json`. Task 2 adds only `recipe.py`, `checkpoint.py`, and `test_gpt2_tuning_checkpoint.py`.

## Executed contract

`open_recipe(base, preparation, seed, learning_rate)` opens retained admitted bytes, never an original source path. It strictly loads all base tensors, preserves tied embeddings/output weights, adds rank-4 alpha-8 c_attn LoRA with fan_in_fan_out true and no bias, and freezes the base. CPU FP32/eager attention, one CPU thread, preserved configured model dropout, explicit zero LoRA dropout and all frozen AdamW options are used. Bounded seed/rate and 1,000-update limit apply. No tokeniser fitting or vocabulary alteration occurs.

Sampling is explicitly versioned uniform window sampling with replacement, four windows per update. A dedicated CPU generator is saved. Each model owns a separate CPU RNG state; forward/backward/update use it and return the caller's CPU RNG stream. A scoped dtype/device context enforces CPU FP32 even if the caller selected a different default dtype and restores that dtype afterwards. This proof assumes one recipe operation at a time in a worker; it is not a concurrent in-process service API.

The exact original unshifted labels are padded with -100 by position, with attention masks; GPT-2 performs the single shift. Every real document EOS is retained as a target. Actual first-target probability/loss and one nonzero-gradient adapter coordinate's before/gradient/moment/variance/after operands are returned separately from loss and comparison observations. Tests independently calculate target-weighted loss from actual logits and reproduce AdamW arithmetic.

`Recipe.save(path)` emits one safetensors file. It contains canonical named adapters, named exp_avg/exp_avg_sq/scalar step for every trainable parameter (none at zero), CPU RNG and sampler state. Metadata binds base, preparation, exact frozen recipe JSON, runtime package versions, execution version, seed/rate, completed step and sample cursor. Names, shapes, dtypes, offsets, bounded metadata, finite values, nonnegative second moments, matching counters and usable RNGs are validated before publication. Maximum file/header/metadata sizes are 16 MiB/1 MiB/64 KiB: conservative development limits, not measured RSS limits. Expected dimensions derive from the admitted model, never a checkpoint header.

Publication uses a flushed/fsynced same-directory temporary file and an exclusive hard link, followed by temporary cleanup. Existing destinations, including links, cannot be overwritten. Failure before publication leaves an existing checkpoint unchanged. Process death may leave an unreferenced temporary file; no recovery or power-loss durability claim is made. The process supervisor/owned storage policy remains Task 3/product work.

`restore_recipe` requires an exact CheckpointReceipt (path, SHA-256, length, step), checks a bounded plain single-link file, loads no general Python object, checks identity and complete named tensor schema, restores the actual optimiser and two random streams, and rechecks file identity before returning. Missing/extra adapter tensors, wrong named moments, shape/dtype/counter changes, corrupt bytes, changed base/preparation/runtime/recipe, invalid RNG, invalid sampler cursor and over-limit steps refuse. Tests recompute outer file hashes for structural mutations so the inner validation must actually catch them.

## Actual evidence

Fixture: authored 3,016-parameter GPT-2 and authored short text only. Base digest `04f0ff777076d5b0f369d5d58eea87315f10d1f7d227d72f184de381757973ca`. Preparation `ec016f4a6dc55a31dafc3b07850a178cd2adbf5fe8a37b06385c4d1d0dc4c28d`. 206 train targets and 5 held-out targets. Model attention/embedding/residual dropout are each 0.1; LoRA dropout remains the reviewed 0.0.

Seed 71 and learning rate 0.005 were fixed before observing results. First update used windows 25, 11, 9, 5 and 28 targets. Loss 5.557094097137451. First scored target ID 68: probability 0.003914049360901117, loss 5.543182849884033. The first c_attn lora_B coordinate changed from 0 to 0.004987560678273439 with gradient -4.009642907476518e-06 and initially empty/zero moments. Frozen model parameters and original base/tokeniser file bytes remained unchanged.

Stop after step 1; uninterrupted and independently reopened children then ran steps 2 and 3. All named adapter tensors, all named optimiser state, both random states and the step-3 update receipt matched exactly on this CPU runtime. A separate owned copy of the admitted bytes supported child reopening after the original input directory was moved. No original path was needed by the recipe.

Zero and step-2 final were reopened in separate processes. Both scored the same 5 held-out targets and fixed prompt IDs [1]. Zero loss: 5.547067546844483. Final loss: 5.54702320098877. Both next-token argmax IDs were 55; probabilities 0.004587027244269848 and 0.004590243101119995. No text generation was requested or performed (`generated_text: null`). These are observed tiny-fixture values, not a claim of improvement, generalisation or pretrained-model quality. Base-training overlap remains unknown.

Receipts and actual checkpoints: `/private/tmp/gpt2-task2-evidence-final/receipt.json`, `zero.safetensors`, `stop.safetensors`, `final.safetensors`, `expected.safetensors`, `actual.safetensors`. Reproducible evidence script: `/private/tmp/gpt2-task2-evidence.py`.

## Verification and rulings

Initial RED: 23 tests failed because the requested recipe/checkpoint modules were absent (`/private/tmp/gpt2-task2-red.log`). Initial implementation: 22 passed, one test-only JSON tuple/list comparison mismatch; corrected the cross-process assertion to compare JSON representations, preserving exact numeric comparison. Then 23 passed. Added independent maths, zero-state/negative-variance, malformed RNG and oversized-dimension tests; these exercised already implemented checks and passed without production edits.

A self-check found that the ambient PyTorch float64 default could violate the declared recipe. The regression failed on actual parameter dtype (`/private/tmp/gpt2-task2-dtype-red.log`); the scoped CPU/FP32 context fixes this without changing Task 1's frozen recipe.

Ruling: sampling is uniform with replacement because Task 1 froze batch size but no ordering algorithm; explicit execution-version metadata and exact saved generator state make this choice reviewable and restartable. It does not promise one visit per epoch.

Ruling: nonzero-dropout proof uses preserved GPT-2 model dropout (0.1), not a changed LoRA dropout. The reviewed recipe explicitly freezes LoRA dropout at zero.

Ruling: direct installed interpreter replaces `uv run --locked --offline` solely to reuse the existing installed optional environment without resolution/install. Runtime versions are bound in base and checkpoint receipts. Tests exercise the same three requested files and existing subprocess CLI workflow.

## Readiness limitations

Independent review is required before integration or Task 3. This package does not establish full-size GPT-2 memory/time eligibility, general fast-tokeniser compatibility, arbitrary CPU/platform parity, product guard availability, app admission, queue/Stop/Continue, privacy/storage locking, UI, deployment or the combined own-model acceptance. Task 1's narrowed ByteLevel/BPE and size limits remain unchanged. Task 3 still waits for the reviewed product guard. The associated product ticket must remain open.

Final verification: **78 passed in 82.01 seconds** (28 Task 2, 37 frozen Task 1, 13 existing CLI workflow), `/private/tmp/gpt2-task2-final.log`. Frozen patch: `/private/tmp/gpt2-task2.patch`; before/after source hashes: `/private/tmp/gpt2-task2-source-hashes.json`. Patch checked with `git apply --check --whitespace=error` in an empty disposable directory. No code was integrated into the shared checkout.
