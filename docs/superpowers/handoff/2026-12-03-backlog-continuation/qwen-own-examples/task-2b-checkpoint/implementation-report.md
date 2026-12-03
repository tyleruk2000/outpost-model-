# Task 2b component 2: custom checkpoint and actual dispatch — unreviewed

Private archive base705f8d5, /private/tmp/qwen-own-task2b. No root/shared/fixed files changed. Component1 frozen patch remains e2759d188b4c23bdbd7e3c6d91312e6fd49f0cb1c51327683876822886fdb91c.

Incremental patch /private/tmp/qwen-task2b-component2.patch SHA256 37acab2a41e90c030006316843ed63dceba4ae556eb8e353f41ee0d380a15bb9. Full component1+2 patch /private/tmp/qwen-task2b-components1-2.patch SHA256 751cc760a224e6c2f1cb761b4b5cc6644b2cb2a76d1c59001f0aafa94f7f1b37. Per-file hashes: /private/tmp/qwen-task2b-component2-hashes.json.

Four added files: qwen_examples/checkpoint.py, worker.py, tests/test_qwen_examples_checkpoint.py, tests/test_qwen_examples_worker.py.

## What is implemented

checkpoint.validate_bytes validates the actual bounded original safetensors header/byte layout before tensor allocation: custom identity, exact saved step/next cursor, CPU RNG inventory, named F32 adapter and all three named AdamW entries, strict dtype/shape/offsets, contiguous complete body, digest, duplicate keys/nonfinite JSON rejection. No fixed worker_revision/source_revision authority is inherited. Numerical save_bytes/restore_bytes use lazy torch/safetensors imports, actual tensors, named optimiser state/counters, CPU RNG round-trip validation and rollback on a failed state commit. Both are written but their numerical path has NOT executed in this component.

worker.Worker is the actual planned wire command dispatcher, not a simulated trainer. It uses accepted component1 frames and a backend seam. Roles keep train versus train-preparation versus heldout-preparation distinct. Identity and frame sequence are strict. The input-order12 schedule selects each row; mandatory saves0/1/4/8/12 gate subsequent updates. Restore is allowed only before saves/updates, with exactly the parent's latest committed receipt; completed12 cannot Continue. Invalid responses/commands and cancellation after backend success permanently poison the worker. Process teardown remains the future supervisor's responsibility.

worker.RecipeBackend is the thin actual numerical implementation, lazily using unchanged fixed open_recipe/maths and custom checkpoint functions. It checks train-only rows, exact source metadata and masks before native import, binds recipe/tokeniser/template/runtime/objective, updates actual selected rows, saves real state and restores the actual cursor/evidence. It publishes bounded JSON/checkpoint outputs through future owned-I/O methods. Constructor is dependency-light and does not open files/models. Full target-byte proof must be supplied by the already accepted preparation validator via the future custodian.

## Parent / custody handoff

No executable entrypoint exists yet. A future checked owned-I/O custodian must implement recheck() (held file ancestry/bytes, original base, custom source and current permission), model_directory, probe(), write_output(fixed basename, bytes) with exclusive checked publication, and read_restore(limit, sha256) from its held checked restore handle. This interface is deliberately not a new implementation of filesystem custody. It must hold the parent's registration/lease across construction, output validation/publication and confirmed teardown. It must separately handle preparation-process backend and source/readiness policy. Command result receipts are actual bulk-file sha256/bytes, never text or paths. Future custodian enforces combined16MiB input/preparation budget and all process/disk/memory bounds. No source approval or readiness has been manufactured.

## Prospective unchanged numerical dependency pins

These exact dependencies must enter the eventual custom source inventory; this report is not an approved execution manifest:

- examples/standard_tools/chat_tuning/__init__.py 4545304294041d8cf08bb5b617f31c4410e0f0e27bf1282735b75ef977a5f90a
- examples/standard_tools/chat_tuning/common.py 8c4260683b8ccdf81cae281933c9e72b90848ca58c09a559270a668b36b7aafd
- examples/standard_tools/chat_tuning/recipe.py c7657ddc1475b4fb363c1821c8b9d192ef94804ddb53609c113dc9913a594936
- examples/standard_tools/chat_tuning/maths.py 4c782dcac934d4af03189deaa50034a19f028b27076d98fe97c2c3bfb3c7cd86
- examples/standard_tools/chat_tuning/resources.py ed0ce638e21837dd5ac25041a85baf64ab884f9b84eb42d784d064700d531d7e
- examples/standard_tools/chat_tuning/targets.py 2d3a7fba819a3f80af4a79f4f145a2e6f44f561f8d8ebe90f9a8af5dc8c1e778
- runtime/chat_tuning/policy.json fec46308fac217351d632a79672139827bd9bf3fea6293b54ad43e66fc19d71e

maths imports targets.positions for causal positions and uses fixed numerical policy; it never uses targets.admit on custom rows. No fixed files are changed.

## Verification and limitations

Observed RED:12 missing checkpoint tests,7 missing dispatch tests,2 missing backend-boundary tests, recorded in /private/tmp/qwen-task2b-c2-red{,2,3}.log. Subsequent5 additional schedule/close/missing-save tests passed existing implementation immediately and are supplementary coverage, not claimed RED regressions.

Final command (server venv only, no native dependencies):

PYTHONPATH=/private/tmp/qwen-own-task2b/examples/standard_tools /Users/tylerallen/Documents/projects/outpost-model-/server/.venv/bin/python -m pytest /private/tmp/qwen-own-task2b/examples/standard_tools/tests/test_qwen_examples.py /private/tmp/qwen-own-task2b/examples/standard_tools/tests/test_qwen_examples_protocol.py /private/tmp/qwen-own-task2b/examples/standard_tools/tests/test_qwen_examples_identity.py /private/tmp/qwen-own-task2b/examples/standard_tools/tests/test_qwen_examples_checkpoint.py /private/tmp/qwen-own-task2b/examples/standard_tools/tests/test_qwen_examples_worker.py -q

Result55passed in0.13s. New component26tests; previous29. Byte/header tests use manually authored safetensors-layout bytes to test refusal before allocation. Dispatch tests use inert backend receipts, explicitly make no quality/numerical claim. RuntimeBackend numerical operations and checkpoint tensor serialisation/restoration are NOT executed; actual tokenizer parity,12CPU updates, unchanged-base and fresh-process resume parity remain root's reserved native lane. No native process, tokeniser/model, network, source approval, public registration, shared integration or full gates in this task. Task2 remains incomplete and this component awaits independent review.
