# Independent review: local GPT-2 proof Task 2

Reviewed the three-file candidate in `/private/tmp/modellab-gpt2-adapter-proof`, against Task 2, global constraints and review focus in `docs/superpowers/plans/2026-12-03-local-gpt2-admission-proof.md` and the approved own-model design. The shared checkout was read only. All five source hashes (including unchanged Task 1 files) match `/private/tmp/gpt2-task2-source-hashes.json`.

## Strengths

The implementation applies the actual rank-4, alpha-8 c_attn LoRA recipe, retains tied embeddings and frozen base parameters, records explicit AdamW options, and starts step zero with empty optimiser state. Original admitted bytes are retained and source movement is exercised. Saved state is a single safetensors container with complete named adapter/moment/counter/RNG state, bounded metadata, exact identities and exclusive publication. Missing/extra state and bad shapes, moments and counters are refused; restore does not rewrite the checkpoint. The nonzero model-dropout fresh-process test compares every saved tensor and the subsequent update receipt exactly. Matched held-out evaluation uses genuine reopened weights and fixed prompts, without fabricated generation or generalisation claims.

## Issues

### Critical

None found.

### Important

1. **[P2] Checkpoint refusal occurs after model allocation.** `examples/standard_tools/gpt2_tuning/checkpoint.py:126` constructs and loads the full GPT-2 and PEFT model and creates its optimiser before `_decode_container` at line 128 checks the saved runtime/recipe/base/preparation identity and complete tensor schema. Thus a checkpoint with an obviously incorrect runtime, extra/missing adapter name or oversized declared shape still causes full base allocation/loading before refusal. This misses the requested validation-before-allocation boundary and makes invalid restores unnecessarily consume the admitted model's resources. Derive expected adapter names/shapes from the checked base/config and validate bounded metadata, identity and header schema before calling `open_recipe`; validate checkpoint tensor contents before allocating the full model where possible. Add a regression that forbids model construction, not just the checkpoint tensor decoder, for malformed inputs.

   Independent reproduction: changed the saved manifest runtime to `"incorrect"`, recomputed the outer receipt hash/length, and replaced `checkpoint.open_recipe` with a sentinel. Restore raised `RuntimeError: MODEL CONSTRUCTION REACHED`, proving it reaches model construction before detecting the known mismatch. The existing oversized-shape test only patches `checkpoint.load`, so it does not cover this boundary.

2. **[P2] Opening or refusing a restore changes the caller's global CPU thread policy.** `examples/standard_tools/gpt2_tuning/recipe.py:83` calls `torch.set_num_threads(1)` without restoration. Unlike the scoped default dtype and CPU RNG, this persists after both successful construction and failures later in restore. It also means the frozen one-thread recipe is enforced only at construction, rather than during update/comparison if the caller changes its setting between operations. This affects subsequent sequential work even without concurrent recipes. Scope and restore the thread count around construction, update and comparison (including exceptions), or explicitly move process-level thread ownership into a separately defined worker contract before exposing these operations. Add caller-thread preservation and exception tests.

   Independent reproduction: set caller thread count to 2, opened a recipe, and observed 1 afterwards. Reset it to 2 and attempted the invalid-runtime restore above without the sentinel; restore refused with `Checkpoint identity or cursor differs`, but caller thread count was again 1.

### Minor

None requiring changes.

## Verification

- Ran the complete focused candidate checkpoint module with the existing installed optional interpreter and offline environment: **28 passed in 11.05 s**. This includes fresh-process resume, independent loss/AdamW arithmetic, immutable original files, owned-copy reopening, publication failure and malformed containers. Did not repeat the full server/web suite or actual Qwen work.
- Independently checked all five supplied source hashes: all match.
- Ran `/private/tmp/gpt2-review-probes.py` to reproduce both findings with a newly authored disposable tiny fixture. The first invocation hit the intentional rejection of the platform's symlinked temporary directory; reran under plain `/private/tmp` successfully. No production source was edited.
- Read the actual evidence receipt and test code. The reported tiny-fixture loss/probability observations are appropriately limited; they do not establish full-size GPT-2 performance or usefulness.

## Declined to judge

- Full-size GPT-2 CPU/RSS/time eligibility and cancellation/timeout supervision: Task 3, unmeasured by this tiny proof, and still unmet.
- App admission, queue/Stop/Continue, privacy/reset/delete ownership, browser behaviour and deployment: subsequent product work; this patch does not establish readiness.
- Concurrent in-process recipe operation: report explicitly limits this proof to one operation at a time in a worker. The global-thread finding above still applies to sequential callers and refused operations.
- Accelerator RNG/CPU-to-accelerator parity and other runtime/platform reproducibility: outside this CPU-only recipe and same-runtime restart proof.
- Hostile same-user mutation of the private output directory during the final publication syscall and power-loss recovery: owned-storage/process-supervisor contract remains subsequent work; the current patch claims exclusive publication and preserves existing destinations but not a complete hostile-filesystem worker boundary.
- Previously approved Task 1 admission policy, its narrowed tokenizer support and configured size thresholds: treated as reviewed prerequisites, not as arbitrary/full-size GPT-2 compatibility or resource readiness.

## Assessment

**Ready to integrate: With fixes; not independently approved yet.** The numerical update and fresh-process continuation evidence is strong, but the early-validation and global-thread boundaries need correction and focused regression checks before Task 2 gates the next task. This verdict does not close the product ticket or imply full-size GPT-2/app readiness.
