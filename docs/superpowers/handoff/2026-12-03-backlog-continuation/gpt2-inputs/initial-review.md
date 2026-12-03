# Independent review: GPT-2 inputs Task 1

Reviewed the three new files in `/private/tmp/modellab-gpt2-inputs-proof`, the frozen patch/report, Task 1 and global/review constraints, and the approved own-model design. Root and candidate source were read-only. No downloads, owner inputs, live services, or full server/web suites.

## Strengths

- Complete parameter names/shapes are compared before safetensors tensor decoding, including rejection of extra or absent parameters. Finite F32 weights, bounded headers and offsets are checked; no general Python deserialisation or remote model loader is used.
- Frozen nested records retain immutable source bytes. Subsequent tokenisation opens owned bytes; file and directory stamps detect the covered source-change cases. Pairing without a saved fingerprint and absent/incomplete base-training provenance remain explicitly unknown.
- Deduplication precedes the deterministic whole-document split. Overlapping windows preserve each target once, including real EOS; labels remain unshifted. The existing attention-based padding mask and target-weighted loss agree with the independent float64 per-position calculation.
- Existing train.py, adapt.py and inspect_saved.py are byte-identical to root. The proof expressly does not claim app readiness or full-size GPT-2 eligibility.

## Issues

### Critical

None found.

### Important

1. **[P1] Validate effective configuration dimensions before constructing the meta model.** `examples/standard_tools/gpt2_tuning/inputs.py:223` (also 233 and 195–196). Bounds apply only to raw canonical keys; `GPT2Config.from_dict(raw)` also honours aliases such as `num_hidden_layers`, `hidden_size`, `max_position_embeddings` and `num_attention_heads`. A tiny valid fixture with `n_layer=1` plus `num_hidden_layers=1000000` reached the model constructor with `config.n_layer=1000000` in my independent probe. I replaced the constructor with a sentinel to stop safely. Meta tensors avoid weight storage but a million-layer Python module construction is still unbounded work/memory before inventory mismatch can refuse it. Reject conflicting/unsupported aliases or validate the resolved GPT2Config's dimensions and related structural settings before any model construction. Add regression tests that forbid constructor entry for alias-based excessive values.

2. **[P1] Bound tokeniser expansion before full encoding.** `examples/standard_tools/gpt2_tuning/inputs.py:158` and `:341–344`. Admission accepts arbitrary fast-tokeniser normaliser graphs; preparation fully materialises encoded IDs before checking MAX_TOKENS. An independently authored 5,185-byte tokenizer.json with a Replace normaliser mapping `x` to 1,024 copies of `x` was admitted. Encoding just 512 characters then produced 524,288 IDs, already twice the stated cap. The permitted 1 MiB document and 8 MiB backend JSON permit vastly larger expansions, which can exhaust memory before refusal. This is an algorithmic bound missing from Task 1, distinct from the later measured RSS/timeout guard. Constrain the supported tokenizer graph to checked GPT-2-compatible non-explosive rules, or implement a demonstrably bounded normalization/encoding strategy; refuse unsupported graphs before calling the backend. Do not silently truncate documents to avoid the issue. Add an expansion regression that proves refusal before encoding/allocation.

### Minor

None raised.

## Independent checks

- Installed optional interpreter with PYTHONDONTWRITEBYTECODE=1, pytest cache disabled, temporary test output: `test_gpt2_tuning_inputs.py`: **23 passed in 2.41 seconds**. This includes actual GPT2 weighted-loss versus float64 per-position log-softmax, uneven/final windows and EOS=pad.
- Safe disposable config-alias probe: constructor observed `n_layer=1000000`; intercepted before real construction.
- Safe disposable tokenizer-expansion probe: admitted 5,185-byte JSON; 512 source characters yielded 524,288 IDs.
- Read the existing batching/identity helpers and verified the three CLI files have no diff against root.
- Did not rerun the 13 existing subprocess workflow tests; implementer reports all 36 focused+workflow passing. Existing CLI source is untouched.

## Declined to judge

- Full-size downloaded GPT-2 eligibility and real hardware/RSS/deadline readiness: explicitly deferred beyond this bounded development proof. The 64 MiB/16M limits alone are not product acceptance.
- Actual adapter update, optimiser checkpointing, fresh-process restart/dropout equivalence and independent reopened comparison: Task 2, absent from this patch.
- Supervisor isolation/cancellation, product admission, queue lifecycle, privacy/UI/browser acceptance and owner-preserving deployment: Task 3 and subsequent app work, absent from this patch.
- Historical original-tokeniser pairing or complete base-training provenance: cannot be inferred from the supplied local metadata; implementation correctly labels these evidential limits.

## Assessment

**Ready to merge / proceed to Task 2: No — fix the two input-boundary issues first.** The immutable evidence and target semantics are well implemented, but declared development bounds can currently be bypassed before expensive construction or encoding. Re-review the corrected boundaries and focused regressions before building on this seam.
