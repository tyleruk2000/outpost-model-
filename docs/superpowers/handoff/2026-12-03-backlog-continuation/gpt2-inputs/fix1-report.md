# GPT-2 input admission — fix round 1/5

Addresses both P1 findings in `/private/tmp/gpt2-inputs-independent-review.md`. Private checkout only; no commit, main changes, new dependencies, downloads, owner inputs or full server/web gates. Original frozen Task 1 patch/report/hashes/receipts preserved unchanged. No Task 2 work.

## Config effective dimensions

Reproduced all four alias overrides with a sentinel that fails on any GPT2LMHeadModel constructor entry: num_hidden_layers, hidden_size, max_position_embeddings, num_attention_heads. Added a pruned_heads unknown-key constructor refusal test and valid alias-only resolution test. All six failed before the fix.

Known aliases now resolve to canonical names before validation. Conflicting canonical/alias values refuse; unsupported config keys refuse. Explicit CONFIG_KEYS bounds the accepted input surface, so generic PretrainedConfig kwargs cannot silently change additional structure. Canonical dimensions are checked, GPT2Config constructed, and the actual resolved n_layer/n_embd/n_head/n_positions/vocab_size/n_inner plus tied/no-cross-attention flags checked again before any meta-model construction. Alias-only valid configuration retains identical actual parameter inventory.

## Tokeniser expansion

Reproduced the review's Replace(x -> 1024*x) graph with a sentinel forbidding Tokenizer.from_str. Additional tests forbid backend entry for Sequence pretokenisers/normalisers, arbitrary postprocessors and fixed million-token padding; another forbids any encode call for over-budget source text. These six tests failed before the fix.

The initial accepted graph is now deliberately narrow: tokenizer schema 1.0; no normaliser, postprocessor, padding or truncation; ByteLevel pretokeniser and decoder with exactly known boolean flags; BPE with complete byte alphabet, contiguous bounded vocabulary, checked joining merges, no BPE dropout, unknown/prefix/suffix/fallback transformations. Vocab/merge/added-token collections and piece sizes have explicit limits. Unsupported graphs refuse before Rust tokeniser construction with an actionable explanation. This is NOT arbitrary fast-tokeniser support; in particular a saved GPT-2 with an offset-only postprocessor still needs a deliberately checked extension before admission. Source bytes/IDs are preserved, never rewritten or silently truncated to gain compatibility.

The whole distinct corpus must fit a conservative pre-encoding budget: sum(UTF-8 bytes + 2 per document) <=262,144. One extra byte allows ByteLevel's optional prefix, one allows explicit EOS. BPE joins rather than expands byte pieces. Added specials are restricted to original multi-byte `<|endoftext|>` and optional `<|pad|>`; their reduction in byte length accounts for prefix insertion in split text segments. Tokeniser metadata cannot introduce arbitrary new special-token strings. The post-encode ID cap remains a defensive check. This deliberately can reject long, highly mergeable text rather than first materialising it and only then refusing.

Two additional RED regressions found while verifying that bound: a single-byte added special with add_prefix_space=true, and tokenizer_config introducing an unchecked single-byte unk_token. Both refused before backend entry after the fix.

## Evidence/package

RED: `/private/tmp/gpt2-inputs-fix1-red.log`: 12 failed, 23 passed. Follow-on special-token RED: `/private/tmp/gpt2-inputs-fix1-red-specials.log`: 2 failed, 35 passed.

Incremental fix patch: `/private/tmp/gpt2-inputs-task1-fix1.patch` (applies after original Task 1 patch).
Full replacement patch: `/private/tmp/gpt2-inputs-task1-fix1-full.patch`.
Before-fix/after-fix source SHA-256: `/private/tmp/gpt2-inputs-source-hashes-fix1.json`.
Fresh fixture receipt and unchanged source hashes: `/private/tmp/gpt2-inputs-receipt-example-fix1.json`.
Actual fixture still has base digest `04f0ff777076d5b0f369d5d58eea87315f10d1f7d227d72f184de381757973ca`, 3,016 parameters, 206 train/5 validation targets and source_unchanged=true. Admission tightening does not modify accepted source bytes or recipe/data evidence.

Full-size GPT-2 hardware/resource eligibility and product admission remain unmet. This fix closes algorithmic input bounds in the small development proof, not process RSS/deadline supervision. Independent scoped re-review is required before Task 2.

Final GREEN: installed optional interpreter, `python -m pytest examples/standard_tools/tests/test_gpt2_tuning_inputs.py examples/standard_tools/tests/test_workflow.py -q`: **50 passed in 77.54s** (37 focused + 13 existing workflow), `/private/tmp/gpt2-inputs-fix1-final.log`. Both full and incremental patches pass `git apply --check --whitespace=error` against appropriate disposable trees. An initial applicability check against the already-populated implementation checkout correctly refused existing files; clean-tree checks then passed.
