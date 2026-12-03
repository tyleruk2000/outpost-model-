# GPT-2 inputs Task 1 — scoped fix1 independent review

Scope: the two P1 findings in `gpt2-inputs-independent-review.md`, their incremental fix and regressions, and adjacent special-token/pre-encoding budget corners. Root and candidate sources remained read-only. No downloads, owner inputs, live services, subagents, full server/web suite, or duplicate optional workflow run.

## Strengths and finding disposition

1. **Effective configuration bounds: resolved.** `inputs.py:181–212` canonicalises the four supported dimension aliases, refuses conflicting values and unknown config keys, validates canonical dimensions, and checks the effective GPT2Config dimensions before the meta model constructor. Unsupported generic configuration kwargs can no longer silently change structure. Constructor-sentinel regressions cover all four conflicting aliases and an unknown structural key. I additionally checked all four excessive alias-only forms independently; all refused.

2. **Tokeniser expansion bounds: resolved for the explicitly narrowed proof contract.** `inputs.py:215–298` validates a bounded, exact ByteLevel/BPE graph before Tokenizer.from_str. Normalisation, arbitrary pre/postprocessing, padding/truncation and expanding BPE transformations refuse. Vocabulary, merge and added-token collections are bounded. Metadata cannot introduce unchecked single-character special tokens. `inputs.py:462–466` checks the entire distinct corpus against the conservative UTF-8-bytes-plus-prefix/EOS allowance before opening the encoder. BPE merges only join byte pieces; permitted multi-byte special literals provide enough savings to cover additional prefixes around special-token splits. No silent truncation was introduced.

The unchanged frozen recipe and immutable source identity remain intact. The more restrictive tokeniser contract is clearly described as a development-proof restriction, not arbitrary fast-tokeniser or full-size GPT-2 support.

## Issues

Critical: none.

Important: none remaining in this scoped fix review.

Minor: none raised.

## Independent evidence

- Focused tests with installed optional interpreter, PYTHONDONTWRITEBYTECODE=1, cache disabled and private temporary output: **37 passed in 2.77 seconds**. These include refusal-before-constructor/encoder regressions and the original actual GPT2 target-weighted loss check.
- Independent excessive alias-only probes: all four rejected by checked configuration.
- Independent token-count bound checks: **3,120 cases passed**, varying ByteLevel prefix/regex flags and combinations of ordinary bytes, Unicode, whitespace, EOS and pad literals. All encoded lengths were at most source UTF-8 bytes plus one.
- Candidate inputs.py and focused test SHA-256 values match `gpt2-inputs-source-hashes-fix1.json` exactly.
- The implementer reports **50 passed** including 13 existing workflow tests; I did not rerun those unaffected subprocess workflows.

## Declined to judge

- Full-size downloaded GPT-2 eligibility, broad real-world tokenizer compatibility (including offset-only postprocessors), and measured hardware/RSS/deadline readiness: deliberately outside this bounded proof and still unmet. The executor must retain that limitation; accepting this review must not advertise generic GPT-2 admission.
- Actual adapter updates, optimizer/checkpoint persistence and fresh-process exact restart: Task 2, absent here.
- Supervisor lifecycle/resource enforcement, app admission/queue/privacy/UI integration and owner-preserving deployment: Task 3 and subsequent product work, absent here.
- Historical original-tokeniser pairing and complete pretraining provenance: cannot be established from local consistency records; existing unknown labels remain appropriate.

## Assessment

**Ready to integrate Task 1 and proceed to Task 2: Yes, within the narrowed development-proof scope.** Both previous P1 paths now refuse before the affected expensive constructor or encoding operation, with targeted regressions and independent boundary checks. This is not full-size GPT-2 or app-readiness acceptance; the associated product ticket remains open.
