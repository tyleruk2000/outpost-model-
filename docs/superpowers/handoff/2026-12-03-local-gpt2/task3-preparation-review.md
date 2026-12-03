# GPT-2 Task 3 structural preparation — independent review

Reviewed frozen patch SHA-256 `685bc15b79249efe03c7e5bb94bcdd6b9be49800e256c6787f2d5d98003a9a40`, all three proposed source/document files, the streaming generator, v3 provenance and evidence hashes, and current Task 3 requirements. Root, candidate source and fixture remained read-only. No model execution/training, acquisition, owner inputs, subagents or full suites.

## Strengths

- The exact inventory agrees with an independently constructed metadata-only GPT2LMHeadModel: 148 stored tensors and 124,439,808 unique parameters. The output embedding alias is omitted consistently with tied weights. Shapes, contiguous offsets, F32 dtype and the complete key set are checked before any payload/model allocation; malformed and oversized headers refuse. Canonical type comparison also avoids JSON bool/int equality accepting malformed dimensions.
- Generation writes at most 262,144 float32 elements per payload chunk, using fixed PCG64 state and deterministic sorted tensor names. It does not allocate the full model. Original-byte evidence covers all five bundle files, and authoring time is correctly separated from training/resource measurements.
- The saved dictionary is original to this authored fixture, not represented as GPT-2 pretrained vocabulary. ASCII-pair/triple construction addresses merge ordering and UTF-8 reachability; all 50,000 merged IDs are reachable from their literal pieces. The existing checked-config and narrow ByteLevel/BPE contracts accept its metadata.
- The proposed full-size policy is expressly unavailable, with exact architecture/parameter limits, separate bounded header/file sizes, and pending supervisor measurement. Reviewed inputs/recipe/checkpoint sources remain unchanged. Actual default admission refuses the fixture before tensor inspection; no full-size BaseReceipt or readiness token is created.
- The later handoff keeps the Qwen sole-asset contract intact and explicitly requires a separately reviewed GPT-2 worker/receipt, supervision, complete restart evidence and publication/recovery testing. Structural success cannot itself enable the new capability.

## Issues

Critical: none found.

Important: none found within this structural-stage scope.

Minor: none raised.

## Independent verification

- All candidate source hashes and generator/provenance/patch hashes matched the supplied frozen manifests, including unchanged prior reviewed modules/tests.
- Focused structural suite using the explicit authored fixture, installed optional interpreter, offline settings, no bytecode/cache, and temporary test output: **14 passed in 2.74 seconds**. Includes metadata-only architecture comparison, malformed headers, actual default refusal and original-file hash/length preservation.
- Independently replayed the recorded PCG64 seed-42 generation in bounded chunks and compared **all 497,759,232 payload bytes** against the existing file, also checking every float is finite. No output fixture or full model was allocated. NumPy runtime was 2.5.5.
- Independently opened the actual saved v3 dictionary bytes, verified its exact recorded tokeniser identity, and checked all **50,000** merged pieces encode to their own IDs, in batches of 256.

## Recommendations

Preserve the frozen generator/provenance with the later supervised evidence and record the exact authoring runtime there. Its deterministic payload was reproduced on the current installed runtime; this review does not promise bit-identical normal generation across arbitrary future NumPy versions.

## Declined to judge

- Full-size load, adapter updates, exact fresh-process continuation, comparison and unchanged source across those jobs: intentionally deferred; no full-size model was run here.
- Numeric CPU/RSS/deadline eligibility, cancellation, teardown, malformed worker protocol and guarded filesystem/network behavior: require the separately reviewed supervisor adaptation and measured runs.
- Hostile output-directory replacement, interrupted publication and power-loss recovery: the handoff defines forthcoming tests, not implemented guarantees.
- Broader architectures, noncanonical safetensors layouts and broader real-world dictionaries/postprocessors: explicitly outside this exact structural fixture/proposal.
- Pretrained quality, compatibility with the downloaded GPT-2 vocabulary and unseen-pretraining provenance: the fixture is locally random/authored and makes no such claims.
- Product admission, ownership, queue/UI/privacy integration and browser acceptance: subsequent app work; Task 3 and the product ticket remain open.

## Spec and quality verdict / integration boundary

**Approved for integration as structural preparation only.** The package satisfies the requested bounded authoring, exact inventory, reachable original dictionary, provenance and unavailable policy-proposal boundary. It is suitable input to the separately reviewed guarded-proof implementation.

Do not enable a full-size admission policy, return full-size readiness, replace the reviewed default limits, or mark Task 3/product acceptance complete on this evidence. The existing 64 MiB/16M refusal remains required until structural-policy review and supervised measurement are both complete.
