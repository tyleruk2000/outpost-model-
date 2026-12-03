# Qwen3 eligibility gate: accepted after corrections

This is Gate 1 of the approved chat-model fine-tuning design. It proves the fixed
native recipe and checkpoint continuation on this Mac. It does not prove
held-back answer quality, product integration, conversion or Ollama export.

## Exact scope

- Qwen/Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`,
  nine approved files, 1,519,207,673 bytes, Apache-2.0. No additional download
  was needed for correction or independent re-review.
- Four authored examples and four actual updates on CPU and native MPS using
  the pinned optional Python runtime, FP32, q/v LoRA rank 8, AdamW and the
  bounded recipe recorded in the pilot. This is a capability check, not a
  general model-quality claim.
- The fixed worker ran with the tested macOS filesystem/network guard, sampled
  process/time limits and separate in-child MPS allocation checks. These scopes
  are not a claim that every operating-system resource is perfectly bounded.

## Corrections required by the first review

1. Reject all registered template/tool control markers in authored role content
   before preparing scored labels.
2. Validate the meaning of CPU and MPS random state before mutating weights,
   optimiser or live generators. Shape and dtype alone were insufficient.
3. Distinguish a normally exited process disappearing from resource sampling
   from an owned process that must be stopped for a limit. Do not send a kill
   signal just because sampling lost the process. Retain evidence if containment
   itself fails. The original independent failure remains preserved; its unseen
   exact cause is not asserted.

## Fresh corrected evidence

Corrected continuous/resume job elapsed times: CPU **10.060 / 8.069 s**;
MPS **13.003 / 11.017 s**. Saved states and losses at updates 3 and 4 matched
bit for bit after reopening update 2 on the same device and runtime. Corrected
MPS full-run peak sampled active/driver allocations were **2,782,953,472 /
3,152,674,816 bytes**. Do not add those observations together or to process RSS;
their memory scopes overlap on this Mac.

Independent reviewer `/root/context_entry_review` verified the corrected
74-entry manifest and all 80 original entries, preserving the original evidence.
The reviewer checked 78 actual control-marker/role refusals, 20 focused tests
(one MPS skip in the restricted shell), then all nine guarded native negative
cases without a skip. Additional real RNG checks reproduced 19 outputs from
nontrivial CPU/MPS states and rejected altered MPS metadata without changing the
live generator.

A fresh independent guarded MPS resume completed in **15.564 s**. It reproduced
the normal process-disappearance path, confirmed exit 0 with no signal/stop/error,
and produced byte-identical step-3/4 saved files and matching losses. The boundary
probe denied outside reads/writes and loopback network access.

## Reproduction and retained evidence

Corrected package: `/private/tmp/modellab-qwen3-pilot-fix.S4yWua`.
Its README records exact commands, guard settings and limitations. Manifest
SHA-256: `9070e8964b493c543ec62b29b36b4be485808924f41f936d76a387884f776927`.
Results SHA-256: `73a7426e26ef408e1f08ffbb56a7f47d7760e1c7ea279b4e4cff500254bd3afa`.
Independent report: `/private/tmp/modellab-qwen-rereview.TVwJkw/rereview.md`.
Original package and failed-review evidence remain in their separate private
directories. They are not copied into owner datasets or advertised as product
features. Other hardware and runtime versions require their own verification.
