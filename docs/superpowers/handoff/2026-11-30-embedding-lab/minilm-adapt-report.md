# MiniLM A2 implementation and numerical acceptance

A2 is ready for independent review on the working tree based on `8f50c13`.
Focused core tests passed 127 of 127. The isolated optional suite passed 103 of
103, including the pinned update, existing reader and both JavaScript difference
controls. The existing macOS profile denied networking during the isolated gate
and real-model acceptance. The loopback socket probe received EPERM. The
acceptance used only the verified disposable authored and pinned-document
projections, with no owner data, live Outpost access or service changes.

## Implementation

- The shared pure Torch objective uses allowed and positive logsumexp reductions
  and keeps the scratch public result name, validation order, error codes,
  messages and status. Both trainers use the same arithmetic. The optional
  import graph loaded no FastAPI, Pydantic or pydantic-core modules.
- The optional constructor checks the pinned 103-tensor, eager CPU FP32 BERT and
  retains all ten original non-weight files from the single verified read.
  It rejects unsupported settings and an empty prepared training set before
  AdamW construction. The runtime checks and records 1–8 Torch threads. The
  recipe records the 19 measured dropout module names. Admission verifies their
  original rate of 0.1. It configures the requested rate for each one, including
  all six eager self-attention probability dropouts.
- The numerical update keeps all permitted positives and negative edges and
  uses one sorted passage union per batch. Query rows run first, followed by
  distinct passage rows, in independently padded groups of up to four. The
  nonreentrant chunk forwards preserve CPU RNG through recomputation. Caller
  RNG and mode are restored. Only a completed, verified update advances private
  sampler and dropout streams. AdamW uses stable named groups and explicit FP32
  scalar steps and moments. In-place failure poisons the state and preserves the
  previous published numerical progress metadata.
- `UpdateResult.metrics()` carries actual metrics and the pre- and post-clip
  gradient at index 0 of `encoder.layer.5.output.dense.bias`. It carries no
  tensors. The result exposes private before/after RNG tensors and optional
  canonical, 2 MiB bounded `trace_json` separately. The trace lists each chunk's
  actual IDs, attention and type IDs, its WordPiece-only content mask, score
  masks, FP32 cosine/logits and all per-question losses and masses. Its inputs
  include literal `[PAD]` where that ID occurs within a real row. The A3
  terminal workflow owns publication to an explicit trace file. A2 exposes the
  encoder, original assets, projection, prepared manifest, config/schedule,
  runtime/recipe, group names, named parameter moments, sampler state, dropout
  state, last metrics and seen passages for the A3 persistence contract.

## Real controls

The predeclared run (local evidence: `/private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/predeclared.md`)
used run ID `012345abcdef`, seed 7, temperature 0.2, learning rate 0.00002,
batch size 2, checkpoint interval 6, one Torch CPU thread, and dropout 0.1
except in the explicit zero-rate arm. The locked runtime was Python 3.13.5,
Torch 2.15.0, Transformers 4.57.6, Tokenizers 0.22.2 and safetensors 0.8.0 on
Darwin arm64. The base weight SHA-256 was
`53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`.
The prepared manifests matched reviewed A1. Authored SHA-256
`69d2503ca654d2195d34f2d27e2c8df82343058dfb75ba7a71f686a639e83736`.
Pinned documents SHA-256
`a4b4edc727dac26c8356cd08d0eae9a41cea3103eb98bbcaf5ae963b68904f76`.
Every fresh Hugging Face cache remained empty.

| Arm | Updates and question counts | Changed trainable tensors / elements versus base | Peak process RSS |
| --- | --- | --- | --- |
| Authored FP32 | 3 / 2, 1, 2 | 101 / 22,565,034 | 1,139,867,648 bytes |
| Pinned documents FP32 | 6 / 2, 2, 2, 2, 1, 2 | 101 / 22,565,166 | 1,530,363,904 bytes |
| Pinned documents, ambient CPU BF16 autocast | Same six updates | 101 / 22,565,166 | 1,745,584,128 bytes |
| Pinned documents, direct differentiable chunk forwards | First update | 101 / 22,565,372 | 1,248,346,112 bytes |
| Pinned documents, zero dropout | First update | 101 / 22,565,372 | 1,192,722,432 bytes |

Every actual update had gradients on 101 tensors covering 22,565,376 elements.
The two pooler tensors had absent gradients and moments and matched the
original tensor bytes across all 17 actual acceptance updates. This separately
verified the 147,840 untouched pooler elements.

The two six-step pinned arms matched for each batch ID, FP32 trace byte,
observed objective and coordinate, gradient norm, all named full weights,
clipped gradients and AdamW moment bytes, and both private streams, including
the tail batch and epoch rollover. A separate process with direct
differentiable forwards matched those measurements at the first pinned update.
The zero-dropout control used the same first batch, kept its private dropout RNG
unchanged and produced distinct score traces and final weight bytes. Positive
dropout advanced privately and restored caller Torch RNG and mode. The
independent FP64 score-gradient check saw all forbidden gradients equal zero
and a maximum absolute difference of `5.96e-7` on the actual controls. Pinned
steps included rows with as many as three positives. Authored and pinned FP32
both crossed a short tail into epoch 1.

| Pinned FP32 step | Loss | Gradient norm before clipping | Kernel seconds | Scored query / passage counts |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.2083962560 | 5.916234 | 0.71138 | 2 / 5 |
| 2 | 0.1315069795 | 3.633628 | 0.59796 | 2 / 3 |
| 3 | 0.0668314695 | 2.007455 | 0.77179 | 2 / 5 |
| 4 | 0.1467138529 | 3.988210 | 0.78357 | 2 / 5 |
| 5 | 0.1194148064 | 3.958989 | 0.48824 | 1 / 2 |
| 6 | 0.0607401133 | 1.746496 | 0.79434 | 2 / 6 |

At pinned step 1 the observed bias coordinate moved from
`-0.001134294318035245` to `-0.0011542941210791469` after a gradient of
`0.004753037355840206` and clipped gradient of `0.0008033888880163431`.
Authored losses were `0.3190803528`, `0.4402308464` and `0.1659909487`.
These losses refer to changing training batches. The controls establish
numerical updates and determinism in this runtime. A3 owns held-out retrieval,
durable resume and inference export. A live 512-passage update was outside the
measured controls. Each forward's activation memory is bounded by the
four-row chunk and the acceptance RSS measures the complete process, including
asset reads and tensor digests.

## Commands and artifacts

The core RED log (local evidence: `/private/tmp/modellab-minilm-adapt-core-red.log`) shows one
failure due to the missing shared module. The optional RED log (local evidence: `/private/tmp/modellab-minilm-adapt-optional-red.log`)
shows the 22 tests failing due to the missing numerical module, including the
opt-in pinned test. Generated tiny BERT verification then passed 21 tests with
the actual model deselected. Generated controls exercise true chunk and
recomputation order, literal padding, the caller's mixed module modes,
FP32 state under ambient BF16 and default float64, optimiser poisoning after
an actual in-place step, the epoch tail and rollover, and rejected config or
admission. Actual fixtures and controls follow them independently.

The focused core gate ran from the repository's `server` folder and imported
`embedding_math.py` from that checkout. Core result (local evidence: `/private/tmp/modellab-minilm-adapt-core-green.log`)

```sh
env PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server \
  UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1 \
  uv run --offline pytest -q -n 0 tests/test_minilm_inputs.py \
  tests/test_embedding_math.py tests/test_embedding_model.py \
  tests/test_embedding_training.py tests/test_embedding_corpus.py
```

The isolated gate and numerical comparison ran the following. The runner
invokes the existing locked Python directly, sets the trusted server path and
offline environment, uses fresh private caches, and calls `python -m pytest -q`
in the MiniLM example directory before the five actual arms. Runner (local evidence: `/private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/run.sh`)
Acceptance log (local evidence: `/private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/acceptance.log`)
Optional pytest log (local evidence: `/private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/optional-pytest.log`)

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb \
  /bin/sh /private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/run.sh \
  /private/tmp/modellab-minilm-adapt-accept.5i8dDN6E
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb \
  /private/tmp/modellab-minilm-reader-env/bin/python \
  /private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/verify_pooler.py \
  /private/tmp/modellab-minilm-adapt-accept.5i8dDN6E \
  /private/tmp/modellab-minilm-reader-assets/source/model.safetensors
```

The evidence manifest (local evidence: `/private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/evidence.sha256`)
covers the scripts, logs, receipts, actual traces and tensor digest records.
The pinned receipt (local evidence: `/private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/outpost-fp32-receipt.json`)
and authored receipt (local evidence: `/private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/authored-fp32-receipt.json`)
contain all measured values and named weight changes. The pooler check (local evidence: `/private/tmp/modellab-minilm-adapt-accept.5i8dDN6E/pooler.log`)
verified exact source bytes on every arm.

The scoped patch (local evidence: `/private/tmp/modellab-minilm-adapt.diff`) is 46,240 bytes with
SHA-256 `0ea98d4b9654775eea6d0bd3131a7a45fe4bb401cfd4207822437a0dd81d6973`.
It reverse-applied in check mode with strict whitespace checks. All six
owned source hashes (local evidence: `/private/tmp/modellab-minilm-adapt-owned.sha256`) and the
six frozen A1 source hashes matched their working-tree files. Independent review,
the combined repository gates and any commit belong to the parent integration.

## Correction 1 after independent review

The independent review (local evidence: `/private/tmp/modellab-minilm-adapt-review.md`) found
that AdamW could complete and a subsequent metrics allocation could fail
after the trainer published the next step, private streams and seen passages.
The caller would see an exception and the same state could perform another
update. This correction changes only `adapt.py` and `tests/test_adapt.py`.

The update now prepares the new seen set off-state and retains references to
the last complete progress. One error boundary covers in-place AdamW,
weight/moment verification, result and metrics construction and progress
publication. The trainer publishes its new metadata after all allocations for
that metadata and the result have succeeded. If the guarded interval fails,
the state retains or restores the previous progress and becomes poisoned.
A subsequent update requires reopening the last complete checkpoint. No full
model or optimiser copy is made.

The new generated regression first completes one six-layer tiny BERT update.
For the second update it verifies that the real AdamW scalar step has advanced
to 2, then injects an allocation error in metrics construction. It asserts
that completed step, sampler and its RNG, dropout RNG, seen passages and last
metrics remain at step 1. It also checks caller CPU RNG, mixed module modes and
refusal of the next update.

The RED log (local evidence: `/private/tmp/modellab-minilm-adapt-correction1-red.log`) produced
one failure in 3.02 seconds before implementation. The failed assertion showed
completed step 2 where the last complete step was 1, with the state unpoisoned.
The command ran from `examples/embeddings/minilm`.

```sh
env PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server \
  UV_NO_SYNC=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /private/tmp/modellab-minilm-reader-env/bin/python -m pytest -q tests/test_adapt.py -k receipt_failure
```

The fresh focused correction gate (local evidence: `/private/tmp/modellab-minilm-adapt-correction1-accept.zhWoInQJ/acceptance.log`)
passed all 23 tests in 3.07 seconds, including the new regression and the
actual pinned full-encoder/pooler test. A separate normal pinned-document FP32
update used the original six-step config and stopped after the first update.
It matched the original first update's trace and named weight, gradient and
moment digest files byte for byte. Its deterministic metrics, sampler position
and both RNG streams also matched. The process measured a peak RSS of
1,372,766,208 bytes for this one-update harness. Its receipt, trace and tensor
digests are in the correction verification directory (local evidence: `/private/tmp/modellab-minilm-adapt-correction1-accept.zhWoInQJ`).
Both fresh offline caches remained empty.

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-minilm-reader-network.sb \
  /bin/sh /private/tmp/modellab-minilm-adapt-correction1-accept.zhWoInQJ/run.sh \
  /private/tmp/modellab-minilm-adapt-correction1-accept.zhWoInQJ
```

The six reviewed original hashes matched their archived or untouched file
bytes. The correction-only patch (local evidence: `/private/tmp/modellab-minilm-adapt-correction1.diff`)
is 6,798 bytes with SHA-256
`401bed130e1bfba40bb7ce04b2a9d0780b0fc986caf0581a419032e374d4b9d2`.
It applies in check mode against the verified original copies and
reverse-applies in check mode to the corrected working tree. The final scoped patch (local evidence: `/private/tmp/modellab-minilm-adapt-final.diff`)
is 48,405 bytes with SHA-256
`5e587a09a14fae6e92906d187a8b664feac787fd286dd6a9e0fdcb8f1e8df310`
and also reverse-applies in check mode. Both patch checks use strict whitespace
validation. All final source hashes (local evidence: `/private/tmp/modellab-minilm-adapt-final-owned.sha256`)
and the frozen six-file A1 manifest matched. The original full numerical
controls remain separately archived. The correction awaits independent
re-review. Actual peak memory and runtime for a 512-passage update remain
unmeasured and carry to A3 and queue admission.
