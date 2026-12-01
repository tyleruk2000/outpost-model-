# Parked integrations: resume map

Owner decision, 1 December 2026: focus on teaching the existing app, including
visual dataset/tokeniser explanations, contextual help, training/runtime memory
and real saved-weight exploration. Larger embedding/RAG/comparison/tuning
integrations are deferred. Do not restart them merely because their original
plan still lists unfinished work. Beads contains detailed resume descriptions.

## Durable checkpoints

- Scratch corpus/training/inspection/evaluation: reviewed and live8cd5912.
- MiniLM pinned reader5a21207, input projection125ef7f, updatesf2cf4a3,
  saved continuation/evaluation/tuned FP32 export **a0fafcf**. Optional CLI
  evidence is in minilm-saved-report.md and minilm-saved-review.md here.
  Root repeated143optionaltests. This is not a MiniLM RunStore/UI integration.
- Manual Batch2, Spark runtime/UI, Delta lesson and platform chapter:005d267.
- MLflow lesson, manual Chat CLI and teaching release: **30f5429**, reviewed and
  released. These working lessons remain in the current app; they do not unblock
  or automatically restart the larger integrations below.

Temporary `/private/tmp` environments/assets/logs are local acceptance evidence,
not portable dependencies. Follow pinned optional-project READMEs to recreate
environments/assets explicitly; do not silently download or replace revisions.
Saved checkpoint real acceptance:422payloadtensors exactly equal on dropout
epoch-crossing resume; pinned success@3 stayed21/22 with2better18equal2worse
first ranks. Maximum512-passage measurement is a generated resource control,
not retrieval-quality evidence. No live or sibling Outpost changes.

## Ticket-by-ticket resume detail

### lab-lf3.3

Completed: pinned offline MiniLM reader 5a21207, canonical input projection 125ef7f (A1), real full-encoder updates f2cf4a3 (A2). A3 saved/checkpoint/continuation/export implementation has passed independent correction review; root checkpoint is a0fafcf. Optional code is examples/embeddings/minilm/{minilm,reader,training,saved,archive,evaluate}.py; core projection is server/modellab/embeddings/minilm_inputs.py. Reviewed A3 acceptance: 143 optional tests; real pinned dropout/epoch continuation agrees exactly for 422 payload tensors; maximum 512-passage control is a resource test, not quality evidence. Pinned validation success@3 stayed21/22; ranks2better18same2worse, so no quality-improvement claim.

Remaining: Increment B parent subprocess/RunStore bridge, then C truthful UI in docs/superpowers/plans/2026-11-30-minilm-adaptation.md. Implement bounded versioned request/reply identities, verified explicit interpreter/base, immutable PairBundle projection, queue/pause/continue/cancel/process reaping, strict save/load lineage and local/named/archive locations. Current core restoration paths are scratch-specific; do not pass MiniLM through them. No implicit installs/cache lookup/network. UI must distinguish scratch versus MiniLM capabilities, exact saved steps, real missing gradients and measured ranking.

Next concrete step: reread A3 durable reports and inspect existing training worker/RunStore; draft a scoped B bridge brief with protocol and lifecycle failures before code. Acceptance: fresh-process interrupted/resumed exact update, malformed/stale child refusal, concurrent admission/cancel cleanup, archive/named location and private refusal, actual pinned weights offline, independent review; existing scratch/GPT gates remain green. C then needs real browser lifecycle and corrected kind-specific help. Temporary staged assets/evidence may disappear: recover exact pins using optional README, never silently fetch or substitute another revision.


### lab-lf3.4

Dependency: finish lab-lf3.3 B/C and retain independently verified tuned FP32 export. The existing MiniLM Python reader and tuned FP32 files are not proof of Outpost-worker compatibility.

Build: export actual trained encoder to FP32 ONNX and dynamic-q8 ONNX, save graph/input/tokeniser/pooling/padding/normalisation policy, base/tuned hashes and immutable candidate identity. Run the unchanged offline Outpost worker from a disposable lab-owned fixture; keep separate intermediate Python/ONNX diagnostics. Preserve the worker's true tokenizer and multi-stretch policy. Test empty/short/long/boundary text, whitespace, Unicode, partial bytes where relevant, padding and multi-stretch pooling. Existing Python-versus-JS Greek final-sigma and supplementary-CJK differences must remain explicit, not silently normalised away.

Next step: read phase4D and current worker source read-only; freeze representative inputs and numerical tolerances before export. Then implement isolated optional export entry point, asset manifest and worker harness. Acceptance: exact artifact identities, actual unchanged worker output, shape/finite/unit-norm checks, frozen parity tolerances for FP32/q8, size/latency/resource observations with host/scope, missing/wrong files refused, reproducible offline commands and visual comparison. Synthetic plumbing or an intermediate runner alone cannot close this ticket. No live adoption or Outpost edits.


### lab-lf3.5

Dependencies: lab-lf3.4 verified actual-worker candidate and existing corpus/judgement compiler (lab-lf3.1). Scratch inspection/evaluation is already built; do not rebuild it.

Build: compare frozen base/tuned encoder retrieval in full vector space, then actual unchanged Outpost hybrid retrieval using disposable own-entity indexes. Freeze candidate inventory, development query IDs/labels, spelling policy, thresholds and document-family splits before measuring. Verify current eligibility from pinned source; historical165of174 is not authority if inputs changed. Keep blind/retired/held-out policy exact. Report eligible/covered/unknown/no-answer denominators, nDCG, success@k, missing judgements and regressions; ungraded is unknown, not irrelevant. Separate encoder-only and hybrid mechanisms and results. Capture indexing completeness, exact assets/settings, latency/RSS scopes and actual ranked documents.

Next step: read phase4E plus corpus evaluation policy; create reproducible frozen experiment manifest and expected coverage checks. Acceptance: deterministic repeatable development report and beginner visual query→vector/keywords→rank→passage path, shared denominators, real worker and actual hybrid route, deliberately missing/failed index cases, artifact reload, independent review. Explain measured limitations; do not claim production improvement or modify live Outpost.


### lab-djc.2

Current baseline: recorder first slice and scratch encoder/corpus teaching exist. Full integrated RAG-pattern lab is not built. Keep explanations of existing controls in current teaching batch; executable new RAG integrations stay parked.

Build later: side-by-side retrieve-then-answer, query rewriting, lexical+vector hybrid search, reranking, cited answers and abstention. Each pattern needs problem, use/avoid conditions, system diagram, actual intermediate artifacts, failure example, runnable terminal workflow and fixed held-back comparison. Separate conceptual alternatives from the exact Outpost implementation. Reuse verified recorder captures and lab-lf3.5 ranked evidence rather than invented traces. Show retrieval failure versus generation failure and citation presence versus actual support.

Next step: after retrieval verification, design the smallest fixed-document question exercise and evidence schema; agree material new design before implementation if not already covered by programme. Acceptance: actual offline Ollama answers, frozen sources/questions and provenance, visual request/context/result trace, missing-evidence case, matched pattern comparison, measured limitations, source/CLI guide, private/empty/error states and keyboard/desktop review. No external model/API dependency for Outpost.


### lab-036

Current state: tuning lab not implemented. Training a small GPT from random weights, scratch encoder training and optional MiniLM full adaptation are different workflows and must not be presented as chat fine-tuning.

Build later: choose a licensed small instruct base explicitly; show train/validation/final split, prompt/template and exact supervised target tokens; full-weight versus LoRA adapter training, loss/held-back behaviour and actual resource use. Retain immutable dataset/base/tokeniser/config/seed lineage, resumable checkpoints and actual base/tuned comparison. Export a compatible model to Ollama only after tokeniser/template/format verification. Use fixed Outpost question/passage/model-trial evidence and distinguish retrieval changes from answer changes. No automatic adoption or live Outpost change.

Next step: inspect completed comparison evidence and available hardware read-only, then write the short tuning design and realistic optional environment/device prerequisites. Asset downloads remain explicit. Acceptance: real finite updates, exact resume, deterministic held-back comparison where possible, base/tuned artifacts independently reopened, actual offline Ollama smoke test and measured quality/resource limits; no synthetic stand-in. Child lab-036.1 covers adapter/merge/quantisation variants. Hardware offload/remote CUDA are separate capabilities unless deliberately designed and tested.


### lab-036.1

Dependency: tuning design and lab-036 baseline. Build a visual model lineage tree: immutable base→full fine-tune OR base+LoRA adapter→merged model→quantised deployment artifact. Explain which numbers change, required base at inference, shapes/low-rank matrices, merge arithmetic and quantisation error. Retain asset/license/tokeniser/template/config/dataset hashes at each edge.

Next step: choose one approved small architecture and define exact supported full/adapter/merge/quantisation pipeline in the tuning design. Acceptance: actual adapter weights and measured update, same-prompt unmerged/merged numerical comparison within predeclared tolerance, full/adapter/merged/quantised file sizes and measured runtime-memory scopes, held-back quality comparison and actual compatible Ollama inference. Separate illustration from live measured artifacts. Keep every stage runnable by hand with environment/CLI/prerequisites and failure recovery; no duplicate training of a base under a new label.


### lab-5rj.5

Completed first slice: unchanged Outpost code runs in a disposable offline instance, records real Ollama exchanges and presents instructions/context/tools/replies/citations in Model lab. See docs/superpowers/specs/2026-11-30-outpost-chat-recorder-design.md and recorder handoff/reports. Live Outpost was not changed. Historical text suggesting other inference providers is superseded: owner now requires Outpost to use Ollama only.

Parked: matched multi-model comparison and subsequent tuning. Keep recorder help/clarity corrections in current teaching batch. Next integration step: define frozen question/context/model/template manifest using existing real recorder, inspect Outpost trial/evaluation code read-only, and require explicit local model choices/assets. Compare same inputs with actual Ollama replies, reported versus lab-measured tokens/timings/RSS, citation support and abstention. Preserve unavailable activations as unavailable.

Acceptance: replayable offline comparison over fixed cases, true model/context/template identities, actual traces/answers and honest measurement scopes; error/timeouts/partial captures visible. Only after baseline evidence identifies a training gap move to lab-036; changing retrieval/prompt versus fine-tuning must be separable. No API-key assumption, cloud model requirement, live switch or Outpost source edit.


### lab-7va — accelerator weight-update measurements


Discovered while implementing current microscope lab-g3c.12. That first optional
measurement is native CPU FP32 GPT only, off by default. This follow-up extends
the same actual after-minus-before norm to supported accelerator runs; it is not
a request to infer movement from gradient norm or differences between saves.

Read current handoff microscope-metrics-brief.md, source-audit and contract.
Inspect the final measure_weight_updates implementation, shape-only memory
estimates/admission, training.loop update ordering and hardware probes before
editing. Preserve CPU definition: unique optimiser-owned parameters, ties counted
once, actual L2 displacement, precision and scope stated, zero actual update
retained, non-finite optional evidence unavailable.

Design before adding device support. Decide device-resident retained buffer and
chunked arithmetic versus scheduled transfer, account for exact extra payload and
allocator/workspace overhead, and define timing/synchronisation boundaries. Do
not add implicit whole-model GPU-to-CPU copies or claim asynchronous operations
have completed without evidence. Preserve model/optimiser/RNG and normal timing
when disabled. Default remains off; reject unsupported device/layout explicitly.

Use disposable native training on the actual available Apple MPS host and a real
authorised CUDA runner when available. No installation or SSH mutation of live
Outpost. Unavailable hardware remains untested, not a pass. Independent reference
from matched initial weights/AdamW state and actual native update must agree
within a justified device/precision tolerance. Check ties, optional layers,
clipping/decay, zero LR, memory admission before allocation, cancellation/error,
continue/rewind and exact metric JSON fields.

Profile controlled matching enabled/disabled runs after warm-up at several sizes
and thread settings. Report measured copy/reduction cost, extra peak device/RAM
bytes and distribution of update times with device/software/config scope. Check
that final training values remain equivalent; performance claims must match the
measurement, including synchronisation cost. Update UI help, memory estimate,
manual commands, capability flags and unsupported states. Independent review,
actual device evidence and normal repository gates required before advertising
support. The current CPU release need not wait for unavailable CUDA hardware.
