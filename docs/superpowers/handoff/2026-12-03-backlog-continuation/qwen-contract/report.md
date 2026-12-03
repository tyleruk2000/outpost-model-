# Task 0 — frozen authored Qwen lesson contracts

Status: implemented in private archive, ready for independent review; not merged, committed or closed in Beads. Base is `551c293`. The shared repository was not edited. No network, model/package acquisition, private owner data, live services or Outpost operations occurred.

## Deliverables

- `task-0.patch`: five new owned files only (package init, contract module, authored JSON, separate rubric JSON, tests).
- Patch SHA-256: `1ba94fa3d17c891398bbcf52ba052aae5cbb9392b08e327de2f684ef238a7f43`.
- `deliverable-hashes.json`: exact source and exported artifact hashes.
- `contract-schemas.json`: JSON schemas for HTTP and saved seams, for backend/frontend builders.
- `contract-examples.json`: explicitly synthetic schema examples, including passive absent setup; never measured display evidence.
- `frozen-policy.json`: recipe, identities, decoding, stage ceilings, resource scope and destination disk budget.
- `measured-summary.json`: actual training, checkpoint, resource and tokenizer evidence.
- `rehearsal/`: exact runnable source, model receipt, public source rows, retained logs and real checkpoint evidence. All paths are private developer evidence; no temporary path is product configuration.

## What is frozen

Four original pilot training messages are preserved byte-for-byte, including Élan and absent colour. Two validation families and four separate final families cover grounded answer, paraphrase, wrong-entity/absent fact and citation adversary. Ten unique families; no split overlap. Fixture SHA-256 `f19d85d4196ee07840a9e4568ab7a1f492aaab77c3254391ce0c25be0185c812`; independently versioned rubric `f3931f1b9f56814065afc96c0aa44bab2f741c57be021925ca95fe8ff385b87d`. Literal citation membership is separate from semantic support. Failed operations receive no invented semantic verdict.

Recipe: FP32/eager/native CPU or MPS, q/v rank8 alpha16 dropout0, one row/update, 128 positions, seed0, four CPU threads, exact original AdamW settings, 12 updates and saves0/1/4/8/12. Training cycles the four authored rows in their recorded order. Fixed before creating/reading new held-back outcomes. No held-back generation or model-quality evaluation was performed. New validation/final rows were subsequently tokenised only, to establish fit.

Decoding contract: greedy, no thinking, max64 new positions, max128 input positions, stop IDs151645/151643, padding151643, seed0. The upstream sampling defaults are not silently inherited. This is a declared evaluator contract, not a claim that inference or its resource ceiling has passed acceptance.

Strict bounded models cover setup, empty local admission, acknowledged fixed download, asset preparation and start requests; prepared IDs/pieces/role/source spans/unshifted labels; all immutable run identity components; safetensors checkpoint and cursor; captured coordinate; exact j−1→j target probabilities/NLL; sampled memory; saved run/step/comparison evidence. Existing RunInfo remains POST /runs response, existing lifecycle routes and LabError remain authoritative. SourceSpan offsets are intended as inclusive-start/exclusive-end offsets into the identified source; Task2 must preserve exact UTF-8 source mapping. No HTTP routes, model kind, worker or UI are registered in this task.

Setup exposes training rows only, and defaults tools/devices unavailable. A historical report does not turn readiness on: producer must verify current exact runtime, guard and resource evidence. The worker inbox rejects held-back, omitted or incomplete training sets. JSON array containers become immutable tuples without scalar coercion; unknown fields, bool-as-int, non-finite measurements and malformed identities are rejected. Token/preparation authenticity still requires the actual guarded worker and receipt validation in Tasks1–3; schemas are not cryptographic proof by themselves.

## Fresh real rehearsal

The approved corrected pilot source was copied into `rehearsal/`; the original source/evidence was left unchanged. All nine local model files match the accepted receipt (1,519,207,673 bytes). Changes in disposable rehearsal source:12 updates cyclic over four rows, saves0/1/4/8/12, resume from4, empty moments allowed only when saving genuine step0, and explicit reference to the successful relocated boundary probe. Product native-worker/save implementation remains Task2.

The outer managed sandbox initially prevented `sandbox-exec` (`sandbox_apply: Operation not permitted`). The authorised escalation succeeded. Native guard probe denied outside reads/writes and loopback network. An initial training invocation referenced that retained failed probe, so it failed before model load; supervisor source was corrected to select the successful receipt. Both failures remain in retained evidence. No failed attempt is represented as a successful training result.

| Job | Child wall seconds | Peak sampled RSS bytes | Lifetime rusage RSS bytes | Peak MPS active bytes | Peak MPS driver bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| cpu12 | 15.967 | 4,527,521,792 | 4,972,888,064 | 0 | 0 |
| cpu12-resume | 12.526 | 4,530,651,136 | 4,966,629,376 | 0 | 0 |
| mps12 | 15.842 | 4,325,064,704 | 4,536,352,768 | 2,782,953,472 | 3,173,646,336 |
| mps12-resume | 13.928 | 3,809,673,216 | 4,976,771,072 | 2,821,405,696 | 3,163,160,576 |

MPS/RSS scopes overlap on unified memory and must not be added. Samples are125ms plus explicit in-child phase checks. All four actual jobs exited0, confirmed reaped, no stop or monitor error. Independent fresh processes reopened step4; full/resumed steps8 and12 safetensors were byte-identical on each device, and all remaining losses matched exactly. Cross-device equivalence is not claimed.

CPU first native loss0.8829687238 versus independently shifted mean0.8829687549 nats; MPS native0.8829683661 versus independently shifted mean0.8829654216 nats. The accepted2e−5 absolute-nat tolerance was retained before running. First scored row has11 labels, including ten answer tokens plus terminator. Real first B-coordinate gradient was nonzero and the updated weight was nonzero on both devices. Exact targets/operands are retained in measured-summary.json and training.json.

Tokeniser-only guarded process confirmed exact equality of all four original message structures, rendered targets and IDs; all ten rows fit63–75 positions with10–14 scored labels. This process did not load model weights or generate final answers.

## Resource/admission rulings

Observed verify time0.72–0.88s, training-row preparation0.17–0.19s, load/move0.62–1.65s, restore0.026–0.165s. Separate tokenizer-only10-row process2.775s. Retain conservative600s verification/preparation/load/restore ceilings,1800s total training ceiling; inference120s is a predeclared safety ceiling whose capability is explicitly unavailable until separate Task4 measurement. These are ceilings, not measured latency promises.

Step0 payload4,609,024 CPU /4,609,140 MPS bytes; later saves13,835,320 /13,835,436 bytes, under the16MiB/checkpoint cap. Destination budget includes two full asset slots, five retained saves plus one publication temporary, eight bounded receipt slots and512MiB cleanup reserve. Existing source is excluded from new destination writes, but its existing space and every affected volume must be checked at admission. Export canonical/merged/GGUF/store copies are excluded and require the distinct Gate3 budget. Actual product single-container metadata and write concurrency must be rechecked in Tasks2–4; the16MiB limit must refuse oversized results rather than silently expand.

Builder ruling for root review: sampled8GiB RSS/12GiB MPS-driver stops plus external deadline, parent minimum8GiB available before opening and stop below2GiB available. No hard instantaneous allocator quota is advertised or required. MPS still requires in-child driver checks. Parent-pressure policy is a product enforcement requirement, not a claim that this private rehearsal implemented the parent monitor. If root requires a native hard quota, keep that device unavailable until tested; the contracts deliberately do not confer readiness.

## Verification

TDD round1:12 tests failed because the new module was absent; round2:5 new behaviour tests failed,12 passed; round3:2 measurement tests failed,17 passed. Green after implementation:19 passed. Final exact focused command used existing installed environment without sync/download:

```
UV_CACHE_DIR=/private/tmp/modellab-qwen-contract/uv-cache \
UV_PROJECT_ENVIRONMENT=/Users/tylerallen/Documents/projects/outpost-model-/server/.venv \
PYTHONPATH=/private/tmp/modellab-qwen-contract/tree/server \
uv run --no-sync --offline pytest tests/test_chat_tuning_contract.py -q
```

Final result19 passed in1.88s. Logs: red.log, red-second.log, red-third.log, green*.log, final-focused.log. A first uv invocation could not create a lock in the default user cache; directing its cache to the owned temporary folder fixed that environment issue without package installation.

A broader private-archive server suite was attempted in the restricted shell. It hit actual local-socket PermissionError at socketserver.py:475 (bind), consistent with root's separately reproduced baseline. Root instructed stopping the duplicate run and owns the escalated joined gate. Interrupted result:62 failed,2502 passed,9 skipped,182 errors in262.62s. Every observed failing/error test name is in interrupted-suite-failures.txt; complete traces are server-suite.log. These results are NOT a green full-suite claim and were not hidden or repaired as unrelated product work. Root reports its independent escalated baseline3729 passed/21skips. No web code changed; root owns joined web/build/browser verification after integration.

## Remaining work and honest limits

Independent review is still required before contract adoption. Tasks1–6 implement enforcement, provenance revalidation, process guard/limits, exact single-container saves, full product continuation, independently reopened held-back replies and UI. Current device readiness must be re-established through those entry points. No inference quality, improved accuracy, export compatibility, arbitrary model support or own-data product support is claimed. The separately requested own-model extension is now approved (see correction round 1) and is not exposed by this fixed-fixture task. No ticket closure or main commit occurred.

## Independent review correction round 1 — ready for scoped rereview

The original submitted package and report are preserved under `round0/`; the complete independent review is preserved at `independent-review.md` and `round0/independent-review.md`. All five findings were accepted by root as contract corrections. No main-tree edits, ticket changes or repeated training were made. The owner has now approved the separate own-model extension; that approval supersedes the earlier pending statement. This fixed authored fixture contract remains distinct from that extension.

Current full patch SHA-256: `92ab8ff2226c7f06c752fcf3db0f5439eff861576dd7d16e1321312e49fb3ed4`. Incremental correction `fix1.patch`: `9b9d932b05438562f643d4b3287158745cba752245fa6f637962aa10122e8521`. `deliverable-hashes.json`, `contract-schemas.json`, `contract-examples.json` and `frozen-policy.json` have been regenerated from final source. The earlier patch hash in the original report identifies the preserved round0 package, not this candidate.

1. **Answer mask/provenance.** The tokenizer domain is now0–151668, independently read from the admitted tokenizer: ordinary vocabulary0–151642, registered controls151643–151668. Only ordinary IDs with reference provenance may be answer content. Closing target must be151645, actual `<|im_end|>` piece and template source. Controls in masked inputs require template/padding provenance. Source spans define inclusive-start/exclusive-end UTF-8 byte offsets, enforce valid role/source combinations and nonempty bounds, and require an explicit supplied passage marker. Source spans cannot extend beyond their actual authored source. Byte-level pieces may cover partial UTF-8 code points, so character-boundary coercion is deliberately avoided. Prepared case/split must match the frozen fixture.
2. **Order/identities.** Training inbox requires the exact four-case frozen order. Ready asset and saved run require the sole accepted content digest. Saved order and split digests are recomputed from the checksum-verified fixture. Stale syntactically valid request digests remain accepted by request schemas for endpoint-level mismatch errors.
3. **Comparison receipt.** Available/pending/running/failed envelope is explicit. A published result contains all two validation/four final cases in frozen order, including each missing/failed arm's operational status. It binds final step12, checkpoint digest, evaluated runtime and declared decoding digest. Each arm contains its own actual rendered prompt, full IDs and independently recomputed byte/ID hashes, with template/tokeniser binding and equality checks. Authored source lookup provides the pinned passage/marker/question/reference for each case. Four split/arm metrics retain actual contributing row/token counts and verify their means against contributing cases. Missing score/loss records require explicit reasons, including for operationally completed replies.
4. **Capture ownership.** Only the nominated step-one capture is accepted. Its parameter is the actual first-layer q-projection LoRA B, shape2048×8, bounded nonnegative coordinates and optimiser step1. Exact target position/ID accompanies before/after odds; before odds must match that target's recorded measurement. Step evidence requires the first training row at step1 and resource device matching the owning run. Other checkpoints retain explicit unavailable capture reasons. Step0 cannot claim an update.
5. **Route/admission schemas.** Download success supplies lesson-owned group/job IDs and nine distinct authoritative DownloadService IDs (existing service generates UUID hex[:12]); existing download detail remains authoritative for progress. Local-verified and step-evidence examples are included. The preparation success example now includes all four training cases. A device admission explicitly binds Darwin/arm64/macOS15.6.1/Apple M2 Max, exact runtime/asset/guard-policy, successful current native/guard/parent/resource checks, live profile and current session revisions. `verify_admission` refuses stale session or changed path-specific profile. Ready status must reference the same admission evidence. Actual file integrity verification and current live probes remain Task2 enforcement; digest syntax and booleans alone do not prove execution. Passive defaults remain unavailable.

### Covering verification

`fix1-red.log`:12 new regressions failed while19 original tests passed. These reproduce scored pad/wrapper/tool/unassigned IDs, contradictory source/terminator/passage spans, reordered rows/altered known identities, incomplete/wrong-case comparison, absent evidence reasons, impossible/detached captures and missing admission/response seams.

`fix1-red-extra.log`:3 additional regressions failed while31 passed, covering out-of-source offsets/control provenance, captured odds detached from their measured target, and absent actual byte/ID input evidence. `fix1-red-closing.log`:1 closing-piece regression failed while34 passed.

Final focused command is the same offline/no-sync uv command above. `fix1-final.log`: **35 passed in2.04s**. Full patch passes `git apply --check`. No duplicate full suite was run; root owns the joined gate.

Fresh relevant native verification: `rehearsal/contract_token_parity.py` runs the real pinned tokenizer under the existing guarded supervisor and emits exact source-mapped candidate rows. The server environment validates those records through the final contract. All10 rows pass; the four training messages/IDs/labels remain exactly equal to the accepted original preparation. Larch's actual spans preserve both passage markers1 and2. See `fix1-native-parity.json`, `rehearsal/runs/contract-tokenprep-fix1-native/{stdout.log,stderr.log,supervisor.json}`. Native process confirmed exit0 with no stop/monitor error. No model weights were opened, training repeated or held-back reply generated.

One initial token-only verification attempted to import the server contract inside the optional environment and failed because that environment intentionally has no pydantic. The failure is retained in `rehearsal/runs/contract-tokenprep-fix1/`. The corrected split process emits tokenizer evidence from the optional environment and validates it in the already installed server environment; no package was added. All original training/resource evidence and the accepted resource ruling remain unchanged.

## Independent review correction round 2 — ready for scoped rereview

Preserved fix1 source, package, schemas, examples, hashes and full review under `round1/`. Read all four correction findings in `fix1-review.md`; these are fixed-contract corrections, with no new model/recipe design. The fifth admission/route finding remained passed and was not reopened. The authored rows, their IDs/labels, the12-update recipe, original measurement summary and CPU/MPS restore evidence are unchanged. No training or full-suite rerun occurred.

Current full patch SHA-256: `3426a4fab89cb861839735b6ae61dea5e236b1ea195e4521191d34ca1e5b9cdc`. Incremental `fix2.patch` SHA-256: `33ecf915cec51c2a85664624e303a40083acab97bdb9d12e4abf279cda88cce5`. Both schema and example exports, policy export and `deliverable-hashes.json` are regenerated. The full patch now contains six files: the earlier five plus the necessary immutable actual case-input reference, `authored_chat_inputs.json` (11,646 bytes, SHA-256 `af030f8d1ea77bce97831da6748f8038d8b088a495c0899da7be085b1ccb6cb2`).

1. **Mixed token provenance.** `PreparedRow.spans` now holds `TokenSources`, each with original byte length and ordered `SourceSpan` intersections. Each intersection specifies both source offsets and token-local offsets. The intersections must partition every original token byte exactly once, without overlaps, gaps or unequal lengths. Ordinary tokens may therefore have both template and passage fragments; answer/control restrictions apply to every fragment. The native verifier uses the pinned tokenizer's byte-level token spelling to reconstruct original bytes, not decoded single-token display text (which may contain replacement characters). It asserts concatenated bytes equal the actual rendered input before mapping intersections. All passage-byte unions now equal their complete original sources, including first letters and full stops.

Actual Larch examples preserved with their original IDs: position30 token444 ` L` has template byte plus passage1 byte0; position36 token624 `.\n` has passage1 bytes28–29 plus template newline; position40 token41509 ` Pine` has template space plus passage2 bytes0–4; position45 token624 `.\n` has passage2 bytes27–28 plus template newline. The regression reconstructs the actual ` Pine` and `.\n` bytes from the frozen prefix and passage extents. Evidence: `fix2-native-parity.json` and `rehearsal/runs/contract-tokenprep-fix2/stdout.log`.

2. **Successful preparation identity.** `Preparation` rejects any non-pinned base or fixture revision, and `training_inbox` repeats the relevant boundary checks before accepting the four ordered rows. Request DTOs continue to accept a syntactically valid stale digest for a proper endpoint mismatch response. A saved success cannot carry all-zero asset or fixture identity.

3. **Case-owned actual generation inputs.** The new checksum-checked reference stores each public case's actual no-thinking generation prefix and exact original tokenizer IDs. It is generated from the same guarded token-only run, not a reply or model outcome. It pins the authored fixture and asset, tokenizer.json SHA-256, and SHA-256 of the exact UTF-8 `chat_template` string. Every observed comparison arm must match its own case's prefix/IDs and these admitted identities, in addition to its self-hashes, paired-arm agreement and complete comparison recipe checks. Copying authentic Alder input into both Larch arms now fails. The exported case inputs are native references; replies/scalar measurement examples remain clearly synthetic. No inference readiness is conferred.

4. **Measurements separate from optional coordinate.** Step-scoped measured rows/losses are accepted at saved steps1/4/8/12, with the actual completed step's row derived from the frozen cyclic order. The coordinate, when present, remains restricted to step1, its own scored target and before probability. Steps4/8/12 succeed with real row/loss and an explicit absent-coordinate reason; each rejects a wrong row/cursor. Step0 remains distinct from a completed update and cannot claim a measured update row. Unavailable measurements retain their reason and no invented numbers.

### Verification and commands

`fix2-red.log`: all four new regressions failed while35 prior tests passed. The richer provenance representation required updating earlier regressions to mutate the nested intersection fields rather than accidentally passing on an unknown old field. Additional parametrisation checks successful step4/8/12 measurements and the wrong-row negative case at each.

Final focused command remains the documented `UV_CACHE_DIR=... UV_PROJECT_ENVIRONMENT=... PYTHONPATH=... uv run --no-sync --offline pytest tests/test_chat_tuning_contract.py -q`. `fix2-final.log`: **41 passed in2.09s**. Full `task-0.patch` passes `git apply --check` on shared source without applying it.

Native command: installed optional Python runs `/private/tmp/modellab-qwen-contract/rehearsal/contract_token_supervisor_fix2.py`, which invokes `contract_token_parity_fix2.py` under the existing offline native guard. Server Python then validates every emitted row with the final schema, checks each passage's complete byte coverage, and compares the published prefix/IDs with its immutable reference. All10 native rows pass, both Larch markers retain every source byte, and all original train preparation structures/IDs/labels equal the accepted pilot. Supervisor confirmed exit0, reaped child and no stop or monitor error. Only tokenisation ran; no weights, generation, downloads, owner data or live services were used. The separate approved own-model extension remains outside this fixed-fixture correction.
