# Independent review: GPT-2 re-acceptance of 7 December 2026 (run 6 December)

Reviewed: `reacceptance-2026-12-07.md` as committed in 58f4ea6b, SHA-256
`150c5c1aeaddc7f9e720eaea00882be317703482abc8ca32cf53223a2e12f101`. Read-only. My own scripts and outputs are in this folder.

1. **Identity.** At 94299d24 and at HEAD, all 46 lock hashes match and derive source 442880c1…, runtime 39a9ed0a…, policy 630f9100… and guard d4637918…. No commit after 94299d24 touches a locked file. The runner is not a lock member. Across 15,530 evidence JSON files, every identity field matches (3,469 source, 2,040 runtime, 2,019 policy, 2,146 guard). The other values belong to other fields: the scanned model folder's `asset`/`info.source_revision`, and `preparation.policy_revision` 5002c673…, which is the canonical-JSON digest of the same policy file.
2. **Saved states, recomputed.**
   - (a) The originals and the four owned bases equal the provenance hashes: e448a9f2… and b8260b86….
   - (b) Step 0 in all 9 runs (main, de-risk, browser): every LoRA B is exactly zero, A is non-zero, and there are no `optim/` keys.
   - (c, d) Each pair is equal in dtype, shape and bytes: development 4 states and 34 tensors; standard 4 and 320; fault run against the control 41 and 3,946; forced run 2 and 124. Metadata differs only in `product.identity.run_id` and `lineage_revision`, which I excluded because the lineage digest covers each Start's `start_operation_id` (`gpt2_training.py:513`).
   - (e) AdamW: torch single-tensor (`recipe.py`), with no scheduler and no clipping. p1 = p0(1−lr·wd) − (lr/(1−β1))·m/(√v/√(1−β2)+eps), with lr 0.005, β (0.9, 0.999), eps 1e-8 and wd 0.01. In float32, in torch's order, it is **bit-exact** for all 147,456 standard and 128 development scalars. In float64 the maximum error is 2.16e-9 and 1.50e-8, about 1 ulp. The moments are consistent with a single gradient (relative 1.4e-7).
   - (f) The 6 vectors are finite and in [0, 1], their mass is within 2.7e-9 of 1, the listed values equal the raw ones, and the top 8 are listed.
   - (g) Recomputed by forward pass: **10.913000930883946 → 5.663523026422048** over 390 targets, exactly as reported. ln 50,257 = 10.825. The excess of 0.088 is plausible for random weights (logit spread about 0.55, Gaussian bound σ²/2 ≈ 0.15). The report does not explain it.
3. **Custody.** 115 launches, 115 supervisor records and 115 terminals: 114 return code 0, and one −9 (`delivered`) for the forced stage's job `c2123bb4…`. 10 server exits, all 0. De-risk 4/4, browser 8/8. I re-ran `assert_jobs_settled` on all three workspaces: it passes. No sampled PID is alive.
4. **Faults.**
   - Deadline: exactly 900.0 s, with `SessionDeadline` in the server log and prefix {0}.
   - Storage: **now shown.** The refusal comes at `check_storage` (`gpt2_training.py:286`), before `construct_owned`, with no new job or owner. Pad + incoming + reserves ≈ 1.478 GiB, shown rounded down as "1.4 GiB" ✓.
   - Changed base: 409 (http-007115), no work folder, hash restored.
   - Forced: the product's own storage watchdog sent SIGKILL to the group, with the server up, the group gone and the slot free. The report's table does not name the trigger.
   - Recovery: steps 1 to 40, with all 41 states equal.
5. **Memory.** The code matches the rule. `_admitted` is reset for each attempt (`gpt2_training.py:167`), and the 8 GiB floor applies only when `within_running_attempt` is false. There were 11 attempts and 105 segments. The "49 of 8,592" counts samples with *any* server child; with a GPT-2 child alive I get 38 of 5,171. The minimums agree: 8,416,378,880 in a later segment, and 8,556,920,832 in a first segment. No stop occurred. The stop is shown only by tests: `examples/standard_tools/tests/test_gpt2_product_supervision.py` lines 240, 347, 374, 389, 402, 410, 476, and `server/tests/test_gpt2_failure_reasons.py` lines 28 and 145 (not run).
6. **Sandbox: no product gap.** There is only one launch path, `sandbox-exec -p <profile>` (`supervision.py:408`). All 127 `profile.sb` files hash to their recorded revision and share one template. The child refuses itself: `worker.probe()` raises unless all three fences give `PermissionError`, with no handler, so it would exit with no reply. All 127 receipts show `probe` followed by further commands. By launch-time PID mapping (validated 95 of 95), each of the 32 children with no probe line (26 training, 4 scan/admit, 2 compare) has other kernel `Sandbox:` denials. The log's "duplicate reports" lines show macOS coalescing, so this is a **system-log artefact**. That the parent neither records nor checks training probes is an **evidence and defence-in-depth gap**. Fix it in the next locked change; it does not block.
7. **Not shown.**
   - Queued changed preparation: no exact current test. The nearest are `server/tests/test_gpt2_training.py::test_pinned_preparation_replacement_is_refused_while_run_receipt_is_held` and `server/tests/test_gpt2_run_guard.py::test_checked_queued_run_is_safe_before_constructor`.
   - Runtime drift: `test_gpt2_product_supervision.py::test_worker_rejects_runtime_drift_before_opening_bundle`.
   - Injected memory: the tests in item 5.
   - Browser Stop, Continue and error states: none.

   All are known limits, not blockers.
8. **Activation.** Correct. The printed values equal the documented command's output. The key mapping, the integers 1 and 40, 16,384 B, no duplicate keys, one link, the owner and mode rule, and unread report digests all check out. The report leaves out the sources-file format and the macOS 15.6.1 / M2 Max pin, which `docs/fine-tune-your-model.md` covers.
9. **Truthfulness.** Substantively truthful. The small overstatements:
   - "Nothing else was running": `conditions-main.txt` shows another agent's pytest.
   - The 49/8,592 basis.
   - "49,000 lines" counts duplicates; the file has 31,226 lines.
   - The forced trigger is not named.

| Requirement | Verdict | Note |
|---|---|---|
| Identity (46 members, 4 revisions, all records) | Confirmed by my own recomputation | HEAD unchanged |
| Base hashes unchanged | Confirmed by my own recomputation | 6 folders |
| Step 0: B zero, optimiser empty | Confirmed by my own recomputation | 9 runs |
| Interrupted equals control | Confirmed by my own recomputation | run_id and lineage excluded |
| Fault run 41 states equal | Confirmed by my own recomputation | 3,946 tensors |
| AdamW first update | Confirmed by my own recomputation | bit-exact in float32 |
| Comparison vectors | Confirmed by my own recomputation | |
| Held-back loss 10.913→5.664 | Confirmed by my own recomputation | random-weight excess plausible |
| Launches and exits, settlement | Confirmed from product records | guard re-run |
| Deadline 900 s | Confirmed from product records | |
| Storage refusal before copy | Confirmed from product records | size consistent |
| Changed base 409, restored | Confirmed from product records | |
| Forced teardown | Confirmed from product records | storage watchdog |
| Recovery to 40 | Confirmed by my own recomputation | |
| Memory rule | Confirmed from product records and code | stop path tests only |
| Sandbox | Confirmed from product records and code | evidence gap only |
| Browser (development) | Plausible, not independently confirmed | Playwright log only |
| Queued changed preparation | Not shown | known limit |
| Activation steps | Confirmed | use the doc for sources and platform |

**Judgement:** The evidence supports the owner issuing an approval receipt for identity 442880c1…, citing this report's SHA-256 and this review's. Record as known limits: the queued changed-preparation case and the memory stop are not shown live; browser Stop, Continue and error states are not covered; training-segment probe results are not recorded by the parent, to fix in the next locked change.
