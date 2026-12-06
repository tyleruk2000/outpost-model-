# Local GPT-2 re-acceptance, 7 December 2026 report (run on 6 December)

This re-runs the acceptance for the current product source. It is not an approval receipt.
Nothing was activated. The owner's lab (port 8321), the try-out copy (port 8399) and
`data/` were not touched. Every server used port 8397. No owner models or datasets were used.

## Identity and conditions

- Source identity `442880c1c8ae22044629b4cb163610ba288958bf8f298d5dbdb66ecd3d5d895f`: 46 lock
  members, each hash matching the committed file. Runtime `39a9ed0a…e568e3`, policy
  `630f9100…f9d9fe`, guard `d4637918…97fc8`. Derived with the lab's own `_snapshot` in the
  checkout and in the snapshot. Every `source_revision` in all 115 launch and supervisor
  records of the main workspace is this one.
- Runner hardening commit `94299d24`. The snapshot is `git archive 94299d24`. The runner is not
  a lock member, and the identity is unchanged. `web/dist` was built inside the snapshot from that
  commit. The examples `.venv` was cloned from the checkout because an offline `uv sync` lacked one
  wheel. Its package versions match the policy.
- Machine: Apple M2 Max, 32 GiB, macOS 15.6.1 (24G90). At the start of each stage, free memory
  was 9.55–10.93 GB and free disk 58.5–60.6 GiB. Another agent's Playwright run was waited out
  first; nothing else was running.
- Inputs: the authored bundles in `/private/tmp`. Their hashes match
  `authored-fixture-provenance.json` (standard `e448a9f2…`) and the round-5 inventories
  (development `b8260b86…`). Nothing was downloaded.

## Commands

All are listed in full in `EVIDENCE.md`. Main run:
`$PY $I/examples/standard_tools/gpt2_product/acceptance.py run --execute --installation $I --python $PY --port 8397 --standard … --development …`.
Fault stages: `$PY -m gpt2_product.acceptance_faults <stage> --execute --workspace $W --installation $I --python $PY --case standard-40 --control-run 8411d27e585c --preparation-id be22601f… --port 8397`.
The stages ran in order: deadline, resource, corrupt, finish, forced. The committed runner was
used, with no scratch copies.

## Results

The main workspace is `modellab-gpt2-acceptance-zqfsoxkq`. Files named below are in the evidence
folder.

| Requirement | Evidence | Status |
| --- | --- | --- |
| Runner hardening (S1, N1, N2) | `94299d24`, 100 passed and 1 skipped; real-app test 37 passed | shown |
| Both sizes: scan, admission, whole-document preparation, goal 3, Stop at 1, fresh-server Continue to 3 | Main run exit 0, 17 min 40 s. Development `3e707b34c022`/`57f06cf6eb2c`, standard `b50a468eb13a`/`4c106c74e91b` | shown |
| 40 updates, 41 states, comparison at 0 and 40 | `8411d27e585c`: 41 states; held-back loss 10.913 → 5.664 over 390 targets | shown |
| Base hashes unchanged | Originals and both owned bases equal the authored files after all stages (`audit-final.json`) | shown |
| Step 0: zero adapter effect, empty optimiser | All 7 runs: every LoRA B tensor zero, 0 optimiser entries | shown |
| Interrupted equals control | Restart pairs: 4 states each. Fault run `13f1abe87927` against the control: 41 states, 3,946 tensors, equal apart from run identity | shown |
| AdamW first update from saved moments | Recomputed in float64 with the recipe's betas, eps and weight decay. 147,456 scalars, maximum error 2.16e-9; development 128, 1.50e-8 | shown |
| Comparison vectors | 6 raw vectors: finite, in [0, 1], mass within 2.8e-9 of 1, equal to the listed values, top 8 listed | shown |
| Every launch has an exit | 115 launches and 115 receipts: 114 with exit code 0, 1 forced (−9, the forced stage). 10 server exits, all 0. Sampled identities gone; model slot free. Settlement guard passed (`settlement-guard-*.txt`) | shown |
| 900 s deadline | Run `13f1abe87927` was paused at step 0 after a quiet pause, then failed at 900.0 s. The screen message: "Stopped: this attempt reached its 15-minute time limit. Saved states up to step 0 are kept." Prefix unchanged | shown |
| Storage refusal | After the quiet pause, a sparse pad of 1 GiB + 1 B was placed and the run resumed. Result `gpt2_storage_stopped`: "…working files would take 1.4 GiB, over their 1 GiB limit." Prefix {0, 1} unchanged; no new constructor owner or job folder, so the refusal came before any copy | shown |
| Changed owned base | Continue refused with 409; intent and work inventories and saved files unchanged; original `e448a9f2…` restored | shown |
| Queued job with changed preparation, refused before the constructor | The runner has no stage for this, and it was not re-run | not shown |
| Forced teardown | Run `a1250e843bad`: SIGKILL delivered (−9) during `restore` of the segment after step 1, with the server up. Child and group gone; the model slot was acquired. No descendants existed to check. Prefix {0, 1} unchanged and equal to the control | shown |
| Recovery to 40 | One Continue from step 1 reached 40 (the whole stage took 11 min 42 s). All 41 states equal the control. The new retry path was not needed, so it was not exercised live | shown |
| Memory rule | See below. Neither a memory refusal nor a memory stop occurred | partly shown |
| Browser (development model) | 1 passed in 36.4 s, run `93593fa5a6ce`, saved steps [0–3], 1440 and 390 px, Light and Dark | shown |

## Memory

The records do not store which floor each check used. `memory_floors.py` derives it from
the attempts recorded in `launch.json` and from the code. There were 11 attempts and 105
training segments. The first segment of each attempt (11) was held to 8 GiB at launch and
before `inspect` and `open`/`restore`. The other 94 segments, and every `update` and `save`,
were held to 4 GiB. The 10 scan, admission, preparation and comparison children were held to
8 GiB.

Of 8,592 samples taken with a child alive, 49 were below 8 GiB. The lowest was 8,416,378,880 B,
in a later segment of the 40-update run, which carried on: the new rule working. The lowest sample
while a first-segment child was alive was 8,556,920,832 B. It caused no refusal; samples cannot
show which command it coincided with. The 4 GiB stop was never approached, so no memory message was
seen.

## Measured peaks against limits

- Child RSS (receipts): 2,470,395,904 B against 4 GiB. The sampled sum across children was
  2,487,304,192 B.
- Whole-attempt job and temporary bytes in normal attempts: 647,532,447 B against 2 GiB, and
  576,809,536 B against 1 GiB. The forced attempt recorded 1,579,006,862 B of temporary bytes
  because of the deliberate sparse pad.
- Lowest free memory: 8,416,378,880 B.

## Sandbox denials

The capture ran from the de-risk job to the end of the browser run, filtered only on "deny". The
de-risk window was cross-checked with `log show`. All 127 children were attributed by sampled
process ID or by the job folder their probe named. Their denials, by kind:

- file-read-data: the probe's outside read (95), `/private/tmp` (95), `~/.CFUserTextEncoding` (349).
- file-write-create: the probe's outside write (95).
- file-write-data: `/dev/dtracehelper` (190).
- network-outbound: the probe's connection to 127.0.0.1:9 (95).
- network-bind: `local:*:0` (95).

There were no `process-exec`, `signal`, `mach-lookup` or `__pycache__` denials from children, and
none from the server. The other 49,000 or so lines came from macOS services (mach-lookup,
user-preference, iokit and others).

**Gap.** All 127 children ran the probe, but only 95 left probe denials in the log. The log is
therefore an incomplete sample. For admission, preparation and comparison children, the parent
checks the probe's result. For training segments it neither checks nor records it, and 26 of the
111 training children have no probe record. This is not a failure, but it should be decided on.

## What failed

Nothing in the product. Two errors were my own and are recorded: the first browser launch failed
because the server log was renumbered (no work was done), and an audit filter missed the fault
pairs. Both were fixed and re-run.

## Not run

- Memory refusal and memory stop.
- The queued changed-preparation case.
- The runtime-drift and injected-memory unit selections.
- Browser coverage of Stop, Continue and error states.

## What the owner does to activate

These steps are from `docs/fine-tune-your-model.md`, checked against `gpt2_assets.py`
(`GuardedExecutor._approval`, `read_metadata`, `strict_json`) and `gpt2_contracts.py`
(`ApprovalReceipt`).

1. Run `git archive 94299d24 | tar -x -C <installation>`, in a folder without links that is not in
   `/tmp`.
2. Run `uv sync --locked --python 3.13` in `examples/standard_tools`, then `uv sync --locked` in
   `server`.
3. Run the documented identity command. For this identity it printed:
   `policy_revision 630f9100b647de084c1af70ceb086f9ea29cc89401e35f97aeac7cc593f9d9fe`,
   `source_revision 442880c1c8ae22044629b4cb163610ba288958bf8f298d5dbdb66ecd3d5d895f`,
   `runtime_revision 39a9ed0a39d7cdfb5958d1a80c5fe2cab7ecff856e3aab5bed8053a757e568e3`,
   `guard_revision d4637918ac8523ff0da8f8d86e91ab73b239594eebff706099ea88a415d97fc8`.
4. Write the receipt with these keys:
   - `schema_version` 1;
   - the four values above, under `policy_sha256`, `worker_source_revision`, `runtime_revision`
     and `guard_policy_revision`;
   - `accepted_shape_classes` `["development","standard124m"]`;
   - `maximum_start_steps` 40;
   - the two report digests.

   The file must be at most 16,384 B, with no repeated key, one link, owned by the lab's
   account, and not writable by group or others. Then run `chmod 600` on it.
5. Stop the lab on port 8321, then start it with `MODELLAB_DATA`,
   `MODELLAB_GPT2_APPROVAL_FILE` and `MODELLAB_GPT2_SOURCES_FILE`, without
   `MODELLAB_GPT2_ACCEPTANCE`.

The lab never opens the reports the two digests name. No receipt was created.

## Evidence

`/private/tmp/claude-501/-Users-tylerallen-Documents-projects-outpost-model-/fcb70980-8d5a-42ca-8e20-4f089fcec6e1/scratchpad/gpt2-accept-2/`
holds `EVIDENCE.md`, the scripts, the logs, the audits and the snapshot. The workspaces, with every
saved state and journal, are kept under
`/private/var/folders/ph/bmmc3r015h16lyfcr3rz4j1c0000gn/T/` (`modellab-gpt2-acceptance-efn1zf68`,
`-zqfsoxkq`, `-bfoo4er0`). Both locations are temporary, so copy them before any reboot or cleanup.
