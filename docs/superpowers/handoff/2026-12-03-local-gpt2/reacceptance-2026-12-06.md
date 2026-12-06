# Local GPT-2 re-acceptance, 6 December 2026

This re-runs the acceptance recorded in [product-acceptance.md](product-acceptance.md)
against the current product source. It is not an approval receipt. Nothing was
activated, and the owner's lab (port 8321) and `data/` folder were not touched.

## Identity and conditions

- Source identity `a6e14ddc8c2e46166aeb2feca64b3d7713fbf6a0373ed32e8c96df5b26c4f791`
  (46 lock members, every hash matching), commit `55e7f43`. Runtime
  `39a9ed0a…e568e3`, policy `630f9100…f9d9fe`, guard `a312545f…a80997`.
- Apple M2 Max, 32 GiB, macOS 15.6.1. Examples interpreter Python 3.13.5 with the
  pinned packages. Disk free 61.5 GB (floor 6 GiB). Available memory at the start
  11.5 GB against the 8 GiB (8.59 GB) floor: only about 2.9 GB of headroom.
- Inputs: Codex's locally authored random bundles, still in `/private/tmp`, with
  hashes matching `authored-fixture-provenance.json` and the round 8 inventories
  (standard 124M `e448a9f2…`, development `b8260b86…`). Nothing was downloaded.
- Frozen installation: `git archive HEAD` extracted to the scratch folder, with a
  clone of `examples/standard_tools/.venv` and the current `web/dist`. The server
  ran from it (`lsof` showed only snapshot files open); the source freeze was
  checked equal before and after every stage.

## Commands

All with `PY=server/.venv/bin/python` of the checkout and `I=<snapshot>`:

1. Runner tests: `uv run --locked --offline pytest tests/test_gpt2_product_acceptance.py tests/test_gpt2_product_acceptance_faults.py -q`
   (72 passed, 1 skipped); the real-app test with
   `MODELLAB_ACCEPTANCE_TEST_INSTALLATION=$I $PY -m pytest …/test_gpt2_product_acceptance.py -n 0` (37 passed).
   Under the examples interpreter that test fails: it starts the server with
   `sys.executable`, which has no FastAPI. Use the server interpreter.
2. De-risk: scratch `derisk.py` (scan, admit, prepare, one update on the 124M base).
3. `$PY $I/examples/standard_tools/gpt2_product/acceptance.py run --execute --installation $I --python $PY --port 8397 --standard … --development …`
4. `$PY -m gpt2_product.acceptance_faults deadline|resource --execute --case standard-40 --control-run 6a3135eda7d9 …`;
   then scratch `successor.py corrupt|finish`, `teardown.py`, `queue_proof.py`.
5. `gpt2-acceptance.spec.ts` with `MODELLAB_GPT2_BROWSER_ACCEPTANCE=1` against a restarted disposable server.

## Results

| Requirement | Evidence | Status |
| --- | --- | --- |
| Both sizes: scan, admission, whole-document preparation, goal 3, Stop at 1, fresh-server Continue to 3 | Main run, exit 0, 17 min 44 s; development `903133c4b7e7`/`cd69c0e9a034`, standard `f990efae2670`/`12b62a73639f` | re-accepted |
| Full 40 updates, 41 saved states, comparison at 0 and 40 | `6a3135eda7d9`: finished 40, 41 states; held-back loss 10.913 → 5.664 (390 targets) | re-accepted |
| Base hash unchanged | Owned bases equal originals before and after; originals unchanged | re-accepted |
| Zero effect and empty optimiser at step 0 | All 5 runs: every LoRA B tensor zero, no optimiser entries | re-accepted |
| Interrupted run equals uninterrupted control | Steps 0–3, every named tensor and normalised metadata equal (both sizes) | re-accepted |
| AdamW first update from saved moments | 147,456 scalars, maximum error 2.16e-9; development 128, 1.50e-8 (own float64 recomputation) | re-accepted |
| Comparison vectors | 6 raw probability vectors: finite, in [0, 1], mass within 3e-9 of 1, equal to the reported tokens, top 8 included | re-accepted |
| Child exits and settlement | 69 receipts, all exit 0; 83 sampled identities gone; native lock free; settlement guard passed | re-accepted |
| Whole-attempt deadline (900 s) | Run `ed1302c02313` paused at step 0, failed after the deadline; server log `TimeoutError: Product session deadline`; prefix {0} unchanged | re-accepted |
| Storage budget refusal | Runner stage failed its own assertion, exactly as Codex's did (counts the pre-launch `launch.json`). Constructor `registered_without_launch`; server log `whole-attempt storage budget exceeded` (1.58 GB over the 1 GiB temporary cap); prefix unchanged; pad removed | product behaviour shown; runner stage failed |
| Changed owned base refused before allocation | Continue refused 409, no new work folder, intent and saved files unchanged; original weights restored (`e448a9f2…`) | re-accepted (scratch successor driver) |
| Recovery after faults | First Continue stopped at step 21 by the memory floor (see below). Second Continue reached 40; all 41 states equal the control | re-accepted |
| Queued job with changed preparation | Run `70dea12e0312`: `Pinned preparation differs.`, 0 constructor calls, original restored | re-accepted (adapted historical helper) |
| Teardown | Stop in the update segment at 8.0 s and 12.7 s: child and group gone, slot acquired while the server was still up. Forced path: child killed (−9, signal delivered); all sampled identities gone afterwards | re-accepted |
| Browser flow (real development child) | 1 passed in 35.4 s; run `717ba525c31a`; 1440/390 px, Light and Dark | re-accepted |

### What failed and why

- **Storage stage.** The committed runner's assertion is wrong (the product writes
  `launch.json` before its last storage check), so the stage is recorded as failed.
  The corrupt stage requires that stage, so changed-base and finish ran in a scratch
  driver that copies the runner's code and names the deadline journal by hash.
- **Memory floor during finish.** Before the `save` command at step 21, available
  memory was 8.56 GB, below the 8 GiB floor. The product refused, killed the child
  and kept states 0–21. That is the guard working on real host memory, not a defect.
  A fresh Continue then finished. On this machine the 124M path runs with little
  headroom: the lowest sample in the main run was 8.65 GB.
- **My own harness errors.** One teardown attempt passed a `/var/…` path. The
  product's acceptance-location check refused to start (server 11). The later checks
  used a new workspace.

## Sandbox denials

`log stream` ran during the de-risk job and from 05:44 to 06:41 (all the stages above).
**No `process-exec` or `signal` denial came from any child.** Child denials were all
writes:

- `<job>/outside-output`: 144 in all (4 de-risk, 140 later), one per child. This is
  the guard's own probe and is expected.
- `__pycache__` writes into the installation: 1,965 in all. The worker runs `-I`,
  which ignores `PYTHONDONTWRITEBYTECODE`. Python continues without its cache.
  Harmless.
- `/dev/dtracehelper`: 216 in all, harmless.

Other lines came from macOS services (calaccessd, trustd, mobileassetd and others),
not from the lab.

## Measured peaks against policy

| Measure | Peak | Limit |
| --- | --- | --- |
| Child RSS | 2,510,864,384 B | 4 GiB |
| Job storage | 647,539,916 B | 2 GiB |
| Temporary storage | 576,817,005 B | 1 GiB |
| Lowest available memory | 8,556,494,848 B | stop floor 8 GiB |

These are sampled values, with storage counted over the whole attempt. They are not
a claim about unobserved peaks.

Not re-run: the injected-memory and harmless-custody pytest selections; the
deliberate runtime-drift case, which is still covered only by unit tests.

Evidence is in
`/private/tmp/claude-501/-Users-tylerallen-Documents-projects-outpost-model-/fcb70980-8d5a-42ca-8e20-4f089fcec6e1/scratchpad/gpt2-accept/`
(`evidence/`, `logs/`, `main-audit.json`, the scripts). That folder is temporary.
The workspaces and model copies were deleted. The digest of the deliberately changed
weights is kept.

## What the owner does to activate

The lab checks the receipt in `fine_tuning/gpt2_assets.py` (`GuardedExecutor._approval`)
and `gpt2_contracts.py` (`ApprovalReceipt`, `approval_matches`):

1. Deploy a snapshot of a commit whose lock still gives identity `a6e14ddc…`, with
   `examples/standard_tools/.venv` inside it. The interpreter is looked up there, and
   its package versions must match the policy exactly.
2. Print the identity from that installation:
   `cd <installation>/server && .venv/bin/python -c "from modellab.fine_tuning.gpt2_assets import GuardedExecutor; from modellab.fine_tuning.gpt2_runtime import _snapshot; print(_snapshot(GuardedExecutor(), lambda: None)[1])"`
3. Write the receipt as JSON of at most 16,384 bytes, with exactly these keys and no
   others: `schema_version` 1; `policy_sha256` (`policy_revision`);
   `worker_source_revision` (`source_revision`); `runtime_revision`;
   `guard_policy_revision` (`guard_revision`); `accepted_shape_classes`
   (`["development","standard124m"]`); `maximum_start_steps` 40;
   `acceptance_report_sha256` (`shasum -a 256` of this file); and
   `independent_review_sha256` (the reviewer's report). The file must be owned by
   the lab's account and not writable by group or others. No folder in its path may
   be a symbolic link (use `/private/tmp`, not `/tmp`).
4. Start the lab with `MODELLAB_GPT2_APPROVAL_FILE=<receipt>` and
   `MODELLAB_GPT2_SOURCES_FILE=<sources json>`.

Before native work, the lab compares the four identity digests and the model's
shape class with the installed files. It records the receipt's SHA-256 with each
admission. It checks only that the two report digests are 64 hexadecimal
characters. It does not open those files. Keeping the digests tied to the report
and the review is up to the owner.
