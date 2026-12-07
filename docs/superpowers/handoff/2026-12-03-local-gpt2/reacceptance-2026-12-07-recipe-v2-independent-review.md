# Independent review: GPT-2 acceptance for recipe v2, 7 December 2026

Reviewed: `reacceptance-2026-12-07-recipe-v2.md` as committed in 6e3e4a15, SHA-256
`217845fc98396d0c2f1d8c8a952cf99f84d142c74b1186434250563b410e5efa` (confirmed). I had no
part in the run. My scripts and outputs are kept, not committed, in
`.evidence/gpt2-acceptance-2026-12-07-independent-review/`. I wrote them myself and did
not call the runner's checking functions, except where I was attacking those functions.

## Verdict: CONFIRMED WITH LIMITS

Every measured claim I could recompute matches the evidence. The identity is the code the
owner will run. The limits are listed below. They are known limits, not blockers.

Found first, and not softened:

- **The runner's profile check could not fail for the case that matters most.**
  `profile_rules` only required the lines `(deny network*)`, `(deny process-exec)` and
  `(deny signal)` to be present. In a sandbox profile a later rule overrides an earlier
  one, so an appended `(allow network*)`, `(allow process-exec*)`,
  `(allow process-exec (subpath "/"))` or `(allow signal)` passed. **Fixed test-first in
  f736f0c3:** the rules naming default, network, process or signal operations must now be
  exactly the six expected, once each. This does not change the run's result. All 210
  recorded profiles in the six workspaces have that exact shape and pass the tightened
  check, including the 115 in the main workspace. The run's own check covered only the
  first 69 of those 115.
- **`segment_guards` trusted the index.** A step the index left out escaped the probe
  check. Fixed in the same commit: with a goal, steps 0 to the goal must all be committed.
  All recorded runs pass.
- **A factual error in the report.** The results table cites `20dc…` as the index the
  product wrote back. That hash belongs to attempt 1's index, which the runner restored
  itself. The accepted run's index is `c5925c19…`, and the product did write it back byte
  for byte, so the claim stands. I appended a dated correction note to the report.
- No product bug was found.

## Identity

| Check | Result |
|---|---|
| `scripts/relock.py --check` | Every lock unchanged; `gpt2_product` `672f2ad3…`, `gpt2_tuning` `ffeada1e…` |
| My own hashing of all 46 lock members, at the worktree, 1d6aa8bc, 1cc8b72e and HEAD (via `git show`) | 0 mismatches at each; source `672f2ad3948f6c3b457c5858decc25ffe0a64b274a381a22e73cd35172210346`, runtime `39a9ed0a39d7cdfb5958d1a80c5fe2cab7ecff856e3aab5bed8053a757e568e3`, policy `630f9100b647de084c1af70ceb086f9ea29cc89401e35f97aeac7cc593f9d9fe`, guard `da422373a0a5b08f36cbac0714cad9416c6da83572dc4b61bc00cc487da0347b`. All equal the report |
| Documented command (step 3 of "Turn local GPT-2 training on"), run in the checkout | Prints the same four values |
| 1d6aa8bc..HEAD and 1cc8b72e..HEAD | Only docs and `acceptance.py` change; no lock member; the runner is not a lock member |
| Records | All 134 supervisor records (main, upgrade, de-risk, browser) name source `672f2ad3…` |

## Evidence integrity

- `MANIFEST.sha256` hashes to `41b5aad2770accea98d83b3200e6990f0e1731a8002b2cb9922576a5170c83b1`.
- `shasum -c` passes on all 30,046 entries. The folder holds exactly 30,046 other files,
  so no file is unlisted.
- The workspaces are complete: data, saved states, owned bases, work folders, receipts
  and the fault journal. That is enough to recompute everything below, unlike the first
  acceptance.

## What I recomputed (my numbers beside the report's)

| Claim | Report | Mine |
|---|---|---|
| Recipe v2 in every state | 4+4+4+4+41 states | **169 states across 5 workspaces**: main 100, attempt 1 59, upgrade 4, browser 4, de-risk 2. Every one names `gpt2-prose-cpu-v2`, `gradient_clip_norm` 1.0 and `constant` |
| AdamW, first update | 2.16e-9 standard, 1.50e-8 development | 2.157e-9 (7 standard runs), 1.495e-8 (3 development runs), in float64 |
| AdamW, every update | Not claimed | All 40 updates of the control, 5,898,240 scalars. In float32, in torch's single-tensor order: **0 mismatches (bit-exact)**. In float64: at most 1.60e-8 |
| Step 0 | B zero, no optimiser state | Confirmed in all 10 runs that have step 0 |
| Clipped updates | 8: 2, 3, 5, 24, 29, 33, 35, 37 | Same 8. Their norms from first moments: 0.99999903 to 1.00000012. All 40 equal `pre·min(1, 1/(pre+1e-6))` (torch's clip) within 2.4e-7. An independent estimate from the second moments agrees within 7.7e-7 (relative) |
| Largest norm after clipping | ≤ 1.0 | 1.0000001236 |
| Losses: recorded = replay | Identical | 40 of 40 equal exactly |
| Held-back loss, standard | 10.913 → 5.425 (390 targets) | **10.913000930883946 → 5.424790701843225** over 390 targets. I wrote my own forward pass from the raw safetensors (base read-only, LoRA scale 8/4), without transformers or product code |
| Held-back loss, development | 5.5610 → 5.5605 (518) | 5.561012 → 5.560510 over 518 |
| Base hashes | Unchanged | Both originals, 7 owned bases and 9 source copies equal `e448a9f2…` or `b8260b86…`; standard equals the provenance file |
| 41 states equal the control | Shown | 41 of 41 equal by per-tensor SHA-256 (3,946 tensors); metadata equal apart from `run_id` and `lineage_revision` |
| Replay equals saved | 40 of 40 | 40 of 40 by tensor and by parsed metadata. Only 23 of 40 files are byte-identical, because the header orders `manifest` and `product` differently. That is not a content difference, and the report did not claim byte equality |
| Launches | 115, one −9 | 115 in main (114 exit 0, one −9 `delivered`); upgrade 7, de-risk 4, browser 8, all 0 |
| Peaks | Child RSS 2,493,497,344 B; job bytes 1,581,431,243 B | Same |

**Can moments identify the norm after clipping?** Yes, exactly in exact arithmetic. Torch
stores the uncorrected `exp_avg`, so bias correction never enters. With `m_0 = 0`, the
first update gives `g_1 = 10·m_1`. `g_t = (m_t − 0.9·m_(t−1))/0.1` is exact for the
clipped gradient because clipping scales `.grad` in place before `step()`. Float32 storage
of `m` adds an error of about 1e-7 at these sizes.

**The blind spot is that the runner's check is only an upper bound, with a tolerance of
1e-3.** I tested it on mutated copies:

- A clip at 0.5 instead of 1.0 passes.
- An unclipped norm of 1.0009 passes.

That clipping happens at 1.0, and only when needed, is shown only by setting the
moment-recovered norms against the replay's norms before clipping. The run did that in
`audit/clipping-crosscheck.json` and I did it again. The runner itself does not do it. The
replay is the product's own code run again, so it is not an independent check of the
gradients before clipping.

## Attacks on the runner's new checks (mutated copies of real evidence)

| Mutation | Outcome |
|---|---|
| Step 17 names recipe v1 | Caught |
| Update 2 left unclipped (norm 2.16) | Caught |
| Update 2 at 1.0009 / clip threshold 0.5 | **Missed** (upper bound only; see above) |
| Segment evidence: `network_refused` false / guard removed / version 1 | Caught |
| Index omits steps (step 5 unguarded) | **Missed → fixed** (f736f0c3) |
| Profile: `deny network*` removed / `/bin/sh` added to the exec rule | Caught |
| Profile: `(allow network*)`, `(allow network-outbound …)`, `(allow process-exec*)`, `(allow process-exec (subpath "/"))`, `(allow signal)` appended | **Missed → fixed** (f736f0c3) |
| Publication: the index written back differs by one byte (first or third-last byte) | Caught ("changed by something else") |
| Deletion confirmed (200) while in use / refused with another code | Caught |
| Refused Continue also rewrites an earlier record | Caught |
| Refused Continue changes an extra top-level ledger value | Not caught. This cannot happen with the product: `_intents` refuses any key outside `version`, `current` and `operations` |

## Stages read against the claims

- **Deadline.** The budget is exactly 900.0 s. The terminal was observed 0.19 s after it,
  the error was `gpt2_deadline`, and the prefix was {0}. Real.
- **Storage.** The pad is sparse: 1 GiB + 1 B apparent, 0 B allocated. The refusal is the
  product's 1 GiB working-file limit, not disk pressure. It came with no new job or owner.
  The report says "pad" but not "sparse" in this row; the correction note says so.
- **Changed base.** Exactly one byte changed, at offset 14,944 (the first tensor byte,
  0x00 → 0x01, giving SHA-256 `9ef4e487…`). Continue returned 409, and the base was
  restored to `e448a9f2…`.
- **Forced.** A real SIGKILL. The supervisor recorded −9 `delivered` with stop reason
  `ValueError` (the product's storage watchdog). It came after `probe` and `inspect`,
  during `restore`. The group was gone and the prefix {0, 1} unchanged.
- **Publication.** The interruption was placed on disk with the server stopped, as the
  report says. The product classified it `incomplete`, then `recoverable`, refused Finish
  and Continue as claimed, and Finish wrote back `c5925c19…` exactly.
- **Older copy.**
  - The copy was made by `442880c1…` code, was listed `unavailable` with `older_copy`, and
    was deleted (7 files, 25,752 B).
  - While the run was `running` before and after, the copy and the preparation were
    refused with 409 `training_busy`.
  - Once the run had finished, both were refused with `deletion_in_use`, naming the 2
    preparations and the run.
  - The spare preparation was deleted (2 files, 43,408 B).
- **Load 9.01 at the older-copy start.** It does not matter for what that stage shows.
  Listing, refusal and deletion are not sensitive to timing or load. Available memory was
  11.6 GB, above the 8 GiB floor, and the run inside the stage trained to 3 with recipe v2
  and 4 guarded steps.
- **Browser.** 1 passed in 38.3 s with 8 clean children, according to the Playwright log
  and the custody record. It is plausible, but I did not confirm it independently.

## The three runner fixes

1. **zsh quoting.** A harness error; nothing ran. Honest.
2. **Ledger.** An honest fix, not a loosening. Continue records its intent before the
   worker refuses (`gpt2_training.continue_run`). The check requires:
   - the same keys and version;
   - every earlier record unchanged;
   - exactly one appended record, of kind `continue`, with this request's operation ID;
   - `current` pointing at that record;
   - work files unchanged.

   The preview, the saved read and the refused Finish are still checked for "nothing
   changed" before the Continue. It is exact for the product's ledger schema. It does not
   check the new record's `request_revision`.
3. **`training_busy`.** Honest. `confirm` enters `kind.lock`, which for GPT-2 kinds is
   `_custody` and takes the heavy slot, before it checks `kind.working`
   (`deletion.py` 362–367). So a held slot returns `training_busy`. The preview must still
   be blocked with a `working` reason, and the status must be 409.

Observation (product text, minor):

- The 409 message for Finish on an *incomplete* save is "The interrupted save changed
  since the preview". Nothing changed; the save simply cannot be finished. The page offers
  Finish only for `recoverable` (`Gpt2FineTuningResult.tsx` line 142), so only a direct API
  call sees it.
- `training_busy` says "The shared training slot is busy or closing", which is less
  specific than the preview.

## What the run does not show

The report's list is accurate. I would add:

- A server (parent) killed mid-run. Only the child was killed here.
- Activation through a real approval receipt, from a `git archive` installation. The run
  used `isolated_acceptance` mode in the checkout.
- The clipping threshold itself, as above. Shown only by the replay cross-check.
- Pretrained GPT-2.

All of these are acceptable for activation as known limits. Each path is covered by unit
tests, and the publication recovery was exercised with the product's real files; only the
timing of the interruption was staged. Two can be closed cheaply later without changing
the product:

1. **A real kill between two writes.** The product has no pause hook. Start the acceptance
   server with a test-only `sitecustomize.py` on `PYTHONPATH`, outside every lock. It wraps
   `gpt2_publication._write_index` so that `before_commit` for step N sends SIGKILL to the
   server itself, after `.complete.json` is written and before `os.replace`. Then restart
   normally and run `publication_case`'s recoverable checks.
2. **Browser Stop, Continue and error states.** Add a Playwright spec to the development
   browser workspace (port 8397, authored model): Start with goal 3, Stop after step 1,
   check the stopped state and keyboard focus, Continue to 3. For an error, change one
   byte of the owned base and check the Continue message. That takes about 2 minutes.

## Re-run for real

I re-ran the replay from HEAD f736f0c3, using `acceptance.py replay` on an APFS clone of the
control run and its owned base in my scratch folder.

- Conditions: 1-minute load 7.70, available memory 12.9 GB. Port 8321, port 8399, `data/`,
  Ollama and the network were not used.
- 40 of 40 states equal the saved ones by tensor and metadata, and all 8 updates were
  clipped.
- Every update's loss, norm before clipping, `clipped` flag, windows and targets are
  identical to the recorded `replay.json`.
- Wall time 32.9 s against 38.9 s recorded.
- The base hash was unchanged.
- Only `file_sha256_equal` differs: 22 of 40 now against 23 recorded. The header's key
  order varies between saves, so a saved file's bytes are not reproducible even when its
  content is. Nothing in the product relies on that.

## Tests run (after f736f0c3)

- Runner tests (`test_gpt2_product_acceptance*.py`): 132 passed, 1 skipped. That is
  123 + 9 new.
- Server tests selected by `-k "gpt2 or relock or lock or native_pilot or deletion_model"`:
  924 passed.
- Examples suite with `MODELLAB_AUTHORED_GPT2=/private/tmp/gpt2-fullsize-authored-v3`:
  614 passed, 5 skipped. That is 605 + 9 new.
- `test_native_pilot_profile.py` and `test_native_pilot_sandbox.py` with
  `MODELLAB_AUTHORED_GPT2`: 50 passed.

## What the owner cites when activating

| The command prints | The receipt's key | Value |
|---|---|---|
| `policy_revision` | `policy_sha256` | `630f9100b647de084c1af70ceb086f9ea29cc89401e35f97aeac7cc593f9d9fe` |
| `source_revision` | `worker_source_revision` | `672f2ad3948f6c3b457c5858decc25ffe0a64b274a381a22e73cd35172210346` |
| `runtime_revision` | `runtime_revision` | `39a9ed0a39d7cdfb5958d1a80c5fe2cab7ecff856e3aab5bed8053a757e568e3` |
| `guard_revision` | `guard_policy_revision` | `da422373a0a5b08f36cbac0714cad9416c6da83572dc4b61bc00cc487da0347b` |

Use the values the command prints in the installation, as the activation steps say. The
following commits all give these values: 1d6aa8bc, 1cc8b72e, 6e3e4a15, f736f0c3, and the
commit that adds this review.

- `acceptance_report_sha256`: the report with its correction note,
  ``55298f29a0e3473e103d3b13656f18c6207af870ba8b26977b4350f89d9c5eef`. That is the original `217845fc…` plus the dated correction note`.
- `independent_review_sha256`: this file's SHA-256 as committed. It is given in the ledger
  row and in the commit message, because a file cannot contain its own hash.
