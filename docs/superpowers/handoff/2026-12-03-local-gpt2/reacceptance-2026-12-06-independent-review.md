# Independent review: GPT-2 re-acceptance of 6 December 2026

Reviewed: `reacceptance-2026-12-06.md` as committed in 787a98f, SHA-256
`f6ac233e5bc2154bed32d75b2bbe3c4068e724be563d79705062bbab76361200`. The owner's approval
receipt would cite that digest and the SHA-256 of this review once the coordinator has
committed it beside the report. Read-only: no server, model, test suite or owner data.

## Findings

1. **Identity: confirmed.** At 55e7f43 (= `installation-commit.txt`) all 46 lock hashes match
   and the lab's derivation gives source `a6e14ddc…`, runtime `39a9ed0a…`, policy
   `630f9100…`, guard `a312545f…`; HEAD's lock is identical. Every identity field in ~17,000 evidence JSON files
   matches. The only other `source_revision` values belong to a different field: the admitted
   model's revision in admission `job.json`. The runner (`acceptance.py`, `acceptance_faults.py`) is not a lock member.

2. **Main run.** 69 `launch.json` = 69 `supervisor.json` = 69 constructor terminals, all
   `child_exited`, return code 0. Server custody: 83 identities, 0 remaining, lock free.
   **The workspaces were deleted**, so I could not recompute AdamW, tensor equality or step 0.
   Those rows rest on `main-audit.json` and the scratch `audit.py`, which I read and which
   does what the report says. Its AdamW and loss values equal round 8's exactly (same fixture
   and seed). Vector masses are within 2.8e-9 of 1. The output of the
   settlement guard was not kept, and neither was the "72 passed, 1 skipped" log
   (`runner-tests.log` holds the failing run under the examples interpreter). The table's
   peak child RSS, 2,510,864,384 B, appears nowhere in the evidence. The largest recorded
   value is 2,478,833,664 B.

3. **Faults.** Three checks rest on real product records:
   - Deadline: the budget is exactly 900.0 s, and the server log, journal and prefix {0} agree.
   - Changed base: HTTP transcript 409, no new work entries, and the restored hash `e448a9f2…`.
   - Teardown: psutil, `killpg` and an flock probe with the server still up. The Stop was
     graceful: update 1 finished, step 1 was saved and the child exited with 0. The forced
     path seen was the memory-floor kill (−9, delivered).

   The queue check is in-process white-box: the real `TrainingWorker`, with the constructor
   replaced by a sentinel.

4. **(a) Storage.** This is a defect in the runner. The product writes `launch.json`, then
   makes its final storage check (`supervision.py:337`) and refuses. The terminal record says
   `registered_without_launch`, `launch_attempted:false`, with no child. Fix
   `resource_case` (runner only, so the identity is unchanged): prove no launch from the
   constructor terminal, the supervisor (`return_code:null`) and the sampled process table,
   not from new `launch.json` files. Add a runner test for this, and let `corrupt_case` accept
   that record. There is also an anomaly nobody has explained. The pad alone (1 GiB + 1)
   exceeds the temporary cap, so the reservation check that runs before any bytes are written
   (`supervision.py:292`) should have refused. Instead the refusal came after the 501,567,933 B
   input copy. Explain this before calling storage refusal "before allocation".
   **(b) Scratch copy.** It runs the same checks as `corrupt_case`/`finish_case` and records
   more (new work entries, restored hash). It drops `require_fresh_stage`, replacing it with
   its own checks, and journals tensor counts instead of digests. The agent's own audit
   (`fault-successor-equality.json`) covers steps 0–40. The queue helper replaced the earlier
   check of prior custody with a check of the previous server's exit code: a weaker
   precondition, though the observation itself is unchanged.
   **(c) Memory.** The guard behaved as coded, but probably not as named. The 8 GiB check
   called "before model open" runs before every `update` and `save`. The tests cover only
   `open`/`restore`, and the policy's running stop is 4 GiB. The report leaves out that the
   successful second Continue also sampled 8,578,547,712 B, which is below the floor. It
   survived only because the dip fell between checks. With the owner's lab, Ollama and a
   browser open, a trip is likely. The screen then shows only "The checked GPT-2 attempt could
   not finish… available space" (`gpt2_training.py:24`), with no mention of memory. The screen
   should say: "Stopped: free memory fell below 8 GiB. Saved states up to step N are kept.
   Close other apps, then Continue." `gpt2_training.py` is a lock member, so this change
   needs a new identity and re-acceptance. Decide on it before writing the receipt.
   **(d) Not re-run.** Tests cover each case:
   - Injected memory: `examples/standard_tools/tests/test_gpt2_product_supervision.py:132,208,238`.
   - Runtime drift: the same file, line 69.
   - Harmless custody: `server/tests/test_gpt2_custody.py`, `test_gpt2_constructor_custody.py`
     and `test_gpt2_product_sandbox.py`.

   The examples suite is outside the two AGENTS.md gates. I ran none of them.

5. **Sandbox.** My classification matches the report: 144 probe, 1,965 `__pycache__` and
   216 dtrace denials from 144 child PIDs; the rest come from macOS services. But the capture
   filter took only `process-exec`, `signal` and `file-write`, so read, network and mach
   denials were never recorded. The `__pycache__` denials touch only 8 product modules
   (~200 KB of source). Compiling them takes about 25 ms per launch, against child wall times
   of 8–22 s, so the cost is negligible.

6. **Browser.** The spec skips unless `MODELLAB_GPT2_BROWSER_ACCEPTANCE=1`, so it runs by hand
   only. It used the development model, not the 124M one.
   - It drives scan, admit, prepare, Start with 3 updates, read and compare by keyboard.
   - It checks the saved steps [0–3] and that the prompt IDs and losses on screen equal the API.
   - It checks for no outward or passive writes, no page errors, and no page overflow at
     1440/390 px in both themes. At 390 px the loss table scrolls inside its box.
   - It does not cover Stop, Continue, error states or the memory refusal. Where `web/dist`
     was built from was not recorded.

7. **Activation.** The key set, strict types, 16,384 B limit, owner/mode rule and
   symlink-free path are correct. Two rules are missing: the file must have exactly one link,
   and duplicate keys are refused. Confirmed: the two report digests are checked for format
   only and never opened. That is acceptable only if the owner is told plainly. A mismatch
   leaves the source not ready, and Continue returns 409. Corrected steps:
   1. `git archive 55e7f43 | tar -x -C <installation>`, in a folder without links that
      survives a reboot (not `/private/tmp`). The lab finds its root from its own code, so it
      must run from this folder.
   2. Run `uv sync --locked --python 3.13` in `examples/standard_tools` and `uv sync --locked`
      in `server`. The report's identity command needs `server/.venv`; I ran it and it prints
      the four values.
   3. Write the receipt as now, with integers 1 and 40 (not strings), then `chmod 600`.
   4. `MODELLAB_GPT2_SOURCES_FILE`: a JSON list of at most 32 objects with exactly `id`,
      `label`, `path` (absolute), `private`, `licence` and `provenance`, at most 65,536 B,
      with the same ownership rules.
   5. Stop the 8321 lab, then run
      `MODELLAB_DATA=<data> MODELLAB_GPT2_APPROVAL_FILE=… MODELLAB_GPT2_SOURCES_FILE=… <installation>/scripts/start.sh`.
      Do not set `MODELLAB_GPT2_ACCEPTANCE`.
   6. The policy pins macOS 15.6.1 on an Apple M2 Max. Any macOS update disables the feature
      until the policy is changed and the acceptance re-run.

8. **Overall.** The report is truthful in substance. It overclaims on teardown (a graceful
   Stop, not a forced one), memory headroom, the "every stage" source freeze (the de-risk run
   has no after-snapshot), one RSS figure, and the denial coverage.

| Requirement | Verdict | Note |
|---|---|---|
| Identity (46, four revisions, every receipt) | Confirmed from raw evidence | Recomputed |
| Both sizes: scan → Continue to 3 | Plausible, not independently confirmed | Receipts and audit JSON; tensors deleted |
| 40 updates, 41 states | Plausible, not independently confirmed | Audit JSON only |
| Base hash unchanged | Confirmed | before/after inventories |
| Step-0 zero B, empty optimiser | Plausible, not independently confirmed | Workspaces deleted |
| Interrupted = control | Plausible, not independently confirmed | Workspaces deleted |
| AdamW from moments | Plausible, not independently confirmed | Could not recompute |
| Comparison vectors | Plausible, not independently confirmed | Audit JSON |
| Child exits, custody | Confirmed | 69/69/69, rc 0; guard output not kept |
| Deadline 900 s | Confirmed | Server log, journal |
| Storage refusal | Not shown as a requirement | Runner defect; early-check anomaly |
| Changed base 409, restored | Confirmed | HTTP transcript |
| Recovery to 40 | Confirmed from records | Below the floor during the run |
| Queue refusal before constructor | Confirmed (white-box) | Precondition weakened |
| Teardown | Confirmed (graceful Stop) | Forced kill only via memory floor |
| Browser flow | Confirmed for the development model | By hand only; narrow |
| Activation steps | Not shown complete | Corrections above |
