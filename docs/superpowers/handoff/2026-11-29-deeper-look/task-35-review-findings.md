# Task 35 fresh review, 30 November 2026

Two fresh reviewers found the following gaps. These are open until regression checks, narrow re-review and full gates pass. The numeric phase arithmetic and controlled-pair settings passed review; file integrity, recovery and several teaching/action states need fixes.

## lab-hny.36.1: Recover external token inventory before dataset deletion

token_location.remove_dataset_files must recover known pending/partial publication journals and refuse ambiguous missing inventory before removing local catalogue. Test interrupted publication and lost final manifest; preserve ownership evidence.

## lab-hny.36.2: Validate complete canonical external token splits

Validate canonical shard names, order, uniqueness, sizes and total tokens across readers, cache, Pipeline, recovery and preflight. Reject missing/reordered/repeated valid shard entries rather than silently training a different split.

## lab-hny.36.3: Reserve download capacity per payload filesystem

Group outstanding reservations by verified filesystem identity, including lab and external folders sharing a device and a separately mounted local downloads directory. Test transfers that fit alone but exceed combined capacity.

## lab-hny.36.4: Isolate malformed weight inventories and location entries

Validate placed-weight index and journal JSON shapes before field access; malformed records must not stop app startup or unrelated run/location listing. Surface a structured damaged state without destroying files.

## lab-hny.36.5: Protect locations referenced by unfinished or retryable builds

Forget must inspect durable dataset request records and explicit download placement, not only completed info.json. Protect the initial registration-to-catalogue writer window. Test running, failed and cancelled retryable builds.

## lab-hny.36.6: Recover first-time managed-folder provisioning

Journal provisioning before external writes and recover only the recorded owned namespace after interruption between marker and local registry update. Return a structured error for read-only output destinations.

## lab-hny.36.7: Keep offline policy roots from blocking other locations

Preserve canonical operator roots independently of reachability. An unplugged root must neither prevent startup nor block a different connected allowed folder. Preserve symlink confinement.

## lab-hny.36.8: Verify resume checkpoint before rewinding recorded history

Validate selected full checkpoint identity/version before both immediate and queued resume rewind. Missing or modified checkpoint must preserve metrics and later snapshots. Record change time with correct post-rename semantics.

## lab-hny.36.9: Bound linked-source availability checks when listing datasets

Dataset collection and action pickers must not reopen every original in every linked dataset on each list call. Use bounded reachability checks; retain full fingerprint validation for consuming operations and label the distinction honestly.

## lab-hny.36.10: Make One step respect its selected token location

Include token location in the One step input cache and verify availability before cache reuse. Regression: inspect local pair member, disconnect external member, then One step must not silently use local tokens. Reflect unavailable token files in links.

## lab-hny.36.11: Describe external deletions accurately in confirmations

Runs, Storage and Datasets confirmations must name owned external weights/token/download files affected by deletion. Keep original sources distinct. Snapshot deletion controls and confirmation must respect disconnected weights.

## lab-hny.36.12: Distinguish built datasets from usable connected sources

Action pickers for Train, experiments and tokenisers must not label disconnected read-in-place datasets Ready. Keep saved details accessible, disable unusable actions and show reconnect guidance; preserve legacy and copied-dataset behaviour.

## lab-hny.36.13: Name the measured checkpoint disk in low-space guidance

Worker warning/stop paths and Hardware explanation must identify the selected weights destination, not local metadata directory. Distinguish combined run size from free space on the measured disk.

## lab-hny.36.14: Remove false reference-baseline claims from storage experiments

For storage pair measured=None, stopped/partial/non-finite experiments must describe actual recorded steps/intervals rather than claiming an independently calibrated baseline. Retain genuine calibrated experiment text elsewhere.

## lab-hny.36.15: Show the recorded device beside phase results

Single-run and Compare phase readouts should show device from recorded intervals, avoiding confusion with global preferred-device status.

## lab-hny.36.16: Define logical bytes as update-batch reads

Clarify that logical byte totals/throughput cover optimiser-update batch preparation, while evaluation reads are timed separately. Preserve correct existing denominator.

## lab-hny.36.17: Distinguish the built-in storage location name

Reserve Lab data folder or otherwise disambiguate same-labelled external locations in charts and selectors; test name collision.

## lab-hny.36.18: Link storage guidance to its actual timing section

Storage explanation and experiment Where to look should reach Where the time goes on Runs, rather than only hardware/loss/samples. Verify route anchors and keyboard use.


## Round 2: lab-hny.36.19–.21

- **.19:** A failed first token write to a read-only drive must not leave an
  empty placement that blocks Pipeline, dataset deletion and Forget. Preserve
  the refusal for a genuinely lost receipt over existing external files.
- **.20:** A disconnected local downloads/files payload volume must not prevent
  capacity checks, queue plans or downloads on a healthy registered drive. Keep
  existing reservations and surface unknown local space honestly.
- **.21:** Persist the local provisioning intention (file and parent directory)
  before external namespace writes, and commit completion durably. Atomic rename
  alone is insufficient for recovery across a machine/power interruption.

Other original findings are accepted by their scoped reviewers. A live timing
count follow-up was also accepted: active charts show the latest published timed
step rather than an out-of-date total. Full gates and these three fixes remain.

Round 2 outcome: all three accepted by the independent server reviewer. The
queue also passes cold-start recovery, replacement refusal, reconnection and
reset-retention checks. All 21 tracked findings are addressed; final combined
verification is recorded in task-35-report.md.

## lab-hny.36.22: Wait for a fresh keyboard benchmark result

The dark browser case could mistake the preceding light case's saved local
measurement for completion of its new request. The test now checks the specific
folder's timestamp changes and awaits an enabled button immediately before Enter.
Controller reviewed; six repeated benchmark journeys and the final full 12-test
browser suite passed. All 22 findings are complete.
