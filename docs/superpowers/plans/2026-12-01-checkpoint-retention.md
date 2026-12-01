# Managed checkpoint retention implementation sequence

Part B of approved Model microscope task lab-g3c.11. Read the detailed
microscope-timeline-retention-brief and contract in the current handoff. This
sequence makes the interfaces reviewable; it does not enable a policy or delete
any owner's saved model. Default behaviour remains keep all.

## 1. A pure retained-set plan

Belongs to lab-g3c.11.2. Write strict policy and inventory types and a pure
calculator before modifying any writer. Each entry carries run, format, step,
version, actual bytes, ownership eligibility and protection reasons. The
calculator has no filesystem access and cannot delete anything.

Inputs include the newly published save, latest full, positively verified usable
full, optional real initial/final states, actual operation leases and unexpired
browser references. Unregistered, offline, unresolved or unverifiable entries
are protected. Required entries are retained first. Fill remaining byte budget
with eligible entries ordered by descending step and full before snapshot at a
tie; use stable exact identity as the final tie-break. Over-budget protection is
an explicit result, not permission to delete the only continuation state.

Tests cover zero/positive budgets, actual native full/snapshot sizes, tied steps,
missing zero, damaged newest full, unknown ownership, multiple protection reasons,
partial placements and a required set larger than the target. Show exact
retained/deletable byte sums with no dependence on current free-disk guesses.

## 2. Exact references and ownership

Belongs to lab-g3c.11.2. The existing local save writer does not have the named
placement writer's per-file ownership inventory. Add an anchored, versioned
record for newly authored eligible files. Never adopt arbitrary files solely
because their name matches `step_N.pt`. Keep unresolved publication readable
where the ordinary reader permits it, but ineligible for automatic deletion.

Add bounded format-qualified references and a data-root-scoped registry under
the storage mutation lock. An actual read/job holds protection until it has
settled, including cancellation and multi-source claim checking. Browser
references have a documented short expiry and bounded renewal; they are not
indefinite locks. No private capability or filesystem path belongs in the URL.

Coordinate the exact reader and its source-bearing providers, old adapter loads,
Chat/generation, Continue and neuron work. The same-step snapshot/full case must
remain explicit: a pinned snapshot cannot silently become the full save. Preserve
existing old-client refusal rather than invent compatibility. Use the final
shared playback and Chat receipt identity contracts.

Test actual descriptor reads, capture/projection claims, expired references,
source changes, same-step promotion, concurrent save/rewind/transfer and cancel
settlement. Observe lock ordering: no joining workers or taking scheduler locks
inside the storage mutation lock. Do not change default retention settings.

## 3. Publish first, then managed cleanup

Belongs to lab-g3c.11.2. Preserve free-space admission and existing download
headroom. Add any needed per-write reservation using the actual destination and
save type without double counting the existing reserve. Publish and durably
register the genuine save before considering older eligible entries. File bytes
are measured only after successful publication; an estimated future deletion
is not free space available for a write.

Validate a newer full continuation source before evicting an older usable full.
If that proof cannot be completed within the supported bounds, protect the
uncertain full files and explain why the target cannot currently be met. Do not
initialise or mutate the live model/RNG while validating. Bound optional cleanup
work; do not perform expensive model analysis inside the training update loop.

For each removal, recheck exact anchored ownership, version, placement, policy
and all protections. Persist one authorised deletion intent, remove that exact
entry and reconcile it durably. Never replay a stale multi-file deletion plan
after recovery, a new save or a policy change. A later failure retains the newly
published save and reports the completed subset and deferred reason. Read-only
preview never performs recovery or deletion. Startup may reconcile an already
authorised single intent, but must not begin a fresh pruning round.

Exercise local/named placements, unplug/reconnect, archive/restore, quota and
ENOSPC injection, faults before/after rename and unlink, interruption, source
replacement and a healthy real Continue from the retained usable full. Archived
runs require restoration before managed pruning. Never fill the owner's drive
or use owner records for mutation tests.

## 4. Policy preview and educational controls

Belongs to lab-g3c.11.3, blocked by lab-g3c.11.2. Use a strict versioned per-run
sidecar independent of immutable training configuration. Keep all is the default
when absent. Opt-in limit mode has a positive byte target and explicit initial
and final protection choices. Unsupported kinds or fixed guided-lesson contracts
explain their limitation. Malformed policy suspends cleanup.

The read-only preview shows actual eligible, retained, protected and deletable
entries, their bytes and reasons, plus a separately labelled next-save estimate.
An apply request carries a short-lived preview identity binding current source
versions, placement, policy and protection state. Changes require a fresh
preview. The confirmation names current removals and explains that later genuine
saves can also clean up eligible older history. Turning the policy off stops
future policy work. Do not enable a policy on the owner's live app as part of
implementation or a browser test.

Give the learner a visual save/history/disk diagram. Explain that saved files
allow replay or continuation and that removing one loses that inspection point.
Checkpoint cadence and retention affect disk history; they do not move the live
training model to disk or reduce its inference RAM. Explain protected overage,
measured versus estimated bytes and snapshots versus full training state.

The real browser proof previews and confirms a policy on a disposable authored
run, independently compares actual files before/after and verifies protected
selection, cancellation, stale preview, unavailable storage, keyboard, 1440/390
layouts and both themes. A terminal guide must reproduce measured file lengths
and the explicit preview/apply sequence, with local practice identity checks.

## Review and release

Each increment gets source hashes, independent task review and focused
corrections. The public mutation interface is not released until the protection,
publication and recovery proof is complete. Final combined normal gates include
initial-save, Continue, archive, named storage, dataset reset, actual Chat and all
microscope source invalidation tests. Update README, glossary, the main ledger
and Beads with exact remaining limits. Root coordinates shared ownership and the
release; no branch change, push, external service mutation or owner-data cleanup.
