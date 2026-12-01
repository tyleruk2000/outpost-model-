# Move between real saves and manage their disk cost — lab-g3c.11

Task 11 has two related but independently reviewable increments: shared playback
of actual saved states, and explicitly configured storage retention. Read the
microscope design, current workspace/initial-state reports and projection
contract. Keep the ordinary keep-all behaviour unless a person deliberately
selects a different policy. Do not enable deletion on the owner's deployment
while implementing or testing this feature.

## A. Shared exact saved-state playback

Reuse the real checkpoint/snapshot catalogue and existing Timeline/Scrubber
conventions. The shared microscope selector is the authority: every active
associated view must show the selected exact revision. A slider or previous/next
control moves between actual saved steps. If there is a long interval between
saves, show the gap; do not interpolate numbers or position markers and present
them as recorded training states. Projection playback uses its explicit fixed
reference and exact frame cohort, not the older Runs map's interpolated motion.

Step 0 is initial only if that real saved file exists. The earliest remaining
step in an older run is not a reconstructed starting model. Label a final state
from actual run/save evidence, distinguishing a completed schedule from a
paused or interrupted run. A full checkpoint can contain optimiser and sampling
state; a weights-only snapshot supports inspection without promising Continue.

Support side-by-side two-save comparison and a clear primary selection. Keep
prompt IDs, selected token and tensor coordinates consistent where compatible.
A missing or incompatible source invalidates the affected observation rather
than silently jumping to another save. New live saves may appear as options,
but must not change a pinned reference or join a playback cohort automatically.
Back/forward navigation and explicit reopening must preserve the distinction
between an old selected revision and a newly observed version at the same step.

Playing needs a pause control and bounded pacing, waits for the relevant exact
observation and stops on error or source/consent change. It must not load every
expensive panel at once or calculate unseen intermediate frames. Use source
claims and cache rules from each reviewed view. State which values are historical
metrics, newly calculated observations, or immutable captured-step recordings.
Switching a saved step must not accidentally run another captured update.

Provide a labelled discrete slider/select, keyboard previous/next and readable
step/source details. Expanded charts retain focus/escape behaviour and reduced
motion does not alter numerical frames. Explain what a checkpoint stores, why
saves are useful and why gaps cannot reveal every intervening update.

## B. Explicit retention and storage budget

Audit `training/loop.py` saving, `RunStore.open_step`, `discard_snapshot`,
`checkpoint_disk`, `delete_snapshots`, storage placement manifests, transfer
locks, recovery and existing admission/reservation arithmetic. Write a short
retained-set algorithm and failure policy before changing any mutation path.

The configured policy needs a plain-language preview: which managed saves would
be retained, why they are protected, measured bytes currently held, estimated
next-save cost and what happens when the budget cannot be met. Checkpoint
frequency controls disk history; it does not offload training weights to disk
or lower the live model's memory requirement.

Protect the latest usable full continuation state, explicitly retained initial
and final states, and saves actively in use according to the existing lease
model. Define how an active browser-selected reference is protected and for how
long; a request finishing is not automatically proof that its tab no longer
needs the reference. Use bounded explicit leases or a documented comparable
mechanism, avoiding indefinite invisible locks or a claim that an idle tab can
protect every past save forever. Coordinate with debugger, projection and
frequency jobs before introducing any new lease type or deletion ordering.

Use only lab-owned registered files. Respect local, named and archived placement,
offline locations and active transfer/inspection. Never follow an arbitrary path
from a request or remove unregistered sibling files. A policy cannot meet a
budget when protected files alone exceed it; show that condition honestly and
use the documented save/admission outcome. Do not delete the only recoverable
full checkpoint in an attempt to make the numbers fit.

Publication and pruning order must preserve crash recovery. Estimate and reserve
before writing, measure actual file bytes after a completed atomic save, then
perform only the agreed managed cleanup. Consider failure before write, during
publication, between individual deletions and before catalogue reconciliation.
Resuming, rewinding, replacing a full save at a snapshot step, or archiving a run
must not apply stale retained-set decisions. Old configuration defaults remain
keep-all. An experiment in a disposable fixture is not permission to change the
owner's actual retention settings.

## Acceptance and implementation order

1. Deliver shared actual-frame controls on an authored CPU run with saves at
   zero, intermediate and final. Verify every opened view's source, true gaps,
   old runs without zero, comparison identity, pause, keyboard and no fake frames.
2. Propose the retention setting/schema, retained-set arithmetic, protected
   references, estimates versus measured bytes and mutation/recovery sequence.
   Test the pure plan against realistic native full/snapshot sizes and ties.
3. Integrate actual managed file operations under the reviewed storage rules,
   with tests for active readers/captures, concurrent save/rewind, disk full,
   offline/named/archive, protected budget excess, partial cleanup and recovery.
4. Verify cache and Chat invalidation after a legitimate deletion; original
   recorded reply evidence may remain while its new reconstruction is unavailable.
   No feature may silently use another revision to replace deleted evidence.
5. Test the normal UI entry, both themes at 1440/390 px, numerical/raw alternatives
   and a real disposable retention run. Provide CLI commands to list actual
   retained file sizes and compare the plan with what was saved and removed.

Root owns guides/glossary, README/screenshots, review and release. Preserve
separate acceptance for A and B: existing snapshot cadence alone does not
complete retention, and a new playback slider alone does not complete the
shared exact-source behaviour. Keep detailed limitations in the Bead and ledger.
