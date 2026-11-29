# Integration notes for the remaining Deeper look work

These are implementation reminders, not completed features. The approved task
briefs and the owner's pasted handoff still determine scope and order.

## Task 35: storage and phase timings

Preserve Task 26's pinned directory identities and archive markers when adding
locations. A disconnected location must remain a recorded location, not become a
reason to delete or recreate a dataset or run. Distinguish source text, derived
token files and saved weights in the UI and diagrams: each can have a different
location. A read-in-place source must never acquire derived files beside it.

The existing `TokenSource` loads small splits into memory and maps larger ones.
Batch preparation timings are not physical disk measurements: an OS cache can
satisfy reads. Explain logical bytes requested separately from measured device
throughput. The explicit location benchmark also measures the filesystem and OS
cache path, not an unconditional promise of disk or NAS performance.

Settings reset now has an allowlist and guards active writers. Any new storage
worker must register with that guard; resetting the lab must not delete user files
or external archives. New location settings should be removed with lab settings,
while external contents remain untouched. Test that a reset cannot race a speed
test or a placement operation.

## Tasks 27 and 30

If the Ollama experiment ships an `exports` collection or a background exporter,
include its owned local files in reset preview and its worker in reset protection.
Do not delete an external destination as part of reset.

Network mode must cover the reset endpoints as well as existing routes. A network
client gaining access does not bypass source/archive/location confinement. Tokens
and access settings must not appear in ordinary Settings responses or reset
previews. Keep the existing reset-failure block effective with the access
middleware installed.

## Task 28

`docs/learning-path.md` is already bundled into the Learning path page; retain its
lesson links, diagrams and editable toy arithmetic. The separate all-documents
Guides requirement remains open. Include `docs/data-reset.md` in that document
browser, and update the new beginner explanations as later features land.

The illustrative neuron is an introductory aid, not a substitute for Task 28's
one-neuron → layer → actual MLP guide using checkpoint values. Cover the eight
required learning outcomes explicitly and show how the real measurements connect
to the introductory arithmetic. Guides need real rendering of tables, code-copy,
anchors, bundled images and diagrams; the current small Markdown component must
not silently display unsupported document syntax as if the requirement were met.
