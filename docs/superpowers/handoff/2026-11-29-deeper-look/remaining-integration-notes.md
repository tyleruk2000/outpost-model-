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

## Final teaching audit (lab-hny.28.6)

The owner reaffirmed learning through doing. For each core journey, the audit
should start from an empty lab and check: a reason for the activity; a concrete
first action; clear input provenance; a picture of what the app does; units and
plain definitions next to controls; a visible result; one change to try; and a
question that helps the learner interpret the result. Define training from scratch,
fine-tuning, evaluation and using a trained model separately. Explain embedding
models and how retrieval differs from changing a model's weights. Clearly label
later, unbuilt workflows and connect current experiments to those future tasks.

Known document refresh points: README still describes a pre-Mac-testing baseline
and loopback-only operation; architecture still describes the original three
configuration variables and older routes. Rewrite these around the final verified
features after Tasks 30/31, rather than adding contradictory footnotes. Explain
what each execution option changes for files, compute and access. Every displayed
measurement needs its units and limits; a chart's correlation is not proof of cause.
