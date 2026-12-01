# General GPT initial-state capture — lab-g3c.2

Read the microscope design, plan task 2 and source audit first. Owner authorised
implementation and routine choices on existing main. No commits, subagents,
owner data/service mutations or Outpost access. Root integrates and reviews.

Own training/loop.py, kinds/gpt_kind.py (coordinate memory helper already done),
focused training/snapshot/run tests, minimal Train setting rendering if needed.
Do not edit shared API types, inspector endpoints or memory UI. Root owns docs.

Implement an explicit persisted `save_initial` GPT option. Default true on NEW
Train form submissions, missing legacy config means false. This keeps historical
settings/cadence valid without silently changing old API callers. Inspect schema
serialization so this choice actually persists. Strict guided lesson already
saves zero regardless; preserve its exact policy and private/evidence contract.

A fresh normal run saves a real FULL checkpoint at step 0 after checked inputs
and seeded model construction, before update 1. Use resume_step is None rather
than completed==0. Publish atomically through existing placement and events;
never regenerate historical initial weights. Empty optimiser moments at zero
are expected. Preserve correct RNG and batch state for continuing this initial
checkpoint, including CPU dropout. Do not broaden claims to unverified CUDA/MPS
numerical determinism or accidentally change positive-step legacy semantics.

Disk estimate/count/admission/reservation reflect extra initial bytes for this
option (no duplicate for strict lesson). Initial is closer to weights + format,
frozen input evidence/tokeniser/config/RNG, not mature two-moment checkpoint size.
Use existing estimator's approximate-contract tolerances and exact save counts.
Scope user-facing field help to what/why/before-training/space and link current
training lesson/parameters guides. No duplicated model-size calculation.

Handle no model yet (queued/preparing), zero saved then stopped, cancellation
before/after publication, disk failure, pause/resume and interruption recovery.
General active runs may be inspected only via published saved files. The future
workspace owns the large initial-vs-trained UI; this task supplies real data and
obvious setting/explanation.

Test first: default new form / absent legacy field, exact initial tensors from
seeded constructor, empty moments, step counts for on/off/strict lesson, actual
Continue from zero next IDs/loss/weights/dropout state, no overwrite on resume,
stop/pause boundaries/write failures, local/named/archive placement and disk
arithmetic. Use existing helpers. Browser private small run that saves 0 and
positive/final steps; don't claim raw metrics were recorded if not present.

Return /private/tmp/modellab-initial-state-report.md with owned paths, tests,
actual numerical evidence, diff/hash, known platform limits. Independent review
before downstream work. Ask root about real blockers only; routine calls logged.
