# Shared microscope workspace — lab-g3c.3

Current authorised teaching batch, main branch. Read this first: it is the scoped
implementation brief. Existing foundation and initial-state increments must have
root's review clearance before implementation. Parent spec:
docs/superpowers/specs/2026-12-01-training-visualiser-design.md. Only task 3 of
plans/2026-12-01-model-microscope.md is this task; do not build other panels yet.

## Product and layout

Introduce `/microscope?run=<id>&step=<integer>&compare=<integer>` as a lightweight
shared workspace. Integrate an obvious link from Explore and each saved Runs
checkpoint; a Train teaching link can open the unselected workspace. Put it in
navigation beside Explore with label **Model microscope**. Preserve existing
Explore, Timeline and Chat routes and behaviour. A user opening without a model
gets a visual no-model explanation and links to Train/short training experiment;
a queued/preparing run has no invented weights. Existing scratch inspection remains
reachable with an honest unsupported-kind explanation here.

The desktop workspace has a compact model/step/optional-comparison selector,
actual state summary, a wrapping clickable nine-stage process diagram, and ONE
expanded stage lesson at a time. Use existing type/colour/spacing tokens. At
390px allow content wrapping and internal numerical-table overflow, never page
overflow. Short visible sentences, clear next action, progressively disclosed
raw metadata/code/commands. Keyboard operates all stages/selectors. Fullscreen
is not needed until there is a sizeable graphic; don't introduce a useless button.

Diagram stages: saved text → tokeniser → token IDs → embeddings → transformer
layers → predictions → loss → gradients → weight update. Every stage has a short
what/why, real inputs/outputs, whether it is fixed or trained, and what happens at
initialisation/training/inference. Distinguish architecture/settings from observed
values. Do not claim to display numerical embeddings/gradients until a real panel
exists. Use real saved architecture/tokeniser identities/counts/file sizes in the
appropriate stage; link existing learning guides and actual dataset/tokeniser
pages where catalogue identities are available. Link existing Explore for deeper
legacy calculations with explicit wording: it is a separate view, not a panel
covered by the microscope's verified revision. No simulated token examples styled
as measured model data. Raw text is prepared text unless the source is retained.

## Exact shared selection

Use the reviewed `POST /api/runs/{run_id}/model-state` contract (see durable
foundation report/source). Request {step, expected_revision?, confirm_private}.
Manifest includes exact run/step/revision, saved format, actual file_bytes,
architecture with switches/count/bytes, numerical settings and frozen tokeniser
id/type/sha256. Reuse run-list/run query and PrivateModelConsent. Confirmation is
per selected run. HTTP no-store; don't persist private state or prompts. A result
must remain bound to the request it belongs to, never shown under new selectors.

Write focused types/helpers under features/microscope instead of editing the
large global types file unless required. Export a small immutable selection
contract (runId, step, revision, confirmPrivate) and context for later evidence
panels. Future prompt/token/position state is memory-only and invalidates on model
change. Do not show inert prompt controls in this first increment. Run/step/panel
can be in URL; text/IDs/privacy confirmation cannot. Explicit invalid/deleted step
must show its failure, not silently select latest. With no explicit step, choose
a real saved step using a documented deterministic policy. Select step 0 as
**Before training — saved step 0** only when actually present; never rename the
earliest positive step as initial. Finished-model language needs run status and
saved final step proof. Earlier saved observations remain usable while training.

One server observation slot exists. A and B manifest loads must be serial, not
parallel requests that predictably conflict. Abort requests on selection change;
handle busy with clear retry and bounded policy, no infinite automatic loop.
Shared context pins revision once obtained. Same selection refresh must send that
revision, and replaced/missing must require explicit selection/reopen rather than
silently adopting the new file. Run events may refresh available steps, but cannot
silently replace a pinned state. Cache keys include run, step, revision and consent
scope where appropriate; don't retain stale numerical content after selection or
consent change. No keepPreviousData across evidence identities. Both selected
checkpoints can compare actual build metadata/bytes, with no invented performance
metrics; pair atomic numerical comparisons belong to tensor task.

## Tests and proof

Use existing local Vitest/MSW and Playwright. Cover loading/no-runs/no-saves,
queued/running/stopped/legacy missing0, actual0/positive/full/snapshot, unsupported,
private refusal/confirmation, failed/stale/missing, delayed old responses,
selection switching/back-forward, serial A/B, actual raw manifest disclosure.
Show that prompt/IDs cannot enter URL or persistence. Browser authored real CPU
run with0/intermediate/final; compare saved actual values vs route, keyboard and
1440/390px light/dark. No owner data/screenshots. Preserve broad nav expectations
and types/build. Read repository React/testing skills. No dependency download.

## Boundaries and handoff

Own web/src/features/microscope/*, minimal app route/nav integration, Run
CheckpointList and Explore link, minimal Train teaching link, focused tests and
one authored e2e file. Do not edit backend foundation or training loop. Root owns
README/glossary/guide catalogue and Beads. No commits, subagents, deployment,
owner-data changes or Outpost access. Coordinate shared files before edits.
Use explicit server PYTHONPATH in live fixtures (the editable environment has a
stale path). Return exact owned files/diff/hash, commands/results, screenshots,
actual numerical fixture, limitations and glossary terms to root. Independent
review before integration. Do not claim the whole microscope completed: this is
the coherent selection/teaching shell that subsequent real panels plug into.
