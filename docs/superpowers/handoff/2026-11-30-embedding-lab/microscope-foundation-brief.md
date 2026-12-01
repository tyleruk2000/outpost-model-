# Exact saved-model observation foundation — lab-g3c.1

Read microscope design, plan task 1 and full source audit. Owner authorised
current teaching implementation and routine choices; this foundation must make
later tensors/Chat comparisons accurate. Existing main is authorised. No
commits, subagents, services, owner data or live/sibling Outpost actions.

Own a new focused inspect/checkpoint.py (or similarly clear module), dedicated
route module and dedicated server tests. Register route in app.py minimally.
Do NOT edit training/loop.py, kinds/gpt_kind.py, worker, kinds/routes or web API
types: parallel initial-state/memory work. Root owns guides/README/glossary.

Deliver a reusable bounded read-only CPU observation context plus an additive
POST /api/runs/{run_id}/model-state manifest entry point with explicit integer
step, optional expected_revision and confirm_private. Keep legacy endpoints
unchanged. Manifest: run/step/opaque revision/saved format/exact descriptor byte
count, supported kind, validated architecture/build flags, safe model settings,
frozen tokeniser identity and capabilities. No private source paths, corpus,
raw RNG or arbitrary checkpoint dict. This is not the whole raw tensor UI yet.

Reuse RunStore.open_step, verified GPT load and the exact version/recheck
patterns in Chat/training_lesson; inspect actual code before choosing the API.
Integer step alone is insufficient. Same-step replacement, checkpoint/snapshot
selection, rewind, tokeniser identity, archive/named placement and concurrent
changes must either yield the pinned exact observation or a clear stale error.
Never silently resolve explicit missing step to newest. Do not trust path-only
adapter cache as proof of revision; bypass or version-bind a separate bounded
cache. Keep identities compatible with Chat's recorded revision where valid.

New endpoints require existing run private acknowledgement BEFORE loading.
Use selected descriptor security and weights_only=True CPU loaders; no arbitrary
paths/uploads/formats. At least GPT supported; scratch may explicitly report
unsupported until its schema is correctly integrated, not masquerade as GPT.
Define bounded file decode/work/output/concurrency (busy refusal, no unbounded
queue). Preflight before allocating a large model, no GPU allocation. Immutable
view owns only needed model state, releases promptly, rechecks before returning.
Page-size limits later do not bound whole checkpoint decode: state this clearly.

Provide typed helper contract for later catalogue/slice and paired observations,
including safe requested revision and lifetime. Pair policy can open sequentially
while rechecking BOTH sources after calculations, not two huge models together.
Don't add an automatic background model download or rewrite all legacy caches.

Test real tiny saved full/snapshot/zero states; CPU/no mutation; default private
refusal before loader; explicit confirmation; missing/unsupported/archive/named;
same-step replacement before/during/after load; wrong run/step/tokeniser; file
bounds and busy slot release on exception; no leaked metadata/source/secret;
manifest values vs actual saved tensors/config and stable revision. Use actual
fixtures, not only mocked structure. Keep target failures controlled and exact.

Return /private/tmp/modellab-microscope-foundation-report.md with contract,
limits/rulings, tests and actual fixture results, owned patch hashes. Independent
review required before panels depend on it. Root coordinates scope conflicts.
