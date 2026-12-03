# Training choices and saved evidence

Base: `b3f68d43b9cd130bc140dbdd9aaf0ddfc8778180`. This increment follows the
approved learning-first design and the owner's concrete feedback. It changes
presentation and navigation around existing operations; no server runtime or
training defaults change.

## Changes

- Train puts the accounted memory for running the trained GPT before Start.
  The subtotal names weights and available cache payload; it explicitly excludes
  additional working/process memory. Disk storage stays separate. Missing,
  pending and invalid settings never reuse a stale number.
- All GPT, scratch-embedding and MiniLM controls explain their purpose and
  meaningful alternatives. Larger intervals mean less frequent work, more heads
  at fixed width divide that width, seed values are not quality rankings, and
  removal switches explain keeping/removing the component. Optional deeper
  mathematical detail remains available.
- Tiny starts with the actual saved weight or captured text, expected answer,
  predictions and observed change. The fixed connection layout remains in
  Learn lesson 10 and Explore → GELU, including before training and for a
  checkpoint without a capture. A capture supplies real input-dependent values;
  a checkpoint cannot invent those historical calculations.
- Embeddings names the model explicitly and exposes own documents, training
  from scratch and pretrained adaptation alongside the example. Own-source
  navigation preserves a draft and does not perform preparation. Existing
  Markdown/text-folder and JSONL inputs are unchanged; eligible questions and
  passage relationships remain required for training.
- The ordinary dataset form and guide explain mixing Hugging Face and local
  sources in one list without promising automatic source balancing. The
  tokeniser introduction and short-training choices include whole-word tokens.
- README and guides now match the actions, with screenshots from actual
  disposable experiments. The broad opening README claim that every screen
  already explains everything has been replaced with a concrete description.
- Resources, Downloads, Storage and Settings put their useful information
  before an optional topic-specific teaching disclosure. The full background
  remains available. Recorder keeps one scope explanation and its architecture
  diagram, with setup controls before the tall drawing.

## Independent reviews

Memory was independently accepted by `/root/teaching_entry_review` against the
current estimator contract; the optional missing-cache case remains truthful.
Private native evidence includes a real 410,112-byte weight payload plus
16,384-byte configured cache, and a short actual Chat measurement. A single
baseline RSS sample from a short reply is not called its peak.

Tiny was independently accepted by `/root/context_entry_review`: 31 tests and
a fresh real Chromium journey at three saves. All 512 graph connection positions
stayed fixed while the saved expansion coefficient changed. The captured target
probability changed from 7.832664% to 8.013954%, and the shown token-table cell
changed from 0.02793699875473976 to 0.029432807117700577. Values are scoped to
that authored example, not a claim that every update improves every prediction.

Train was independently accepted by the same reviewer after correcting a
sentence that assumed the causal mask was kept when positions were removed.
Fresh live schemas supplied 32 GPT controls and 11 fields for each encoder;
the actual browser checked all GPT controls, the encoder selectors and eight
editable settings per encoder, with fixed settings explained separately.
114 focused tests and fresh Chromium passed. Root applied the two small review
refinements: name whole-word in the short lesson, and state that MiniLM's 254
content pieces plus two markers is an admission requirement.

Embeddings was independently accepted by `/root/teaching_entry_review` in a fresh
archive combining the patches. All nine final files matched root, including
the shared scratch browser selector. 79 combined focused tests passed. Review
confirmed source/draft identity, exact bundle links, sparse-label prerequisites
and native evidence. The root native run also exercised local text preparation,
sparse import and real scratch embedding training.

## Root checks so far

- Full web: **1,697 passed / 145 files**, 25.21 seconds.
- TypeScript: passed.
- Documentation: **21 passed**, 2.68 seconds. The initial restricted-shell
  invocation could not acquire the installed uv cache lock and did not run
  tests; the authorised rerun above passed.
- Actual disposable Chromium: **12 passed, 1 optional staged-Outpost skip**,
  49.5 seconds. Includes all-control advice, short training, real scratch
  training, own-source preparation, Tiny save states and first actions. Tests
  check both themes and 390/1440 px where relevant. No physical phone or
  learner-comprehension claim.
- Server runtime is unchanged from the prior **3,729 passed, 21 optional skips**
  gate. That count is historical, not a new full server test run.

These checks precede the final small review copy edits and support-page cleanup;
their final verification and deployment are recorded below when complete.
Root logs are `/private/tmp/modellab-eleventh-{web,types,docs,browser}.log`.

## Final joined verification

Support cleanup was independently accepted by `/root/teaching_entry_review`:
134 focused tests, matching seven-file patch, source review of retained security,
reset and disk scope, and actual 390 px screenshots. Native implementation
checks covered five pages in both themes at both widths without writes or
outside requests. Recorder's diagram remains visible.

After integration and review corrections, root passed **1,698 web tests / 145
files** (24.68 s), TypeScript and **21 documentation tests** (4.84 s). The final
four real Chromium checks passed in **21.1 s**, covering the changed support
entries, all Train controls, and both short-training cases. The preceding
12-pass/one-optional-skip group remains the native evidence for unchanged Tiny,
embedding preparation and real encoder training. Logs use the
`/private/tmp/modellab-eleventh-final-` prefix. No backend training code changed.

The only subsequent product edit was a source comment describing the compact
support branch. Final production build and owner deployment follow. Release
records do not replace the remaining deep-state review in `.10.2`.

Final production build passed in 551 ms. Reviewed product changes are committed
as `4c50fa4`. Owner deployment is recorded separately after verifying the backup
and exact data inventory.

The [entry-page review](page-review.md) covers 25 main route/kind entries and
records remaining deep-state work. Its parent remains open. Qwen eligibility
is a separate accepted pilot, not a shipped fine-tuning page or export feature.
