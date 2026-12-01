# Training inputs and model architecture: release evidence

Tasks lab-g3c.5 and lab-g3c.6, 1 December 2026. Both independent specification
and quality reviews pass after correction round 1. Architecture addressed two
P2 findings and three smaller interaction/type corrections. Targets addressed
five privacy, provenance and resource-admission findings plus one teaching edit.
The individual report and review files in this folder retain the findings,
numerical receipts, exact patches and correction evidence.

## Exact release source

Base `cbb043502791b2aab905f4960de8cfd2be34b645`. Root froze the reviewed architecture
and target paths plus their teaching material in
`/private/tmp/modellab-inputs-architecture-release-br5w_fze`.
The source/hash manifest is `/private/tmp/modellab-inputs-architecture-release.json`.
New debugger and paired-tokeniser work was deliberately excluded from this
release. Root checked every selected file against the frozen source before commit.

Architecture original patch SHA-256:
`cddff1a08b7fba9b9422d090814d33479ecd6150fd1adaff24858fe63254d6cc`.
Architecture correction SHA-256:
`7a0049d509906ddc8a88037f86b66fc4fa2a0960fabda6bcc42c81023c5e76e6`.
Its combined reviewed product patch SHA-256:
`0dfdcc30072b34618097ac52ea6de35ddb08b75901739aab6c61d0cf9ad11c4c`.
Targets original patch SHA-256:
`74d5438bec0125f21832e2c0a1a252b5e8ab068ba3f12745bd915db1d8f86317`.
Targets correction SHA-256:
`5eabefbe9e73d8c028a9dbb8d3dd6b7e6a293f373569ace5b9fb11e143de3c16`.

## Complete release checks

| Root check on the frozen source | Result |
| --- | --- |
| Full server suite, server directory and explicit frozen PYTHONPATH | 2,927 passed, 9 skipped in 307.45 s |
| Full web suite | 1,290 passed across 103 files |
| Web typecheck and production build | Passed |
| Complete normal Chromium suite | 43 passed, 3 optional-runtime cases skipped in 2.6 minutes |
| Both documented terminal workflows | Passed on new authored practice runs against the frozen release |

Server log: `/private/tmp/modellab-inputs-architecture-server.log`.
Browser log: `/private/tmp/modellab-inputs-architecture-browser.log`.
Build log: `/private/tmp/modellab-inputs-architecture-build.log`.
The browser used a disposable data folder, serial execution and its own build.
All test servers stopped after the checks. No owner data or live Outpost changes
were needed. The optional Spark/recorder runtime checks, Safari/WebKit, Firefox
and accelerated training were not repeated for this slice.

## Manual workflows and figures

The training-input guide's complete Python block ran verbatim on actual practice
run `694076833cd4`, reading a prepared excerpt, the saved step-0 next batch and a
validation window. It reported a native batch of 4 by 64 with a displayed 4 by 24
rectangle, exact shifted IDs, causal visibility and matching split evidence.
Receipt with source hashes and document hash:
`/private/tmp/modellab-inputs-release-manual-proof.json`.

The architecture/weights guide ran verbatim on practice run `ebf5de39cd5a`.
It printed the actual saved architecture and complete array catalogue, read a
2 by 4 embedding window at steps 0 and 12 and reopened the 4,328-byte NPZ after
the practice server had stopped. Receipt:
`/private/tmp/modellab-architecture-release-manual-proof.json`.
The first immediate attempt to reuse the practice port was refused by the test
coordinator before starting a second server. The preceding server's graceful
shutdown and absence of a listener were checked; the unchanged workflow then
passed on a fresh attempt. No application code or unrelated process was changed.

The README images come from actual authored browser fixtures. The architecture
image's 106,240 parameters and 424,960 array bytes were independently checked
against native saved tensors, with tied storage counted once. Its custom-build
fixture has 31,968 parameters and genuinely stored-but-unused normalisation.
The input image shows a separate 6 by 32 batch, a 4 by 24 inspection and the
actual expected f (ID 22) after the selected d/s/space prefix. These are different
fixtures, with their own numerical scope, not one invented model.

Architecture describes a saved build; independent Explore links retain their
separate current-file semantics. Targets distinguish current excerpts, verified
stored windows and reproduced next batches. Neither view performs a model update.
The captured-step debugger remains a separate unfinished task.
