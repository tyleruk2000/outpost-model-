# Task 28 — Integrated learning completion

Implementation is present. The server, web and twice-repeated browser gates pass. The whole-branch
review findings have one combined fix wave, awaiting its scoped rereview. This report does not close the task or the separate
Guides dependency decision, lab-hny.28.25.

## What the learner can do

The app now presents the reader documents through a local Guides catalogue,
search, headings, copyable code, source links and locally rendered flowcharts.
Each help topic links to the relevant guide. The files in the repository remain
the reader's source of truth; no second set of prose or automatic external
request is introduced.

The learning path uses a selected saved checkpoint to expose a real neuron's
inputs, weights, individual products, bias, sum and GELU output. Its chart and
complete table use those returned values. An unavailable checkpoint is an
explained state, not a substitute example. Tokenisation lessons compare actual
character and byte-pair results, preserve significant spaces and explain why a
single byte piece may not decode by itself. New tokenisers default to byte pairs;
existing tokenisers and their ID mappings remain unchanged.

Outside the app, the separately locked standard-tools example trains a real
GPT-2 with Transformers, saves it and its Tokenizers vocabulary, reloads it in a
fresh process, evaluates held-back documents and applies a PEFT LoRA adapter.
It does not import the lab. Local inputs work without an implicit download.
Recorded sample results demonstrate execution, not useful language quality.

## Eight outcomes and observed routes

| Outcome | Practical route and evidence |
| --- | --- |
| Tokenisation | Actual character/BPE comparison and tokeniser screens, preserved mappings, displayed spaces/byte pieces; checkpoint and tokeniser tests. |
| Embeddings | Real selected-token vectors and distances, source snippets, local vector guide; existing browser inspection journey and model-kind contracts. |
| Networks | Saved-checkpoint neuron lesson, complete products/bias/GELU table, actual forward oracle across normalisation/residual switches and unchanged saved weights. |
| Attention | Real Walkthrough stages and attention rows; browser disables a head and verifies changed probabilities from the model. |
| Backpropagation | One step reads saved model/optimiser into a working copy, executes twice, reports actual gradients and updates; real browser journey and CPU dropout isolation tests. |
| Loss | Separate training/held-back evaluation, explicit uniform reference, Surprise's scored and unscored tokens, actual final-window alignment and controlled Compare results. |
| Infrastructure | Actual run hardware/storage/timing plus labelled conceptual bandwidth/parallelism diagrams. Native CPU and MPS checks executed. Multi-GPU, real NAS and physical touch are not claimed. |
| Inference | Chat's actual retained context, conditional later-token reading, reply budget and stop reason; local API explicitly enabled for a real browser completion, then disabled. |

## Review and evidence map

- `task-28-guides-report.md`: local catalogue, safe rendering, source/route links,
  strict diagrams, clean build; independent review resolved its findings.
- `task-28-checkpoint-report.md`: numeric oracle and selection/error states;
  independent server and interface reviews resolved their findings.
- `task-28-standard-tools-report.md`: executed independent training/adapter
  commands and reader material; runtime and reader reviews resolved findings.
- `task-28-explore-completion-report.md`: bounded real validation sample, exact
  token IDs through history, stopping index builds and complete firing rates;
  independent review resolved its findings.
- `task-28-teaching-integration-report.md`: every-screen audit, eight outcomes,
  help links, four actual screenshots, offline learning journey; independent
  review and later test-only gate correction approved.
- `task-28-runtime-audit-report.md`: saved weights, RNG, actual time/device,
  disk errors, Hub revision/checksum and retry; independent review approved.
- `task-28-controls-audit-report.md`: model-dependent teaching, readable flow,
  current estimates/odds, Timeline, keyboard/focus and actual applied edits;
  independent review approved after three bounded fix rounds.
- `task-28-lifecycle-followup-report.md`: deletion/publication, encoded readers,
  strict cleaning retry, shutdown and regular checkpoint descriptors. Round 1
  also fixes malformed references, worker startup cleanup and callable exercises;
  its scoped review approved those fixes. The inherited missing-required-reference
  case .82 is explicitly retained for the final fix wave.
- `task-28-native-mac-report.md`: stock Bash, actual CPU/MPS training and memory,
  saved checkpoints and open-stream shutdown; evidence independently checked.

The web gate passed 965 tests across 81 files, typecheck and production build,
without chunk warnings. Logs: `/private/tmp/modellab-task28-web-final-luk2bc1a/`.
The full server gate passed 1,899 tests, with four platform-specific skips, in
133.84 seconds (135.15 seconds including command startup), below its 240-second
budget. It ran alone with local socket access and private data. Logs:
`/private/tmp/modellab-task28-server-final-bzfb520b/server.log`.
The earlier restricted server attempt and corrected exercise integration are
recorded in `progress.md`; they are not counted as a passing full server gate.

## Remaining final work

The browser suite passed all 13 tests twice (44.7 s and 44.4 s; command wall
times 45.27 s and 44.90 s), including actual learning, reset, storage and local
Guides journeys in both themes. Logs: `/private/tmp/modellab-task28-e2e-oyaphl5i/`.
Both private servers shut down normally. Review the complete branch next.
The final readiness checklist explicitly retains .28.72–75 and .82 for the one final
fix wave: conditional neuron-effect wording, publisher lifetime, abandoned
preparation cancellation bounded completion bodies and missing required run references. It also records the
remaining small copy/test-coverage observations and platform limits.

No Outpost changes, later programme application, PR or merge is included. The
owner's lab remains stopped; checks use private data. The untracked Outpost
connection design is separate from this task and must not enter its commit.

## Final fix-wave gate result

All eleven original finding groups and the cache-loading gate correction are
implemented in `final-fix-wave-report.md`. On the stable final tree: 1,921
server tests passed, four platform skips, 129.67 seconds; 969 web tests passed
across 81 files, typecheck and warning-free build; 13 browser tests passed twice
in 44.6 and 44.2 seconds. The actual Python SDK again passed, including a real
413 for an oversized request. Logs: `/private/tmp/modellab-final-verified-v4jz9l44/`.
The final independent scoped review and owner licence decision remain pending.
