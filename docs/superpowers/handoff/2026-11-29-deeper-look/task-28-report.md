# Task 28 — Integrated learning completion

Implementation and independent technical review are complete through `71e82b7`.
All actionable whole-branch findings are resolved. The Guides licence decision
`lab-hny.28.25` remains with the owner, so Task 28 and the Deeper look parent stay
open pending that decision. See `final-review-verdict.md` for the final disposition.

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
  case .82 was corrected and approved in the final fix wave.
- `task-28-native-mac-report.md`: stock Bash, actual CPU/MPS training and memory,
  saved checkpoints and open-stream shutdown; evidence independently checked.

## Final verification

The corrected runtime at `71e82b7` passed 1,923 server tests, with four
platform-specific skips, in 130.87 seconds (132.09 seconds including command
startup), below the 240-second budget. It ran alone with private data. All 969
web tests passed across 81 files; typecheck and the production build succeeded
without chunk warnings. Logs: `/private/tmp/modellab-final-91-qkale66z/`.
Browser results and the final documentation-commit gates are recorded in
`progress.md` and `final-review-verdict.md`.

The actual Python OpenAI-compatible client checks passed against the local lab,
including streamed and ordinary responses, usage counts, disabled-API refusal
and the 413 response for an oversized body. This was not an OpenAI service call
or an Ollama compatibility test. Native Mac CPU and MPS training saved real
checkpoints; the separate standard-tools examples trained and reloaded a real
Transformers model and PEFT adapter. Their small sample results demonstrate
execution, not useful language quality.

## Remaining decision and limits

The newer owner handoff restricts dependencies to MIT/BSD/Apache. The tested
Guides dependency tree includes ISC and Unlicense components; the owner has
been asked whether to accept them or replace them. No approval is inferred.
This is the only remaining Deeper look decision. Guides (`lab-hny.40`), Task 28
and its parent remain open for it; the other reviewed work is closed in Beads.

NVIDIA hardware checks remain separately tracked as `lab-mn5`. The available
Outpost host answered a read-only SSH availability check as Linux and had no
`nvidia-smi` command; this does not establish that it has no physical GPU.
Windows, physical touch gestures, a real NAS and larger-model peak memory
remain unverified. The actual GGUF experiment failed tokeniser parity; no
working Ollama export is claimed. Later application projects remain outside
this assignment, including Outpost URL/MCP chat and dedicated tuning labs.

No Outpost changes, PR or merge are included. The owner's lab remains stopped;
checks use private data and stop their temporary servers. The existing untracked
Outpost connection design is preserved separately from this work.
