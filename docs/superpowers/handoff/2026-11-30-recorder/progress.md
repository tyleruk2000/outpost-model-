# SDD ledger — plan: docs/superpowers/plans/2026-11-30-outpost-chat-recorder.md

Owner approved recorder design and execution, then n-gram baseline and embedding
lab. Latest steering: detailed teaching/visuals and file follow-up Beads. Questions
about Industry/Agents/RAG are status/clarification, not additions to current scope.
Initial HEAD c29a29a. Preserve untracked 2026-11-29-outpost-connection-design.md.
New slice Beads: lab-5rj.5.1 and lab-4gh.1.1; embedding parent lab-lf3.

Ruling: work in the existing owner-named branch/checkout — explicit branch and
preservation instructions govern the generic worktree workflow — no new worktree.
Ruling: owner approved the concrete design with “build the recorder” and already
specified agent execution; proceed through implementation without another routine
plan approval prompt — existing authorisation governs — plan remains reviewable.
Ruling: two network-none Docker namespaces linked only via helper Unix socket —
single namespace would let Outpost access raw Ollama and compromise capture — four
owned containers and lightweight control/relay helpers instead of one shared net.
Ruling: root owns full gates and commits, implementers focused tests — server must
run alone and shared checkout must remain stable for measured gates — serial commit
and review checkpoints; no weaker verification.

## Preflight scan

| Tasks/interface | Result |
| --- | --- |
| 1 internal | Durable manifests, exact raw stream, bounded parser; tests cover incomplete rather than fake success. |
| 2 internal | Runtime preparation separated from offline launch; missing assets actionable, not automatic pulls. |
| 3 internal | Turn control and background ownership/reset share one service; correlation uses actual returned reply ID. |
| 4 internal | Visual teaching uses actual data; token totals distinct from section character counts. |
| 5 internal | Fixtures cannot substitute for real Ollama acceptance; unavailable assets left open until choice. |
| 1→2 | CaptureSession begin/finish/cancel/status, Unix RecorderServer; task-1 report freezes exact signatures before helper integration. |
| 1→3 | Same durable store; host reads after service-owned session boundaries, no competing manifest writers. |
| 2→3 | DockerRuntime control/outpost operations and recorded RuntimeHandle; API cannot supply arbitrary URLs or Docker arguments. |
| 3→4 | Route/report is web contract; types derived after review. Reset changes include capture counts and active task refusal. |
| 1–4→5 | Controller owns aggregate gates, source-state comparison, independent final review and actual live evidence. |

Reconnaissance: Docker Desktop available; cached Outpost image has no source SHA
label and cannot establish source provenance. No tagged Linux Ollama image or model
weights in default local store. Do not pull models implicitly. Actual inference
prerequisite remains pending while implementation and isolation checks proceed.
Sibling source HEAD 2ff2e7f16f9c621bedce2c154d15fdc171b2ce92; pre-existing staged
.beads/issues.jsonl export belongs to owner; never alter it.

Baseline before Task1 passed at c29a29a: server1,923+4 platform skips, command137.18s; web969, command11.04s; typecheck0.71s/build1.22s. Logs /private/tmp/modellab-handoff-gates-xanqhx37/. Task1 dispatched to recorder_core (astra/high), bounded leaf module ownership. Root gathers preparation evidence while it implements.

Plan work Beads created: lab-5rj.5.1.1 through .5, mapped to Tasks1–5.
Ruling: manifests hold bounded metadata and raw bodies live separately — a long
conversation must not force list views to read hundreds of MiB — explicit bounded
preview/detail accessors and exact exports, with view clipping labelled.
Ruling: recording limits (8MiB request,256MiB response,256MiB free reserve,30s
connect/120s idle/20min total) protect finite local resources without modifying
Ollama input/options; explain refusals/incomplete records, never imply unlimited
storage or silently cut model context. These are builder choices, not measurements.

Owner steering: add detailed explanations/examples of common patterns across
labs; for projects not currently being built, update Beads. Recorder Task4,
n-gram slice and embedding parent now explicitly require pattern diagrams,
worked/runnable examples, use/avoid cases and failure modes. Future Agents/RAG/
Industry pattern material receives separate child tickets; current sequence stays.

Owner expanded current work with a deep visual real-world AI manual (lab-4gh.3),
beyond follow-ups. Brief manual-brief.md; delegated to real_world_manual (sol/high),
exclusive docs/real-world/**, glossary additions and Guides catalogue group. It
can proceed alongside core because no runtime files overlap. Root must wait for
manual stable/paused before full gates if reader checks inspect its files. Manual
gets independent reader review. No new app dependencies or future lab builds.
Future pattern tickets lab-lsz.2, lab-djc.2, lab-4gh.2 created; active recorder
Task4, n-gram slice and embedding parent amended for pattern pedagogy.

Preparation completed: source SHA2ff2e7f image
sha256:dde89a8ebb5b1fa5cc0cb02ba979c9b05c6e7b167fa68783e94b06d6f6a1dbfe,
tag modellab-recorder-outpost:2ff2e7f; labels include source/archive provenance.
Original Dockerfile unchanged, source HEAD/status/index/working diff identical,
existing images unchanged, zero running containers. See preparation-report.md.

Task1 stable: focused21 passed0.39s, actual Unix/TCP sockets; exact contracts in
task-1-report.md. Full pre-commit gate:1944 server passed/four platform skips in
137.06s (138.42s command), web969 pass (10.97s command), typecheck0.71s and clean
build1.22s. Logs /private/tmp/modellab-handoff-gates-kb285hzq/. Manual drafts were
parked under /private/tmp/modellab-manual.peKZrU so unfinished reader links could
not pollute gates; no test weakened. Commit then independent Task1 review.
