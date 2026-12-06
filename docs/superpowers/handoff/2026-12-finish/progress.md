# Finishing run, December 2026: ledger

One line per ticket or item. Evidence is the commit and, where one exists, a short
report next to the work. Earlier hand-over folders are history; nothing new is added
to them.

## Working copy found on 5 December 2026

Codex stopped part-way. Nothing was stashed; `main` matched `origin/main`. Six
untracked evidence folders were committed to `main` as they were, one commit each:

| Item | What it is | Reviewed? |
| --- | --- | --- |
| `2026-12-03-local-gpt2/product-fault-acceptance/recovery-helper/` | Proof-only helper for the GPT-2 resource recovery (lab-036.9) | By Codex's second agent; not in this run |
| `2026-12-03-local-gpt2/product-fault-acceptance/successor/` | Journal and audits of the recovered 40-update run | By Codex's second agent; not in this run |
| `2026-12-03-local-gpt2/product-fault-acceptance/queue-proof/` | Queue replacement proof: failed first attempt, corrected helper, result | Helper reviewed by Codex's second agent; the result is unreviewed |
| `2026-12-03-local-gpt2/product-e2e-verification/` | Browser gate logs and the recorder fixture correction | By Codex's root agent only |
| `2026-12-03-local-gpt2/product-release-acceptance/` | Source acceptance report and checklist | Unreviewed; production activation still pending |
| `2026-12-03-backlog-continuation/qwen-own-examples/task-2b-custody/component3b4b*` | Qwen custody patch, not applied to the source tree | Narrow slice accepted by Codex's second agent, with follow-up required |

Then `origin/claude/friendly-edison-ja2seg` was merged into `main` with no conflicts.

## Patch files under `docs/`

There were 22 (18 tracked, 4 in Codex's untracked work). Each was checked against the
tree in a throwaway clone.

Deleted, 11:

| Patch | Why it was deleted |
| --- | --- |
| `retention-parked/admission-foundation.patch` | Already in the tree, byte for byte (commit ac9e946) |
| `retention-parked/publication-original.patch` | Older draft, superseded by the publication code now in the tree |
| `retention-parked/publication-correction1.patch` | Older draft, superseded by the publication code now in the tree |
| `retention-parked/cli-original.patch` | Older draft, superseded by the external reader now in the tree |
| `retention-parked/host-partial.patch` | Older draft, superseded by `retention_host.py` in the tree |
| `2026-12-02-retention-publication/publication-candidate.patch` | Already in the tree, with later additions |
| `2026-12-02-retention-external-reader/external-reader-rereview.patch` | Already in the tree, with later edits |
| `2026-12-03-backlog-continuation/native-fine-tuning.patch` | Already in the tree (lab-036.8) |
| `queue-proof/fix.patch` | Proof-only, for a helper outside the repository; the patched helper is committed beside it |
| `recovery-helper/full.patch` | Proof-only and malformed; every file it would create is committed beside it |
| `recovery-helper/remaining-proof.patch` | Proof-only; its content is in the committed `remaining_proof.py` |

Older hand-over notes still name these files; they are in the Git history before
this commit.

Applied, 11, one commit per patch, each checked by a second agent as identical to
its patch, then the patch files were removed (none remain under `docs/`):

- Checkpoint retention, lab-g3c.11.8: `snapshot-retirement` e902643, `confirmation`
  308ddf4, `continuation-proof` 9ba7642, `older-full-unreviewed` 0884e58,
  `retention-proof-correction` 87f96f8. 240 retention tests pass. The code is
  inactive: the app loads only the read-only preview route.
- Qwen own chat examples, lab-036.10: `component3a` e3fbab7, `3b1` edd1291, `3b2`
  fed4402, `3b3` fd7c876, `3b4a` 5f6d28a, `3b4b` ac08082, plus the review follow-up
  c46c495 (refuse a child payload that is not canonical). 192 tests run in the
  server gate. The code is inert: nothing in the app imports it.

The `*.sha256.json` and `*-hashes.json` files beside the removed patches stay as
history; they record the file hashes the earlier reviews accepted.

## Tickets

| Ticket | Outcome |
| --- | --- |
| Hard-coded interpreter path | Fixed in c7ede22 for `gpt2_product` and `gpt2_tuning`; reviewed. The GPT-2 product source identity changed from 3907d24… to ef2e4e5…, so the earlier acceptance evidence refers to the old identity and activation needs acceptance re-run (lab-036.9). |
| Dockerfile Guide links | Fixed in 2ec4a54, 1b115ea, ebcbc28; proved with `docker compose build` and a running container; reviewed. What the image still lacks is lab-9bu. |
| CONTRIBUTING.md and AGENTS.md | Brought up to date in e94bb41, dddd35d, 09120cb; reviewed. |
| lab-d0x | Filed: one failing test in the separate examples suite, older than this run. |
| lab-6n3 | Closed. Product bug: each Microscope stage tab re-read the saved model and the second read was refused as busy. Fixed in 4d9a3aa; busy reads now retry within a fixed budget (c129602, aedcd46). Reviewed. |
| lab-9b6 | Closed. The test pressed the arrow key in the frame of its own scroll reset; it now waits two frames (879a199). Reviewed; product unchanged. |
| lab-e3s | Closed. The red GitHub run on ac64139: a deferred focus move in Chat took the key press. The test waits for focus (194f1ad) and the product now moves focus as the panel opens (9d49607, 08be5f5). Reviewed. |
| Server suite speed | 545 s to about 230 s on the Mac with the same tests, by one worker per two CPUs (6a094d8, aa5538c, ba34ecc). GitHub unchanged. Not reviewed by a second agent; the full gate passed. What is left is lab-n6o. |
| Section 3 designs | Nine designs written in `docs/superpowers/specs/2026-12-05-*-design.md` (7066cf2, e6fb975). Waiting for the owner's agreement on order and six decisions. |
| lab-3uy, lab-sf8.2, .12, .13 (settings audit) | In progress; not closed. Inventory at `docs/settings-inventory.md`. Every control is now registered or exempt with a counted reason: 498 settings and about 320 acting buttons and download links explained through one shared component, 311 buttons exempt; the drift tests fail for any control with neither (web `controls.test.ts`, server `test_controls_registry.py`). Every entry was then checked against the code by seven independent reviewers; about 180 findings fixed (0c64624 to 219a553). Left: walk every screen in a browser, the three dense screens, unverified glossary sources (lab-12e). Product findings filed: lab-koq, lab-15p, lab-k9b, lab-wwg, lab-fee, lab-3tl, lab-zd9, lab-xt4, lab-06k, lab-w7c. |
| lab-fee, lab-3tl, lab-zd9 (security findings) | Closed. Verified one by one; fixed test-first (cd59f36 to 9500e06), attacked by a second agent, fixes applied (57e90d2, b4a823b, cf1fed1, e39d5ad, 452b909, 58afdc5). A right token is always accepted, sign-out added, the Origin check now compares scheme, host and port, Continue asks for the private confirmation from one shared rule, Archive says what a private run's saved steps hold. Left: sandbox file writes (lab-hk follow-up ticket in beads). |
| lab-g3c.11.8 (retention) | In progress. Codex's five patches applied; the renewed-proof recovery defect fixed and independently reviewed, with the second-renewal gap closed (af1e11d, 80607c9, b2f6ff6); 265 retention tests. Still inactive in the app. The remaining 13 steps and five owner decisions are in `docs/superpowers/plans/2026-12-06-checkpoint-retention-completion.md`. |
| Teaching-coverage gaps and Guides reachability (first section 3 design) | Built, reviewed and corrected (bda666c to e8140fc, then 64faa7d to 56bdd51): reply speed in Chat, learning-rate schedule preview, loss against ln V, feed-forward drawing to scale, optional per-layer gradient norms with a committed timing script, every reader Markdown file in Guides with a test. |
| Browser walk (lab-12e item 9) | Done on a disposable copy: 119 states at 1440 and 390 px, both themes; results and the not-reached list are in `docs/settings-inventory.md`. Layout fixes bbe5442 to 5f3c567. |
| Dataset build reports | A real product bug found by a gate failure: a long-running server could discard a build child's final measurement after a system clock step. Fixed in a6ea040 with tests. Not reviewed by a second agent. |
| lab-w7c | Cause found for the intermittent Guides web test that turned GitHub red on c6a0e20: focus was set in a later task and could lose a race with the test; now set before paint (8dcf9be). The `saved-reply-states` e2e failure has not recurred and stays on the ticket. |

## Owner decisions, 6 December 2026

Asked once, answered by the owner in the session.

| Decision | Answer |
| --- | --- |
| Section 3 build order | Thinking models; Outpost chat through the lab; data sources and one format; engineering patterns tab; agents lab; models that are not neural networks; notes against retrieval; Hub models and the model tree; browser agent last. |
| A second local Ollama model | Yes; the agent chooses one small model with a permissive licence and records its licence and size here before pulling. |
| Second local Ollama model chosen | `qwen3:1.7b`: licence Apache License 2.0 (read on https://ollama.com/library/qwen3:1.7b, 6 December 2026), download 1.4 GB (Q4_K_M) per that page. Chosen because it is the same Qwen3 family as `qwen3:0.6b`, with the same tokeniser and chat template, so a comparison changes model size and little else, and the lab's token counts apply to both; it offers tools and thinking, as Outpost uses. `lfm3:1.7b`, which the design suggested, exists but is under the LFM Open License v1.0, not a plain permissive licence. |
| Hosted API (for example Claude) in any lab feature | No. Everything stays local. |
| Gated Hub models | A read token typed for one download, held in memory only; licence and access terms shown first. |
| NAS timing lesson | The lab writes only inside a lab-owned folder on the NAS location the owner picks. |
| Base model for notes against retrieval | The float Qwen3-0.6B bundle, for both arms. |
| Models that are not neural networks | Written by hand in NumPy, with scikit-learn beside them in `examples/` to check agreement. |
| When retention may run | Only from a button, with preview and confirmation every time. Never automatically. |
| Retention on finished runs | Snapshots only; full checkpoints are kept. |
| A removal interrupted by a crash | Snapshot removals are completed at start-up; a full-checkpoint removal waits for a button. |
| Retention for runs that need MPS or CUDA | Their full checkpoints are kept; snapshots only. |
| Enabling retention on the owner's real data folder | The owner does it by hand; no agent does. |
| Archive of a private run | States what it copies; no extra confirmation. |
| One-second delay on refusals from a locked address | Keep. |
| HTTPS proxy in front of the lab (for example Tailscale Serve) | Not used; stays refused. |
| Sign-out and copied cookies | Keep the cookie derived from the token; replacing the token file revokes. |
| GPT-2 fine-tuning (lab-036.9) | Re-run acceptance on disposable data and have it reviewed, then stop. The owner issues the approval receipt and activates. |
| lab-5rj.2 (thinking models) | Closed. Screen at `/knowledge/thinking` (4907a46 to 339d3a2); claims checked against the live local Ollama by a second agent; ten review points fixed (acc837b to eb9509f). The real-Ollama test is opt-in (`MODELLAB_TEST_REAL_OLLAMA=1`). Left: lab-5rj.6. |
| lab-g3c.11.8 (retention), continued | Plan steps 2 to 6 built (a343d5e to d7a9ca9): policy writer, one-use apply, propose/apply/check/settle routes, start-up settlement. Reviewed by a second agent: safe while unenrolled; findings fixed (0e646e2 to b30f279). 350 retention tests. Off unless the owner enrols the data folder by hand. Left: steps 7 to 13 (reservations, the policy screen, the crash matrix with killed processes, teaching). |
| lab-036.10 (Qwen own examples), continued | Admission records, job service, native supervisor and the first real tokeniser-only preparation built (0195f07 to 675d26c); still unreachable from the app. Reviewed: two must-fix availability problems (a marked-but-never-launched operation blocks all heavy work; settled records fill the shared guard's budget) and seven should-fix. NOT yet fixed when this line was written. GPT-2 lock is 46 files, identity 59ecfdc8…. |
| lab-tu7, lab-tre, lab-lf3.6 | Checked criterion by criterion in a browser; not closed. Remaining work split into lab-tu7.2 to .4 and lab-tre.4 to .8; lab-lf3.6 needs a design. |
| Beginner review of every page | Eight page groups reviewed in a browser as a newcomer, fixed, and each checked by a second agent against the code; README, guides, architecture updated and `docs/CURRENT-STATE.md` written. Larger items: lab-sf8.14 to .21. |
| lab-w7c | Closed: both intermittent failures had real causes (8dcf9be, d403411). |
| lab-5rj.5 with lab-5rj.1 (Outpost chat through the lab) | Built on `finish/outpost-chat`, NOT reviewed by a second agent. Context view (sixth recorder stage), case sets, replay comparison, Outpost-rule grading and the link to tuning; concept guide `docs/concepts/context-and-comparison.md`. Token counts match Ollama 0.40.16 exactly without tools; tool definitions are derived from Ollama's total (the lab could not reproduce Ollama's tool text). Not done: fresh runs through a disposable Outpost, Outpost's tool questions, attaching failing cases to the tuning lesson's held-back checks, a live recorder capture with Docker. Tickets left open. |
| lab-5rj.5 review fixes | An independent review (tokeniser checked against the live Ollama) found 13 points; all fixed on `finish/outpost-chat` after merging main, NOT yet re-reviewed: gap groups, chat passage limits read from Outpost ddee6baf25e9, heap-based BPE with a 300,000-character bound and a bounded cache, a hardened GGUF reader, the derived tool share's name, model digest comparison, run order, cached count, loading mark and an optional saved warm-up, the judge's JavaScript pattern meaning with Outpost's commit and tree state, preview-then-delete for case sets and comparisons with a Storage entry, and what a replay changes. |
| lab-sf8.14 to .21, lab-tre.4 to .8 | Closed. The larger beginner-clarity items, built in eight worktree branches, each checked and corrected by a second agent, merged at 0378f58. Leftovers: lab-sf8.22. |
| Design pass | Whole-app design, accessibility and chart pass using the design skills (b7195c4 to e1f3050, merged). Coloured side stripes removed, headings in ink, one selected style, a validated chart palette, 44 px phone targets, contrast fixes. The design system is in `DESIGN.md`. Not reviewed by a second agent. Explore, the run page and the Microscope still need their content reorganised. |
| Guarded native children | Sandbox profile paths, inline profiles, exec and signal limits (GPT-2 product and the chat device probe), teardown that kills the group before collecting, descendants recorded at teardown, a clear error for a held model slot (8fe4592 to 4521337); reviewed and fix-checked. GPT-2 product identity is now a6e14ddc…; acceptance still to re-run. lab-d0x closed. |
| lab-036.10 (Qwen), continued | Review findings fixed and fix-checked (4a23986 to 2fc1fe7, then 2c2cfb8, 7c1b78b). Still unreachable from the app. Left: the staged preparation store, app wiring, the screen, real own-example training. |
| lab-5rj.5, lab-5rj.1 (Outpost chat through the lab) | Closed. Context view, case sets, model comparison, link to tuning (e5dd997 to 4200791, merged). Tokeniser checked against the live Ollama. Second model: qwen3:1.7b, Apache 2.0. Left: lab-5rj.7; live capture needs Docker. |
| lab-djc.3, data sources | Closed (lab-djc.3). Each source verified by using the app with fixtures; Parquet and JSON tables, numbered notes snapshots with diffs, the one-format lesson, removing the lab's own folder on a location. Left: Hub downloads from the Downloads page, Hub row boundaries, a real NAS measurement (new ticket). |
| lab-4gh.2 (engineering patterns tab) | Closed. 25 patterns on the Map with honest status and the person's latest measurement. |
| lab-lsz.1 to .3 (agents lab) | Closed. Context inspector, four patterns on one task, planner with workers and a judge, local Qwen models, safe fixed tools. The second agent found the "parallel" workers were computed one after another by Ollama; the page now says so. lab-lsz.4 (browser agent) not started. |
| lab-4gh.1 (classic models) | Closed. Logistic regression, tree, boosting, k-means and least squares by hand in NumPy on the same held-back positions as the n-gram and GPT scorers. |
| lab-g3c.11 (retention), continued | Steps 8 to 13 built and checked: invalidation, new-save refusal, eligibility tests, the saved-file limit panel, the SIGKILL crash matrix, the guide. Off unless the owner enrols by hand. Left: step 7 (needs locked `worker.py`), the empty staging folder at start-up. Tickets stay open. |
| lab-036.9 (GPT-2) | NOT ready to activate. Re-acceptance run and independently reviewed (reacceptance-2026-12-06*.md): identity and fault checks confirmed; tensor-level claims not recomputed (workspaces deleted before review); storage refusal not shown; memory floor trips in normal use. One more pass planned. |
| lab-hhq (code audit) | Read-only audit done; 24 tickets lab-hhq.1 to .24. |

## Owner decisions, later on 6 December 2026

| Decision | Answer |
| --- | --- |
| Refactors from the audit | Do the top three now (shared sampling limits and length counting; one child-process exchange; one preview-then-confirm deletion), and the "when next touching" ones as each area is worked on. |
| GPT-2 memory floor | 8 GiB free to open or continue a run; while running, stop only below the policy's 4 GiB running limit; the screen says it was memory, that saved states are kept, and what to do. |
| Empty `.retire-…` staging folder left by a kill | Start-up removes it only when it is completely empty, lab-made and no removal record refers to it. |
| Turning retention on | A disposable copy with retention enrolled for the owner to try first; the owner's real data stays unenrolled. |
| Styling | Delegated to the agent. |
| Agentic workflows | Add the workflow patterns beside the agents, with guides on the common patterns (owner's request). |
| lab-lsz.5 (agentic workflows) | Closed. Workflows tab (seven workflows, the durable-steps lesson), guides on agentic workflows, designing an agentic workload and what runs this in real work, an Airflow example (plain-Python pipeline run here; the Airflow DAG not run: Airflow is not installed). Sources opened and quotations checked by a second agent. The durable lesson, real-work guide and Airflow example had no second-agent check of their own. |
| lab-koq, lab-hhq.1, .2, .3, .14 (first two refactors) | Closed. One server definition of generation limits reported by `GET /api/limits`; byte counting shared; one bounded child-process exchange. lab-15p mostly done (comment on the ticket). |
| lab-tu7 and children | Closed. All 20 snippet kinds run and matched; by-hand programs for the Microscope, Follow, Coding lab and Recorder kept true by a test; guide "Reproduce the lab's numbers by hand". Not done: MiniLM, GPT-2 and Qwen screens (model files absent from the default folders). |
| lab-lf3.6 (grading in the browser) | Closed. Keyboard-first grading, server drafts with revisions, new versions only, trainer counts from the server's real rule. Follow-ups filed: private confirmation on the server; one intermittent focus wait. |
| Phone-width guard | The widened-text check now draws in a fixed-width font so macOS and Linux measure the same; every screen added this week is covered (a6658769, c7f63e0a, 1101bf61). |
| lab-036.9 (GPT-2) | Re-accepted against identity 442880c1…; report `reacceptance-2026-12-07.md` (sha256 150c5c1aeaddc7f9e720eaea00882be317703482abc8ca32cf53223a2e12f101) and independent review `reacceptance-2026-12-07-independent-review.md` (sha256 dd843517545210ece93767be5aca3f27f76408b2d395550535f537116bcb8734), which recomputed the tensors, the optimiser step and the losses. Waiting for the owner: approval receipt and activation. Ticket stays open until then. The two files are named and titled 7 December, but the run, the report and the review were all made and committed on 6 December 2026 (58f4ea6b, 57bd5aaa); they are evidence with recorded hashes, so they are left as they are and only this note corrects the date. |
| First wave of 6 December (afternoon; this row first called it "7 December") | Six branches merged with all gates green (web 2,441; server 6,224 passed, 34 skipped; e2e 134 passed, 10 skipped; examples 501 passed, 7 skipped) and no locked file changed (GPT-2 identity still 442880c1…): lab-k9b, lab-xt4, lab-06k, lab-hhq.11, lab-hhq.18, lab-ynf, lab-dka, lab-5rj.7, lab-9bu closed (product bugs); lab-036.1, lab-5rj.3 closed (model tree by hand, which tool runs which model); Explore, the run page and the Microscope reorganised; shared deletion (lab-hhq.4, lab-wwg: partly done, tickets open); Qwen own-example preparation wired behind an owner-only switch (lab-036.10: open; training not done). Each branch was checked and corrected by a second agent; the coordinator's own follow-ups after the merges were not, at the time (listed in the row "Integrators' follow-ups" below). Changes that need a locked file are collected on one ticket for the next acceptance. |
| Second wave of 6 December (evening; this row first called it "7 December") | Five branches merged (finish/flaky, finish/leftovers, finish/browser, finish/reasoning, finish/qwentrain), each built and then checked and corrected by a second agent; finish/notes not merged (its review found the lesson's result depends on the thread count). No locked file changed; GPT-2 identity still 442880c1…. The coordinator's own follow-ups were NOT reviewed by a second agent: browser runs deleted from their tab through the shared preview and counted once on Storage (9593dad4; this row first said "worked-steps runs", which were counted once on the finish/reasoning branch, not by a follow-up); the agents run list says "left running"; the direct DELETE routes for datasets, tokenisers and n-gram models removed (tests moved to the preview path); the run page's step links before the chart on wide screens; numbering note for browser actions and elements. Not done: GGUF export and Ollama import (tools need approval), own Qwen example training (locked files), the header's "No run training" ignoring worked-steps training, the rest of the shared-deletion migration (runs, snapshots, recorder sessions, knowledge evidence). |
| Integrators' follow-ups, 6 December | Commits the coordinator made on `main` between and after the two waves, none reviewed by a second agent when made. After the first wave: e484ffb8 (model tree counts with formatCount), b53c720e (delete one model tree through the shared deletion, a new server kind), 2c445a4a (own Qwen examples' tables), d1134be2 (knowledge reads the greedy threshold from `GET /api/limits`), dcb1ac38 and dd30c070 (wide-text checks), c8f1913c (a private corpus's passage asks for agreement before any request), 3af57e01 (Downloads' empty-queue line), 2739daf0 and 293ba062 (README, current state, ledger and beads for the first wave), 86488a03 and 21e497ff (environment-variable reference), 08a9f26a (replaced-data test on Linux), 1632a9a0 (architecture map focus). After the second wave: 6e303ec9 (worked-steps seed list and DESIGN.md numbering note; its code change dodged the numbering guard), 9593dad4 (browser runs deleted from their tab), 9a7085b5 (left-running durable runs named in the list), f3d9f331 (direct DELETE routes removed, tests moved to the preview), 71e591d6 (wide-text durable run), f7f3773b (step links before the chart on wide screens), 685af5d4 (n-gram export example test), 4d7fe0c3 (fixed-script run named as run with no model), 0b46f5ad (current state, README, ledger). Since reviewed: a fresh second agent read all of them on 6 December (`review5/followups.md` in the session scratchpad, at 98466c45; it names dcb1ac38, 71e591d6, 08a9f26a, 1632a9a0, 86488a03 and 21e497ff only in passing or not at all). Its findings on tests weakened by f3d9f331, the n-gram removal test, the dodged guard, the practice-attempt e2e step, the run page's remount, stale control help and dates are fixed on finish/truthfix; uploads still deleted through their direct route on Storage and Storage's total leaving out embedding corpora and n-gram models are left to other branches. A second agent checked those fixes on finish/truthfix (rerunning the worked-steps figures, opening each new source, and widening the check for sentences that say something cannot be deleted, which then found two more stale ones). |
| Guides page | Opening Guides parsed every guide to read its title; now reads only to the first heading: about 970 ms to about 145 ms in the built app (6c0072d6, 172338cf). |
| Third wave of 6 December (night) | Four branches merged in order: finish/secfix (framing and Content-Security-Policy headers, cross-site refusal, the `X-Modellab-Page` header for lookups that connect out, uploads deleted through the preview, Storage counting every byte once), finish/truthfix (teaching text, control help and the two new checks: "In the code" names resolve; "cannot be deleted" phrases are allowlisted), finish/beginfix (Start here at `/start`, the step strip, the grouped menu, preselection, glossary at first use, the Ollama local-only notice) and finish/notes (Learn or look up, lab-djc.4; its Qwen arms are not built). Each was built and checked by a second agent; finish/notes' seven later commits (76658733 to 4caa4a1f: the reading-practice base and the re-measured runs that answer its review's thread-count finding) had no second-agent report found. Conflicts kept both sides; registries and the environment-variable reference regenerated. The notes lesson's comparisons are counted once on Storage (under Other saved records, not in the knowledge row as the branch had it). NOT reviewed by a second agent, the integrator's own commits after the merges: glossary links at first use on the notes lesson (797ada37), focus to the run's heading after Start short training run, and the Tiny GPT and loss check glossary entries (79a0944d), Run and Stop focus in the notes lesson (62c31a39), the e2e harness refusing an empty, unreadable or owner's port (9c80acd5, 5b420127), the CSP check over the new screens and the phone menu (cdf989c2), Storage and README naming the comparisons (2eab2e86), and the current-state and README text. No locked file changed; GPT-2 identity still 442880c1…. |
| Export merged (lab-036.7), 6 December (night) | finish/export (Qwen export to Ollama: merge, F16 GGUF conversion with the pinned llama.cpp v1.1.1 checkout, file and reference checks, a separate-Ollama check and a previewed Import button; built and reviewed by two agents) merged into `main` (25d23569). Conflicts: `docs/glossary.md` kept both sides' entries; `docs/environment-variables.md` regenerated. NOT reviewed by a second agent, the integrator's commits after the merge: the `chat-export` deletion kind on the shared preview, refused while an import runs and never touching Ollama, the cross-site test for Preview and Import, and the byte-walk test seeding `chat-export` (f511217d); Storage's Chat model exports group (5001b793); glossary links at first use in the export section (e6ef8881); the export section and its preview in the CSP check (621e3c32); current state, README, architecture and guide (b12dea18). The llama.cpp checkout was moved into the repository's git-ignored `tools/llama.cpp`; the toolchain check passes there, but the reference reader built before the move no longer starts (its library path names the old folder) and was not rebuilt. No locked file changed; GPT-2 identity still 442880c1…. |
| Courses (finish/courses, owner's request after seeing a site of short AI lessons; game side: "progress and checks only") | Built; reviewed by two second agents (framework and server on `finish/courses`, content of courses 2 and 3 on `finish/courses-b`), both merged into `main` on 6 December and reconciled by a third agent: course 2 reads the run its check passed, the strip follows the course the person is in, steps link their sources, the agent-run view shows a model's claim beside the basket, three runs per press said, layout and policy checks over courses 2 and 3. The reconciliation is NOT reviewed by a second agent. Design: `docs/superpowers/specs/2026-12-06-courses-design.md`; patterns in DESIGN.md. Three courses, 18 lessons, each 5 to 10 steps with a build at the end: "How a language model writes" (6 lessons, 35 steps), "How a model learns" (6, 39), "From model to assistant" (6, 47). Exercise kinds: choose, several, order, fill (number, word or computed by the lab), predict-then-reveal, do-it checked by a named server check, try. Progress per course in `courses/<id>.json` (written whole and renamed), counted in Storage and deleted per course through the shared deletion (`course-progress`), cleared by Delete lab data. The start screen's one primary action is Take the guided course and the strip follows the course's lessons (replacing the six-step strip). Courses 2 and 3 were written by two parallel forks of the integrating agent; each took its own lessons on a private lab, as the integrator did course 1; no independent second agent has read any of it. Left: course 2's middle lessons and course 1's context-window lesson are mostly text with a quiz; a build's do-its pass on older things the lab already holds; course 3's model run was taken by the second reviewer only (qwen3:1.7b), the reconciler used the fixed script. |
