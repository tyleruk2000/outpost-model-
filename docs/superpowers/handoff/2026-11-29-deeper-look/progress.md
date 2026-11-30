# SDD ledger — plan: docs/superpowers/plans/2026-11-28-deeper-look.md
Spec: docs/superpowers/specs/2026-11-28-deeper-look-design.md (builds on 2026-11-28-model-lab-design.md). Branch claude/friendly-edison-ja2seg, start 67488c9. All agents on opus (owner's request). Push works now: push after each task completes.
Owner approved the design ("I approve"), then added storage/NAS, Ollama export, internet allowed; plan start taken from "can use the internet no issue at all" after being asked to say go.
Rules files in this folder: implementer-rules.md, reviewer-rules.md, rereview-rules.md, global-constraints.md, web-context.md. Briefs: task-N-brief.md (1..28).

## Pre-flight scan
| Tasks | Produces / consumes | Finding |
|---|---|---|
| 1→4,5,7 | GPTConfig switches, Edits, forward(edits=) | agree |
| 1→14 | "switch" field type, look_for/why | agree; Task 13 rewrites wording later |
| 2→3 | DELETE refuses "active or queued" but the queue arrives in Task 3 | Ruling: Task 2 refuses the active run; Task 3 extends the refusal to queued runs — plan order — none |
| 2→6,10,20,26 | snapshots vs checkpoints; needs_full_checkpoint | agree |
| 3 vs project 1 | second POST /api/runs now queues instead of 409 | intended (spec G "Queue"); Task 3 updates the old test; e2e unaffected |
| 4→5..10,22 | abilities, ComponentAdapter, lab module | agree; abilities list names walkthrough/one_step before their routes exist (web arrives later) — fine |
| 5→16 | TraceStep/Value shapes; step anchors + excerpts.step_line | agree |
| 6→17 | one-step response | agree |
| 7→18 | Ablation on /api/inspect and /api/generate; attribution | agree |
| 8→19, 10 | surprise | Task 10's timeline/surprise reuses Task 8's function |
| 9→19 | neurons index + events | agree |
| 11→21 | Source types incl. url/public; uploads | agree |
| 12→25 | settings.py + /v1 routes | Finding: /v1 routes and any new top-level routes must be registered before the static catch-all in app.py. Carry into Task 12 dispatch. |
| 12→26 | settings.py gains archive_dir | agree |
| 3→13 | CATALOGUE.measured | agree; Task 13 is long-running (many small training runs) |
| 22 | snippet names need Tasks 5–9; web button on panels from 16–19 | ordered correctly |
| 26→28 | storage; docs last | agree |
| all→28 | project-1 docs/README/explain say "makes no outbound request" | must be reworded in Task 28 to the new rule; e2e outbound guard stays |
Per task self-consistency: 1–28 read; no contradictions found. Task 27 is explicitly allowed to end in "documented, not shipped".
Ruling: as in project 1, the review of task N runs while task N+1 is implemented; fixes for N are applied by resuming N's implementer once N+1 has committed, and concurrent fixers touch disjoint directories with explicit-path commits — saves hours — a fix may touch code N+1 built on; caught by N+1's review and the final review.
Ruling: no per-task todos; this ledger is the tracker — session instructions forbid TaskCreate for tracking — none.

## Tasks
Owner instruction (after start): use visualisation libraries where possible; rich visuals; tools to examine data. Ruling: Observable Plot + D3 as defaults, bundled locally; existing hand-made charts kept, not rewritten — consistency and effort — if wrong, a later consolidation in the audit phase. Plan constraints, web-context.md and Task 21 brief updated.
Owner brief recorded for project 3 (embedding lab): train from scratch, tune all-MiniLM-L6-v2, export ONNX q8 for Outpost, score with Outpost's scripts/search-eval (95 questions, nDCG@5).
Standing instruction from owner: Opus for all coding and review agents.
Task 1: implemented a66b771..68689f5 (server 353, web 322, e2e 3). Switch fields default True with "removes": True (accepted). Unknown field types render read-only in the web form. Note → Task 7: zeroing all heads + MLP of a block leaves the attention projection's bias; "whole block off" must remove that too. Note → Task 14: web size estimate must account for switches.
Task 2: dispatching, BASE 68689f5
Task 1: review → Needs fixes. Important: (1) edits plumbing clutters Block.forward and the attention excerpt — use a no-op NO_EDITS LayerEdits default so each edit point is one unconditional line; (2) interim web form shows "No position embeddings: true" for a model that keeps them — honour `removes` or hide unknown-type fields. Minors to include: _layer_norm helper inside the block excerpt or commented at call site; Block docstring vs use_residual; Edits input checks (KeyError, bool as int); comment on recorded logits; FieldType lists "switch"; a T>1 forward-pass mean-edit test. Fix after Task 2 commits (implementer ac8c0c33d65413b2b).
Note → Task 5: tell an Identity norm from a real one via config.use_layer_norm, not module type.
Task 2: implemented 68689f5..e6e1c2c (server 381). Continue gained optional {step}; new code not_latest_checkpoint; estimate totals + counts. Notes → Task 14/15: snapshot_interval in the form groups; web RunInfo fields. Task 1 fix round 1 dispatched.
Task 2: complete (commits 68689f5..e6e1c2c, review clean)
Task 2: minor → Task 3 dispatch: FileNotFoundError around kind.load in load_adapter → checkpoint_not_found (+test); store.get(measure=False) for callers that only need steps; delete via rename-to-staging then rmtree, OSError → LabError; test forget_adapters on resume
Task 2: minor (deferred): symlinked checkpoints/ dir no longer listed (Task 26's archive is the supported route); symlinked runs/ root followed on delete; validate special-cases snapshot_interval (use an `optional` field attribute); architecture.md "latest checkpoint" wording (Task 28)
Task 1: fix round 1 committed e6e1c2c..656a247 (server 389, web 322), re-review dispatched. Task 3: dispatching, BASE 656a247
Task 1: fix round 1/5 (8 addressed, 0 open; commits e6e1c2c..656a247)
Task 1: complete (commits a66b771..68689f5 + 656a247, review clean)
Task 1: minor → Task 5 dispatch (it edits gpt.py for anchors): LayerEdits frozen dataclass with a tuple so shared NO_EDITS cannot be mutated; move _layer_norm back above the block excerpt with a call-site comment; restore parentheses `(x + attn_out) if self.residual else attn_out`
Task 3: in progress, implementer a669932259d114378, BASE 656a247
Owner (during build): take inspiration from / link to TF Playground, Transformer Explainer, TensorBloom, W&B, TensorBoard, trackio, LLaMA-Factory; add an agents lab to the programme. Spec gained 'Other tools' section + project 6 Agents lab (programme now 9 projects); Task 25 gained Resources page + SeeElsewhere (links fetched and checked when added). Brief 25 regenerated.
Owner: wants a diagram like Transformer Explainer's main flow graph; reuse open-source code where licences allow. Task 16 gained 'the flow view' (D3, real values from the trace, licence check before any reuse). Brief 16 regenerated.
Task 3: implemented 656a247..4b8b2aa (server 421 in 81 s). Queue loads a queued run's inputs under the worker lock (flag for review). Notes → Tasks 14/15: web must show queued/queue_full. Task 4: dispatching, BASE 4b8b2aa
Task 3: review → Needs fixes. Important: (1) queued run's inputs load under the worker lock (blocks stop/pause; up to 10 encodes back to back) and start_queued is awaited before the lifespan yields (app does not open); (2) queue tests read gate.starts / events too early (flaky).
Ruling: queue order is first-in-first-out by when a run was queued (a `queued_at` stamp), not created_at — a continued old run must not jump ahead — reviewer flagged; my original rule was wrong — none.
Ruling: experiment request overrides may not set a key the entry's base or variant sets (bad_config) — it would silently make both runs identical — none.
Fix round 1 after Task 4 commits (implementer a669932259d114378) with minors: GateKind defaultdict race; test every catalogue key is a field; delete racing a read → run_not_found; _list_steps FileNotFoundError; orphaned experiment on launch failure (write the record first / return created runs); reuse encoded inputs when tokeniser ids match; keep the earlier error when a queued continued run is stopped; retry/log if the hand-over raises.
Task 4: implemented 4b8b2aa..f5b4058 (server 464 in 84 s). final_scale is a dict; gpt.py gained edit_attn_bias line; ablation component kind attn_bias; abilities per model. Notes → later: web ArchInfo.abilities (Task 14+). Task 3 fix round 1 dispatched.
Task 4: review → Needs fixes. Important: require_ability's refusal is ungrammatical and gives no reason; describe() must carry a reason per missing ability ("unavailable": {ability: reason}) so an absent panel can say why. Fix round 1 after Task 3 fix commits (implementer a74e338c1b60f1dd3), with minors: edit_attn_bias comment wording/line length; docstring names the axis (mean over C per position); assert eval mode in components(); rename gpt ABILITIES; require_ability returns/checks ComponentAdapter; drop `surprise` for a model without a causal mask (with reason); Loaded.model shared-cache warning; tests for per-thread recorder and not_a_gpt; ruff findings.
Task 3: fix round 1 committed f5b4058..2dedf7b (server 475 in 89 s), re-review dispatched. Task 4 fix round 1 dispatched.
Task 3: fix round 1/5 (10 addressed, 0 open; commits f5b4058..2dedf7b)
Task 3: complete (commits 656a247..4b8b2aa + 2dedf7b, review clean)
Task 3: minor → Task 6 dispatch (it works in training/): test_both_runs_on_one_tokeniser_encode_the_text_once is timing-dependent (count calls during the request); _hand_over_safely clears _starting only if this thread's claim and _hand_over checks _run_id is None before _launch; re-check also confirms the run is still at the front (queued_at unchanged) so stop+continue during preparation cannot jump the queue
Task 3: minor (deferred): shutdown can wait on a hand-over's load (bounded by the limit); failed load after _closing writes a status; single POST /api/runs whose launch fails returns 200 with a failed run (untested); overfitting experiment's steps cannot be overridden (by the no-override ruling)
Task 4: fix round 1 committed 2dedf7b..7c669f8 (server 483 in 88 s), re-review dispatched. Task 5: dispatching, BASE 7c669f8
Task 4: fix round 1/5 (9 addressed, 0 open; commits 2dedf7b..7c669f8)
Task 4: complete (commits 4b8b2aa..f5b4058 + 7c669f8, review clean)
Task 4: minor (deferred): require_ability's reason-branch hint is GPT-worded in kind-agnostic base.py; "A {kind} model" article; kind name typed twice in gpt_kind; _check_eval message wording for mlp_activations
Task 5: in progress, implementer acc29e6f0667d7149, BASE 7c669f8
Task 5: implemented 7c669f8..c82973b (server 510 in 87 s; trace 7–26 ms Tiny, 51–67 ms Medium, ~830 KiB). softmax_out anchored in sampling.py; residual lines carry two step ids; qkv output a (3,D) matrix; masked score null; line counts from file top. Notes → Task 16. Task 6: dispatching, BASE c82973b
Task 5: review → Needs fixes. Important: the scores step's note names "the largest score" among visible tokens only while the row shown includes later tokens with larger scores. Fix round 1 after Task 6 commits (implementer acc29e6f0667d7149), with minors: grammar on one-token cases ("1 scores", "1 tokens'") and a first-token wording for mix; a guard that each formula's call appears in its anchored line; a display-slicing test (scores recomputed from pattern/qkv); adapter._check_eval() in trace; one regex for step markers; a line in gpt.py's module docstring saying what [step: …] and [excerpt: …] markers are.
Task 5: minor (deferred): response repeats ~a third of its numbers (labels per row; outputs repeated as next inputs); ln1/ln2 markers sit on compound lines (Walkthrough highlights the attention call for "layer norm")
Task 6: implemented c82973b..4a69736 (2 commits: 583daa1 queue minors, 4a69736 one step; server 538 in 92 s). training_step split into compute_gradients + update_weights. Concern: Medium step 2.8 s; N steps recomputed each time (20 ≈ 55 s) breaks the 3 s rule.
Ruling: one-step keeps the stepped model+optimiser in memory for the most recent (run, step, seed, weight-independent) session so "Step again" computes only the new step; same request still gives the same answer (it is memoisation of a deterministic prefix); one session held; if evicted it recomputes as a background-style bounded call capped at 5 recomputed steps for models over 2M parameters — the 3 s rule — more memory held (one model + optimiser).
Ruling: add an `optimiser` excerpt around make_optimiser in this task's fix round (the One step view needs it) — plan named it — none.
Task 5 fix round 1 dispatched.
Task 6: review → Needs fixes. Important: seeding/restoring the global CPU RNG can silently break a concurrently starting/training run's reproducibility, and vice versa.
Ruling: a shared global-RNG lock (in loop.py) taken by the sandbox step and by train_gpt around its seeding + model/optimiser construction; when the sandbox model has dropout > 0 while a CPU run with dropout is active the response says `deterministic: false` with a note; no child process — smallest change that removes the silent case — a rare non-reproducible dropout step is labelled, not prevented.
Fix round 1 after Task 5 fix commits (implementer a2071567f221eb91f): the RNG lock; the in-memory session (split build from step; save the session's own RNG state; carry the seed+k counter); `optimiser` excerpt on make_optimiser; minors: decay-visible new_value assertion; whole-state-dict comparison with the real step; wording when grad_clip is 0; groups built once; queued_since tolerant of a bad status file; the `---` divider in loss-and-gradients.md.
Task 5: fix round 1 committed 4a69736..bcc8565 (server 547 in 88 s), re-review dispatched. Task 6 fix round 1 dispatched.
Task 5: fix round 1/5 (6 addressed, 1 open — mask note pronoun follows `visible` not `hidden`: "The 5 scores … so it gets no weight"; commits 4a69736..bcc8565). Round 2 after Task 6 fix commits: pronoun follows hidden count, whole-note tests at position 0 and T−2; tighten the formula guard (left-hand side must also be in the code line; add/replace lines checked as whole formula).
Task 6: fix round 1 committed bcc8565..9a0ea26 (server 563 in 88 s), re-review dispatched. too_many_steps counts steps this request must compute (accepted). Kept Medium session ≈200 MB. Task 5 fix round 2 dispatched. Task 7: dispatching, BASE 9a0ea26 (concurrent with Task 5 round 2: disjoint files, explicit-path commits).
Task 5: fix round 2 committed 9a0ea26..e09481e, re-review dispatched.
Task 5: fix round 2/5 (2 addressed, 0 open; commits 9a0ea26..e09481e)
Task 5: complete (commits 7c669f8..c82973b + bcc8565 + e09481e, review clean)
Task 5: minor (deferred): mask-note test never asserts a mask step exists; formula guard is a substring test for ln1/ln2 only
Task 6: fix round 1/5 (8 addressed, 0 open; commits bcc8565..9a0ea26)
Task 6: complete (commits c82973b..4a69736 + 9a0ea26, review clean)
Task 6: minor (deferred): GLOBAL_RNG_LOCK held for the whole sandbox window delays a run's start / an uncached Explore load by up to the request time (narrow it: hold only to build and around dropout steps); a refused too_many_steps request throws away the kept session (check size first); peak memory ~12× weights (~300 MB Medium) during a kept-session step
Notes → Task 17 (web One step): response field names from the code (backward.layers, update.arithmetic, m_before/v_before, beta1/beta2/eps/t, deterministic, dropout, parameters); excerpt `optimiser` exists
Task 7: in progress, implementer a6eebb8aa90ac048a, BASE 9a0ea26
Task 7: implemented e09481e..56786f5 (server 594 in 88 s; attribution ~41 ms Medium). components() gained 'unembedding' key; MLP presence read from 'neurons' in unavailable; mean-mode block keeps attn bias (→ Task 18 wording); done event carries ablated. Task 8: dispatching, BASE 56786f5
Task 7: complete (commits e09481e..56786f5, review clean)
Task 7: minor → Task 9 dispatch (it works with MLPs/adapter): ArchInfo.has_mlp (one source) instead of the "neurons in unavailable" convention; echo/docstring say a mean-mode block keeps its attention bias ("the block's average output", not "no block"); ablated = count > 0; a test of generate with ablation + forced + ids; a test for head: -1
Task 7: minor (deferred): chat/routes imports AblationRequest/switch_off from inspect (move to inspect/ablation.py); shared fall-through readability in switch_off; long line in adding-a-model-kind.md
Task 8: in progress, implementer a7a881906e2f49073, BASE 56786f5
Task 8: implemented 56786f5..9f73620 (server 615 in 98.6 s). Limit 20,000 tokens (10,000 with a second checkpoint).
Ruling: keep the 20,000 / 10,000 limits; 3.3–3.8 s at the largest BPE vocabulary on this 4-thread container is accepted as "about 3 s" (the owner's machine is faster; the common character case is ~2 s) — avoids a vocabulary-dependent limit — a slow machine with V=8192 waits ~4 s.
Watch: server suite time 98.6 s of the 180 s budget.
Task 9: dispatching, BASE 9f73620
Task 8: review → Needs fixes. Important: second-checkpoint refusals come after the first full scoring pass. Fix round 1 dispatched (a7a881906e2f49073; surprise.py + test only, concurrent with Task 9) with minors: reuse when same checkpoint; docstring; MAX_TOKENS comment; prob precision; same_windows flag + different-block_size test; snapshot step2 test.
Task 8: fix round 1 committed 9f73620..611412a, re-review dispatched.
Task 8: fix round 1/5 (7 addressed, 0 open; commits 9f73620..611412a)
Task 8: complete (commits 56786f5..9f73620 + 611412a, review clean)
Task 8: minor (deferred): three blank lines in test_surprise.py:306
Task 9: in progress, implementer a2021680b4ee387c0, BASE 9f73620
Owner (during build): teach what context is and what is in it. Spec section P added; plan gained Task 29 (context bar in Chat + concept guide), to run before Task 28. Programme: full context inspector in projects 2, 5, 6. Plan is now 29 tasks.
Task 9: implemented 611412a..81903a1 (server 651 in 95 s; Medium build 60–67 s, index 46 MB). Extras: neuron_readout(layer), mlp_activations_batch, neurons.ready/failed events, has_mlp. Concern: training split encoded inside the build thread (BPE encode is pure Python → holds the GIL; no stop check). Task 10: dispatching, BASE 81903a1
Owner: file beads for the context work and work on it. Beads initialised in this repo (prefix lab, no hooks, no agents file; sandbox mode, export committed at .beads/issues.jsonl): 9 project epics, 29 Deeper look task tickets (1–8 closed, 9–10 in progress), context inspector tickets under projects 2/5/6, a deferred-minors triage ticket, an owner-check-on-Mac ticket. Keep it current: close a task's ticket when its review is clean (bd --sandbox close <id>), then `bd --sandbox export -o .beads/issues.jsonl` and commit .beads with explicit paths.
Ruling: Task 29 (context) keeps its place in the order (after the Chat-adjacent web tasks, before Task 28) — it needs nothing earlier but touches Chat web code other tasks do not; ticket is P1 — if the owner wants it sooner it can run next among web tasks.
Task 9: review → Needs fixes. Important: the whole training split is BPE-encoded inside the build thread (pure Python, holds the GIL: measured 1.1 s for Outpost's 1 MB, torch ops on other threads 165× slower meanwhile; ~55 s for a 50 MB upload; no progress, no stop check).
Ruling: one shared "encoded split" cache — `datasets/<dataset>/encoded/<tokeniser>.<split>.pt` (token ids), built in a child process (spawn, as tokeniser training does) with progress and a stop, reused by the neurons build, the worker's prepare_inputs and one-step — the same freeze already happens at every run start and would bite with 50 MB uploads (Task 11); do it once — more moving parts; cache must be invalidated when the dataset or tokeniser is deleted (ids are immutable otherwise).
Fix round 1 after Task 10 commits (implementer a2021680b4ee387c0) with minors: stale-weights index (record file identity at load, compare at checks); FileNotFoundError in _save → gone, + test deleting run/snapshot during a build; re-check index under the lock (duplicate build); never-firing neuron flagged, NaN weights refused cleanly; float32 peak written into the row; state which positions were read when context > 256 (return window length).
Task 9: minor (deferred): Windows mmap + os.replace; memory for the largest model (~2 GB); EFFECT_NOTE wording without layer norm; neurons.py is 699 lines (split scan from lifecycle)
Owner: wants server and client on different hardware; agreed scope = trusted home network with a token, SSH tunnel/Tailscale from outside. Spec section Q + plan Task 30 (network mode, before Task 28); programme gained 'Several machines, compared' as project 3 (programme now 10 projects; later ones renumbered). Beads filed. Plan is now 30 tasks. Network mode is security-sensitive: review must probe the token and folder confinement hard.
Owner: make it run in Docker if possible. Spec section R + plan Task 31 (after Task 30, before 28); bead filed. Plan is now 31 tasks. Docker availability in this container: see 'which docker' at dispatch time.
Owner: wants to manage a fleet of machines. Programme project 3 is now 'A fleet of machines' (control point, status, dispatch, compare); Task 30's /api/system reports what a control point needs. Brief 30 regenerated; bead updated.
Owner: make it clear that it runs directly on a Mac; Docker optional. Task 28 README gains 'Ways to run it' table; docs/docker.md opens by saying direct install is recommended. Briefs 28, 31 regenerated.
Owner: record and show GPU, memory, disk metrics. Spec section S + plan Task 32 (after Task 13, before web tasks); bead filed. Plan is now 32 tasks.
Task 10: implemented 81903a1..7b14d2e (server 668 in 101 s). Incremental routes (≤12 steps per request, all_steps, missing); frames aligned to the final step's map. Task 9 fix round 1 dispatched.
Task 10 review: Needs fixes (damaged step must be skipped, not fail request). Fix round 1 dispatched, limited to inspect/timeline.py + tests. Ruling: if the final step is unreadable the map aligns to the latest readable step. Deferred minors: private import service._check_layer_and_head; sweep could peek the adapter cache; confirm no open-model kind lists ability timeline (50k-row SVD).
Task 10 fix round 1: 15119c9 + 03a5e79; scoped re-review dispatched.
Task 10 fix round 2: e30bea4 (narrowed except); re-review dispatched.
Task 10: COMPLETE (7b14d2e..e30bea4), re-review clean. Deferred minors: two fallback error wordings (removed candidate called 'could be read'; 'last 1 steps'); is_file vs exists; read_checkpoint (loop.py:359-374) wraps MemoryError/PermissionError as checkpoint_unreadable — narrow in final review; _reference raises when a fallback candidate is gone instead of trying the next.
Task 9 fix round 1: 9c35f68 (server 694 in 112 s). Re-review dispatched. Concerns: no dataset/tokeniser delete so cache invalidation is header-only; POST /api/runs still waits on first BPE encode; encodes not cancelled at shutdown; inode+mtime identity. Task 11 dispatched from HEAD.
Task 9 re-review: clean. Small follow-up dispatched (empty BPE split ValueError -> 500; parent text held; test lock; two-waiter test), limited to datasets/encoded.py + test. Deferred minors: transient memory copies reading ids; _publishers keeps every app's bus; no neurons.progress during 'preparing' (screen must poll status or listen to encoding.progress) — note for Task 20; worker prepare_inputs passes no should_stop; _failures never pruned.
Task 9: COMPLETE (81903a1, 9c35f68, 031014d). Follow-up 031014d not separately re-reviewed (small, tested) — include in final review.
Task 11: implemented 735c643 (server 771 in 124 s). Review dispatched; Task 12 dispatched. Notes for Task 21 (web): DatasetInfo gains sources/stats/status/error; datasets can be building/failed; get_dataset 409 dataset_not_ready; POST /api/uploads; dataset.progress/ready/failed events. Concerns: sources.py 956 lines; 49 MB upload builds in-request 3.3 s holding the GIL; DNS not under 30 s limit; pypdf 7.2.0 three days old.
Plan: Task 33 (Hugging Face Hub datasets) added, after Task 13 before Task 32. Order now: 12, 13, 33, 32, 14-21 (21 gains a 'From Hugging Face' tab), 29, 22-27, 30, 31, 28. 33 tasks.
Plan: Tasks 34 (downloads and tasks, large datasets) and 35 (storage locations/NAS, speed test, where the time goes) added. 35 tasks. Order: 12, 13, 33, 34, 32, 14-21, 29, 22-27, 35 (after 26), 30, 31, 28. global-constraints.md unchanged (size cap wording: check before dispatching 34).
Task 11 review: Needs fixes (deadline beaten by header/chunk drip; PDF/large builds on the GIL unbounded; failed datasets cannot be removed). Fix round 1 dispatched. Rulings: in-request build only when no PDF and ≤5 MB, else background + child process with 120 s wall clock and ~2 GB address-space limit; fetch deadline = 30 s to first body byte + 50 kB/s floor over 20 s + 10 min ceiling; DELETE for ready datasets only when no tokeniser or run refers to them. Task 21 note: web pickers must filter datasets on status=ready.
Task 12: implemented 60789de (API off by default behind a settings switch; 811 pass, 2 failures from Task 11's uncommitted work). Review dispatched. Task 13 (calibration) held until Task 11's fix is in, so timings are not disturbed.
Task 12 review: Approved. Small follow-up dispatched (length/clamp tests, framing, bearer, temperature 0, wording, reply_pieces drift, mkstemp). Deferred: non-streamed completion up to 500 tokens can exceed the 3 s rule (the API's shape requires it — Ruling: accepted for /v1 non-streaming); no body size limit on /v1 (loopback); off-message names /settings page that Task 25 builds; not tested against the real openai package or Ollama clients.
Task 12: COMPLETE (60789de, 0762389). Follow-up not separately re-reviewed (tests + wording) — include in final review. Note: settings.json now 0600.
Task 11 fix round 1: 0d70384, 1c7736a, 354995e, ebd847b (+ staging-folder fix). Re-review dispatched.
Task 11 re-review: clean. Small follow-up dispatched (cancel/retry status window, LookupError codec, TLS-handshake stop, 64:ff9b:1::/48, JSON content type, RLIMIT_CPU, symlink delete test, looser timing margins). Deferred minors: delete TOCTOU against run/tokeniser creation (fails cleanly, not refused); _RESERVED_NAME misses 'CON .txt' forms; hung getaddrinfo leaks one daemon thread until the resolver gives up; macOS RLIMIT_AS unverified. Task 33 to be dispatched after the follow-up commits.
Task 11: COMPLETE (735c643..5bd0598). Follow-up not separately re-reviewed — include in final review. Suite now 865 in 140 s (budget 180 s) — watch; some rise is concurrent load. Task 33 dispatched from 5bd0598.
Task 33: implemented 1b9cc3c (server 900 in 135 s; pyarrow>=18, 166 MB, child-only import). Review dispatched. Notes: Parquet files >50 MB refused until Task 34 (swap fetch_file); Task 21 must check detail before submitting a hub source (wrong column/gated/script-only surface as failed builds). Task 32 held until Task 13 finishes (it edits the training loop the calibration is running).
Task 13: implemented fd1b4a6 (5 kept, 10 reworded, 0 dropped; slow tests 16 in 450 s). Review dispatched. Concern: grad_clip field text in gpt_kind.py contradicted by measurements (clipping acts on 74% of steps). Task 32 dispatched from HEAD.
Task 33 review: Needs fixes (viewer failures all reported as 'not converted'; live viewer answers 503 for unknown config). Fix round 1 dispatched. Ruling: no pre-check in POST /api/datasets; Task 21 enables 'Make dataset' only from a fresh detail response (column text, split fetchable, not gated). pyarrow accepted. Unverified: RLIMIT_AS not applied on macOS (metadata guard added instead).
Task 13 review: Needs fixes (wrong/incomplete 'why' for no_residual, no_position, no_warmup, BPE; tiny_context changes two variables; BPE best per-character result omitted; grad_clip field text). Measurements reproduce exactly. Fix round 1 dispatched.
Task 33 fix round 1: 3e68b78, a1ca8ab (server 960 in 143 s). Re-review dispatched. Task 21 note: hub search returns {results, filtered}. implementer-rules: private --basetemp added.
Task 33 re-review: findings remain (provenance request can fail the build). Fix round 2 dispatched (fetch by /resolve/<sha>/, fallback to branch; Retry-After cap; flatten guard; default config resolved once).
Task 33 fix round 2: 1027dc3; re-review dispatched.
Task 33: COMPLETE (1b9cc3c..1027dc3), re-review clean. Deferred minors: parquet_revision recorded even when a listed URL was not rewritten to the sha (non-%2F forms); zero-padded Retry-After; conversion rebuilt between commit lookup and listing fails the fetch (narrow). Task 34 waits for Task 32 (both touch app.py, web navigation, types.ts).
Task 13 fix round 1: 2d28398 (tiny_context recalibrated with equal tokens: 1.86 vs 1.89, reworded to 'very little'; BPE per-character best added). Re-review dispatched.
Plan: Task 36 (more formats, site crawl, Outpost library, private datasets) added, after 34. 36 tasks. Order: 32 (building), 34, 36, 14-21, 29, 22-27, 35, 30, 31, 28.
Plan: Task 37 (data pipeline: Parquet records, manifest/fingerprint, cleaning steps, token shards, loader) added. 37 tasks. Order: 32 (building), 37, 34, 36, 14-21, 29, 22-27, 35, 30, 31, 28.
Task 32: implemented 8d72fe7 (server 976 in 136 s; web 338). Review dispatched. Deferred to Tasks 15/25: Compare runs hardware columns + speed chart, SeeElsewhere. Ruling pending review: low-disk stop makes the queue wait. Charts use existing LineChart (no Plot installed). Unverified: mps/cuda probes on real hardware. Task 37 dispatched.
Task 13 re-review: clean; wording follow-up dispatched (9 minors + block_size field). Task 32 review dispatched. Task 37 dispatched from de3c220.
Task 13: COMPLETE (fd1b4a6, 2d28398, 94f9f2c). Wording follow-up not separately re-reviewed — include in final review. Not measured: tiny_context 'longer window goes largely unused' (marked).
Task 32 review: Needs fixes (live duration wrong on carried-on runs; low-disk stop asks for a save that cannot fit). Ruling: warn below three checkpoints, stop below two; only ENOSPC/EDQUOT save failures count as disk_low. Fix round 1 dispatched. Carry to Tasks 15/25: Compare-runs hardware columns, speed chart, SeeElsewhere (TensorBoard, W&B). Owner hardware check (lab-xk9): mps memory calls from sampler thread, cuda uuid format, nvidia-smi --id acceptance, MIG, nvidia-smi >1 s without persistence mode.
Task 32 fix round 1: c39f95c (server 981 in 141 s clean worktree; web 341; e2e 3). Re-review dispatched. Note: ~50% processor is the lab giving torch half the hardware threads (MODELLAB_THREADS), not physical cores.
Task 32 re-review: findings remain (torch.save on a full disk raises RuntimeError with no errno, so ENOSPC classification never fires; .tmp left; queue released). Ruling: classify in the worker by free space at the moment of failure (< one checkpoint) or OSError ENOSPC/EDQUOT; always remove partial .tmp on error; loop.py untouched. Fix round 2 dispatched.
Task 32 fix round 2: 58291ca (server 986 in 222 s under load — re-time when quiet; web 341). Re-review dispatched.
Task 32: COMPLETE (8d72fe7, c39f95c, 58291ca), re-review clean. Deferred minors: low-disk message asserts 'ran out of space while saving' for an inferred cause (say 'failed with less than one checkpoint's worth free'); non-GPT kinds have no disk_estimate before first checkpoint; silent probe failure in _ran_out_of_disk; session None when sampler failed to start; crashed session's time never added; EDQUOT via torch.save ends failed. Suite time to re-check when quiet. Task 14 (web: Train) dispatched while Task 37 builds.
Task 37: implemented 89af1f8, 9e5dc49, 89a150f (server 1033 in 150 s; slow 15 in 542 s; batches bit-for-bit). Review dispatched. Notes: no 'sampling' field on the Train form (epochs via API only) — add in Task 14/21 follow-up; hub split still one document; web Pipeline tab + explain topics in Task 21; no cleaning step on by default.
Task 37 review: Needs fixes (epochs explained wrongly; interrupted conversion strands a dataset). Rulings: 'epochs' = non-overlapping block_size sequences, shuffled, random offset per pass (what pretraining calls an epoch), default stays random; 'sampling' field added to gpt_kind FIELDS; fingerprint defined over content (text hashes), not file bytes; conversions >5 MB in background. Fix round 1 dispatched. Run export card: does not exist yet — belongs to an export task (Task 27/36 note). Task 14/21: sampling field arrives in the kind's fields (rendered generically).
Task 14: implemented 431b7f0 (web 360). Review dispatched; Task 15 dispatched. Notes: 'removes' is a boolean on the server (switch on = part removed); header scrolls sideways at 390 px (pre-existing) — fix in Task 15; disk sizes rounded to whole MB.
Task 14 review: Needs fixes (tokeniser experiment inverted by default tokeniser order; explain text restates an effect not found). Fix round 1 dispatched (train/ + explain.ts only; Task 15 owns runs/, header, formatter, types.ts).
Task 14 fix round 1: 5c217be (web 367 in clean worktree). Re-review dispatched. Nits left for Task 15: doubled blank line Runs.test.tsx:173; removed(run) twice in RunList.tsx.
Task 14: COMPLETE (431b7f0, 5c217be), re-review clean. Deferred minors: aria-busy on the section holding the status region may suppress 'Updating…'; Experiments intro 'Both train on the dataset and tokeniser chosen here' wrong for the tokeniser entry; help line 'a character one is chosen first' shown when none exists; stale answer unmarked during debounce; formatMeasure fallback 3 decimals; server non-switch fields carry no group so 'sampling' lands in 'Other settings' (check in Task 37 re-review).
Task 37 fix round 1: 15397b9 (move), 693b9a5 (server 1046 in 160 s; slow 15 in 440 s). Re-review dispatched. Task 21: estimate's new 'data' field; sampling field.
Task 15: implemented 319e0e4, a4b1d54, 6780ee6 (web 424). Review dispatched; Task 16 dispatched. Server gaps: no per-character loss per run (compare only warns when tokenisers differ); hardware rows lack tokens/s so no speed chart in Compare. Phone layout: header not sticky below 48rem.
Task 15 review: Needs fixes (lists capped at 28rem everywhere; scroll regions not keyboard reachable; runs list unreadable at 390 px; delete confirmation focus). Fix round 1 dispatched.
Task 37 re-review: findings remain (sampling field lacks group='Training'; TokenSource.close() empties a source shared by concurrent waiters). Fix round 2 dispatched. Thread (not child) for background conversion accepted: measured ~1/3 GIL hold.
Task 37 fix round 2: 3f20cf2 (server 1052 in 156 s). Re-review dispatched.
Task 37: COMPLETE (89af1f8..3f20cf2), re-review clean. Deferred minors: raw FileNotFoundError if a dataset is deleted between encode end and waiter open; stored_steps silently drops malformed cleaning entries; data written by unreleased 89af1f8 re-encodes once. Task 34 dispatched SERVER-ONLY (web Downloads page to follow when web agents are quiet).
Task 15 fix round 1: 7977d4c, ddf6e7d (web 437 at 7977d4c). Re-review dispatched.
Task 15: COMPLETE (319e0e4..ddf6e7d), re-review clean. Deferred minors: brokenMeasureOf gives ∞ for largest_rise/early_rise where calibration gives 0.0 on a step-1 blow-up; paused run told 'is training'; focus lost crossing the 48rem breakpoint; estimate epochs line double colon; TableScroll import order; focus after whole-run delete lands on body; many region landmarks. Server gaps: per-character loss per run; tokens/s in hardware rows for a Compare speed chart.
Task 16: implemented c93a1be, c4c719a, 7ee118a, 8b38270 (web 468). Review dispatched; Task 17 dispatched. Notes: main chunk 502.8 kB (explain.ts) — lazy-load explain content in a later task; trace has no output size for non-chosen heads; walkthrough presence from abilities not explore_panels.
Task 16 review: Needs fixes (zoom state reset by Play again and every layout change; width scales misdescribed; focus lost at walk ends; untied weights not in left-out list; silent absence). Fix round 1 dispatched. Server note: kind's explore_panels omits 'walkthrough' (web reads abilities) — decide in final review. Touch pan unverified on a real phone.
Task 16 fix round 1: 20a95d2, 304d01f (web 474 in clean worktree). Re-review dispatched. Task 17 must keep the four walk* text edits made in its uncommitted explain/explore.ts.
Task 16: COMPLETE (c93a1be..304d01f), re-review clean. Deferred minors (teaching accuracy — fix in final wave): dashed-lines key gives a false reason for the MLP read and replaced stream (dashed by design, not missing data); 'thickest at 100%' ambiguous; WidthKey mentions position/MLP lines on models without them; 'indirect hints of order' wording when the mask is also off; 'no panels' note above a working walkthrough (hypothetical); 390 px flow view tiny until zoomed; real-phone touch unverified.
Task 17: implemented 32b7eda (lazy explain: main chunk 502.8→444.2 kB), b9689d2, b4d1665 (web 512). Review dispatched; Task 18 dispatched. Server note: one-step arithmetic.expression strings at 4 figures cannot be reproduced at shown precision (web builds sums from numeric fields).
Task 17 review: Needs fixes (backward stage's clipping sum not reproducible from shown figures; 'the very step the run took' unconditional with dropout/GPU). Maths verified against PyTorch AdamW. Fix round 1 dispatched.
Task 17 fix round 1: 2a84317 (move), 221bae3 (web 524 in clean worktree). Re-review dispatched.
Task 17 re-review: finding 2 partly open (device check relies on hardware_summary: null while training, last session only; config.device unused). Fix round 2 dispatched.
Task 17: COMPLETE (32b7eda..ccc98a4). Round 2 (ccc98a4, conservative hedging) not separately re-reviewed — include in final review. Server gap: per-session device not recorded on a run, so default 'auto' runs always get the hedged sentence even on a CPU-only machine.
Task 18: implemented ee4b086, 7aa1ee4, c2c12ab (web 554). Review dispatched; Task 19 dispatched. Server gaps: attribution takes no ablation; odds.baseline only top 20; generate done event does not echo ablations.
Task 18 review: Needs fixes (mean-mode banner claims an attention bias switched off that the server leaves unchanged). Arithmetic/semantics verified against server. Fix round 1 dispatched.
Task 18 fix round 1: c3ee3ad (web 565 in clean worktree). Re-review dispatched.
Task 18: COMPLETE (ee4b086..c3ee3ad), re-review clean. Deferred minors: empty off= entry gets a note; capital 'Layer' mid-sentence with several unchanged biases; over-limit grid shows 204 'off' while nothing is sent. Server gaps: attribution without ablation; odds.baseline top 20 only; done event lacks ablation echo.
Task 34 (server): implemented 127920a..fe24e3a (1109 pass, 1 fail = glossary terms from web explain text; 179 s). Review dispatched. Ruling: suite budget raised to 240 s (scope doubled; ticket filed to try xdist). Glossary gap (7 terms) sent to the Task 19 agent. Web Downloads page: to dispatch. Notes: fetcher allows http as well as https (never https→http); Hub confirmation is 'up to' the split's total.
Task 34 (server) review: Needs fixes (record paths trusted → delete/read outside data folder; worker overwrites pause/cancel, cancelled download reconnects after restart; Hub >50 MB without confirmation; cap and disk not guarded across the build). Rulings: reserve = max(1 GB, three checkpoints of the active/queued run); http stays allowed (never https→http), documented. Fix round 1 dispatched.
Task 19: implemented b4f964b, aa76e39 (web 582; glossary +17 terms, test_docs green). Review dispatched; Task 20 dispatched. Server gaps ticketed: stop a neuron build; validation text route; per-layer neuron listing; SIGTERM ignored with open /api/events.
Task 19 review: Needs fixes (memorisation text over-claims; prompt sent as text not ids). Fix round 1 dispatched. Server gap to decide in final wave: a validation-sample route so the fair comparison is possible.
Task 34 (server) fix round 1: b455671 (move), 9dc4027, 78cc6b8, c668f66 (server 1131 in 167 s). Re-review dispatched.
Task 34 (server) re-review: findings remain (.part symlink allows write outside data folder; 'unknown' download ignores limit when length stated; Hub splits over the cap refused outright; retry double-counts own downloads). Fix round 2 dispatched.
Task 19 fix round 1: 8dcec92 (web 592 in clean worktree). Re-review dispatched. Server gap: ArchInfo has no MLP width.
Task 19: COMPLETE (b4f964b, aa76e39, 8dcec92), re-review clean. Deferred minors: scmp (second checkpoint) kept across checkpoint/run changes without checking — can compare a step with itself or with another run's step silently (fix in final wave); placeholder result can show a mismatched legend/sign while a new comparison loads; import order. Server gaps: validation-sample route; stop a neuron build; per-layer neuron listing; MLP width in ArchInfo.
Task 20: implemented 85ff793, 6a6b4e7 (web 609). Review dispatched; Task 29 dispatched (Task 21 waits for Task 34 server). Stray Task 17 test servers killed; clean-up rule added. Server gaps: no excerpt for timeline.align; no stable field anchor on the Train form.
Task 34 (server) fix round 2: 4ec479d, 6e42fe0 (server 1143 in 174 s). Re-review dispatched. Note: hashing-vs-training timing test failed once under load.
Task 20 review: Needs fixes (step keys dead inside <main tabindex=-1>; fit taught as pure alignment though it also measures size; loader churns for training runs >60 steps). Fix round 1 dispatched. Final-review check: other screens' key handlers against <main tabIndex=-1> (Walkthrough/OneStep use panel-scoped handlers).
Task 34 (server) re-review 2: findings remain (reason file written through a link; _problem misses 'order' → scheduler thread dies). Fix round 3 dispatched with a class-closing rule: one no-follow helper module for every file operation under downloads, enforced by a grep test. Windows protections documented as limited.
Task 20 fix round 1: c01a656 (web 624 in clean worktree). Re-review dispatched.
Task 20: COMPLETE (85ff793..c01a656), re-review clean. Deferred minors (final wave): ', the last' stale after 'Read the new steps'; map reference failure on the first request blamed on removed step files; new-steps note wording on runs under 60 steps; [data-own-arrows] protects only the element itself in Scrubber; views can diverge permanently after changing head/token on a run past 60 steps (lists pinned per view) — worth fixing; server vocab_map docstring still says fit is alignment only; stale 'missing' entries after adopting.
Task 34 (server) fix round 3: b73fa81, 35bb943 (server 1162 in 178 s). Re-review dispatched. Ruling: threat model = a damaged/prepared data folder, not a local process racing the lab; the build child reading a finished download by path after a last check is accepted.
Task 29: implemented 896df1b, 4f08b13 (web 643; server 1151 pass, 1 fail = downloads timing test under load — second sighting, must be made robust in Task 34's next round). Review dispatched; Task 22 dispatched.
Task 29 review: Needs fixes (bar counts the last written token as read — off by one; guide says the lab drops 'turns' when it drops tokens; BPE system-line encoding equality untested). Fix round 1 dispatched.
Task 34 (server) re-review 3: all findings addressed; class closed under the threat model. Final availability follow-up dispatched (FIFO hang; linked downloads folder blocks start-up — regression; wrong-form url breaks list; guard test hardening; flaky timing test). Not to be re-reviewed alone — include in final review. Web Downloads page + Task 21 to dispatch once it lands.
Task 29 fix round 1: ee511b3, bf30367 (web 647). Re-review dispatched.
Task 29: COMPLETE (896df1b..bf30367), re-review clean. Deferred minors (teaching accuracy — final wave): 'a finished reply's last token is never read at all' / 'none, ever' overreach (it is read on the next turn); 'limit: 64 unread' labels run together; first dropped label clipped on wide screens; generatedMarks negative start when the cut reaches into the reply.
Task 34 (server): COMPLETE (127920a..2accb9e; server 1172 in 182 s). Last follow-up 2accb9e not re-reviewed alone — final review. API additions: every download view has 'damaged'; any downloads route may answer 503 downloads_unavailable. Dispatched: Task 34 web (Downloads and tasks page) and Task 36 server (more things to train on). Task 21 after 36.
PAUSED 2026-11-29: weekly usage limit reached (resets 5 Dec 04:00 UTC). Task 22 server committed 9a61da3 (unreviewed); Task 22 web half-written → WIP commit; Task 34 web and Task 36 server just started, nothing committed. Notes copied to docs/superpowers/handoff/2026-11-29-deeper-look/ with HANDOFF.md.

Task 22: implemented, UNREVIEWED — server 9a61da3, initial web 14eb0b2, completed web and report 0147162.
Task 34, web half: implemented, UNREVIEWED — 1979f2a (Downloads and tasks page and web report).
Task 23: implemented, UNREVIEWED — 6cf3c7e (eight runnable examples, NumPy guide, tests and report).
Task 24: implemented, UNREVIEWED — 69a0982 (twelve exercises, reference adapters, assembled training script, guide and report).
Task 25: implemented, UNREVIEWED — 4f2b3aa (Map, Settings, Resources, guides, tests and report).
Task 26: implemented, UNREVIEWED — 2c4670d (storage usage, archive and restore, restart recovery, tests and report).

Repository tooling: dc65228 (pinned skills, licences and upstream versions).
Server suite timing: f3da4c0, lab-hny.41 closed. Three quiet baselines of 255–263 seconds; 1,323 selected tests pass in 149.502 seconds wall after fixture reuse and two workers.
Task 25: reviewed by Codex, second pass — 4f2b3aa, 767f117 (Map, Settings, stack guide and resource checks).
Task 34, web half: reviewed by Codex, second pass — 1979f2a, c03167e.
Task 22: reviewed by Codex, second pass — 0147162, e92247d.
Task 23: reviewed by Codex, second pass — 6cf3c7e, acb889c.
Task 24: reviewed by Codex, second pass — 69a0982, 9283cdf.
Task 26: reviewed by Codex, second pass — 2c4670d, 9ec9d05. Steps 0–2 closed. A separate whole-branch review is still due after Task 28.

Task 36: implemented and reviewed by Codex, second pass — 70762db (books, sites, local libraries and portable dataset exports). Server 1,574 in 197.34 s, web 744, Chromium 3. Task 21 supplies the source forms, private acknowledgements and dataset explorer.

Task 21: implemented and reviewed by Codex, second pass — 936111c (measured statistics, local search and transfer ceilings), “Build and inspect datasets with recorded sources, statistics and pipeline stages” (web). Server 1,589 in 192.79 s, web 813, Chromium 5.

2026-11-29 owner follow-up: beginner foundations and Settings reset implemented,
independently reviewed, web 833/typecheck/build passed and Chromium 8 passed.
See `../2026-11-29-beginner-review.md` and `reset-data-report.md`. The owner-authorised
local data reset was completed and the local server stopped. Outpost remains
read-only. Task 28 and Guides are still open. The pre-existing Mac baseline's 33
server failures are tracked in lab-hny.43; filesystem and hardware-fixture fixes
have independent review approval, while the memory regression remains under
investigation without relaxing its threshold. Following the owner's pasted
handoff, Task 22's numerical review fixes now proceed independently; no clean full
server gate or completed Task 22 is claimed.

Task 22 review fixes: lab-hny.22.1 through .22.21 plus the newly found .22.22
(full Explore vocabulary map) implemented and independently approved. Tests run
actual copied Python against complete selected route results, including identities,
order, units and signs. No truncated expected arrays. See amended task-22-report.md.
Mac baseline lab-hny.43: all 33 failures fixed; independent reviews of platform and
memory changes approved. Memory ceiling unchanged, six passing focused repetitions
across Python 3.13 and 3.15. Final combined gates: server 1,655 passed/four existing
skips in 119.96 seconds, running alone; web 839 passed, typecheck/build passed;
Chromium eight passed in 20.1 seconds. Local lab and temporary servers stopped.
Beginner page guidance and reset acceptance checks are complete. The learning path
foundation is present, but Task 28's eight-outcome audit and all-document Guides
remain open. Next: Task 35, then 27, 30, 31 and 28, followed by whole-branch review.

Saved on the requested branch: 7f6606f (Mac filesystem/memory fixes), 3138ea6
(case-insensitive helper names), 2643b0f (Task 22 calculation fixes), 1ff7472
(guarded reset service), 9a1de32 (beginner guidance, visual lessons, simpler Chat
and Settings reset). Task 22 and its 22 review findings, beginner subtickets
lab-hny.28.1–.5 and Mac baseline lab-hny.43 are closed with the evidence above.
Task 35 is lab-hny.36 and is now in progress; its preparation notes preserve the
placement, security and reset integration requirements.

Owner direction reaffirmed after push 8004061: learning by doing is the first
priority, assuming no knowledge of LLMs/models. Explain each action, show its
process/results visually, offer an experiment and teach interpretation. Complete
Deeper look first, then other actionable tickets with clear requirements; defer
items needing owner decisions until the end. Future aims include training,
fine-tuning, evaluation, embedding models and an adapted Llama for Outpost, while
Outpost itself remains read-only. Do not present those later projects as built.
Use models/effort appropriate to each bounded agent assignment. A final hands-on
teaching audit is now a child of Task 28 rather than reopening the completed
first-pass purpose/provenance tickets.

Owner steering: tokens shown as letters caused confusion. Explain character and
byte-pair tokenisers using actual encoded text and make the practical byte-pair
path prominent. The lab is to use real models, real weights and real measurements,
with a clear path to doing the work outside the app using standard tools. More
data alone must not be represented as sufficient: explain capacity, compute,
quality and evaluation. In Task 28 replace the introductory toy-neuron presentation
with an actual model calculation and an honest empty state; the earlier ruling
allowing a separate toy illustration is superseded for this presentation. Retain
conceptual diagrams, but do not substitute invented numbers for model evidence.
New Task 28 children cover tokenisation choices and outside-the-lab workflows.

Task 35 first implementation passed focused checks and four real Chromium journeys,
but two fresh reviews found 14 important and four minor gaps. Recorded as
lab-hny.36.1–.18 in task-35-review-findings.md. Fix round 1 is in progress across
storage/recovery, data/download integrity and timing/UI owners. Numeric phase
arithmetic and controlled-pair settings passed review; no complete Task 35 or clean
full gate is claimed. Both reviewers are retained for narrow re-review. The tests
used real CPU training and two folders on this Mac's disk, not an actual NAS.

Task 35 fix round 1/5: timing and data/storage UI reviews approved, including a
follow-up that replaces stale active-run completion totals with the latest timed
step. The server review accepted the other fixes but found three remaining
recovery cases in the amended code, tracked as lab-hny.36.19–.21: a first
read-only token placement leaving an empty receipt folder; an offline local
download payload drive blocking a healthy external destination; and durable
local provisioning intention before external writes. Original implementers are
handling these in round 2. No full Task 35 completion claimed.

Task 35 fix round 2/5: all three remaining recovery findings accepted by the
independent server reviewer. The restart case also verifies that a replacement
folder is refused and the original drive can reconnect; reset retains external
bytes. No open Task 35 review findings. Final corrected-tree gate running.

Final Task 35 server gate: 1,740 passed/four skips in 120.60 seconds. Web
863/typecheck/build passed. A browser rerun after the download fixes exposed an
intermittent speed-test keyboard journey failure (11 passed, one failed): the
dark-theme case saw the local chart saved by the preceding case, and its external
request did not start. Tracked lab-hny.36.22; investigating actual request/readiness
ordering before commit. This is not recorded as a passing final browser gate.

Task 35 complete: both independent reviews approved and all 22 review/check
findings addressed. Final server 1,740 passed/four skips in 120.60 seconds; web
863/typecheck/build passed; final Chromium 12 passed in 33.9 seconds. The
measurement test synchronisation fix also passed six repeated journeys. Local
lab and disposable servers remain stopped. Tests used local folders, not a
physical NAS. Commit follows; next Task 27 export verification.

Task 35 saved as cdabb07 (base 8004061), with all 22 review/check children and
lab-hny.36 closed. Task 27 next; preparation notes are read-only findings, not
export verification.

Task 27 complete with the brief's no-export outcome for both tokeniser types.
Real saved step-12 checkpoints and five loadable GGUF candidates were compared
on 20 fixed prompts per candidate. Both closest mappings matched 19/20 input
sequences; all identical-ID controls matched the ordered top five. The report
and 100-row manifest preserve every result, including the rejected metadata
attempt. No export route, button or Modelfile is offered. A runnable Python
guide opens actual saved lab weights. Independent review approved; two minor
guide findings fixed. Default server 1,740 passed/four skipped in 126.74 s; web
863/typecheck/build passed; optional runtime five passed/five strict expected
parity failures. Documentation 21 passed after wording/fail-fast corrections.
Task 30 network mode is next.

Task 27 saved as 7d0374d (base 758d0b4), with lab-hny.27 and its two
guide-review children closed. Task 30 implementer is prepared; start follows
this verified commit. Docker daemon availability and remaining teaching details
are recorded in the preparation notes, without claiming those tasks built.

Task 28 preparation: the owner's detailed learning/real-model instructions are
expanded in specs/2026-11-30-task-28-learning-extension.md and the matching
plans/2026-11-30-task-28-learning-completion.md. Controller choices: keep the
existing UI, render the same reader documents with a maintained lazy Markdown
renderer, use actual checkpoint-backed neuron calculations, and verify standard
training/adapter examples in a separate optional environment. No Task 28
implementation has started; Task 30 is active and Task 31 remains next. These
are routine choices under the owner's request to proceed autonomously, not a
new owner approval or an expansion into later programme applications.

Task 30: initial independent server/security and web/docs reviews request changes. Recorded lab-hny.31.1–.11 in task-30-review-findings.md: canonical-path/open races and stable policy keys; invalid roots; keyboard focus, stale/altered folder selections, unknown network mode, usable API address; real preview assertion and harness cleanup. Minor input/docs/harness fixes accepted now under owner direction. Original implementer assigned fix round 1; no full gates or completion claim yet.

Task 30: server fix round 1/5 re-review accepts .31.1–.4 but finds a new cross-store policy regression (.31.12): moving one configured store incorrectly blocks another in the same interpreter. Original implementer receives round 2. Full server gate held until that correction settles. Web fix round 1 is still in progress independently.

Task 30: server fix round 2/5 approved. .31.12 is addressed, .31.1–.4 remain addressed, no new breakage in the narrow delta. Last focused group 69 passed in 7.70 s. Web agent's 107 focused tests and production build passed; real post-fix browser check and independent web re-review pending. Full gates follow both settled parts.

Task 30: independent web fix round 1 approved .31.5–.11, no new defects. Real post-fix Chromium used the specific LAN bind and both 390 px themes, sequential keyboard navigation, Ready state and actual fixture preview, with SIGTERM completing in 144 ms. Full server gate running; web gates and normal local e2e follow. No second physical device tested.

Task 30 full gates: server 1,771 passed, 4 skipped in 128.68 s; web 874 passed in 77 files, typecheck/build passed without a chunk-size warning. Full local Playwright gate returned 11 passed and 1 failed (50.7 s): reset confirmation failed to receive focus after Preview deletion. Filed lab-hny.31.13; web fix owner investigates actual timing without weakening the assertion. No task completion/commit yet. Original network browser checks remain green, but do not substitute for the failing local journey.

Task 30: complete and independently reviewed after server fix round 2 and web fix round 2 (.31.13 focus race). Final gates: server1771 passed4skipped128.68s, web874/77files + typecheck/build no chunk warning, normal local browser12 passed36.1s with complete server shutdown. Real network browserboth390px themes checks actual ready text, origin address, keyboard/SSE;144ms SIGTERM. Closed lab-hny.31 and .31.1–.13. No second physical device/Outpost/NAS test claimed. Task31 next after commit/push.

Task 30 implementation commit: 392e267. Follow-on preparation files for Task28 and final review are controller planning only; their unchecked steps are not implementation or review claims. Task28 starts after Task31 as the owner's ordered handoff requires.

Task 31: wording ruling under the owner's latest real-measurements requirement. The brief's recommendation to run directly on a Mac stands because it permits Apple GPU use; it is not evidence that every model or tiny run is faster on MPS. The guide should distinguish this capability from measured speed and say speed depends on workload, with native CPU/MPS timing still tracked in lab-xk9.

Task 31 initial independent review confirms measured CPU build/smoke and requests three changes (.32.1–.3): unique private verified backup, Beads credential exclusion, selective missing source inputs already linked by guides. Original implementer handles fix round 1. CUDA package resolution only, not a verified CUDA image or physical GPU run. No full gates/commit until corrections reviewed.

Task 31: fix round 1/5 approved .32.1–.3 with no new breakage. The corrected CPU image is 1,040,078,234 bytes. Two documented backup runs produced unique 0600 archives under umasks 022/000 and retained the older archive. Docker context export excludes root and nested Beads keys; the web stage has the three missing linked source files. Focused checks: 67 passed in 4.75 seconds. Full server gate now running alone with isolated PyYAML 6.0.4 through PYTHONPATH and UV_NO_SYNC=1 to preserve the existing Python 3.15.2 environment. Web gates follow.

Task 31: complete and independently reviewed. Full server gate: 1,786 passed, 4 skipped in 128.51 seconds with isolated YAML test dependency; web: 874 passed in 77 files, typecheck/build clean without chunk-size warning. Actual Docker CPU image, Chromium Tiny run, saved state across replacement, private backup and open-stream shutdown verified. Closed lab-hny.32 and .32.1–.3. CUDA image, NVIDIA hardware and native Linux networking explicitly unverified. Task 28 begins after commit/push.

Task 31 implementation commit: 78e73ff. Task 28 now starts from the approved original brief and the 30 November learning-completion refinement. Within that task, independent Guides, real-checkpoint arithmetic and standard-tools example work have separate file ownership and reviews; final teaching integration, all deferred findings and full end-to-end gates follow.

Task 28 checkpoint backend: independent numerical review approved the actual GPT calculation and its full forward oracle, then found .28.17 (cold-cache inference tensors prevented later public autograd). Original implementer reproduced and fixed it with no_grad; 18 focused tests pass in 4.49 seconds. Scoped re-review approved, no new breakage. UI/snippet work resumed. This is backend approval only, not completion of Part B or Task 28.

Task 28 current-code audit: recorded .28.9–.16 and .28.18–.19 in task-28-audit-findings.md, alongside existing lab-hny.42. These cover old Chat/Surprise/Flow/Timeline wording and selection issues, calibration agreement, One step state/RNG, checkpoint/storage error truthfulness, chart interpretation, Train/kind states and source provenance. Root checked current code before filing; runtime regressions are to be written before corrections. Final-review-checklist.md now includes the previously omitted Task10/14/16/20/29/32/33 deferred entries.

Task 28 Guides licence audit: existing D3 packages are ISC and already documented in the owner's approved visual stack. New github-slugger and structured-clone packages also use ISC, while the pasted handoff narrows new required dependencies to MIT/BSD/Apache. Record this conflict in lab-hny.28.25; keep the affected licence decision open and leave the owner question until the end as requested. ELK's EPL/GPL code is not shipped after flowchart pruning and the implementer is verifying removal from installation too. Do not treat Mermaid's direct MIT declaration as covering every transitive package. DOMPurify offers Apache-2.0 as an alternative and Khroma's included licence is MIT. Other implementation/review work continues.

Task28 runtime example fix round1/5 approved .28.20–24, no new breakage; Part C reader prose resumed. Checkpoint UI round1/5 addresses .28.26–30 but introduces cached-run refresh-error selection loss (.28.31), plus history-inference wording (.28.32); original implementer receives round2. Root accepts minor wording correction now under the owner's request to finish actionable findings. PartA independent review in progress. Root glossary integration added203 entries total and removed obsolete toy-ReLU claim; independent reader review still pending. Bounded PartD briefs now cover remaining original .42 capabilities and help/teaching/e2e integration; these are not completion claims.

Task28 checkpoint UI fix round2/5 approved .28.31/.32, no new breakage; PartB arithmetic/backend and UI/snippets independently approved. Focused33 tests/typecheck green; adjacent LearningPath collection currently blocked by PartA Vite raw-file allowance, independently reproduced by Guides reviewer. PartD Explore completion (.42 remaining capabilities and .28.10) dispatched with explicit separate ownership; no whole-task completion or full gate claimed yet.

Task28 Guides initial independent review requests .28.33–35: block-level source rows with real anchored visibility, explicit Vite file allowances for isolated LearningPath tests, and API/nested-screen link handling. Original PartA implementer assigned fix round1, including optional standard-tools notices integration. Remaining runtime, controls and teaching/e2e PartD briefs are prepared but not yet dispatched; no duplicate work should be started from the old generic task list.

Task28 Guides fix round1/5: .33 source layout and .34 isolated raw-file allowance addressed; .35 partly addressed, with existing settings/chat/models GET omitted. Two concurrently added PartD GET routes also need integration. Original implementer assigned small round2 and GET-inventory drift check. PartC prose now ready for independent reader review (runtime stays approved):21 docs tests,15 Guides tests, six excerpt checks and11 strict flowcharts parsed. Root-created glossary included in reader review; refreshed screenshots/full journeys remain PartD.

Task28 Guides fix round2/5 approved .28.35, no new breakage; .33–35 now independently resolved. GET routing inventory matches50 actual network-mode OpenAPI paths with regression tests. PartA functionality approved; .28.25 licence decision remains open, owner question last. PartD runtime audit .14/.15/.19 now dispatched with explicit ownership; no full gates while independent work runs.

Task28 reader initial review filed .28.36–39: measured sample cannot imply general learning/four training documents; SSH tunnelling versus direct network API; One step supports connected named full checkpoints; large character-tokeniser scans run in background. Original author fixed round1 with21 docs/18 Guides checks; narrow re-review active. Root authorised minimal runtime RNG correction only: preserve caller RNG around GPTKind.load placeholder construction, coordinate samefile with Explore describe changes, retain solo/resume training semantics. Hardware observed-duration UI additions approved with coordinated APItypes ownership.

Task28 reader fix round1/5 approved .28.36–39, no new breakage. PartC runtime and reader material, including root glossary integration, are independently approved. PartD teaching/help/offline journey/screenshots now assigned to task28_teaching_integration with separate ownership; runtime audit and Explore capability completion remain active. Controls audit brief is prepared, not yet dispatched. Full gates remain pending all settled work.

Task28 offline journey ruling: exercise the actual Run both UI and real queue/training, with a test-only forwarded request override for few steps on an experiment that supports those overrides. This shortens workload without fake responses, fake metrics or a new product control. Record this harness limit explicitly; preserve fixed guided experiment defaults and the overfitting no-override ruling. Assert both genuinely queued behind a real blocker, stop it cleanly and follow actual resulting checkpoints/calculations.

Task28 Explore completion ready for independent review:194 focusedserver/197web passed, typecheck/privatebuild. Real390px light/dark run6ae1a7719612 used actual512character validationprefix, stopped/retried both indices and showed256 rows across32,000positions with measured rates. Additional bounded reader sharing in datasets/export_read.py included in review. Fresh review28_explore active; no fullgates/commit/closure yet. Runtime audit scoped additions now include persisted worker session ID in existing status storage to distinguish observed interrupted-session duration from prior readings after rewind.

Task28 Explore initialreview requests .28.44–46: sample nativeParquet decoding must retain limited-child isolation; Surprise must receive active Stepthrough exactIDs; history reopen must preserve the recorded sequence instead of currentprompt. Original implementer handles round1. Runtime current-code triage filed .28.40–43 for dataset-reference deletion race, encoding waiter deletion race, malformed stored cleaning and shutdown failedhandover; bounded follow-up after current runtime slice review. These remain actionable, not waived. Runs-root symlink protection already exists, and persistedfailed-run launch response is an existing documented contract.

Task28 Explore fix round1/5 approved .44–46, no new breakage. ActualBPE browser verified non-roundtripping generatedIDs and history replay; shared2-slot limitedreader tested. Controls audit .11/.12/.13/.18 now active, owns separate Walkthrough/Timeline/Train/listfocus paths. Runtime accuracy slice ready for independent xhighreview (376pass3skip broadest,125server17web final durationchanges); four lifecyclefollow-ups stillpending. Teaching browser independently found Surprise summary saying everytoken scored althoughfirstnull; teaching owner authorised narrowcopyfix and glossaryaliases, included in its upcomingreview. No arithmetic changed by that correction.

Task 28 runtime initial review approves One step's refusal/RNG paths and requests round 1 for .28.49–54: secondary disk diagnostics must not strand the worker; truncated legacy headers need a structured recovery error; managed Hub digests must match the file's actual revision; identifiable legacy session time must be retained; recovered device must belong to the interrupted session; partial duration needs useful precision. Original runtime implementer handles these before the four lifecycle follow-ups.

Task 28 teaching integration initial review confirms the guide links, token accounting and actual offline journey, then requests .28.55–61: Chat's Explore link is a continuation point, disabled clipping needs its positive-limit guard, remaining chart labels need the uniform reference, One step cannot promise a fall, Surprise's final window can align off-stride, the Chat guide must point to the current expandable control, and browser tests must assert all three steps and the actual theme. Original author handles round 1. Root visually inspected all four new screenshots; .28.48 records the separate LayerNorm spread claim, now assigned to Controls with an actual constant-input check and screenshot refresh.

Mac preflight: the unchanged server environment is Python3.15.2, arm64, PyTorch2.15.0. MPS is built but reports unavailable inside the restricted execution environment; the same read-only probe outside it reports MPS available. This is availability evidence only, not a training speed or correctness result. lab-xk9 CPU/MPS runs must use the unrestricted local test process consistently after other heavy checks settle.

Task 28 teaching fix round 1 approved .55–61, no new breakage. Controls owns the remaining resize-focus check. Runtime fix round 1 resolved five findings, and round 2 resolves the last .51 retry/checksum case with 194 affected tests passing; scoped review approved. The original runtime implementer now resumes four lifecycle follow-ups .40–43 from their dedicated brief. Controls also completes the two useful deferred teaching links (.62 alignment excerpt, .63 stable Train anchors), the over-limit requested/applied edit distinction (.64), and remaining inaccurate Train field prose (.65). These are bounded existing-workflow corrections, not later programme projects.

## Task 28 native Mac check and Controls review, 30 November

Actual stock-bash startup and real CPU/MPS Tiny training passed; see
`task-28-native-mac-report.md`. README now distinguishes this measured short
workload from a general benchmark. No Auto threshold change is inferred.
Controls initial independent review identified four important corrections,
tracked as lab-hny.28.68–71: invalid-form Auto estimates, token-position odds
identity, explicit Timeline reread after removed saves, and conditional Layers
help. Original implementer is correcting them; not yet approved.

Final-readiness audit identified remaining original deferred items for the single
whole-branch fix wave: .28.72 neuron-effect note assumes final normalisation;
.73 encoded publisher lifetime; .74 abandoned queued input preparation lacks a
cancellation callback; .75 enabled completion body has no pre-parse byte bound.
These are not waived or claimed complete. Real OpenAI SDK/Ollama client coverage
remains distinct from the actual raw HTTP/Chromium and CPU llama.cpp checks.
Native Mac evidence and refreshed LayerNorm screenshot were independently checked.

Task 28 Controls round 1/5 addressed .68–71; scoped review found .77, where a
removed checkpoint restored before reread leaves stale missing/list notices.
Original owner handles round 2. Lifecycle initial review requests .76 malformed
published reference values and inherited startup-cleanup failures .78–79.
Original runtime owner handles these together.

First full server gate attempt: 1685 passed, 4 skipped, 204 setup errors and
3 failed in 131.10 s. The setup errors and server-shutdown failure are denied
loopback socket bindings in the restricted execution environment, not runtime
regressions. Two failures are real: exercise solution/assembly call the gradient
helper with a function, but the new dropout guard assumes GPT attributes (.80).
Original runtime owner fixes the compatibility case; final gate must run with
local socket access after corrections. Evidence: private temporary gate folder
`/private/tmp/modellab-task28-gate-kzvl4e1d/server.log`. No success claimed.

Full web gate first attempt: 960 passed, 4 failed across 81 files in 10.07 s.
All four were omitted integration-test updates: Layout navigation lacked Guides,
and contextSentence tests retained superseded absolute claims about forgotten
text and future reads. Original teaching owner updates only those expectations.
Controls round 2 addressed .77; review found .81, prefix-wide cancellation can
cancel a newly selected Timeline view while reconciling only older captured
keys. Original Controls owner handles round 3 with a delayed-request regression.

Controls fix round 3/5 approved .81, no new important findings; all Controls
findings through .68–71/.77/.81 independently resolved. Fifty focused Timeline
tests and typecheck passed. Teaching full-gate test-only corrections separately
approved, 30 targeted tests; no assertions weakened. Full web gates now rerun.

Lifecycle fix round 1/5 approved .76/.78/.79/.80, no new blocking regression.
Reviewer separately identified inherited missing-required-reference case .82: a
damaged GPT config may omit a required field while provenance still names it.
This is actionable under the fail-closed intent, preserved for the single final
whole-branch wave alongside .72–75, not waived. Custom kinds genuinely omitting
lab references remain supported. Full web gate passed 965/81 files, typecheck
and warning-free build; unrestricted local full server gate is in progress.

Full server gate passed: 1899 tests, 4 platform-specific skips, 133.84 s
(135.15 s command wall time), below 240 s, alone with private temporary data
and permitted loopback fixtures. Main Python3.15.2 retained. Log in
`/private/tmp/modellab-task28-server-final-bzfb520b/server.log`. Required browser
suite now runs twice, each against its own disposable lab.

Task 28 pre-final-wave gates all pass: server 1899/4 skipped; web 965 plus
typecheck and warning-free build; complete browser suite 13/13 twice, 44.7 s and
44.4 s. Logs in `/private/tmp/modellab-task28-e2e-oyaphl5i/`. Local test servers
closed normally. Save a reviewable checkpoint on the authorised branch, then
whole-branch review and one combined fix wave. .25 licence decision and explicit
.72–75/.82 findings remain open; no whole-programme completion claim.

Checkpoint 9a0c04d pushed to the authorised branch; merge base
f81eca0c830117baf2d169dd4688f445a8f5f110. Whole-branch review dispatched with
8.7 MB package covering 190 commits and the complete deferred checklist.
While that read-only review runs, controller verified the actual OpenAI Python
SDK3.60.0 against a real private six-step model: listing/retrieval, text and
streamed completions, text parts, usage parity and typed errors all pass.
`task-28-client-verification-report.md` records scope; no project dependency or
Outpost change. Earlier SDK-unverified notes are superseded by this narrow
check, not by a claim of full OpenAI/Ollama compatibility.

Whole-branch review of 9a0c04d returned no Critical finding and the complete
actionable list in final-review-findings.md: seven Important findings and four
minor groups. New Beads .83–89 supplement .72–75/.82. All enter ONE combined
fix wave, then ONE scoped rereview. Owner licence decision remains last.

Read-only availability check using the owner's supplied SSH access succeeded:
the live host reports Linux but has no `nvidia-smi` command. No Outpost files, settings or services were changed. This does not prove absence of physical
NVIDIA hardware; it means the supplied host currently offers no NVIDIA query
tool for the planned UUID/MIG/latency checks. CUDA remains unverified.

Final wave first complete gate: server1921 passed/4skip in131.02s; full web
967 passed/2failed in9.50s. Both failures are lazy App route loading of the
known glossary raw module (Denied ID), despite the earlier exact-file allowlist.
Filed .90 and returned to the same final-wave agent before the single scoped
rereview; preserve assertions and tight filesystem boundaries. The owner
licence question is now pending asynchronously; no response inferred.
Mac-specific lab-xk9 is closed with measured/independently checked evidence;
remaining NVIDIA-only checks are explicitly split into lab-mn5.

Ruling: use a 1 MiB JSON body bound on both completion routes — the lab must
bound memory and tokenisation before truncating to the context window — a
legitimate larger history receives an explained 413 and must be shortened.
Ruling: retain compact neuron rows and widen retained rows when necessary,
reporting mixed precision and invalidating v2 indexes — preserve finite large
activations without silent clipping — widened rows take twice the storage and
old indexes require rebuilding from their checkpoint and training data.
Ruling: disable only Vitest filesystem module caching for the pinned loader
pair — deterministic cache-eviction reproduction loses raw-import query-ID
metadata; real route assertions and file-serving limits remain — each test run
transforms modules afresh (969 tests still complete in about 10 seconds).

Gate correction .90 reproduced 14 pass/2 fail with cached importers and only
the glossary raw transform evicted; same condition then 16 passed. Full web suite: 969 passed,
source route tests unchanged. Final controller gates now run on the stable tree.
The actual SDK check was repeated after the API bound: normal flows still pass
and an actual oversized SDK request returns 413 request_too_large.

Final stable-tree gates all pass: server1921/4 platform skips in129.67s
(131.22s command), web969/81 files in9.78s, typecheck0.72s and clean build1.22s,
browser13/13 twice in44.6s and44.2s (commands45.13s/44.70s). Evidence:
`/private/tmp/modellab-final-verified-v4jz9l44/`. Server ran alone with private
data; browser servers closed normally. Actual SDK recheck also passed normal
flows and the real413 response. Save the wave, then its one scoped rereview.

Scoped review of 973a2d9 confirms all eleven original groups and .90 addressed,
but identifies new Important .91: neuron failure identity reads under its lock
invert reset's storage-transfer/neuron lock order. The reviewer independently
confirmed both paths. This is a real load-bearing regression, not a waived nit.
Ruling: make one bounded correction with the same final-wave implementer and
independently recheck it, despite the skill's one-rereview cap — the newer
owner-pasted handoff explicitly requires resolving actionable findings and a
clean review before declaring completion; leaving a known reset deadlock would
violate that instruction — costs an extra scoped review and verification run,
without expanding feature scope. Owner library decision remains pending.

Correction .91: the original implementer moved checkpoint identity reads outside
the neuron lock and guards updates against a replaced job/error. Both bounded
regressions fail against archived 973a2d9 (9.70s) and release their fixtures;
the corrected neuron/reset/task-board suites pass 82 tests in19.98s. The real
reset route returns409 reset_busy and reporting finishes; an older status read
cannot remove a later retry failure. Full final-tree gates are running.

Correction .91 full pre-commit gates: server1,923 passed, four platform skips,
130.87s (132.09s command); web969 passed, typecheck and warning-free production
build pass. Evidence /private/tmp/modellab-final-91-qkale66z/. Browser journeys
are repeating twice; results and the independent scoped verdict follow.

Independent scoped review APPROVED 71e82b7: .91 addressed, no new blocking
issue. Reviewer independently confirmed all four storage metadata reads happen
with the neuron lock released and the worker error remains visible. All eleven
original findings plus .90 and .91 are resolved. Closed 84 reviewed Task 28
children, then .91, Learning path, bundled server gaps and deferred-finding
triage. Only .25 and affected Guides/Task28/project parents remain open within
Deeper look. The asynchronous owner licence question is still unanswered.

Final runtime browser gates: all13 passed twice (commands45.02s and45.20s),
including real learning, Guides, reset, storage and both themes. Both temporary
servers exited. Evidence /private/tmp/modellab-final-91-qkale66z/. The final
handoff-only changes now receive the required fresh server/web gates before
commit; no runtime or browser code changed after these approved checks.

Final handoff-commit gates pass: 1,923 server tests, four platform skips,
131.42s (132.65s command); 969 web tests in9.70s (10.11s command), typecheck
0.71s and warning-free build1.17s. Server ran alone with private data. Logs:
/private/tmp/modellab-handoff-gates-v4bdjyw5/. Browser gates on the unchanged
reviewed runtime passed13/13 twice in44.5s and44.7s, with clean shutdown.
No listener remains on8321. All verification processes have finished. Only
the pre-existing untracked Outpost connection design remains outside the
explicit handoff commit. No Outpost changes, PR or merge.
