# Recorded implementation rulings

These are the ledger’s explicit rulings in their original order, including
those made before this resumed session. They preserve the original rationale
and stated cost. Later verified corrections in the ledger can supersede them;
this record is not a claim that an old limitation still exists.

1. Ledger line 11: | 2→3 | DELETE refuses "active or queued" but the queue arrives in Task 3 | Ruling: Task 2 refuses the active run; Task 3 extends the refusal to queued runs — plan order — none |

2. Ledger line 28: Ruling: as in project 1, the review of task N runs while task N+1 is implemented; fixes for N are applied by resuming N's implementer once N+1 has committed, and concurrent fixers touch disjoint directories with explicit-path commits — saves hours — a fix may touch code N+1 built on; caught by N+1's review and the final review.

3. Ledger line 29: Ruling: no per-task todos; this ledger is the tracker — session instructions forbid TaskCreate for tracking — none.

4. Ledger line 32: Owner instruction (after start): use visualisation libraries where possible; rich visuals; tools to examine data. Ruling: Observable Plot + D3 as defaults, bundled locally; existing hand-made charts kept, not rewritten — consistency and effort — if wrong, a later consolidation in the audit phase. Plan constraints, web-context.md and Task 21 brief updated.

5. Ledger line 52: Ruling: queue order is first-in-first-out by when a run was queued (a `queued_at` stamp), not created_at — a continued old run must not jump ahead — reviewer flagged; my original rule was wrong — none.

6. Ledger line 53: Ruling: experiment request overrides may not set a key the entry's base or variant sets (bad_config) — it would silently make both runs identical — none.

7. Ledger line 71: Ruling: one-step keeps the stepped model+optimiser in memory for the most recent (run, step, seed, weight-independent) session so "Step again" computes only the new step; same request still gives the same answer (it is memoisation of a deterministic prefix); one session held; if evicted it recomputes as a background-style bounded call capped at 5 recomputed steps for models over 2M parameters — the 3 s rule — more memory held (one model + optimiser).

8. Ledger line 72: Ruling: add an `optimiser` excerpt around make_optimiser in this task's fix round (the One step view needs it) — plan named it — none.

9. Ledger line 75: Ruling: a shared global-RNG lock (in loop.py) taken by the sandbox step and by train_gpt around its seeding + model/optimiser construction; when the sandbox model has dropout > 0 while a CPU run with dropout is active the response says `deterministic: false` with a note; no child process — smallest change that removes the silent case — a rare non-reproducible dropout step is labelled, not prevented.

10. Ledger line 95: Ruling: keep the 20,000 / 10,000 limits; 3.3–3.8 s at the largest BPE vocabulary on this 4-thread container is accepted as "about 3 s" (the owner's machine is faster; the common character case is ~2 s) — avoids a vocabulary-dependent limit — a slow machine with V=8192 waits ~4 s.

11. Ledger line 107: Ruling: Task 29 (context) keeps its place in the order (after the Chat-adjacent web tasks, before Task 28) — it needs nothing earlier but touches Chat web code other tasks do not; ticket is P1 — if the owner wants it sooner it can run next among web tasks.

12. Ledger line 109: Ruling: one shared "encoded split" cache — `datasets/<dataset>/encoded/<tokeniser>.<split>.pt` (token ids), built in a child process (spawn, as tokeniser training does) with progress and a stop, reused by the neurons build, the worker's prepare_inputs and one-step — the same freeze already happens at every run start and would bite with 50 MB uploads (Task 11); do it once — more moving parts; cache must be invalidated when the dataset or tokeniser is deleted (ids are immutable otherwise).

13. Ledger line 118: Task 10 review: Needs fixes (damaged step must be skipped, not fail request). Fix round 1 dispatched, limited to inspect/timeline.py + tests. Ruling: if the final step is unreadable the map aligns to the latest readable step. Deferred minors: private import service._check_layer_and_head; sweep could peek the adapter cache; confirm no open-model kind lists ability timeline (50k-row SVD).

14. Ledger line 130: Task 12 review: Approved. Small follow-up dispatched (length/clamp tests, framing, bearer, temperature 0, wording, reply_pieces drift, mkstemp). Deferred: non-streamed completion up to 500 tokens can exceed the 3 s rule (the API's shape requires it — Ruling: accepted for /v1 non-streaming); no body size limit on /v1 (loopback); off-message names /settings page that Task 25 builds; not tested against the real openai package or Ollama clients.

15. Ledger line 137: Task 33 review: Needs fixes (viewer failures all reported as 'not converted'; live viewer answers 503 for unknown config). Fix round 1 dispatched. Ruling: no pre-check in POST /api/datasets; Task 21 enables 'Make dataset' only from a fresh detail response (column text, split fetchable, not gated). pyarrow accepted. Unverified: RLIMIT_AS not applied on macOS (metadata guard added instead).

16. Ledger line 149: Task 32 review: Needs fixes (live duration wrong on carried-on runs; low-disk stop asks for a save that cannot fit). Ruling: warn below three checkpoints, stop below two; only ENOSPC/EDQUOT save failures count as disk_low. Fix round 1 dispatched. Carry to Tasks 15/25: Compare-runs hardware columns, speed chart, SeeElsewhere (TensorBoard, W&B). Owner hardware check (lab-xk9): mps memory calls from sampler thread, cuda uuid format, nvidia-smi --id acceptance, MIG, nvidia-smi >1 s without persistence mode.

17. Ledger line 151: Task 32 re-review: findings remain (torch.save on a full disk raises RuntimeError with no errno, so ENOSPC classification never fires; .tmp left; queue released). Ruling: classify in the worker by free space at the moment of failure (< one checkpoint) or OSError ENOSPC/EDQUOT; always remove partial .tmp on error; loop.py untouched. Fix round 2 dispatched.

18. Ledger line 181: Task 34 (server): implemented 127920a..fe24e3a (1109 pass, 1 fail = glossary terms from web explain text; 179 s). Review dispatched. Ruling: suite budget raised to 240 s (scope doubled; ticket filed to try xdist). Glossary gap (7 terms) sent to the Task 19 agent. Web Downloads page: to dispatch. Notes: fetcher allows http as well as https (never https→http); Hub confirmation is 'up to' the split's total.

19. Ledger line 195: Task 34 (server) fix round 3: b73fa81, 35bb943 (server 1162 in 178 s). Re-review dispatched. Ruling: threat model = a damaged/prepared data folder, not a local process racing the lab; the build child reading a finished download by path after a last check is accepted.

