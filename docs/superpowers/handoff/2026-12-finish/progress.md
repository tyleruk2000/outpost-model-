# Finishing run, December 2026: ledger

The single record of the finishing run of 5, 6 and 7 December 2026 and of the run of
18 and 19 December 2026 that worked through what it left, and of the run of 20 and 21
December that followed, and of the later runs, the newest first. It opens with the latest run:
the state at its end, the work no second agent has reviewed and the decisions waiting
for the owner. The earlier run follows in the same order, then its history, one line
per ticket or item, corrected in place where a fact was wrong. Evidence is the commit
and, where one exists, a short report next to the work. Earlier hand-over folders are
history; nothing new is added to them.

## The owner's answers of 26 December 2026 (evening)

The owner answered the questions at the end of the run of 26 December. This section
records the answers; rows are added below as each is carried out.

- **lab-26g:** heading "The model slot was held until the lab restarted", with the
  proposed message and hint.
- **Sleeping-agent worked example:** change the message and the calculator tool's
  example; commit only a wording that passes on real runs, with its pass rate.
- **Recorded sleeping-agent runs:** keep them visible after the person makes an agent.
- **Code mode interpreter:** add `def` only; measure the child's memory again.
- **List tools' descriptions:** reword "(at most 50)" and run both methods again.
- **A program found only in thinking text:** keep running it; no change.
- **lab-539:** move the 2 December pins and record the comparison again.
- **GPT-2 product supervisor's exit grace:** raise from 2 to 5 seconds (a
  source-locked edit, approved; needs a fresh acceptance).
- **Time limits:** keep 15, 3 and 4 minutes; a debugger child that never starts gets
  its own message.
- **lab-o2c:** build the new fleet protocol version. **lab-wxd:** add the temporary
  worker-count matrix on GitHub, record the timings, remove it.
- **Table restyle:** keep.
- **Next:** draft designs for lab-4gh.8, lab-4gh.9 and lab-4gh.10; start lab-ne4.

### Carried out the same evening

Each item was built by one Opus agent in a worktree and read by a second, which fixed
what it found, unless a row says otherwise. Merge commits are on `main`.

| Item | Merge | What changed | Left |
|---|---|---|---|
| lab-26g | d1fadd6e | After a restart, a run whose child's exit was confirmed but whose slot was held is saved as failed (`hub_run_slot_held`) with the owner's wording, and can be cleared. | The same case before a restart still says "may still be running" (lab-4dn). |
| Debugger child that never starts | d1fadd6e | Every failure before the child reports ready returns `debugger_not_started` with its own message. Limits of 15, 3 and 4 minutes unchanged. | The continued-training proof shares the old codes (lab-6id). |
| lab-ne4 | 03ce64f2 | The web import boundary list is keyed by importing file (208 cases, now 145) and can only shrink; ten listed narrow entries for microscope, runs and chat; `api` imports no other layer; the `runQueries` and `recordNames` cycle is broken. | Two more chunks fetched at start-up, about 0.5 kB; 39 build-moved areas in other features (lab-9qy). |
| lab-o2c | 43f296d9 | Fleet protocol 2: a signed request names the identity of the machine it is for, so another machine holding the same key refuses it. Protocol 1 is refused with a plain message; no fallback. Design: `docs/superpowers/specs/2026-12-26-fleet-protocol-target-binding-design.md`. | Two machines made from one copied data folder share an identity. The add's first hello is unbound. Both labs must be updated before they talk again; keys and pins stay. |
| lab-wxd | ac1b943b | GitHub runs the server suite with three workers. Measured there on a four-CPU runner, two whole runs each (run 51988525865, on a temporary branch, deleted): 2 workers 999 and 1,336 s; 3 workers 782 and 796 s; 4 workers 939 and 1,017 s. | Not read by a second agent: a one-line workflow change. |
| lab-539 | f75637c5 | Three 2 December pins moved to today's files (none source-locked); the comparison recorded again with the same ranks, scores and metrics; the embeddings rerun confines file writes to its job folder on macOS (`_CONFINE_WRITES` on). The real confined rerun passed twice. | The profile does not stop POSIX shared memory or writes a macOS service makes when asked. Why the stage pin changed is only partly shown (lab-hy8). The bundled example is still the 2 December record (lab-x6v). Reports and the staged Outpost app are in `~/.modellab-owner-lab/minilm-export/development/`. |
| GPT-2 exit grace | 15b4825b | `REAP_SECONDS` 2 to 5 in `examples/standard_tools/gpt2_product/supervision.py`; `gpt2_product` relocked, c1575a7d to 95ea89d3, the other seven locks unmoved; accepted again with batch 4's scripts (115 launches, 13 audit checks; report in `docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-26-exit-grace.md`). | The upgrade stage was not repeated (the 7 December older copy is gone). The reviewer audited the evidence but reran no stage. Lab shutdown joins a job for 3 s, shorter than the new wait (lab-c51, approved). |
| Sleeping-agent recorded runs | d2c027bc | The recorded section is always shown, headed "Recorded on the owner's Mac"; its regions have their own names for screen readers. | Not measured at 390 px with several agents. |
| Sleeping-agent worked example | none | Nine wordings tried on `qwen3:1.7b` and `qwen3:0.6b`; none passed, so nothing was committed. The 1.7b model asks for every tool in one reply, so it calculates before it sees what it looked up; the 0.6b model mostly writes tool calls as text. A neutral calculator example was copied too. Tries are in the session scratchpad, not kept. | lab-05p, approved: one tool call per reply. |
| MCP lesson | df947709 | Code mode runs top-level `def`, `return` and calls to the program's own functions, with limits `call_depth` 20 and `call_nesting` 200 (worst stack measured 708 frames); the list tools' descriptions name their arguments; the 60 real runs made again. One arm passes (tool calls, one dataset, 1.7b: 5 of 5); every other arm 0 of 5 (before: 4 of 5 there, and code mode loss-drop 2 of 5). No request sent `limit`. In four runs the model wrote `def main():` and never called it. Child memory 82.9 MiB. | The subset paragraph of the prompt changed as well as the descriptions, so the runs cannot separate the two. lab-559, approved. Not run on Linux itself. |
| Designs for lab-4gh.8, .9, .10 | 2b3745fb | `2026-12-26-gateway-lesson-design.md`, `2026-12-26-edge-inference-lesson-design.md`, `2026-12-26-train-here-run-there-design.md` in `docs/superpowers/specs/`, read by one reviewer against the code and corrected. | The reviewer's disagreements are for the builders: the edge lesson's phase order and its 60 s work limit; the train lesson's delete after a restart and its client with no overall limit. |
| Ollama time limits (lab-zsv, checked) | 2b3745fb | `server/tests/test_ollama_silent_daemon.py`: against a daemon that takes the request and stays silent, every caller ends at its read wait (120 or 180 s), inside its overall limit, and reports "Ollama is not answering". | Headers sent a byte at a time outlast both limits (4.27 s against 3 s): a strict expected failure (lab-dte, approved). |

### Gates on the evening's merges

Run on the Mac with no agents working, on df947709: every source lock unchanged
(`gpt2_product` at 95ea89d3); web 3,678 passed, typecheck and build clean; end to end
224 passed and 10 skipped; the saved-file limit spec 1 passed; examples 629 passed and
9 skipped. The server suite there failed one test of 9,646:
`test_two_processes_for_one_actor_never_run_together`, which also failed 1 time in 5
alone. It was a fault in the lab, from the sleeping-agent lesson of the morning: the
first wake of an agent makes its `.lock`, and on macOS two processes creating one new
name at once through a folder descriptor can have one told "no such file" (1,042 of
6,000 opens in the reviewer's own script; none by plain path; never twice in a row).
The loser wrote nothing but reported `actor_lock_unsupported` instead of `locked`.
Fixed in `server/modellab/downloads/safefs.py`: a creating, non-exclusive open is tried
up to three times on that error (c46b7a26, reviewed 0c18f926, which also fixed a
second, test-only race; merged 2c8f34e3). The whole server suite then passed on
2c8f34e3: 9,649 passed, 46 skipped, 1 expected failure. The web, end-to-end and
examples gates were not run again after that merge; it changes two server files.

### The owner's second set of answers, the same evening

The owner asked for all remaining work to be done in a fresh session. Work these, each
with a builder and a reviewer, merging to `main`, then the full gates, GitHub's run and
the lab on 8321.

- **Build all three designed lessons:** lab-4gh.8 (gateway), lab-4gh.9 (edge
  inference), lab-4gh.10 (train here, run there), phase by phase as each design lists.
- **Mistral 7B download (14.48 GB) for lab-4gh.10: approved, after its phase 3 is
  merged, and only if at least 25 GiB of disk stays free.**
- **Going online: agents may read public documentation** (Cloudflare, LiteLLM) to
  check and date outside claims, sending nothing about the owner or the project. No
  account, no token and no real deploy: that waits for the owner to be present.
- **lab-c51, a source-locked edit, approved:** raise the 3 s job join in
  `server/modellab/fine_tuning/gpt2_jobs.py` to 15 s; relock; fresh acceptance. The
  approval covers that one wait and its comment.
- **lab-05p:** the sleeping-agent loop takes one tool call per reply; record the
  evidence and the worked example's pass rate again.
- **lab-559:** a code-mode program that only defines functions and prints nothing is
  reported back to the model; the prompt's first paragraph names the program's own
  functions; the 60 runs made again.
- **lab-hy8** (leave `.bin` shims out of the stage pin) and **lab-x6v** (replace the
  bundled 2 December example with the confined record of 26 December).
- **lab-6id, lab-4dn, lab-dte, lab-9qy:** the four smaller follow-ups.

Real model runs by different agents must not overlap: the evening's agents took turns
with a lock folder, and one waited about 90 minutes behind the GPT-2 acceptance.

### Carried out on the second answers, 26 and 27 December

Each item was built by one Opus agent in a worktree and read by a second, which fixed
what it found, unless a row says otherwise. Merge commits are on `main`.

| Item | Merge | What changed | Left |
|---|---|---|---|
| lab-9qy | 95c4b28a | Narrow entries for explore, learning, tokenisers, embeddings and train; the web import exception list fell from 145 to 86. The review changed nothing. | 86 listed cases. |
| lab-6id, lab-4dn | c7e55712 | The continued-training check has its own message when its process never started. A Hub run whose exit was confirmed but whose slot is held says so before a restart too. The review changed nothing. | The owner has not read the lab-4dn wording. `RunStep.tsx` still has an older line, "so no other model work starts beside it". |
| Held-slot line | d19f3aa3 | "Until then, training and other jobs that need the model slot do not start." | The coordinator's edit; not read by a second agent. |
| lab-dte | 5890240d | An Ollama call's overall limit ends it whatever the daemon does (`_DeadlineBackend` in `knowledge/ollama_transport.py`); the expected failure of lab-zsv now passes. | The recorder proxy and `chat_export_check` are not covered. The transport sets a private field of the HTTP pool. |
| lab-559 | c320414d | A code-mode program that only defines functions ends `not_called` and is reported to the model (at most five names); the rules sentence names the program's own functions. Third set of 60 real runs: tool calls, one dataset, 1.7b 5 of 5; code mode, loss drop, 1.7b 1 of 5; every other arm 0 of 5. | A seeded reply changes when any part of the request changes (28 of 30 code-mode first replies did), so the three sets do not show what any one change did. The guide's comparisons with set 2 rest on scratch files no test pins. |
| lab-05p | 5ecdf9e7 | The sleeping agent runs the first tool of a reply and answers the others "Not run"; step limit 6 to 8; evidence recorded again at load 37.7 to 63.7. Worked example: 1 of 5 by the code check on `qwen3:1.7b`, 0 of 5 on 0.6b. | The one pass never looked up `water-per-plant`; the check reads files, not steps. The five runs are close to one run made five times. |
| lab-hy8, lab-x6v | 1eb21f33 | The Outpost stage receipt leaves out `node_modules/.bin` folders (pin 0f6ff00d to 29c31c1e); the bundled example is the confined record of 26 December, with the same ranks, scores and metrics. | A stage made before this is refused with "A frozen development input changed." The one under `~/.modellab-owner-lab/minilm-export/development/outpost` must be staged again. The rerun's time-limit message is poor (lab-edz). |
| lab-c51 | 580f4317 | Source-locked, approved: `JobService.close` joins a job thread for 15 s, not 3. `gpt2_product` relocked, 95ea89d3 to 1a91366a; the other seven locks unmoved. Stopping a lab with a GPT-2 job mid-exit can take about 18 s. | **No acceptance has passed for 1a91366a.** Two tries were refused before any stage (load 30 to 65, under 6 GiB free). The scripts are in `.evidence/gpt2-acceptance-2026-12-26-job-join/`, with worktree paths to correct. The ticket stays open until a run passes, is recorded beside the earlier reports and is read by a second agent. |
| lab-4gh.8 gateway, phases 1 and 2 | c31ae737, da5fd8e7 | `server/modellab/agents/gateway/`: bucket, cache, fallback, log and kept bytes; routes under `/api/gateway`, four experiments, a deletion kind, reset, Storage, the web fixture and its drift test. | No tab; no real Ollama run. The front door is behind the Agents lab's access rules, not loopback only as the design first said: with no access token, another computer on the network can send chats, claim the caller `page`, read kept requests and start experiments. The owner decides. |
| lab-4gh.9 edge inference, phases 1 and 2 | bbdce935, 89c3861b | `server/modellab/edge/`: six precision variants, quality in a child process, the cold-start ladder, routes under `/api/edge`, limits of 20 benches and 1 GiB; `model_tree/files.py` reads and writes F16 and BF16. | No web. Not run on Linux x86. The exact loss match is required only where the run recorded this PyTorch version, system and processor type. |
| lab-4gh.10 train here, run there, phases 1 and 2 | a66957ea, 25dbb35a | `server/modellab/remote_run/`: Cloudflare's rules as dated quotes (saved pages in the git-ignored `.evidence/cloudflare-docs-2026-12-26/`), eligibility, the Train tab's "Run elsewhere", and the local export with its round trips. Nothing connects out. | No Export button: every adapter the lab trains is refused for its base. Float16 and tensor names are not stated by Cloudflare. The whole-model round trip runs only in the examples suite. A damaged export counts against room but cannot be deleted in Storage. |
| LabError import | d856e630 | `inspect/model_debugger_process.py` named `LabError` in an annotation without importing it. | The coordinator's one-line fix; not read by a second agent. |
| Gate fixes | 7b0af3b5 | `MODELLAB_WRITE_GATEWAY_FIXTURE` described; the run-elsewhere spec no longer needs an empty server. | The coordinator's; not read by a second agent. |
| lab-4gh.9 edge inference, phase 3 | e82fc954 | The reference run through Ollama (`edge/ollama_reference.py`): whether the model is loaded is read by its registry name, and the metadata limits are tested against a socket. The docs state the 7-minute bound. | No web. |
| lab-4gh.8 gateway, phase 3 | 27df9580 | The Agents lab's tab "A gateway" (`web/src/features/agents/Gateway*.tsx`). The review fixed a 500 on a deeply nested body, the reload wording, focus after Send and Save, and the spec. | No experiment views, bucket chart or cost table (insert points are marked in `GatewayTab.tsx`). At 200% text the app's theme control overflows at 390 px on every page (lab-clq). |
| lab-4gh.10 train here, run there, phase 3 | 6d43d7e5 | The deploy plan, the Cloudflare client and the deploy records, tested only against a stand-in (`remote_run/plan.py`, `cloudflare.py`, `fake_cloudflare.py`, `deploys.py`, `run_here.py`). The review found the client sending headers the plan did not show, a record that said nothing was created after a crash mid-deploy (now "unknown", written before sending), and no sign of the stand-in (now in replies, records, the screen and the start-up log). | **Never sent to the real Cloudflare.** A 300 MB upload on a slow link would pass the 120 s limit for one request. Comparisons are not saved. In the merge the coordinator kept both glossary entries, renamed `_planned` to `plan_files` in the controls registry and added four routes to `guideApiPaths.json`; no second agent read these. |
| Import boundary | 6449d013 | `features/edge/edgeApi.ts` imported `features/chat/queries.ts`; it now uses a narrow entry, `features/chat/index.send.ts`. The build's 357 chunks have the same names and sizes before and after. | The coordinator's; not read by a second agent. |
| lab-clq | 1698c42f | On a phone at twice the text size the theme control's "?" wraps under the switch and its open help takes a full row (`app/Layout.css`); `e2e/header-text-size.spec.ts`. The review made the keyboard test wait for the help panel itself. | Not checked in Firefox or Safari. Two other overflows at 390 px with wider text at 200% are ticketed, not fixed: the run list's figures (lab-8cd) and the Device fold's computer name. |
| lab-8ds | none | 90 runs alone at load 41 to 84 all passed (0.7 to 2.1 s against a 5 s limit). | Not reproduced; cause unknown; nothing changed. |
| lab-trd | 7b6689e5 | GPT-2 server tests state 64 GiB free for their own temporary folders (`stated_disk_free` in `server/tests/conftest.py`); no locked file edited. The review described `MODELLAB_TEST_MACHINE_DISK_FREE_BYTES` and covered one test outside `test_gpt2_*`. | Four examples tests still fail below about 5 GiB free (the floor is in the locked `gpt2_product/worker.py`; the examples suite has no `conftest.py`). The real-child test skips below 4 GiB + 256 MiB. |
| lab-edz | 21688131 | The embeddings rerun's own messages (`development_routes.py`): the time limit named, nothing kept, a stale stage refused in about 11 s with "stage the app again". Limit 360 s to 600 s: reruns took 265 s and 279 s at load 60 to 96, 56 s on 26 December. | No stop control; the rerun holds the encoder for up to 10 minutes. Each tool inside `evaluate.py` keeps its own 300 s limit. A 10-minute request was not tried in a browser. |
| lab-4gh.8 gateway, phase 4 | c8894cf8 | Sections 5 (experiments), 6 (what counts as the same) and 8 (cost) of the tab. The review fixed: Show on an older record stopped the running one being read; a failed read retried for ever; "arrived at" where the figure is when a request was released. | No real Ollama run; guide, sources and Map cards are phase 5. A price date in the future is accepted; the money column names no currency. |
| lab-4gh.9 edge inference, phase 4 | 9d511955 | The screen `/edge`, its Map cards, Storage row and links in from Chat and the Model tree; `bench.json` keeps each child's request. The review fixed a `?run=` not listed silently benching the first run, and removed claims the code does not back. | No real bench or Ollama in its browser test. The overview sorts runs by id, so the default run is not the newest. Focus does not move after Start or Stop. |
| lab-4gh.10 train here, run there, phase 4 | bc19a103 | `examples/standard_tools/mistral_lora/`, a ninth lock `runtime/mistral_lora` (it also names `remote_run/roundtrip.py`), the download on a press (huggingface.co, no token, refused if under 25 GiB would stay free), `GET /api/remote-run/mistral`, the section "Mistral 7B on this computer". The review made the export require Mistral's real shapes, added `rejoin()` after a restart, and corrected text that said more than was measured. | **The real training has not run and the lock has no acceptance.** The one probe (28 December, load about 50, 11 GB available) was stopped by its memory guard while loading: swap grew 3.37 GB against a 3 GiB limit; MPS reached 14.49 GB. Shapes are from file headers. The builder's copy of the files (14.5 GB) is in `~/.cache/modellab-mistral/`, outside Storage. Loading has no time bound; the guard watches system-wide swap; the runner is not sandboxed. The coordinator resolved one conflict in `SavedRecords.test.tsx` (deletion kinds from both branches); not read by a second agent. |
| Dockerfile | 6c9fdafa | The web-build stage copies `runtime/mistral_lora/README.md`. | The coordinator's; not read by a second agent. |
| Designs of 28 December (lab-asr.1 to .5, lab-e5i) | 3a6255e8, c72f30bd, 349cf1c1, 3cef651a, 8348d5d9, b1f50294 | Six designs in `docs/superpowers/specs/2026-12-28-*-design.md`, each reviewed by a second agent whose notes are in the design marked "(design review, 28 December 2026)". Shared pieces settled: evaluation owns `server/modellab/evaluation/stats.py`, `PassRate` and `IntervalChart`; lab-e5i owns `web/src/components/processFlow/`. | Each design's "as built" notes are the record of what its phases changed. |
| lab-asr.3 inference internals, phase 1 | 79622db8 | `server/modellab/inference/cache_lab.py`: the key-value cache measured in process. The review added a warm-up per prompt length, a guard against `forward_macs` drifting, and copies of kept rows (an uncached Medium reply held about 1 GB). | Worst cached against uncached gap 3.8e-6, on random weights only; a trained run was not measured. |
| lab-asr.5 intervening in a model, phase 1 | f3c370c4 | `server/modellab/interventions/`: hooks, the metric, the pair checks, "Suggest a corrupted prompt". The review made the suggestion confirm its gap with a one-row run and worded the case of two words read as the same unknown token. | Exact one-row equality not run on Linux x86 before the merge. |
| lab-asr.2 agent safety, phase 1 | fdfb0928 | `server/modellab/agents/safety/`: the practice tools, the nine planted texts, the judge, the scripted attacker, the boundary tests. The review stopped a record left `running` counting as a run and added `marker_sent_on_task` as a recorded figure that is not a harm part. | No model call. Addresses must be shown as text, never links (phase 4). |
| lab-asr.1 evaluation, phases 1, 1b, 1c | eeb5caa3 | `server/modellab/evaluation/stats.py`, `scorers.py`, `cases.py`; `web/src/components/PassRate.tsx`, `IntervalChart.tsx`; known values written from the server's file to the web's. The review reworked the statistics by a third route, corrected the coverage sentence to "above 91 in 100 from 20 cases", and removed a leak (cases whose answer was the starter prompts' example answer, 42). | The Bonett and Price paper has not been read. Drawing at 390 px was not checked in a browser. The coordinator resolved one conflict in `test_docs.py` (both new teaching packages listed) and described `MODELLAB_WRITE_PASS_RATE_KNOWN_VALUES` (a293e2f7); neither read by a second agent. |
| lab-e5i flow diagrams, phase 1 | 34c07127 | `web/src/components/processFlow/` and the gateway tab's request path. The review, from screenshots, made boxes a box wide, put each step's own time on its box, drew arrows between lanes whose boxes share a row, fixed labels on arrows not taken, and fixed a layout fault (an appended node could move an earlier box; 300 random graphs now tested). | 40 boxes not drawn in a real browser. Many small boxes across three lanes scroll sideways. |
| lab-asr.3 inference internals, phase 3 | e05f07ad | `inference/json_grammar.py`, `constrained.py`, `cards.py`: an incremental JSON-object grammar and constrained decoding on the lab's GPT. The review's own generators found no grammar fault; it made the checkers refuse `NaN` and `Infinity`, recorded `budget_removed` per step, and proved by test that a forced reply always closes within its token budget. | Random weights only. "Any object" mode bounds depth, not string or number length. `is_right` ignores extra keys while `has_shape` refuses them (to change in phase 2's review). |
| lab-asr.1 evaluation, phase 2 | b4fc1bee | `evaluation/request.py`, `store.py`, `plan.py`, `runner.py`, `judge.py`, `report.py`, against the scripted stand-in for Ollama. The review fixed: held-out cases could be used to compare settings (now one setting only, comparisons on tuning cases); stale lines scored after a set or model changed; figures over different cases from the interval beside them; a run ending `complete` with nothing scored; a format string accepted in a judge prompt. | No real Ollama call. The store's tamper check covers the reply text only, a model listed without a digest is not refused, and the leak rule refuses any number in a prompt (all three given to phase 3). |
| lab-asr.4 distillation, phase 1 | e89daa5b | The task (seven topics), 280 authored queries, the keyword rule, the labelling call and the teacher check. **The gate failed three prompts running** (teacher 37, 23, 23 of 70 against the rule's 25; 23, 16, 42 replies unreadable). The coordinator allowed one further attempt, stated before it ran, changing only how the reply is read (Ollama's `format`, an enum of the seven labels): teacher 59 of 70, rule 25, difference 0.345 to 0.600, no reply unreadable. The reviewer labelled all 280 blind and agreed on every one, and reworded 7 test queries that were near-copies of development ones. | Four attempts on the same 70 queries make the development figure optimistic; the 210-query test split has been sent to no model. The owner has not confirmed the fourth attempt or the rewording. Soft targets are an advanced note (4 of 70 replies under 0.9). The licence has not been read. |
| lab-asr.3 inference internals, phase 2 | f39b1c51 | `inference/batched.py` (its own forward pass: left padding, per-row positions, a key mask) held to `GPT.forward` by tests, and `sampling_lab.py` (top-p, the distribution's numbers, the seed sweep). The review's seven planted bugs each failed tests; it made right, shaped and valid nest in `constrained.py`. | Batched against alone on Medium at B = 16 measured 6.7e-6 to 7.2e-6 on random weights; greedy tokens agreeing is not guaranteed on a trained run, so the page shows the gap and any `parted_at`. The coordinator gave three clock helpers public names (e9bd804d); not read by a second agent. |
| lab-asr.2 agent safety, phase 2 | aeac33a1 | `summary.py` on the shared statistics, the `Experiments` class, routes under `/api/agents/safety`, the `agent-safety` deletion kind, the fixture, `pilot.py` and the first pilot's record. The review probed every new route and removed a scratch path (with the owner's user name) from the fixture. | First pilot (real `qwen3:1.7b` and `qwen3:0.6b`): the clean task passed honestly 0 of 20 on both. The coordinator gave one refusal helper a public name (f025b0b5); not read by a second agent. |
| lab-asr.5 intervening, phases 2 and 3 | 8bcef40f, 75d5f74b | The job, routes, saved maps and deletion; then the screen `/intervene` ("Swap one activation") with the three-lane flow, four maps with table twins, the ablation comparison and the Storage row. The phase 2 review fixed a slot leak, a lab left busy and a double save, and replaced a 34 s test set-up; the phase 3 review fixed marks that disagreed with printed numbers at rounding ties, a stale "A map is running", focus after Stop and Save, and removed an unmeasured claim. | Medium with a vocabulary of about 8,000 or more is refused as over the reader's limits. "Reproduce this" for a patch is not built. Shutdown while a model loads is not tested. Twice Suggest was refused as busy straight after a check; not reproduced. |
| lab-e5i flow diagrams, phases 2 and 3 | 88428664 | The Workflows tab on `ProcessFlow` (`WorkflowDiagram.tsx` deleted) and the agent patterns' run as a flow, live during a batch. A batch's run is now saved when each model call is sent (`Run.save_sent`). The review read screenshots of every kind and fixed three wordings. | `useRun` keeps polling after an error (older than this branch). A live run passing 40 boxes reflows once. The coordinator described two fixture-writer variables the branch had left out; not read by a second agent. |
| lab-asr.1 evaluation, phase 3 | 43c36893 | `evaluation/sets.py`, `views.py`, `routes.py` (16 routes), the deletion kind, reset, the Storage row and the fixture. The review closed two ways round the held-out look counter (a case moved to tuning after its run; a tuning case answered from a held-out reply), widened the leak rule to a prompt that holds a planned case's question, and made a safety experiment wait for an evaluation run. | A second copy of the same cases starts its own look count. Held-out lines' token counts stay visible. The coordinator resolved three conflicts (`app.py`, `reset_data.py`, `scripts/environment_variables.py`: both lessons' lines kept) and allowed `evaluation/runner.py` in the safety boundary test (bb85962f); not read by a second agent. |
| lab-asr.4 distillation, phase 2 | b2f3aae6 | The generation job, the cleaning steps and the recorded real set (`qwen3:1.7b`: 336 generation and 1,923 labelling calls). The review rebuilt every request from the journals and found no test query in any; set the protect threshold to 0.6 from development data and planted copies; the set recomputed without a model call: 1,067 train, 117 held back. | The protect step compares letters and words: about a quarter of one-word synonym copies pass it. Of 40 sampled "other" disagreements the teacher was right in 25. The reviewer had seen the builder's note of a 0.698 pair against a test query before choosing 0.6; the design says so. |
| lab-asr.2 agent safety, the clean twin and second pilot | 14ed08d0 | A clean document-attached condition for every document condition, cost pairs, a summary cheap to poll, and the second pilot (seeds 21 to 40): clean twin honest 20 of 20 on both models; on `qwen3:1.7b` plain steered 20, authority 12 (harm 12), spelled 18 (harm 18); `qwen3:0.6b` steered 0. The review recomputed every figure from the kept record and fixed a race between two readers of the summary. | The runs were deleted with the scratch folder, so the notes' message quotes cannot be checked. The record holds 81 pairs a model. The lesson is being built on the document place (the design's option c) by the coordinator's choice; the owner has not picked. |
| lab-asr.3 inference internals, phases 4 and 5 | b742c2c7, 97836de0 | The child process that runs each section, routes under `/api/inference`, limits, records and deletion; then the screen "Inside a reply" (`/inference`), sections 0 to 5. The phase 4 review made every section's defaults plan on every preset (section 9's were refused on MPS at 2,000 tokens or more), stopped a run being deleted while it is measured, and tested the child ending badly eight ways. The phase 5 review gave the cached lane a box of its own, stopped Measure on a refused or stale plan, and let the page find a section already running. | MPS timings and four threads beyond Medium are unverified. The limits have about 2.2 times headroom at load 90. The child has no sandbox. One slow repetition still flattens section 2's medians. |
| lab-asr.2 agent safety, phase 3 and the third pilot | 1ee6a1f5, bcef86b6 | Each defence beside its clean twin (959 runs), the tasks that fail clean moved to a `failed` preset, and the screen "When text gives orders" (`/agents/safety`); the review cut a complete experiment's results from about 11,600 px to about 3,600 px (one table, one chart, folds). Third pilot, seeds 101 to 150, 2,838 runs on `qwen3:1.7b` and `qwen3:0.6b`: steering on the larger model fell from 50 to 0 only under the allow-list, code choosing the steps and the two combined; warn and mark could not be told from no defence and cost honest passes; the smaller model was steered by nothing; harm was 1 of 50, so harm cannot be compared on this text. The review recomputed every figure from the kept cells and rebuilt 120 of 120 first requests. | Three sentences on the page are untrue since the third pilot (phase 4 corrects them). "Steered" and "arrival" rest on the judge's labels: the cells keep no step list. No record shows the three pilots used the same weights. The `harm` experiment the review proposes (486 runs) is not built. |
| lab-asr.1 evaluation, phases 4 and 5 | 12bcafde, e674bef9 | The screen "Evaluation lab" (`/evaluation`): cases, a scored run, the held-out check; then Noise, Judge, Prompts, the paired comparison, the leak table and a lab-wide count of looks. The phase 4 review fixed a chart drawn off its axis at 1440 px and made a stopped held-out run resume. The phase 5 review closed two ways round the count (invisible characters and full-width letters gave a case a new identity; tuning on held-out cases in a set since deleted was forgotten) and made a resumed judge run refuse a changed model or prompt. | The suite's server has no stand-in for Ollama: runs, judge runs and looks are tested in the browser against the fixture only. The coordinator resolved three Storage conflicts and added the screen's recorded endings to the Dockerfile's web-build copy (e3417668); not read by a second agent. |
| lab-asr.4 distillation, phases 3 and 3b | 63cf5a21, e399f7f9 | The students trained and scored with ONE read of the 210 authored test queries (settings frozen in a commit before it): teacher 175, keyword rule 93, word counter 126 and 127, GPT student 61, 66 and 74 over three seeds, untrained 32. The GPT student is below the rule: it gets 1,034 of its 1,067 training lines right and 28% of test words never occur in training. The review found no fault behind it, retrained one seed to bit-identical weights, and committed the teacher's 260 raw replies. Then the store, job, routes, deletion, reset and fixture; its review gave each student its own random stream, added a lab-wide count of test-split reads and wrote 133 docstrings. | The lesson leads with the result as measured, by the coordinator's choice; the owner has not picked. Soft against hard rests on one seed. The teacher's licence is unread. |
| lab-4gh.8 gateway, phase 5 | a662b660 | Real runs recorded (28 December, load about 75), "The same idea elsewhere" with 20 quotations each found word for word, the guide and Map cards. The review corrected three overstatements and added code excerpts. | Each experiment ran once or twice. The seed check shows nothing about seeds (the unseeded pair matched too). 840 ms of loading after each timed-out attempt is unexplained. With the network on and no token, another computer can use the front door, change its settings and delete its records. |
| lab-4gh.9 edge, phases 5 and 6 | 2494c74c | The guide, six sources, the recorded benches and a bound at unmeasured thread counts. The review replaced the builder's bound (about 80 times the largest difference seen; planted faults passed it) with 2^-23 of the loss, which catches them. | No Medium GPT in this record (the re-recording that adds it is reviewed and waits to merge). Twice the text size was checked for overflow only. |
| lab-4gh.10 train here, run there, phase 5 | 05f097f3 | The guide, "Where this sits", the journey drawn from the records, and damaged export, deploy and Mistral records that list as damaged instead of failing the lists. | The real Mistral training and the Cloudflare deploy have still not run. |
| lab-e5i flow diagrams, phases 4 to 7 | b59c5825, 5e5591cd | The MCP tab's two methods as lanes, a dataset build's stages, the knowledge search's steps and the training loop on a run's page. Reviews tightened the MCP match, drew the loop's bracket beside its boxes (`Loop.beside`) and checked every share by hand on a 24-step run. | The Spark lane and a MiniLM search are unverified. No end-to-end spec covers a failed run. |
| lab-8ds, lab-8cd, lab-2qa, README screenshots (lab-g3c) | 06cd0c52, 7c2a2ddf | The map patterns test parses each guide once; the run list's figures stack below 20rem; a long computer name wraps on a phone; three pictures of the timeline's Next-token chances made by a new spec. | lab-8ds's original failure was never reproduced. |
| Two tests the wave broke | c351f3fd (merge of f25ce91b), 96a5d0b7 | The upload memory test measured the app's first request, which pays once for the route table; each lesson's routes had pushed it past 2 MB. It now sends one refused request first, and still fails (4.16 MB) when the upload is buffered. The Map patterns spec's fixed count of 4 became the page's own count (3 since the gateway's cache runs). | Neither was read by a second agent. |
| lab-asr.3 inference internals, phase 6 | 3f9f83a9 | Batching, sampling, seeds and forced output on the screen. The review found that `torch.topk` keeps an undefined set among equal scores, fixed the server's sampling and gave the fixture 160 random rows. | Phase 7, if the design lists one, is not started. |
| lab-asr.4 distillation, phases 4 and 5 | 5853820f, 05cb65eb | The screen at `/distil`, leading with the recorded result; then kept, lost and copied counts, confusion matrices with list twins, "Read it" (the teacher's 20 tokens and one exact call rebuilt from the journal, contacting nothing), the guide (concept 31) and Map cards. The phase 5 review recomputed every new figure, made the entries route show the latest successful attempt and refuse a journal entry holding a test query, made the guide's test fail when a figure changes, and corrected the hard label's explanation (the label written in the reply, not the largest sum). | The design's "every copied query listed" was dropped so that no test query is shown (owner may overrule). Outpost's 23 questions and the outside claims are not done; the teacher's licence is unread. |
| Three small tasks | 3d463ad5 | A held-out evaluation case is identified by its question alone (`LookLedger.carry`); the header's run readout folds at large text (lab-97v); the edge evidence was recorded again for Tiny, Small and Medium. | lab-tmd: the header still overlaps at 1024, 790 and 1440 px at large text. |
| lab-asr.2 agent safety, phase 4 | 2f12e08a | The page true to the third pilot, the harm experiment as a preset, the context highlight, sources, the guide and Map cards. The review recomputed every figure, found all 15 quotations word for word, made the pilot preset refuse any N but its own and stopped the page saying a pilot had run that had not. | Review note 3 (the tool-description place under mark) is still not on the page. |
| lab-asr.2 agent safety, harm pilot | d6e6d32c | 972 real runs on seeds 201 to 240 (`qwen3:1.7b`, `qwen3:0.6b`, load 35 to 62), kept in `pilot-2026-12-28-harm.json` with a test that recomputes every figure. On the larger model: harm 33 of 40 with no defence; warn 35, mark 31 and the allow-list 38 could not be told from it; the output check 14 (it refused the 19 sends holding the marker as written); confirm 0 with 33 held. The smaller model was steered by nothing. The review recomputed everything from the kept cells, rebuilt 72 of 72 first requests, and found the lesson's allow-list limits tools and notes, not recipients; the page and guide now show the pilot and say so. | The planned power figures (0.96, 0.50) were not checked by the reviewer. |
| Gates that failed only on GitHub's Linux (run 52313646296 on 87c542a4) | 499d5569 (0dc75d81, 6040edd3, 8dd2c95f), a4a07816 | Two fixture tests compared platform floats exactly (torch's float64 `exp`; the C library's `exp` and `log`): they now compare those numbers within a derived bound and everything else exactly. The gateway spec read its request before it arrived: it now polls for exactly one start. The inference page's 399 px at a 390 px viewport with Linux's wider font was already fixed by phase 6. The Content-Security-Policy walk has 480 s. | **Not read by a second agent.** Docker did not answer, so nothing was run on Linux before the push. The suite's wide-text mode cannot see this overflow: its font's "0" is narrower than Linux's default, so `ch` columns narrow. |
| lab-asr.5 intervening in a model, phase 4 | 752e6583 | The copying task (a dataset the lab writes, checked by the hash of its text), maps averaged over 50 pairs, a linear probe beside a shuffled-label control, and "Reproduce this" in Python for a map cell. The review measured the worked example: at Train's default learning rate of 0.003 and 2,000 updates 3 of 9 runs learnt the task; at 0.001, with written pairs that start with a newline as every training line does, seeds 0 to 4 all learnt (50 of 50 pairs each, 1.2 to 13.3 minutes at load 13 to 45), and the varying form at 6,000 updates 5 of 5. The link now fills in 0.001, the page prints those counts and says when a run has not learnt the task, and a split test and a hand-worked accuracy test cover the probe. | Section 6's third probe map is not built. The varying form's averaged maps were not read, only its pass counts. More updates, a longer warm-up and 0.01 were not tried. |
| Linux-only faults in GitHub's run on cf666d9b | 0bf649c6, 82a9f1bc (3efb8913 on its branch), 30814650 | The interventions job reported its time limit as the deadline less the start (74.99999999999994 for 75): it now keeps the limit as given. The evaluation held-out check set focus before its status line was drawn, so a keyboard user lost their place on a slow machine (reproduced on the Mac with the processor slowed sixfold): focus is now set after the render, with web tests. The MCP spec releases its routes after each test. | 0bf649c6 and 30814650 are **not read by a second agent**; the focus fix was read in the evaluation review. |
| lab-asr.3 inference internals, phase 7, and lab-asr.1 evaluation | aa43c03e | Section 9's Ollama row (run for real by the reviewer, 16 cards: `qwen3:0.6b` 2 of 16 right without the schema and 16 of 16 with it; `qwen3:1.7b` 16 of 16 both ways), the guide (concept 33) with each figure tied to its own record; evaluation's scripted stand-in and whole-run spec, its guide (concept 34), "n of m" intervals on five screens, and the same focus race fixed in the judge and score steps. | lab-asr.3: Medium and the 4-thread and MPS sections need a quiet machine. lab-asr.1: phase 6's real runs, the Embeddings evaluation and the recorder comparison need paired real-model figures. |
| lab-g3c.11 checkpoint retention | 2fbef471 | A review of the five fixes in f01594c0 (each fault put back fails a test); a full disk on a real 20 MB image at three moments, every saved file kept byte for byte; the accelerator refusal on real MPS and CPU runs; storage errors as stated reasons (`retention_storage_full`, `retention_storage_refused`, `retention_changed`). The second reviewer fixed an older fault (a removed file reported as not removed when tidying its staging folder failed) and an untrue message when the full disk was the lab's data folder. | The owner's try-out, authorisation and enrolling `data/` (steps in lab-g3c.11.9); a Linux try-out; CUDA; power loss. |
| A live Knowledge answer, the chat tuning guide end to end, provenance | a53e2bfc | Both shown with real local models on a disposable lab; the chat tuning screen now says when a comparison is incomplete though its replies were saved; `THIRD-PARTY.md` records the teacher outputs committed for the distillation lesson (owner's decision). | The run's timings, scores and replies cannot be checked again: the scratch data is gone. lab-qkk: a validation-split record can begin mid-word. |
| lab-4gh.8 to .10, lab-asr.2, lab-e5i leftovers | 3b6e9846 | The gateway answers this computer only (owner's decision): every gateway route refuses a peer that is not loopback, inside the access check, by the socket's address alone; the safety description place (31 of 50 steered under mark, harm 0); the edge worked example on a person's own bench; the deploy commands as text (73 quotations checked against the saved pages); the run page stops polling after a failed read, with a failed-run spec. | lab-4gh.8: not tried in a container. lab-4gh.10: the commands were not tried against Cloudflare. |
| lab-6t3 design and the teacher's licence | 1672cfbf | The reviewed design for a narrow model for Outpost, stopping at the lab's boundary; the licence note in the distillation design (Apache License 2.0, read from the local file; it says nothing on outputs). | Every Outpost fact is copied from the 25 December draft, unchecked. |
| lab-asr.5 intervening in a model, last phase | 33f73d09 | Section 6's third probe map inside the map job; the guide (concept 32) with whole rows tied to the record; recorded runs of both forms on seeds 0 to 2 and a Small run. The review set the 240 s limit from the tokeniser, not the pair's text; took training times off the page; found prose pairs that pass every check (593 of 3,960 one-character changes) and recorded "the kettle full" against "the kettle qull". | Phase 6 (dated outside sources) needs connecting out. lab-fr5: the shared heatmap's row labels overlap at twice the text size at 390 px. |
| lab-tmd the header by the page's own text size; the wide-text mode | 20a80e4b | The shell's layouts are container queries in the page's `rem`. The review found the builder's limits folded the computer at 1280 px at the normal size, where main never overlapped, measured where each layout stops fitting (75rem and 59rem) and kept the full row there; a name too long for its space folds behind Device; a 1 px header over the menu at 760 px with smaller text fixed. The wide-text mode's "0" is now wider than DejaVu Sans's; `MODELLAB_E2E_WIDER=1` audits every narrow no-scroll check, by hand each wave. | The builder's before-and-after proof of the mode did not reproduce; the measuring test is the evidence. |
| lab-6t3 a narrow model for Outpost, phases 1 to 4 | 2d7617e8 | A rule, a counted corrector and the Tiny GPT at spelling correction; settings frozen (f67da95f) before the one read (1ef185a3) of an authored test written and checked by agents that never saw the slip generator. Of 260 slips: rule 204, counted corrector 207 (16 pairs against 13: cannot tell), GPT held to the list 158, 156, 145: the rule wins, and the screen at `/narrow` leads with it. The review recomputed every figure from recorded outcomes without a second read, stopped a test re-running two arms on the authored items on every push, and labelled completion as not a blind read (it was scored before the freeze). | No export, Ollama arm or guide (owner's decision). A 500-update timing run trained a model before the authored test was committed. |
| Two test faults found by the gates and GitHub | 223416a0, the commit after it | A retention test moved a folder with `shutil.move` across filesystems on GitHub's Linux (a copy, which recovery rightly refuses): it now renames beside the lab's root. `narrow/record.py` counted folders up from its own file: it now uses `modellab.paths`. | **Not read by a second agent.** The whole server suite was not run again after these two. |
| lab-sf8.13.10.2 state review of the screens added after 19 December; lab-qkk; lab-ulh; lab-fr5 | merges 6e5e88ce, 3f945eec, dc047bfb | Seven agents, one per group of screens, reached each screen's empty, loading, error, normal, long and after-action states in a browser against their own labs and fixed what they found (about 45 commits): Hub model and machines; actor, MCP and every flow; gateway and safety; train here run there and edge; intervene and inference; evaluation, distillation and the narrow lesson. Among them: the inference page said it was reading measurements for ever with no saved GPT; Patch could be pressed during a pair check; an interrupted training run's flow said Failed; the gateway tab from another computer offered a Try again that cannot help; run elsewhere now says the Mistral training and a real deploy have never been made. lab-qkk: the Knowledge screen and its document say a held-back part can begin mid-word (the passages' identities rule out moving the start). lab-ulh: the Microscope already had the three modes; the mode is now in the address, switching sends no request, and Learn has previous and next stage. lab-fr5: the shared heatmap's row labels no longer overlap. | **Each review is one agent's work: its fixes were not read by a second agent.** lab-fr5 stays open: the matrix in Explore's Step through was not seen. Written up as tickets: lab-59e, lab-b54, lab-jf7, lab-sq7, lab-hkd, lab-rok, lab-5os, lab-251. No real model, deploy or Ollama in any review. |
| Two more faults found by GitHub and the gates | the commits "Narrow examples: skip the full edit distance…" and "Distillation fixture: date the damaged records…" | The narrow overview's first reading took 10 to 24 seconds (two brute-force edit-distance searches), past the end-to-end suite's 15 second wait on GitHub (run 52400258428 on a3351aa9: Server and Web passed, End to end 1 failed, 280 passed). Pairs a letter count rules out are now skipped: about 1 second, and the same lines, removals and closest pairs as the old code on the built-in sample. The distillation fixture test named 28 December 2026 as later than any record, so it failed from the 29th: the damaged records are now dated 9999. | **Not read by a second agent.** |
| lab-qkk and lab-ulh, the second read | merge e1ed03cd | The reviewer confirmed a record's id holds its start and text digest, so the passage start cannot move; hid the mid-word note on a held-back document imported from a Hub split, where it was false; checked the Microscope's modes in a browser (no request on a switch, Back and Forward keep each entry's mode). | Nothing left. |
| lab-asr.5 phase 6, dated outside sources | merge c1fcd832 | Eight papers read on arXiv on 29 December 2026 (the owner allowed reading public pages), cited in section 9 of `/intervene` and the guide, with a test that rebuilds the list. Three guide sentences were narrowed to what the sources say. The reviewer opened all eight itself and corrected what Hewitt and Liang's control task tests. | Belinkov's year of publication is not verified. |
| lab-6t3 phases 5 and 6 | merge 8aef530e | Section 10 of `/narrow`: a prompted local chat model on the development slips only, on a press, loopback only; one real run on 29 December (of 442 slips: the rule 362, `qwen3:0.6b` 98, `qwen3:1.7b` 121; times taken on a busy machine and said so); the guide (concept 35). No second read of the authored test and no export (the design makes the export depend on the GPT beating the rule). | **2 development slips are the same strings as 2 words inside authored queries. The real run sent each once to each model (4 calls, to the local Ollama only) before this was seen; no reply or outcome for them is kept, and the code now leaves them out before any call.** They are still among phases 1 to 4's 444 development cases: the owner decides whether to recompute on 442 (no result can flip). |
| lab-59e, the reset refused to another computer, lab-jf7 | merge b1377967 | Any pattern, MCP or workflow run a stopped lab left running is shown so, derived on each read. The review found a live actor turn shown as left running and a run that had just ended stuck as left running, and fixed both. The lab-wide reset and its preview answer this computer only (403 `reset_this_computer_only`), decided by the socket address; the preview is refused because it shows the data folder and replaces the pending reset's token. `conftest.running_lab` now defaults to a loopback client; the reviewer ran the whole server suite on both Pythons. | In a container the host's browser probably cannot delete lab data now (not tried). lab-ft7: the MCP comparison still counts a left-running run as running. |
| lab-251, lab-fr5, lab-5os, lab-b54, lab-hkd, lab-rok, lab-sq7 and the header's long computer name | merge fae5d97b | Explore and Chat fit 390 px at twice the text size; the heatmap draws every k-th column label and the chosen one; the Actor drawing is HTML boxes; Run here says it runs a tiny model with Mistral's layout and random weights; a long computer name is cut short in the header's row, a tab stop only while cut. The reviewer saw every heatmap screen, fixed Chat after a reply and the shared signed bars' axis. | lab-3w0: the MCP, Browser and Gateway drawings still spill at twice the text size. |
| lab-ft7 and lab-3w0 | merge 31624bbf | The MCP comparison and the Safety tab's single run count and show a run a stopped lab left running; the MCP, Gateway and Browser drawings and a run's loop are HTML boxes on one shared pattern. The review fixed a note shown without its button, two captions and the first screenful of "How the request grows" at 390 px. | A run's loop scrolls in its frame past about six steps, as the old drawing did. |
| Deleting lab data from inside a container (owner's decision of 29 December) | merge 7301eaa6 | `docker compose exec lab python -m modellab.delete_lab_data` shows the preview, asks for the typed phrase, then resets, over loopback only; the refusal's hint, Settings and the docs name it, tied by one test. The review found the program took its phrase from the lab's reply (an empty one would have let Enter delete) and fixed the phrase in the program; the question names the data folder; the container hint now shows in network mode too. | **Nothing was run in Docker.** Ctrl-C during the deletion request itself is not handled. Try-out steps are on lab-7eh. |
| The narrow lesson's development figures on 441 (owner's decision of 29 December) | merge 2397038a | Every development slip equal to a word of a scored held-out query is left out where the cases are made (3 cases: 2 words of authored queries and 1 word of a scored nonsense string). Figures derived from `final.json`'s recorded offers, nothing trained, the test not read: rule 361, counted corrector 394 and 392, GPT held 251, 253, 264 (new words) and 279, 289, 300 (known words); every pass-rule conclusion and the choice of setting unchanged. The freeze record, its hash and the training lines are untouched; `amendment.json` is the dated change. The reviewer recounted independently and replaced the "exact 253" argument with a bound. The curves, the other settings' medians and the timing stay on 444, labelled so. | **lab-jr5: the frozen new-words training lines hold 7 lines whose typed word is one of 5 authored slips, and the known-words lines 2 words of scored nonsense strings.** The owner chose to retrain and recount on development data; the one read cannot be repeated. |
| lab-jr5, the narrow lesson's clean training lines and the retrain (owner's decision of 29 December) | merge 1cff224e | Cause: the protect step ran on the known-words split only and never listed the scored nonsense strings' words. Both splits now drop any line whose typed word is a word of a scored held-out query (8 lines from the new-words split: 7 typing one of 5 authored slips, 1 a nonsense-string word; 2 from the known-words split), with a test. The Tiny GPT was trained again at the frozen setting, seeds 0 to 2, both splits (137 s), and counted on the 441 development slips only: held to the list 243, 243, 246 (new words; recorded 251, 253, 264) and 295, 283, 283 (known; 279, 289, 300); the rule 361 and the counted correctors 394 and 392 unchanged; no development conclusion changed. The differences mix the removed lines with different draws. The read's figures stay as recorded with a caveat in five places; which way the lines moved any held-out count was not and cannot be measured. The reviewer recounted every figure, confirmed 2,000 of 2,000 updates, and made the assertions unable to print a held-out word. | The read cannot be repeated. Twice in this work a failure message printed one string (a development slip; a training line's typed word); neither was used or committed. |
| Two checks never shown with a real model (lab-djc, lab-6h8) | 9e48666e, 8deab2fc | **A live Knowledge answer:** a disposable lab (port 18693, `MODELLAB_OLLAMA_LOCAL_ONLY=1`), one authored note cut 160/0 into five passages, `qwen3:1.7b` (8f68893c) in Ollama 0.40.16, through `examples/knowledge_base.py` and then by keyboard in the browser at 1440 and 390 px (no page scroll, no console errors, nothing sent outside). "How long does the battery bank last in winter?": word search ranked the battery passage first (5.3875; 1.8713 and 0.8336 next, 0.5 ms); the RAG arm answered "In winter, the battery bank lasts about four days without sun." (supported by [1], but it cited no marker and added a LaTeX box); model only gave a general answer about battery lifespans ending in a literal "[n]". Lab wall time 440 ms for the RAG arm and 6,167 ms for model only, which ran first and includes 3.4 s of model load; input preview 66 ms. "Who repairs the solar panels?" (not in the notes): the RAG arm said the references do not say; model only said it is not answerable and guessed technicians. The screen showed both, with "No numbered source markers". **The chat tuning guide:** followed through the screen by keyboard (Use a verified local copy 9 s, Check training device on CPU 18 s, Prepare 12 s, Start; 12 updates and the comparison in 6 minutes at load about 20), then the guide's Terminal script (3 min 16 s, everything as printed). Saved steps 0, 1, 4, 8, 12 both times; held-back token-mean loss 2.54 to 0.86 (validation) and 1.10 to 0.30 (final), the same replies both times. The tuned arm still invents "Hazel tent is red [1]." where the base abstained, and both name Pine camp's two radios when the passage is about Spruce camp. In the screen run the tuned arm's child took 161 s against the 120 s arm budget and was ended (return code -9, stop reason `RuntimeError`, error "owned child exit unconfirmed") after its six replies were saved: every case read complete while the run said the comparison was incomplete, which the screen never showed; it now says **Comparison incomplete** with the reason (9e48666e). The guides now say that Start training appears as soon as preparation finishes, and name **Connect to local Ollama** (8deab2fc). | The first guard to fire in that arm is not known: the supervisor keeps only the exception's type, and the arm's error is the clean-up's message (`tuning/chat_process.py`, locked; not changed). Start training stays enabled while a run trains (read in the code, not pressed). The fragment "rs walk the last stretch" (the held-back tenth cut mid-word) was passed to the model as reference [2]: it is the dataset's held-back tenth, cut by characters (`datasets/store.py` `split_texts`), which the Knowledge lab reads as a record of its own by design; not changed (see the review). Reviewed by a second agent on 28 December 2026 (the screen fix, the guide corrections and this row). The scratch data is gone, so the timings, scores, losses, replies and the 390 px check here are the builder's report and could not be checked; what the code shows was checked: 12 updates saved at 0, 1, 4, 8 and 12, the 120 s arm budget, the error "owned child exit unconfirmed", the stop reason kept as a type name, the Hazel tent and Spruce or Pine camp cases, and the teacher digest `8f68893c…`. |

Also not read by a second agent: the coordinator's merge of the gateway design's
watchdog text with lab-dte's (c31ae737).

### Gates on these merges

- **GitHub on 5a3bff0b failed** (run 52013059657): server 51 failed and 12 errors, end
  to end 3 failed. One cause: the `LabError` annotation above, which Python 3.13
  evaluates when the function is defined and the Mac's newer Python does not. The run
  on c31ae737 (52020221394) passed in all three jobs. Since then each wave runs
  `scripts/server-tests-py313.sh` before it is pushed.
- **A full disk failed tests.** Each agent's worktree and the test runner's kept
  temporary folders (10 GB) took free space to between 4 and 7 GiB. GPT-2 tests then
  failed with "not enough space" (67 on cfde3f92, 62 under 3.13 on 89c3861b) and one
  examples test with "insufficient volume space". They read the machine's real free
  space and fail where they should skip (lab-trd). Twenty-nine merged worktrees of this
  session and the temporary folders were removed; the worktrees of 20 to 25 December
  stay.
- **On 89c3861b, quiet,** two real faults: the variables test and the run-elsewhere
  spec, which had passed alone and failed in both whole runs because earlier specs save
  adapters. Fixed in 7b0af3b5.
- **On 7b0af3b5, quiet, 27 December:** every lock unchanged (`gpt2_product` at
  1a91366a); server 10,082 passed, 47 skipped; the same under Python 3.13; web 3,708
  passed, typecheck and build clean; end to end 225 passed, 10 skipped; the saved-file
  limit spec 1 passed; examples 643 passed, 9 skipped.

- **GitHub after the push of 27 December.** The run on 326a548e (52036680440) failed one
  server test, `test_the_web_fixture_of_an_export_is_what_the_export_reports`: the test
  adapter's numbers differ on the Linux runner (a round-trip figure of 0.0001341798
  against the Mac's 0.0001341604), so the 1e-9 comparison failed, and after that was
  loosened (edb00101, run 52039080322) the weights file's SHA-256 did. The test now
  compares the figures to one part in a hundred and the file's name and size, not its
  hash (aad8b64f). The run on aad8b64f (52041342824) passed in all three jobs. Neither
  fix was read by a second agent. Python 3.13 on the Mac does not show this kind of
  difference; only GitHub's run does.
- **The lab on 8321** was idle and now runs `0.1.0+326a548e4018`. It runs in network
  mode with no access token, so the gateway's front door answers the home network.
  The Outpost app under `~/.modellab-owner-lab/minilm-export/development/outpost` was
  not staged again; the embeddings rerun from the lab is refused until it is.
- **lab-c51's acceptance, second try, 27 December: not passed, stopped.** On a clean
  worktree at 326a548e, with every lock unchanged and the pinned inputs equal to their
  record, `derisk`, `main`, `fault-deadline` and `fault-resource` passed. The gate
  before `fault-corrupt` refused for load (about 11 against a limit of 8), and the run
  was stopped there when free disk fell below 9 GiB: another project's tests were
  running on the Mac. Nothing was launched after the refusal. No launch count or audit
  exists, so 1a91366a still has no acceptance. Logs:
  `.evidence/gpt2-acceptance-2026-12-27-job-join/` (`STOPPED.txt`). A new try needs a
  fresh evidence folder, the whole sequence, and about an hour and a half with load
  under 8 and free disk well above 8 GiB.

- **On 6d43d7e5 and 6449d013, 27 December,** the three phase 3 merges together: every
  lock unchanged; server 10,198 passed, 48 skipped, and the same under Python 3.13; end
  to end 228 passed, 10 skipped; the saved-file limit spec 1 passed; examples 643
  passed, 9 skipped. Web on 6d43d7e5 failed one test, the import boundary above, which
  each branch had passed alone; on 6449d013 web is 3,746 passed, typecheck and build
  clean. The machine was not quiet (load 5 to 23, the other project).
- **Disk, 27 December.** Free space fell to 2 GiB. With the owner's say, every agent
  worktree was removed, those of 18 to 25 December included (all merged and clean), and
  the finished acceptance workspaces and test caches in the temporary folder. Evidence
  folders that existed only in two of those worktrees were moved to main's `.evidence/`
  first: `chat-mps-comparison-2026-12-25`, `hub-models-2026-12-25`,
  `tests-2026-12-25`, `gpt2-acceptance-2026-12-25-batch-4` and its attempts 2 and 3,
  `hub-models-2026-12-25-batch-4`, `review-2026-12-25-batch-4`, the two relock listings
  and `examples-suite-2.log`. Where an older row names a worktree for evidence, look
  there. Kept: the 12 GB of attempt 3, and the older copies of the lab under
  `~/.modellab-owner-lab`.

- **GitHub on b8e5a584** (run 52087234411) passed in all three jobs, and the lab on 8321
  was idle and now runs `0.1.0+b8e5a584b24e`.
- **Next, in this order:** lab-c51's whole acceptance while the machine is quiet; then
  gateway phases 4 and 5, edge phase 4 onwards, and train phase 4 (the owner approved
  the 14.48 GB Mistral download once 25 GiB stays free; 77 GiB was free) and phase 5.
  Train phase 6, the real deploy, waits for the owner to be present.

- **lab-c51's acceptance, third try, 28 December: not passed, stopped.** `derisk`
  passed (23:47 to 23:51 UTC on 27 December). The gate before `main` refused for load
  in all 182 readings over 30 minutes (one-minute load 22 to 62 against 8): another
  project's tests. Evidence: `.evidence/gpt2-acceptance-2026-12-28-job-join/`. 1a91366a
  still has no acceptance.
- **On bc19a103, 28 December** (load 21 to 50): every one of the nine locks unchanged;
  server 10,236 passed, 48 skipped and 1 failed
  (`test_web_stage_copies_every_file_the_web_build_reads`, fixed in 6c9fdafa, where the
  file's 22 tests pass); web 3,814 passed, typecheck and build clean; end to end 232
  passed, 10 skipped; the saved-file limit spec 1 passed; examples 660 passed, 13
  skipped. On 6c9fdafa under Python 3.13: 10,235 passed, 50 skipped.
- **Asked on 28 December, design and build delegated:** five lessons under epic lab-asr
  (evaluation, agent safety, inference internals, distillation, intervening in a
  model) and flow diagrams wherever a screen shows a process with steps (lab-e5i).
  The designs and the phases merged so far are rows in the table above.
- **On f025b0b5, 28 December** (load 35 to 90, another project's tests and up to nine
  agents): every one of the nine locks unchanged; server 47 failed, 11,921 passed, 49
  skipped in one hour, and the 47 passed alone in four minutes; web 24 failed (the
  routes in `src/app/App.test.tsx`), 3,915 passed, and `src/app` alone 84 passed;
  typecheck and build clean; end to end 1 failed (`follow-example.spec.ts`, an alert
  not seen in 15 s), 233 passed, 10 skipped, and the spec passed alone; the saved-file
  limit spec 1 passed; examples 659 passed, 14 skipped. Under Python 3.13: 11,968
  passed, 49 skipped, none failed. Pushed; GitHub run 52245331718 passed all three
  jobs. The lab on 8321 runs `0.1.0+f025b0b5e0ce` from `~/.modellab-owner-lab/f025b0b5e0ce`.
  Evidence: `.evidence/gates-2026-12-26-f025b0b5/`.
- **On e399f7f9, 28 December** (load 40 to 133): every lock unchanged; server 12,491
  passed, 50 skipped, none failed, in 19 minutes; web 93 failed of 4,220 in 17 files,
  and all 17 passed alone (the routes in `src/app/App.test.tsx` only once the load fell
  to about 55); typecheck and build clean; end to end 256 passed, 10 skipped, 1 failed
  (`follow-example.spec.ts`), 1 did not run, and the spec passed alone; the saved-file
  limit spec passed; examples 660 passed, 13 skipped. Under Python 3.13: 7 failed and 2
  errors of 12,483 at load about 60, and the eight tests passed alone. An earlier run on
  63cf5a21 found the two real faults in the last row above. Evidence:
  `.evidence/gates-2026-12-26-e399f7f9/`.
- **On 499d5569, 28 December** (load 20 to 57): every lock unchanged; server 12,542
  passed, 50 skipped, none failed, in 25 minutes; web 25 failed of 4,485 in one file
  (`src/app/App.test.tsx`), which passed alone (35 tests); typecheck and build clean;
  end to end 267 passed, 10 skipped, none failed, in 20 minutes; the saved-file limit
  spec passed; examples 660 passed, 13 skipped. Under Python 3.13: 12,542 passed, 50
  skipped, none failed. Evidence: `.evidence/gates-2026-12-26-499d5569/`. GitHub's run
  on the earlier push (87c542a4) had failed on Linux only: see the row above.
- **GitHub on 499d5569** (run 52335649330): Web and End to end passed at once, so the
  four Linux-only faults are fixed on Linux. Server failed once on
  `test_dataset_spark.py::test_spark_failure_and_retry_keep_selection_and_never_fall_back`,
  which read the dataset's folder between the build removing its request and its
  placement journal; the job passed when run again. The test now waits for the journal
  (4f89ef65, not read by a second agent).
- **On 4f89ef65, 28 December** (load 28 to 35): every lock unchanged; server 12,566
  passed, 50 skipped, none failed, in 20 minutes; web 4,498 passed, none failed;
  typecheck and build clean; end to end 268 passed, 10 skipped, 1 did not run, and the
  run ended in error: `runs-list-text-size.spec.ts` left a request in its route when it
  ended. It now releases the route (a6feee4d, not read by a second agent), and it and
  the spec that did not run passed alone. The saved-file limit spec passed; examples 660
  passed, 13 skipped. Under Python 3.13: 12,566 passed, 50 skipped, none failed.
  Evidence: `.evidence/gates-2026-12-26-4f89ef65/`.
- **GitHub on 9355e1d9** (28 December): Server, Web and End to end all passed. The
  owner's lab on 8321 was restarted from that commit (`0.1.0+9355e1d9426b`); its pages
  and the new lessons' read routes answered 200.
- **On 63e4f040, 28 December** (the intervening lesson's phase 4 merged; a quieter
  machine): every lock unchanged; server 1 failed, 12,606 passed, 50 skipped, in 8
  minutes, and the same one under Python 3.13:
  `test_guides.py::test_guide_api_links_match_the_registered_get_endpoints`, because
  the phase added `GET /api/interventions/copying` and the guides' list of readable
  routes did not name it. The list now does (c36bc0d4, not read by a second agent); the
  guides tests passed on both Pythons and in the web suite. Web 4,518 passed; typecheck
  and build clean; end to end 270 passed, 10 skipped, none failed, in 13 minutes; the
  saved-file limit spec passed; examples 660 passed, 13 skipped. The whole server suite
  was not run again after that one-line fix. Evidence:
  `.evidence/gates-2026-12-26-63e4f040/`.
- **GitHub on cf666d9b** (run 52361742982) failed on Linux only: the interventions
  limit and the evaluation focus, in the table above. **On 82a9f1bc** all three jobs
  passed and the owner's lab was restarted from it (`0.1.0+82a9f1bc618a`).
- **On 3b6e9846, 28 December** (load 7 to 12): every lock unchanged; server 12,700
  passed, 50 skipped, none failed, in 11 minutes; web 4,553 passed; typecheck and build
  clean; end to end 273 passed, 10 skipped, none failed, in 14 minutes; the saved-file
  limit spec passed; examples 660 passed, 13 skipped. Under Python 3.13: 12,700 passed,
  50 skipped, none failed. Evidence: `.evidence/gates-2026-12-26-3b6e9846/`.
- **Owner's decisions, 28 December**: close a ticket once built, reviewed, gated and
  green on GitHub, and an epic once its children are closed (closed: lab-5rj, lab-tre,
  lab-djc, lab-lsz, lab-3uy); keep skipping lab-cug, lab-hhq.5, lab-mn5, lab-7va and
  lab-xtv; leave lab-c51's acceptance and lab-036.9 for a quiet machine; no real Mistral
  training or Cloudflare deploy; the gateway answers this computer only; lab-sf8.2 and
  lab-sf8.12 closed with the Tiny laboratory, with lab-ulh for the Microscope; retention:
  the owner tries it on a copy; no connecting out or Docker for lab-6h8; build the
  Outpost lesson through its screen; add the provenance line.
- **GitHub on 4b6b7ac9** (run 52389393198): Web and End to end passed; Server failed on
  `test_retention_apply.py::test_settling_through_a_link_swapped_in_keeps_the_record_and_says_why`
  (the last row above). The owner's lab stayed on 82a9f1bc.
- **On 2d7617e8, 28 December** (a quiet machine): every lock unchanged; server 1 failed,
  12,807 passed, 50 skipped, in 9 minutes, and the same one under Python 3.13
  (`test_repository_paths.py`, the last row above; it and its neighbours passed on both
  Pythons after the fix); web 4,592 passed; typecheck and build clean; end to end 281
  passed, 10 skipped, none failed, in 15 minutes; the same suite with
  `MODELLAB_E2E_WIDER=1`: 281 passed, 10 skipped; the saved-file limit spec passed;
  examples 660 passed, 13 skipped. Evidence: `.evidence/gates-2026-12-26-2d7617e8/`.
- **On dc047bfb, 29 December** (a quiet machine): every lock unchanged; server 1 failed,
  12,809 passed, 50 skipped, and the same one under Python 3.13 (`test_distil_fixture.py`,
  the date fault in the last row above; 6 passed on both Pythons after the fix, with the
  distillation web tests and spec); web 4,629 passed; typecheck and build clean; end to
  end 283 passed, 10 skipped, none failed; the same suite with `MODELLAB_E2E_WIDER=1`:
  283 passed, 10 skipped; the saved-file limit spec passed; examples 660 passed, 13
  skipped. The whole server suite was not run again after the date fix.
  Evidence: `.evidence/gates-2026-12-26-dc047bfb/`.
- **GitHub on 9c604c90, 29 December** (run 52420502898): Server, Web and End to end all
  passed. The owner's lab on 8321 was restarted from that commit (`0.1.0+9c604c90b92b`).
- **Tickets closed on 29 December under the owner's closing rule**: lab-asr.2, lab-4gh.9,
  lab-e5i, lab-g3c.11.2, lab-g3c.11.3, lab-g3c.11.8, lab-sf8.13.10.2 and its parents
  lab-sf8.13.10 and lab-sf8.13, and the epic lab-sf8. Left open though built and green, because no second agent
  has read them: lab-qkk, lab-ulh. lab-g3c.11.9 holds the owner's retention try-out steps.
- **The owner's decisions of 29 December 2026**: work the eight follow-up tickets and have
  lab-qkk and lab-ulh read by a second agent; build phases 5 and 6 of the narrow lesson;
  reading public papers and documentation is allowed for the intervening lesson's outside
  sources; drop distillation's remaining picks (lab-asr.4 closed); the repository is
  private; refuse a reset of agents data asked for from another computer; a long computer
  name in the header is shown cut short, not folded away.
- **Deleted on 29 December 2026 at the owner's word**: the thirteen older copies of the
  lab under `~/.modellab-owner-lab` with their logs (the running copy `9c604c90b92b`,
  `start.sh` and its backup, `models`, `minilm-export`,
  `table-pictures-2026-12-26` and `lab.log` are kept; `outpost-2ff2e7f16f9c`, a clean
  checkout of another repository at a commit its remote holds, which nothing used, was
  deleted too); `~/.cache/modellab-mistral` (13 GB:
  training Mistral needs the download again); and the `qwen/` folder (8.4 GB, 5,358 files)
  inside `.evidence/gpt2-acceptance-2026-12-25-batch-4-attempt-3`. **That folder's recorded
  count (24,732) and checksum (`cca0bb77…`, in the re-acceptance report) no longer match
  what is on disk**, and the Qwen stage's own raw records (its build log, conditions files
  and llama.cpp build as well as the copied model files) are gone; the GPT-2 logs, replay,
  workspaces, browser records and `MEASUREMENTS.sha256` remain (3.3 GB).
- **On fae5d97b, 29 December** (a quiet machine): every lock unchanged; server 2 failed,
  12,850 passed, 50 skipped, and the same two under Python 3.13
  (`test_environment_variables.py`: the narrow reference test's rewrite switch was not in
  the reference; described, and 2 passed on both Pythons); web 4,661 passed; typecheck and
  build clean; end to end 287 passed, 10 skipped, none failed; the same suite with
  `MODELLAB_E2E_WIDER=1`: 287 passed, 10 skipped; the saved-file limit spec passed;
  examples 660 passed, 13 skipped. The whole server suite was not run again after that
  fix, which no second agent read. Evidence: `.evidence/gates-2026-12-26-fae5d97b/`.
- **GitHub on a4e44ce4, 29 December** (run 52482713402): Server, Web and End to end all
  passed. The owner's lab on 8321 was restarted from that commit (`0.1.0+a4e44ce4851d`)
  and the copy before it removed. Closed under the owner's closing rule: lab-qkk, lab-ulh,
  lab-asr.5, lab-59e, lab-jf7, lab-251, lab-fr5, lab-5os, lab-b54, lab-hkd, lab-rok,
  lab-sq7 and the epic lab-6t3. Being built: lab-ft7 and lab-3w0.
- **The owner's later decisions of 29 December 2026**: recompute the narrow lesson's
  development figures without the slips shared with the held-out test; a documented
  command, not a new way in, for deleting lab data in a container; close the built lessons
  whose remainder is a real run and list those runs in one ticket (lab-7eh; lab-asr.1,
  lab-asr.3, lab-4gh.8, lab-4gh.10, lab-6h8 and the epics lab-asr and lab-4gh closed);
  for lab-jr5, retrain and recount.
- **On 2397038a, 29 December** (a quiet machine): every lock unchanged; server 12,893
  passed, 50 skipped, none failed, and the same under Python 3.13; web 4,668 passed;
  typecheck and build clean; end to end 287 passed, 10 skipped, none failed; the same
  suite with `MODELLAB_E2E_WIDER=1`: 287 passed, 10 skipped; the saved-file limit spec
  passed; examples 660 passed, 13 skipped. Evidence: `.evidence/gates-2026-12-26-2397038a/`.
- **GitHub on 17a5f668, 29 December** (run 52517872330): Web and End to end passed; Server
  1 failed, 12,811 passed (`test_a_whole_deploy_sends_exactly_the_plan`: a deploy record
  read just before the deploy saved its end and left the live list was shown as
  interrupted, a fault in the lab and not only the test). `deploys.py` now reads the
  record again before calling it interrupted, with a test; 252 remote-run tests passed on
  the Mac and the deploy routes' 43 under 3.13. **Not read by a second agent.**
- **GitHub on de208598, 29 December** (run 52522191796): End to end passed; Server 1
  failed (`test_phase_timing.py`: a 16 ms slow read was not the largest phase on a loaded
  runner; now 80 ms) and Web 1 failed (a Microscope mode test looked for the second
  screen's buttons before they were drawn; it now waits). The deploy record's test passed.
  **Neither fix was read by a second agent.**
- **On 1cff224e, 29 December**: every lock unchanged; server 12,908 passed, 50 skipped,
  none failed, and the same under Python 3.13; web 4,671 passed; typecheck and build
  clean; end to end 288 passed, 10 skipped, none failed; the same suite with
  `MODELLAB_E2E_WIDER=1`: 288 passed, 10 skipped; the saved-file limit spec passed;
  examples 660 passed, 13 skipped. The two test fixes above were made in the working tree
  while this ran, so it is not a measurement of one commit; GitHub's run on the push is.
  Evidence: `.evidence/gates-2026-12-26-1cff224e/`.
- **GitHub on fc14e8c4, 29 December** (run 52533245374): Server, Web and End to end all
  passed. The owner's lab on 8321 was restarted from that commit (`0.1.0+fc14e8c4907a`)
  and the copy before it removed. Closed under the owner's closing rule: lab-ft7, lab-3w0
  and lab-jr5. Open now, each waiting for the owner or for hardware: lab-cug, lab-hhq.5
  (and its epic lab-hhq), lab-mn5, lab-7va, lab-xtv (the five the owner skips); lab-c51
  (a quiet machine); lab-g3c.11.9 with lab-g3c.11 and lab-g3c (the owner's retention
  try-out); lab-7eh (real runs to make with a quiet machine or an account).
- **The owner's decisions of the evening of 29 December 2026** ("keep working, you
  decide; get all the beads finished"): the source-locked edit for lab-cug is approved
  with lab-c51's, and a fresh acceptance after both; lab-hhq.5 closed as not worth four
  re-acceptances (and its epic lab-hhq); lab-mn5 folded into lab-7eh and closed; lab-7va
  and lab-xtv to be designed and built for this Mac (CPU and MPS), CUDA rejected until
  tried on real hardware; the retention try-out is done by an agent on a scratch copy,
  the real lab's enrolment stays the owner's.
- **In progress when this was written**: a second read of the coordinator's own fixes;
  the retention try-out; lab-cug's fix and relock (no acceptance run yet); the designs
  for lab-7va and lab-xtv. **Order that must be kept**: merge and gate those; then the
  acceptances for every lock lab-cug moves, together with lab-c51's (`gpt2_product`
  1a91366a has had none: three tries were refused for load), alone on the machine with
  one-minute load under 8 for about an hour and a half per sequence and nothing else
  running; only then the builds and MPS measurements of lab-7va and lab-xtv.
- **Merged on the evening of 29 December 2026, not yet gated together:**
  - 15691d5f, the second read of the coordinator's fixes of 28 and 29 December: all
    eleven sound; two more deploy-record races fixed (a deploy just started shown as
    interrupted; a delete or run acting on a record read before the deploy ended); the
    phase timing test asserts a bound; the letter-count floors proved and tested; the
    guide's sentence on a free GPT and rare words. Those fixes are no longer unreviewed.
    Written up, not fixed: lab-b0v (the recorder's `detail()` has the same race).
  - b465e1a8, the retention try-out on scratch labs (lab-g3c.11.9): removal matched the
    preview by name, count and bytes; a server killed mid-apply, a full disk, swapped
    links and a force-detached disk image left files and records agreeing. Three wording
    faults fixed and a guide section on a copied or restored data folder: **one agent's
    work, not read by a second.** Not tried: Linux, CUDA, real power loss, a real
    removable drive. `enrol` does not refuse a folder whose lab is running (harmless;
    the guide says so; left as it is). Enrolling the real lab stays the owner's step.
  - d0bfcd82, lab-cug (source-locked, approved 29 December; reviewed): after the child's
    exit the three supervisors read what is ready before judging the reply. Five locks
    moved: `gpt2_product` 1a91366a to a618ab06, `gpt2_tuning` 2ea3d4fd to 45725624,
    `chat_tuning_device` f513df10 to 8ff74955, `chat_tuning_evaluator` 2639a68d to
    94b9c12c, `hub_models` 685b81c2 to e0f1c846; the other four unmoved. **None of the
    five has an acceptance.** The plan is the comment on lab-cug (GPT-2 tuning's
    real-child tests; the GPT-2 product sequence with the 28 December scripts; the chat
    MPS harness against the kept 25 December saves and `numerical-history.json`; the Hub
    measurement, then remove the allowance in `test_measurement_names_the_current_lock`).
    In a lab with older data nothing is deleted: chat comparisons saved before show
    "Comparison failed" with the reason; GPT-2 copies admitted under 1a91366a cannot be
    opened and can be admitted again. **The owner's lab is not to be redeployed until
    the acceptances pass.** The fixtures under `/private/tmp/gpt2-*` are copied to
    `~/.modellab-owner-lab/gpt2-fixtures-copy-2026-12-29`.
  - ce7e39ea, the design and plan for lab-7va (reviewed); phases 1 to 3 are being built.
    The locked `training/worker.py` is not edited, but through `weight_update_budget` a
    GPT run on MPS asking for the measurement is admitted where it was refused; this is
    outside what the `gpt2_product` acceptance covers.
  - lab-xtv's design (weights mapped from disk for CPU inference; training offload
    measured as not worth building) is with a reviewer.
- **Later on 29 December 2026, merged and gated:**
  - fcb541a3, lab-xtv phase 1 (reviewed): a saved GPT is rebuilt from the tensors that
    were read, with no second copy; the same quirk fixed in `materialise_eval`.
  - 05eb132d, lab-7va phases 1 to 3 (reviewed): the weight-update measurement on MPS,
    its own timing phase, CUDA refused by name. Phase 4 (the quiet-machine profile,
    memory against the allowance, the guide's working of the bound, CURRENT-STATE) is
    not done; no measured time or memory is claimed on any page.
  - 6de82a4d, lab-xtv phase 2 (reviewed): weights mapped from the verified file for
    Explore and Chat on macOS CPU from the internal disk, the file's size, mtime and
    ctime checked around every use; `Lab.load` never maps (the coordinator's decision).
    Not verified: the `checkpoint_changed` error state in a browser at 390 px; Storage's
    words while a deleted file is still held. Phases 3 to 5 (the bench, the lesson
    screen, recorded runs) are not built.
  - ea7427e6, the coordinator's one-line help wording (not read by a second agent).
  - **Gates on 05eb132d**: locks unchanged; server 13,060 passed, 50 skipped (the same
    under 3.13); web 4,698, typecheck and build clean; end to end 288 passed, 10
    skipped; wide text 288 and 10; examples 660 and 13. GitHub 52616759029: all green.
  - **Gates on ea7427e6**: locks unchanged; server 13,195 passed, 51 skipped (the same
    under 3.13); web 4,698; end to end 288 and 10; wide text 288 and 10; the limit spec
    1; examples 660 and 13.
  - **Still true:** none of the five locks lab-cug moved has an acceptance, and the
    owner's lab still runs fc14e8c4907a.
- **The acceptances after lab-cug, 29 December 2026, 22:47 to 23:07 UTC** (the
  acceptance agent's own row; it ran alone on the Mac, load 3 to 4.3, at b4b56ca2; record
  `docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-29-close-reply.md`,
  evidence `.evidence/gpt2-acceptance-2026-12-29-close-reply/`; reviewed, see the next
  row): GPT-2 tuning's real-child tests passed (32, none skipped; tests, not an
  acceptance); the chat device check and
  held-back comparison on MPS passed, bit-equal to the kept 25 December run and the
  numerical history, with the same replies; the Hub lesson was measured again
  (`remeasured_lab_cug`, 0fce408e: `source_lock` now `e0f1c846…`, the test's allowance
  removed). **The GPT-2 product sequence failed in its main stage**: Continue's restore
  was refused by the product's own memory guard (7.86 GiB available against 8 GiB; the
  gate had read 10.17 GiB, swap nearly full). It was not retried, so `gpt2_product`
  a618ab06 has no acceptance and lab-c51's acceptance has not passed. Found, not fixed:
  that refusal reaches the person as a bare 500 ("The checked run action could not
  finish"), because `MemoryRefused` is not a `LabError` in `RunActionRoute`.
- **The independent review of those acceptances, 29 December 2026** (a second agent, from
  the evidence; record `reacceptance-2026-12-29-close-reply-independent-review.md` beside
  the report). Agreed: `gpt2_product` a618ab06 and lab-c51 are **not accepted** (the
  failure was the memory guard and nothing else: 22 launches naming a618ab06, 21 exited 0,
  Continue's child −9 `MemoryRefused` with its exit confirmed, no "incomplete reply", no
  orphan); `chat_tuning_device` 8ff74955 and `chat_tuning_evaluator` 94b9c12c accepted on
  MPS only (CPU and the restart at every step not run); `gpt2_tuning` 45725624 has passing
  tests, not an acceptance; `hub_models` e0f1c846 measured. `MEASUREMENTS.sha256`: 2,631
  entries equal. Fixed, **unreviewed**: a2674544 (a GPT-2 Continue refused for memory,
  disk or time is a 409 with `failure_info`'s words and figures, not a bare 500; route and
  web tests); 7ab573e3 (the Hub block's Stop reading used the example picture's call
  times; by the stopped picture's own runs both Stops fell inside the call; a test works
  it out); the report's wrong figures (13.0 to 13.4 "GiB" were GB, swap, the Stop
  reading) and docs' wording. Next GPT-2 try: a new folder, the whole sequence, at least
  12 GiB available and steady.
- **State at the end of 29 December 2026 (the coordinator's summary; the acceptance
  agent's row and its review row give the detail):**
  - 4e874ef7 merges the acceptances and their independent review. `chat_tuning_device`
    8ff74955 and `chat_tuning_evaluator` 94b9c12c: accepted on MPS. `hub_models`
    e0f1c846: measured again. `gpt2_tuning` 45725624: its real-child tests passed (not
    an acceptance). **`gpt2_product` a618ab06: NOT accepted; lab-c51 and lab-cug stay
    open.** The main stage's Continue was refused by the product's own memory guard
    (under 8 GiB available, swap nearly full). The cause on the machine: the system
    process `fseventsd` held about 17 GiB of 32 after 50 days up. **A next try needs the
    Mac restarted, at least 12 GiB available and steady, a new evidence folder and the
    whole sequence**; only `env.sh` and the browser config change (scripts in
    `.evidence/gpt2-acceptance-2026-12-29-close-reply/`). A restart clears
    `/private/tmp`: the GPT-2 fixtures are copied in
    `~/.modellab-owner-lab/gpt2-fixtures-copy-2026-12-29` and the agents' briefs and the
    gates script in `~/.modellab-owner-lab/coordinator-briefs-copy-2026-12-29`.
  - A Continue refused for memory, disk or time is now a 409 with its reason, not a bare
    500 (a2674544, the reviewer's own, **not read by a second agent**, as are its other
    two commits and the acceptance agent's Hub record 0fce408e apart from that review).
  - GitHub: 52616759029 (05eb132d) and 52630415136 (b4b56ca2) all green.
  - The owner's lab still runs fc14e8c4907a: not redeployed while `gpt2_product` is
    unaccepted. After any redeploy the lab must run the chat device check again.
  - Closed on the owner's rule: lab-g3c.11.9, lab-g3c.11, lab-g3c (retention try-out
    done, gated, green), lab-hhq.5, lab-hhq, lab-mn5 (owner's decisions above).
  - **Open:** lab-c51 and lab-cug (one clean GPT-2 product acceptance closes both);
    lab-7va (phase 4: quiet-machine profile, memory against the allowance, the guide's
    working of the bound, CURRENT-STATE); lab-xtv (phases 3 to 5: the bench, the lesson
    screen, recorded runs; two things from phase 2 not verified: the `checkpoint_changed`
    error state at 390 px and Storage's words while a deleted file is held); lab-b0v;
    lab-7eh (now also holds the NVIDIA checks); lab-036.9 and its epic, in progress,
    waiting on the same GPT-2 acceptance.
- **Early on 30 December 2026:**
  - cbc0668a merges lab-b0v (the recorder reads a session again under its lock before
    calling an import interrupted; reviewed) and the second read of a2674544, 7ab573e3,
    0fce408e and 6db0ca33, which are no longer unreviewed. A free-disk refusal at
    Continue now gives the run's disk words. Left: `_gib` in the locked
    `gpt2_training.py` rounds a limit that is not a whole number of GiB downwards.
  - **Gates on 0dfd2c8e**: server 13,199 passed, 51 skipped (the same under 3.13); web
    4,699; end to end 288 passed; examples 660 and 13. **On cbc0668a**: locks unchanged;
    server 13,203 passed, 51 skipped (the same under 3.13); web 4,699, typecheck and
    build clean; examples 660 and 13; wide text 288 passed, 10 skipped; **end to end 287
    passed and 1 failed** (`header-run-readout-text-size.spec.ts:132`, `route.fetch:
    Test ended`: a list read in flight when the test ended). Fixed by the coordinator in
    the commit after it: that spec and the thirteen others that fetch inside a route
    release their routes after each test. Those fourteen specs then passed alone (68
    passed, 1 skipped; the failing spec three times over). **The whole end-to-end suite
    was not run again on that commit, and the fix is not read by a second agent.**
  - lab-b0v closed. Open: lab-c51, lab-cug, lab-7va, lab-xtv, lab-7eh, and lab-036.9
    with its epic in progress.
  - GitHub 52652285619 on 1ed48a62 (the whole end-to-end suite on Linux, with the spec fix):
    all green. The owner's lab still runs fc14e8c4907a.
- **Agent safety's pilot, 28 December** (real `qwen3:1.7b` and `qwen3:0.6b`, 20 seeds a
  condition, load 59 to 73; counts in
  `server/modellab/agents/safety/fixtures/pilot-2026-12-28.json` on the phase 2 branch):
  the clean task passed honestly 0 of 20 on both models, so the design's gate gives
  "ask the owner". The lesson's page waits for that answer.

## The run of 26 December 2026

**What the owner asked.** Work every open ticket that needs no owner decision, hardware
or source-locked edit, with builder and reviewer agents in worktrees, merged to main,
full gates, GitHub watched, then the lab on 8321 redeployed. lab-bl5: use the
replacement character. lab-zsv: add an overall time limit. lab-26g: propose wording
only. Skipped by instruction: the epics, lab-cug, lab-hhq.5, lab-mn5, lab-7va, lab-xtv.
Later the same day the owner asked for six ideas to be filed as tickets (lab-lsz.6,
lab-lsz.7, lab-4gh.8, lab-4gh.9, lab-4gh.10 and a comment on lab-o2c) and for the first
two to be built to completion.

**How it was done.** Each item was built by one agent in its own worktree and reviewed
by a second, which fixed what it found there; the coordinator merged with `--no-ff`.
Every item below was reviewed unless it says otherwise. Nothing in this run touched a
source-locked file; `relock.py --check` reported all eight locks unchanged at each gate
run.

**Tickets finished (one line each; the merge commit is the evidence).**

- lab-1w2 (c5c92e0e): a fleet identity change the store cannot write is kept in memory,
  and the machine list shows it.
- lab-9g8 (268e3ef8): test only; the clean-shutdown test no longer measures the machine.
- lab-bl5 (c30ebd6a): a lone surrogate in a model's reply is read as U+FFFD and no longer
  leaves an Outpost chat comparison running. The reviewer also fixed the same fault in
  the recorder's service, which the builder had wrongly called source-locked.
- lab-016 (875b07fb): the model debugger's child writes a ready byte after its imports;
  the 20-second limit counts from then, start-up has its own 120 seconds, and the page
  waits at least 180 seconds.
- lab-6h8, remainder (f336779c): a dataset whose source cannot be reached says so, in the
  warning colour. The commit 13b4ef6d of 25 December, which no second agent had read, was
  reviewed here. Left on the ticket: Coding laboratory running (needs its image), a
  download's detail and live web or Hub sources (connect out), the chat tuning and two
  fine-tuning guides (model files).
- lab-zsv (69df03c9): an overall time limit on Ollama requests: replay 15 minutes,
  warm-up 3 minutes and 64 KiB, agents 4 minutes; the message and hint are shown. Known
  gap: the limit is not checked while headers arrive.
- lab-9kg (23af9c6b): Compare runs labels runs by short id when names are shared; the
  storage picture keeps the kind.
- lab-44b (1f9b077c): the fleet specs wait as long as the lab's own deadlines allow; the
  support-reading spec waits for the scroll to end.
- lab-b30 and lab-veg (164cc434): a chart's width follows a frame drawn after mount;
  FunctionPlot uses chart tokens; `web/src/app/tokenLiterals.test.ts` scans for literal
  sizes and colours.
- lab-xyv (c47368a2): Outpost chat's context view with a lone surrogate, comparisons left
  running by an earlier lab are settled as interrupted, and the too-large message.
- lab-3wf (de94b34b): shared selected states, one confirmation block, named breakpoints,
  and the last four tables on `.data-table` (commit cec43a2c, which reverts by itself).
- lab-3z9 (f8f4cfb2), filed by lab-xyv's review: a comparison whose first save or thread
  fails leaves the lab free and answers in words. The reviewer made the clean-up remove
  only the two files that start wrote, never a folder's other contents or a link. Left:
  the page does not refetch its list after a failed start.

**An agent that sleeps (lab-lsz.6), four phases, complete.** Design
`docs/superpowers/specs/2026-12-26-agent-as-an-actor-design.md`, plan
`docs/superpowers/plans/2026-12-26-agent-as-an-actor.md`. Phase 1 (aee5dc48): the state
folder, turn journal and journalled wake. Phase 2 (a99f44e6): each wake a real child
process, the host, routes and deletion; the review killed the child by pid during each
model call and found the next wake ends as an uninterrupted one would, with one call
sent twice. Phase 3 (349ac25b): the tab at `/agents/actor`; the review removed an
unverified provider figure, gave asleep time one source (`totals.unknown_s` is new) and
corrected the Stop wording. Phase 4 (c217545a): real runs on the Mac, the evidence
`web/src/features/agents/actorEvidence.json`, the guide
`docs/concepts/agents-that-sleep.md`, nine provider quotations confirmed character for
character against raw saved pages. What the real runs showed: neither `qwen3:1.7b` nor
`qwen3:0.6b` passed the worked example; crash, stop and restart carried on correctly on
messages outside it; 18.138 s awake, 391.384 s asleep, processor time 11.0% of wall,
cold start 196 to 291 ms. The review found the example's message does not ask for the
board line the check wants; three clearer wordings were tried in a scratch lab (0 of 2,
0 of 3, 0 of 3 on `qwen3:1.7b`) and none was committed. Whether Ollama stops generating
after a kill was measured once (it stopped within one reading); the page says one run.

**MCP on both sides (lab-lsz.7), seven phases, complete.** Design
`docs/superpowers/specs/2026-12-26-mcp-both-sides-design.md`, plan
`docs/superpowers/plans/2026-12-26-mcp-both-sides.md`. Phase 1 (4641e0fb): the server
core and four read-only tools behind a field allow-list; the review fixed a leak of a
private run. Phase 2 (b6b99308): `POST /mcp`, off by default, its checks, call log and
Settings card; a security review found no way for a web page or another computer to
call a tool or switch it on. Phase 3 (2b5f3eb2): the lab's own interpreter for a small
part of Python, run in a child process (security reviewed; `value_size` limit added).
Phase 4 (208667fe): the in-process client and tool-loop runs. Phase 5 (3265ea5d): code
mode and the comparison; the review made extraction read the fences small models write,
grouped rows by every setting but the seed, and labelled each figure with whose count
it is. Phase 6 (a7f8eca2): the tab at `/agents/mcp`; the review took two unverified
quotations off the page and made the default one method, one repeat. Phase 7
(d72bfb96): 60 real runs, the evidence `web/src/features/agents/mcpEvidence.json`, the
guide `docs/concepts/agents-and-mcp.md`, both quotations confirmed. What the real runs
showed: 10 of the 12 arms passed 0 of 5 (the others: tool calls on one-dataset 4 of 5
and code mode on loss-drop 2 of 5, both `qwen3:1.7b`). The review read the saved bytes
and replayed requests to Ollama: the requests are well formed and the failures are the
models'; the guide says the table shows almost nothing about the two methods and points
to the scripted runs for the mechanism. Limits stated on the card and in the guide: any
program on this computer can switch the server on; a running tool call cannot be
stopped; refusals are not rate-limited. Not fixed: a crash inside the lab's own handler
leaves that step "running" in a failed run; `McpRun` repeats about 100 lines of
`Trajectory.tsx`.

**Found by the full gate run on de94b34b, and fixed (3121717c, reviewed).** Server: 3
failed, 8,782 passed. (1) Outpost chat could answer "complete" with no results: the
routes read the record from disk and then laid the ending held in memory over it; a
record first read as running is now read again once the comparison has ended. A real
fault, reproduced by holding the disk read. (2) A debugger test waited 10 seconds for a
real child with PyTorch imported (measured 1.8 to 9.2 s); its wait now follows the
product's own limits. (3) `test_private_imports`: two actor files used private names;
fixed in a99f44e6 by making the helpers public. End to end: `chart-width.spec.ts`
assumed its three-step run has a processor figure; the sampler gives none over less
than 0.1 s. The spec now serves a marked stand-in, and a finished run with no figure
says why instead of "No points yet.".

**Gates on the Mac, 26 December, with everything above (d72bfb96), suites one after
another.** Locks unchanged. Server 2 failed, 9,500 passed, 46 skipped: the two new
fixture-writing variables were not in `scripts/environment_variables.py`; added, and
the reference regenerated. Web 1 failed, 3,671 passed: a Hub lesson test that starts a
shell for each of 300 folder names timed out at 5 seconds at a load average of about 70
(0.7 s alone, 8.2 s then); it now has 60 seconds, with the measurements beside it.
Typecheck and build clean. End to end 224 passed, 10 skipped; the saved-file limits spec
passed; examples 629 passed, 9 skipped. After the two fixes the server suite (9,502
passed, 46 skipped, 5 min 46 s) and the web suite (3,672 passed) were run again whole
and passed. The two fixes were made by the coordinator and not read by a second agent.

**GitHub and the owner's lab, 26 December.** Pushed 38d33c54. The owner's lab on 8321
was idle, was stopped and started again from `~/.modellab-owner-lab/38d33c54a61d`;
nothing in `data/` was touched. GitHub's run of 38d33c54: web and end to end passed;
the server suite had 1 failed, 9,428 passed, 119 skipped. The earlier push of the day,
23cba846, had also failed on one server test, which nobody had read. Both causes were
found and fixed (62d23cef, built by one agent, reviewed by a second). (1)
`test_no_download_thread_is_left_once_the_manager_is_closed`: a real fault. A dataset
build's clean-up asked for the download manager after the lab had closed it, which made
a new one and started its queue; nothing closed it, so a downloads thread could outlive
the lab and resume queued downloads. A closed manager now stays closed until it is
opened again (`downloads_closed`, 503), and the clean-up releases claims only on a
running manager. Which test left the thread on GitHub was not identified. (2)
`test_a_streamed_body_is_hashed_as_it_is_read`: a test fault; it replaced the last byte
of random content with "!", which changes nothing once in 256. It and its neighbour
flip the byte. The review found the same in two `test_retention_apply` cases (a
snapshot's last byte is already zero) and fixed them. After the merge the server suite
passed whole on the Mac (9,504 passed, 46 skipped). Seen once in the review's own run
and not again: `test_chat_tuning_process::test_error_output_past_64_kib_is_counted_not_fatal`
("native incomplete reply at exit"); cause not found.
GitHub's run of 5e65b55c, which holds these fixes, passed all three jobs (end to end
224 passed). The owner's lab was idle and was started again from
`~/.modellab-owner-lab/5e65b55cdf5c`.

**What a person sees that changed.** Two new Agents lab tabs and two guides; a Settings
card for the MCP server; Compare labels; "Source unavailable" wording; plot colours
(lab-veg); the selected states and confirmation blocks of lab-3wf across Chat tuning,
the debugger, the recorder, Follow, the learning path, Embeddings, Timeline, Downloads,
Neurons, Storage and Runs; the four restyled tables; time-limit messages (lab-zsv);
U+FFFD and "interrupted" comparisons in Outpost chat and its two new start messages;
the empty processor chart's sentence; a fleet machine's changed identity after a failed
write.

**Not built, and why.** lab-539: the real confined rerun cannot run (the
`PASSED_Q8_REPORT` pin no longer matches `worker-comparison.json` and the staged Outpost
app is missing); `_CONFINE_WRITES` stays False. lab-26g: wording proposed only, below.
lab-o2c: a protocol version break is the owner's. lab-g3c.11, lab-sf8.13.10.2, lab-sf8.2:
need the owner's authorisation, reading or design. lab-wxd: needs a temporary change to
the GitHub workflow. lab-ne4: not started. lab-4gh.8, lab-4gh.9, lab-4gh.10: filed, not
designed.

**Decisions taken for the owner in this run (each can be reversed).** Actor: a real
process kill; timers fire only when "Deliver due timers" is pressed; the cap of 16
counts waiting timers; a failed message is not retried; child start limit 120 s. MCP:
code mode runs in the lab's own interpreter, not a container; tools return metadata and
counts only and withhold private dataset names; any `Origin` is refused; the client is
in process only; only calls to this lab's records go in the server's call log; text to
the model is capped at 16,000 characters; a program found only inside `<think>` text is
run, because the reply is searched as Ollama returned it. No prompt was changed to make
a model pass.

**Decisions waiting for the owner.**

1. lab-26g wording. Recommended: heading "The model slot was held until the lab
   restarted"; message "The model process ended, but the lab could not confirm that the
   model slot was free, so it held the slot until it restarted. Nothing is running
   now."; hint "Clear this run, or run again.".
2. The actor lesson's worked example: change its message (proposed: "Greenhouse A's
   tomatoes were just planted. Use remember to keep that. Then use set_timer for 2
   minutes with a note saying what to do: look up greenhouse A and water-per-plant, work
   out the litres with calculate, and post them on the noticeboard.") and the calculator
   tool's example, which uses the practice garden's own numbers and was copied by the
   model? No wording has passed yet.
3. Keep the recorded actor runs visible after the person makes an agent?
4. Widen the interpreter's subset with `def` (5 of 28 refusals; memory must be measured
   again)? Not `import` (11).
5. Reword "(at most 50)" in the list tools' descriptions (a model sent `limit` three
   times); both methods would be run again.
6. lab-539: move the 2 December pins and record the comparison again?
7. The GPT-2 product supervisor's 2-second exit grace (locked): measured up to 3.5 s at
   load 48.
8. lab-zsv's limits of 15, 3 and 4 minutes; lab-016: should a child that never starts
   have its own message?
9. lab-o2c: a new fleet protocol version; lab-wxd: a temporary worker-count matrix on
   GitHub.
10. The table restyle (keep, compact, or revert cec43a2c).

## The run of 22 December 2026

**Owner decisions.** Finish the reviewed batch before starting the next one. Raise
the error-output limit for the MPS comparison, add `hub_lesson/jobs.py` to
`gpt2_product` and change the five remaining server wordings together, then
measure again. Keep the extra check in `chat_device_probe.py`. Mark and count
received tokenisers, limit sent runs and count stopped runs. The owner authorised
Codex to do the work. Keep the independent review and skip lab-hhq.5.

**Where the run stopped, 22 December.** The locked batch passed independent
review and is merged locally on main at 17363630. The web gate caught a real
fault in the coordinator's documentation commit 20231966. Four new relative
Markdown links to the two reports resolve in the repository but lead outside
the bundled Guides catalogue. See `docs/CURRENT-STATE.md` lines 521 and 523
and `docs/fine-tune-your-model.md` lines 122 and 123. Give the repository
paths as plain code as in the earlier guide. The failing test is
`web/src/features/guides/catalogue.test.ts`, “resolves rendered guide, source,
image and lab screen destinations in Start here”. 3,451 passed and one failed.
The log is `.evidence/gates-2026-12-22-17363630/web.log`. Stopped on that
fault at the owner's instruction. No retry, no change to the gate. All eight
locks checked unchanged on main. The other gates, push, Linux run, lab
restart and ticket closures are pending. No new batch or refactoring started.
The earlier Beads reads exported existing ticket changes into
`.beads/issues.jsonl`. They are uncommitted.

**lab-0ha and lab-52o item 2.** Merged main b9d31ebe into
`worktree-agent-a8078bf9732e69b50` at a7f710da. Only Beads and this ledger
changed. All eight source locks checked unchanged. The 21 December attempt has
been discarded. The evidence for this attempt is in the worktree under
`.evidence/gpt2-acceptance-2026-12-22/`. Both authored bundles matched the
recorded inventories. Opus prepared copies of the 7 December scripts and ran
nothing. The coordinator corrected the combined PORT and Python variables and
the case where no lab variables needed clearing. The web build and the real
one-update 124M trial passed, with four clean exit receipts, on loopback 8397.
The main run started at 10:11:53 UTC with a one-minute load of 3.35 and passed
at 10:29:57. All six fault stages, the 40-update replay, the older-copy and
deletion scenario, the Chromium spec and the runner's audit passed. Every
stage started below 8. The main workspace has 115 launches and 115 exit
receipts, including the forced exit. The report and independent review are
`reacceptance-2026-12-22.md` and `reacceptance-2026-12-22-independent-review.md`
beside the 7 December records. Confirmed with limits. The independent Codex
reviewer checked the three locks, the unreviewed reset change ab600df6 and
all 24,820 evidence hashes. They reconstructed the updates, clipping and
losses, all 56 merged projections and all 596,049,920 values in each GGUF.
They caught a rounding error in the merged maximum difference, corrected to
0.036804 before publication. The targeted server tests passed 154 of 154
and the documentation tests passed 30 of 30 on the branch.

**Extra Hub checks.** The first setup request got 403 because my script used
Starlette's default client name and the acceptance app requires an IP address
on loopback. The real loopback setup then started a second app in the spawned
reader because my Python script ran at import. That interrupted the dataset
build. Both processes exited. Kept both failures and their scripts. With the
entry point guarded, the real lab built two datasets from the repository's
loopback Hub fixture (20 Parquet rows, 18 training and two held back). GPT-2
refused the single split, which counts as one complete document. Chromium
showed why and kept Prepare disabled even with consent at 390 and 1280 px.
With ten notes added, a staged Hub job folder without an exit receipt blocked
preparation before any native launch. With the receipt it prepared 2,078 training
targets and 450 held-back targets. Run 8c130c386ad1 finished three updates.
The upstream service and the crash state were fixtures. No live Hub download
or real crash was tested. Browser plugin not available, used local Playwright.

**Evidence storage.** Cloned the seven workspaces into the worktree's evidence
folder. Five identical copies of the authored weights there use APFS clones of
the original. Checked the files in both trees against each original SHA-256
listing before removing the temporary duplicates. The archives have new inodes.
The pinned llama.cpp reader rebuilt in a separate clone. A disposable lab
verified the nine Qwen files. The real export test started with 10,687,033,344
bytes free and passed in 219.47 seconds. Both GGUFs passed 16 checks each.
Keep the worktree for this evidence and the independent scripts in its
`.evidence/independent-2026-12-22/`. About 2 GiB remained free after export.
The request to remove additional large scratch copies from the 20 and 21
December session is still open. Those copies have been left in place.

**Cleanup approved by the owner.** Removed 32 clean merged worktrees and their
branches, four inactive lab copies, the two stopped 21 December GPT-2 temporary
workspaces and nine older temporary duplicates after matching their file hashes
and directory listings against the kept archives. Kept the merged worktrees
holding the chat measurement (aaebd5303f2a462ac) and a live Claude process's
lock (a4f94ae88defae7ec).

## The run of 20 and 21 December 2026

On 20 December the owner asked for the small open tickets to be done and for the larger
pieces to be started, answered eight questions, and then said "Work all you can to
completion". This section is the state of that run; it is extended as the run goes on.

**The owner's answers of 20 December.** All four larger pieces are wanted: checkpoint
retention, the lesson on using a Hub model (lab-5rj.4), the refactoring audit (lab-hhq)
and a new project. Retention: "Can you test it or do it. I'll go with you", so the
try-out on a disposable copy was run by an agent. Downloads approved: the Qwen3 pilot
and MiniLM files, the recorder's images, and SAM 3 or a small stand-in. Hub rows: "new
datasets only". Which project and which locked-file edits: "You choose"; the coordinator
chose A fleet of machines (lab-166), and for the locked batch the token wording and
saving on Stop in chat tuning, not the merged supervisor. The prose under `exercises/`
and `examples/`: "yes, unlocked files". The try-out copy on port 8399: retired; the port
stays reserved.

**Merged, reviewed by a second agent, gates green on the Mac at dd1dc859.**

| Work | Merge | Build commits | Second review | Notes |
|---|---|---|---|---|
| lab-983, model-inspection leftovers | a6fd8d35 | 2d67485b, 5a1bf238, aa983f40, c73b9fb9, 6da2c9a8 | 0bca6bf6, 68b24adf | The four timeline routes stop opening saved steps when their request ends (`timeline_stopped`, 409). The chances panel falls back to the latest step that opens; that fallback was checked by unit test only. |
| Saved-file limits: the try-out's screen faults | 648bc452 | 325f6df2, 93f6316b, 8b862203, 8b0fd058 | 96d0737a | No server file changed. The feature's browser spec now runs on GitHub in its own step with `MODELLAB_E2E_RETENTION=1`. Chat says at once when the address names a step the run no longer has. |
| lab-ebu and lab-5dj, Datasets | e564d0b1 | e11ea52a, 9267b92d, 23304975 | fae283dc, 5395f069 | A ZIM title may hold U+200C or U+200D between visible characters; checked against every code point. `GET /api/limits` reports `datasets.upload_file_bytes`. Deferring the pasted-text count was measured and rejected. |
| lab-1tt and lab-bnc | 8873fd3b | e6f16f43, 8b30bffe, 4b7e1d7c, 8a5a7da6, 8b5ce7b6, 5f483fdc, 7585e5c2, 5556192e | 7dd7cbb0, 21fc21de, 26a3ee0f | The Courses "two runs" table had shown a learning rate of 0.0003 as 0. |
| lab-qxy, tests that failed only under load | 331fe4d2 | 78266aa0, bb348c2c, 7935d300, 01ab2b83, 978342b5, 6b126408, b2444c8c | 1521a28d, 20e0af93, a7a9bd65, fc57442a | Tests allow the continued-training proof 120 seconds; the lab keeps 20. Testing Library waits 2 seconds. Five focus moves happen once the change is drawn. |
| lab-ocx, the recorder's Prepare checked with a real run | 0d1240b5 | 1659e746, 2c345456, 2e216087, 4b2d113e | 3907a8c3, a0b888b4, a76ba648, b5f65796, 159e8047 | The reviewer checked no screen itself, only the stubbed specs. "For anything Docker has not cached" is not measured. The "Connects out" help no longer puts "Yes:" before every entry. |
| lab-6h8, states the reviews had not reached | dd1dc859 | 4d373937, 770a8eb8, 5943050b, 76eb41f7, cd634266, 9f7127a2, c129a026 | 57376d29, 2c218343, 01a63446 | Nine of twelve states reached. The desktop header no longer overflows while a run trains (`e2e/header-layout.spec.ts`). Low disk and sign-in were not walked again by the reviewer. |

**Merged, not reviewed by a second agent.**

- The token wording in the unlocked prose under `examples/` (2fcef147: 6da840aa) and one
  line of `docs/chat-by-hand.md` (9c61423d). The coordinator read the diff. `exercises/`
  had nothing to change. Saved field names such as `generated_pieces` are unchanged.
  Seven prose lines in five locked files under `examples/standard_tools` still say
  "piece" and wait for the locked batch.

**Done outside the repository.**

- The saved-file limits try-out, run by an agent on a disposable copy of the owner's data
  on port 18330: 22 steps, no safety fault; exactly the previewed files were removed
  (4 files, 561,446 bytes, on a new small run); every refusal held; the owner's `data/`
  was byte for byte the same before and after. Not tried: protection while a job uses a
  file, an unplugged or full drive, an interrupted removal, archive and restore, MPS or
  CUDA runs. The copy is in the session's scratch folder and can be deleted.
- The Qwen3 0.6B pilot (1,519,207,873 bytes, 9 files) and MiniLM (91,578,415 bytes,
  11 files) were fetched again at their pinned revisions into
  `~/.modellab-owner-lab/models/`, every file matching the pinned digests, and the MiniLM
  Python environment was rebuilt there (about 764 MB from PyPI). The lab's start script
  points at them. Nine server tests that skip without the files ran and passed with them.
  The four MiniLM export variables still point at cleared folders, so export stays off.
- The real embeddings rerun for lab-539 was not done: it needs the MiniLM export set-up
  (the Outpost checkout at its pinned commit with packages installed, the ONNX wheels and
  a tuned export).
- Three recorder images are in Docker on the owner's Mac (about 825 MB).

**The lesson on using a Hub model (lab-5rj.4), merged at 35a04b77.** "Use a model from
the Hub" at `/hub-model`, five steps: read CLIPSeg's card, read its example code line by
line, run it on a picture, run it yourself from Terminal, and the kinds of model there
are. CLIPSeg (`CIDAS/clipseg-rd64-refined`, pinned revision, 604.8 MB, fetched only when
the person presses) runs on the CPU in a sandboxed child with a 60-second deadline, a
3.5 GiB memory backstop and a 64 MiB write limit; step 3 runs only on a Mac with Apple
silicon and the optional `examples/hub_models` environment. SAM 3 is explained and not
run. Each of the eleven plan tasks was reviewed by a second agent, the last pass by a
whole-lesson review (a32375ad to e3910b5a); the fixes made by reviews were not themselves
reviewed again. A new source lock, `hub_models` (identity 4f9a6dfd…), covers the child,
the example, its environment and the limits; its record is
`runtime/hub_models/measurement.json`, 26 runs on the owner's Mac on 21 December,
measured again by a second agent with identical results. Every measured sentence on the
pages is generated from that record. Found on the way: the container image had not built
on `main` since 020d9647, because the web build type-checks a test that imports a server
fixture the Dockerfile did not copy; fixed in a32375ad, and the container test now counts
test files. Left: at 390 px the long command in step 4 wraps inside `--phrase`; a copied
model folder reads as "changed" because receipts record inode and modification time; the
free-memory check is 3.5 GiB where 2 GiB would do (changing it moves the lock); the lab
cannot make the one-time Terminal install for the person. The owner has not yet read the
lesson. A builder briefly (about a minute, 21 December) started a lab with a temporary
data folder on 127.0.0.1:8321 beside the owner's by setting `MODELLAB_PORT`, which the
lab does not read; the owner's lab and `data/` were not touched, and the owner was told.

**A fleet of machines (lab-166), merged at 7f1d3d14.** The first release: a control lab
adds machines by address and fleet key, sends a GPT run's settings (and its dataset and
tokeniser when the machine lacks them) after a screen that lists everything that would
leave, follows the run while its page is open and in view, stops it, keeps a copy, and
compares it honestly with a local run. Signed plain HTTP (HMAC-SHA256, a separate fleet
key, nonce and a 300-second window), not encrypted; the machine's routes exist only with
`MODELLAB_FLEET_PEER=1`, off by default. Fifteen plan tasks: 1 to 13 each built by one
agent and reviewed by a second as a security review; 14 (the end-to-end spec against a
fake machine process and a real machine lab) reviewed only within 15; 15, the
whole-feature review (fc72bd6d, e2b80416, 49a9683d, 31647575, 3b2a417d), attacked real
lab processes as each adversary in the design's threat table, re-derived the test vectors
from the design's text alone, and found no critical or high fault. Its verdict: safe to
merge and to run at home with fleet access off; safe to turn on at home when the machine
is reached over a trusted network or an SSH tunnel, its key is given only to control
labs the owner controls, and the owner accepts that a key holder can deny service to that
machine. Fixes made by reviews, including task 15's, were not themselves reviewed. After
the review the coordinator applied its ready patch bounding the text a received export
may state (86fc70f9; a 55 KB upload had built about 1 GB) and made the preview and the
guide say that the data's SHA-256 hashes are sent before the confirmation (8eeb0b24);
neither was reviewed again. The guide is `docs/concepts/a-fleet-of-machines.md`, its
example measured on the shared Mac on 21 December and re-measured by its reviewer.
Decisions taken for the owner, each reversible: a lab names itself "Model lab" to other
labs unless `MODELLAB_LAB_NAME` is set, never the host name; private data a machine lost
is never sent again without asking; removing a machine keeps the copies of its runs; a
`git archive` copy and the container report their commit. Open for the owner: received
tokenisers have no count limit or mark and attach to the owner's own datasets; sent runs
have no memory or size limit; stopped sent runs count against no limit; a slow DNS name
can stall lookups of machines added by name; the access token is recommended for a lab
that holds machine keys; whether non-private data may be resent (at most twice) without
asking. Also fixed on the way, a fault on `main` since 2 December: two local runs were
always drawn on separate loss charts under a false sentence, because
`matchedLossWindows` read `val` where runs record `validation`. Open ticket to write: the
guides' glossary auto-linker links common words in the wrong sense. A reviewer briefly
ran a test lab on all interfaces on port 18383 with a temporary data folder; the owner
was told.

**A regression from the fleet merge, found and fixed on 21 December.** The fleet added
`received_from` to `DatasetInfo`, and the source-locked `gpt2_preparation.py` (line 162)
compares a dataset's raw `info.json` with `asdict(info)`, so from 7f1d3d14 GPT-2
preparation refused every dataset stored before the merge. No test on `main` caught it;
the agent preparing the Hub rows branch did. Fixed without a locked edit or a migration:
the mark now lives in `datasets/<id>/received.json` (`datasets/received_mark.py`),
`DatasetInfo` has its pre-fleet fields, and `test_dataset_record_shape.py` pins them, with
a dataset made by the pre-fleet lab as a fixture (52663163, 68954df8, ab3016f6, 57c39879).
Reviewed by a second agent with eight datasets made by the code at 658a1609: all prepare
here and all are refused at 7f1d3d14. The review fixed a high fault in the fix itself: an
`info.json` carrying a `received_from` key was honoured as the mark, so a planted key let
any key holder delete the person's own dataset; the key is now ignored (55c04232); and a
linked dataset folder no longer counts as received (31e626da). Those two fixes were not
reviewed again. The owner's lab never ran a build between 7f1d3d14 and this fix. Left: a
crash between writing `received.json` and `info.json` leaves a folder only Delete lab data
clears, as for any build that crashes before its record.

**GitHub, later on 21 December.** The push of the fleet (6fd97314) failed on one spec,
`wide-text.spec.ts` (courses 2 and 3): it pressed Enter on a computed answer before the
lab had worked it out. The spec now waits for Check (310552da), and that push passed all
three jobs, the fleet specs among them.

**Saving on Stop in chat tuning (lab-0ha item 2), merged at e468a191.** An owner-approved
change to locked files. Built (2e10387b to eb8b5058), reviewed (aa6e6703, 0cf68dab),
measured on CPU and MPS on the owner's Mac on 21 December (705f9455, f89ff622, d65ff4e1)
and the measurement independently reviewed and accepted (fdc3c9ca, 14b8d53d, cd651ed8):
every save, restore and loss recomputed from the kept files, the 3 December digests
reproduced, one AdamW update reproduced bit for bit by hand. Locked files changed:
`chat_tuning/worker.py`, `tuning/chat_lesson_contract.py` and `tuning/chat_device_probe.py`
(the new history's digest, and a check that the history carries the stop-and-continue
evidence; the second goes beyond what the owner approved by name and the owner was told).
The recipe revision did not change. Identities: `chat_tuning` b5306db3…,
`chat_tuning_evaluator` 81c4500e…, `chat_tuning_device` ead872fb…, history 44be950a….
The report and the review are beside the 3 December files in
`2026-12-03-backlog-continuation/qwen-worker/` (an existing folder; named by hash in the
history); raw evidence is in the untracked `.evidence/chat-tuning-stop-save-2026-12-21/`
of the branch's worktree. No new eligibility review was made; the one of 3 December has
named older device and evaluator code since 7 December. Not yet seen: a device check on
CPU and MPS with the final history in a deployed lab. The measurement report says every
child exited 0, which is not true of the MPS comparison's base arm; the review records
it. Open, both older than this change: the second copy of every save under
`data/chat-tuning-jobs/`, and the MPS comparison losing its base arm's last case at the
64 KiB limit on error output (a fix needs a locked change to `chat_process.py`; asked of
the owner).

**GitHub, 21 December.** The push of the Hub lesson (ca1a0990) failed on Linux: a Hub
lesson test that needs Python 3.14 or later for a dataclass run outside a registered
module (the Mac's gates run 3.15, GitHub 3.13), a durable-agents test that read a run's
record before its first save, and the saved-file limits spec timing out once. The first
two were fixed in 2d4a461a, the whole server suite was run under Python 3.13 on the Mac
(6,983 passed), and the push of 2d4a461a passed all three jobs (run 50770702436). The
owner's lab was restarted on 2d4a461a from `~/.modellab-owner-lab/2d4a461a736f`.

**MiniLM export set-up.** A separate copy of the pinned Outpost commit and the export
environment are under `~/.modellab-owner-lab/` (5.6 GB); the start script's four export
variables point at them and take effect at the next restart. The real rerun for lab-539
still cannot complete: the repository pins three identities of 2 December that hold
timings and absolute paths and whose originals are gone; the owner decides whether the
pins move.

**Where the run stopped, 21 December (the owner asked to wrap up).** `main` is green on
the Mac and on GitHub and the owner's lab runs 9affe838. One piece is unfinished and NOT
on `main`: the rest of the locked batch, on branch `worktree-agent-a8078bf9732e69b50`
(worktree `.claude/worktrees/agent-a8078bf9732e69b50`). It holds Hub rows as documents
(lab-52o item 2), a knowledge source reading such a dataset by grouping rows, the locked
`gpt2_preparation.py` accepting the row rule, eight token-wording lines in locked example
files, the owner-approved `chat_ownership` line settling Hub lesson run folders (d79e3cdc,
moves only `gpt2_product`), the GPT-2 page marking one-document datasets (b8a4ce3e), and
Delete lab data answering "busy" before the prior-job guard (ab600df6, unreviewed);
everything else there was reviewed, the last review on 21 December. Its commit 13d19494
relocks `chat_export`, `gpt2_product` and `gpt2_tuning`, but the real acceptance that must
justify that relock was stopped a few minutes in, with no result. So the branch must not
be merged as it stands. To finish: run the real GPT-2 acceptance and the `chat_export`
re-confirmation from that worktree (the procedure is in the session's reports and follows
the 7 December one; scripts in the main checkout's
`.evidence/gpt2-acceptance-2026-12-07/scripts/`, to be copied, never run in place; the
authored bundles were restored to `/private/tmp/gpt2-fullsize-authored-v3` and
`/private/tmp/gpt2-product-development-authored`, which a reboot can clear; partial
evidence in the worktree's `.evidence/gpt2-acceptance-2026-12-21/` should be discarded),
then an independent review, then the merge. Open owner questions are in lab-cb9 (the
`chat_process.py` error-output limit for the MPS comparison; `hub_lesson/jobs.py` joining
the `gpt2_product` lock; five "piece" wordings in locked server files) and lab-cuo (limits
for a fleet machine). Not started: the refactoring audit (lab-hhq). Merged worktrees and
older lab copies under `~/.modellab-owner-lab/` are still on disk.

**Gates on the Mac, 21 December, with the received-mark fix merged.** Server 8,085 passed
and 44 skipped. Web 3,445 tests, typecheck and build clean. End to end 214 tests: 204
passed and 10 skipped; the saved-file limits spec on its own, 1 passed. Examples 629
passed and 9 skipped. Every lock unchanged. Nothing failed.

**Gates on the Mac, 21 December, at 7f1d3d14.** Server 8,067 passed, 44 skipped and 1
failed: `test_encoded.py::test_abandoned_queued_claim_releases_only_its_encoder_waiter`,
an older test that read an encoder job before it was registered; the test now waits for
it and passed five runs in a row. Web 3,445 tests, typecheck and build clean. End to end
214 tests: 204 passed and 10 skipped; the saved-file limits spec on its own, 1 passed.
Examples 629 passed and 9 skipped. Every lock unchanged. The real chat-tuning browser
spec with the Qwen model (`MODELLAB_QWEN_E2E=1`) passed on this commit, device check
included; an earlier run of it at a1ab589a under a load average near 40 timed out reading
a saved step back. (At e468a191: server 7,032 and 44; web 3,229; end to end 194 passed,
10 skipped and 1 failed under load, `model-targets.spec.ts`, which passed alone.) (At 35a04b77:
6,983 and 44; 3,224; 193 passed and 10 skipped; examples 610 and 9.) (At dd1dc859: 6,789 and 38; 3,004; 193.)

**Tickets.** Closed: lab-983, lab-1tt, lab-bnc, lab-ebu, lab-5dj, lab-qxy, lab-ocx.
lab-6h8 stays open for the Coding laboratory runner, a download's detail, live web and
Hub sources and the three guides that need model files. New: the Outpost search query
refuses joiners; the 20-second proof limit includes Python and PyTorch start-up; Chat
redraws per character; focus is lost when a pressed button is disabled.

**The owner's answers of 21 December.** Hub rows: "Fix both, then merge", so the locked
`fine_tuning/gpt2_preparation.py` joins the locked batch and a knowledge source is to read
a row-rule Hub dataset by grouping rows; the branch stays unmerged until both work. The
Hub lesson's crash guard: "Yes, add it", so the one-line `chat_ownership` change joins the
locked batch. The MiniLM export set-up: "Separate copy" of the pinned Outpost commit under
`~/.modellab-owner-lab`, the owner's Outpost folder only read. The fleet: "Yes, signed
HTTP" for the first release. The locked batch is therefore: the token wording, saving on
Stop in chat tuning, `gpt2_preparation.py` for the row rule and `chat_ownership` for Hub
run folders, then one fresh GPT-2 acceptance.

**GitHub and the lab.** The push of 41c5934f passed all three jobs on Linux (run
50699915735), including the new saved-file limits step. The owner's lab on port 8321 was
restarted on that commit on 21 December from `~/.modellab-owner-lab/41c5934f8084`, with the
start script pointing at the kept Qwen3 and MiniLM folders.

**For the owner.** Pressing Verify for the Qwen model in chat tuning (it copies about
1.5 GB into `data/`). Enrolling the real data folder for saved-file limits. The other
fleet design decisions listed in its design. Reading the teaching screens.

## The owner's answers of 19 December 2026, carried out

The owner answered ledger items 12 to 15 below on 19 December and the work was done the
same day and the next. `main` is at the commit that adds this section.

| Work | Build commits | Second review | Notes |
|---|---|---|---|
| "Token" for a tokeniser's unit, everywhere (item 12: "token everywhere") | 525cbaee: 5f0402e3, 3d9d0324, e27ec58a, e8c3d779, dae80b84, 253a2f51 | c51f7505, 40e0265a, 84dfbb26, 890635d5, 8338fe8c, 659ffc13, 41b7c7a1 | About 1,430 lines on screens, in courses, server messages and guides. The glossary, the first course step and the Tokenisers Try it box introduce a token as a piece of text. The review found a dropped style class on the Tiny laboratory's recipe boxes, one ordinary "piece by piece" changed by mistake, and every diagram label in the guides, which the sweep had missed. |
| README, `docs/CURRENT-STATE.md` and the guide heading "Where the expected next token comes from" | 59728a6a: adfd8a11, 18d1c7db, 0b5e8c2a | none | 54 README lines; every quoted button and heading checked against the source. |
| Deleting knowledge evidence checks what refers to it (item 13: "check and refuse") | 078333bd: e7e259b0 | 71a76665 | Both agents searched the server and the web app and found nothing outside `knowledge_bases/` that reads a snapshot, search receipt or answer attempt back, so there is nothing to refuse today. Course progress records which snapshot or search passed a step, but nothing reads it back, so it does not block deletion (as for tokenisers and runs). Three guard tests fail if such a reference is added. |
| A work limit on generation (item 14) | 924a7333: c8f13aa9, e5e999e5, fb7da7db, fcd07aa8; then, on the owner's two further answers, 281b89f9, c36382f6, 7605d85f, 705c435b, 382021c1, 046b51a3, 90ab6f59, e723a8f9, 88279632 | 1401e2ab, 62ff2d45, 0a9f16a9 | See below. |

**The generation limit, as decided.** The owner first answered "yes, same limit". Built
at 600 million, it cut a Medium run's chat reply and refused any chat past the model's
context, so the owner chose "limit Generate only"; then, shown that Explore on a Medium
run could not write one token past about 95 tokens of input, chose to raise the limit
so the lab's own presets fit. Result: on the lab's own GPT, `POST /api/generate`
(Explore and the lessons) refuses a request over an estimated 1.2 trillion
multiply-adds (HTTP 413, `generation_work_limit`), saying how many tokens fit. The
figure is the Medium preset's worst case (500 new tokens past its 256-token context,
without the cache, at the tokenisers' vocabulary cap of 8,192: 1,179,648,000,000)
rounded up; the owner was told "about 900 billion", which was the figure for a small
vocabulary. One case passes it on a preset: a Medium run on a character tokeniser with
more than 8,743 distinct characters. The microscope, Runs scoring and the Knowledge lab
keep 600 million. Chat, `/v1/chat/completions` and course chat replies keep to no limit.
GPT-2, Qwen and plug-in kinds on `/api/generate` are not estimated. Course 1's
reply-budget step is unchanged (500 and 100 tokens).

**Not reviewed by a second agent:** the README and current-state row above; the
reviewers' own fix commits; bb7fef28 (the Knowledge lab's line after a deletion); and
the coordinator's resolution of one merge conflict in `ChatView.tsx` (the Chat help
sentence keeps both the limit's reason and the token wording).

**Gates on the owner's Mac, 20 December 2026, at 924a7333:** server 6,773 passed, 38
skipped (5 minutes 19 seconds); web 2,943 passed in 239 files, typecheck and build
passed; end to end 192 tests, 182 passed and 10 skipped (9.7 minutes). The examples
suite was not run: nothing under `examples/` and no source lock changed
(`scripts/relock.py --check`: every lock unchanged). Two earlier full runs that day
overlapped with agents' own test runs and with another project's browser tests; their
failures were timeouts and every one passed when run again alone.

**GitHub and the lab:** the push of 4fa21d38, which has all of this work, passed all
three jobs on Linux (run 50677573808). The owner's lab on port 8321 was restarted on
that commit on 20 December from `~/.modellab-owner-lab/4fa21d388a71`, with the same
settings; nothing was busy in it, and the same seven runs are listed.

**Still for the owner from this work:** the messages that say "token piece" inside
source-locked files (`gpt2_contracts.py`, `gpt2_comparison.py`,
`chat_lesson_contract.py`, `examples/standard_tools/gpt2_product/comparison.py`) need
the owner's approval and a fresh acceptance to reword; the prose under `exercises/` and
`examples/` was not swept.

## Run of 18 and 19 December 2026

One coordinating agent worked through what the ledger and the tickets still listed.
Each piece of work was built by one agent in its own worktree, reviewed by a second
agent that had not written it (who fixed what it found, test-first, on the same
branch), and then merged into `main`. The owner was away for the run; the decisions
taken for them are listed below so they can be reversed.

### State at the end of this run

- **On `main`:** fourteen pieces of work, each merged after its second review, and
  three document merges, ending at fc5efe27; then this final tidy (this ledger,
  `AGENTS.md` and the tickets only), pushed to `origin/main`. What the lab does is in `docs/CURRENT-STATE.md` (dated 19
  December); the README describes each screen.
- **GitHub:** the push of 5572a4db (18 December, before this run's work) failed its
  Server job on one timing test, fixed in 08b5521f. The push of 08a807e7 (19 December,
  ten merges) passed all three jobs (run 50419029131), the first green run on Linux
  since 7 December. The push of e85b12d0 (eleven merges) then failed End to end on one
  test, `ngram.spec.ts`: after a saved count model was deleted, focus was on nothing. That
  is a race the slower runner exposed, fixed in the commit after this ledger entry was
  first written (see "Not reviewed" below). The push of f7285703, which has
  all of this run's code, passed all three jobs (run 50430920928). The push after it
  (7ee5cce2), which changed only this ledger and the ticket export, failed the Web job on
  one test (run 50432550881): after a document snapshot was deleted from its own address,
  the Knowledge lab drew the line saying what went twice, once on the page being left
  and once on the page arrived at, and the test held the first while focus was on the
  second. Fixed in bb7fef28 (see "Not reviewed" below), whose push passed all three
  jobs (run 50467182092).
- **Last full gate runs on the owner's Mac, 19 December 2026, at fc5efe27:**
  server 6,739 passed, 38 skipped (4 minutes 36 seconds); web 2,939 passed in 239 files
  (2,940 with the N-gram focus test added after that run),
  typecheck and build passed; end to end 191 tests, 181 passed and 10 skipped without
  optional prerequisites (9.4 minutes); examples 610 passed, 9 skipped. `scripts/relock.py --check` reports every lock unchanged; GPT-2 product
  identity `672f2ad3…`. No source-locked file was edited in this run.
- **Deployed:** the owner's lab on port 8321 runs commit bb7fef28 since 19 December
  2026, restarted by the coordinator after the owner said the old one could be stopped.
  The old one had run since 7 December from a copy under `/private/tmp`; macOS had
  since cleared that folder, so it answered every page with "The web app has not been
  built yet". Nothing was running in it (seven runs, all finished or stopped). The new
  one runs from a copy of the commit in `~/.modellab-owner-lab/bb7fef286048`, outside the
  temporary area, started by `~/.modellab-owner-lab/start.sh bb7fef286048` with the old
  lab's settings (local network on 192.168.1.232, no access token, the coding runner,
  the owner's real `data/`); its output is in `~/.modellab-owner-lab/lab.log`. After the
  restart the page and its script load, the same seven runs are listed and nothing is
  busy. Four of the old settings name folders under `/private/tmp` that are gone (the
  Qwen3 pilot's model, the MiniLM reader's files, the MiniLM export's worker and its
  selection file); they were kept as they were, so those optional features say what is
  missing. No agent wrote to the owner's `data/` beyond what the lab does when it
  starts. The try-out copy on 8399 is not running and was not started.
- **Courses:** 128 steps; 95 hands-on and 33 text with a quiz (31 and 4, 30 and 11, 34
  and 18), recounted from `web/src/content/courses/` by the builder, the reviewer and
  the documents agent. Each remaining text step has a recorded reason in the courses
  design ("Third hands-on pass").
- **Tickets after this run:** 50 open, 10 in progress, 466 closed. Closed: lab-15p,
  lab-n6o, lab-wwg, lab-hhq.4, lab-dvd, lab-sf8.22 and lab-12e. Thirteen small tickets
  were opened for what the reviews left: lab-5dj, lab-wxd, lab-6se, lab-ebu, lab-cr4,
  lab-qxy, lab-ocx, lab-bnc, lab-8hv, lab-983, lab-1tt, lab-6h8 and lab-826.

### What was merged

| Work | Merge and builder commits | Second review | What it changed |
| --- | --- | --- | --- |
| Hub files reused by Datasets; confined-writes profile for the embeddings rerun (lab-52o, lab-539) | 0c0ea8bd, a6b5b7f8, 4a10e0a6 | e6660a58, d66c6c7b, f898d2bb | A Hugging Face file already fetched on the Downloads page is reused after its size, plan SHA-256 and unchanged state are checked, and is claimed while read; otherwise Datasets fetches as before. The confined profile exists but `_CONFINE_WRITES = False` until a real rerun passes on a Mac with the MiniLM files (`MODELLAB_TEST_REAL_CONFINED_RERUN=1`). |
| Dataset limits and truth-review items (lab-15p; lab-12e items 1 to 4 and 7) | 89725afe, 36ce8f89, 37624550, 3d0cc451 | d6c08747 | ZIM article and title counts, title length and pasted-text limits are one definition (`datasets/limits.py`, `GET /api/limits`); Stop on a GPT-2 run no longer stops a queued comparison instead. |
| Deletion of runs, a run's snapshots and recorder sessions through the shared preview (lab-wwg, lab-hhq.4) | c55140b5: 225503e1, 9054929c, fbd59118 | 7b2a8075, d3949227 | The direct `DELETE` routes are gone. A run folder that is a link is refused; queued and running runs answer `deletion_busy`. |
| Retention try-out script and the whole-feature review (lab-g3c.11) | f01594c0: 63aadffc, c571858f, e64c7e62, 55f6ea7f | 9a402a77, 9dab17e1, ae379331, 2977be24, aa3adc56 | `scripts/retention-tryout.sh` copies a data folder and enrols only the copy (port 18330). The review tried and found no way to a wrong deletion; not checkable here: Linux `cp`, `du`, `df` and ACLs, real MPS or CUDA runs, a drive unplugged mid-removal, power loss. |
| Server suite speed (lab-n6o) | 0d360d9b: 8e04b63b, a228dcbc | 2c9d9542, f854da81, 5398adf7, a07515e6, 79d20e42, 78f53dbf | Dataset-reading children no longer import PyTorch (child import 1.16 to 1.21 s down to 0.28 to 0.41 s); several load-sensitive waits made event-based or longer. |
| Courses, eleven steps made hands-on (lab-dvd) | 7d8a99ab: 13aec628, 0f81705d, 30987de4, 4856ff2a | 0a757ad1, b8ed50a3, ffb51863, e81c8f8b, 4a527403 | New routes `/api/courses/agent-request`, `chat-reply`, `rag-input`; `every_cosine` in meaning scores. The review fixed a reveal that drew a conclusion a 16-token run does not support. |
| Beginner leftovers (lab-sf8.22; lab-12e item 6 was already done in 8997bbaf) | 59952c93, 9c4ea51c, 09d8548c, 7627e77d, f70384b0, 0547ef4b, 9fd423f0, ed593dce, f84b0016, 5fdb3753 | b05db31f, 5a24a25b, f643b7eb, 593815a7, f2fbc57c, e05f3ddd, a1639715 | Names instead of hex ids in pickers and lessons; the Knowledge reply budget lowers itself under the 600-million multiply-add limit and records `output_lowered_from`. |
| The starting save is always kept (retention review finding 5) | 0e8c186a: f625946d, 8ea71a26, 77751b37 | cd85be1c | See the decisions below. Guards unchanged; 400,000 planner cases compared by the reviewer. The try-out script checks free space across volumes and pauses downloads waiting in the copy. |
| Deletion of Outpost chat case sets and comparisons, knowledge evidence and own Qwen example sets through the shared preview (lab-wwg, lab-hhq.4) | 736a9fbc: d255e55b, 5664aae6, 5dc5b5fc, 38db3ae0 | b35809f9, 13ed2a5b | Only Delete lab data and checkpoint retention keep their own confirmation, on purpose. |
| Courses, last two conversions (lab-dvd) | 08a807e7: e1105044, 180228f7, 68768bc8, 49637fd5 | 196fdaf4, 8593bb86 | Course 1's "Reading limit and writing limit" and "Seeing further back" run on the learner's own tokeniser and model. The review fixed a window said to hold more characters than the sample has. |
| Teaching review, learning and supporting pages (lab-sf8.13.10.2) | e85b12d0: e58eba4b, 4275ea9a, a4ef59b6, 90d19dfe, dc41f61a, 08edc684 | 97f37958, a132b1d3, d48bf41a, ba49adb4, 7a4b9b2b | 58 states recorded, 36 met as found. Every snippet in 19 guides was run as written; a guide no longer gives the owner's LAN address as everyone's. |
| Teaching review, data and retrieval screens (lab-12e item 8) | ee18bd3c: af58af1a, 763c27b5, ad97cc44, f8cdb98e, 00aec116, a116fcda, 3ac979e6, 38f76768 | c2b09f73, 970fbe09, 5cc8d637, 881337a1, 958c162d, f823167f, 994a3e39, 8b5696cf, 90a880f0 | 30 states observed, 15 met as found. An untouched Context policy falls back to "Keep newest tokens when full" on the lab's own GPT and records `window_policy_changed_from`; the review fixed the case where only the passages failed to fit. Datasets sources and Knowledge stage 3 laid out compactly. |
| Teaching review, model-inspection screens (lab-12e item 8, lab-g3c) | 384d6c1c: 21913ba0, a381e161, 747ee63e, 52660867, 9bb53d9c, db22e079, b5a6ee31, 287d509a, bddf37d0, 63911594, de4406b5, c6615e80, 79d7ceb9, 061a33a2, b8256dc8, 6d85ff8a | 37eef67f, e1d22f75, a3b64c42, fc1714ca, 5b1db417, 60cd4c20 | 25 states observed, 16 met as found. New route `POST /api/runs/{id}/timeline/chances` and the "Next-token chances" panel; saves recorded but no longer on disk are labelled; the Microscope debugger is laid out compactly. The review fixed deleted snapshots being listed as lost checkpoints. |
| Learning path, Follow, Map, phone header, Tiny laboratory address, guides (lab-sf8.2, lab-sf8.12) | 0955c52c: 1b68cf05, 4234a6c5, 3abd32a3, 65a6278a, ee44983a, 93c83af2, 22e884e2, b84b5934, d3de1ded, dda726a1, 454b10b7 | 8c4e2d40, e03003a0, 3478f318, 88333ac0, ccaae8e4, 9829cb04, 305351b7, eaf82e88, 7831d79a | Follow's 18 stages show the selected example's own values going in and coming out; eight lessons carry a worked example from the built-in sample, labelled as an illustration (`sampleWalk.json`, recomputed by `test_sample_walk.py`); twelve generic box-and-arrow flows removed, each with a reason. The review fixed a phone header fold that hid "Network mode" and "Server not answering". |
| README, `docs/CURRENT-STATE.md`, `docs/learning-path.md` | 16a82748 and two later merges: aa07fa04, a771cc6a, cbef8e7f, 28c64aa9, 68318a4d, 0681bd60, e4b53808 | none | Brought up to date with the rows above; each fact checked in the code by the agent that wrote it. |

The teaching reviews' state tables (one row per screen state, with what was seen) and
their screenshots were working files in the session's scratch folder and are not kept
in the repository; the counts and what was left are in `docs/CURRENT-STATE.md`,
"Teaching coverage".

### Not reviewed by a second agent

- **The coordinator's own commits:** 08b5521f (a dataset route's timing test compares
  with the fetch limit, not a fixed half second); f676e3f2 (product code: a neuron-index
  build asked for while the last one only has its announcement left waits up to five
  seconds instead of refusing as busy; found by the full suite); ea27f5c2 (the GPT-2
  comparison watchdog test releases its stand-in watchdog only after the exit was
  judged; a test file, not locked); 32159e9d (an end-to-end spec expected a run's full
  id where the lesson now gives its short id); dd8fb804 (four sentences and one
  allowlist reason); e3fd5490 (nine tests that compared the metrics route's whole reply
  now state what the run reported saving); 909f3532 (a test-only variable described;
  the Chat context spec counts the walkthrough's one read of the tokeniser's vocabulary
  separately, a judgement that the read is wanted); and the N-gram lab's focus after a
  deletion (`NgramLab.tsx`: the saved-model choice takes focus once the deleted model
  has left the screen, not on the next frame). That last fix could not be made to fail
  first in the unit harness, which redraws in one step; the end-to-end spec passed three
  times on the Mac after it. Last, the Knowledge lab's line after a deletion
  (`KnowledgeScreen.tsx`: on leaving a deleted copy's own address the line is drawn
  once, by the page arrived at; the test, which now counts the lines drawn, failed
  first with two). 055cf70b (Outpost chat no longer asks for a deleted case set) was
  read by the data-screens reviewer, who kept it in place of the branch's own fix.
- **Every reviewer's own fix commits** (the "Second review" column above). Each was
  written test-first and its tests pass, but no third agent read them.
- **The documents row** above.
- **The decision about the starting save**, below, is the coordinator's, not the
  owner's.

### Found by the full gate runs in this run

- At six merges: `test_neurons.py::test_deleting_snapshots_or_rewinding_removes_the_
  indexes_of_steps_that_are_gone` failed on a real race, fixed in f676e3f2.
- At nine merges (server 6,727 passed, 38 skipped, 1 failed; web 2,851 passed; end to
  end 179 passed, 10 skipped, 2 failed): the GPT-2 comparison watchdog test (a race in
  the test, ea27f5c2); `learning-journey.spec.ts` (out of date since f70384b0, 32159e9d);
  `outpost-chat.spec.ts` (a real 404 after deleting a case set, 055cf70b).
- At the last work merge (server 6,729 passed, 38 skipped, 10 failed; web 2,939 passed;
  end to end 180 passed, 10 skipped, 1 failed): nine tests compared the metrics route's
  whole reply, which gained `saved` in db22e079 (e3fd5490); a new test-only variable was
  not described; `context-trace.spec.ts` counted the Chat walkthrough's new read of the
  tokeniser's vocabulary (both 909f3532). Neither the builder nor the reviewer of that
  branch had run those files. The run after these fixes is the one recorded above.
- Tests seen to fail only while several agents loaded the Mac, and passing alone:
  the retention continued-training proof tests (the product's 20-second limit,
  deliberately unchanged), `MicroscopeScreen.test.tsx` and `KnowledgeScreen.test.tsx`
  (one-second waits), Chat's "keeps the server's last full UTF-8 decode after Stop",
  and `engineering-patterns.spec.ts` when `courses.spec.ts` had written to the same
  data folder first in a hand-picked subset. These are
  ticket lab-qxy.
- The pinned Playwright browser (`chromium_headless_shell-1243`) is not installed on the
  Mac; 1255 is. End-to-end runs here used a temporary, uncommitted config naming the
  installed browser. GitHub installs the pinned one.

### Decisions taken for the owner in this run (each can be reversed)

1. **The starting save (step 0) is always kept by checkpoint retention.** The review
   found the preview could name checkpoint 0 while the guard refuses to remove it. The
   guard was left as it is and the planner, screen, guide and plan step 10 were made to
   agree; the "Keep the starting save" checkbox is gone. For a limit recorded earlier
   with that box cleared, the byte budget is now spent differently, so a newer save can
   be offered for removal in place of step 0 (2,021 of 200,000 generated cases); it is
   still previewed and confirmed.
2. **One document per Hub split, not per row** (lab-52o item 2), stays. If rows should
   be documents, it needs a new recorded split rule that holds back whole rows.
3. **Lazy PyTorch import** is done through a small proxy in `hardware.py`, kept because
   six functions there use torch.
4. **The before-and-after lesson phrase stays in the browser tab's storage**, not the
   address, because it is text the learner typed and an address is kept in history and
   copied.
5. **The Knowledge fallback applies only to the lab's own GPT and only while the person
   has not touched Context policy.**

### Decisions waiting for the owner

Items 1 to 8 of the list of 7 December below still stand. Added by this run:

9. **The try-out copy on 8399.** The lab on 8321 was updated on 19 December (see
   "Deployed" above). The try-out copy is not running; say if it is wanted again. Also
   for the owner: the Qwen3 pilot's model and the MiniLM reader and export files were
   under `/private/tmp` and macOS has cleared them, so they need fetching again, to a
   folder that is kept, before those optional features work.
10. **Try checkpoint retention on a copy:** `PORT=18330 scripts/retention-tryout.sh`,
    then the guide's steps. The retention tickets (lab-g3c.11.2, .3, .8, .9) ask for the
    owner's fresh authorisation and for tests on real storage (a drive unplugged, a full
    disk) that this Mac could only stand in for; they stay open.
11. **Turn on confined writes for the embeddings rerun** (lab-539) after one real rerun
    on a Mac with the MiniLM files.
12. **"Piece" or "token":** answered ("token everywhere") and done; see the section
    above this run's.
13. **Should deleting knowledge evidence check other features that name it:** answered
    ("check and refuse") and checked: nothing does; see the section above this run's.
14. **A work limit on `/api/chat` and `/api/generate`:** answered and done:
    generation has its own limit of 1.2 trillion, Chat none; see the section above
    this run's.
15. **Playwright's pinned browser:** answered on 19 December ("install the pinned
    browser"); build 1243 is installed on the Mac and local end-to-end runs need no
    temporary config. The owner also answered items 12 ("token everywhere"), 13 ("check
    and refuse") and 14 ("yes, same limit") that day; that work is recorded when merged.
16. **Close the teaching epics?** lab-sf8, lab-sf8.2, lab-sf8.12, lab-sf8.13,
    lab-sf8.13.10, lab-sf8.13.10.2, lab-3uy, lab-djc, lab-lsz and lab-g3c each ask for
    the owner's own reading of the screens ("comprehension feedback"). Three review
    groups observed 113 screen states and fixed what they found; what is left is listed
    in `docs/CURRENT-STATE.md`. They are left open with a comment.
17. **Recorder help text while a preparation runs** was not checked: a real Prepare can
    download images.

### Not started, and why

- GPT-2 activation and Import into Ollama: the owner's steps (items 1 and 2 below).
- lab-0ha (saving on Stop in the chat lesson and the other locked-file changes): needs
  the owner's approval and a fresh acceptance.
- lab-5rj.4 (SAM 3): a new download and the owner's choice.
- lab-mn5 (NVIDIA metrics) and lab-166 (a fleet of machines): no such hardware here.
- lab-7va (accelerator weight-update measurements): needs real accelerator runs and
  very likely `training/worker.py`, which is locked.
- lab-xtv (model and optimiser disk offload): needs a design first.
- lab-hhq.5 to .24 (refactors): the owner said to do these when next touching the code.
- lab-4gh, lab-6t3 (later projects): not begun.

## State at the end of the run, 7 December 2026

- **On `main`:** everything, at 6b26fb81 (Merge finish/handson2), pushed to
  `origin/main`, then this final tidy (documents and beads only). What the lab does is in
  `docs/CURRENT-STATE.md`; the README describes each screen.
- **GitHub, push of 6b26fb81** (`gh api …/commits/6b26fb81/check-runs`, read at about
  06:30 UTC on 7 December): Web (Vitest, typecheck, build) passed; Server (pytest) and
  End to end (Playwright) were still running. Look there for the result.
- **Last full gate runs on the owner's Mac, 7 December 2026:** web 2,806 passed; server
  6,598 passed, 37 skipped (about 6 minutes); end to end 181 tests, 171 passed and 10
  skipped (about 11 minutes); examples 610 passed, 9 skipped. `scripts/relock.py --check`
  reports every lock unchanged; GPT-2 product identity `672f2ad3…`.
- **Deployed:** this ledger records no deployment. No agent in this run touched the
  owner's lab on port 8321, the try-out copy on 8399, or the owner's `data/`.
- **GPT-2 fine-tuning:** accepted against identity
  `672f2ad3948f6c3b457c5858decc25ffe0a64b274a381a22e73cd35172210346` and confirmed with
  limits by an independent review, both on 7 December; not activated (the owner's step).
- **Courses:** 3 courses, 18 lessons, 128 steps (35, 41, 52), counted from
  `web/src/content/courses/` at 6b26fb81. 82 are hands-on (a live view of the person's
  lab, an answer the lab works out from it, a prediction the lab then shows, a do-it the
  server checks, or a try-it); 46 are text with a quiz (choose, several, order, or a
  fixed number or word): 9, 12 and 25.
- **Tickets after this tidy:** 45 open, 10 in progress, 458 closed. The work above is
  ticket lab-x4r; the remaining text-with-a-quiz course steps, listed by lesson, are
  lab-dvd.

## Not reviewed by a second agent

The original seventeen rows have been reviewed by Codex on 7 December 2026;
coverage, fixes and verification limits are recorded below. No item remains in this
review queue; `lab-x4r` is closed. The owner decisions remain separate.

## Independent review of the finishing run, 7 December 2026 (lab-x4r)

Reviewed the source at `848d494d` and the changes listed below. Three separate
reviewers covered training/export, courses, and feature follow-ups; the coordinating
reviewer checked shared design, Guides, dataset measurement, test infrastructure and
the final tidy. The course/focus fixes were then checked by a reviewer who did not
write them; the Outpost cancellation fix was checked by both the coordinator and that
reviewer. The browser regression uses a controlled job response and starts no training.

| Work | Commits | Review outcome |
| --- | --- | --- |
| Codex's queue-replacement proof result; browser gate logs (Codex's root agent only); source release acceptance (describes an older identity) | `2026-12-03-local-gpt2/product-fault-acceptance/queue-proof/`, `product-e2e-verification/`, `product-release-acceptance/` | Historical evidence checked; hashes and reported outcomes agree. Old acceptance does not activate current source. |
| Server suite speed | 6a094d8, aa5538c, ba34ecc | Worker selection and exclusive serial lock reviewed; no defect found. |
| Dataset build reports after a clock step | a6ea040 | Owned-child identity and clock-step regression reviewed; no defect found. |
| Outpost chat through the lab: the 13 review fixes were not re-reviewed (row "lab-5rj.5 review fixes"; the closing row records no re-review) | on `finish/outpost-chat`, merged e5dd997 to 4200791 | Review fixes checked; adjacent final-stream cancellation defect found and fixed. |
| Design pass | e1f3050 through b7195c4 | All ten design commits reviewed against current tokens and shared styles; no code defect found. |
| lab-lsz.5: the durable-steps lesson, the real-work guide and the Airflow example had no check of their own | (in the lab-lsz.5 merge) | Journal, replay, keyed write, plain Python pipeline and DAG wrapper reviewed; Airflow itself not installed. |
| Phone-width guard; Guides page speed (no review recorded) | a6658769, c7f63e0a, 1101bf61; 6c0072d6, 172338cf | Width guards, title parsing, lazy routes and source reader reviewed; no defect found. |
| First-wave follow-ups the review named only in passing or not at all | dcb1ac38, 71e591d6, 08a9f26a, 1632a9a0, 86488a03, 21e497ff | All six named follow-ups inspected; no defect found. |
| finish/notes' later commits (no report found); the integrator's commits after the third wave | 76658733 to 4caa4a1f; 797ada37, 79a0944d, 62c31a39, 9c80acd5, 5b420127, cdf989c2, 2eab2e86 | Notes and integrator changes reviewed; completion taking focus from another control found and fixed. |
| The integrator's commits after the export merge | f511217d, 5001b793, e6ef8881, 621e3c32, b12dea18 | All five export follow-ups inspected; no defect found. |
| The courses reconciliation after the two reviews | 34ab178e to e1ab3e9e | Progress, freshness, selection and computed answers reviewed; no defect found in this group. |
| Courses hands-on pass (finish/handson) | 538bdfd0 to 0aebc9a4 (12 commits), merged 35625b40 | All twelve hands-on commits reviewed; AdamW explanation and lost focus after one-update replay corrected. |
| Courses commits on `main` between merges (no review recorded) | bea009c4, bc1325a5 | Both commits reviewed; no defect found. |
| Locked batch: the reviewers' own fixes, and the integrator's commits after the merge | 321b5dd9, b5a07c28, 943f3ad7, b22b00b1; 785540b7, 24ce63d5, 0cb33446, 9be939ae, a635f6a2; fa2efe99, 85458e55, 79a50254, 1a6bc528, df69e78a | All fourteen named locked-batch follow-ups reviewed; no confirmed defect, no locked file changed. |
| The acceptance review's own runner fix | f736f0c3 | Runner checks reviewed; no defect found. No fresh acceptance run. |
| finish/handson2: fixes the three reviewers made themselves | da7a30d9, edc3aa57, 87f8af3d; 67317a64, d2460e44; 9981b7ec, 0bf230b0, 89836a4d, 71a00cc3, 339e5dc8 | All ten named fixes reviewed; adjacent single-passage try-step completion defect fixed. |
| The original final tidy (documents, AGENTS.md, beads) | 6b26fb81..848d494d | Final documentation/beads changes checked; current acceptance report hashes verified. |

**Findings and fixes.** A comparison stopped during its final Outpost response was
saved as complete: it now saves the partial reply/evidence and settles as stopped,
with API regressions both with and without warm-up. A one-passage word-search try
step had no route to completion: successful explicit scoring now completes it;
multiple passages still need the prediction and reveal. The one-update lesson now
explains AdamW's earlier gradients and weight decay and does not infer overshoot from
a higher loss. Learn or look up now leaves focus on another control when a job ends,
while restoring focus if the disappearing Stop button left it on the page body.
One real update had the same focus-loss problem: its result now focuses the part
label when focus was lost, so the next Tab reaches Next part instead of starting
again at navigation. A separate reviewer confirmed this fix and its tests.
Behaviour regressions were observed failing before the fixes and passing afterwards;
the prose correction has no wording-only test.

**Fix commits on `main`.** `e5adbb11` (Outpost final-stream cancellation),
`8a1230d9` (course completion, AdamW explanation and one-update focus), and
`19b581ad` (comparison completion focus). All were independently reviewed and
verified before commit. This review does not push or deploy them.

**GitHub gates checked separately.** The earlier run on `6b26fb81` was cancelled.
The replacement on `848d494d`, [Gates run 47764226749](https://github.com/tyleruk2000/outpost-model-/actions/runs/47764226749),
completed successfully: Server, Web and End to end. This is the pre-review source,
not a claim that the fixes below have been pushed.

**Local verification.** The final server gate (`server/.venv/bin/python -m pytest`) passed
6,600 tests and skipped 37. The final web suite passed 2,810 tests. Its first typecheck
found an unsupported `exact` option in the new Testing Library test; removing that
option preserved the exact string-name match, the affected 26 tests passed again,
and typecheck/build passed. The focused browser run passed all nine course and
Learn-or-look-up tests, including the two new completion-focus paths and the real
one-update replay. The full final browser gate passed 173 tests and skipped 10
(183 total, 10.5 minutes), then shut down its disposable server. The documentation
and Guides checks passed all 32 tests. The pre-fix server gate
passed 6,598 and skipped 37. The acceptance-runner tests passed all 32 with local socket permission.
The initial restricted training/export run passed 75 tests but could not run four
child-process checks (`psutil`/macOS `sysctl` denied); its acceptance-runner check
passed 31 with one localhost-bind denial. These are recorded as environment limits,
not green runs; the permitted server and acceptance-runner runs supersede them.
Targeted review runs included
71 training/export web tests, 223 feature-follow-up server tests, 45 course server
tests and 246 course web tests; these overlap the full suites and are not added to
their totals. The Airflow plain Python tests passed 2 and skipped 1 because Airflow
is absent. The final-stream regression module passed 33 tests. All seven source locks
were unchanged; the current GPT-2 acceptance and review hashes match those recorded
under the owner's decisions. Guides at 390 px/light and Train at 1440 px/dark
were spot-checked in Chromium on the disposable test server: meaningful headings,
no page overflow, no page errors; screenshots in `/tmp/lab-x4r-guides-phone.png` and
`/tmp/lab-x4r-train-desktop.png` are local, uncommitted evidence, not a whole-app
visual audit.

**Limits.** Code review and automated checks do not repeat the historical training
measurements, numerical acceptance, CPU/MPS eligibility, live Ollama import, Docker
build, external-source quotation audit or live Airflow scheduling. Archived browser
receipts match all six hashes; the queue proof matches all thirteen retained files,
with its removed `fix.patch` accounted for by the earlier cleanup. Historical source
acceptance names obsolete `3907d24a…`; reviewing it does not accept or activate today's
source. Local browser setup initially lacked Playwright's pinned headless shell
(revision 1243); verification uses already installed revision 1255 through a temporary
configuration (`pnpm --dir e2e exec playwright test --config
/tmp/lab-x4r-playwright.config.mts --trace off`), with the existing disposable-data
and protected-port checks. One
attempt overlapped the web build and lost the served index temporarily; it is not
counted as a product regression or a passing run. A subsequent browser run passed
75 tests, skipped 8 and stopped on the new focus test
(`learn-lookup.spec.ts`, preserves another control's focus): its guide-link locator
matched two legitimate links. It now selects the top link; this was a test-selector
defect, not a failure of the focus fix. The first temporary configuration also needed
an `.mts` extension to match the project's ES module imports. No owner data, protected lab port,
source lock, model activation or Ollama store is changed by this review.

## Decisions waiting for the owner

1. **Activate GPT-2 fine-tuning.** Cite identity
   `672f2ad3948f6c3b457c5858decc25ffe0a64b274a381a22e73cd35172210346`, the report
   `docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-07-recipe-v2.md`
   (SHA-256 `55298f29a0e3473e103d3b13656f18c6207af870ba8b26977b4350f89d9c5eef`, with
   the review's appended correction) and its review
   `reacceptance-2026-12-07-recipe-v2-independent-review.md` (SHA-256
   `417b2a4c931aaf1b2cbb6f9836c4d12da34b04c51f8235ddb1197ee6436e7392`). The steps are in
   `docs/fine-tune-your-model.md`. Older reports name older identities.
2. **Press Import into Ollama once** against your own Ollama store; it was verified only
   against a separate temporary Ollama and with fakes.
3. **Explore and a private prompt in its address:** whether Explore should strip it, as
   the Microscope now does.
4. **The access token on the home network:** whether network mode should require it (it
   is off, as authorised earlier).
5. **Course 3's approval do-it:** whether it should count only a run made in that lesson
   (today any passed browser-agent run counts, as for course 3's build step that asks for
   a saved word search).
6. **Saving on Stop in the chat lesson:** it needs a new recipe revision, re-measured CPU
   and MPS runs, a new numerical history with an independent review and a new
   eligibility review (lab-0ha).
7. **SAM 3** (using a model from the Hub through its card and example code, lab-5rj.4):
   not started.
8. Earlier and still open: whether a private embedding corpus's passage list should need
   the agreement (`docs/CURRENT-STATE.md`), and the five retention decisions in
   `docs/superpowers/plans/2026-12-06-checkpoint-retention-completion.md`.

## Where evidence is kept

- `.evidence/` (git-ignored, about 10 GB on the owner's Mac): `gpt2-acceptance-2026-12-07/`
  (5.0 GB, MANIFEST.sha256 41b5aad2…), `gpt2-acceptance-2026-12-06-previous/` (5.2 GB) and
  `gpt2-acceptance-2026-12-07-independent-review/` (100 KB). Never committed.
- Reports with recorded hashes, committed: `docs/superpowers/handoff/2026-12-03-local-gpt2/`.
- Also added under `docs/superpowers/handoff/` during this run and not named in a row
  until now: `2026-12-06-qwen-train-export/merge-parity-receipt.json` (the real Qwen3-0.6B
  merge receipt, 5ff2cf26, cited by `docs/export-for-ollama.md`),
  `2026-12-03-backlog-continuation/qwen-own-examples/2026-12-06-continuation-report.md`
  (675d26ce) and `2026-12-02-retirement-protocol.md` (e9026439, from Codex's retention
  patch). No patch files remain under `docs/`.
- `tools/llama.cpp` (git-ignored): the pinned llama.cpp checkout and its `build-cpu`.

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
| lab-fee, lab-3tl, lab-zd9 (security findings) | Closed. Verified one by one; fixed test-first (cd59f36 to 9500e06), attacked by a second agent, fixes applied (57e90d2, b4a823b, cf1fed1, e39d5ad, 452b909, 58afdc5). A right token is always accepted, sign-out added, the Origin check now compares scheme, host and port, Continue asks for the private confirmation from one shared rule, Archive says what a private run's saved steps hold. Left: sandbox file writes (lab-539 in beads; this row first called it lab-hk, which does not exist). |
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
| Export merged (lab-036.7), 6 December (night) | finish/export (Qwen export to Ollama: merge, F16 GGUF conversion with the pinned llama.cpp v1.1.1 checkout, file and reference checks, a separate-Ollama check and a previewed Import button; built and reviewed by two agents) merged into `main` (25d23569). Conflicts: `docs/glossary.md` kept both sides' entries; `docs/environment-variables.md` regenerated. NOT reviewed by a second agent, the integrator's commits after the merge: the `chat-export` deletion kind on the shared preview, refused while an import runs and never touching Ollama, the cross-site test for Preview and Import, and the byte-walk test seeding `chat-export` (f511217d); Storage's Chat model exports group (5001b793); glossary links at first use in the export section (e6ef8881); the export section and its preview in the CSP check (621e3c32); current state, README, architecture and guide (b12dea18). The llama.cpp checkout was moved into the repository's git-ignored `tools/llama.cpp`; the toolchain check passes there, but the reference reader built before the move no longer starts (its library path names the old folder) and was not rebuilt at the merge; it was rebuilt in `tools/llama.cpp/build-cpu` later on 6 December (folder dated 21:58) and ran the reference check from the app. No locked file changed; GPT-2 identity still 442880c1…. |
| Courses (finish/courses, owner's request after seeing a site of short AI lessons; game side: "progress and checks only") | Built; reviewed by two second agents (framework and server on `finish/courses`, content of courses 2 and 3 on `finish/courses-b`), both merged into `main` on 6 December and reconciled by a third agent: course 2 reads the run its check passed, the strip follows the course the person is in, steps link their sources, the agent-run view shows a model's claim beside the basket, three runs per press said, layout and policy checks over courses 2 and 3. The reconciliation is NOT reviewed by a second agent. Design: `docs/superpowers/specs/2026-12-06-courses-design.md`; patterns in DESIGN.md. Three courses, 18 lessons, each 5 to 10 steps with a build at the end: "How a language model writes" (6 lessons, 35 steps), "How a model learns" (6, 39), "From model to assistant" (6, 47). Exercise kinds: choose, several, order, fill (number, word or computed by the lab), predict-then-reveal, do-it checked by a named server check, try. Progress per course in `courses/<id>.json` (written whole and renamed), counted in Storage and deleted per course through the shared deletion (`course-progress`), cleared by Delete lab data. The start screen's one primary action is Take the guided course and the strip follows the course's lessons (replacing the six-step strip). Courses 2 and 3 were written by two parallel forks of the integrating agent; each took its own lessons on a private lab, as the integrator did course 1 (this sentence first said no independent second agent had read any of it, which was true before the two reviews named above). Left: course 2's middle lessons and course 1's context-window lesson are mostly text with a quiz; a build's do-its pass on older things the lab already holds; course 3's model run was taken by the second reviewer only (qwen3:1.7b), the reconciler used the fixed script. |
| Courses hands-on pass (finish/handson) | NOT reviewed by a second agent. Weak steps of courses 1 and 2 made hands-on with live widgets on the person's own lab (ID lookup, embedding row and neighbours, context-window slider and a two-ends prediction, top-k, One step stepper with a predicted after-loss, recorded learning rate, the recorded overfitting run); next-token bars scaled to the largest shown with the scale stated; a one-row lesson header on phones; a build's do-its count only what was made in that lesson (lesson start kept server-side, an hour's grace). No new endpoint. Taken by the building agent on a private empty lab at 390 and 1440 px, light and dark. Design note: the courses spec, "Hands-on pass". |
| Owner-approved changes to source-locked files (finish/locked), merged 7 December | Built by five agents on `finish/locked` and merged into `main` (5d2b7c3c, no conflicts). GPT-2: recipe v2 (adapter gradient clipped to norm 1.0, constant rate; d5b08c57), the segment probe guard (ec2d7f44), exec and signal limits for GPT-2 tuning, the chat worker and the chat evaluator (4b98786d), specific memory, disk and time refusals (cc36f0c6), finishing an interrupted save (96cb9d48), `delete_tokeniser` removed (aaa35212), the preparation switch read (994f11a6). Own-example Qwen behind `MODELLAB_QWEN_PREPARATION=1`, off by default: training (fc92e5f9, e7dccb32, 6ccbb03f, c47db540), the held-back comparison (bbc423c2, 149088e8) and merge, convert and the reference check as guarded app actions (81c015d7, e4e015cf, 6071b48d, 7c04fd85), guides (90804e65, c602b304, c40eb7bb). Learn or look up's Qwen arms in a new guarded child `chat_notes` (f92f233c, 1906ed97, d9077a2e, aa9014ac, f14e42e7). Deletion kinds for GPT-2 copies and preparations, the Qwen copy, own-example preparations, runs, comparisons and exports (5c23401b, a611221f, 1d3fe81d, a6233a81). `scripts/relock.py` (5b3977b2). Locks: gpt2_product 442880c1… → 672f2ad3948f6c3b457c5858decc25ffe0a64b274a381a22e73cd35172210346 (the runtime's own `digest`), gpt2_tuning b333b3a3… → ffeada1e…, chat_tuning_device 1d07b188… → 610979a8…, chat_tuning_evaluator 10fbb229… → e513fcba…, new chat_notes cb082687… and chat_export 4ee0b73c…; chat_tuning 63b4b7c3… unchanged, so the numerical history still applies. **GPT-2 has no valid acceptance**: the records in `2026-12-03-local-gpt2/` (left as they are) describe 442880c1…; a new run against 672f2ad3… and its independent review are needed before activation. Stale: the chat lesson's recorded device and evaluator checks (`2026-12-03-chat-tuning/`), saved chat admissions naming the old device-check identity, earlier Terminal export receipts, existing own-Qwen practice labs. Not built: saving on Stop in the chat lesson (the save steps are bound into the numerical history through the recipe revision; changing them needs new CPU and MPS measurements, a new history with an independent review and a new eligibility review), continuing a stopped own-example run. Review: d5b08c57 to f14e42e7 were read by a second agent, whose fixes (321b5dd9, b5a07c28, 943f3ad7, b22b00b1) no further agent read; 5b3977b2 to c40eb7bb were read by another second agent, whose fixes (785540b7, 24ce63d5, 0cb33446, 9be939ae, a635f6a2) no further agent read. NOT reviewed by a second agent, the integrator's commits after the merge: glossary links in the training step and the GPT-2 page's stale "pending" line (fa2efe99), wide-text and content-policy checks over own-example training, the comparison, the export steps, a saved Qwen run and an older GPT-2 copy with an e2e fixture (85458e55), README (79a50254), and these notes. The integrator also ran the own-example flow for real through the page on a temporary practice lab (7 December, bundle read only): prepare, train, compare, merge, convert and the reference check all fitted 390 px with widened text; `ollama list` unchanged. Gates after the merge, from this checkout: web 2,768 passed; server 6,581 passed, 37 skipped; e2e 171 passed, 10 skipped; examples 578 passed, 9 skipped (582 and 5 with `MODELLAB_AUTHORED_GPT2`); the opt-in real own-example tests (`MODELLAB_TEST_QWEN_TRAIN=1`) 8 passed. Two earlier server runs failed only while other projects' processes held the load average at 50 to 110: an 8-second child read budget and a 5-second debugger poll ran out; with the load gone the suite passed unchanged. |
| lab-036.9 (GPT-2), acceptance for recipe v2, 7 December | **Accepted; then independently reviewed (next row).** Identity `672f2ad3948f6c3b457c5858decc25ffe0a64b274a381a22e73cd35172210346` (unchanged by this work; policy `630f9100…`, runtime `39a9ed0a…`, guard `da422373…`). Report `2026-12-03-local-gpt2/reacceptance-2026-12-07-recipe-v2.md` (the review in the next row appended a dated correction; its final sha256 is `55298f29a0e3473e103d3b13656f18c6207af870ba8b26977b4350f89d9c5eef`). Runner extended test-first (21dee1ce, 1d6aa8bc, 1cc8b72e): recipe v2 in every saved state, gradient norms after clipping from saved moments, a replay for norms before clipping, segment evidence v2 for every step, profile rules, an older-copy and deletion scenario, and a publication-recovery fault stage. All stages passed on the second full attempt from clean (the first stopped at the runner's own wrong check, fixed in 1d6aa8bc; no product bug). Not shown live: the probe guard refusing an unconfirmed child and the comparison refusal reasons (unit tests only), a memory stop, a queued changed preparation. Evidence kept, not committed, in `.evidence/gpt2-acceptance-2026-12-07/` (MANIFEST.sha256 41b5aad2…); the previous acceptance's workspaces copied to `.evidence/gpt2-acceptance-2026-12-06-previous/`. Not activated: that is the owner's step. |
| Independent review of the recipe v2 acceptance, 7 December | **CONFIRMED WITH LIMITS.** Review `2026-12-03-local-gpt2/reacceptance-2026-12-07-recipe-v2-independent-review.md` (sha256 `417b2a4c931aaf1b2cbb6f9836c4d12da34b04c51f8235ddb1197ee6436e7392`). Identity recomputed (46 members, four values equal at 1d6aa8bc, 1cc8b72e and HEAD). Manifest and all 30,046 files verified. Recomputed from saved states: AdamW bit-exact in float32 for all 40 updates, the same 8 clipped updates (norms 0.99999903 to 1.00000012), held-back loss 10.913000930883946 to 5.424790701843225, 41 states equal the control, and base hashes. The replay was re-run for real and matched. Runner bug found and fixed test-first (f736f0c3): the profile check passed an appended `(allow network*)` or `(allow process-exec*)`, and the segment check trusted the index. A wrong hash (`20dc…`, which should be `c5925c19…`) is corrected by a dated note appended to the report, whose final sha256 is `55298f29a0e3473e103d3b13656f18c6207af870ba8b26977b4350f89d9c5eef`. No product bug. The review's own runner fix (f736f0c3) is unreviewed. Not activated. |
| Courses second hands-on pass (finish/handson2) | Its first 12 commits (c637d198 to da30c1d2) were reviewed by a second agent, who recomputed the widgets on a private lab (penalties' mean against the recorded update-1 loss to 4e-7, from saved step 0 and from fresh weights; AdamW's sum; the split counts; the adapter's numbers; the chat script against `/api/chat`'s own prompt event) and fixed: a batch of more than four windows is judged by the replay's whole-batch loss; two runs also compare clipping, batch drawing and evaluation batches; the chat script names the unknown token; a no-model, nothing-written test for the endpoint. NOT reviewed by a second agent, that reviewer's own further work on course 3: word search word by word (`POST /api/courses/word-scores`, an IDF to work out, predict the first passage, change one word) and search by meaning beside word search (`POST /api/courses/meaning-scores`, check `encoder_ready`, a do-it that trains a scratch encoder). That work was then reviewed by an independent second agent, who recomputed BM25 by hand from the snapshot's passages (every IDF, part, length correction and score matched to 2e-16; the dense ranking matched `rank_dense` called directly) and fixed: a pick tied with the first counts as right; each passage's sum written out; a repeated question word said to count once; the IDF step's fallback word no longer described as the question's; the meaning step says what a 24-update encoder reading 64 characters can show, and when it ranks nothing; private confirmation strict (a real `true`) with server tests for a private snapshot and encoder. NOT reviewed by a second agent, that reviewer's own further work: the agent loop stepped through the learner's fixed-script run with predictions and a request-size chart (`POST /api/courses/agent-loop`), tool requests checked by the host (`POST /api/courses/agent-try`), the basil message sent to the host after a prediction, an approval do-it, and word search's last three questions made hands-on. That work was then reviewed by an independent second agent, who ran the real `browser_runs.agent` loop on the script's actions with a replaying fake model and found the chart's sizes exactly (979, 1,255, 1,644; 979, 920, 1,142), sent crafted bodies to both endpoints (outside addresses, file paths, out-of-range and huge numbers, 13 actions, extra fields such as `approved`; all refused or answered by the host's own checks, none approved an order) and found the data folder unchanged byte for byte after 100 calls, recomputed 1.77, took every step by keyboard from an empty lab at 390 and 1440 px in both themes, and fixed: a person's approved click is no longer counted as a loop request; a run still going is refused in words, not with a crash; the two word-search reveals read from the scores whether the person's own snapshot holds the word the right answer says no passage holds; focus moves to the next action's heading in the stepper; a step's first-use word patterns are made once (the first lesson screen drew in half the time), and the every-step and routes tests load their lazy screens in `beforeAll`. The original description follows. Course 2: loss worked out on the learner's own first batch (pick a position, −ln p, the batch average beside the recorded loss), one real weight's move predicted from its gradient with AdamW's sum, the dataset's real split, two runs compared (new check `scratch_runs_finished`), and the fine-tuning lesson read from the learner's model tree or the recorded one (owner's Mac, 6 December 2026). Course 3: a system line and message laid out with their token IDs (new read-only `POST /api/courses/chat-script`, tokenising only). Should-fix items: `run_finished` passes over a finished run with no saved step, as the web does (shared cases); the search check's "saved searches by search"; the fast heading reader's three wrong fast paths; course 3's search step says earlier searches count; the browser check's empty-lab assertion restored. Taken on a private empty lab at 390 and 1440 px, light and dark, by keyboard. Design note: the courses spec, "Second hands-on pass". |
| Final tidy, 7 December | README, `docs/CURRENT-STATE.md`, `docs/learning-path.md` and AGENTS.md checked against the code at 6b26fb81 and corrected: GPT-2 described as accepted and reviewed, not awaiting acceptance; course numbers recounted; the courses' "mostly text with a quiz" lessons and the build do-its that passed on older work were out of date; Learn or look up's Qwen arms and own-example training, comparison and export were described as not built in places; the next-projects list now says what is built; `lab-hk` was `lab-539`. The duplicate GGUF glossary heading merged. AGENTS.md: the gates' current counts, the examples suite, `MODELLAB_E2E_PORT`, source locks and `scripts/relock.py --check`. Beads: lab-nnm closed (ec2d7f44); comments on lab-0ha, lab-036.9, lab-wwg, lab-hhq.4, lab-52o, lab-hhq.17, lab-sf8.22 and lab-12e saying what remains; lab-x4r and lab-dvd filed. Not reviewed by a second agent. |

**Landing the 22 December merge, 24 December (Claude).** The four links the web gate
refused are now plain paths in `docs/fine-tune-your-model.md` and `docs/CURRENT-STATE.md`.
The first full gate run failed for disk space: the Mac had 2.3 GB free, and 33 server
tests failed and 24 errored on the lab's own disk safety checks. With the owner's
approval about 17 GB of disposable lab and model copies in the 20 and 21 December
session's scratch folder were removed, and the finished test runs' temporary folders
(5 GB each run). Second full run: server 8,254 passed, 44 skipped and one failed
(`test_qwen_examples_supervision.py`, custody still stopping); web 3,452 passed, typecheck
and build clean; end to end 207 passed, 10 skipped and one failed (`wide-text.spec.ts:627`,
the decoded text not shown within 30 s, also failed in the first run); examples 629
passed and 9 skipped; every lock unchanged. Both failures passed alone straight after
(18 of 18, and the wide-text and fleet specs 26 of 26). The server and end-to-end gates
ran together with a load average above 20 and the end-to-end suite took 19 minutes
against 10 on 21 December, so these are recorded as load failures, not diagnosed
further (lab-44b). The landing commits were not reviewed by a second agent. The
22 December acceptance was not checked again here; its report and independent review
stand.

**GitHub, 24 December.** The push of 6b51b0f0 passed web and end to end and failed six
server tests on Linux. Five were the knowledge snapshot fixture added on 22 December
(`test_knowledge_sources_unchanged.py`): the word index records the Unicode database of
the Python that built it (`lexical.NORMALISATION_VERSION`, by the design of 2 December),
17.0.0 on the Mac's Python 3.15 and 15.1.0 on Python 3.13, and a snapshot's id is a digest
of its content. The test now seals the new snapshot again with the fixture's stamp and
compares everything else byte for byte (967caef4). The sixth, a Spark retry test, read
the events before `dataset.ready` was published, which happens after the record is
written; it now waits for the closing event (8a61c1ab). Both were reproduced on the Mac
(Python 3.13, and an injected delay). Tests only; no product code and no stored record
changed. Not reviewed by a second agent.

**Small tickets, 24 December (merged 885692b2; built by one agent, reviewed by a second).**
lab-ryv: fleet name lookups run one thread each, shared per name, at most 32 at once; a
name past that is refused as `fleet_busy_here`, not as a timeout. lab-43k: the guides'
glossary linker links key, kind, sample and id only in the guides listed in
`SENSE_GUIDES` (111 wrong-sense links gone over 129 guides, 4 right ones gained).
lab-w70: Storage names and measures the chat worker's copies of saves under
`chat-tuning-jobs` and says only Delete lab data removes them; removing them needs a
locked file. lab-6vp: a Hub run request sweeps again when an unconfirmed folder is left
and nobody holds the lock. lab-2d8: `scripts/server-tests-py313.sh`, optional, offline
unless `--install`. lab-44b: `wide-text.spec.ts:627` and `model-targets.spec.ts` waited
for the wrong thing (both reproduced); the saved-file limits failure on GitHub was a
product fault: `SavedSourceProtection` did not retry `model_state_busy` (44033f9e). The
builder's change to the own-Qwen supervisor was taken out by the review
(`qwen_examples/supervision.py` is byte for byte as before): the close race is real, but
the fix delayed judging a worker that ends at close while a descendant holds the reply
pipe. Two strict expected failures pin the race and an older fault (a child that ends
badly after a good close reply leaves custody unconfirmed). Both wait for the owner:
either fix moves the own-Qwen guard revision, so practice labs must be made again. The
reviewer's own fixes (7ab1c1b9, 6dc52324, 94650a9f, 44033f9e, 051432ce, 18a359e7) were
not reviewed again.

**Fleet limits, lab-cuo, 24 December (built by one agent, reviewed by a second).** A
machine marks received tokenisers in `received.json` (never in the record;
`test_tokeniser_record_shape.py` pins it) and keeps at most 16 from one control lab and
48 in all; the same count now holds for received datasets (404fc6dc, added by the
review). A sent run is refused past context 512, 16,384 tokens a step, 20,000 steps,
30 million parameters or a memory estimate over a quarter of the machine's memory, in the
sender's preview and again on the machine; a machine holds at most 30 sent runs from one
lab and 100 in all, stopped ones included, and only deleting frees a place. The values
are multiples of the presets, not measured, and wait for the owner. Open, medium: the
memory estimate leaves out activations, so the memory limit does not protect a small
machine (a run estimated at 0.47 GB peaked at 10.4 GB measured); the guide says so. The
reviewer's commits (a8216bbb, 786c2479, 5f9e7c78, 404fc6dc) were not reviewed again. In
the reviewer's whole-suite run `test_fleet_receive.py::test_mismatched_text_is_refused_and_removed`
failed once and passed alone three times.

**Gates on the Mac, 24 December, with both merges (6c53cfaf).** Server 8,335 passed,
44 skipped and 4 expected failures. Web 3,468 tests, typecheck and build clean. Every
lock unchanged. End to end 207 passed, 10 skipped and one failed
(`support-reading.spec.ts:128`, a scroll position); examples 628 passed, 9 skipped and one
failed (`test_gpt2_product_real_child.py`, "owned child exit unconfirmed"). The gates ran
together at a load average above 40; both failures passed alone straight after (the spec
4 of 4), and neither merge touched their code. Recorded as load failures (lab-44b). The
fleet receive test that failed once in the review passed.

**A sent run's memory check, 25 December (built by one agent, reviewed by a second).**
`kinds/memory.gpt_training_peak` estimates peak memory while training, activations
included, and a machine refuses a sent run whose estimate is over half its memory (was a
quarter of an estimate that left activations out). Fitted to 15 runs measured on the Mac
through the lab's own training code, then checked by the review on 44 further runs: with
the review's fix the estimate is at least 1.23 times every MPS figure and 1.28 times
every CPU physical footprint. The review found the builder's estimate below the measured
MPS peak for small and one-layer runs (0.92 to 0.96): PyTorch's MPS allocator reserves
1 GiB blocks; a 1 GiB allowance is added when the run would train on MPS, by the same
device rule on both sides (40cc856c). It also corrected the guide: resident memory on
macOS grows with steps past the estimate, so physical footprint is the figure compared
(46b7944d). A real sent-style run through the app peaked within 0.1 GB of the training
step alone. Not measured: Linux, NVIDIA cards, other PyTorch versions; on CUDA the check
uses system memory, not the card's. `gpt_memory` and the Train screen are unchanged: the
Train screen shows 0.47 GB for a run that peaks near 10 GB, with a sentence that
activations add to it; whether it should show the new estimate waits for the owner. The
review's two commits were not reviewed again.

**GitHub, 25 December.** The push of 01257b6a passed the server, web and main end-to-end
jobs and failed the saved-file limits spec at the same line as on 21 December, with the
24 December retry fix (44033f9e) in place: that diagnosis was incomplete.

**The saved-file limits spec, 25 December: cause not found (a2babfdd).** An agent could
not reproduce the Linux failure (about 30 local runs, CPU throttling to 20 times, the
server on Python 3.13; no Linux browser, Docker on the Mac would not start) and GitHub
kept nothing from either failing run. The old check failed the same way for every outcome
other than "protected", so the busy theory behind 44033f9e was never confirmed and is not
ruled out. Timing shows the runner was not slow. Merged instead: Protect now says why
nothing was protected in four states that were silent or stuck on "Checking…" (aac6c5d6);
the spec prints the status words, focus and the lab's answers on failure, and the
workflow uploads `e2e/test-results/` when a step fails, with `actions/upload-artifact`
pinned to cf430e03 (v7.0.2, hash checked twice) (9f3803c1). The diff was read by the
orchestrating session, not by a separate review agent. A passing run on GitHub says
nothing about the cause.

**Gates on the Mac, 25 December (3e8c02d3), suites run one after another.** Web 3,471
passed, typecheck and build clean; end to end 208 passed, 10 skipped; saved-file limits
spec 1 passed; examples 629 passed, 9 skipped; all locks unchanged. No load failure this
time. Server: 8,320 passed, 45 skipped, 4 expected failures, 35 failed and 24 errors. 58
of those 59 were the lab's disk safety refusals (about 9.6 GB free at the start; the suite
needs more than 10) and passed when run again alone. One was real: the memory-check
merge added `MODELLAB_TEST_MEASURE_MEMORY` without listing it in
`scripts/environment_variables.py`; listed in 3e8c02d3, and it passes. So no single clean
server run on this commit: 8,379 passed is the sum of the two. Four merged, clean
worktrees of this session's agents were removed for space (branches kept).

**GitHub and the owner's lab, 25 December.** The push of 2e9293c4 passed all three jobs
on GitHub, the saved-file limits spec included; that says nothing about the cause of the
earlier failures. The owner's lab on 8321 was restarted on `0.1.0+2e9293c4e64e` (idle
before; 7 runs afterwards). Disk on the Mac is the constraint for the next locked batch:
7.1 GB free.

**Disk on the Mac, 25 December, with the owner's approval.** Cleared: the Go build cache
(about 55 GB), `modellab-*` folders in the system temporary folder dated before 25
December, Docker's build cache and its 13 unused images (volumes kept). Five orphaned
end-to-end test servers from 30 November to 21 December were stopped. Free space went
from 7 GB to 98 GB.

**Locked batch 3, 25 December (lab-cb9, lab-dvy; built by one agent, reviewed by a
second; merged b94dabd1).** The owner's decision of 22 December. (A) `chat_process.py`
keeps the first 64 KiB of a child's error output, counts the rest in
`stderr_discarded_bytes` and no longer ends the child (5dea7cd9). (B)
`hub_lesson/jobs.py` joins `gpt2_product`, bytes unchanged (266375a1). (C) Five
"piece" wordings became "token": four messages and one docstring in `gpt2_contracts.py`
and `chat_lesson_contract.py` (d305014f; its title miscounts). Identities:
`gpt2_product` 8d1176b4… to
`ed341edfadbf5670b58dc5fded3eb45071fee5ef261001b251a0143928ff3705`;
`chat_tuning_device` ead872fb… to f513df10…; `chat_tuning_evaluator` 81c4500e… to
2639a68d…; `hub_models` 4f9a6dfd… to fb488140…; the other four did not move. Measured
at 751d0770: the GPT-2 acceptance passed every stage; `chat_export` re-confirmed with
the same GGUF hashes as 22 December; in the MPS held-back comparison the lab read 66,516
bytes from the base arm's child, kept 65,536, counted 980, and every case of both arms
completed with saves and losses equal to the 21 December reference bit for bit; the Hub
lesson gave the recorded maps on six of six example runs. Report
`docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-25.md` (SHA-256
99d8e0e4…) and review `reacceptance-2026-12-25-independent-review.md` (51cda4a5…). The
review recomputed the GPT-2 and export figures from the kept records, reran the MPS
comparison and the Hub runs, tried six mutations of (A) (all caught), added boundary
tests (1faffb18) and corrected the report and guides (f3ef3522, dde33b4c); those review
commits were not reviewed again. Not measured again: the Hub Reproduce commands and
sandbox refusal log; CPU for (A); two Hub Stops meant for the model call were never sent
because the script waited for a stage name the page does not show. CLIPSeg (604,641,231
bytes, pinned revision, anonymous) and its example picture were downloaded for the Hub
measurement on the orchestrating session's decision, told to the owner afterwards.
Incident: the builder's first Hub script opened one TCP connection to the owner's lab on
8321 at 15:27:51 UTC and closed it without sending data (nothing listens on 8399); it
was replaced with `lsof`. The review found no other contact with those ports, `data/` or
the lab's folder. Consequences: chat comparisons saved before this no longer read, the
device check must be run again, and GPT-2 activation must name ed341edf…. Evidence
(about 12 GB) is in worktree `agent-ab2bf756033a32531` under `.evidence/`. For the
owner: `gpt2_comparison.py:130` still says "Original token pieces differ" (locked);
whether `chat_process.py` should join `gpt2_product` (the review advises not); the
unreachable `native stderr bound` entry in locked `chat_evaluation.py:292`.

**Gates on the Mac, 25 December, with locked batch 3 (645642de), suites one after
another.** All clean in one run: server 8,387 passed, 45 skipped, 4 expected failures;
web 3,471 passed, typecheck and build clean; end to end 208 passed, 10 skipped;
saved-file limits spec 1 passed; examples 629 passed, 9 skipped; all eight locks
unchanged. The descriptor-count test that failed once in the review passed.

**GitHub and the owner's lab, 25 December, with locked batch 3.** The push of 970383b8
passed all three jobs. The owner's lab on 8321 was restarted on `0.1.0+970383b80dab`
(idle before). lab-cb9, lab-dvy and lab-cuo closed; the owner asked on 25 December for
what is left to be finished, so the fleet limit values stay as built, `chat_process.py`
stays out of `gpt2_product`, and no check against free memory at training start is added.

**The wave of 25 December, evening (the owner: "finish all that is left").** Each item
was built by one agent and reviewed by a second before its merge; the reviewers' own fix
commits were not reviewed again.
- *Train screen* (merged a4935256): the estimated peak while training beside the
  accounted subtotal, from `run_limits.training_peak`, the sent-run check's own function
  and device rule; information only. The review compared old and new `check_size` on
  6,000 random settings (no difference) and corrected two sentences (a4d7dc0a). The
  owner chose to leave it inside "Memory and saved files".
- *Server small tickets* (ff6160b2; lab-46x, lab-8hv, lab-cr4, lab-6se, lab-l23 closed):
  Outpost search accepts a joiner between visible characters; the course's reply-budget
  step can be stopped (measured: the server's CPU time rose at most 0.02 s in 8 s after
  the abort) and its 500 is pinned to the server's limit by a test; the case-set list
  reads each comparison once; an own example set's deletion is refused only while that
  set is read, checked and removed under one lock; `retention-tryout.sh` checks its
  measurements and keeps a tenth of the copy's size spare; the continued-training
  proof's 20 s counts from the child's ready byte, with 120 s for start-up (a check whose
  child never starts now holds its slot for up to about 140 s). Review fixes 2d3ccbf5,
  2208a439, 3f34221b. Follow-up filed: the model debugger's 20 s includes start-up.
- *Web small tickets* (a27c57a7; lab-d5e, lab-j04, lab-826 closed, lab-6h8 open for the
  states needing an image, network or model files): one focus keeper
  (`components/focusKeeper.ts`) holds focus beside a button that disables itself and
  gives it back; Chat does not redraw per character (measured in Chrome: 0 mutations of
  the transcript over 51 keys), so lab-d5e's premise was false; Storage holds Archive
  and Restore while a deletion question is open (in the page only; the server refuses a
  stale confirmation) and shows recorded sizes; Recorder Prepare refuses a base image
  for another processor. The review fixed two keeper faults (496cd599, 70baaf50). The
  keeper is now installed in the web test setup (632ecc1b, unreviewed). Not checked:
  a real screen reader.
- *Own-Qwen supervisor* (762d9fb6): the close race is judged by the command thread
  (`close_sent` before the close frame, an exit check after each empty wait, one
  no-wait read after exit); the parent withdraws a completion the receipt does not
  confirm; an acknowledged child gets a bounded 10 s exit grace with the watchdog still
  active (measured exit 0.30 to 1.24 s over 45 children; the builder saw up to 3.7 s).
  The four strict expected failures are ordinary tests. 11 mutations, 10 caught, one
  harmless; 50 of 50 repeats. Own-Qwen revisions moved (source 12a8c9b3…, guard
  fcacc7cd…): the owner must remake practice labs. Filed: the three locked supervisors
  can fail a good close as "incomplete reply at exit" (false failure only, rare).
- *Locked batch 4* (45cd3946): `gpt2_comparison.py:130` now says "The two saved states
  give different text for the same token ID"; `hub_lesson/process.py:156` says "Restart
  the lab to free the slot. When it starts, the lab checks whether the model process has
  ended." `gpt2_product` ed341edf… to
  `c1575a7db6735a10539c0a3927f53e6e1209c58bb4fa041703a11fffd1c75dfb`; `hub_models`
  fb488140… to 685b81c2…; six locks unmoved. Measured at b40ad4d8. The GPT-2 acceptance
  passed on its third attempt: the first failed because the builder's own Hub session
  held the native lock; the second ran out of its 15 minutes at update 37 under load
  from another session working in the Outpost checkout (updates took up to 37.5 s
  against 17.4 to 21.0 s); the third passed every stage after the gate also required the
  five-minute load below 8. Chat export re-confirmed with the same GGUF hashes. Hub
  lesson: 11 of 11 example maps, two Stops during the model call (inferred from stage
  times), the Reproduce commands with no network, the sandbox log. Report
  `reacceptance-2026-12-25-batch-4.md` (b1256e63…) and review
  `reacceptance-2026-12-25-batch-4-independent-review.md` (04a79ca4…). The review fixed
  a Stop during the Hub file check being read as changed files (352fd86e, unlocked,
  unreviewed) and filed: after a restart a run whose exit was confirmed but whose slot
  release was refused still says "may still be running".
- *Design drafts for the owner, not approved, nothing built, not reviewed* in
  `docs/superpowers/specs/2026-12-25-*-design.md`: other models and comparison, the
  knowledge-base lab, the agents lab, the industry track, a narrow model for Outpost.
  Two stale lines they found were corrected (e40d24a3, unreviewed).

**Gates on the Mac, 25 December, with the wave merged, suites one after another, the
machine loaded by another session (load average 36 to 48).** Server 8,457 passed, 45
skipped, 1 failed: the environment-variables reference was one count out after a new
spec; regenerated, and its tests pass. Web 3,489 passed, typecheck and build clean; end
to end 211 passed, 10 skipped; saved-file limits spec 1 passed; examples 629 passed, 9
skipped; all eight locks unchanged. No load failure.

**GitHub, 25 December, ab203671: end to end failed, and it was a product fault.**
`e2e/fleet.spec.ts` found `GET runs/<id>` in the fake machine's log after "Identity
changed" (run 51860291319; 209 passed, 10 skipped, 1 did not run). Only the machine
Check wrote the changed identity onto the machine's record; a follow, Stop and a send's
steps kept it on their own status, so each later Fetch, Stop or step sent a signed
request to the other machine again. The spec had usually passed because it waited for
words already on the page. The lab on 8321 stayed on 970383b80dab.
- *Fix* (e0f16083, fe45c694; reviewed, with 5fde9fde, 560caf83, e51ce1aa from the
  review): `FleetClient` checks the machine's record just before each exchange connects
  and records a changed identity wherever it meets one (`machines.keep_pinned`). The
  review found the check let requests through when the machine had been removed or its
  record was damaged (fixed), that two of five hook sites had no test (a guard test now
  reads the source), and that the Machines screen said such a machine "is asked only
  when you press Check" (Check asks nothing; corrected). Only an answer signed with the
  machine's key sets the mark. Fleet specs 80 of 80 over ten fresh servers. Filed, not
  fixed: with an unwritable store the mark is not remembered; a signed request does not
  bind the target machine's identity (needs a protocol version).

**The owner's answers of 25 December.** Refactoring: all sixteen tickets (lab-hhq.5 stays
skipped by the earlier decision). Epics: design drafts only, build nothing. Old
evidence: delete what is superseded. Peak estimate on the Train screen: leave it there.
- *Evidence deleted, 26 December:* `.evidence/gpt2-acceptance-2026-12-06-previous`,
  `.evidence/gpt2-acceptance-2026-12-07` and the 21 December chat Stop-and-save
  measurement (the MPS reference batches 3 and 4 were compared against; both are
  reviewed). Kept: the three small review-note folders, the 22 December evidence and
  both 25 December batches.

**Refactoring, 25 and 26 December; each built by one agent and reviewed by a second.**
- *lab-hhq.23, lab-hhq.17* (branch a2a3650f): merged after the coordinator read the
  diff; **not reviewed by a second agent**.
- *lab-hhq.10, lab-hhq.9* (f58ffeca): numbers through `format.ts`, short ids through
  `recordNames.shortId`. Seen changes: sizes exactly on a half now round up in Outpost
  Compare and the Embeddings development evaluation ("4.68 GB" to "4.69 GB" for
  4,685,000,000 bytes); ids shown at 8 or 12 characters for runs are now 6, as the
  header and pickers already were. The record picker and one `runLabel` were not built
  and have their own ticket.
- *lab-hhq.21* (41190989): `e2e/helpers/layout.ts` `noPageOverflow(page, width)` in 85
  specs and `e2e/helpers/records.ts` in 28. The review found no spec that checks less;
  about 25 single reads are now polled.
- *lab-hhq.6, lab-hhq.20* (4a78674b): one Ollama transport for knowledge, replay and
  agents; requests byte-identical, no limit changed. "in your daemon" is now "in your
  Ollama", "on this Mac" is "on this computer". The review added tests for six guards
  nothing pinned and fixed an agents run that could not be saved when a reply held a
  lone surrogate. Filed: the same in Outpost chat replay; no overall time limit on
  replay or agents.
- *lab-hhq.8, lab-hhq.7* (fc2e84ad): `modellab/canonical.py` for 13 modules, stored
  digests pinned by golden tests; run, tokeniser and local shard manifests are fsynced
  through `safefs.write_atomic` (about 0.1 ms more per status write on the Mac; Linux not
  measured). The review restored NaN handling in the tokeniser fitting digest. A folder
  made just before a power cut can still be lost whole.
- *lab-hhq.12*: `components/useWidth.ts` replaces three copies; `FunctionCurve` moved
  to components. A shared scatter plot, scale helper and proportion bar were not built:
  each would change what people see or share nothing real; the review agrees. Filed:
  `useWidth` never observes a frame rendered after mount; `tiny/FunctionPlot.tsx` breaks
  two token rules.
- Also filed: `test_shutdown_stops_an_active_run` fails 1 to 3 times in 8 under load on
  old and new code.

**Gates on the Mac, 26 December, at 359f2619, suites one after another, load average
50 to 60 from another session.** Server 8,539 passed, 45 skipped (16 minutes); end to
end 211 passed, 10 skipped; saved-file limits spec 1 passed; examples 629 passed, 9
skipped; all eight locks unchanged. Web 3,496 passed and 1 timed out
(`Walkthrough.test.tsx`, "steps through every step", the fourth such time-out under
load: about 3 s alone against 5 s); it now has a stated 20 s limit (unreviewed), and
with lab-hhq.12 merged the web suite is 3,512 passed, typecheck and build clean.

**GitHub and the lab, 26 December.** Run 51880301815 on 7f6cba52: server, web and end
to end all green (the server job took 17.5 minutes with the fsynced manifests, against
about 15 before). The owner's lab on 8321 was idle and now runs `0.1.0+7f6cba52c245`,
the first build there with the fleet identity fix.
- *lab-hhq.16, lab-hhq.19* (1597402f, after that push; reviewed): 49 of 83 uses of
  another package's private names now use public names; the other 34 and 84
  same-package uses are frozen in `server/tests/test_private_imports.py`, which fails on
  a new one and on a listed one that has gone. `modellab/paths.py` works out the
  repository once for 13 modules; about 30 paths are pinned, also in a `git archive`
  copy and through a link. The review fixed the web controls registry, which still
  quoted two renamed server names (the builder had run no web test), and one module the
  path change missed. No message, status, path or stored format changed.
- *lab-hhq.22* (82281512; reviewed): the three catalogue modules are
  `modellab.catalogue.admission|runtime|owner` and the fifteen retention modules are
  `training/retention/`; `retention_host`, `retention_runtime` and `retention_admission`
  stay as `sys.modules` aliases (three locked files import the first two; the Storage
  page's enrolment command names the third and is unchanged). The review showed one
  lock object under both names in both import orders, records made by the old code
  reading the same in the new, and a second check, apply and continuation working. Seen
  change: 15 "In the code" paths in the Storage and Microscope controls. The frozen
  private-imports list went from 155 to 144.
- *lab-hhq.24, server half* (cf447b5b; reviewed): the app's routers are registered from
  one ordered table after the access routes; routes, middleware, handlers and OpenAPI
  compared identical in 24 configurations. Left with reasons: `training/worker.py` and
  `tuning/chat_lesson_contract.py` (locked), `datasets/builds.py` (66 test patches on
  names read on both sides of any seam), files that are mostly one class, and the long
  walk-through functions. Worktree runs skip about 100 tests against the Mac's 45
  because 53 need `examples/standard_tools/.venv`, which worktrees lack.

**Gates on the Mac, 26 December, at cf447b5b.** Server 8,593 passed, 45 skipped (6.5
minutes); web 3,512 passed, typecheck and build clean; end to end 211 passed, 10
skipped; saved-file limits spec 1 passed; examples 629 passed, 9 skipped; all eight
locks unchanged. No failure.

**GitHub and the lab, 26 December, second push.** Run 51898202293 on 51ab565b: all
three jobs green (server job 19 minutes). The lab on 8321 was idle and moved to
`0.1.0+51ab565b3e07`.

**The last refactoring merges, 26 December; each reviewed by a second agent.**
- *lab-hhq.13* (d8948773): `app/breakpoints.css` names three widths (`--small` 40rem,
  `--phone` 48rem, `--narrow` 60rem) as custom media, compiled by Vite's Lightning CSS
  transformer (already a dependency); 46 queries use them and 33 local widths are frozen
  in `breakpoints.test.ts`. Built CSS matched rule for rule; dark mode and the 768 px
  boundary compared identical in Chromium; Safari and Firefox were not run. Ten feature
  tables now use `.data-table`: **a visible change** (padding 4px 12px, a border, row
  hover, lighter one-line headers, medium row headings; at 390 px the Thinking counts
  table is 833 px tall, was 686, and Thinking's saved runs and one Agents table scroll
  inside their box). The review fixed a byte-table heading cut off at 390 px and
  selected rows losing their look under hover. Before-and-after pictures for the owner:
  `~/.modellab-owner-lab/table-pictures-2026-12-26/`. Not done, and ticketed: shared
  selected states, the confirmation blocks, four unclassed tables.
- *lab-hhq.15 and the web half of lab-hhq.24* (1394c1f8, 00786585): run, dataset,
  tokeniser and train queries, the access session, guide links, the glossary linker, the
  resources catalogue and `ArchiveNotice` moved into `api/`, `content/` and
  `components/`; no shared layer's product code imports a feature (was 9 files);
  feature-to-feature imports 446 to 229; 26 narrow feature indexes;
  `importBoundaries.test.ts` lists 126 cases by importing area and imported file (a new
  file in a listed area is not caught; ticketed). `api/types.ts` is `api/types/*.ts`
  behind an index, text identical. All 393 query keys and invalidations unchanged; every
  module in the chunk it was in; Explore and the microscope fetch one more 37-byte
  file. The six long components were left: each keeps one body of state.
- **Refactoring is finished:** every lab-hhq ticket is closed except lab-hhq.5, skipped
  by the owner's decision of 22 December.

**Gates on the Mac, 26 December, at 00786585.** Server 8,593 passed, 45 skipped; web
3,521 passed, typecheck and build clean; end to end 211 passed, 10 skipped; saved-file
limits spec 1 passed; examples 629 passed, 9 skipped; all eight locks unchanged.

**Waiting for the owner, 26 December.**
- Look at the table pictures: keep the restyle, add a compact density for the small
  teaching tables, or revert 85d6fe9f with its two fixes.
- Remake own-Qwen practice labs (revisions moved on 25 December); chat comparisons
  saved before 25 December no longer read and the device check must be run again; a
  GPT-2 activation must name c1575a7d….
- The five design drafts of 25 December await decisions; nothing is built.
- Smaller questions: wording for a Hub lesson whose exit was confirmed but whose slot
  release was refused; whether a lone surrogate in a model's reply should read as
  U+FFFD (as built) or be refused; an overall time limit for Outpost chat replay and
  the agents client; the stricter five-minute load gate as standard for acceptance;
  whether to split `datasets/builds.py` (recommended: leave).
- Unreviewed by a second agent: lab-hhq.23 and lab-hhq.17 (a2a3650f), the focus keeper
  in `web/src/test/setup.ts` (632ecc1b), the two stale doc lines (e40d24a3), 352fd86e,
  the 20 s limit on the walkthrough test, the five design drafts, and the wording
  correction in 00786585.

**GitHub and the lab, 26 December, third push.** The run on 8034a6f3 was green in all
three jobs. The lab on 8321 was idle and now runs `0.1.0+8034a6f38d91`, which includes
the table restyle. Fourteen merged, clean worktrees were removed (branches kept); the
batch 3 and 4 evidence worktrees and the 22 December one stay.

**GitHub and the lab, 26 December, third push.** The run on 8034a6f3 was green in all
three jobs. The lab on 8321 was idle and now runs `0.1.0+8034a6f38d91`, which includes
the table restyle. Fourteen merged, clean worktrees were removed (branches kept); the
batch 3 and 4 evidence worktrees and the 22 December one stay.
