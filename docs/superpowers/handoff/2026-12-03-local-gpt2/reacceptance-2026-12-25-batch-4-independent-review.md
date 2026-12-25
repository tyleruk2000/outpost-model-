# Independent review of locked batch 4, 25 December 2026

**Verdict: confirmed, with one correction to the report, one fault fixed outside the
locks, and one older fault left for the owner.** The two approved wordings are the only
changes to locked bytes, the relock is right, and the measurements at b40ad4d8 are fresh
and say what the evidence shows. This review supports the relock in b40ad4d8
(`gpt2_product` `c1575a7d…`, `hub_models` `685b81c2…`). It grants no approval or
activation for the owner's lab.

I am a second agent and did not build any of this. I worked in the builder's worktree
(`agent-aa39af9d33e728157`, branch `worktree-agent-aa39af9d33e728157`, commits 575a890c to
48f96df3 on 970383b8). My scripts, logs and records are in its git-ignored
`.evidence/review-2026-12-25-batch-4/`. Its `MEASUREMENTS.sha256` lists all 99 files (the
cloned model files included), and its SHA-256 is
`d801fb2a4de7f862c3419f52fa3cd663f7df8c2861322d59aaafb36e7703b31c`.

## Evidence and corrections

- The reviewed report is `reacceptance-2026-12-25-batch-4.md` as committed in 23757425,
  SHA-256 `14077a85f4375a8841785febbcd1ad4e6f96f915e227b4158132ca27341192b7`. After my
  correction it hashes to
  `b1256e638e3fd9830e093c6a07917a677cb31fb6aa0ce05fb234368013272365`.
- **Corrected: what the old Hub hint pointed at.** The report said the old hint pointed
  "at a message that cannot stay after a restart". It can (see wording B). The report now
  says so. The new wording is still true and is the better text.
- **Fixed (352fd86e): a Stop while the model files are checked.** In my rerun, under a
  one-minute load of 97 from other work, the check of the 604 MB of model files took more
  than a second, and the 1.0 s Stop landed in it. The run ended `failed` with
  `hub_model_files_changed`, whose hint says to remove the files and download CLIPSeg
  again. The cause is in `hub_lesson/assets.py._verify`: a Stop raises
  `InterruptedError`, which is an `OSError`, and `except (OSError, …)` turned it into
  "changed". `assets.py` is in no lock. The fix re-raises `InterruptedError`, so the run
  reads as stopped (`runs.py` already handles it). A new test failed before the fix and
  passes after it. The builder's runs did not meet this because their check finished in
  about 0.3 s.
- **Design spec (504b105b).** `docs/superpowers/specs/2026-12-20-hub-model-lesson-design.md`
  still quoted the old hint "as Chat says". Chat no longer says it. The line now gives
  the new hint and says what it replaced.
- `MEASUREMENTS.sha256` manifests: I checked every entry against its file. GPT-2 attempt 1,
  129 entries, `b5c62c75…`; attempt 2, 8,996, `81847fe8…`; attempt 3, 24,732, `cca0bb77…`;
  Hub, 105, `7b2796e2…`. All match, and each manifest's own SHA-256 is as reported. The
  Hub manifest lists every file in its folder. Attempt 3 leaves 34 files unlisted, the
  llama.cpp clone's `.git` files, as batch 3 did.
- **Fresh at b40ad4d8, not copied.** Every folder's `commit.txt` names b40ad4d8, and each
  GPT-2 folder's `expected-source-revision.txt` names `c1575a7d…`. My checker found that
  revision in every launch and supervisor receipt of every attempt 3 workspace (19,206
  files hashed), and every run ID differs from batch 3's. The Hub record was written by
  scripts dated this evening and its clones' receipts name their own inodes.

## Scope

`git diff 970383b8..HEAD` (before my commits) changes two locked files, each in one string:
`gpt2_comparison.py:130` and `hub_lesson/process.py:156`. The other twelve changed files
are tests, the two `source-hashes.json`, the Hub record and README, the report and three
guides; none is a lock member. In each `source-hashes.json` only that file's line moved.
`relock.py --check` at 970383b8 gives `ed341edf…` and `fb488140…`, and at the head of the
branch all eight unchanged, with `gpt2_product` `c1575a7d…` and `hub_models` `685b81c2…`,
as the report says. I hashed every member of every lock on disk and in `git show b40ad4d8`:
all equal. `chat_export`, `chat_notes`, `chat_tuning`, `chat_tuning_device`,
`chat_tuning_evaluator` and `gpt2_tuning` have no changed member and the same digests as
at 970383b8.

**Main.** `main` is at e40d24a3, 52 commits past 970383b8. None of the 87 files they
change is a member of any lock or a `source-hashes.json`, and none overlaps this branch.
`git merge-tree` merges cleanly (tree `064a1139…`), and `relock.py --check` on a scratch
merge reports all eight unchanged. I did not merge.

## Wording A: `gpt2_comparison.py`

The comparison runs two observations, of the step 0 save and of the chosen save
(`for source in (zero, chosen)`). It then joins their top tokens into one map from token
ID to text and raises when an ID already in the map comes with other text. Within one
arm the IDs cannot repeat: `_arm` refuses unless the reported IDs are exactly the eight
likeliest, each once. So the only way to raise is that the two saved states' observations
give one ID different text, which is what the message says. Strictly, the text comes
from the tokeniser each observation runs, not from the saved state, but both
observations are checked to use the same tokeniser revision, so the plain wording is
fair. British spelling, plain words.

It reaches no person: the job's error is `comparison_reason(error)` or
`refusal_reason(error)`, and both give fixed text (`work_refused` for a `ValueError`).
Nothing logs it. No test, web text, glossary entry or guide quoted the old or the new
sentence. The builder's test makes the second arm name token 0 `other`, with the same IDs
in both arms, and checks the exact message.

## Wording B: `hub_lesson/process.py`

The hint shows when a run ends `teardown_unconfirmed`. There are two ways in, and I
traced both and ran each with the stand-in child (`probe/test_restart_probe.py`):

1. **The child's exit was not confirmed** (`process.py:559`). The receipt says
   `child_exit_confirmed: false`, the folder is unsettled, and the lab keeps the slot and
   the flock for the rest of its life. Run refuses with the same code and Clear refuses
   (`hub_run_not_clearable`), so restarting the lab is the only way to free the slot. At
   start the sweep checks the flock. If nothing holds it, the folder is removed and the
   page shows no run. If the child still holds it, the folder is kept and the page says
   "An earlier run may still be ending", whose hint names restarting the computer. Here
   the new hint is true in every case.
2. **The exit was confirmed but the slot's release was refused** (`runs.py:563`:
   `lease.confirm_teardown()` raises, for example when the worker's generation changed).
   The receipt says the exit was confirmed, so the folder is settled. A restart frees the
   slot (`busy()` is false afterwards). But the restarted lab loads the saved run as it
   was: state `teardown_unconfirmed`, heading "The model process may still be running",
   the same message and the same "Restart the lab to free the slot" hint, and "The lab
   keeps the model slot held", which is no longer true. Clear still refuses. Only Run gets
   out, because it removes other folders. Restarting the computer, which the old hint
   offered, would not change this either: the state is in `state.json`.

So the new hint says only what the code does, and nothing useful was lost: the
escalation to restarting the computer now lives only in the "still ending" hint, which is
the one case where a child may truly still be running. The fault in case 2 is older than
this batch and lies in `runs.py._sweep`, which is in no lock: it should not load a settled
folder as `teardown_unconfirmed`. What it should say instead (the run may have finished)
is a wording choice, so I left it for the owner (below). Case 2 needs a lease refusal
after a confirmed exit, which I have not seen happen outside the probe.

The web test now quotes the new hint, and `RunStep.test.tsx` passed (85, as the builder
reported). The server test checks the exact hint and keeps its
other checks.

## Measurements

What I reran: the Hub lesson's runs, stops and Reproduce commands. What I recomputed from
raw records: GPT-2 attempt 3, the chat export, the Hub-rows stage, the Hub record, and the
per-update times of attempts 2 and 3 and batch 3. I did not rerun the GPT-2 acceptance or
the chat export.

**GPT-2 attempt 3.** I adapted batch 3's review checkers (`recompute/`: `check.py`,
`man.py`, `g.py`, `loss.py`, `stages.py`, `q.py`) to this folder, its run IDs and port
18530. They parse raw safetensors, launches, receipts, profiles, HTTP exchanges and
Parquet. Every figure in the report agrees:

- Main workspace: 115 launches with receipts, 114 exited 0 and one −9; peak child RSS
  2,510,782,464 bytes; least available memory with a child alive 13,359,808,512 over
  9,183 samples. Every launch and receipt names `c1575a7d…`.
- First AdamW update: largest error 1.4953 × 10⁻⁸. Control 51d1e98e1bf6: 40 replayed
  states equal in named content (20 byte for byte); clipping at 2, 3, 5, 24, 29, 33, 35
  and 37; recovered norms within 2.36 × 10⁻⁷.
- Stop and Continue: 25b8b426c7ca = f44bd60e6ab5 and afcc576ee3a8 = c91ab5f57dca over 4
  states; continuation bb35715f2587 = control over 41; 381a281ccfbc a 2-state prefix.
  Losses equal in each pair.
- My NumPy forward pass gives the six held-back losses within 1.4 × 10⁻⁷ (10.913001,
  8.032474, 5.424791 over 390 targets; 5.561012, 5.560510 over 518).
- Gates: 14 stage starts, highest one-minute load 7.80. Faults: the countdown's last
  reading was 0.56 s and the deadline was observed 0.35 s after it passed; pad
  1,073,741,825 logical bytes, 0 allocated; the corrupted base differs only at offset
  14,944; the archived index matches; all 78 journal links hold.
- Hub rows: 18 and 2 rows per dataset, 11 documents in the mixed one, then 2,078 and 450
  targets and run fbce3229c504 at step 3; the two `work_refused` jobs, one with a launch
  and one without.
- The audit's 15 checks passed (`audit-console.log`), the trial took 97.0 s and the
  browser spec 37.9 s with `retries: 0`.

**Chat export.** `q.py` checked the inputs, receipts, the 12 updates and every value of
both GGUF files. Losses 0.800 to 0.227, 0.627 to 0.268, 1.519 to 0.367; merge 0.000290871
over 338 positions; base 0.038929 and merged 0.036804; files `73dca7f5…` and `30df8488…`.
All as reported.

**The two failed attempts.** Both are kept whole and named in the report, and the report
is honest about them. Attempt 1's gate log has 424 readings from 17:55 UTC, up to a
one-minute load of 124.5; it started at 19:06:00 at 7.75 (five-minute 24.6), and the
trial's admit failed with `model_slot_busy` while the builder's own Hub stops session
(19:06:12 to 19:06:36) held the native lock. Attempt 2's control 3ae7d75db80c stopped at
its 15-minute limit with 38 states. Its per-update times (from the saves'
`.complete.json` times) were 17.6 to 37.5 s over updates 1 to 18 and then 18.2 to 20.6 s,
the same as attempt 3 (17.4 to 21.0 s, 738.6 s for 40) and batch 3 (17.6 to 19.7 s,
745.4 s). Attempts 2 and 3 ran the same commit, and its 37 losses equal attempt 3's and
batch 3's. So the slow start was the machine, not the code; the only GPT-2 change is an
error string that is not on the training path. The tightened gate (the five-minute load
below 8 as well as the one-minute load) changes only when a stage may start. I diffed
the scripts: apart from that line and the evidence folder, attempts 2 and 3 are
identical, and against batch 3's scripts only the worktree, port, commit prefix, the gate
line, a retry wrapper that reruns `sequence.sh` only after the gate refused with nothing
started, and a printing helper differ. Accepting attempt 3 is sound.

**Hub record.** I recomputed from the raw run files: 24 runs, 11 finished runs of the
example with three phrases, all `eca47a0f…`, equal to the web fixture; finished runs 5.7
to 17.2 s; sampled peaks 877,969,408 to 1,821,147,136 bytes; the EXIF JPEG reported
640 × 480; both refusals 422 with the stated codes; every finished receipt exit-confirmed
with 0; no child left. The sandbox log gives 46, 23 and 23 refusals of the three stated
kinds for the 24 children's process IDs, and nothing else for them. The Reproduce folder
shows exit 0, `Checked 30 packages`, a table equal to the lab's and 371,712 scores equal
value for value.

**The Stops during the model call.** The child opens `model.safetensors` only in
`from_pretrained`, in its load_model stage, so the lsof sighting is at most one load_model
(about 0.1 s) plus one lsof call after that stage began, and never before. In the same
sessions' finished runs of the same picture and phrases, prepare took 0.362 and 0.400 s
and call 0.814 and 0.755 s. So the call began at most about 0.50 s after the sighting
and ran to at least about 1.1 s. stops/s2's Stop went at 0.721 s and the lab answered at
0.90 s: in the call, with room on both sides. runs-2/m8's went at 0.573 s: in the call if
prepare took what it took in that session's m7, but with only about 0.1 s to spare; at
session 1's slower prepare (0.506 s, load 11) it could have landed at the end of prepare.
The inference holds for s2 and probably for m8. Either way, both Stops ended their child
(−15, exit confirmed) after the weights were loaded, and the next run finished.

**Hub rerun** (`hub/`, at 48f96df3, the same locks). `prepare_data.py` cloned the nine
files from batch 3's download with `cp -c -p`; all matched their pins (604,641,231 and
173,131 bytes) and the lab read both folders ready. Nothing was downloaded. My lab ran on
18590 and listened only there; 8321 was listening (the owner's lab) and 8399 was not,
before and after, read with `lsof` only. The machine was not quiet: other agents' work
gave one-minute loads of 77 to 118. Every example run with three phrases gave
`eca47a0f…` (6 of 6), and every other picture gave the builder's maps (`4ebe7566…`,
`4dfa79a2…`, `c4972b4e…`, `3e370fa1…`). Finished runs took 10.0 to 24.5 s and peaked at
1,049,133,056 to 1,791,049,728 bytes, inside the 60 s and 3.5 GiB limits. m8 and s2 were
stopped (−15, exit confirmed) and the next runs finished; under this load the times say
nothing about the stage. The 1.0 s Stop gave the fault fixed above. Both refusals gave
422 with the same codes. 13 children were refused only the same three kinds (20, 11 and
10). The Reproduce commands under `(deny network*)` exited 0, and the table and all
371,712 scores equalled the lab's run.

**MPS comparison and device check.** Not run again, rightly: no member of `chat_tuning`,
`chat_tuning_device` or `chat_tuning_evaluator` changed, and their digests are those
batch 3 measured. `chat_export` did not move either; its re-confirmation ran as part of
the GPT-2 acceptance, as the report says.

## The ports, `data/` and `~/.modellab-owner-lab/`

I read every tool call in the builder's session. None connected to 8321 or 8399; the
only mentions are `grep`s and the `lsof` checks in its scripts. `measure.py` used `lsof`
from its first version. The GPT-2 scripts start servers only on 18530 and unset
`MODELLAB_*` first; each server gets a disposable data folder. The main checkout is read
for two things: the 7 December copy under its `.evidence/` (its listing was the same
before and after) and `tools/llama.cpp`, cloned with `git clone --no-local`. The only use
of `~/.modellab-owner-lab` was the Qwen folder as a copy source; its files are read-only
and dated 20 December. Nothing wrote to the owner's `data/`. I used only `lsof` on the two
ports. My lab used 18590 and has stopped; nothing of mine is left running.

## Other observations

- The builder's examples run at 18:00 UTC (load 60 to 80) had one failure, kept without
  its text; it passed alone and in the later full run. The report says so.
- In `test_hub_lesson_measurement.py` the batch 3 check now pins `fb488140…` as a literal
  instead of the current lock, which is right, as that record measured `fb488140…`.
- Commit trailers name `Claude Opus 5.5`, as the session's attribution asks.

## Tests

Server, `cd server && uv run pytest` in full at 504b105b (my fix included), at a
one-minute load of about 45 to 100 from other work: 8,391 passed, 41 skipped, 4 expected
failures and **3 failed**, in 1,441 s. The failures were
`test_runs_api.py::test_shutdown_stops_an_active_run` (the run still read `running` after
shutdown), `test_exact_run_metadata.py::test_debugger_oversized_metadata_is_safe_during_preparation_and_ready_claim`
("Timed out waiting for the fixture job") and
`test_large_datasets.py::test_a_large_build_stays_under_a_memory_ceiling_far_below_reading_it_whole`
(a queue wait ran out). None of their modules is touched by this batch or my fix. Run
alone, the second and third passed at once; the first failed once more at a load of 45
and then passed three times in a row at head, and twice at 970383b8. Their three files
together then passed (61). I count them as timing failures under load, but they are
failures of the full run, and the coordinator's gate run should check them.

Examples (`cd examples/standard_tools && uv run --locked --offline pytest -q`): 629
passed, 9 skipped, in 345 s.

Targeted, after my fix: the Hub lesson's assets, runs, process and measurement tests,
`test_gpt2_comparison.py` and `test_chat_ownership_hub_lesson.py`, 241 passed;
`test_docs.py` with `test_hub_lesson_measurement.py`, 40 passed. Web,
`pnpm test src/features/hubLesson`: 12 files, 194 tests passed (`RunStep.test.tsx` 85).

## For the owner

- Case 2 of wording B: after a restart, a run whose child's exit was confirmed but whose
  slot release was refused still reads "The model process may still be running", with
  the restart hint and no Clear. The fix is in `runs.py` (in no lock). It needs a choice
  of what the page should say then, for example that the model process ended and the run
  gave no result.

## Limits

The GPT-2 inputs were authored random models, and the Hub folder states and the
publication interruption were staged. No physical exhaustion, power cut, Ollama import,
MPS or CPU chat comparison was measured. That the Hub Stops landed in the model call is
inferred from stage times. My Hub rerun ran under heavy load from other work, so its times
are not comparable. I reran only the Hub lesson; the rest I recomputed from kept records,
which cannot show every instant. No approval transfers to another source identity.
