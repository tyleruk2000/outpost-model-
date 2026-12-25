# Independent review of locked batch 3, 25 December 2026

**Verdict: confirmed, with corrections made and limits stated.** I found no blocking
defect in the changes for lab-cb9 and lab-dvy (5dea7cd9 to ae15424e on
`worktree-agent-ab2bf756033a32531`, on top of main at e17403f1), nor in the evidence for
the four measurements at 751d0770. I corrected three statements in the report and one in
the Hub record, made the guide's figures say what was measured, and added tests for gaps
in the error-output change. One question about the approved scope (a sixth "piece"
message) is the owner's. This review supports the relock in 751d0770. It grants no
approval or activation for the owner's lab.

I am a second agent and did not build any of this. I worked in the builder's worktree.
My scripts, logs and records are in its git-ignored `.evidence/review-2026-12-25/`. That folder's `MEASUREMENTS.sha256` lists all 64 files, and its SHA-256 is
`73c779db34deaba1d7ac79019e1ba91807286a6948ae2dd73ae964cd99876750`.

## Evidence and corrections

- The reviewed report is `reacceptance-2026-12-25.md` as committed in ae15424e, SHA-256
  `57ed96352e9d1a7cf9fa8b7c19001b58df91b91a2c7083fdc1563d7c4faef46a`. The diff
  e17403f1..ae15424e hashes to
  `07ed6a7ef550261f610aa62a8d0c21c2c7f321ae46d4ce73d23a95dd8043e70a`. After my
  corrections (f3ef3522) the report hashes to
  `99d8e0e41abea6ab9ff2409ebd8da7f737969d78f72622f8b2f44eb0d51176a2`.
- **Corrected: what the error-output figures are.** The supervisor counts the bytes it
  *reads* after the first 64 KiB. Anything a child writes after its last reply is never
  read. So 66,516 is what the supervisor read from the base arm, not what the child
  wrote. The report and `docs/chat-model-fine-tuning.md` now say "read".
- **Corrected: the number of warnings.** The report said the base arm's output "is 224
  macOS ... warnings". The kept 65,536 bytes alone hold 225 "Error creating directory"
  warnings, the last cut off at the limit. The 980 counted bytes were not kept, so what
  they said is not known.
- **Corrected: Stops in the Hub runs.** The report and `measurement.json` said one Stop
  meant for the model call "did not land". There were two such runs, m8 (in the runs
  session) and s2 (in the stops session). In neither was a Stop sent: `measure.py` waits
  for the page to show the stage `call`, and the page calls that stage `running_model`.
  The record had renamed both runs (`RENAME` in `hub_record.py`) and named only s2. A Stop
  during the model call was not measured on 25 December. The record, its README and the
  report now say so.
- **Guide wording.** `docs/chat-model-fine-tuning.md` said macOS writes a warning "each
  time it cannot save a graph cache". The warnings say the child has no permission to save
  `mpsgraph-…` files in the folder `com.apple.MetalPerformanceShadersGraph`. "Each time" was
  not measured. The guide now quotes what the warnings say and gives both runs' figures.
- `MEASUREMENTS.sha256` manifests. I checked every entry against its file. **GPT-2:**
  24,978 entries, none wrong; the manifest's SHA-256 is `87dddad6…`, as reported. 34
  files on disk are not listed: the llama.cpp clone's `.git` files and the built dylibs
  under `qwen/llama.cpp`. The 22 December manifest left the same kind of files out.
  **MPS:** 27 of 27 match, `3b715bbe…`. **Hub:** 69 of 69 match, `a20fcbc7…`. Neither
  of those two folders has an unlisted file. The GPT-2 manifest uses one space between
  hash and name, so `shasum -c` does not read it. I checked it with my own script.
- **Fresh at 751d0770, not copied forward.** Each folder's `commit.txt` names 751d0770.
  `relock-before.txt` and `relock-after.txt` give the four new identities. All six MPS
  receipts carry `stderr_discarded_bytes`, which the code before 5dea7cd9 did not write.
  The device check names probe revision `f513df10…`, the new `chat_tuning_device`
  identity. The GPT-2 checker found `source_revision` `ed341edf…` in every launch and
  supervisor receipt. All evidence files are dated 25 December, and every run ID differs
  from 22 December's.

## Scope

`git diff e17403f1..HEAD` changes four source-locked files:
`server/modellab/tuning/chat_process.py`, `server/modellab/fine_tuning/gpt2_contracts.py`,
`server/modellab/tuning/chat_lesson_contract.py` and
`examples/standard_tools/gpt2_product/supervision.py`. The last change adds
`hub_lesson/jobs.py` to `SOURCE_FILES`, which the runtime check needs if the file is to
join the lock. One member was added, `server/modellab/hub_lesson/jobs.py`, and none was
removed. `jobs.py`'s own bytes are unchanged. No other locked file's bytes moved. The four
unmoved locks (`chat_export`, `chat_notes`, `chat_tuning`, `gpt2_tuning`) have no changed
member, and their folders under `runtime/` are byte-identical to e17403f1.
`python scripts/relock.py --check` reports all eight unchanged, before and after my
commits. I hashed every member of every lock on disk and against `git show 751d0770`. The
digests are as reported: `gpt2_product` `ed341edf…` (47 members), `chat_tuning_device`
`f513df10…`, `chat_tuning_evaluator` `2639a68d…` and `hub_models` `fb488140…`.

## Change A: the error-output limit (`chat_process.py`)

The new code reads up to 64 KiB of error output at a time. It keeps
`block[:max(0, 65536 - len(kept))]` and adds the rest of the block to
`_stderr_discarded`, under the state lock. The receipt writes the count.

- **Drained.** The stderr descriptor stays in the poll set after the limit, so a child is
  never left blocked on a full pipe while a command waits. As before, error output is
  read only while a command waits for its reply. A child that writes between commands
  was not drained before either.
- **Memory.** Never more than 65,536 bytes are held, whatever the child writes.
- **Boundary.** Exactly 65,536 bytes are all kept and count 0. 65,537 bytes keep 65,536
  and count 1. A two-byte character split at the limit leaves its first byte in the log.
  The log holds raw bytes, and nothing in the lab decodes `stderr.log`.
- **Locks.** The count is taken under the state lock while the I/O lock is held. The
  existing code already takes them in that order (`_raise_failure` inside `_io_lock`).
  Nothing takes them in the other order, so no new deadlock is possible.
- **Subclasses.** The counter is set in `_ensure_lifetime`, which the evaluator's and the
  device probe's own `__init__` call. So they get it without a change to their locked
  files.
- **Downstream.** Every reader of the receipt reads named keys. None checks the key set,
  so the new key breaks none. `chat_evaluation.py:292` still treats
  `native stderr bound` as an operational refusal. `NativeWorker` can no longer raise it,
  so that entry is dead but harmless. Removing it would be a change to a locked file and
  was not approved. The GPT-2 supervisors (`gpt2_product/supervision.py:661`,
  `gpt2_tuning/supervision.py:522`) keep their own fatal 64 KiB bound. The change does
  not touch them, and the guide's sentence is about this lesson's children.
- **Stop and timeouts.** `check_stop` and the stage deadline still run on every pass of
  the read loop. A child writing without end is still ended (see below).

The builder's test (300,000 bytes over three commands) is sound. Its
`test_error_output_under_64_kib_is_kept_whole` writes no error output at all, so it shows
only the zero count. I added (1faffb18) three boundary cases and a child that writes
error output without end and never replies, ended by Stop and by the stage deadline. In
each, the child's exit is confirmed, only 65,536 bytes are held and over 1 MB is counted.
7 passed. I then mutated `chat_process.py` and restored it byte for byte (`cmp`, and
relock unchanged). Every mutation fails:

| Mutation | Result |
|---|---|
| stop reading stderr once 64 KiB is kept | hangs (killed at 150 s): the builder's child blocks on a full pipe |
| cut at 65,535 | 6 failed |
| no count | 5 failed |
| count `len(block) - room` | 1 failed |
| no cut | 5 failed |
| the old fatal bound | 5 failed |

## Change B: `jobs.py` in `gpt2_product`

I appended one byte to `server/modellab/hub_lesson/jobs.py`. `relock.py --check` then
reported `gpt2_product ed341edf… -> 5035d395… differs: server/modellab/hub_lesson/jobs.py`,
and `gpt2_product.supervision.checked_sources()` refused with "trusted GPT2 source
changed". I restored the file and the lock read unchanged again. The file is truly in the
identity.

**My view on `chat_process.py` joining `gpt2_product` (the owner's decision).** I
recommend against it. `jobs.py` imports only `ModelSlotBusy` from `chat_process.py`, a
fixed `LabError` (409, `model_slot_busy`). `take_flock` raises it and
`flock_held_elsewhere` catches it. `inspect_jobs`, the function the locked guard calls,
uses neither. Adding `chat_process.py` would make every chat-supervisor change (such as
this batch's) move the GPT-2 identity and require a new GPT-2 acceptance, for a
dependency on one exception class. `chat_process.py` is already locked three times
(`chat_tuning_device`, `chat_tuning_evaluator`, `hub_models`). A related point: the Hub
supervisor `hub_lesson/process.py` (in `hub_models`) imports `LAUNCHED` from `jobs.py`,
which is not in `hub_models`. That is the same kind of one-constant dependency.

## Change C: the token wording

The five changes read correctly, in British spelling, and say "token" where the old text
said "piece". Identifiers and stored keys (`piece`, `pieces`, `_piece`) are unchanged. No
test, web text, glossary entry or guide quotes any of the old or new sentences. I
searched the whole repository apart from `node_modules`, `.venv` and the hand-over
records. No sixth change slipped in.

**For the owner.** The ledger records approval for "the five remaining server wordings".
The 20 and 21 December note named `gpt2_comparison.py` among the files that still said
"token piece". `server/modellab/fine_tuning/gpt2_comparison.py:130` still raises
`'Original token pieces differ'`. The builder's five are four messages and one docstring
(`TokenSources`, `chat_lesson_contract.py:454`). Commit d305014f's title says "five
messages and a docstring", which miscounts. If "five wordings" meant five messages, the
intended set was probably the four changed messages plus `gpt2_comparison.py:130`, and
the docstring was not among them. The builder flagged the line and left it alone, which
was right. Changing it needs the owner's word and moves `gpt2_product` again.

## Measurements

What I reran: the MPS comparison, and the Hub lesson's runs and stops. What I recomputed
from raw records: GPT-2, chat export and the Hub records. I did not rerun the GPT-2
acceptance, the chat export or a Hub download.

**GPT-2.** I adapted the 22 December review's checkers (`check.py`, `man.py`, `g.py`,
`loss.py`, `stages.py`, `q.py`) to the new folder, run IDs and port. They parse raw
safetensors, launches, receipts, profiles, HTTP exchanges and Parquet. Everything the
report states agrees:

- The main lab had 115 launches with receipts: 114 exited 0 and one was the deliberate
  −9.
- The peak child RSS was 2,489,729,024 bytes. The least memory available with a child
  alive was 12,952,027,136 bytes, over 9,084 samples.
- The largest error in the first AdamW update was 1.4953 × 10⁻⁸. The control's 40
  replayed states match with no metadata exclusions. Clipping was needed at updates 2,
  3, 5, 24, 29, 33, 35 and 37. The norms agree within 2.36 × 10⁻⁷, as reported.
- Stop and Continue: 01a11a0b0c8b = 10f1a9a4dd64 and b8423203c5a4 = de7ee640c83b over 4
  states, the continuation a76c44e826de = control c71149e9d0f2 over 41, and 9e3f8ac63f55
  is a 2-state prefix. Losses are equal in each pair.
- My NumPy forward pass gives held-back losses within 1.4 × 10⁻⁷ of all six reported
  values (390 and 518 targets).
- Faults: the deadline was observed 0.20 s after expiry. The pad was 1,073,741,825
  logical bytes with 0 allocated. The corrupted base differs only at offset 14,944 (0 to
  1). The archived index matches. All 78 journal links hold.
- Hub rows: 18 for training and 2 held back per dataset, then 2,078 and 450 targets. The
  two `work_refused` jobs, one with a launch and one without.
- 19 of the 40 replay files are byte-identical; equality is of named content.

**Chat export.** `q.py` checked the inputs, receipts, the 12 update records and every one
of the 596,049,920 values in each GGUF file. The figures agree: losses 0.800 to 0.227,
0.627 to 0.268 and 1.519 to 0.367; merge 0.000290871; base 0.038929; merged 0.036804;
file hashes `73dca7f5…` and `30df8488…`.

**MPS comparison, rerun** (`.evidence/review-2026-12-25/mps/`, at f3ef3522 with the same
locks). It took 116.8 s; the builder's took 114.9 s. Every case of both arms completed.
The saves at 0, 1, 4, 6, 8 and 12 were bit for bit equal to the 21 December reference,
and all losses were equal.

| | Builder's run | My run |
|---|---|---|
| Base arm: bytes read, kept + counted | 66,516 = 65,536 + 980 | 66,529 = 65,536 + 993 |
| Tuned arm | 57,764 | 57,756 |
| Training children | 22,176 and 22,172 (and one with 0) | 22,176 and 22,174 (and one with 0) |
| Device probe | 292 | 292 |
| Children exiting 0 with exit confirmed | 6 of 6 | 6 of 6 |

The base arm is only about 1 KiB over the limit in both runs. That margin was what the
old code lost the last case to.

**Hub lesson.** All nine kept files (eight model files and the picture) match
`manifest.json`'s sizes and SHA-256. In all, 604,641,231 + 173,131 = 604,814,362 bytes,
and the weights are `d00ca85d…`. The lab binds its receipt to each file's inode and
modification time and refuses hard links. So I ran from APFS clones of the kept files.
I hashed every clone against the pins and pointed the clones' receipts at their own
inodes. There was no download. My lab ran on port 18492 and listened only there. Its
`measure.py` was the builder's with the port changed. Every example run with three
phrases gave maps `eca47a0f…` (6 of 6). Every other picture gave the same maps hash as
the builder's run of it. Finished runs took 5.3 to 6.7 s, with sampled peaks of
726,237,184 to 1,500,839,936 bytes. The early Stop ended its child with −15, exit
confirmed. m8 and s2 again finished without a Stop being sent. Both refusals gave 422
with the same codes. No `child.py` process was left.

## The ports, `data/` and `~/.modellab-owner-lab/`

The builder's session record shows its first `measure.py` (written 15:15 UTC). That
version had `listening(port)` call `socket.connect_ex(('127.0.0.1', port))`. The download
run at 15:27:51 called it once for 8321 and once for 8399, and once for its own port.
8321 was listening (the owner's lab), so one TCP connection was opened and closed with no
data. 8399 had no listener. At 15:28:30 the function was replaced with
`lsof -nP -iTCP:<port> -sTCP:LISTEN -t`. The kept `measure.py` is that later version, so
the script that made the download record is not kept as it ran. The report says so in
substance.

I read every tool call in the builder's session that names 8321, 8399, the owner's
`data/` or `~/.modellab-owner-lab`. There was no other contact with either port. The only
reads of `~/.modellab-owner-lab` were a listing and the Qwen files read as copy sources.
The GPT-2 conditions gate connects only to its own port, 18490. No file under
`~/.modellab-owner-lab` or the main checkout's `data/` was changed after 14:59 on
25 December (`find -newermt`). The owner's lab's log was last written at 09:40. I used
only `lsof` on 8321 and 8399, never a connection. My own processes used 18492 and
nothing else. Nothing of mine is left running.

## Other observations

- The derisk, fault-deadline, main and sequence stages began while other agents'
  Playwright and Chrome processes ran (the gate's `competing` field). It records them but
  does not wait for them. Each stage began below a load of 8, and all results matched
  bit for bit. On 22 December no competing processes were recorded.
- The builder's server suite at 751d0770 had one failure,
  `test_measurement_names_the_current_lock`. That was expected, because the Hub record was
  updated only in c12a5cce. The report gives no gate counts.
- The builder's commit trailers say `Claude Opus 5.5`, and the common brief asks for
  `Claude Fable 5.2`. History was not rewritten. My commits name the model that made
  them.
- `docs/CURRENT-STATE.md` lines 555 and 556 still say the MPS base arm loses its last
  case at the 64 KiB limit. That text is the coordinator's to change at the merge.

## Tests

Server, `cd server && uv run pytest` in full at f3ef3522: 8,390 passed, 41 skipped, 4 expected failures and **1 failed** in 335 s. The failure was `test_child_exchange.py::test_no_descriptor_is_left_open_on_any_path`: an xdist worker held one more open descriptor (27, not 26) after the test than before it. Nothing in this batch touches that module or its child runner. The test passed three times alone and with its file and `test_chat_tuning_process.py` (58 passed), so I count it as a flaky count of the whole process's descriptors, not a fault of this batch. It is still a failure of the full run, and the coordinator's gate run should check it. Examples (`uv run --locked --offline pytest -q` in
`examples/standard_tools`): 629 passed, 9 skipped. Web, for the guides and the Hub lesson's
recorded measurement: 16 files, 231 tests passed. Targeted: `test_chat_tuning_process.py
-k error_output` 7 passed, `test_hub_lesson_measurement.py` 9 passed, `test_docs.py`
30 passed.

## Limits

The GPT-2 inputs were authored random models, and the Hub folder states and the
publication interruption were staged. No physical exhaustion, power cut, Ollama import,
Stop during the Hub model call, CPU chat comparison or Hub Reproduce command was measured
on 25 December. I reran only the MPS comparison and the Hub runs. The rest I recomputed
from retained records, which cannot show every instant. No approval transfers to another
source identity.
