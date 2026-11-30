# Manual learning Batch 2A implementation

## Scope and review

Implemented `examples/lab_lifecycle.py` and `server/tests/test_lifecycle_example.py` on the owner's currently authorised `main` at `5754684`. Both are new files awaiting the controller's review and integration. The controller owns the wider gates and the guide/UI half of this batch.

| Owned file | Git blob | SHA-256 |
| --- | --- | --- |
| `examples/lab_lifecycle.py` | `211f94b` | `6c484f53a11217e0c5796554a5820f198faca018f67bca701f92a3c92d70a7f4` |
| `server/tests/test_lifecycle_example.py` | `619f160` | `7abc5b9da32693cbd3af2cef380e172e61595e9c99797dd4523e4aa0039cf06c` |

The scoped diff is `/private/tmp/modellab-manual-batch2-cli.diff` (SHA-256 `b8c4f1450cdac2d72ec560d76799e606cacdcbe18f687568a8b5db37ba734e42`). The scoped diff contains two added paths, 433 and 373 lines respectively. Both scoped `git diff --no-index --check` calls reported no whitespace errors. No commit made.

## Review points

- Python standard library client connects directly to `127.0.0.1` and a required numeric port. The transport never reads proxy configuration or follows a redirect. It uses neither cookies nor credentials. Checks cover initial empty catalogues and `GET /api/system` before every POST. The literal `network: false` and canonical data folder must match the caller's existing practice directory. The run catalogue check passes `read_only=true`.
- The destination must be a fresh file under the supplied practice folder. Directory handles opened with `O_NOFOLLOW` and inode checks refuse linked or replaced directories, and an exclusive temporary file plus an atomic non-overwriting link publish only the finished JSON. The client removes its own temporary evidence file and leaves all server records intact. macOS and Linux are the intended environments given the directory-descriptor and timer primitives.
- The editable request uses the current browser lesson default corpus `hello\nhello\nhello\nhelp help` with input `hello heloo`, immediately after reading preparation evidence. The script checks the saved tokeniser catalogue is still empty afterwards. The actual order is **dataset → editable fit → saved Character fit → training → comparison**. The learner guide's stage table should follow that order.
- The one deadline is 120 seconds from lesson start. The socket timeout and POSIX timer bound each HTTP operation by the remaining overall time. An admission transport error, invalid receipt or 5xx is uncertain and is never retried. Later failure output includes the known run ID. The existing practice server can be inspected after either outcome.
- The evidence keys are `dataset_id`, `tokeniser_id`, `run_id`, `steps`, `prompt`, `retained_ids`, `input_identity`, `dataset` (`ready`, `split_pages.train`, `split_pages.val`, `pipeline`), `tokeniser`, `tokeniser_lesson` (`request`, `result`) and the full `comparison` as the server returned it. Split pages are the first saved page of each split with source segments. The preparation response is the Pipeline state before tokenisation. The input identity duplicates the comparison's fixed dataset/tokeniser IDs and the tokeniser and ordered split-ID digests. The comparison also includes model revisions, prompt token text, odds, weight, saved losses/samples and measurement-match evidence. Terminal presents the actual leading piece, saved losses and samples, and weight change with rounding only for display.
- The exercise explicitly requests the built-in sample. Optional dataset export was omitted per the CLI brief. UI and guide integration and the wider repository gates are the controller's work. No dependencies were downloaded. Only fresh disposable labs on loopback were used. The existing lab and Outpost were left alone.

## API path and test evidence

Normal path in order after the initial destination, system and empty catalogue checks.

1. `POST /api/datasets` with `{"name":"Terminal practice","sources":[{"type":"sample"}]}`. Read `GET /api/datasets/{dataset_id}` until Ready.
2. `GET /api/datasets/{dataset_id}/data?split=train&with_origin=true`, then the same with `split=val`; `GET /api/datasets/{dataset_id}/pipeline`. Check preparation identity against the saved dataset.
3. `POST /api/tokenisers/lesson` with the editable inputs, and check the saved catalogue is still empty.
4. `POST /api/tokenisers` with `{"dataset_id":"<saved dataset ID>","type":"char"}`. Read `GET /api/tokenisers/{tokeniser_id}` until Ready and check the dataset and type.
5. `POST /api/training-lesson/runs` with the two saved IDs. Read `GET /api/runs/{run_id}` until Finished and require 24 actual completed updates and full checkpoints 0, 12 and 24.
6. `POST /api/runs/{run_id}/training-lesson` with `{"earlier_step":0,"later_step":24,"text":"Water"}`. Validate the comparison match against saved provenance and publish the fresh evidence file.

Focused command from `server/`:

```sh
env UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server uv run --offline --no-sync pytest tests/test_lifecycle_example.py -q --tb=short
```

- RED, prior to introducing the client, was **18 failed in 3.22s** with the missing `examples/lab_lifecycle.py` entry point. The real app was available. A first implementation run passed 17 cases. Redirect handling ran correctly and the test expected lowercase `redirect` while the note used capitalised `Redirect`; the assertion became case-insensitive. The second RED run reproduced missing measurements in stdout and a valid-looking run ID with an unrecognised admission status being used to poll. Both are now covered.
- GREEN was **20 passed in 9.16s**. Tests cover the real app training and cross-checking raw API responses and real checkpoint files, a fresh path with spaces and apostrophes, mismatch and nonempty real catalogues, invalid network values, redirect refusal, unsafe destinations, missing full checkpoint 12, failed run status, stalled HTTP deadline, rejected/lost/malformed/unknown-status admission without retry, and destinations created or replaced during the work. Tests use a fresh real Uvicorn lab or a local scripted HTTP peer to exercise error paths. The task's listener permission was separately approved after the workspace tool initially disallowed local socket bind.

## Literal learner instructions verified

With an installed core environment, Terminal 1 ran the following lines from the checkout. Before running them, the test shell was given a freshly made `TMPDIR` containing spaces and an apostrophe, `UV_NO_SYNC=1`, the existing offline cache path and `PYTHONPATH` for this checkout (the installed editable package otherwise pointed to an older checkout).

```sh
practice="$(mktemp -d "${TMPDIR:-/tmp}/modellab-practice.XXXXXX")"
printf 'Practice folder: %s\n' "$practice"
MODELLAB_DATA="$practice" PORT=18321 MODELLAB_THREADS=1 MODELLAB_NETWORK=0 MODELLAB_BIND=127.0.0.1 uv run --project server --offline --no-sync python -m modellab
```

The process printed `/private/tmp/Model lab learner's terminal.oNmR6T/modellab-practice.OSV9bI`. The listener was `127.0.0.1:18321`. In a separate Terminal 2 process, proxy variables pointed to an unused loopback port and no-proxy exceptions were empty. The exact guide command was supplied and the practice path pasted into `read`.

```sh
printf 'Paste the practice folder from Terminal 1, then press Return: '
IFS= read -r practice
python3 examples/lab_lifecycle.py --port 18321 --data-dir "$practice" --evidence "$practice/lesson.json"
```

Client exit status was zero. Exact stdout after the shell read prompt:

```text
Practice data directory: /private/tmp/Model lab learner's terminal.oNmR6T/modellab-practice.OSV9bI
Dataset ID: 60450a3af78c
Dataset ready: 17802 training characters, 1977 validation characters.
Editable tokeniser lesson: 5 recorded merges, no saved tokeniser.
Tokeniser ID: c3dff0442df2
Saved Character tokeniser ready: 57 vocabulary entries.
Run ID: 2b186305fa4a
Full checkpoints: 0, 12, 24
Comparison: steps 0 and 24 on 'Water', retained IDs [29, 31, 50, 35, 48].
Matched loss windows: yes.
Step 0 leading piece: 'r' (3.33%).
Step 0 saved loss: training 4.0530, validation 4.0568.
Step 0 saved sample: "Rm',EeStSfIM\n;ESio?FhvNtPYx\n?KGv;D-\n?wkkaDb\n-?ppERqzjbqBd,.CjjAflPTdoy:Fhvvwc'TA wt�bNNFhBhlri�.kd-?ysFK\nS:-PYHoBxr,LTadiYFj\nAKEG,Lb?RsPSRcpyryS#DpTE. #Lmm\no-KGMN##NTFg PwHwh#pPFt,YNrfkhMM,mts;T:AAgAR"
Step 24 leading piece: ' ' (18.92%).
Step 24 saved loss: training 2.9764, validation 2.9952.
Step 24 saved sample: 'eo  aletelbe  ahnr anteseit  eat a  Etooial  asrSerynis n  aooanreinrv eotttm l  tt\nieeaoaopso Yon ausae i  inas ts eilmnhao aead en hsehemrurue asha   erp s eaee  egBn htatn seat lesnonee rts i a n h'
Weight change: +0.023894.
Evidence: /private/tmp/Model lab learner's terminal.oNmR6T/modellab-practice.OSV9bI/lesson.json
The numerical results belong to this run. See One training step in Guides to read the comparison.
```

`python3 -m json.tool "$practice/lesson.json"` parsed the file. A separate HTTP check validated the exact live practice folder first, then matched the persisted full comparison to a repeat API comparison and the retained IDs to the saved tokeniser's independent `POST /api/tokenisers/{id}/encode` response for `Water`. The run status was Finished at 24 out of 24 actual updates. Comparing twice only read the same saved checkpoints. The hashes below preserve the identity of the records.

| Verified record | Value |
| --- | --- |
| System version | `0.1.0+5754684` |
| Evidence JSON SHA-256 (36,356 bytes) | `9636fd70f371ecff2ed869ecedaf17df8ee86c318c02a0bb1332c8ed8057490b` |
| Dataset fingerprint | `9552a91c646351d6daa373dada4da384e3315859095e5531f750229edef276f3` |
| Tokeniser identity | `be5134c21ad83a3a64fe0ca58753a6e3e6b5815f7a962e148170637df460d5f2` |
| Training IDs identity | `e00454590ccdfc052104c591bf1fbd8c8650ac187d35131512bacee905f8b8a8` |
| Validation IDs identity | `a61e528695cfa626ca7b4f934ea7c5807fa9aeb4a0f71cdd75ae1b75d04a761c` |
| Step 0 checkpoint SHA-256 (456,713 bytes) | `9772117c0534f4c141e10a44d2ebd93499a23c6dcfa6ce795dfb1486b41a61d4` |
| Step 12 checkpoint SHA-256 (1,341,723 bytes) | `50ac48003a4cc4531454a9f2c24268aa392907544c39e3d412d22c9f57c300dd` |
| Step 24 checkpoint SHA-256 (1,341,723 bytes) | `cd97edc62e323cb86c441f9c6e5523913840c9e7513b1753a7b5bc581ce29eaf` |
| Step 0 comparison revision | `8d110a490ca2b7679233cbceb013d5dd451d8c5d27019631ed07eeec859aaa72` |
| Step 24 comparison revision | `1921ab030cf5d6f3631866f4d7e0b22d452b3b6887c97ae5596e9ee41793cece` |

Both separately started practice processes were stopped with Ctrl-C. The first also verified canonicalisation of a real macOS `/var` temporary directory. The practice directories are left under temporary storage as review evidence.

## Correction 1 after independent review

The original two-file diff and first acceptance fixture remain above. The final
client checks the intended path again after the atomic link and requires the
same directory identities and inode as the file it wrote. If that check fails,
the command returns a save-stage failure with the run ID and says a file may
remain from the attempt. POSIX offers no conditional unlink by inode, so the
client leaves the uncertain final name and any competing file for inspection.
The ordinary temporary source cleanup still uses its pinned directory handle.

Comparison validation now checks that losses are explicit nulls or finite,
non-negative values representable as floats and that the sample and its
settings have the API's paired shape. Matched loss windows require both
losses at both steps, a recipe for the same input digests and a null reason.
Unmatched loss windows carry a reason and a null recipe. Terminal displays
any legitimate unavailable loss or sample alongside the measurements that
exist. Out-of-range integer measurements produce the normal comparison-stage
diagnostic.

### Correction tests and frozen scope

From `server/`, the same focused command was run with
`-k 'intended_file or malformed_comparison or legitimately_unavailable'` for
RED. **11 failed in 2.43s**. Both real-link race cases falsely succeeded, invalid
loss/sample states published evidence, oversized loss and weight integers raised
unhandled errors, and valid nulls had no availability labels.

The full focused command then reported **31 passed in 9.92s**:

```sh
env UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache PYTHONPATH=/Users/tylerallen/Documents/projects/outpost-model-/server uv run --offline --no-sync pytest tests/test_lifecycle_example.py -q --tb=short
```

The race regressions move a saved-evidence parent outside the practice folder
during the real link and replace the final file immediately after linking. Both
check the staged failure and absence of a success line. The previously linked
file and the competing replacement survive as applicable. The scripted
comparison regressions exercise string, Boolean, negative, unrepresentable and
null matched loss; invalid sample; unexplained unmatched windows; and
unrepresentable weight. They check for the comparison stage, known run ID and
absence of a success file or traceback. The valid-null case confirms that one
unavailable loss and sample can coexist with the other saved loss, produces
explicit labels and stores the real response unchanged.

| Final owned file | Git blob | SHA-256 |
| --- | --- | --- |
| `examples/lab_lifecycle.py` (475 lines) | `b0016c6a5dc21d9507ee8dc27af04b7825125118` | `e05c8a265a00762de06bbcec1e7f4c801e752c387a19f38018642995e2298483` |
| `server/tests/test_lifecycle_example.py` (484 lines) | `8c2cb178ecbe4a5e9c25d99b99121e8dc9b65af0` | `dbf14da828becc75aa3a7ae665cd3f87e423ea486dc8da7615be8397eaa75819` |

- Correction-only diff against the reviewed files at `/private/tmp/modellab-manual-batch2-cli-correction1.diff` has SHA-256 `a4b93801d5d725aa7c2574cbcb2f3069e43b294b9a0cc434b533593cc18c414c`.
- Full corrected two-file diff at `/private/tmp/modellab-manual-batch2-cli-final.diff` has SHA-256 `1c75b542cc42addbb03216523489b3c9ffd50c97a67a10b4fa39b3adebcb26ed`.
- Both patches reverse-apply in check-only mode against the workspace. The scoped diff whitespace checks had no diagnostics. No commit or writes to the initial race/evidence fixtures.

### Corrected literal learner run

The exact Terminal 1 and 2 blocks from the earlier run were executed again on
port 18321. Terminal 1 used the installed environment as above. Terminal 2
received this newly printed path through `IFS= read -r practice`, with dead
proxy settings still active. Exit status was zero.

```text
Practice data directory: /private/tmp/Model lab learner's corrected terminal.on2wSO/modellab-practice.irQ8BB
Dataset ID: e33656610d5a
Dataset ready: 17802 training characters, 1977 validation characters.
Editable tokeniser lesson: 5 recorded merges, no saved tokeniser.
Tokeniser ID: 4bd76645dbad
Saved Character tokeniser ready: 57 vocabulary entries.
Run ID: 2f85270dda70
Full checkpoints: 0, 12, 24
Comparison: steps 0 and 24 on 'Water', retained IDs [29, 31, 50, 35, 48].
Matched loss windows: yes.
Step 0 leading piece: 'r' (3.33%).
Step 0 saved loss: training 4.0530, validation 4.0568.
Step 0 saved sample: "Rm',EeStSfIM\n;ESio?FhvNtPYx\n?KGv;D-\n?wkkaDb\n-?ppERqzjbqBd,.CjjAflPTdoy:Fhvvwc'TA wt�bNNFhBhlri�.kd-?ysFK\nS:-PYHoBxr,LTadiYFj\nAKEG,Lb?RsPSRcpyryS#DpTE. #Lmm\no-KGMN##NTFg PwHwh#pPFt,YNrfkhMM,mts;T:AAgAR"
Step 24 leading piece: ' ' (18.92%).
Step 24 saved loss: training 2.9764, validation 2.9952.
Step 24 saved sample: 'eo  aletelbe  ahnr anteseit  eat a  Etooial  asrSerynis n  aooanreinrv eotttm l  tt\nieeaoaopso Yon ausae i  inas ts eilmnhao aead en hsehemrurue asha   erp s eaee  egBn htatn seat lesnonee rts i a n h'
Weight change: +0.023894.
Evidence: /private/tmp/Model lab learner's corrected terminal.on2wSO/modellab-practice.irQ8BB/lesson.json
The numerical results belong to this run. See One training step in Guides to read the comparison.
```

The final evidence parsed with `python3 -m json.tool`. A fresh direct API test
verified the practice identity before requesting the saved run, the same
comparison and the independent encoding. It matched the final receipt to
both the API comparison and the independent encoding, checked the matched
recipe's split digests, saw a `0600` evidence file and found no temporary
receipt at its destination.

| Corrected-run record | SHA-256 / revision |
| --- | --- |
| Final evidence JSON (36,428 bytes) | `d4e8e2f994ba33e5cc4e407ef869353f8dd98ce898a9a08f43dfef56bb1705d0` |
| Step 0 checkpoint | `3785f8476fc0e5e2ee0d88def102ea8275a7109ed6b11ce9c1c74c0362bc2a78` |
| Step 12 checkpoint | `29ce6847c5b36bfdf51df03ddcacf1074cee0dd7e7fa7b72ad40370667e1fea7` |
| Step 24 checkpoint | `ab13307f094df9afc1d7d36b0dfd90e2a7201851ba813417795771c49ca15385` |
| Step 0 comparison revision | `19a59e8551f36736fd18919cf1792910c96632cbf41b92bdd661745d38c4cf9e` |
| Step 24 comparison revision | `0de10c4e565ed847404a691f3e32580d21059e4c6bdea26e22ec955ab5d965d7` |

The disposable listener stopped with Ctrl-C and the corrected folder and
evidence remain available for the controller's follow-on ordinary and paired
training requests.
