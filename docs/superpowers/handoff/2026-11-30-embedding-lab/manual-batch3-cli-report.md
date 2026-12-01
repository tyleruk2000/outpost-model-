# Manual Batch 3A Chat CLI implementation and evidence

The checkout was authorised on `main`. The two new workspace files are untracked and ready for independent review. This increment made no commits, ran no dependency sync, and used only separately owned test data and a copy of the authored public practice lesson.

| File | SHA-256 |
| --- | --- |
| `examples/lab_chat.py` | `804d7b75564f56b482e55a0b0798f55820bb6f875f37ccfe9357b70dfb7bb5fb` |
| `server/tests/test_chat_example.py` | `0e355d0109fc4579b22130cdc45b84e8877dce3e74ab7cea70dc334a82dfdb5f` |
| `/private/tmp/modellab-manual-batch3-cli.patch` | `afd32ec78af3233704503226c4b8730b838cec638237c39eac56426bd012edb9` |

The frozen patch was produced with `git diff --no-index -- /dev/null <file>` for each scoped file. Both no-index whitespace checks were clean. The patch contains the two authored files and no shared-file edits.

## Verification

Correct red from the server directory, with the command absent. This gave 35 expected failures in 4.10 s. The first restricted attempt could not open local listening sockets and was rerun with permission before implementation. The relevant red log is `/private/tmp/modellab-manual-chat-red.log`.

```sh
PYTHONPATH="$PWD" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
  uv run --offline pytest tests/test_chat_example.py -n 0 -q
```

Green from the server directory. This gave 66 passes in 13.20 s and exit 0, including all new Chat tests and the unchanged standalone lifecycle tests. The log is `/private/tmp/modellab-manual-chat-green.log`.

```sh
PYTHONPATH="$PWD" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
  uv run --offline pytest tests/test_chat_example.py tests/test_lifecycle_example.py -n 0 -q
```

The positive automated test trains a public sample GPT on CPU through the existing real fixture, then runs the Python command against a real loopback lab. Its long prompted script is deliberately truncated and the test checks exact retained input IDs against the normal inspector. The private-run test uses another owned copy and the actual server's private refusal. Stub responders are used for failure controls and exercise real loopback HTTP. They cover early EOF, missing or changed revision, changed input or window, forced choices, stale reconstruction, malformed and oversized streams, trickle deadline, bad arguments, bad identity, external proxy settings, redirects, existing file/symlink/linked directory, changed directory identity at publication and concurrent creation of the destination. The parent owns the full repository gates and release review.

## Exact public practice command

The acceptance runner at `/private/tmp/modellab-manual-chat-acceptance.py` copied the earlier public lesson from `/private/tmp/Model lab manual requests upf6ke0j` into its own freshly created folder. It launched the installed interpreter with `-m modellab`, explicit `PYTHONPATH=<checkout>/server`, `MODELLAB_NETWORK=0`, `MODELLAB_BIND=127.0.0.1`, `MODELLAB_THREADS=1` and `PORT=18321`. `/api/system` confirmed the copied canonical data directory and network mode off. The service reported version `0.1.0+005d267` because the parent committed learner-facing changes while this work was in progress. `git diff --exit-code df35e32 -- server/modellab` verified identical server source to the required base. An initial acceptance check expected the base commit name in the service version and stopped cleanly before inference. The successful runner used the server source check in its place.

From checkout root:

```sh
practice="/private/tmp/modellab manual Chat 5_hcd02d/learner's practice lab"
run_id=54d481463459
python3 examples/lab_chat.py --port 18321 --data-dir "$practice" \
  --run "$run_id" --step 24 --message 'Hello' --temperature 1 \
  --evidence "$practice/chat.json"
```

The required step really exists alongside steps 0 and 12. Both arms used seed 0 and recorded the same revision `620ace0c7cd9b44bd897d5ee7c5ef5ef1f7fe6d939e0bed48ee3fa15533f77b0`, window 64 and initial retained IDs `[30,45,51,8,2,18,35,42,42,45,1,22,45,34,35,42,8]`. Each ended with a real final event and a `token_limit` stop. Each inspection used its own recorded revision and IDs, returned the same IDs, and exposed 32 operations at position 16. Here are the two measured results.

| Temperature | Events | Chosen first piece | Before settings | After settings | Final reply |
| --- | ---: | --- | ---: | ---: | --- |
| 0 | 26 | Space, ID 2 | 0.20449361205101013 | 1.0 | `t t  t t t t  t t t t t` |
| 1 | 26 | `f`, ID 36 | 0.018616976216435432 | 0.018616976216435432 | `fr Banhtgmee Oaios?aouet` |

The CLI exited 0. Evidence is `/private/tmp/modellab manual Chat 5_hcd02d/learner's practice lab/chat.json`, 696450 bytes, SHA-256 `73205e4c64fbf25f255b563533da09da2a83361b9d2d0554d83f6cf0278ada8f`. The acceptance transcript is `/private/tmp/modellab-manual-chat-acceptance.log`. The copied folder's sibling `server.log` records successful calls for both streams and both traces, followed by clean app shutdown. The owned server process was terminated and reaped. Port 18321 no longer listened. The original and copied run configuration and the three original and copied checkpoint files retained their pre-command hashes.

## Evidence and diagnostics for the guide

The command uses the standard library and the same safe evidence destination and local identity conventions as the training example. It verifies identity before each request to Chat or its inspector, and again before linking a completed JSON file into place with exclusive publication. The eligible destination is a fresh path inside the practice data directory. The run ID is twelve lowercase hexadecimal characters, the requested step is an explicit non-negative whole number, and the message is non-blank and at most 160 Unicode code points. Temperatures for the second reply are `0.5`, `1` or `1.5`. The command never passes private confirmation. The refusal tells the learner to use the public sample lesson run.

The JSON object has `schema_version: 1`, canonical `data_dir`, overall `status`, independent first-decision `comparison` and a two-element `arms` array in temperature order.

- Each arm has its exact `request`, reply `status` and `error`, the actual bounded parsed `events` in order, all observed `generated_pieces`, final `text` and `reply_ids`, `stop_reason`, recorded `revision`, `context_window`, `initial_retained_ids` and `first_decision`. A valid final event supplies the reply text, final IDs and stop reason. An unfinished stream keeps its observed pieces with these final fields set to null. The generated pieces include the closing newline piece if the server produced one.
- `first_decision` has the actual `selected` piece, the selected piece's `selected_base_prob` and `selected_adjusted_prob`, and the server's listed `candidates`, whose `logit` is raw and whose rounded `prob` is adjusted. The stream records the before-settings probability only for the chosen piece. Raw events retain its recorded draw interval, sampled ID and forced flag when present. Candidate and selected evidence is saved separately because a draw can choose a piece outside the displayed candidates.
- `comparison` is `verified` when both first decisions have matching requested and recorded generation settings, checkpoint revisions and initial retained inputs with the same context window and no forced choices. It is `missing_evidence` if a first decision or required information is absent or invalid. It is `different_conditions` when the recorded conditions conflict. A reply can end early after a first decision and still have a verified first-decision comparison. Overall status remains `incomplete`.
- Each arm's `reconstruction` is `reconstructed` with the exact inspector `request` and real `result`, `stale` for a checkpoint change, `unavailable` for a missing or unreadable calculation, or `skipped` when the streams or pair evidence fail validation. The calculation is made afterwards from the exact recorded pre-choice window. It has an independent status from the recorded draw and pair.
- Exit 0 means both replies completed, the pair was verified and both first decisions were reconstructed. Exit 1 means a refused prerequisite or an incomplete experiment. A saved partial result can still be inspected at its printed filename. A bad command argument exits 2 before HTTP. The terminal prints compact receipts for the replies, first pieces, reconstruction and comparison. The full event and calculation data is in the JSON.

The HTTP client connects directly to numeric loopback, refuses redirects and uses no proxy. There is a 120-second shared deadline, up to 40 seconds per reply and 10 seconds per JSON operation, and a five-second reserve for final identity checking and publication. Responses are capped at 1 MiB each and SSE at 26 complete frames per arm. The parser checks the server's actual `data: {…}\n\n` framing and closes the connection at the validated final event or on failure. It makes one invocation per intended reply and inspection, with no retries.

## Independent review correction

This section supersedes the original file hashes and test count above. Scope was the two original implementation files and the learner guide.

| Final file or frozen patch | SHA-256 |
| --- | --- |
| `examples/lab_chat.py` | `3c2ef1eb89eb0f63aab2f76ebad60a6a5ccaa1b29c1d7757d79304f739719b40` |
| `server/tests/test_chat_example.py` | `3891c243d4910fd4d511a699a548133df5873ba5ddee669f80c2f9cf06545dad` |
| `docs/chat-by-hand.md` | `c49473c73b37466873b7195edec53a7fa020b98324f643d1322b75b8190b7272` |
| Full three-file patch `/private/tmp/modellab-manual-batch3-cli-corrected.patch` | `2da76137cad4a1255fe03359c6ebc4a09deec08467ab0ccfab28c1b370029a3d` |
| Correction-only patch `/private/tmp/modellab-manual-batch3-cli-correction.patch` | `31b85563dceedb409e117bedd9c143c8481b8838c808ca9ce41094c4c1d227cc` |

Each frozen patch reverse-applies cleanly against the resulting workspace with `git apply --check --reverse`. All three no-index whitespace checks were clean. Neither the original practice evidence nor the lifecycle example or tests changed. The corrections are ready for re-review.

The server stops choosing pieces as soon as it produces a piece containing a newline. The CLI now rejects an additional decision after that newline. It also requires the final reason to match whether the last recorded piece contained a newline. In either case it closes the stream, retains the raw frame that caused the rejection along with the preceding evidence, and marks the reply incomplete. A valid comparison between the first decisions can remain verified. The incomplete stream prevents reconstruction. The two regression cases cover a newline at decision 0 followed by another decision and a newline at decision 23 assigned a false `token_limit` stop.

From `server/`, the regression-only red failed both cases because the incomplete arm was being reported as complete. The red log is `/private/tmp/modellab-manual-chat-correction-red.log`.

```sh
PYTHONPATH="$PWD" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
  uv run --offline pytest tests/test_chat_example.py -k newline_in_a_token_limit_stream -n 0 -q
```

The green run passed 68 tests in 13.30 seconds, including both new regressions, actual model generation and reconstruction, actual private refusal and the unchanged lifecycle suite. The green log is `/private/tmp/modellab-manual-chat-correction-green.log`.

```sh
PYTHONPATH="$PWD" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache \
  uv run --offline pytest tests/test_chat_example.py tests/test_lifecycle_example.py \
  --basetemp /private/tmp/modellab-manual-chat-correction-tests.sj32xoi1 -n 0 -q
```

The guide now names the actual browser controls and values for the experiment and handles a custom practice port. The literal guide inspection block printed the actual two replies, a verified comparison and two traces starting with **Token embedding** at retained position 16, `:` with ID 8, from the original real acceptance file. For a separate saved incomplete regression result, the same literal block printed the verified first-decision comparison, incomplete experiment, stream error, recorded newline and skipped reconstruction with its reason. It printed no trace for the incomplete case. Those transcripts are in `/private/tmp/modellab-manual-chat-correction-guide.log` and `/private/tmp/modellab-manual-chat-correction-partial-guide.log`. Neither guide check contacted a server. The candidate explanation now names four-decimal rounding of the listed raw scores and adjusted chances and the scope of each selected probability. The recorded `f` chance was 1.86% both before and after settings in the positive arm.
