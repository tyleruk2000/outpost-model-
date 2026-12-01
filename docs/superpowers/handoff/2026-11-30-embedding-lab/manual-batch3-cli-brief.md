# Manual Batch 3A: reproduce a real Chat decision from Terminal

This implements the command-line half of Batch 3 in
`docs/superpowers/plans/2026-11-30-playground-reproduction.md`.
The root owns learner guides, UI, source catalogue and later Settings API
instructions. Do not implement those in this increment.

## Ownership and boundaries

Create only `examples/lab_chat.py` and `server/tests/test_chat_example.py`.
The command is standard-library Python, launched from checkout root with
the system's `python3`. It calls an already started disposable Model lab;
it does not import the server, start a service, train a model or install
dependencies. Read the sibling `lab_lifecycle.py` for the bounded local HTTP,
canonical practice-folder identity and exclusive evidence publication patterns.
You may import its unchanged small helpers if the resulting invocation works
exactly as documented. Ask before changing that reviewed file.

No commits, subagents, live app/data, Outpost, settings changes or dependency
changes. Use authored disposable fixtures only. Avoid changing shared API types.
Root provides an existing actual practice run for acceptance; a focused test
may train a small actual CPU model in its own temporary folder.

## Exact public command

From checkout root:

```sh
python3 examples/lab_chat.py --port 18321 --data-dir "$practice" \
  --run "$run_id" --step 24 --message 'Hello' --temperature 1 \
  --evidence "$practice/chat.json"
```

The positive temperature accepts exactly `0.5`, `1`, or `1.5`. Match
`web/src/features/chat/temperatureExperimentModel.ts` for the two requests:
same explicit run/step/message, seed 0, top_k null, budget 24,
inspect_reply true, use_cache true; temperature 0 in the first arm and the
chosen positive value in the second. The role is `you`. Preserve its 160
character message limit. No implicit private confirmation: explain a private
run refusal and use the public sample lesson. Validate explicit IDs, integer
step and safe loopback port before HTTP.

Read `/api/system` to verify canonical data directory and network=false.
Use numeric loopback, no proxy or redirects. Bound total wall time, response
bytes and stream frames. Implement SSE according to actual server framing,
not a guessed line format. End on the actual final event, stream failure or
deadline, always closing the connection. Do not retry a model request silently.

Save the requests and actual bounded event sequences for both arms, generated
output, stop reason, initial retained token IDs, context window, checkpoint
revision, first raw/adjusted candidate probabilities and actual selected piece.
Keep meaningful partial evidence for an early stream end; label it incomplete.
Do not invent a final event, revision, comparison or trace. Use the same
`verified`, `missing_evidence`, `different_conditions` comparison meaning as
the web implementation. A comparable first decision needs matching recorded
run/step/seed/request settings, valid identical revisions, identical nonempty
initial retained input and context window, and no forced choices.

For a valid recorded decision, make the normal
`POST /api/chat/inspect-token` request with exactly its recorded revision and
decision input window. Inspect current route/schema and `decisionWindow`
implementation for the precise body. Keep a clear missing/stale result if the
checkpoint was changed or the trace is unavailable. Do not call the inspector
with reconstructed guesses or after failed evidence validation. Comparison
and reconstruction are separately labelled; a stream failure must not be
described as a fully successful reply experiment.

Evidence publication is explicit and exclusive. Refuse an existing destination
before HTTP and preserve symlinks/replacements/uncertain paths. Recheck lab
identity before publication. Print compact receipts and the evidence filename,
not an unbounded trace. Follow the sibling's lifecycle and exit-status approach:
invalid prerequisite fails clearly; incomplete recorded evidence can remain
readable with a clear non-success result. Document the chosen schema and
diagnostics in the report for the root's guide.

## Verification and report

Write failing tests for the command contract before implementation. Include
actual two-arm server generation, valid revision/input reconstruction, missing
stream completion and mismatched revision, private refusal, identity mismatch,
wrong args, malformed/oversized response and timeout, existing/symlink output,
spaces/apostrophes and proxy/redirect refusal. Use stubs for failure controls
only; actual model events are required for positive acceptance. Preserve prior
standalone lifecycle tests.

Run focused tests with explicit `PYTHONPATH=<checkout>/server` because the
shared editable environment can point to an older frozen tree. Use installed
dependencies and offline uv without syncing. Report RED/GREEN commands,
results, changed file hashes, frozen diff, exact actual acceptance command,
evidence schema and paths at `/private/tmp/modellab-manual-batch3-cli-report.md`.
No need to rerun full repository gates in this increment. The root handles
independent review and the release gate.
