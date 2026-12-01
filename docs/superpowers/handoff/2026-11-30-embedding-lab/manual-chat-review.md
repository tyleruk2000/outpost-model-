# Chat terminal experiment independent review

Reviewed the three-file snapshot `3056431945edce56a54579dc50de9e040037d7929658f7edd8edbe416decb678` at base `005d26751033e807a6a1f757f1ffe282b41febe6`. A reverse apply check confirmed the snapshot matched `examples/lab_chat.py`, `server/tests/test_chat_example.py` and `docs/chat-by-hand.md`. Nothing was changed in those files. Guide registration was outside this review.

## Specification verdict

Changes requested. The real terminal experiment satisfies the normal request, recorded evidence, comparison, reconstruction and publication contract. The browser follow-through has a missing required input. The CLI can also report a structurally valid but impossible stream as complete.

## Quality verdict

Changes requested. The implementation reuses the reviewed exclusive destination logic, follows the real SSE route, probes actual model evidence in its positive test and makes bounded, non-retried requests. The findings below are scoped. No P0 or P1 issue found.

## Findings

### P2 · The browser follow-through omits the message needed to run

`docs/chat-by-hand.md:148–150` sends the learner from opening **Try a temperature experiment** straight to **Run both replies**. The experiment starts with an empty message and disables this button until the field is populated (`web/src/features/chat/TemperatureExperiment.tsx:140,152,237,254`). Instruct the learner to enter `Hello` under **Experiment message**, select `1` for **Second temperature**, and then choose **Run both replies**. Tell them to use their custom practice port here if they chose one.

### P2 · A newline can be followed by more decisions and recorded as a complete token-limit reply

`examples/lab_chat.py:182–191,210–214` validates final IDs and the count, but a `token_limit` final does not check that no earlier decision wrote a newline. The real server stops as soon as a piece contains `\n` and uses the `newline` stop reason (`server/modellab/chat/routes.py:404–429,455–463`). An in-memory SSE probe sent a newline as the first piece, 23 additional pieces and a `token_limit` final with their IDs. Both replies were marked `complete` and their comparison `verified`, so the orchestration would admit reconstruction. Reject a decision after a newline and require the recorded final reason to agree with whether the last piece contains a newline. Preserve preceding decisions and mark the stream incomplete. Exercise this with the existing failure-only stub. Comparison of valid first-decision evidence can still be `verified` if the failure occurs later.

### P3 · The guide's inspection instructions leave out saved incomplete evidence and the actual calculation

`docs/chat-by-hand.md:92–110,155–159` offers the inspection block only after success, even though the CLI deliberately saves partial evidence and returns exit 1. Trigger the block when the command prints an evidence filename. Print any arm error and distinguish the pair's `comparison` from overall `status`, since the first decisions can be `verified` while a later interruption leaves the experiment `incomplete`. Print the trace position and one operation's title or note when a reconstruction is available. In the verified saved example, the trace starts at position 16, the retained `:` with ID 8, and begins with **Token embedding**. Explain that reconstruction follows the calculation for that input and does not repeat the sampled draw. The recorded choice and its adjusted chance remain under `first_decision` and the actual stream events.

### P3 · Name the rounding and chosen-piece scope directly

`docs/chat-by-hand.md:119–130` gives the right field meanings, but the candidate row says they “can be rounded” and the measured `f` chance does not say which distribution it describes. The Chat route rounds both listed raw logits and adjusted probabilities to four decimal places (`server/modellab/chat/routes.py:52,169–177`). The measured `f` had about 1.86% both before and after settings for that run. Clarify that each arm's two selected chances describe its own chosen piece, which can be outside the candidate list. A raw candidate logit is not its base probability. The implementation already keeps these fields separate and invents no candidate distribution.

## Evidence checked

- Read the task brief, implementation report, exact diff, lab stream and inspector routes, sampler and web comparison implementation. Checked the real stream frames, endpoint bodies and retained-window rule at decision zero. The matching starts use the same recorded run and step, seed, temperature per arm, top-k, token budget, caching flag, empty forced map, revision, window and retained IDs. Reconstructing sends only that arm's recorded revision and input IDs. The trace result is labelled separately.
- Confirmed the 66 focused passes in `/private/tmp/modellab-manual-chat-green.log`. Checked the saved 696450-byte acceptance file and SHA-256 `73205e4c64fbf25f255b563533da09da2a83361b9d2d0554d83f6cf0278ada8f`. Two 26-event actual streams reached `token_limit`, kept the same 17 retained IDs and yielded matching 32-operation reconstructions. The chosen space had 0.20449361205101013 before settings and 1.0 after. The positive reply chose `f` with 0.018616976216435432 before and after. The transcript and app log record owned-server shutdown.
- Executed the guide's literal inspection block under `/bin/sh` with the saved practice path containing spaces and an apostrophe. It printed both real replies, retained IDs, decisions and reconstruction statuses. The sample values and `lesson.json` run ID agree with the acceptance transcript. No service was started or accessed in this review. Full gates and Guide registration remain with the parent.

## Correction 1 re-review

**Specification verdict** · Pass. **Quality verdict** · Pass. Both P2 findings and both P3 findings are resolved in the reviewed correction. No introduced issue found in scope.

- Both supplied patch hashes match and both patches reverse-apply against the current three files. The current file hashes match the corrected implementation report.
- The CLI rejects a decision after a newline before adding that piece to `generated_pieces`. The rejected frame and prior valid decisions remain in `events`. Its final validation agrees with the server at the 24th decision too, where a newline ends the reply even at the budget boundary. An independent in-memory probe accepted a valid newline in the first or last slot and a full budget without a newline. It rejected a false stop reason, an early token limit, and final IDs that include the newline. The corrected suite log records 68 passes and covers retaining partial evidence while skipping reconstruction.
- The guide names **Experiment message** with `Hello` and **Second temperature** with `1` before **Run both replies**, and tells the reader how to use a custom practice port. The evidence table accurately describes four-decimal rounding, the before/after chances for each chosen piece, and where to read the separate recorded selection. Reconstruction output is tied to the actual retained position and operation.
- Independently executed the amended inspection block under `/bin/sh` on both the saved real-model result and the saved incomplete regression result. The completed result printed position 16, `:` with ID 8, and the first trace operation. The incomplete result printed the post-newline error and both skipped reconstructions while retaining a `verified` first-decision comparison. No service, model run or full suite was restarted for this re-review.
