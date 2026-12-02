# Context inspector teaching increment — lab-djc.1

Approved scope: the existing knowledge-base design and the owner's all-backlog
instruction. Extend the current input inspector; do not add another prompt store.

## Gap and decision

The current reader already shows the exact assembled text, Ollama messages,
native token IDs, context capacity, omitted passages and first-window clipping.
Answers already records scoped CPU/wall time. Missing: a beginner explanation of
where each segment came from, why it is there, a per-segment numerical reading,
and an explicit account of absent conversation/tools and unmeasured costs.

Use the saved segment and token-byte spans. Count tokens overlapping a segment,
including tokens crossing its boundary; label these counts non-additive. Never
retokenise segments separately or pretend Ollama's private template is visible.
Keep the selected segment, search passage and raw input connected. Historical
records without token spans retain unavailable counts. No network or new storage.

## Verification steps

1. Tests: shared boundary token, Unicode byte span, omitted/retained counts,
   missing token evidence, provider-internal unknown, keyboard segment selection.
2. Add a compact source/why table and selected-segment explanation in the current
   inspector, with characters and exact overlapping-token counts.
3. Explain temporary input versus learned weights, absent history/tools, bounded
   context and local compute cost without inventing billing or resource readings.
4. Run knowledge tests/typecheck, independent review and browser coverage with
   the existing real knowledge lab journey. Record results here.

## Implemented and checked

Two new tests first failed for absent source/count teaching, then passed. All
40 Knowledge tests and typecheck passed. Root reviewed actual 1,440px dark and
390px light screenshots. Independent review identified phone table wrapping,
pre-role Ollama character scope, and overly broad input-length/work wording.
Fixed all three, added the selected counts beside the current segment, and
preserved a keyboard-focusable horizontal table for complete comparison.
The disclosure also separates app-stored history, temporary context, cached
attention calculations and learned weights, with links to Chat/Recorder/Guide.

Final real native Knowledge browser plus three audit/recovery cases: 4 passed
in 19.7s. The Knowledge case checks every displayed segment count against real
UTF-8 token spans, overflow omission, selected Question by keyboard, and visible
retained count/focusable table at 390px. All light/dark/desktop/narrow captures
fit the page. The old saved comparison is reopened without regeneration.
Evidence: `/private/tmp/modellab-context-recovery-browser.log` and matching output
folder. Only disposable authored data was used; local server exited cleanly.
Full integration gates remain recorded in the programme ledger.

## Remaining cross-surface evidence

The current Knowledge experiment deliberately has no conversation history or
callable tools. Its actual single-turn RAG input now has source, token and
window evidence. Links to Chat and Recorder explain where those other request
shapes can be explored, but are not a worked joined multi-turn/tool trace.
Keep lab-djc.1 open until that broader ticket requirement has an authored,
recorded example using the existing surfaces, with exact messages/tool calls,
source provenance, omission and provider-unknown boundaries. Do not add tools
to Knowledge merely to satisfy the example. The audit's no-match/citation
browser exercise also remains to complete. Preserve every original request
and reply rather than regenerating or relabelling history.

The context guide opening was corrected in this increment: weights can encode
learned information, while context supplies the current request's inputs.
Saving app history does not automatically put it into the model's input.

## Worked request follow-up

The context guide now follows an authored Falcon note through a real two-turn
Chat, native Knowledge with and without a retrieved passage, and an explicitly
authored tool protocol example. It includes the setup, expected evidence,
actual tables, a diagram, the remaining measurements and a runnable path
to the original request bodies. The model uses one saved CPU checkpoint
for the Chat and Knowledge readings. The preparation data and checkpoints
are created from scratch in the disposable test lab.

- **Chat.** At step 240, the first request assembled 559 tokens and omitted
  431 from the first 128-token window. It returned `ordinator` in four
  tokens. The follow-up with that reply's exact IDs assembled 587 tokens
  and omitted 459, including the user's original reference to Falcon.
  It returned `[1].` and stopped at a newline without a supplied passage.
  With only the identical follow-up, the same sampler and checkpoint
  read 23 tokens, omitted none, and returned `Falcon uses three servers`
  at the four-token limit. An exact repeat of the second request matched
  its original token IDs and stop reason.
- **Knowledge.** The saved model-only and RAG inputs used 40 and 71 tokens
  with no omissions. The eight-token answers were
  ` Falcon uses three servers. Its co` and
  ` Falcon uses three servers [1].\nUse re`, where `\n` denotes the
  returned newline. The second marker led to the full included passage,
  whose first sentence supports the count. The model had trained on the
  example answer. The two truncated outputs do not measure accuracy or
  causal improvement. The original saved comparison reopened unchanged.
- **No match.** An absent `Saffron meteor` query in the existing real
  Knowledge journey returned `no_matching_terms` and zero selected
  passages. RAG preview and comparison stayed disabled. The only POST
  was the requested search, and the earlier comparison was unchanged.
- **Tool example.** Both model replies and the tool proposal are authored.
  The offline Python program executes the selected local register read,
  then carries the structured call and its 64-byte result into round two.
  The two request/response body pairs are 574/165 and 823/109 bytes. The
  independent root read produced the same numbers and no provider token
  values. Chromium used the actual Recorder capture store and body reads
  and matched all four exact downloads. The test supplies only inert
  setup status to avoid accessing an installed model store.

The first Chromium attempt found a valid empty Chat reply at seed 71 and
two test readiness issues. Reading the disposable saved checkpoint showed
that seed 74 gave a non-empty reply suitable for the planned comparison.
The Recorder check now waits for the Messages stage before selecting
exchange two. The Knowledge test selects the populated search field using
its accessible textbox name. The corrected three-case run passed in 26.8
seconds. A final two-case run passed in 16.9 seconds and proved the three
raw JSON files persist on disk after the temporary server shuts down. This
last change wrote test evidence and scrolled screenshots to their targets.

Verified with 48 focused web tests, 22 docs and host-fixture tests, TypeScript
checking, and the project's Chromium workflow because the Browser plugin
was unavailable. Keyboard interactions, 1440 px and 390 px, both themes,
no page overflow, no browser errors, and no outside requests were checked.
The guide's diagram has its existing focusable inner scroll region on
narrow screens. Native records were generated in separate disposable
data, with no live Outpost operation, provider connection or model download.
This is implementation evidence. Learner comprehension remains for owner
feedback.

Private evidence is under `/private/tmp/modellab-djc1-context-l1i40bgn`.
`browser-second.log` records the three-case run, including the no-match
case. `browser-evidence.log` and `browser-evidence/` contain the final
target screenshots plus `native-chat-requests.json`,
`native-knowledge-comparison.json` and `authored-tool-trace.json`.
