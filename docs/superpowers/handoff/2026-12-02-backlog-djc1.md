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
