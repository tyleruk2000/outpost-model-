# Open the exact model behind a Chat piece — lab-g3c.13

This connects the microscope to a real local model reply, as the owner explicitly
requested. It depends on the exact prompt observations in task 10. Read that
task's prompt brief and the shared-workspace contract first. It is separate from
the parked Outpost recorder/RAG integrations and must not change live Outpost.

## Preserve two kinds of evidence

**Recorded generation evidence** describes what actually happened while writing
the reply: selected token, available candidates, raw/adjusted scores where
recorded, sampling settings, draw/forced choice, retained pre-choice input IDs,
context window and actual saved source revision. It remains a historical record
even when the saved model later disappears.

**Reconstructed internals** are a new explicit calculation through that same
verified saved model and retained input. They show embeddings, attention,
activations and probabilities. They are not an internal recording captured
during the original generation. Cached and uncached arithmetic can round
differently; explain the distinction without rewriting the original recorded
choice or claiming another random draw would necessarily choose the same token.

Show these labels before the deeper diagrams. A learner should be able to answer
“Which part was recorded when my reply was written, and which part did I just
ask the lab to calculate?” Opening a reconstruction must not generate another
reply or update any weights.

## Existing source and handoff

`chat/inspector.py:generation_record` records effective options and the loaded
adapter's actual saved step/revision. Its revision uses the observed file version
and saved tokeniser JSON. `_verified_input` checks the current saved descriptor,
compares the revision, validates the retained IDs and refuses excess context.
The older trace performs its own adapter calculation. Reuse the revision identity
and recorded fields, but do not treat an earlier precheck followed by unrelated
reads as the microscope's complete end-to-end version guarantee.

Audit `ReplyWalkthrough.tsx`, `RecordedDraw.tsx`, `ChatPointLink.tsx`, stream
events and the existing in-memory Explore handoff. For the selected reply token,
construct the window immediately before that token was chosen. Do not include
the chosen token in its own prediction input. Preserve role separators,
instruction text, prior messages, generated token IDs and rolling context
exactly as recorded. Do not silently rebuild from visible message text.

Use a short opaque in-memory reference for navigation. Prompt text, IDs, chosen
piece and private evidence do not belong in URLs, local storage, browser history
payloads or shared persistent query caches. A reload without the in-memory
record gives a clear recovery path back to the conversation's recorded point.
Do not pretend that a missing handoff can be reconstructed from the route alone.

## One coherent microscope selection

The handoff opens the same run, explicit step, exact revision and retained IDs.
Every prompt-dependent panel consumes those IDs, selected prediction position
and source proof. Architecture, raw weights and embedding rows use that exact
source as well. If the original save was replaced, an explicit later reopening
is a different observation and must not inherit the original-reply label.

Each numerical read and cached publication rechecks the selected revision and
permission through the shared exact reader. Changing private consent clears
the retained reconstruction and aborts its pending work. Access/logout/reset,
model switch, missing source and expiry follow the same shared lifecycle.
Unsupported kinds explain which views are available, without silently selecting
a GPT or downloading another model. CPU inspection remains independent of live
training and uses bounded requests/results.

An optional second checkpoint is a deliberately different experiment: “What
would this saved model predict for the same retained input?” Use compatible
frozen token IDs and the identical position, label A/B, and do not present B's
probabilities as the ones that wrote the original reply. The user may explore
weights or attention at B, but the recorded-choice evidence remains tied to A.
Missing original weights can leave the recorded draw readable while clearly
withholding new internals; do not fill them from the latest save.

## Beginner workflow and visuals

Put a direct action beside the selected reply piece, using the established
“Explain this reply” entry rather than another hidden navigation route. Show a
compact path: retained context → token IDs → saved weights → scores/chances →
recorded selected piece → appended context for the next choice. Make the rolling
window and discarded prefix visually explicit when context fills.

Let the learner enter the existing microscope's architecture, weight, embedding,
attention, activation and prediction panels from that point. Keep the original
piece and source visible while exploring. Per-stage help distinguishes fixed
vocabulary, learned stored weights and temporary input-dependent values. Raw
arrays, bytes and equations remain in disclosures. A probability is a chance
under the model/settings, not confidence that an answer is factual. Attention
connections are not a complete explanation of reasoning.

Back navigation should return to the same reply and selected piece. Keyboard
focus must land somewhere useful and return to the invoking control when the
associated expanded view closes. Small screens should retain the selected-token
context without requiring a long scroll through every prior message. Desktop
views should use available width for paired evidence and charts.

## Required proof and handoff

- Use a real authored private CPU run and actual streamed reply. Compare the
  handoff's pre-choice IDs against recorded server inputs for the first token,
  a later token, newline stopping and a context-rollover case, including BPE
  fragments whose decode/re-encode sequence differs.
- Verify exact source/revision through every microscope view, replacement
  before and during a read, deleted original save, absent browser handoff,
  optional B mismatch, private withdrawal and late responses. No fallback to
  latest, implicit generation or training is permitted.
- Compare reconstructed values to an independent native forward using the
  retained IDs, while preserving the original recorded draw unchanged. Test
  deterministic choice and actual sampled choice separately; avoid treating
  display-rounded candidate probabilities as exact raw values.
- Exercise real Chat → chosen piece → every supported microscope view → Back,
  keyboard selection/focus, both themes at 1440/390 px and raw numerical
  alternatives. Record source identities and screenshots from authored data.
- Provide tested manual commands showing how to keep exact returned IDs and
  revision, then request one reconstruction from a terminal. Explain where the
  client, server and local model computation run. Root owns guide/glossary,
  README, independent review and release bookkeeping.

Keep the ticket open until this full handoff is verified; existing standalone
Explore functionality alone does not complete the exact microscope connection.
