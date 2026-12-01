# Chat to the exact model and back

Task 13 uses the existing Chat stream and protected microscope readers. Reuse the approved prompt implementation and Task 11A history/readiness, with no new backend model or generation endpoints.

## Recorded point

- Record run, explicit saved step and 64-character revision from `reply.generation`, and preserve the actual `GenStep` (including candidates, selected token, optional sampling evidence and actual cache counts), effective request settings, stop reason and reply/step index. These fields come from the stream; absent values stay absent. Use `decisionWindow` with `first = promptIds.length + index - retainedIds.length` and `total = promptIds.length + index`. Check the context and its reported total/dropped against the supplied prompt IDs before this calculation. The selected output ID enters only the subsequent window. Never encode the displayed script to infer IDs.
- Keep the exact recorded choice visible independently of checking/loading/failure of the save or comparison. Label rounded candidates where applicable. Show the dropped prefix as a count before the ordered retained IDs, and visually separate the chosen piece from the input. Existing RecordedDraw and raw values remain available. Distinguish recorded evidence, fresh CPU FP32 uncached reconstruction (rounding may differ), and B's same-input counterfactual before the diagrams.
- The verified source manifest supplies `tokeniser.sha256` only when its run, explicit step and revision all match the recorded origin. Attach it to the exact IDs and `supplied_window`. The prompt path is an explicitly submitted `require_fit` request for the last position. Fix the input and position; keep view/layer/head controls. Each read carries current exact A, B and consent through their existing protected readers. Reject a missing/oversized/incompatible source without automatic calculation, fallback or shortened context. No prompt generation controls or primary playback in this flow.
- Pin the required primary revision on the first manifest read and every retry without using a current-catalogue fallback. Navigation within the same microscope point preserves its opaque key and exact A. Deliberately changing/reopening A leaves the reply reconstruction flow. B can change independently. Reopening a changed B is a new comparison; it never changes the original record.

## In-memory ownership

- Exactly one receipt per JS tab, a cryptographically random 128-bit hex key, 15-minute fixed lifetime from opening, cleared synchronously on revoke and via a timer (plus a date check on lookup). One immutable receipt serves both the selected microscope point and its Chat return. No always-on Chat history, server write, shared query data, storage or history payload. Route carries the opaque key only for the reply; ordinary view and saved-model parameters may remain public. The receipt also records the prior Chat router entry key, which permits native Back even when the original Chat address had no receipt key.
- Return retains a copy of the displayed turns, selected reply/step, privacy scope and safe public source lookup. Cap at 32 turns, 16,384 total prompt/continuation IDs, 131,072 code units of retained text, and 4 MiB of compact UTF-8 serialised transcript. Preserve exact data under the cap; show a failure when it exceeds a cap. No composer draft, pending request/controller, arbitrary error objects or hidden private results. Copy without mutating the mounted transcript; a copied streaming reply becomes stopped and the handoff aborts the active stream. Do not resume it on return.
- Return shows the same historical turns, inspected reply and selected piece, with focus on its reply heading or action. The receipt can be viewed after the save is missing. Sending/retrying a new generation from that historical return is disabled; an explicit fresh conversation opens a separately selected current save. This avoids relabelling a substituted same-step version as the original. A direct or reloaded receipt URL without matching memory explains the situation and links to ordinary Chat.
- Scope the privacy confirmation to this exact receipt; the original click is allowed only under current valid Chat consent. Reuse that explicit confirmation in the handoff for the same compatible warning scope, with a visible withdraw control, or must ask again if the scope changed. A server refusal or unchecking revokes and removes private evidence, aborts pending work and prevents late publication. Starting fresh, model switch, leaving the two linked routes, expiry, reset, logout/access loss and full navigation clear the receipt. Native Back to the bound entry and the explicit returning link stay within the linked routes.

## Integration and proof

- Own the standalone browser receipt, return view, recorded banner and Chat integration first. Coordinate changes to microscope path/shell/observer/PromptPanel with Task 11A after its freeze. Preserve legacy Explore's separate in-memory reference.
- Test window validation, BPE/no-retokenisation, retained bounds, expiry, clearing, missing route, native/explicit Back with focus, no generation or training requests, exact manifest revision, unchanged original evidence after failed reads, private withdrawal and abort, and compatible/incompatible B. Run real authored private CPU training/Chat with actual streamed greedy/sampled first/later/newline/rolling decisions and compare the retained IDs and reconstructed numbers to independent native forward. Capture keyboard/browser evidence in both themes at 1440 and 390 px.

## Root implementation rulings

Approved within the existing task13 scope. Keep A fixed in recorded-origin mode
and provide an explicit labelled Leave recorded reply action before reopening
or selecting another primary. Compatible B is a separate counterfactual.
Validate counts/text bounds before deep copying or large serialisation. A refused
oversized receipt leaves the current conversation and stream untouched; abort
the stream only after successful receipt creation. Reuse consent only for the
exact current warning scope and preserve the fixed lifetime across navigation.
Shared integration waits for task11A's frozen source/ownership handover.
