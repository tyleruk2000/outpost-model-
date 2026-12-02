# Normal microscope connections

Implemented the normal microscope portion of lab-sf8.4 in the existing workspace and readers. Independent review and the integrated browser checks are pending.

## What a learner can follow

- The stage table names the input, operation, output and next consumer. It uses the verified manifest’s shape and revision and labels the retained input length when available. Each numerical panel keeps a compact stage table.
- Architecture components link to Prompt in the same run and comparison. A block or head selects its corresponding layer and head. Existing Saved tensors links retain their exact pair. Opening either panel does not submit a prompt or read a tensor window.
- Prompt retains one bounded input and observation. Selecting a query or key updates the token strip, labelled percentage matrix, connection graph and exact row. Hover and arrow movement preview a cell. A click or Enter chooses it. When the selected query differs from the calculated lookup, an explicit button recalculates on the retained IDs. No lookup is relabelled.
- The labelled matrix shows up to six queries and six keys around the chosen coordinates. Marked future cells are blocked. Each probability retains the full-row denominator. The full map and exact row expose the other positions. Lines show up to eight weighted connections and the text accounts for omitted weight.
- A, B and B − A use one selected window coordinate. The exact table selects the same coordinate as the maps. Difference and non-finite handling still come from the existing reader.
- Drafts and numerical evidence live in mounted tab memory. Changing the run, selected saves, verified revisions, consent scope or access generation discards that scope. Prompt and tensor evidence expire after 15 minutes. A changed input replaces its old observation. Deliberately starting the existing saved-step player carries the retained input to each chosen frame for a fresh calculation.

## Verification

Focused tests ran against disposable fixtures. Initial failures established the lost tab draft, unlinked tensor coordinate, absent labelled matrix/action, missing stage shape table, missing same-pair architecture action and delayed tensor-expiry case.

The final normal microscope suite passed 149 tests in 18 files. Coverage includes exact percentage and raw-value selection, matching differences, returning without another numerical request, clearing evidence on file replacement, consent withdrawal, late completion and expiry. Expiring the tensor window does not refetch its catalogue. The web TypeScript check passed after the concurrent Knowledge edit landed.

Review the normal workspace in MicroscopeScreen, StageConnections in ProcessDiagram, ArchitecturePanel, PromptPanel/PromptReadout and TensorPanel/TensorReadout. The existing recorded-reply access wrapper, model executor, saved-weight formats and projection calculation were untouched. No deployment, browser session, owner model operation or commit was performed by this implementer.

## Independent review follow-up

The stage table now subscribes to the retained input length. A regression reproduced an outdated two-position shape after changing the suffix policy without leaving the prompt. The same test now verifies the immediate observed count, its removal when the input policy changes, a fresh count after recalculation and source replacement. All 149 microscope tests passed after the correction. The concurrent Chat review edits have their own TypeScript check.

A second review regression reproduced a pending private tensor export creating a download URL after the original deadline when its timer had not run. The same source and wall-clock check now covers the request, completion and browser download click. The independent reviewer rechecked both fixes and found no remaining blockers. All 150 microscope tests and the web TypeScript check passed.

The integrated browser run found the existing timeline Previous action lost its prompt. A route regression reproduced that loss. Previous, Next and the timeline slider now carry the draft to the single destination history entry after checking the saved vocabulary, shape and original expiry. The handoff omits every computed observation. The destination only recalculates on a separate request or explicit Play. A second test covers a different frozen vocabulary. The 152 microscope tests and the web TypeScript check passed. The coordinator owns the browser rerun.

The next real-browser pass verified the timeline. It also exposed the same input-loss regression in the ordinary Saved step dropdown. Both primary-step controls now use the same verified handoff. Run and comparison selection continue to open a fresh scope. The new dropdown regression failed before the change and passed afterward, including its distinct destination revision and exact retained-ID request. All 153 microscope tests and the web TypeScript check passed.
