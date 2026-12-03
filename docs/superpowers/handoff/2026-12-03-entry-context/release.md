# First actions and context — 3 December 2026

Base: `5393287f6ab0f061ca4cafcdeba6fb3c77032103`. Scope: lab-sf8.13.4
and lab-sf8.13.5, within the approved learning-first design. No server runtime
source changed. No owner data was used for the authored test runs.

## What changed

- Datasets has an Import ZIP action opening the existing upload draft and file
  picker, with no write request. Archive entry selection, limits and privacy are
  unchanged. Cancel returns to that entry.
- New tokeniser shows Character, Whole-word and Byte-pair cutting the same fixed
  lesson input. Actual native fits verify every cached piece and ID (11/3/5
  pieces), including the unfamiliar whole word. The explanation distinguishes
  this example from the selected dataset and requires matching pretrained IDs.
  Opening focuses the form; cancelling restores the actual entry control.
- Chat exposes Explore context beside Conversation. It labels the selected
  reply's latest prediction, distinguishes the complete pre-crop script from
  retained tokens and separates the newly written token. Opening does not
  generate or fetch vocabulary; opening the detailed token view reads the
  existing matching vocabulary. Missing and private evidence stay explicit.
- README, dataset instructions, the context guide and chat guide now match these
  entries, with actual desktop screenshots and a conceptual labelled flow.

## Independent review

`/root/architecture_review` checked all twelve teaching-entry files against the
frozen manifest, ran 38 focused tests and independently fitted the three native
methods. The reviewer found one minor focus gap: Cancel from the empty-state
New tokeniser control returned to the header entry. Root added a regression,
observed it fail (1 failed, 18 passed), then tracked the actual opener. Independent
rereview and all 19 tokeniser tests passed. This correction supersedes the
original TokeniserList and Tokenisers.test hashes in entry-manifest.txt.

`/root/teaching_entry_review` independently reviewed the nine context files in a
fresh archive and passed 66 focused tests. The measured authored reply has 587
script IDs, one earlier generated ID, 460 excluded positions, 128 retained
positions and final output ID 10. See context-review.md. Neither patch review
found remaining blockers.

## Root verification

- Full web: **1,690 passed / 145 files**, 23.02 seconds.
- TypeScript: passed.
- Documentation: **21 passed**, 6.00 seconds. An earlier run found three copied
  review links with absolute line-suffixed paths; converted them to portable
  relative file links and reran. Do not count the earlier failed run as passing.
- Native Chromium: **10 passed**, 56.4 seconds. Includes context-trace (two),
  dataset-token-journey, dataset-zip, learning-journey, tokeniser-lesson (four),
  and tokeniser-method-choice. Tests ran against an actual disposable server and
  authored data; they fit tokenisers, train small models and compare displayed
  context IDs with real generation events. Keyboard, 1440/390 and both themes
  are exercised in the relevant flows. No physical-phone or learner-comprehension
  claim. The runner built the product before testing.
- Server runtime unchanged from the seventh release's full **3,729 passed,
  21 optional skips** gate. The docs gate above is fresh; this UI-only increment
  does not claim a new full server run.

Root logs: `/private/tmp/modellab-tenth-final-web.log`, `-final-types.log`,
`-final-docs.log` and `/private/tmp/modellab-tenth-browser.log`. Final production
build and owner deployment verification follow. Broader learning-first parents
remain open. Fine-tuning design approval and private pilot are separate work;
no pretrained training or export capability is claimed by this teaching release.

Final production build passed in 589 ms. The final release-documentation gate
passed all 21 tests in 2.44 seconds after adding these reports and screenshots.
