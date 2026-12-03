# From a loss point to a saved model and a recorded reply

3 December 2026. This increment covers the Run, Follow and Chat portion of
`lab-sf8.13.2`. The source base was `ffe9a5f` with the first-action release.
Chromium ran locally against a disposable lab. Its browser plugin was unavailable
in this session, so the repository’s Playwright runner supplied the browser.
The example uses only locally authored river notes, a character tokeniser and
three real CPU GPT updates.

## What the click showed

| Action | Released behaviour | Corrected reading |
| --- | --- | --- |
| Click the loss plot at step 2 | The three values rounded so closely that sampled practice and held-back losses both read 3.2. The layer section used the right step. The chart had no link to the actual snapshot and browser Back reopened the latest plotted choice. | The active point shows 3.201 for the update batch, 3.204 for sampled practice and 3.198 for held-back text, in nats per token. The snapshot diagram and training example open the selected save. The browser returns to the same step and format. |
| Press Home on the loss plot at 390 px | Home landed on step 1 while step 0 already had a visible checkpoint marker. A nearby plotted value could look like a reading at a save without a measurement. | Home selects the actual starting checkpoint and reports that the step has no measurement. The chart has no highlighted neighbouring dot. A short label says the first update comes later. |
| Open the step 2 diagram and select its vocabulary-score node | The checkpoint table offered separate links for full checkpoints. The weights-only snapshot was outside that list. | The diagram names the weights-only snapshot. The actual model-state, array catalogue and selected token-table row all use that snapshot’s format. Existing microscope views, operation links and comparison shortcuts keep the verified primary format. |
| Follow the step 2 training window | The released Follow reader could already use a verified source and distinguish the saved table from the temporary lookup. The route from the loss point was missing. | The source line names the saved snapshot. Position 5, zero-based index 4, is “e”, ID 10. The actual next piece is “n”. Fixed-weight prediction keeps the same IDs and index through Learn and Inspect. The snapshot can supply predictions and the full checkpoint is required for its corresponding saved optimiser state. |
| Capture from the step 0 checkpoint | Follow already offered a deliberate isolated capture with an explicit distinction between the chosen window and the next scheduled batch. | A real capture at query index 4 and key index 2 showed a reconstructed dot product about −0.00868. Its recorded mixing weight was about 0.200 before dropout and 0.236 as used. The selected arithmetic, diagram and exact table agree. |
| Send “A wren” in Chat from step 3 and explain the second piece | The existing Chat route already retained its generated text and labelled a new internal calculation as reconstruction. | The actual turn yielded “hcyr”. The selected second piece was “c”, ID 8. Its recorded probability was about 4.54% before sampling settings and 4.68% after them. Reconstruction and playback used the original 19 retained IDs, exact full-save revision and original choice. Return focused the recorded reply’s playback control. |

At step 2, the faint line comes from the practice batch’s forward calculation before that
update. The worker emits the returned value after applying the update. Sampled practice
and held-back dots come from separate evaluations of the resulting weights using seeded
windows with dropout off. Evaluation leaves the weights fixed. The graph measures
next-piece penalties on its recorded text. The followed sentence supplies a training
example at the chosen saved weights, and the chart aggregates other sampled windows.
See `server/modellab/training/loop.py` at the training calculation and update,
the seeded evaluation reader and the event production after the update.

## Exact selection and measured limits

- A graph or table selection stores its step and file format in the current Run
  history entry. Opening an already displayed live-default save pins it at the
  action. The unattended view follows new measurements until that choice.
- In the controlled same-step fixture, a full checkpoint appears beside the
  selected snapshot while its diagram is open. Back still chooses the snapshot.
  Removing it leaves the exact plotted evaluation visible and explicitly reports
  the selected file as unavailable. The older step-only Python action is withheld
  any time it would open the full file instead of the selected snapshot.
- A second controlled fixture supplies different revisions for the two formats
  at one step. The microscope keeps the snapshot through its views, primary
  comparison shortcuts and the Follow action. The original format and revision
  reach the verified reader. A wrong-format manifest is refused before training
  text is read. Invalid exact Follow links show an unavailable state.
- The loss chart opens the verified Model microscope architecture destination.
  General Explore continues its existing run-and-step entry. Recorded Reply
  Explore uses its original receipt and separate verified format.

## Verification

- Chromium exercised the authored ready path at 1440 px and keyboard operation
  at 390 px in both themes. Measured document width was exactly 390 px in the
  narrow checks. The recorded path had one isolated capture, one actual Chat
  send, and zero extra training or generation on reading. SHA-256 hashes of all
  three model files matched before and after. Browser console and blocked
  nonlocal request checks were clear.
- All 14 selected Playwright tests passed. They include real private Chat,
  unavailable or changed evidence and projection links. The controlled refusals
  are separate from the public river-note observation.
- Web unit and integration tests passed across 145 files, with 1,683 tests.
  TypeScript checking and the production build passed. The last comparison-link
  assertion also passed in its focused fixture.
- The five relevant server test files passed all 157 tests with local port access.
  The full private run attempted under restricted execution encountered local
  socket and other environment errors, so it provides no full-server pass.
  This patch consists of web and browser-test changes.
- A first-time learner’s explanation still needs to be observed directly.

Rerun the authored browser exercise from the repository root. On a private archive
with the shared installed interpreter, set `PYTHONPATH` to that archive’s `server` directory.

```sh
MODELLAB_LEARNING_SCREENSHOTS=1 pnpm --dir e2e exec playwright test --trace off run-reply-journey.spec.ts
```

The test checks the runner-created disposable directory and verifies that the
server reports that exact data folder before admitting any fixture. Cropped
images are saved in the Playwright result folder when screenshots are enabled.
The test supplies its authored observations as a reporter attachment.
