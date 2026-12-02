# Learn-first entry and selected evidence

Source audit of the application released from `c516bb7` against the
[approved learning-first design](../specs/2026-12-02-learning-first-design.md).
The release and earlier verification are recorded in the
[release ledger](2026-12-02-learning-first-release-progress.md).

| Route | Observed gap and acceptance check |
| --- | --- |
| Tiny laboratory | After requesting one captured update, a learner has to find the saved step picker and choose **Replay saved update** to reach the training example. A direct lesson action tied to the newly saved receipt should lead to that exact example. Check that opening it performs one read and that the experiment still made only one update. [Saved run controls](../../../web/src/features/tiny/TinyLaboratory.tsx) |
| Follow one example | The token and position heatmaps showed real values without a selected-feature explanation. Move by keyboard from the token row to a selected feature and check that the next lesson keeps that column, shows both operands and the model’s returned sum, and names what consumes the row. When the saved attention mask is off, a position can read the answer if it is present later in the input. Check the first and final positions separately. [Follow evidence](../../../web/src/features/follow/StageEvidence.tsx) |
| Model microscope | The Learn panel invites the reader to open a training example. It gives the selected prompt’s piece and ID when a verified observation already exists but leaves the operation’s values to Inspect. Use the retained observation to explain one actual lookup or score in Learn. Keep verified stages and expert links available. [Saved model lesson](../../../web/src/features/microscope/SavedModelLesson.tsx) |
| Coding laboratory | The starter page presents runner access and the editor before interpreting the example, and its collapsed exercise gives commands without explaining the axes or roles of the selected values. Use the unchanged bundled source to identify one actual input and target, then explain runtime gradient and weight coordinates beside their previews. After edits, explain generic debugger values unless their meaning can still be verified. [Coding laboratory](../../../web/src/features/coding-laboratory/CodingLaboratory.tsx) |

The Follow heatmaps now identify the selected piece and saved token-table row,
explain the signed colour scale, and keep the column when changing between token
lookup and position addition. The readout uses the retained training or evaluation
operands and returned value. When the position table is off, the token row passes
through the position stage. For a full-window prediction whose look-ahead mask is
off, the note uses the actual input length and selected position. The final input
position has no later piece to read. Stage, mode and feature changes use evidence
already present in the lesson, subject to the existing source and access checks.

## Implemented corrective pass

- Tiny now puts a direct starting-weight or captured-lesson action before the
  training controls. Opening the saved lesson reads its receipt, moves keyboard
  focus to the lesson and scrolls it below the header. It does not train again.
  The new-run screen explains how writing supplies targets before model controls.
- Follow names the selected token-table row and feature and shows the actual
  token plus position operands and retained float32 result. The feature selection
  works by keyboard and survives the move between those two stages. Disabled
  positional and feed-forward components are described accurately. Mask-off
  warnings distinguish one selected prediction from the full batch mean: even
  when the final position has no future input, earlier positions can see targets.
- Microscope Learn shows this model's vocabulary, embedding width and block
  count as a route diagram. When a verified prompt observation is already held,
  it interprets its actual first lookup coordinate and combined coordinate.
  Changing reading mode does not run another prediction.
- Coding starts with the bundled program's actual characters, IDs and shifted
  targets, followed by its score/error/update diagram. At a matching debugger
  pause, the unchanged exercise's weight, gradient and difference arrays explain
  their rows, columns and roles. Edited source gets generic variable inspection;
  the original walkthrough is explicitly labelled as a static example.
- Learn, Explore and Inspect each state their purpose beside the mode control.

Independent source review by `learn_first_review` covered the Tiny/microscope
changes. `coding_teaching_review` independently reviewed Follow, identified
batch-loss and optional-component wording gaps, and approved the corrected
patch. Root reviewed the coding change against the actual bundled Python.
The selected-coordinate, exact-operand, no-extra-update/read and focus checks
were exercised in unit and browser tests. This is a bounded corrective pass,
not completion of every requirement in the learning-first design.

## Verification evidence

- Final web gate: 1,590 tests passed across 140 files; TypeScript and production
  build passed. Source whitespace checks passed.
- Real disposable browser journeys: Follow, public/private microscope,
  measurements and Tiny all passed (five tests). Screenshot review caught Tiny's
  heading behind the fixed header after focus; scroll spacing and a position
  assertion were added, and the Tiny journey passed again.
- Main-page coding runner: real edited Python, breakpoint, step, 16 weight-change
  cells and output verified at 1440/light, 390/dark, 1440/dark and 390/light.
- README screenshots refreshed from disposable examples; each remains below the
  repository's image-size limit. Visual review covered Tiny's lesson entry,
  Follow's arithmetic and the coding debugger.
- Fresh owner-data backup verified 140 files before deployment. No owner
  training, tasks, recorder or coding container was active at the idle check.

- Full server gate: 3,419 passed and 17 skipped, with no failures (436.88 seconds).

## Deployment

Code commit `1c8a3d0c47c9032e942ca117d605716cccaf6495` is installed at
`http://192.168.1.232:8321`, PID 49508, from a frozen source snapshot. The server
was idle before restart. All 140 pre-existing owner data files match the fresh
verified backup byte for byte. Page requests and the coding-runner status check
passed. Viewing remains token-free as requested; the separate coding execution
gate and persistent ownership journal remain enabled. The refreshed private key
is stored only in the existing private local key file, not in this repository.
The live/sibling Outpost and its data were not changed. This final ledger-only
commit does not require another application restart.

## Remaining teaching work

Continue `lab-sf8.12`, `lab-3uy` and `lab-tu7`: keep the same authorised example
and selections across route transitions; deepen checkpoint comparisons and the
selected chat-reply explanation; complete per-route beginner comprehension
checks, especially retrieval and embedding training. Existing diagrams and
readers should be reused. A passing automated test proves an interaction or
calculation, not that a first-time learner understands it. Owner feedback on
these revised entry points remains valuable.
