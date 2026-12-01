# Shared playback of actual model saves

Lab-g3c.11.1. Ready for independent review. This is Task 11 A. The storage retention policy and filesystem mutations belong to 11 B.

## Learner workflow

- Open the Model microscope from a run, Train or Explore. The saved step selector, discrete slider, previous and next buttons, and Play/Pause share one primary cursor. The chooser includes every listed checkpoint or snapshot. The displayed gap counts exact steps without saved weights. The status and manifest distinguish real starting weights, full checkpoints, snapshots and a genuinely finished scheduled step.
- Play captures up to 120 consecutive saves through a read-only descriptor inventory. Already selected revisions keep their pins. Each unvisited frame has an opaque stamp for its actual run identity, format and file version before tensor decoding. The server still establishes the regular revision and frozen tokeniser identity when a frame is opened. There is no interpolated state, thinning of the chooser or unseen tensor prefetch. A subsequent cohort requires another Play action. The mounted view reports exact readiness before a 900 ms dwell.
- With two chosen saves, the comparison stays pinned as primary travels. At the single coinciding step the comparison collapses and returns when the primary moves away. Opening an unavailable source preserves the requested selection and offers deliberate reopening. The per-history-entry pin preserves the old revision after Reopen and keeps a bounded number of entries in browser memory. Only opaque navigation metadata lives in the address history state. Prompt IDs, private consent and exact evidence are held in current workspace memory. An expired in-memory history entry asks the person to reopen.
- The Embedding maps pane uses the shared primary cursor and keeps its explicit fixed reference and up-to-four saved-state cohort. A frame rechecks the original cohort before cached coordinates are shown. Selected IDs, groups, raw table and camera stay available within the same valid analysis. Outside the cohort the user can explicitly analyse another group. The old private map timer and cursor are removed.
- The prompt pane can replay the same retained input after one successful explicit Follow and a deliberate Play. Every visible frame reconstructs once with the same IDs, retained window, tokeniser claim and selected controls. It waits for completion before advancing, keeps the current prompt deadline and stops on error or expiry. An empty or unfollowed prompt stays idle. Neither prompt sampling nor debugger capture is called by playback. A debugger panel can stay idle on each newly selected save. Tensor coordinates carry between compatible saves and the numerical windows remain explicit requests.
- A play session stops on errors, a different navigation, source format change, consent change, cancellation or completion. Initial loading, missing source and retry paths show their own state. Mounted architecture and tensor catalogues, prompts and measurements report readiness. Explicit target, frequency and debugger actions never begin from a timeline transition.

## Proof and constraints

- Focused server checks in isolated source with explicit checkout PYTHONPATH and shared existing environment. **57 passed** for `tests/test_model_frames.py tests/test_model_state.py`. This includes request bounds, strict consent, unchanged published steps, exact descriptor changes before decoder invocation, same-step snapshot promotion refusal, and local/named/archive reader regressions.
- Focused web suite with `pnpm --dir web exec vitest run src/features/microscope src/features/runs/Timeline.test.tsx`. **147 passed**. Typecheck passed in the isolated source. A worktree-wide typecheck initially caught the concurrently incomplete Chat draft. The isolated copy restored its recorded pre-Chat test and excludes the unfinished Chat feature files. Neither the worktree Chat files nor owner data were edited for this verification.
- Browser plugin unavailable. The installed Playwright Chromium used a new temporary lab data directory and a local-only port with external browser requests blocked. The first restricted attempt could not open localhost; the authorised retry used the same disposable fixture. An integrated source run passed six microscope, playback and projection journeys in 36.1 s. Results for the final frozen source are appended below.
- The authored notebook uses a 32-piece character tokeniser, one transformer layer, two heads, width 32, context 16, batch 2, CPU dropout 0.35 and seed 71. The ordinary Train screen publishes full step 0, snapshot step 2 and full step 3. The proof separately reads native files with CPU weights-only loading, reproduces exact rows at those three steps, and checks exact revisions during the prompt/projection observations. The playback test also rewrites only the disposable snapshot's inode, proves older history remains unavailable after Reopen, and trains an old-style run with no initial save. The recorded prompt observation contains no generated tokens. Chromium checks keyboard controls, 390/1440 in both themes and the existing projection dialog focus.
- Ordinary playback has no continuous filesystem watcher. Each play frame is bound to its captured descriptor and reverified when requested. Explicit source replacement or disconnected storage invalidates new observations, and a format change recorded in the read-only catalogue rechecks the affected selection. A gap is no claim about historical metric rows or the unrecorded weights between saves.

## Exact integration

- Frozen combined source for review `/private/tmp/modellab-timeline-source.YuyJboOm`.
- Scoped patch `/private/tmp/modellab-microscope-timeline.patch`. SHA-256 `b1657900e835cd800390e2331fc9e09533a0fdef8692178f3b1ae78605bfe6cd`. Its 30 explicit paths are in `/private/tmp/modellab-microscope-timeline-paths.txt`. Before and after file hashes are in `/private/tmp/modellab-microscope-timeline-before-sha256.txt` and `/private/tmp/modellab-microscope-timeline-after-sha256.txt`. Forward and reverse apply checks passed. Repository whitespace check passed.
- The before tree at `/private/tmp/modellab-timeline-base` includes the exact Prompt fix 2 reader and PromptPanel from `/private/tmp/modellab-prompt-fix2-source.8ks5012r`, and the corrected Metrics panel SHA `24fa9b62ab6e877c7479b1bafa29b79dc075cb5a81d4a88577626aff8eb5f373`. That matches the latest metrics freeze `/private/tmp/modellab-metrics-round1-source-f71ivtj8`. The shell before snapshot includes the already wired Prompt and Metrics navigation. Apply A after those two feature slices.
- Ordinary `/model-state` callers remain compatible. Optional `expected_frame` is checked before decode and binds only the corresponding primary save. New `POST /api/runs/{run_id}/model-frames` accepts strict ascending `steps` and explicit `confirm_private` with no-store outcomes. No app route registration changes were needed. Legacy Runs Timeline and its existing chart behaviour are outside this slice. No changes to retention, the owner’s data, deployment or branch were made by this slice.

## Final frozen browser verification

Seven Chromium journeys passed in 40.9 s. The standard Playwright entry point built the frozen source before opening its isolated lab. The command was:

```sh
cd /private/tmp/modellab-timeline-source.YuyJboOm
PYTHONPATH="$PWD/server" pnpm --dir e2e exec playwright test model-saved-playback.spec.ts model-projections.spec.ts model-microscope.spec.ts model-prompt.spec.ts --output=/private/tmp/modellab-timeline-accepted-proof
```

The Training debugger playback was deliberately paused while the snapshot read was withheld. Only its selected file was shown when the read resumed. A later explicit Play opened the final saved file. The browser replaced the disposable snapshot inode, returned to the older history entry and saw `checkpoint_changed` with Reopen. Explicit Reopen then created a new history entry. Back preserved the old refusal and Forward returned to the verified new revision. The second ordinary run omitted `save_initial` and listed only its two positive saves.

The fixed-reference embedding journey selected the same steps across the slider and active map. It rechecked the original receipt, kept the selected token and group, and matched the exact raw coordinate on all three frames with reduced motion enabled for Play. It kept the single original analysis and retained Escape/focus behaviour. The prompt regression confirms an intentional change when manually selecting another primary save. The typed input and retained IDs carry across a compatible save, while the previous observation and generated choices disappear. Changing the declared comparison still clears the draft. The focused expiry test aborts an in-flight prompt observation at its existing deadline and records no extra read.

### Authored CPU run `ce1bb00f4530`

| Saved step | Native file bytes | Native token embedding row 0, first three values | First three measured next-token probabilities |
| ---: | ---: | --- | --- |
| 0 | 77,613 | 0.0130492728, -0.0272679795, -0.0030811934 | 0.0358142592, 0.0327083543, 0.0284478199 |
| 2 | 66,419 | 0.0097457515, -0.0239590667, -0.0063789939 | 0.0335659049, 0.0339956917, 0.0287107714 |
| 3 | 199,328 | 0.0094460323, -0.0236592554, -0.0066785649 | 0.0335714519, 0.0339563712, 0.0287998896 |

The prompt at each frame retained IDs `15,20,18,2,24,16,26`. Playback called the generation endpoint 0 times and started 0 captures. The e2e log recorded 0 page errors or off-origin requests. The original native data and exact requests and responses are in `/private/tmp/modellab-timeline-accepted-proof/model-saved-playback-plays-1fbc6-story-entry-after-reopening-chromium/exact-saved-playback.json`.

Scoped playback screenshots are beside the JSON under names `saved-playback-1440-light.png`, `saved-playback-1440-dark.png`, `saved-playback-390-light.png` and `saved-playback-390-dark.png`. Both 390 px themes verified no horizontal page scroll in the existing document layout. The app retains its established vertical document flow. Full browser viewport evidence is also present for internal review. Use the scoped screenshots for public release so the local host and navigation status stay out of the image.

Independent review, receipt wording and release are with root. The owner’s live data and settings were excluded from all test runs.
