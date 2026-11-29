# Task 19 report: Explore, Surprise and Neurons

Commits:
- `b4f964b` Explore: Surprise and Neurons, the loss token by token and what makes one neuron fire
- `aa76e39` Glossary: the terms the Explore and training teaching text uses, and those of Surprise and Neurons (the coordinator's addition)

## What was built

### Surprise (`web/src/features/explore/Surprise.tsx`, `surprise.css`)

The Surprise panel sends `POST /api/inspect/surprise` and is shown only when the model has the `surprise` ability. When it does not, the panel's place holds the model's own `unavailable.surprise` reason.

- **The text box.** It starts with the dataset's `preview`, which is the first 500 characters of the dataset and so training text. If the dataset is gone, it starts with the prompt instead. Two buttons put back "the training text's opening" or "the prompt". Every text scored is listed in "Texts scored here" with its source, token count and mean, so a training passage and your own text can be compared side by side.
- **The tokens.** Each token is shaded on the heat scale from 0 to whichever is higher: ln V or the largest surprise. The legend gives the scale in nats and as a probability. The first token is drawn as unscored (dashed and sunken), and its description reads "nothing to predict from: no token came before it". Every shaded token's note gives its surprise, probability and rank, and shows on hover and on focus. Unknown tokens are marked. Long texts are shown 1,000 tokens per page; the chart and the hardest-tokens list cover the whole text.
- **The summary.** It shows the mean surprise labelled "this is the loss", in nats and in bits, plus the perplexity, the uniform level ln V and the count of tokens scored. A note appears when the mean is above the uniform level. Notes say how windows and stride were used, that nothing was cut, how unknown tokens are scored, when the two models' context lengths differ (`same_windows`), and when two runs could only be checked for vocabulary size (`second_compared_by: "vocab_size"`).
- **The chosen token.** It shows the probability (written as "1 in N" below 0.1%), the surprise in nats and bits, the rank, what the model expected, and how many tokens it saw before it. When comparing, it adds the second checkpoint's values and the change.
- **The chart.** A `LineChart` of surprise at each token, with lines for the mean, the uniform level and, when comparing, the second checkpoint's mean.
- **The hardest tokens.** A `BarList` of the 10 most surprising tokens. Clicking one chooses it and jumps to its page.
- **Comparing with a second checkpoint.** This uses `CheckpointPicker`. Choosing the same run starts from its earliest checkpoint. The request sends `step2`, and adds `run2` only for another run. The shading switches to the change (the second's surprise less the first's) on the diverging scale, with ±largest as the ends.

### Neurons (`web/src/features/explore/Neurons.tsx`, `neurons.css`)

The Neurons panel is shown only when the model has the `neurons` ability. Otherwise its place holds `unavailable.neurons`; for a No MLP run that reads "This model was trained without MLP layers, so it has no neurons to show."

- **`state: "none"`.** It explains what a build does and offers "Build the index". If the last build failed, it shows the `error` from the status (for example the server's `checkpoint_not_found` for a checkpoint removed mid-build) and the button reads "Build the index again". A refused build (`neurons_building`, `training_text_missing`, `model_not_finite`, …) is shown with the server's message and hint.
- **`state: "building"`.** It shows "step 1 of 2, cutting the training text into the run's tokens" and then "step 2 of 2, reading passages", each with a progress bar.
  - In phase 1, progress comes from `encoding.progress` events, matched to the run's `dataset_id` and `tokeniser_id` with split `train`. In phase 2 it comes from `neurons.progress` for this run and step.
  - `neurons.ready` or `neurons.failed` makes the panel ask for the status again. So does a reconnect of the event stream.
  - The status is also polled every 3 s while building, as a backstop.
  - The panel says honestly that a build carries on if you leave the page and stops only when the lab shuts down. There is no stop route; see the gaps below.
- **`state: "ready"`.**
  - It states how many passages of how many tokens were read, plus `window_note` when there is one.
  - Pickers: a layer picker, and a table of the 20 neurons most active at the chosen token of the prompt (`/neurons/active`), showing activation and firing rate. There is also a neuron-number box with Previous and Next.
  - The most active neuron opens by default. Its view shows:
    - its firing rate out of all positions read, and its highest activation;
    - its 12 passages, each a `TokenStrip` shaded by activation (≤0 takes step 0, the peak has a ring), with each value on hover and on focus; each passage shows the area around its peak, and a "The whole passage" button shows all of it;
    - a note on half precision;
    - tables of the tokens it raises and lowers, with the server's `effect_note` word for word.
  - "See block N's MLP in the walkthrough" opens the Walkthrough at that block's GELU step and scrolls there. This uses a new optional `openMlp` prop on `Walkthrough`, which is a small additive change.
  - A neuron that never fired gets its own explanation.
  - The honest note that most neurons have no tidy meaning is always shown.

### Shared changes, all small and additive

- `api/types.ts`: the surprise and neuron types, `neurons.*` events and the new error codes.
- `queries.ts`: `surpriseQuery`, `neuronsStatusQuery`, `buildNeurons`, `neuronQuery`, `activeNeuronsQuery`, all keyed under `"explore"`.
- `state.ts` and `Pipeline.tsx`: two new sections, `neurons` (after layers) and `surprise` (after attribution).
- `ExploreView.tsx`: the two panels, gated by ability.
- `TokenStrip`: shades now accept `scale: "diverging"` and `step: null` (unscored). A shaded token that is chosen gets an ink ring, because before this change the heat colour hid the selection.
- `tokens.css`: `--diverge-ink-*` for both themes, with at least 4.5:1 contrast checked by hand.
- `content/explain`: the topics `surprise` (excerpt `loss`) and `neurons` (excerpt `mlp`).
  - `surprise` covers nats, bits (×1.443), perplexity (= e^mean), ln V, windows, the 20,000 and 10,000 token limits, and memorisation. On memorisation it says why training text scores lower, ties this to a model trained on private writing, and promises no feature.
  - `neurons` covers GELU > 0 as firing, the index (up to 2,000 windows of ≤256 tokens, top 12, firing rate), half precision, direct effect, polysemantic neurons, that the sample can miss rare triggers, dead neurons, and that it does not claim "detects X".

## Glossary (coordinator's addition, `aa76e39`)

Before the change, `test_the_glossary_has_every_term_the_teaching_text_uses` failed. I added these entries in alphabetical order and in the glossary's style:

- **From existing teaching text:** Attention bias; Batch seed (the run's own next batch); Decoupled weight decay (decoupled); Direct effect (direct, direct contribution); Largest gradient (the weight with the largest gradient); Total effect.
- **From the new topics:** Bit (bits); Dead neuron (dead); Firing rate (fires); Nat (nats); Neuron; Neuron index (index); Perplexity; Polysemantic; Raises and lowers (raises, lowers); Surprise; Uniform level.

Result: `uv run pytest tests/test_docs.py` passed 20/20.

## Tests

- New files:
  - `Surprise.test.tsx`, 10 tests:
    - the default training passage is posted and shaded;
    - the first token is drawn as unscored;
    - typed text is posted and shaded (exact heat steps);
    - the prompt is used when the dataset is gone;
    - a chosen token's probability, rank and expected token;
    - `step2` is sent and the diverging classes appear, with a legend;
    - `run2` is sent for another run;
    - `text_too_long` shows the limit;
    - the loading state;
    - the panel is absent, with its reason;
    - the pure helpers.
  - `Neurons.test.tsx`, 7 tests:
    - the build button sends a POST; preparing progress comes from `encoding.progress` (another dataset is ignored); scanning comes from `neurons.progress` (another step is ignored); `neurons.ready` brings the picker, and the top neuron opens;
    - choosing from the list and by number, with layer change, firing rate, passages and their focusable values, and raises/lowers;
    - a never-fired neuron;
    - a failed previous build;
    - a refused build;
    - the loading state;
    - No MLP: absent, with its reason;
    - the helpers.
- **RED evidence:** with `ExploreView.tsx` reset to HEAD (so the panels are not rendered), `vitest run Surprise.test.tsx Neurons.test.tsx` gave 15 failed and 2 passed; the 2 that passed are the pure-helper tests. To be honest about the order: the components were written before the tests, not strictly test-first.
- **GREEN:**
  - `cd web && pnpm test`: 53 files, 582 tests passed. The new files' output is free of warnings.
  - `pnpm typecheck`: clean.
  - `pnpm build`: OK, with no chunk-size warning. ExploreScreen is 225.8 kB and index is 444.5 kB, both unchanged from before.

## Browser check (real server, clean worktree, Chromium)

**Setup.** I used a `git worktree` of HEAD with my diff applied, under the scratchpad, and ran the server from the worktree with the main venv's Python. It used `PORT=8471` and a private `MODELLAB_DATA`. The runs were:
- Tiny on the built-in sample, 800 steps (checkpoints 200, 400, 600 and 800);
- "No MLP" Tiny;
- Medium (6×288, context 256), 40 steps, on a 4.3 MB char-tokenised text.

The worktree, the data, the extra text and all servers were removed afterwards.

**Surprise (Tiny, step 800):**

| What was scored | Mean | Bits | Perplexity | Uniform level |
|---|---|---|---|---|
| Training opening (500 tokens) | 1.36 nats | 1.96 | 3.89 | 4.04 |
| My own sentence (63 tokens) | 3.32 nats | 4.79 | 27.6 | 4.04 |

- The training opening was read in 15 windows with stride 32. The gap between the two means is exactly the memorisation story.
- Chosen token: "token 298 "c": 0.2%, 6.10 nats, came 14th, expected " "".
- Compared with step 200: the second checkpoint's mean was 2.16, a change of +0.80 nats, and all 499 scored tokens used diverging classes.
- A 4,000-token text was read in 124 windows and paged as 1–1,000 of 4,000.
- At 390 px: `scrollWidth` was 390 = 390.
- I looked at the dark theme while comparing; it reads well.

**Neurons:**
- Tiny:
  - The build was too quick to watch.
  - Opened neurons 58, 31 and 216. For example, neuron 58 fires at 32.85% of 17,792 positions, peak 3.160.
  - A token's tooltip shows "activation −0.113" on hover and is visible on keyboard focus.
  - "See block 1's MLP" landed the walkthrough on the GELU step.
  - At 390 px the width is 390.
- Medium:
  - I deleted the encoded shards so the build had to prepare again. Phase 1 was seen at "3,000,000 of 3,887,867 characters"; then phase 2 counted up in steps of 8 passages.
  - The first build was stopped midway (720/2000) by shutting the lab down. Status then read `none`, and no index file was written.
  - After a restart, the page showed "Build the index" again. Rebuilding from the page reached `ready`, and neuron 635 fires at 37.04% of 512,000 positions.
- No neuron that never fires was found among the Tiny model's 512. That case is covered by a unit test only.
- "No MLP" run: the Neurons place reads the server's reason, and Surprise is present.
- No outbound requests. The only console errors were `ERR_CONNECTION_REFUSED` and incomplete-chunk errors while the server was down on purpose.

**Screenshots** (deviceScaleFactor 2, in this directory):
- `task-19-surprise.png`
- `task-19-neurons.png`: Medium, ready
- `task-19-neurons-building.png`: Medium, 600 of 2,000
- `task-19-surprise-390.png`

## Server gaps (server files not changed)

1. **No route to stop a neuron build.** `stop_building` runs only at shutdown, so "stop a build midway and restart it" could only be done by stopping the lab. The panel says so.
2. **No route for validation text.** The brief asks for "a passage of the run's validation text"; there is no route that returns it, so the default is the dataset preview (training text). This also suits the training-text-against-your-own comparison.
3. **No per-layer list of neurons.** Sorting thousands of neurons by firing rate or peak would need one; only the top 20 most active at a token are available. The picker offers those, plus a number box with previous and next.
4. **Graceful shutdown can hang.** In my restart script, SIGTERM to the server did not finish while the browser held `/api/events` open; I had to SIGKILL it. This is probably uvicorn waiting on the SSE stream. It is worth checking, because it would also delay `stop_building`.

## Concerns / notes

- The surprise legend is fixed from 0 to max(ln V, the largest loss), so the scale means the same thing across texts. The diverging scale's ends follow the largest change, so a few outliers can wash out the rest.
- Second-checkpoint state is kept in the panel, not in the URL.

## Fix round 1

Commit: `8dcec92` Explore Surprise and Neurons, review fixes: honest memorisation text, the prompt as ids, state in the address.

### Changes, by finding

- **Important 1, memorisation text.** The `surprise` topic, the panel and the history table now describe what is observed, not a measurement.
  - The topic now says "Training text usually scores lower". Part of a gap between two texts can be memorising, and part can be that the texts differ in style, topic or length.
  - The fair comparison is held-back text from the same files (the validation split), which this panel cannot fetch yet. A short run may never have read the exact passage, since it trains on random windows.
  - Private writing: unusually low surprise, compared with similar writing the model never saw, is a warning sign, not proof either way.
  - The panel note now calls the preview "almost all of which is training text", and says a dataset of short files can include some validation text.
  - The "Texts scored here" table repeats the caution.
  - The "Try" line now asks for a passage of similar style and length.
- **Important 2, prompt as ids.**
  - When Explore holds the prompt as ids, `Surprise` now receives them (`promptIds`). With the prompt as the source and ids present, it posts `ids` and keys the query on `ids:…`; the note says so.
  - `surpriseQuery` now takes `{text} | {ids}`.
  - Test: `ids=4,5,6` in the URL → posts `{run_id, step, ids:[4,5,6]}`.
- **Neuron number bound.**
  - The bound is `neuronsPerLayer(arch)`: 4·n_embd for the GPT, taken from `model/gpt.py`'s MLP. Other kinds get no bound; ArchInfo carries no MLP width, so the server's `bad_neuron` still guards them (server gap).
  - The number box is marked `aria-invalid` past the end, Open is disabled, and Next is disabled at the last neuron.
  - The help line says "numbered 0 to W−1, as the server counts them; layers are shown from 1".
  - Layers and neurons taken from the URL are clamped or ignored.
- **Live region.** Only the phase line is now `role="status"`. The count text is `aria-hidden`, and the progressbar carries the values. A test checks that the status holds the phase and not "10 of 100".
- **State kept across a checkpoint change.**
  - The source, an own text of up to 2,000 characters, and the comparison now live in the address. A longer own text, and the history of texts scored, are kept in the query cache (`["explore","surprise","kept",run]`), so they outlive the panels being redrawn.
  - History rows now name the checkpoint they were scored at.
  - Test: own text → training text → checkpoint 100 gives 3 rows, naming step 100 and step 200.
- **URL.** New parameters: `ssrc`, `stext`, `scmp=<run>:<step>`, `nlayer`, `neuron` (`state.ts`, with tests). An open neuron can be linked, and it survives a reload, which I checked in the browser.
- **Chart labels.**
  - `LineChart` has a new additive option, `referenceLabelsAside`: a right-hand gutter with labels beside each line's end, moved apart by at least 12 px when they would overlap (`asideLabelYs`). It is tested.
  - Surprise uses short labels: "uniform 4.04", "mean 1.43", "2nd mean 2.11".
  - The uniform fact now reads "ln 57 = 4.04 nats".
- **Loose sentences.** The glossary "Neuron" entry now says it adds its part at every token, a small negative multiple where it does not fire. The topic now says "smaller activations elsewhere".
- **Direction of a comparison.**
  - Within one run, the change is always later less earlier (`directionOf`), so a token training made easier reads below 0.
  - With another run, it is the other run less this one.
  - The legend, the tooltips, "Change in the mean, step 800 less step 200" and the chosen token all name the direction.
- **Found in the browser check.** At 390 px, a hovered token's tooltip pushed the page to 398 px. The tooltip is now capped at `min(40ch, 50vw − space)`. `placeTip` opens it towards the side with more room, so it always fits.

### New tests

- **Surprise:** ids posted; URL and history kept across a checkpoint change; the multi-window note and paging (1,500 tokens → 374 windows, "Tokens 1,001–1,500"); comparison direction (later less earlier, `div-0`, the legend's wording, `scmp` in the URL); `directionOf`, `chooseSource`.
- **Neurons:**
  - a `neurons.failed` event asks for the status again, and the failure is shown;
  - the encoding filter ignores another tokeniser and the validation split;
  - the live region holds the phase only;
  - `window_note`;
  - a 404 `checkpoint_not_found` from the status;
  - the URL neuron opens and is bounded (16 = 4·4), and choosing a neuron writes `neuron` and `nlayer`.
- **State and LineChart:** `readParams` for the new parameters; `referenceLabelsAside`.

### Gates

- **Clean worktree of HEAD at `8dcec92`:**
  - `vitest run`: 592/592 pass.
  - `tsc --noEmit`: 0 errors.
  - `vite build`: OK, with no chunk-size warning.
- **`cd server && uv run pytest tests/test_docs.py --basetemp=<private>`:** 20/20 pass.
- **The shared working tree:** typecheck and test currently fail, but only because of the Task 20 agent's uncommitted `features/runs/Timeline.tsx` (explain topics `timeline` and `timeline_map` do not exist yet). This is not from my files.

### Browser check

- **Setup:** a fresh worktree with only my changes, a real server and Tiny for 800 steps.
- **Own text compared with step 200:**
  - mean 1.43 nats at step 800 and 2.11 at step 200;
  - "Change in the mean, step 800 less step 200: −0.68 nats";
  - legend: "step 800's less step 200's; below 0, training made the token less surprising".
- **Chosen token 21:** 4.1%, rank 2; at step 200, 4.0%, rank 6, "a change of −0.05, step 800 less step 200".
- **Reload:** keeps `scmp`, `ssrc` and `stext`.
- **Layout:** width is 1440/1440 and 390/390. No console errors and no outbound requests.
- **Screenshots:** I retook `task-19-surprise.png` and `task-19-surprise-390.png`.
- The worktree, the data and the server were removed.

### Gap left (server)

- `ArchInfo` does not give an MLP width, so only the GPT's neuron box is bounded on the page.
