# Task 18 report: Explore, attribution and switching off

## What I built

**Commits:** `ee4b086` (the feature), `7aa1ee4` (no page scroll at 390 px; embeddings row label), `c2c12ab` (odds bound text; odds lede when switched off).

- **`ablation.ts`** (pure): `parseOff`, `formatOff`, `parseMode`, `toggle`, `isOff`, `fitOff`, `toRequest`, `partName`, `countApplied`. The address uses `off=h<layer>.<head>,m<layer>,b<layer>` (0-based, as the server counts) and `mode=mean`. Zero is the default and is left out of the address. Parts are kept in model order with no duplicates. Switching a block off removes that layer's single heads and MLP from the list. `fitOff` keeps only the parts the model has: it checks the layer and head counts and `has_mlp`.
- **State** (`state.ts`): `off` and `mode` added to `ExploreParams`. `SECTIONS` gains `attribution`, placed after `odds`; `Pipeline` lights blocks and unembed for it.
- **`Attribution.tsx`** is a new panel, "Which parts made the answer". It is placed like the Walkthrough: when the model lacks the `components` ability, the panel is replaced by "No attribution or switching off for this model: <the server's `unavailable.components`>".
  - **Candidate picker:** the whole model's 20 likeliest tokens. It reuses the odds request at the model's own settings, so no extra request is made. The default is the top token.
  - **Chart:** a signed bar per part from `POST /api/inspect/attribution`. Parts are grouped (Embeddings / Layer N: heads, attention bias, MLP) in model order, or listed ungrouped "Largest first".
  - **Measure switch:** the push on the score (`logit`), or "Push less the average token's" (`logit_minus_mean`).
  - **Under the chart:**
    - a text summary (the largest push up and the largest push down);
    - the sum: the parts plus the final norm's bias add up to the sum, set against the real score and its probability;
    - the server's `approximation`, word for word.
  - **Bars switch parts off:** clicking a head's or an MLP's bar toggles it. The embeddings and attention-bias rows are not buttons, because the server switches neither off on its own. A part that is off says "off" in words.
  - **With anything off:** the panel says "With the parts switched off, "x" went from A to B". It also says the bars are still the whole model's, because attribution has no ablation input.
- **`SwitchOff.tsx`:**
  - **`SwitchOffControls`:** a layers × heads grid of toggles (`aria-pressed`, labelled "Switch off layer 1, head 2"), plus an MLP column when the model has MLPs and a "Whole block" column. A head or MLP inside a block that is off is shown pressed and disabled. Also: a Zeros / "Its average over the prompt" choice, and "Put everything back". A model without MLPs gets no MLP column and a line saying why.
  - **`DamagedBanner`**, shown above the panels while anything is off. It contains:
    - what was asked, and which panels use the damaged model;
    - the **server's echo**, for example "The server switched off 3 heads, 1 attention bias and 1 MLP (5 parts)", with a details list of every applied part;
    - the server's mode `note`, word for word;
    - any parts the address named that the model lacks ("This model has no Layer 1, head 6: it is left out.");
    - "Put everything back".
- **`OddsPanel`:** with an ablation, it asks for the odds at temperature 1 / no top-k, carrying the ablation. This is the same request the banner uses, so it is made once. The panel then shows:
  - damaged against whole model (`raw` against `baseline`) in one `BarList`;
  - a sentence on the whole model's top token and the damaged model's top token.

  A token missing from one list is shown as "≤ <that list's last prob>". The panel never invents a value for it. Temperature and top-k controls are hidden meanwhile, with a line saying so.
- **`StepThrough`:** when anything is off, the generate request carries `ablation`. A note says that, and also:
  - the server writes without the KV cache;
  - the cache race uses the whole model;
  - changing what is off starts the text again. The panel key includes `off` and `mode`, and so does the moment key.
- **Shared components:**
  - **`components/SignedBars`** (new): bars either side of zero, using the diverging tokens `--diverge-neg-3` and `--diverge-pos-3`. It has a legend naming both directions, axis ends, signed numbers with a true minus, groups, and optional toggle rows.
  - **`BarList`**: `value` and `compare` may now be `null` (not known), with per-item `missing` and `compareMissing` text. Existing callers are unchanged.
- **Types** (`api/types.ts`): `SwitchedOff`, `AblationRequest`, `AblationMode`, `AppliedComponent`, `AblationEcho`, `AttributionRequest`/`Result`/`Breakdown`, `Contribution`, `AttributedComponent`. Also `InspectRequest.ablation`, `InspectOdds.baseline`, `InspectResult.ablation`, `GenerateRequest.ablation`, `DoneEvent.ablated`, and the error code `bad_ablation`.
- **Teaching text:** `attribution` and `ablation` were added to the Explore group, with excerpts `unembed` and `block`. Each claim was checked against the server code:
  - `attribution.py` holds the final layer norm's scale at its real value; the parts plus the bias then add up to the real score exactly. The text says what this leaves out: the shares depend on the held scale; the bars are direct effects only; a part with a small bar can matter through later parts; `logit_minus_mean` does not add up to the score.
  - A model without the final layer norm holds nothing.
  - `edits.py` and `service.switch_off`: where the head and MLP outputs are replaced, and why a block includes the attention bias.
  - Zero mode feeds the model inputs it never saw in training; mean mode is gentler.
  - The **mean is taken over every token of the prompt, including later ones** (`output.mean(dim=1)`), so an early token receives a little of what comes later.
  - In mean mode a block keeps its attention bias.
  - Switching off shows total effect, including what later layers do and the final norm's rescaling.
  - Generation with ablation runs without the cache, so the mean is taken afresh at each step.

Chat is not wired, because the brief does not ask for it.

## Tests

- New: `ablation.test.ts` (9), `SignedBars.test.tsx` (3), `Attribution.test.tsx` (14). Additions to `odds.test.ts` (3), `BarList.test.tsx` (1) and `state.test.ts` (off and mode).
- `Attribution.test.tsx` covers:
  - the grouped signed bars, the sum and the caution;
  - the candidate picker's request, and sort by size;
  - a head toggled in the grid: the URL gets `off=h0.1` and the odds request carries `{components:[{kind:"head",layer:0,head:1}],mode:"zero"}`;
  - the odds panel set against the baseline, with the change sentence and ≤ bounds;
  - the banner: requested parts, the server's echo count and note, and "Put everything back" clearing the URL;
  - mean mode in the URL and request, with the mean note;
  - a click on an attribution bar toggling the part, with before and after for the candidate;
  - a block covering its heads (pressed and disabled);
  - the Step through generate request carrying the ablation;
  - dropped parts that the model lacks;
  - a no-MLP model: no MLP toggle, plus the note;
  - absent, with the server's reason, and no ablation or attribution requests sent;
  - loading and error states.

### TDD evidence

- **RED:** `pnpm exec vitest run src/features/explore/Attribution.test.tsx`, run before the panels existed: **14 failed (14)**. These failures were expected, because there was no attribution region, grid or banner yet.
- `ablation.ts` was written just before its test file, not test-first. Its tests passed on their first run (9/9).
- **GREEN:** `cd web && pnpm test` gave **51 files, 554 tests passed**, with no warnings in the output. `pnpm typecheck` was clean. `pnpm build` was OK, with no chunk-size warning.

## Browser check

- **Setup:** a clean `git worktree` of HEAD in the scratchpad, rebuilt at each commit (final `c2c12ab`). The server came from the worktree's code (`PYTHONPATH` pointed at it, using the main venv's Python), with `PORT=8431` and a private `MODELLAB_DATA`.
- **Runs:** sample dataset, char tokeniser, then Tiny (2 layers × 2 heads, 800 steps) and "No MLP" (the same with `use_mlp: false`).
- **Results with the real server** (from the Playwright script):
  - **Attribution:** the parts add up to 4.96, matching the real score 4.96. The largest push up is layer 2's MLP (+2.43); the largest push down is layer 2's head 1 (−0.399).
  - **Layer 2 head 1 off, zero:** the top token's probability went **up** from 43% to 59%. This fits the head's negative bar.
  - **Same head, mean:** 54%, and the mean note was shown.
  - **Layer 1 MLP added:** the top token fell to 13%, and the new top token is "y" at 57%.
  - **Block 1 added:** the echo read "3 heads, 1 attention bias and 1 MLP (5 parts)".
  - **Run 20** wrote from the damaged model.
  - **"Put everything back"** removed `off` and the banner, and the temperature controls came back.
  - **No MLP model:** the grid columns are Head 1, Head 2, Whole block, with the note shown. Block 2 off gave "2 heads and 1 attention bias (3 parts)".
  - No console errors and no outbound requests in any page.
- **390 px:** at first, `scrollWidth` was 516. The cause was a long nowrap inline-code formula in my `attribution` teaching text (found by bisecting). I split the formula into short code spans, and it is now 390 = 390.
- **Screenshots** (deviceScaleFactor 2) in this directory:
  - `task-18-attribution.png`
  - `task-18-switched-off.png`: the banner and the odds before/after. For this picture only, the panels between them were hidden with an injected style, so both fit in one view.
  - `task-18-attribution-390.png`
  - `task-18-attribution-dark.png`: dark theme, with two parts off.
- **Clean-up:** the server was stopped, and the worktree and data were removed.

## Server gaps (not changed)

- Attribution takes no `ablation`, so the bars cannot show a damaged model's split. The UI says the bars are the whole model's.
- With an ablation, inspect's `odds.baseline` gives only the whole model's top 20 raw candidates. There is no probability for a specific token outside either list, so the change for a token that dropped out is written as a bound ("at most X%"). A `baseline` and damaged probability for the chosen candidate would make this exact.
- The generate stream's `done` event says only `ablated: true/false`; it does not echo what was applied. Step through therefore relies on the banner's echo, which comes from inspect.

## Concerns

- The mode radios are controlled by the URL. In a real browser, React Router updates the URL in a transition, so the radio's checked state settles a moment after the click: Playwright's `.check()` reported "did not change its state", while `.click()` followed by waiting for the URL worked. It looks fine to a person, but it may be worth a look.
- Changing anything that is switched off restarts Step through's text. I chose this so that a text never mixes two models.

## Fix report, round 1

**Commit:** `c3ee3ad`, "Explore switching off, review fixes: mean mode says the attention bias is left as it is; bounds never understate".

Task 19's agent has uncommitted changes in the shared checkout (`queries.ts`, `types.ts`, `explain.ts`, `TokenStrip*`, `tokens.css`, `Surprise.tsx`, and a second hunk of `explain/explore.ts`). Two things follow from that:
- I staged only my own hunks. My one hunk of `explain/explore.ts` was added with `git apply --cached`.
- I ran the gates in a clean worktree of `c3ee3ad`.

### What changed

- **Mean mode, important.** `ablation.ts` `appliedEffect(echo)` splits the server's echo into the parts that changed and the parts left unchanged. In mean mode an `attn_bias` counts as unchanged, because `edits.py` `edit_attn_bias` returns its input unless the mode is zero.
  - The banner now reads: "The server replaced 2 heads and 1 MLP (3 parts) by their average over the prompt. Layer 2 attention bias is left as it is: the same at every token, so its average is itself."
  - The details list marks the bias "named, but left as it is".
  - Zero mode still says "switched off … 1 attention bias".
  - The test fixture's mean note is now the server's full `MODE_NOTES["mean"]`.
  - New test: `off=b1&mode=mean`.
- **Bounds.**
  - `formatAtMost` rounds up: 0.104 gives "at most 11%", below 1% gives "under 1%", and 0 gives "0%". It never writes "at most <1%" or "at most 0%".
  - `formatBound` gives "≤ 15.1%" in the odds list, rounded up to 0.1, and "≤ 0.1%" for anything below that. It is never "<0.1%", so a bound cannot be read as a measured value.
  - Screen readers also hear "(not listed)" after a bound. To allow this, `BarList`'s `missing` is now a `ReactNode`.
  - The old "10% to at most 10%" test now uses 0.104 and expects 11%. New `formatAtMost` and `formatBound` tests were added.
- **Mode radios.** The radios now keep a local optimistic state, re-synced from the URL.
  - A direct test renders `SwitchOffControls` with a parent that does not update. It fails without the fix: in jsdom the router updates synchronously, so the whole-screen version could not tell the difference.
  - In the real browser, Playwright's `.check()` now succeeds. It failed before.
- **`parseOff` and the address.**
  - `readOff` returns the entries it cannot read. A note says, for example, 'The address names "zz", which is not a part: left out.'
  - `tidy` drops heads and MLPs whose block is also named, so the block wins. Turning the block back on restores every part of it (tested).
  - `resolveOff` sends nothing, and says why, when more than `MAX_SWITCHED_OFF` (200) parts are chosen (tested with 12 × 16 + 12 = 204).
  - `ExploreView` now calls `resolveOff` alone, and the banner takes `notes`.
- **Embeddings label.** The row reads "Token (no position embeddings)" when `run.config.use_position === false`; this is tested. The teaching text is conditioned in the same way.
- **Toggles.**
  - The name now includes the visible state, for example "Switch off layer 2, head 1, now off, with block 2".
  - A note under the grid says in words that a block's heads and MLP are off with the block and come back with it. The old `title` was removed.
- **`DoneEvent.ablated`.** If an ablation was sent and the server answers `ablated: false`, Step through says "the server says it wrote this text with the whole model" (tested).
- **Race.** `InferenceView`'s race builds its own request body with no ablation. A test runs Step through with `off=h0.0&mode=mean`, then the race, and checks two things: every race request has no `ablation`, and the note says "The race below uses the whole model."

### Gates (clean worktree of `c3ee3ad`)

`pnpm test`: 51 files, 565 tests passed, with clean output. `pnpm typecheck`: clean. `pnpm build`: ✓, no chunk-size warning.

### Browser

- **Setup:** the server ran from a worktree of `c3ee3ad` on port 8431 with a fresh data folder, and I trained a new Tiny run of 800 steps.
- **Block 2 in mean mode:** the banner reads as quoted above. The odds say "the whole model's top token " " went from 43% to 24%. The damaged model's top token is now ",", at 42%."
- **Odds list:** bounds read "≤ 0.2% (not listed)" and "≤ 0.1%".
- **Other checks:** the radio is checked straight after the click. The toggle names carry their state. There were no console errors and no outbound requests.
- **Screenshot:** `task-18-switched-off.png` was retaken with block 2 in mean mode. As before, the panels between the banner and the odds are hidden for the picture.
- **Clean-up:** the server is stopped, and the worktree and data are removed.
