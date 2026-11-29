# Task 16 report: Explore, the Walkthrough

## What I built

**Step-by-step view** (`c93a1be`)
- `web/src/features/explore/walk.ts` (pure): `STAGE_OF`, `groupSteps`, `nextStep`, `prevStep`, `firstStepOfBlock`, `findStep`, `blockCount`, `removedParts` and `formatShape`. `removedParts` works out which parts were left out from the step ids in the trace: no `pos_emb`, no `ln1`, no `mask`, no `mlp_up`, or `replace_attn` present. The walkthrough therefore always matches the model as it was built.
- `TraceValue.tsx`:
  - **Vectors** are a canvas strip, wrapped into rows of 64 cells. Colours come from the diverging tokens; attention and probabilities use the sequential scale with the sqrt curve. A cell's exact value shows on hover. The strip is one tab stop: focus starts at entry 0, Left/Right and Up/Down move by one cell or one row, and Home/End jump to the ends. A readout line of fixed height shows `name[i] ("token") = value`, or min/max/length when nothing is selected. There is a legend and a "Copy as a list" button (a masked score is copied as `-inf`). One-row vectors of 32 or fewer entries also have their tokens written under the cells.
  - **Matrices** use the existing `Heatmap`, with the row in use marked and a note when rows or columns were cut.
  - **Scalars** are shown as a plain number.
- `Walkthrough.tsx` is the panel:
  - Steps are grouped by stage and block in a list that scrolls inside itself. The current step is in the middle: group, head, title, "Step i of N", formula, `note`, then inputs and output.
  - `CodeExcerpt` sits beside it with `highlightLine`.
  - Navigation: Previous/Next buttons, and the ←/→ keys anywhere in the panel. The keys stand aside for inputs, selects, textareas, `pre` and anything marked `data-own-arrows`, and the handler is on the panel, not on `window`.
  - A Head picker and "Jump to" (Embeddings, Block N, Output).
  - A list of parts that were left out, when there are any.
  - Explain topics `walkthrough` plus the current stage's topic.
- `queries.ts`: `traceQuery(runId, step, ids, position, head)` sends the panels' token ids. Its key is `["explore","trace",run,step,ids,position,head]` with `staleTime: Infinity`, so there is exactly one request per (checkpoint, ids, position, head). When the head or token changes, `keepPreviousData` keeps the same step open and marks it "updating…".
- `CodeExcerpt` has a new `highlightLine` prop, a line number in the file. It marks that row (`aria-current`, accent band) and adds "line N marked" to the header. It scrolls only the code box, never the page. A follow-up commit (`8b38270`) lets the header wrap.
- Explore wiring:
  - `"walkthrough"` is added to `SECTIONS` and to the Pipeline map.
  - The panel appears when the run's kind lists `walkthrough` in `abilities`. The server's `explore_panels` does not list it, and I did not edit the server.
  - Whether it opens depends on the model: if its `arch.abilities` includes `walkthrough` the Walkthrough is shown; if `arch.unavailable.walkthrough` exists, "No walkthrough for this model: <reason>" appears in its place; otherwise nothing is shown.
- Teaching text in `explain.ts`: `walkthrough`, `walk_embeddings`, `walk_attention`, `walk_mlp`, `walk_unembed`. Each claim was checked against `model/gpt.py`: pre-norm `ln_1`/`ln_2`, `qkv` split into H heads of D, scores scaled by √D, the mask, softmax, `proj`, `x = x + attn_out`, the MLP widening to 4C with GELU and back, `ln_f`, a bias-free `head` tied to `tok_emb`, init std 0.02, softmax at temperature 1 in the trace, and top 50 shown.
  - The walk topics carry no `excerpt`, because the code is already beside the step and would otherwise appear twice.
  - "pre-norm" and "neuron" are not emphasised, because the glossary test needs every emphasised term to be in `docs/glossary.md`, which I am not allowed to edit.
- Small fix in `explore.css`: Compare's run pickers widened the page by 3 px at 390 px once a run with a long label existed. This was there before; it showed up during my check.

**Flow view** (`c4c719a`, `7ee118a`)
- `flow.ts` (pure) lays the diagram out from the trace and the `attention_row` answer.
  - **Shapes:** a node for every token, the token and position embeddings, the add, each block (as a frame), each head, the attention output, each add, each MLP, the final norm, the unembedding, and up to 8 candidates.
  - **Real-number links:**

    | Link | Width shows | Source |
    | --- | --- | --- |
    | token → head | attention weight, ≥ `ATTENTION_THRESHOLD` = 2% | `attention_row` |
    | along the stream | stream norm | trace vectors |
    | into the stream | norm of what attention or the MLP adds | trace vectors |
    | embeddings | token and position vector norms | trace vectors |
    | to candidates | probability | trace |

    Norms are computed on the client from vectors the trace returns.
  - **Unweighted links:** head → attention output, stream → MLP, and the other tokens' streams. They are drawn dashed, and the panel explains why.
  - **Thinning:** above 1200 links, `attentionCut` raises the threshold and the panel says so.
  - `stages` is the text alternative, rendered as an ordered list in "The diagram in words".
- `FlowView.tsx`:
  - React draws the SVG.
  - `d3-zoom` handles pan and zoom: drag, Ctrl/⌘+wheel or pinch, the Zoom in, Zoom out and Fit buttons, and the +/− keys. The transform is written straight to the group, so panning never re-renders. `d3-shape`'s `linkHorizontal` draws the curves and `d3-scale` maps numbers to widths.
  - The first view is fitted to the frame's width and height.
  - **Draw-in:** stages appear in data-flow order and take about 2.4 s whatever the depth. "Play again" replays it. With `prefers-reduced-motion` nothing animates, the button is hidden, and the whole diagram is drawn at once.
  - **Hover or focus** lights a part and the links in and out of it, and puts its numbers in words in a fixed one-line readout. For a head this means its top weights, so attention is not shown by colour alone: thickness and a number on focus.
  - **Choosing a part** opens its step:
    - a head sets that head and opens that block's softmax step;
    - the chosen token opens `tok_emb`;
    - another token makes that token the chosen one.
  - **Keyboard:** the diagram is one tab stop with roving focus. Left/Right move along the flow, Up/Down move within a column (a block's heads, the tokens, the candidates), and the view pans to the focused part.
- `components/SeeElsewhere.tsx` is a small component of plain links (new tab, `noopener noreferrer`, nothing fetched). The panel credits Transformer Explainer and links to it through it.
- `THIRD-PARTY.md` lists the D3 modules (`d3-zoom`, `d3-selection`, `d3-shape`, `d3-scale`, all ISC, and the modules they pull in), the `@types` packages, and a new section, "Ideas taken from elsewhere", for Transformer Explainer.

## Transformer Explainer licence check (2026-11-29)
- Site: https://poloclub.github.io/transformer-explainer/ (answered 200).
- Repository: https://github.com/poloclub/transformer-explainer. Its `LICENSE` is the MIT License, "Copyright (c) 2022 Polo Club of Data Science", read raw from `raw.githubusercontent.com` on 2026-11-29. It is a Svelte and Vite project.
- I took the idea only and copied no code or assets. It is credited in `THIRD-PARTY.md` and on the panel, and linked through `SeeElsewhere`.

## Tests
- TDD RED, for the components:
  - `pnpm exec vitest run src/components/CodeExcerpt.test.tsx src/features/explore/walk.test.ts src/features/explore/Walkthrough.test.tsx` failed. CodeExcerpt: "Expected the element to have attribute aria-current="true", Received null". Walkthrough: "Failed to resolve import ./flow" (the module did not exist yet).
  - `walk.ts` was written just before its tests, so `walk.test.ts` passed on its first run rather than failing first.
- GREEN, last run on the final tree (`cd web && pnpm test && pnpm typecheck && pnpm build`):
  - 468/468 passing across 44 files, output clean (no act or console warnings), typecheck clean, build OK.
  - Each of the four commits passed the same gates in the state it was committed. The first commit was gated in a step-only state with the flow files set aside: 457 passing, typecheck and build clean.
- New tests:
  - `walk.test.ts` (6): grouping, no-MLP group, removed parts, next/prev ends, block and step lookup, shapes.
  - `flow.test.ts` (5): vector length, threshold, thinning, real lengths as weights, no position or MLP nodes.
  - `Walkthrough.test.tsx` (16):
    - loading and error states;
    - one request with ids, position and head;
    - stepping through every step in order and stopping at both ends;
    - arrow keys move the step but not while a select uses them;
    - jump to a block, then a head change asks again with the new head and keeps the step; going back to a head already seen asks nothing;
    - the excerpt gets the step's `excerpt` and `line`, marked;
    - a vector's exact value is reachable by keyboard;
    - copy as a list;
    - a no-MLP model has no MLP group and the part left out is named;
    - flow view:
      - one node per token, block, head and candidate, and one link per weight ≥ threshold;
      - choosing a head opens its softmax step for that head;
      - choosing a token chooses it;
      - arrow keys move between parts without moving the step, and the readout gives the weights;
      - the ordered-list text alternative;
      - a no-MLP model has no MLP nodes.
  - `Explore.test.tsx` (+3): absent for a kind without the ability; shown and asking with ids; the reason shown in its place when the build rules it out.
  - `CodeExcerpt.test.tsx` (+1): the highlighted line is marked, and the mark goes when the prop is removed.
- `server/tests/test_docs.py` passes (20, including the glossary term check). Server files are untouched.

## Browser check
- Server from a clean `git worktree` (first HEAD plus my web build, then the final HEAD `7ee118a`), `PORT=8765`, its own `MODELLAB_DATA`.
  - The worktrees, data and server are now removed and stopped.
  - On my first start I pointed `MODELLAB_DATA` at a `data` folder that already existed in the shared scratchpad. The server only read it, and I stopped it within a minute and moved to a private folder.
- Runs on the built-in sample, char tokeniser:
  - Tiny, 300 steps;
  - Tiny "No MLP", 300 steps;
  - Medium-shaped (6×6, width 288, context 256), 40 steps;
  - Medium-shaped, stopped at step 155.
- Both themes at 1440 and 390 px. Results:
  - no console errors, no outbound requests, no sideways page scroll at 390 px after the Compare fix;
  - the diagram pans inside its frame;
  - with reduced motion there is no animation and no "Play again".
- No MLP: the walkthrough lists attention groups only, names "No MLP: each block is attention alone.", and the flow view has no MLP nodes.
- Performance on Medium, step 155, 64-token prompt, 6×6 heads (958 links, 495 of them attention, 143 nodes):

  | Measure | Time |
  | --- | --- |
  | trace request on the server | 0.05–0.15 s (0.77–0.85 MB of JSON at 64 and 256 tokens) |
  | page open to the step shown | 0.6–1.0 s |
  | switching head from the diagram (new request + render) | 183 ms |
  | Next/Previous (two animation frames) | 29–53 ms |
  | hovering a head | 37–56 ms |

  With 256 tokens it opens in about 0.9 s with 1615 links.
  - The 40-step Medium spreads attention so thinly that no weight reaches 2%. The panel then says that no attention links are drawn and why; "The diagram in words" still gives each head's top weights.
- Screenshots in this directory, at deviceScaleFactor 2, from the final-HEAD worktree:
  - `task-16-walkthrough.png`: block 2, head 2, softmax, with line 191 marked;
  - `task-16-flow.png`;
  - `task-16-flow-390.png`: dark theme, 390 px.

## Files
- **Created:** `web/src/features/explore/{walk.ts,walk.test.ts,flow.ts,flow.test.ts,TraceValue.tsx,Walkthrough.tsx,Walkthrough.test.tsx,FlowView.tsx,traceFixture.ts,walkthrough.css}`, `web/src/components/SeeElsewhere.{tsx,css}`.
- **Modified:** `web/src/components/CodeExcerpt.{tsx,css,test.tsx}`, `web/src/api/types.ts` (trace types only), `web/src/content/explain.ts`, `web/src/features/explore/{ExploreView.tsx,Explore.test.tsx,Pipeline.tsx,queries.ts,state.ts,explore.css}`, `web/package.json`, `web/pnpm-lock.yaml`, `THIRD-PARTY.md`.

## Concerns
1. **Main bundle now over Vite's 500 kB warning:** `index` went from 496.7 to 502.8 kB. All of the growth is the new teaching text in `explain.ts`, which every screen imports. D3 is only in the Explore chunk (70.6 → 181.6 kB, lazy-loaded with the route). The fix is outside this task: lazy-load the explain content, or the remaining eager screens.
2. **No server gaps that block the panel.** Two notes:
   - The kind's `explore_panels` does not list "walkthrough"; the web uses `kind.abilities` instead.
   - The trace has no per-head output norms for heads other than the chosen one. That is why head → attention output links are unweighted. A server field with each head's output length would let them carry a number.
3. **Line mapping for highlighting:** `line − start_line` assumes an excerpt has no nested marker lines taken out. That holds for the `gpt.py` and `sampling.py` excerpts the steps use, and it is the same assumption the existing line numbering makes.
4. **Token labels are left off for long prompts:** in the flow view, rows shorter than 9 px (more than about 53 tokens) have no labels drawn. Their names are still in the readout, in the accessible names and in the text alternative.
5. **Touch:** a drag on the diagram pans it, which can capture vertical swipes that start inside the frame on a phone. The rest of the page scrolls normally.

## Fix round 1

Commits:
- `20a95d2` Walkthrough review fixes: zoom kept, exact width key, focus at the ends, every part left out named
- `304d01f` Walkthrough teaching text: colour by distance from zero on each strip's own scale, the mask's part, the batch axis, indirect hints of order

**Important**
1. **Zoom.**
   - The zoom transform now lives on an outer `<g>` that is never remounted. "Play again" keys an inner `<g>` only, and the outer one also re-applies the stored transform on render.
   - The zoom behaviour is set up, and the view fitted, only when the frame's size or the diagram's shape changes (`layout.width × layout.height`, which depends on tokens, layers, heads and candidates). Changing head or token, or `attention_row` arriving, no longer refits.
   - Test: `keeps the person's zoom through Play again and a change of head`. It zooms in, presses Play again, chooses Block 2 head 2 in the diagram, checks the transform is unchanged each time, then checks Fit restores the fitted transform.
   - In a real browser on an iPhone 13 emulation, the transform after a pinch (`translate(-620,-215) scale(1)`) was unchanged after Play again and after choosing a head.
2. **Width key.** A new `WidthKey` list, shown in the panel and at the top of "The diagram in words", says exactly how widths are drawn:
   - **Lengths:** one square-root scale for the whole diagram, so a zero is still a hairline. Covers the stream, what attention and each MLP add (or put in its place), and the token→embedding, embedding→sum and position→sum links.
   - **Shares:** attention and probability on a straight scale, from a hairline at 0 to the thickest at 100%.
   - **Dashed lines:** the other tokens' streams, the head→attention-output links, the stream read into the MLP, and (with residual connections off) a stream that a block replaces.

   The `flow.ts` header documents both scales with their ranges and points to `WidthKey`, so the two are changed together.
3. **Focus at the ends.** Previous and Next use `aria-disabled` and stay focusable; at the ends their click does nothing, so focus stays and the arrow keys keep working. Styled in `walkthrough.css`.
   - Test: `keeps focus on Previous and Next at the ends, where they do nothing`.
   - The stepping test now checks `aria-disabled`.
4. **Parts left out, and models without the walkthrough.**
   - `removedParts(steps, untied)` names untied weights. The value comes from the run's settings (`run.config.tie_weights === false`, passed down by ExploreView), because untying changes no step in the trace.
   - The "Walkthrough" place is now always in the section list. It holds either the panel or "No walkthrough for this model: <the model's reason, or the generic `NO_WALKTHROUGH`>". The Pipeline and section navigation therefore match what is rendered, and the "no panels" note ignores that place.
   - Tests: `walk.test` (untied, and no-MLP with no residual connections), `names untied weights among the parts left out`, and `says why, in its place, for a kind without it` (Explore).

**Minors**
- **No residual connections.**
  - The old stream going into the "=" node, and on to the MLP's "=", is drawn unweighted (dashed).
  - The block now says "attention puts in the stream's place a vector of length …".
  - `removedParts` says "attention output and MLP output each replace", or "attention output replaces" when the model has no MLP.
  - Test in `flow.test`.
- **Teaching text.** Corrected in `walkthrough`, `walk_embeddings` and `walk_attention`:
  - colour now means distance from zero, on each strip's own scale (not comparable between strips; shares use a fixed scale);
  - "(with the causal mask)" added where the first token is said to see only itself;
  - `(B, T, C)` with the batch axis explained;
  - indirect hints of order without position embeddings, matching `docs/experiments.md`. The same wording is used in `removedParts`.
- **Lit dashed lines.** A lit line with no number stays dashed (lit paths now carry the unweighted class and `pathLength`).
- **Stable handlers.** `onKeyDown` and `choose` are stable (`useCallback` over a ref to the latest handlers), so `memo` on `FlowPart` takes effect.
- **CodeExcerpt.**
  - The file name never breaks: `nowrap` with an ellipsis and a `title` when it is longer than the row; the line note wraps under it.
  - The test was renamed to "marks the highlighted line, and says so in the header". jsdom has no layout, so the scroll position is checked in the browser instead.
- **New tests.**
  - Empty state: `says when the model sent no steps`.
  - Reduced motion: `does not move when reduced motion is asked for, and offers no replay`. It stubs `matchMedia` and checks there is no play class, no button, and the full diagram.
- **`walkthrough.css`.**
  - Now uses tokens: `--nav-width` for the step-list column, `calc(2 * var(--space-8))` for the fields.
  - Commented layout constants remain: the two list heights, and the 80rem and 48rem breakpoints (equal to `--content-max` and the app's phone width; media queries cannot read custom properties). The dash fractions are also commented.
- **Touch.**
  - d3-zoom now ignores one-finger touches. With `touch-action: pan-y`, one finger scrolls the page and two fingers pan and pinch. The keyboard hint now says "two fingers on a touch screen".
  - Checked in Playwright with `devices['iPhone 13']` (hasTouch) and CDP touch events:
    - a one-finger upward swipe on the diagram scrolled the page 253 px and left the zoom unchanged;
    - a two-finger spread zoomed from scale 0.2 to 1 and did not scroll the page;
    - no sideways page scroll, no page errors.
  - Mouse drag still pans.

**TDD evidence**
- RED: the new and changed test files were copied into a clean worktree of `8b38270` and run with `pnpm exec vitest run src/features/explore/{Walkthrough.test.tsx,flow.test.ts,walk.test.ts}`. Result: 6 failed, 27 passed.
  - Failed: parts left out (no untied, old wording); replaced stream weighted; focus at the ends; stepping (`aria-disabled`); untied named; zoom kept. For the zoom test: "expected null to be 'translate(-90,-8.39…) scale(0.748…)'", because the remounted group lost its transform.
  - The reduced-motion test passed there (behaviour that already worked, now covered).
- GREEN: gates were run in a clean worktree of HEAD plus my changes, because the shared checkout fails typecheck on another agent's unfinished `explain` split: `pnpm test` 474/474 with clean output; `pnpm typecheck` clean; `pnpm build` OK; `server: uv run pytest tests/test_docs.py` 20 passed (glossary terms included).

**Explain text and the other agent's split**
- `web/src/content/explain.ts` is being split by Task 17 (uncommitted, into `content/explain/*.ts`).
- I committed only my four sentence changes, as a blob built from HEAD's `explain.ts` plus my hunks (`git update-index --cacheinfo`). Their working copy was left as it is.
- I applied the same four changes to their untracked `web/src/content/explain/explore.ts`, where the `walk*` entries now live, so their split carries the corrections. Their working `explain.ts` no longer holds these entries.

**Browser check**
- Server from a clean worktree of HEAD plus my changes, on a private data folder. Two runs:
  - a Small preset (4×4) run;
  - a Tiny run with no residual connections and no weight tying.
- Small run, 61 tokens, 228 attention links: trace shown in 0.36 s, head switch 101 ms, Next/Previous 28–33 ms, no outbound requests, no sideways scroll at 390 px. With reduced motion there is no animation and no replay button.
- `task-16-flow.png`, `task-16-flow-390.png` and `task-16-walkthrough.png` were retaken; the width key is visible and the file name is unbroken.
- The server is stopped, and the worktree and data are removed.
