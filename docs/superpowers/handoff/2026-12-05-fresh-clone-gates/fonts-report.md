# Fonts report: four layout failures on GitHub's runner

Branch `claude/friendly-edison-ja2seg`, starting at bdabecb. Four commits, not pushed.

## Summary

Your reading was right. The app uses the system font (`system-ui` first in `--font-sans`).
On the runner that font is DejaVu Sans. In this container it is Inter, which is narrower,
because of a local fontconfig rule. Two layouts depended on text width:

1. **The Run `<select>` in Chat** was the only element overflowing in three of the four
   failures. A select is as wide as its longest option ("abc8af · 2 layers of width 64,
   context 64 · Finished"). With DejaVu it grew to 369–374 px and pushed the page to
   398–403 px at 390 px.
2. **The Tiny architecture map** at 1440 px: its content is 1127 px wide with Inter but
   1184 px with DejaVu, inside a 1140 px frame. That is exactly the 44 px in the CI log.

Both are fixed. All four specs pass with the runner's fonts reproduced. Both full suites
pass, and so does the web gate. I also added one small guard test that widens all text.

## The font difference

The container already has every font package that Playwright 1.63's `--with-deps`
installs for Ubuntu 26.04. I checked the list in
`e2e/node_modules/.pnpm/playwright-core@1.63.0/.../lib/coreBundle.js` under
`"ubuntu26.04-x64".tools`: fonts-noto-color-emoji, fonts-unifont, xfonts-cyrillic,
xfonts-scalable, fonts-liberation, fonts-ipafont-gothic, fonts-wqy-zenhei,
fonts-tlwg-loma-otf and fonts-freefont-ttf. The runner log shows the same packages
installed. So `apt-get` was not needed.

The container also has `fonts-inter` and `/etc/fonts/conf.d/56-prefer-inter.conf`. That
rule maps `system-ui`, `sans-serif`, `Segoe UI`, `Helvetica Neue` and similar names to
Inter. It also has fonts-dejavu, jetbrains-mono and crosextra.

| Family in the stack | This container | Runner (reproduced) |
|---|---|---|
| system-ui | Inter | DejaVu Sans |
| sans-serif | Inter | DejaVu Sans |
| Arial | Liberation Sans | Liberation Sans |
| monospace / "DejaVu Sans Mono" | DejaVu Sans Mono | DejaVu Sans Mono |

These come from `fc-match` with the container's fontconfig and with the reproduction
config. Chromium on Linux uses the fontconfig default for `system-ui`. -apple-system,
Segoe UI, Roboto and Helvetica Neue are not installed on either machine, so Chromium
skips them.

**Not proven:** I cannot see the runner's font list, so the runner having DejaVu Sans is
an inference. The evidence is that the reproduction gives the same numbers as CI:

| Check | CI | Reproduced here |
|---|---|---|
| model-architecture map overflow | 44 | 44 |
| saved-reply-states page width | 402 | 402 (398 on a second run; run ids are random hex, so widths vary by a few px) |
| context-trace page width | 403 | 399 on the first run, then 403 |

If DejaVu is removed as well, the default becomes WenQuanYi Zen Hei. The guard test
passes with that too.

## How I reproduced it

I made a scratch fontconfig at
`/tmp/claude-0/-home-user/da7fbe6b-044d-50ee-889f-61fea79df3e8/scratchpad/fc/dejavu/fonts.conf`.
It is the system `conf.d` without `56-prefer-inter.conf`. It also uses `<rejectfont>` to
hide Inter, JetBrains Mono and crosextra, which the runner does not install. I ran the
suite with `FONTCONFIG_FILE=<that file>`; Chromium inherits the variable. None of this is
committed.

```
FONTCONFIG_FILE=.../fc/dejavu/fonts.conf pnpm exec playwright test --trace off \
  context-trace.spec.ts learning-journey.spec.ts model-architecture.spec.ts saved-reply-states.spec.ts
  ✘ context-trace.spec.ts:110  (chat-context at 390 in Light: 399 > 390)
  ✘ learning-journey.spec.ts:71 (scrollWidth <= innerWidth never true)
  ✘ model-architecture.spec.ts:85 Tiny (44 > 2)
  ✘ saved-reply-states.spec.ts:7 (402 > 390)
  4 failed, 3 passed (1.9m)
```

All four failed here for the same reason as on CI. To find the elements, I ran scratch
copies of the specs (`e2e/zz-*.spec.ts`, deleted afterwards). They walked the DOM at the
failing assertion and listed elements whose right edge passed the viewport, skipping
anything inside a scrolling container. For the map they listed every child's box.

## Each overflowing element and its fix

### 1–3. Chat run picker (context-trace, learning-journey, saved-reply-states)

All three dumps showed one root and one leaf:
`div.chat > div.chat-controls > div.chat-controls__pickers > label.field > select.field__input`,
374 px wide starting at x = 29. Two things combined:

- The select's width is its longest option, so it depends on the font.
- `.chat-controls__pickers` is a flex item with the default `min-width: auto`, so it could
  not shrink below that select.

Fix (commits e8456b9 and 53886d2):

- `web/src/app/controls.css:246-251`: added `select.field__input { max-inline-size: 100%; }`.
  A select never grows past its field. A long run name now shortens the closed control
  instead of widening the page. Selects are border-box, so the 100% includes padding.
- `web/src/features/chat/chat.css:28-36`: `.chat-controls__pickers { min-inline-size: 0;
  max-inline-size: 100%; }` and `.field { max-inline-size: 100%; }`. The 12rem minimum is
  kept.
- `web/src/features/explore/explore.css:28-40`: the same for `.explore-pickers`. It uses
  the same `CheckpointPicker`. Compare already used this pattern (`explore.css` ~799–815).

My first version also changed the field minimum to `min(12rem, 100%)`, as Compare does.
In the screenshots this made the Checkpoint picker drop below the Run picker at 1440 px.
The percentage changes the row's own content size. Commit 53886d2 restores `12rem`. I
measured the final positions against bdabecb with both font setups:

- Chat at 1440: side by side, as before.
- Explore at 1440: stacked, as before.
- Both at 390: stacked and within 390 px. Before the fix, Chat with DejaVu was 402 px.
- Select width differences of 2–10 px come from the random run ids. `scrollWidth ==
  clientWidth` on the select every time, so nothing is clipped beyond the closed select's
  usual truncation at phone width.

### 4. Architecture map at 1440 (model-architecture Tiny)

The flow is `inline-size: max-content` of six nodes, and each node is as wide as its
longest line ("Normalise → 2 heads in parallel", "Token + position rows · 64 wide"). Node
widths with DejaVu were 116, 208, 207, 207, 160 and 151 px, against 116, 199, 197, 197,
139 and 137 px with Inter. The map always opened at 100%, so it fitted only when the text
was narrow enough, with 13 px to spare under Inter.

Fix (commit c1b8cc4), in
`web/src/features/microscope/architecture/ArchitectureMap.tsx:6-11, 50-53, 72, 114`:

- Until the person zooms, the zoom is `null`, meaning "follow the frame".
- The shown zoom is the fitted zoom when `fit >= 11/13`. That keeps body text
  (`--text-md`, 13 px) at least the smallest type token (`--text-xs`, 11 px). Otherwise it
  is 100%, and the map scrolls inside its existing labelled, focusable region, as before.
- With DejaVu at 1440 the map now opens at 96% and fits. At 390 it stays at 100% and
  scrolls, so the test's arrow-key, drag and "+ = 125%" steps still hold.
- Zoom in and out now work from the zoom on screen, and `0.65` became a named `MIN_ZOOM`.

I did not use a pixel width on nodes. Capping node width in rem would wrap text under
Inter too, and the saving needed is font-dependent.

New unit test `ArchitectureMap.test.tsx` (3 tests). They give the map jsdom geometry and
check three things: 96% when fitting needs a little shrinking, 100% when it needs a lot,
and Zoom in then Fit map. The first and third fail on the old code.

## Less dependence on the machine (step 3)

I made no change to the font stacks. The variation comes from `system-ui` on Linux,
which is whatever the fontconfig default is. The only ways to make it deterministic are
dropping `system-ui` (it is right on macOS and Windows) or bundling a font. Liberation
Sans (Arial-metric) is on both machines, but putting it ahead of `system-ui` would change
the look on every Mac. The mono stack already ends on fonts both machines have.

Bundling a font file locally (for example Inter or another OFL font, served from `web/`)
would make metrics identical everywhere. That is the bigger decision you asked me not to
take. I'm noting it here as the option.

## Workflow and the guard (step 5)

I left the workflow unchanged; it keeps testing with the runner's real fonts.

I added `e2e/wide-text.spec.ts` (commit d12d679, 54 lines, about 6 s). It trains one tiny
run, then visits nine main screens at 390 px with
`* { letter-spacing: 0.08em !important }` injected, and checks for no page scroll. The
screens are `/`, datasets, tokenisers, the run, Chat, Explore, the microscope architecture
view, learn and guides. Letter spacing widens text with any font, so this runs the same
on any machine.

- On the old CSS it fails with Inter: `"/chat?run=…&step=2: 438 px"`.
- With the fix it passes with Inter, with DejaVu (twice) and with WenQuanYi Zen Hei as
  the system font (twice).

It does not cover the 1440 map, because the existing model-architecture test does that.

## Commands and final output

Web gate on the final tree (`cd web && pnpm test && pnpm typecheck && pnpm build`):

```
 Test Files  153 passed (153)
      Tests  1809 passed (1809)
> tsc --noEmit
✓ built in 2.26s
```

The same gate was green before each commit. Commit e8456b9 had 152 files and 1806
tests, before the new test file.

Four specs plus the guard, final tree:

```
== runner fonts (FONTCONFIG_FILE=.../fc/dejavu/fonts.conf)
  ✓ context-trace.spec.ts:110 … ✓ learning-journey.spec.ts:71 … ✓ model-architecture.spec.ts:85 (both)
  ✓ model-architecture.spec.ts:269 … ✓ saved-reply-states.spec.ts:7 … ✓ wide-text.spec.ts:37
  8 passed (1.5m)
== normal fonts
  8 passed (1.5m)
```

Full suite with the runner's fonts (before the guard and the 53886d2 adjustment):
`FONTCONFIG_FILE=… pnpm exec playwright test --trace off` gave 10 skipped, 97 passed
(13.0m), exit 0.

Full suite with this container's normal fonts on the final tree:
`pnpm --dir e2e exec playwright test --trace off` gave 10 skipped, 98 passed (12.6m),
exit 0.

## Screenshots (deviceScaleFactor 1, Desktop Chrome)

All in `/home/user/outpost-model-/.superpowers/green/`:

- `fonts-normal/` and `fonts-dejavu/`, final code:
  - `chat-controls-*` and `explore-controls-*` at 390 and 1440, light and dark
  - `architecture-tiny-*`: 96% fitted at 1440 with DejaVu, 100% scrolling at 390
  - `chat-context-*`
  - `actual-native-inference-measurements-*`
- `before-fix-dejavu/`: the picker rows on bdabecb's CSS with DejaVu. At 390 the Run
  select runs past the panel and the page edge.

I looked at them. With the fix, the closed Run select shows "… context 64 · Fi" at 390.
That is normal select truncation, and the options list still shows full names. At 1440,
Chat's pickers sit side by side as before. In the 1440 element shots of the chat controls,
the sticky header overlaps the top edge. That is how the screenshot was taken, not the
layout.

## Not reproduced or open

- **Runner fonts are inferred.** DejaVu Sans as the runner's `system-ui` is inferred from
  the matching numbers, not observed.
- **Separate flaky test.** `model-microscope.spec.ts:9` "follows real saved GPT weights
  through the model microscope" failed once in a normal-fonts full run (between my
  commits). Its Embeddings tab lacked "The token table has 32 rows…", which needs the
  manifest. Run alone with `--repeat-each 2`, it also fails intermittently on bdabecb's
  web code (1 of 4), so it is pre-existing and not about fonts or layout. It passed in
  the DejaVu full run and in the final full run. It needs its own ticket. I did not file
  a beads ticket, because this repository's tickets are owner-managed.
- **Other selects.** Other screens use selects inside their own grids. The shared
  `select.field__input` cap covers them, but only the screens above were checked by eye.
- **Not done:** I did not run `playwright install` or `apt-get`. Every server and browser
  I started has stopped (`ps` shows no chromium, playwright, vite or modellab process).
  No `/tmp/modellab-e2e-*` folders are left.
