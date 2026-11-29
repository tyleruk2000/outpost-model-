# Context for web tasks in this plan

The Python server (`server/modellab`) is the source of truth for every API shape: read the route you call and mirror it in `web/src/api/types.ts`.
Read before writing: `CONTRIBUTING.md` (conventions), `web/src/api/{client,types,events,queries}.ts`, `web/src/app/{routes,Layout,nav}.tsx`, `web/src/app/tokens.css`, `web/src/components/` (Page, ExplainPanel, CodeExcerpt, Loading/Empty/ErrorState, TokenStrip, LineChart, Histogram, Heatmap, BarList, GenerationSettings …), `web/src/content/explain.ts`, and the feature you extend.

Rules that bind every web task
- Tokens only (no literal colours, font sizes or spacing in component CSS); monospace for tokens, ids and numbers; colour reserved for data and status; dense but calm; both themes must look right. Never describe a colour scale as "darker/lighter is more" (it inverts between themes): say "stronger colour" and show a legend.
- Every screen and panel has loading, empty and error states, an `ExplainPanel` and, where a topic has code, a `CodeExcerpt`.
- Teaching text is the product: plain words first, then the arithmetic with shapes, then what to try. It must be accurate — check every claim against the server code it describes. Excerpt names must exist in `server/modellab/source/excerpts.py`.
- Hovering must never change layout above or around the thing hovered (a past bug: a line that grew on hover moved a grid under the pointer and looped).
- Live events `run.step`, `run.eval` and progress events do not invalidate queries; a feature that wants them appends to its own cached data. Query keys start with the feature name.
- Prompts go to the server as token ids wherever ids are available.
- No remote assets (everything bundled locally). Visualisation libraries are welcome and preferred over hand-rolling: Observable Plot (`@observablehq/plot`) for charts, D3 modules for custom views, a WebGL library only where SVG/canvas cannot cope. Wrap a library in a small component under `web/src/components/` so screens share it; theme it from the CSS tokens (read computed styles; re-read on theme change) in both themes; lazy-load anything large; add it to `THIRD-PARTY.md` with its licence; keep a text alternative and keyboard access. Reuse the existing `LineChart`, `Heatmap`, `BarList`, `Histogram` where they already fit; do not rewrite them. Aim for rich, exploratory visuals: hover readouts, zoom and pan where the data is dense, linked highlighting between views of the same thing.
- Keyboard reachable, visible focus, sensible ARIA; charts and heatmaps have a text alternative; anything shown only on hover must also be reachable by keyboard and touch.
- Tests: Vitest + Testing Library, faking fetch at the boundary. `cd web && pnpm test && pnpm typecheck && pnpm build` clean before committing.
- Check your screens for real before reporting: start the app on spare ports with a temporary data folder (`PORT=<free> MODELLAB_DATA=<tmp>`; for the dev server use `scripts/dev.sh` only if 8321 and 5173 are free), drive it with the pre-installed Playwright Chromium (`require('playwright')`; do not install Playwright), look at screenshots in both themes, fix what looks wrong, and stop every server you started. Say in your report what you checked.
- Commit with explicit paths. Do not push.
