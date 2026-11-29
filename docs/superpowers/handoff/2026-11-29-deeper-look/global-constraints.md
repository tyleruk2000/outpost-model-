## Global Constraints

- Everything in the model lab plan's Global Constraints still binds: no black boxes in `server/modellab/{model,tokenisers,training}`; comments explain why, shapes at each step, docstrings on public functions; loopback only for incoming connections (Host and Origin checks stay); state is files under the data directory; errors are `LabError(code, message, hint)`; British spelling, sentence case; every web screen has loading, empty and error states, an `ExplainPanel` and (where code exists) a `CodeExcerpt`; styling from tokens only; tests on CPU with no network.
- The lab may connect out only as the direct result of something the person presses, saying what it fetches or sends and where; never on its own. Tests never use the network: outbound fetching is tested against a local HTTP fixture. The end-to-end suite still fails on any request the journey did not ask for.
- **Visualisation libraries are welcome** (owner's instruction, 2026-11-28: use libraries to save effort, and make the visualisations rich). Default choices so the app stays consistent: Observable Plot for charts, D3 modules (`d3-scale`, `d3-shape`, `d3-zoom`, `d3-hierarchy` …) for custom views, and a WebGL library only where the data is too large for SVG or canvas. Any library must be bundled locally (no CDN), permissively licensed and listed in `THIRD-PARTY.md`, loaded lazily where it is large, themed from the design tokens in both themes, and still give a text alternative and keyboard access. Existing hand-made components (`LineChart`, `Heatmap`, `BarList`, `Histogram`) are kept and reused where they already do the job; they are not rewritten for its own sake. The no-black-boxes rule is about the model, tokeniser and training code, not about charts.
- Every value shown is computed from the person's checkpoint and prompt. No illustrative data anywhere.
- `model/gpt.py` and `training/loop.py` must stay as readable as they are. A switch is one plain `if` with a comment on what is left out and why anyone would. If a feature cannot be added plainly it goes in a new file that calls the model's own modules.
- Inspection and all new checkpoint work run on the CPU adapter. No request may take more than about 3 seconds on a Medium model on a laptop CPU; longer work is a background task with progress events.
- New Explore abilities go through the adapter as optional abilities a kind lists (`surprise`, `components`, `neurons`, `timeline`); the Walkthrough and One step are for the hand-written GPT only (`walkthrough`, `one_step`). A panel a model cannot offer is absent with a line saying why.
- Old runs and checkpoints (made before this plan) keep working everywhere they did; a new view that needs something an old checkpoint lacks says what is missing.
- Prompts are sent as token ids wherever ids are available (as Explore does now).
- Full server suite stays under three minutes; anything slower is marked `slow` and excluded by default.
- Commit after each task on branch `claude/friendly-edison-ja2seg`. Commands: `cd server && uv run pytest`; `cd web && pnpm test && pnpm typecheck && pnpm build`; `pnpm --dir e2e exec playwright test --trace off`.



## Server suite time (controller ruling, 2026-11-29)
The default server suite may take up to 240 seconds (it holds about 1,100 tests now). Keep new tests fast; report the suite time.
