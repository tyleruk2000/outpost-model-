# Task 25 — Map, Settings, stack guide and Resources

Status: implemented, UNREVIEWED.

The Map presents the six stack layers in an original selectable SVG. Each selection has a description, examples of open tools, the lab's choices and a working local destination. Availability distinguishes the four layers a learner can see now from the two that depend on future labs. The backend layer links to the actual architecture guide bundled as a local asset. The matching written guide is in `docs/the-stack.md`.

Settings reads and saves the existing chat API switch, displays the address at the page's port, lists the model IDs offered by the service and sends one completion when someone presses Try it. Vite proxies the same-origin `/v1` path in development. The Outpost instructions follow the actual server-address, model and Write answers controls. A live Outpost-to-Model-Lab connection was not exercised.

Resources and `docs/resources.md` cover the seven named tools. Two further references cover hardware and profiling. Each entry has a topic, a description based on the linked source, a reason to visit and a check date. SeeElsewhere links appear in the requested panels. Links open in a new tab with noreferrer. Reading the bundled pages makes no request for an external resource. The entries and checked URLs are in `docs/resources.md`. The check date was 2026-11-29. TensorBloom's author repository identified tensorbloom.org as the product's site.

## Checks

- Initial tests failed on the missing page modules, navigation, and resource entries. The focused Map and shell suites passed (32 tests). The initial eight focused Settings cases passed. A development proxy check reached the model list through the page port with the original loopback Host.
- Chromium at 390 × 844 in both themes: selected each layer by keyboard, followed Explore, Walkthrough, Chat and Settings links, and read the actual architecture file in the browser. The real API toggle, empty model list, two saved models, a single completion with the selected model and the switch-off 403 were checked with temporary lab data. An external network guard stayed in place while checking the resource links in the app.

A browser check caught the Settings switch losing focus while saving. After the fix, both the switch and Try it kept keyboard focus across a request and repeated activation sent no duplicate. All nine Settings tests and 122 focused resource and panel tests passed. The integrated browser recheck checked the source links from both Train tabs, Compare runs, Timeline, Hardware, Attention and Walkthrough without opening outside sites. Chromium and both temporary app processes were closed.

## Full gates

- `cd server && uv run pytest`: 1,287 passed, 15 slow tests deselected in 279.62 seconds. This was over the 240-second budget during concurrent web and browser work.
- `cd web && pnpm test && pnpm typecheck && pnpm build`: 707 passed in 64 files in 96.04 seconds, type check and build passed. A preceding run during development caught six failing resource expectations and the saving-switch focus case.
- `pnpm --dir e2e exec playwright test --trace off`: 3 passed in 26.7 seconds.
- All external resources were checked against their documentation, not by running external training jobs. No open design questions.
