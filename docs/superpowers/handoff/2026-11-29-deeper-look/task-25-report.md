# Task 25 — Map, Settings, stack guide and Resources

Status: reviewed by Codex, second pass.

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

## Second-pass review fixes, 29 November 2026

Settings keeps the message and the request together when a model changes or the list refreshes. The POST takes the model ID and text at submission. One request may be pending. The form identifies the waiting or failed request by that ID and heads a successful reply with the model returned by the API. Editing the draft during generation preserves the new text and shows which message produced the reply. Refresh stays in the tab order while waiting. A failed refresh leaves the last list, draft and reply on screen. An empty list hides the composer until a model is available again.

The Map and written guide label all working destinations **Here now**. Separate text describes passage encoding in the future embedding lab and passage-vector storage and lookup in the retrieval lab. Today's links open token vectors in Explore and training data in Datasets.

### Interfaces and teaching checks

- Settings reads and writes the saved `openai_api` boolean at `/api/settings`. The switch defaults to off. The displayed base address is `http://127.0.0.1:<page port>/v1`. The development server proxies both API prefixes locally.
- `GET /v1/models` filters on the kind's generation ability and the run's saved steps. Each ID is `lab-<run id>`. A completion uses the greatest available step in the union of checkpoints and snapshots. The Map and guide describe opening a saved model in Explore and offer a run with a checkpoint as a Chat example. Both links also work before the Task 26 picker changes.
- Settings sends one user message with `stream: false` and `max_tokens: 32`. The API and Chat share `prepare_chat` and `reply_steps`. The API puts system and developer lines first, formats the conversation as `You:` and `Model:` lines, and ends the prompt with `Model:`. Generation reads the last `block_size` tokens and stops on a newline or the output limit. Outpost passages and instructions at the start can therefore fall out of a small model's window.
- Read Outpost’s `docs/ai.md`, setup guide, `answers-section.tsx`, `answers-options.tsx`, `TextSetting`, and server answer provider. Enter leaves a text field and saves its trimmed value. Choosing an option saves the model immediately. The address and model are saved under `answers.endpoint` and `answers.model`. The Write answers switch appears after a model name is saved. Outpost’s server makes the model-list and completion requests, so the loopback address is relative to that server. The lab supports text continuations and refuses tool calls. This was a read-only check of Outpost's implementation.

### Resource verification

Opened all nine dated URLs from the catalogue through the environment’s documentation proxy on 2026-11-29. Every final page returned HTTP 200. The nine entries are the only public links in this task’s user-facing pages and guides. These checks read the named pages without running the outside services.

| Resource | Evidence read at the published URL |
| --- | --- |
| TensorFlow Playground | The classification controls expose the learning rate and training and test losses. The explanation describes the predicted classes in the background behind the points. |
| Transformer Explainer | The GPT-2 small explanation covers token embeddings, multi-head attention and output probabilities. |
| TensorBloom | The address redirected to `www.tensorbloom.org`. The page links the nanoGPT browser template, describes shape updates and directs training to the desktop app with per-layer gradients. |
| Weights & Biases | Redirected to `docs.coreweave.com/products/wandb/track`. The example records a learning rate and logs loss in an epoch loop. The dashboard compares runs. |
| TensorBoard | The overview describes visualising loss and how weight histograms change over time. |
| trackio | The example logs simulated metrics for three runs and prints instructions for launching the dashboard. The catalogue and guide now describe those two steps. The quickstart documents local storage by default. |
| LLaMA-Factory | The README has the linked LLaMA Board GUI heading and the command `llamafactory-cli webui`. |
| Weights & Biases system metrics | Redirected to `docs.coreweave.com/products/wandb/ref/python/experiments/system-metrics`. The System section lists CPU use, GPU memory and disk I/O, with units in the reference. |
| TensorBoard Profiler | The overview’s step-time breakdown lists input reads and on-device computation among its categories. |

### Tests and browser checks

- The first focused run reproduced four failures across Map and Settings. The regressions cover working links under the current-capability label, unsent and pending messages across model changes, attribution of the completed reply, duplicate activation and a failed refresh retaining its control and draft. The guide test now reads the local file directly, as the Resources test does. This avoids a Vite refusal to import the guide through its development server. Two lazy-page assertions timed out during a simultaneous web run. The final serial run of Settings, Map, Resources and the shell passed all 37 tests in 9.15 seconds.
- Trained two temporary GPT runs for six steps. For each run, a seeded real `POST /v1/chat/completions` matched `/api/chat` with the checkpoint at step 6 explicitly selected. In the temporary fixtures, kept snapshots 2 and 4 and moved the later checkpoint aside. One retained a checkpoint at step 3. The other had only snapshots. Both IDs appeared in `/v1/models`, and both completions matched the explicit step-4 Chat result. Switching off returned 403 with `api_switched_off`.
- Playwright drove system Chromium at 390 × 844 in light and dark themes, starting keyboard navigation at `main[tabindex="-1"]`. The Browser plugin was unavailable. The isolated production build and local FastAPI server used those temporary models. Switched on, refreshed twice during a held list response, typed a draft, changed the model, sent once, changed the model again and edited the draft during the held completion. Repeated activation sent one POST in total. Both the saved draft and the reply labelled with the first model and original message remained visible. Refresh, the switch and Try it kept focus when their requests completed.
- Also exercised a deliberately empty reply, empty list, list failure and completion failure using intercepted responses. Refresh after the failure kept its focus and the draft. Restoring the model list after the empty result restored the draft. Both themes showed every Map destination reachable by keyboard, including the architecture document, and all nine Resources links. No horizontal document overflow or unexpected browser errors were observed. The browser’s network guard recorded no external requests.
- In the integrated build, reached the first link in each See elsewhere panel from the main keyboard entry and inspected every link’s address, new-tab target and noreferrer attribute. The panels were ordinary Train, Experiments, Attention, Walkthrough, Compare runs, Timeline and Hardware, in both themes. Chat and Explore opened the snapshot-only run at step 4 with the concurrent Task 26 picker changes.
- The external checks read documentation through the environment proxy. Off-machine service execution, a live Outpost Chat connection and physical phone input were untested.

The second-pass reviewer checked each fix against the findings and found all addressed. The isolated full commit gate passed 1,323 server tests in 203.75 seconds (210.402 seconds wall), 731 web tests in 66 files in 145.81 seconds, type checking, the production build and all 3 end-to-end tests in 31.3 seconds. No chunk-size warning. Outpost, remote training and hardware backends were not verified against the live service.
