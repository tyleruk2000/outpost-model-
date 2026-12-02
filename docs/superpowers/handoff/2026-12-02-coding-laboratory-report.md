# Coding laboratory handoff

The editable example, CodeMirror screen, isolated CPU image, loopback runner and real debugger are implemented. The main app route is `/coding-laboratory`. Its editor supports viewing, changing, opening and downloading the single Python file. Execution requires the separate authenticated helper started by `scripts/coding-lab.sh`. Prepare its optional image explicitly with `scripts/prepare-coding-lab.sh`.

The helper serves the same editor from its own random loopback port. The printed key is separate from the URL, stays in page memory, and is required with a matching Host and Origin for every control request. The helper marks its own HTML response. Serving the standalone HTML from an ordinary web server leaves execution disabled. No route on the ordinary teaching server executes Python. Runtime checks the Docker endpoint is a local Unix socket and passes the resolved socket explicitly to the CLI. The container receives no engine socket, credentials, host mount or external network.

Each run gets a fresh, fixed CPU image. Source and commands pass through stdin; debugger events and console text come back over stdout. CPython's pdb owns breakpoints and stepping. The inspector previews current-frame scalars and tensors with shape, dtype and the first 16 cells. The raw peer is untrusted and the helper validates bounded, typed messages before passing values to the browser. Reaping, a host deadline, a second deadline in the image, memory/CPU/PID caps and a session output limit bound each run. The model exposes its actual causal attention, loss, gradient and plain gradient-descent update, with seed and learning rate editable.

The repository licence remains MIT. CodeMirror and its parser dependencies keep their original licences. The Vite build emits bundled dependency notices at `assets/third-party-licences.txt`. The CPU image installs upstream packages under their own licences from a Linux-only lock. The manual contains tested transfer, setup, debugging and larger-width experiments.

## Verification

- `cd server && MODELLAB_TEST_CODING_CONTAINER=1 .venv/bin/python -m pytest -n0 -q tests/test_coding_laboratory.py` — seven passed. The real container test used two edited model runs, real pauses, a step and compared exact weight-change cells at learning rates 0.2 and 0.0. Additional real containers tested stop, timeout, output limit and readmission. The ordinary suite skips the two Docker-required tests unless explicitly enabled.
- Focused Vitest — two tests passed, covering the ordinary app's lack of execution requests and typed key, edited source, selected breakpoint, response and output presentation. A production `pnpm build` passed including TypeScript and emitted both HTML entries.
- `node e2e/coding-laboratory.mjs` — the actual Chromium editor and isolated CPU runner passed at 1440 and 390 pixels in both light and dark. Typed a source edit using the real CodeMirror input, set a keyboard breakpoint, continued, stepped and compared all 16 displayed weight-change cells with zero. The finished output recorded zero largest change. Checked page errors and horizontal overflow. The local Browser plugin was unavailable; the repository's installed Playwright supplied Chromium.
- Screenshots at `docs/screenshots/coding-lab-{1440,390}-{light,dark}.png` come from these interactive sessions.
- To reproduce the screenshots, run `MODELLAB_CODING_SCREENSHOTS=1 node e2e/coding-laboratory.mjs` after preparing the Docker image and building the web app.

## Review and integration

Built and tested on macOS with Docker Desktop, an arm64 Linux CPU image, CPython, and Chromium. The x86-64 lock targets Linux too; that image was not executed on x86-64 here. No owner data or live home service was used. Independent review, shared guide/glossary/README registration, branch-wide repository gates and deployment belong to the coordinating agent. No independent security audit has been completed.

## Independent review and corrections

The [coding review](2026-12-02-coding-review.md) records the isolation, cleanup, file-opening and numeric-display findings and their regression tests. After those corrections the Docker-enabled suite passed 12 tests, the coding web suite passed three and web type checking passed.
