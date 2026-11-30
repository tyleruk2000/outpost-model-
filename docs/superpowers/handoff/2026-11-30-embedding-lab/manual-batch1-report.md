# Playground reproduction Batch 1

Ready for scoped independent review. The nine owned files were clean when work began. The scoped patch, paths and SHA-256 hashes are frozen at `/private/tmp/modellab-playground-manual-batch1.patch`, `/private/tmp/modellab-playground-manual-batch1-paths.txt` and `/private/tmp/modellab-playground-manual-batch1-hashes.json`. Final workspace HEAD observed as `8cd5912`. This change has no commit and left the controller's shared paths alone.

## Product behaviour

The shared disclosure stays lazy and keeps its established button and request contract. Opening a generated listing exposes **Run this yourself** and the sequence **In Terminal**, **In your editor** and **Back in the same Terminal**, followed by output comparison and local file recovery. The two Terminal blocks use the selected trusted template's filename and expand path variables inside quotes. **Copy Python** copies only the returned Python bytes. The shell text is separate and selectable. One step explains its in-memory update. Loss and One step explain their dataset inputs and local encoded cache. The existing error hint, loading, empty and retry behaviour remain in the shared panel.

Code excerpts and Guide Source gained their requested reading labels. Existing source selection, line focus, syntax, filename display and allowlist code was preserved. The server modification is restricted to the comment and its explanatory docstring, without a wire type or API change.

## Focused checks

- Web red: 7 expected failures and 12 passes. The former listing lacked the saved-file heading, clear copy label, cache text and source cues.
- Web green: 19 tests in the 3 specified component/guide suites. Type checking and an isolated production Vite build passed. The viewport-width stylesheet was also included in the final browser build.
- Server red: 1 expected preamble assertion failure and 151 passes. Green: 152 tests, including saving a real snippet unchanged to a fresh file and invoking it as `sys.executable path/to/tokens.py` from `server/` after closing `running_lab`. The disposable test copy included a real checkpoint, matching tokeniser and dataset. The saved-file regression compares the full printed mapping exactly with the existing inspect oracle.
- The offline installed-runtime setup was `PYTHONPATH="$PWD" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1 uv run --offline --no-sync pytest tests/test_snippets.py -q` from `server/`. Existing editable-install import behaviour needs that explicit path in this workspace.
- Final scoped `git diff --check` passed. Whole-repository gates and independent review are owned by the controller.

## Real built-app probe

Browser plugin unavailable, so used the repository's installed Playwright Chromium. Served the isolated production build on an ephemeral IPv4 loopback listener with network mode disabled and a freshly authored disposable text store. The probe checked the system-reported directory before training, fit a real character tokeniser and trained a CPU practice run with real saved steps 0, 12 and 24. It opened Explore at step 24 and ran the prompt `Water`.

All four combinations of 1440 × 900 and 390 × 844 in light and dark passed. Tab reached the labelled disclosure, Enter opened it, focus stayed on the opener and the sequence of headings and actual listing appeared. Exactly zero snippet requests while closed, one real POST on Enter, and zero new requests on closing. Tab reached **Copy Python**, Enter copied bytes identical to the API and highlighted listing, and no browser errors, warning logs, error overlay or requests outside the private loopback app were observed. Both body and page width equalled the viewport, and Terminal blocks wrapped without overflow on the phone. The Explore page scrolls vertically before and after expansion, in line with other source disclosures.

The browser close was followed by stopping the private server and checking that the base URL no longer answered. The same browser's observed setup and run commands were then passed unchanged to a new zsh session. A disposable checkout path held matching project/lock files and used the installed runtime with the workspace source explicitly on `PYTHONPATH`. This reproduced the path edge case without trying a network install during first-time setup.

```sh
IFS= read -r modellab_checkout
cd "$modellab_checkout/server"
modellab_practice="$(mktemp -d "${TMPDIR:-/tmp}/modellab-reproduce.XXXXXX")" &&
  printf '%s\n' "$modellab_practice/tokens.py"
uv run --offline --no-sync python "$modellab_practice/tokens.py"
```

The probe saved the exact API bytes at the printed path between the two blocks. Checkout, embedded lab data and temporary directory paths each included spaces and an apostrophe. Actual stdout after path printing was:

```text
ids: [15, 16, 29, 19, 27]
tokens: (5, 64)
chosen: (4, 27, 'r')
```

Every field matched the same selected Explore input and inspect response. No live server or owner data was used. The optional staged summary and separate copy buttons for shell commands were left out. The detailed expansion has labelled stages and a distinct Python copy button.

## Evidence

- Focused logs use `/private/tmp/modellab-playground-manual-batch1-*-{red,green}.log`. The build, type checking and browser logs share that filename prefix.
- Browser evidence directory `/private/tmp/modellab-batch1-browser.yF0eU3`. The two `readme-*.png` shots crop to the actual workflow and leave out the site header and sidebar. The raw full-viewport images are for private review.
- Probe source `/private/tmp/modellab-playground-manual-batch1-browser.cjs`.

## Correction 1 for independent re-review

The visual summary now uses the existing illustrated LearningFlow immediately below **Run this yourself**. It introduces Terminal setup, the plain-text editor and the return to Terminal for output, with the full instructions below. The diagram reads left to right on desktop and top to bottom on the phone. This supersedes the initial implementation's omission of the stage summary.

The recovery wording now names the saved training and validation split files for Loss and the saved training split file for One step. The existing code checks the saved splits before reusing matching encoded token IDs and can rebuild token files in the configured token storage location. The One step instructions require restoring an archived run even if the archive is connected. Supported inspection instructions point to reconnecting the archive. This matches the applicable route and runtime storage checks.

- Red: three expected failures in `ReproduceThis.test.tsx` for the missing figure and two specific split messages. Green: 19 tests across all three component/guide files. Amended type checking and the isolated production build passed.
- Browser: both themes at 1440 × 900 and 390 × 844, still zero snippet requests when closed, one when opened by Tab and Enter and no additional one when closed. Browser checks covered keyboard focus, exact clipboard contents, exact displayed commands, ordered accessible list content, same-row stage positions on desktop and same-column positions on the phone, no horizontal overflow and no app errors or external requests. The browser used a new temporary loopback server and a separate authored training run, then confirmed the private server stopped.
- The displayed and generated commands and server files are byte-identical to the prior reviewed version. The final browser probe again asserted the exact displayed strings. The earlier literal CLI test and the independent review cover running them after that server stopped.
- The three-file incremental patch is `/private/tmp/modellab-playground-manual-batch1-correction.patch`. It applies to the original frozen version, reconstructed and hash-verified before generating the patch. The complete revised nine-file patch and hashes are `/private/tmp/modellab-playground-manual-batch1-corrected.patch` and `/private/tmp/modellab-playground-manual-batch1-corrected-hashes.json`, with the original nine-path manifest. The correction touches only `ReproduceBody.tsx`, `ReproduceThis.css` and `ReproduceThis.test.tsx`. Scoped diff checking passed.
- Correction logs and script use the `/private/tmp/modellab-playground-manual-batch1-correction-` prefix. Updated private captures are under `/private/tmp/modellab-batch1-correction-browser.WcTivI`. The cropped `readme-light.png` and `readme-dark.png` show the new visual and both Terminal blocks without the app header and sidebar. The two phone setup screenshots show the stacked visual.
