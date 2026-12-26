# Contributing

This repository is a teaching resource as much as an app: people read its model code to
learn how language models work. So a change is judged on whether it keeps the code and
the explanations clear and correct, as well as on whether it works. Read the
[architecture guide](docs/architecture.md) first.

## Set-up

You need Python 3.13 through [uv](https://docs.astral.sh/uv/), Node.js and
[pnpm](https://pnpm.io/). On a Mac: `brew install uv node pnpm`. The lab is tested with
Node.js 24, the version the checks on GitHub (`.github/workflows/gates.yml`) and the
container build use, with pnpm 9.15.9; nothing checks for a minimum Node.js version.

```bash
(cd server && uv sync)              # the server's virtual environment, with PyTorch
(cd web && pnpm install)            # the web app's packages
scripts/dev.sh                      # server on :8321, web app with hot reload on :5173
```

Open <http://127.0.0.1:5173>. The dev server forwards `/api` to the Python server.
`scripts/dev.sh` needs ports 8321 and 5173 free: both are fixed in `web/vite.config.ts`
(the proxy's target and the dev server's own port), so do not set `PORT` with it. Your
data goes in `data/` (git-ignored); set `MODELLAB_DATA` to keep it somewhere else, and
`MODELLAB_THREADS` to choose how many CPU threads PyTorch uses (half the CPUs by
default). `scripts/start.sh` instead builds the web app and serves everything from the
Python server on <http://127.0.0.1:8321>; with it, `PORT` serves on another port.

## The three test suites

| Suite | Run all | Run one |
| --- | --- | --- |
| Server: pytest, CPU only, no network, a real app on a temporary data folder | `cd server && uv run pytest` | `uv run pytest tests/test_gpt.py::test_causal_mask_holds` |
| Web: Vitest and Testing Library | `cd web && pnpm test` and `pnpm typecheck` | `pnpm exec vitest run src/features/train/form.test.ts` |
| End to end: Playwright on the built app, every request off the machine blocked | `pnpm --dir e2e exec playwright test --trace off` | `pnpm --dir e2e exec playwright test --trace off -g "a reload"` |

The server suite runs one pytest worker per two CPUs (at least two), one module at a
time per worker. Tests marked `serial` have every worker’s test time to themselves
while they measure CPU performance or available memory. Use `uv run pytest -n 0` for
a single process, including when debugging one test. Tests marked `slow` train real models for minutes and are left out unless
you ask for them with `uv run pytest -m slow`. One test makes a real local Ollama
generate (the thinking lesson's `qwen3:0.6b` check in `server/tests/test_thinking_runs.py`);
it is skipped, contacting nothing, unless you set `MODELLAB_TEST_REAL_OLLAMA=1`. With the
variable set it asks the Ollama at `http://127.0.0.1:11434` whether `qwen3:0.6b` is
installed, skips with the reason if not, and otherwise asks one question with thinking on and off:
`MODELLAB_TEST_REAL_OLLAMA=1 uv run pytest tests/test_thinking_runs.py -k real -n 0`.
Other tests that need something only some machines have skip with the reason
(`server/tests/prerequisites.py`). GitHub runs the server suite under Python 3.13; if
your own `server/.venv` has a newer Python, `scripts/server-tests-py313.sh` (optional,
arguments go to pytest) runs it under an installed 3.13 in an environment of its own
outside the repository (`~/.cache/modellab/server-py313`), from `server/uv.lock` as it
is, offline. It downloads no interpreter, and the 3.13 packages only when run once
with `--install`. pytest itself sets no time limit; on
GitHub the server job stops after 60 minutes, the web job after 30 and the end-to-end
job after 90.

Measured on the owner's Mac (12 CPUs, so six workers) on 5 December 2026: the server
suite passed 5,074 tests and skipped 21 in 3 minutes 48 seconds and 4 minutes 18 seconds
in two runs; the web suite has about 1,800 tests in about 150 files; the end-to-end suite has 108 tests, of which 98 passed and 10 were skipped
without their optional prerequisites, in about 7 minutes. On GitHub's Linux runner the
server suite took about 14 minutes on the same day, before the worker change; a
four-CPU runner still gets two workers.

The end-to-end suite builds the web app,
starts the server on a spare port with a temporary data folder, and trains Tiny models
for real; it needs `cd e2e && pnpm install` and Playwright's Chromium
(`pnpm --dir e2e exec playwright install chromium`) the first time.
Specs share two helpers: `e2e/helpers/layout.ts` has `noPageOverflow(page, width)`, the
one check for no page scroll (the viewport is that wide, and neither the body nor the
document element scrolls wider, polled), and `e2e/helpers/records.ts` makes datasets,
tokenisers and runs through the API and waits for them.

Server tests use the `lab` fixture in `server/tests/conftest.py`, which gives a real app
on a temporary data folder; models in tests are tiny so the suite stays fast on a CPU.
`server/tests/test_docs.py` checks these docs: links and screenshots resolve, the
glossary covers the app's terms, the concept guides name real excerpts, and the
teaching code has its docstrings and no black boxes.
`server/tests/test_evidence_size.py` fails when a file in `docs/superpowers` is over
1 MB, apart from the three recorded there that reports and tests already name. Store
new multi-megabyte raw evidence compressed (`.json.gz`), or keep it outside Git and give
its SHA-256 in the report; never rewrite or move evidence a report, lock or test names.
The repository's `.ignore` makes ripgrep skip the largest raw JSON evidence; use
`rg --no-ignore` or `git grep` to search it too.

Before proposing a change, run all three, plus `cd web && pnpm build`.

For changes to the optional standard-tools examples, run their separate
suite as well. Install and run from the repository root:

```sh
(cd examples/standard_tools && uv sync --locked --python 3.13)
(cd examples/standard_tools && uv run --locked --offline pytest -q)
```

The first install can download Python packages. Keep this environment separate
from the server. The tests exercise from-scratch training and adaptation with
local files in fresh processes. [Standard-tools guide](docs/standard-tools.md)

## No black boxes

The model (`server/modellab/model`), the tokenisers (`tokenisers`) and the training
loop and sampler (`training`, `model/sampling.py`) are written out so a reader can see
every step. PyTorch may supply tensors, autograd, `nn.Linear`, `nn.Embedding`,
`nn.LayerNorm`, `nn.Dropout`, `nn.Identity`, `F.cross_entropy`, `F.gelu`, `F.softmax` and
`torch.optim.AdamW`. Not allowed: `nn.Transformer*`, `nn.MultiheadAttention`,
`F.scaled_dot_product_attention`, any `Trainer`, any ready-made tokeniser
(`tokenizers`, `tiktoken`, `sentencepiece`) and `transformers`. A test enforces this.

Readability beats speed everywhere in this code. A faster version that a learner cannot
follow is not an improvement here.

The independent [standard-tools project](examples/standard_tools/README.md)
uses standard model and tokeniser libraries as its teaching subject. The
hand-written server keeps its existing dependency and teaching boundaries.

## The comment standard for teaching code

In `model/`, `tokenisers/` and `training/`:

- **Every public function and class has a docstring** saying what it does and returns
  (a test checks this).
- **Tensor shapes at every step**, as a trailing comment in the letters `gpt.py` defines:
  `B` batch, `T` sequence length, `C` width, `H` heads, `D` head size, `V` vocabulary.

  ```python
  q = q.view(B, T, H, D).transpose(1, 2)  # (B, H, T, D)
  ```

- **Comments say why**, not only what: why divide by `√D`, why the mask is minus
  infinity, why weight decay skips biases. Assume the reader knows Python, not machine
  learning.
- Plain words and British spelling in comments and user-facing text ("tokeniser",
  "optimiser", "colour"), sentence case in headings and labels.

## Source excerpts

Learner documents under `docs/` and the project's reader documents appear in
**Guides** from bundled Markdown. Add new learner documents to the catalogue
and include links back to the screen and the actual code. Use simple Mermaid
flowcharts with a text description and leave measured results tied to a
saved run or a recorded experiment. Add any new teaching term to the glossary.
Guides link the first use of each glossary term, except the everyday words
key, kind, sample and id: those link only in the guides listed for them in
`SENSE_GUIDES` in `web/src/content/guideGlossary.ts`. Add a new guide
there if its first use of one of them is in the glossary's sense.

Each screen shows the code that does what it explains. The code is marked in place:

```python
# [excerpt: attention]
class CausalSelfAttention(nn.Module):
    ...
# [/excerpt]
```

`# [/excerpt]` closes the region opened most recently; `# [/excerpt: name]` closes one
by name, so two regions can overlap. Every name needs a title in `TITLES` in
`server/modellab/source/excerpts.py`, and every name in `TITLES` must have a region; the
server checks both when it starts. The web app's `ExcerptName` type
(`web/src/api/types/sources.ts`) lists the same names. A line inside a region may end with a step
marker, `# (B, T, C) [step: add_emb]`, naming the Walkthrough step that line performs
(several ids are separated by commas); the excerpt served to the app leaves the marker
out, and a test checks that every step of the trace has exactly one marked line. When
you move code, move its markers with it; when you add a teaching region, add its title
and type entry, and refer to it from `web/src/content/explain.ts` or a concept guide's
"Read it" section.

## Web screens

- **Tokens only.** Colours, type sizes, spacing and radii come from the custom
  properties in `web/src/app/tokens.css`, never literal values, so both themes are
  defined once. Colour is for data and status; the interface itself is neutral.
- **Every screen has loading, empty and error states** (`Loading`, `Empty`, `ErrorState`
  in `components/StateViews.tsx`) and a test for each.
- **Every screen explains itself.** An `ExplainPanel` shows a topic from
  `web/src/content/explain.ts`: a title, then a body that says in plain words what the
  person is looking at, goes down to the arithmetic with shapes, and says what to try.
  A topic names the excerpt that does it, shown by `CodeExcerpt`. Check every claim
  against the server code it describes.
- **Every visual teaches its meaning.** This applies across the application, including
  datasets, tokenisers, training, runs, chat, RAG, embeddings, the microscope and the
  coding laboratory. A guided task, a glossary definition or a labelled chart alone
  is not enough. Beside each visual, explain what object it represents, where its
  actual data came from, why this operation is useful and what happens next. Explain
  rows, columns, axes, units, colours, lines and individual marks in terms of the
  selected example. Say what is worth noticing and what the evidence cannot establish.
  A negative weight is not a bad weight; a cluster is not proof of understanding.
  Show missing, sampled, projected, reconstructed and historical data honestly.
- **Connect explanations to the selected values.** Selecting a token, cell, point,
  edge or bar should connect its plain-English role to its source, actual operands,
  calculation, output and next consumer where those are available. Explain whether
  it is saved data, a learned weight or a temporary calculation, and what changes in
  preparation, training or inference. Keep the short explanation beside the visual;
  expand worked calculations, numerical tables and developer details in place.
  Do not replace the beginner explanation with source code or an extra Next button.
- **Review understanding as well as rendering.** For each changed visual, verify that
  a first-time reader can answer: what am I seeing, what does this selected value
  represent, how was it produced, why is it needed, and what should I notice? Use a
  real example and check its values against the underlying operation. Preserve
  selected evidence when moving between learning, exploration and inspection.
- Charts are plain SVG components with a text alternative; no chart library, and no
  asset of any kind from outside the machine.
- Keyboard reachable, visible focus, sensible ARIA labels.
- Query keys start with the feature's name, so live events can refresh them.

## Proposing a change

1. Open an issue first for anything bigger than a fix, saying what a learner would gain.
2. Keep the change small and focused, with tests: a failing test first for a bug.
3. Run the three suites and `pnpm build`; update the teaching text, the concept guides
   and the glossary if what they describe has changed (`test_docs.py` catches some of
   this, not all).
4. Open a pull request saying what changed and why, and how you checked it, with a
   screenshot of any screen you changed, in both themes.

To add a new kind of model, see [adding a model kind](docs/adding-a-model-kind.md).
