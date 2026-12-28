# Third-party software

The lab's own code is under the [MIT licence](LICENSE). It is built on the packages
below: the direct dependencies of the server, the web app and the end-to-end tests, at
the versions installed from the lock files when this list was made, with the licence
each declares in its own package metadata (`License-Expression` for Python packages,
`license` in `package.json` for JavaScript ones). Each of those packages brings
dependencies of its own, each under its own licence; the lock files
(`server/uv.lock`, `web/pnpm-lock.yaml`, `e2e/pnpm-lock.yaml`) list them all.

Nothing from these packages is copied into this repository; they are installed by
`uv` and `pnpm`.

The web build includes the bundled dependency notices at `assets/third-party-licences.txt`.
The optional coding laboratory uses CPU PyTorch and NumPy from its separate Linux
lock at `runtime/coding-laboratory/uv.lock`. Its debugger uses CPython’s standard
library. The image retains the installed packages’ own licence files.

## Ported from Outpost

The download manager (`server/modellab/downloads/`: its states, resumable transfers with
`Range` and `If-Range`, retries with backoff, checksum checks, speed limit, how many run
at once, history, speed samples and the queue's plan) and the tasks list
(`server/modellab/tasks.py`) follow Outpost's Downloads and tasks
(`apps/server/src/modules/downloads/` and `docs/downloads-and-tasks.md` in Outpost), the
same owner's project, also under the MIT licence. The design was ported to Python and
to the lab's files on disk. The lab's Downloads and tasks screens also adapt the plan,
controls, progress, history and detail views from Outpost's `apps/web/src/features/downloads/`.

## Server (`server/pyproject.toml`)

| Package | Version | Licence | Used for |
| --- | --- | --- | --- |
| [FastAPI](https://fastapi.tiangolo.com/) | 0.165.0 | MIT | The HTTP API |
| [Uvicorn](https://www.uvicorn.org/) | 0.55.0 | BSD-3-Clause | Serving it |
| [PyTorch](https://pytorch.org/) (`torch`) | 2.15.0 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | Tensors, autograd, basic layers, AdamW |
| [NumPy](https://numpy.org/) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Used by PyTorch for tensor conversion |
| [pypdf](https://github.com/py-pdf/pypdf) | 7.2.0 | BSD-3-Clause | Reading the text layer of PDF dataset sources |
| [python-multipart](https://github.com/Kludex/python-multipart) | 0.0.34 | Apache-2.0 | Reading uploads as they arrive |
| [PyArrow](https://arrow.apache.org/docs/python/) (`pyarrow`) | 26.0.1 | Apache-2.0 | Reading Hub datasets and writing, exporting and importing the lab’s Parquet passage records |
| [psutil](https://github.com/giampaolo/psutil) | 7.2.2 | BSD-3-Clause (its `License` field; it declares no `License-Expression`) | What the machine is doing while a run trains: processor, memory and threads |
| [pytest](https://pytest.org/) (development) | 9.2.0 | MIT | The server's tests |
| [pytest-xdist](https://pytest-xdist.readthedocs.io/) (development) | 3.8.0 | MIT | Running test modules on two workers |
| [filelock](https://py-filelock.readthedocs.io/) (development) | 4.3.2 | MIT | Giving timing tests exclusive use of the workers |
| [HTTPX](https://www.python-httpx.org/) | 0.29.0 | BSD-3-Clause | Cancellable requests to a selected local Outpost and the test client |
| [certifi](https://github.com/certifi/python-certifi) | 2026.11.20 | MPL-2.0 | The unmodified CA bundle used by HTTPX to verify HTTPS connections |
| [PyYAML](https://pyyaml.org/) (development) | 6.0.4 | MIT (its `License` field) | Checking the Docker Compose files |
| [Hatchling](https://hatch.pypa.io/) (build) | 1.33.0 | MIT | Building the `modellab` package |

## Optional checkpoint export experiment

The slow comparison uses [gguf 0.19.0](https://pypi.org/project/gguf/0.19.0/) (MIT) to write test files and [llama-cpp-python 0.3.38](https://pypi.org/project/llama-cpp-python/0.3.38/) (MIT) to evaluate them with its bundled llama.cpp (MIT). Both are installed separately for this test.

## Optional standard tools example

The separate [standard tools example](docs/standard-tools.md) pins its environment
in `examples/standard_tools/uv.lock`. It uses PyTorch 2.15.0 under the same licence
expression listed above, Hugging Face Tokenizers 0.22.2, Transformers 4.57.6 and
PEFT 0.18.1 under Apache-2.0, and pytest 9.2.0 under MIT for its tests. The resolved
packages include Accelerate 1.16.0 and safetensors 0.8.0, each under Apache-2.0.
Running the example creates local model files from text supplied by the reader.

## Optional ZIM reader

To read a ZIM collection, install zim-tools on the server machine and make its `zimdump` command available on the executable search path. The lab starts this command as a separate process. The upstream project supplies the GNU General Public License, version 3. Model lab distributes neither the executable nor libzim. The reader uses the program’s listing and article output. The upstream licence and command implementation were checked on 2026-11-29. [zim-tools licence](https://github.com/openzim/zim-tools/blob/78c9c1cbc5b28b95e21ba503387cd675641ac76a/LICENSE) · [zimdump source](https://github.com/openzim/zim-tools/blob/78c9c1cbc5b28b95e21ba503387cd675641ac76a/src/zimdump.cpp)

## Web app (`web/package.json`)

| Package | Version | Licence | Used for |
| --- | --- | --- | --- |
| react, react-dom | 19.3.1 | MIT | The user interface |
| react-router | 8.5.3 | MIT | Screens and addresses |
| codemirror, @codemirror/state, @codemirror/view | 6.0.2, 6.7.6, 6.44.2 | MIT | Editing Python and marking breakpoint lines in the coding laboratory |
| @codemirror/lang-python, @codemirror/language, @lezer/highlight | 6.2.1, 6.13.1, 1.2.5 | MIT | Reading Python syntax and colouring the editor text |
| @tanstack/react-query | 5.108.4 | MIT | Fetching and caching API data |
| d3-zoom, d3-selection | 3.0.1, 3.0.1 | ISC | Zooming and panning the Walkthrough's flow view (they bring d3-drag, d3-transition, d3-interpolate, d3-dispatch, d3-timer, d3-color, all ISC, and d3-ease, BSD-3-Clause) |
| d3-shape | 3.2.1 | ISC | The flow view's curved links (with d3-path, ISC) |
| d3-scale | 4.0.3 | ISC | Turning the flow view's real numbers into line widths (with d3-array, d3-format, d3-interpolate, d3-time, d3-time-format, all ISC) |
| [react-markdown](https://github.com/remarkjs/react-markdown) | 10.1.0 | MIT | Rendering the lab's reader documents as React elements |
| [remark-gfm](https://github.com/remarkjs/remark-gfm), [remark-parse](https://github.com/remarkjs/remark/tree/main/packages/remark-parse) | 4.0.1, 11.0.0 | MIT | Parsing GitHub-flavoured Markdown |
| [unified](https://github.com/unifiedjs/unified) | 11.0.5 | MIT | Reading the parsed structure for heading links and contents |
| [github-slugger](https://github.com/Flet/github-slugger) | 2.0.0 | ISC | Matching GitHub's heading anchors, including repeated headings |
| [Mermaid](https://github.com/mermaid-js/mermaid) | 12.4.0 | MIT | Drawing conceptual flowcharts from locally bundled guides |
| @types/mdast (development) | 4.0.4 | MIT | Types for the parsed Markdown |
| vite (development) | 8.4.0 | MIT | Development server and build |
| @vitejs/plugin-react (development) | 6.3.0 | MIT | React support for Vite |
| typescript (development) | 7.0.2 | Apache-2.0 | Type checking |
| vitest (development) | 5.1.2 | MIT | The web tests |
| jsdom (development) | 31.0.1 | MIT | A browser-like page for the tests |
| @testing-library/dom, @testing-library/react, @testing-library/user-event, @testing-library/jest-dom (development) | 10.4.2, 16.3.3, 14.6.13, 8.0.0 | MIT | Testing screens as a person uses them |
| @types/node, @types/react, @types/react-dom (development) | 22.20.7, 19.3.3, 19.3.0 | MIT | Type definitions |
| @types/d3-zoom, @types/d3-selection, @types/d3-shape, @types/d3-scale (development) | 3.0.9, 3.0.13, 3.2.0, 4.0.9 | MIT | Type definitions |

The Explore charts and guide flowcharts use locally bundled D3 modules.
The Guides and Learning path use the locally bundled Markdown renderer. Mermaid
loads when a reader opens a document with a flowchart and uses the lab's system font.
The flowchart code uses Dagre (`dagre-d3-es` 7.0.14, MIT), D3 (mostly ISC, with
`d3-ease` under BSD-3-Clause), `@ungap/structured-clone` 1.4.0 (ISC), Khroma
2.1.0 (MIT in its licence file) and DOMPurify 3.5.0 (used under its Apache-2.0
licence). The lab also uses ISC for `github-slugger` and retains the existing
ISC-licensed D3 modules. D3 also installs `internmap` and `delaunator` under
ISC and `robust-predicates` 3.0.3 under the Unlicense. The locked install
removes Mermaid's unused ELK layout engine (`elkjs`, EPL-2.0 or
GPL-3.0-or-later). The build includes flowcharts with Dagre and excludes the
other diagram definitions and their unused layout engines.

## End-to-end tests (`e2e/package.json`)

| Package | Version | Licence | Used for |
| --- | --- | --- | --- |
| @playwright/test | 1.63.0 | Apache-2.0 | Driving a real browser |
| @types/node | 22.20.7 | MIT | Type definitions |

## Ideas taken from elsewhere

The Walkthrough's flow view (`web/src/features/explore/FlowView.tsx`) takes its idea, the
whole forward pass drawn as one connected diagram from the tokens to the next-token
probabilities, from [Transformer Explainer](https://poloclub.github.io/transformer-explainer/)
by the Polo Club of Data Science at Georgia Tech
([repository](https://github.com/poloclub/transformer-explainer), MIT licence, Copyright (c)
2022 Polo Club of Data Science; licence read 2026-11-29). No code or assets of it are
copied; the lab's diagram is its own, drawn from the person's own model. The panel credits
it and links to it.

## Text

The built-in sample text, `server/modellab/datasets/sample.txt`, was written for this
repository and is under its MIT licence. Outpost's guides, which the README suggests as
training text, are not part of this repository; they stay under their own licence in
their own checkout.

The distillation lesson's recorded run holds text written by the local model `qwen3:1.7b`
as installed through Ollama (digest
`sha256:8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7`): the files under
`server/tests/fixtures/distil/` (`recorded_set/generation.jsonl` and `labels.jsonl`,
`generation_replies.json`, `teacher_replies.json`, `teacher_check_dev.json`,
`teacher_check_dev_attempts.json`, and `students/teacher_test.jsonl`,
`teacher_test_replies.jsonl.gz`, `final.json` and `development.json`), the files reduced
from them (`web/src/features/distil/distilFixture.json` and `distilRecorded.json`), and a
few of its lines quoted in documents and code comments. No weights are committed. This is
a record of what was read, not legal advice: the model's local licence file (blob
`sha256:d18a5cc71b84bc4af394a31116bd3932b42241de70c77d2b76d69a314ec8aa12`), read on
28 December 2026, is the Apache License 2.0 with the notice "Copyright 2024 Alibaba Cloud",
and says nothing about what the model writes. The model's published terms were not read.
The queries the model was asked were written for this repository.

The public texts a dataset can download (`PUBLIC_TEXTS` in
`server/modellab/datasets/sources.py`) are not part of this repository either: the lab
fetches one from its source only when a person asks for it, and shows its licence
beside it. Each address and licence was checked when the list was written
(2026-11-29):

| Text | Source | Licence |
| --- | --- | --- |
| Tiny Shakespeare | Andrej Karpathy's char-rnn repository | Shakespeare's plays are in the public domain; the repository is under the MIT licence |
| Pride and Prejudice, Frankenstein | Standard Ebooks | Public domain in the USA; the editions are dedicated to the public domain (CC0 1.0) |
| TinyStories (validation part) | roneneldan/TinyStories on Hugging Face | CDLA-Sharing-1.0 |
| Names | Andrej Karpathy's makemore repository | MIT licence; the names are from the US Social Security Administration |

Datasets taken from the Hugging Face Hub (`server/modellab/datasets/hub.py`) are not part
of this repository either. The lab fetches one only when a person asks for it, shows the
licence its card states (or says that it states none) before fetching, and stores that
licence, the Hub id and the revision with the dataset it makes. Each dataset stays under
its own licence; the person choosing it is the one who decides whether it fits their use.
