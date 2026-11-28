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

## Server (`server/pyproject.toml`)

| Package | Version | Licence | Used for |
| --- | --- | --- | --- |
| [FastAPI](https://fastapi.tiangolo.com/) | 0.165.0 | MIT | The HTTP API |
| [Uvicorn](https://www.uvicorn.org/) | 0.55.0 | BSD-3-Clause | Serving it |
| [PyTorch](https://pytorch.org/) (`torch`) | 2.15.0 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib | Tensors, autograd, basic layers, AdamW |
| [NumPy](https://numpy.org/) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Used by PyTorch for tensor conversion |
| [pytest](https://pytest.org/) (development) | 9.2.0 | MIT | The server's tests |
| [HTTPX](https://www.python-httpx.org/) (development) | 0.29.0 | BSD-3-Clause | The test client |
| [Hatchling](https://hatch.pypa.io/) (build) | 1.33.0 | MIT | Building the `modellab` package |

## Web app (`web/package.json`)

| Package | Version | Licence | Used for |
| --- | --- | --- | --- |
| react, react-dom | 19.3.1 | MIT | The user interface |
| react-router | 8.5.3 | MIT | Screens and addresses |
| @tanstack/react-query | 5.108.4 | MIT | Fetching and caching API data |
| vite (development) | 8.4.0 | MIT | Development server and build |
| @vitejs/plugin-react (development) | 6.3.0 | MIT | React support for Vite |
| typescript (development) | 7.0.2 | Apache-2.0 | Type checking |
| vitest (development) | 5.1.2 | MIT | The web tests |
| jsdom (development) | 31.0.1 | MIT | A browser-like page for the tests |
| @testing-library/dom, @testing-library/react, @testing-library/user-event, @testing-library/jest-dom (development) | 10.4.2, 16.3.3, 14.6.13, 8.0.0 | MIT | Testing screens as a person uses them |
| @types/node, @types/react, @types/react-dom (development) | 22.20.7, 19.3.3, 19.3.0 | MIT | Type definitions |

## End-to-end tests (`e2e/package.json`)

| Package | Version | Licence | Used for |
| --- | --- | --- | --- |
| @playwright/test | 1.63.0 | Apache-2.0 | Driving a real browser |
| @types/node | 22.20.7 | MIT | Type definitions |

## Text

The built-in sample text, `server/modellab/datasets/sample.txt`, was written for this
repository and is under its MIT licence. Outpost's guides, which the README suggests as
training text, are not part of this repository; they stay under their own licence in
their own checkout.
