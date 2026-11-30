# Task 31 Docker report

The default Compose service publishes only to `127.0.0.1:8321` and keeps
network mode off. The explicit `MODELLAB_CONTAINER=1` flag allows
`MODELLAB_BIND=0.0.0.0` in that mode so the container can receive connections
from its bridge. The app still accepts only its loopback Host and Origin names.
The entry point prints the loopback publishing requirement.

The image builds the web app with Node and the frozen pnpm lock, syncs the
server's Linux CPU packages from the uv lock, and runs the Python 3.13 app
as UID 10001. It uses a named volume at `/data`, serves the built web app, and
checks `/api/system` from inside the container. The web stage has the known
Guides build inputs for Task 28. The Docker context excludes local data,
dependencies, credentials and working documents, with explicit exceptions for
the learner-linked design and Task 27 comparison report and manifest.

## Failing and passing tests

PyYAML 6.0.4 was added only to the development dependency group using
`uv add --dev --no-sync pyyaml`. For these checks only, uv installed it into
`/private/tmp/modellab-task31.t6bLc7/test-deps` with `uv pip install --target`.
The existing Python 3.15.2 environment was left in place. The CPU PyTorch lock
entries are unchanged.

The failing test ran from `server/`.

```sh
PYTHONPATH=/private/tmp/modellab-task31.t6bLc7/test-deps MODELLAB_THREADS=1 \
  .venv/bin/python -m pytest -n 0 \
  --basetemp=/private/tmp/modellab-task31.t6bLc7/pytest-red -q \
  tests/test_container_config.py
```

Five failed and four passed in 0.47 s. The four configuration files were absent
and the app rejected the container's wildcard bind. The existing rejection of
other wide binds and the network-mode token check already passed.

The same command after implementation with `pytest-green` as the temporary
folder and `tests/test_access.py` added passed 40 tests in 3.68 s. Real ASGI
requests simulated a non-loopback bridge address with a normal loopback Host,
and independently checked rejection of a foreign Host, the wildcard Host and
a foreign Origin. A separate test kept the token requirement active with both
container and network flags set.

The final focused command used the same options with `pytest-final` as the
temporary folder and selected `test_container_config.py`, `test_access.py`
and `test_docs.py`. It passed 61 tests in 4.10 s. `git diff --check` passed.

`docker compose -p modellab-task31-smoke-t6blc7 -f compose.yaml config` and the
same command with `-f compose.gpu.yaml` both rendered successfully. The merged
configuration keeps the loopback port and reserves one NVIDIA device.

## CPU build and smoke test

Built with Docker Desktop 4.19.0 (Engine 23.0.5, Compose 2.17.3) on Apple
Silicon. During initial attempts the normal Docker client stalled on metadata
for Python 3.13 slim and uv. A direct Python-image pull timed out after 25 s
and a public uv manifest inspection timed out after 20 s. Host HTTP checks
reached both registries. A temporary anonymous Docker client configuration
on the same socket allowed `docker compose -p modellab-task31-smoke-t6blc7
build --progress plain lab` to complete all 34 steps. The existing Docker
client configuration and Desktop settings were left in place.

The image was Linux arm64, **1,040,078,234 bytes** using Docker's inspected
image size. The container used Python 3.13.18 and `torch 2.15.0+cpu`.

The smoke test rendered `docker compose config --format json` for the
disposable project and changed the published loopback port to the system-chosen
54488 and `MODELLAB_THREADS` to 1. It then used that configuration for
`docker compose up -d --no-build`, the backup command, and container replacement.

| Check | Observed result |
| --- | --- |
| Start and health | `/api/system` returned HTTP 200 with CPU as the only device, network mode off and data at `/data`. Docker reported `healthy`. The startup log had the loopback publication notice, UID was 10001 and no access token file was created. |
| Port through the bridge | The normal request reached the running container. A foreign Host produced `400 bad_host` and a foreign Origin produced `403 bad_origin`. |
| Web app and Tiny training | The existing Chromium test “a first model, from the sample text to a chat” passed in 9.9 s against the container. Run `4e68ab48274a` finished 40 steps and saved checkpoint 40. The test opened the checkpoint in Explore and used Chat. |
| Stop during a live stream | The smoke test opened `/api/events`, verified the live SSE response and called `docker stop`. It completed in 0.424 s. The stream ended without a read error, Uvicorn logged application shutdown complete and the container exited with code 143. |
| Back up and restart | The guide's `docker compose run --rm --no-deps -T --entrypoint tar lab -C /data -czf - .` command produced a 1,250,715-byte archive containing `step_40.pt`. After `up -d --no-build --force-recreate`, a different container read the original run, all 40 metrics and the saved checkpoint from the same volume. |
| Cleanup | `docker compose down --volumes --rmi local --remove-orphans` removed the disposable project container, network, volume and image tag. Docker queries confirmed they were absent. Shared base images and build caches were left alone. |

The Browser plugin was unavailable. The repository's existing Chromium test ran
with a temporary Playwright config and no host-side web server. Node printed a
colour option warning because both `NO_COLOR` and `FORCE_COLOR` were set.

## CUDA build selection

The GPU override supplies `PYTORCH_WHEELS=cu132`. The Dockerfile skips the
locked CPU torch wheel and reads the matching PyTorch release from the lock.
It installs the exact `+cu132` requirement from the PyTorch CUDA index and
checks that `torch.version.cuda` exists during the build.

`uv pip compile --no-config --only-binary :all: --python-version 3.13
--python-platform PLATFORM --index https://download.pytorch.org/whl/cu132`
resolved `torch==2.15.0+cu132` and 28 dependencies for each of
`aarch64-manylinux_2_28` and `x86_64-manylinux_2_28`. The [PyTorch CUDA 13.2 wheel
index](https://download.pytorch.org/whl/cu132/torch/) lists the corresponding
Python 3.13 wheels. The CUDA image build still needs verification. Checking
driver access and GPU training needs a Linux host with an NVIDIA GPU.

The Docker guide records the published-port caveat for native Linux engines
older than 28.0.0. The smoke test used Desktop on this Mac and covered local
publishing. Native Linux publishing, Docker network mode over the LAN, and
relative training speeds on Apple CPU and GPU remain outside this smoke test.

## Independent review fix round 1

- `lab-hny.32.1` — the guide creates each archive with `mktemp` and a local
  `umask 077`. It checks the archive with `tar -tzf` before reporting success
  and restarting the lab. Failure exits nonzero and discards the partial file.
  The guide defaults to the home folder and accepts another private folder
  through `MODELLAB_BACKUP_DIR`.
- `lab-hny.32.2` — `.dockerignore` excludes `**/.beads-credential-key`.
- `lab-hny.32.3` — the web build stage copies `compose.yaml`,
  `server/tests/test_kinds.py` and `server/tests/test_examples.py` to their
  source-relative paths. The working-document allowlist stays narrow.

The failing checks ran from `server/` with the same private PyYAML dependency.

```sh
PYTHONPATH=/private/tmp/modellab-task31.t6bLc7/test-deps MODELLAB_THREADS=1 \
  .venv/bin/python -m pytest -n 0 \
  --basetemp=/private/tmp/modellab-task31.t6bLc7/pytest-review-red -q \
  tests/test_container_config.py
```

The seven new cases failed and eight passed in 0.32 s. The missing context rule
and three missing copy inputs were identified directly. The backup tests
declined to execute the original snippet without a disposable destination.
For behavioural RED evidence, a separate run of the original guide redirected
only its destination into a test folder. Under umask 022 it produced mode 0644.
With the archive command writing partial bytes and returning 42, the original
guide overwrote the previous archive, restarted the lab and exited zero.

The fixed guide ran verbatim in the tests with real `mktemp`, `tar` and filesystem
permissions. Successful runs made distinct mode 0600 archives at umasks 000,
002 and 022. Both a nonzero Docker exit and a successful Docker exit with invalid
archive bytes were reported as failures and left only the previous archive.

```sh
PYTHONPATH=/private/tmp/modellab-task31.t6bLc7/test-deps MODELLAB_THREADS=1 \
  .venv/bin/python -m pytest -n 0 \
  --basetemp=/private/tmp/modellab-task31.t6bLc7/pytest-review-green -q \
  tests/test_container_config.py tests/test_access.py tests/test_docs.py
```

67 passed in 4.75 s. `git diff --check` passed.

`docker compose -p modellab-task31-review1-t6blc7 build --progress plain lab`
rebuilt the corrected Linux arm64 CPU image at 1,040,078,234 bytes. The revised
guide block ran twice with real Docker Compose on a new disposable port and
volume. Under umasks 022 and 000 it made distinct mode 0600 archives. Both
archives held the readable mode 0600 test payload, the previous archive's bytes
survived both runs, and `/api/system` answered after each restart.

`docker build --progress plain --target web-build -t modellab-task31-review1-t6blc7-web-stage .`
and an isolated shell in that stage confirmed the three guide files at their
source-relative paths. The linked design, comparison report and manifest were
present, with an unrelated test and both unlinked working documents absent. A
separate `docker build --progress plain --output
type=local,dest=/private/tmp/modellab-task31.t6bLc7/review1-ignore-output
/private/tmp/modellab-task31.t6bLc7/review1-ignore-fixture` copied a disposable
test context using the real ignore rules. Docker kept a sibling fixture file and
excluded the root and nested synthetic Beads keys. Cleanup confirmed the
disposable project container, network, volume and both image tags were absent.

## Controller gates and review

Independent fix round 1 approved all three findings in
`task-31-review-findings.md`. The full server suite ran alone with private test
data and the isolated PyYAML 6.0.4 directory through `PYTHONPATH`, with
`UV_NO_SYNC=1 uv run pytest --basetemp=<private temporary folder>`. This retained
the existing Python 3.15.2 environment. Result: **1,786 passed, 4 skipped in
128.51 seconds**, 130.11 seconds including launcher overhead. Log:
`/private/tmp/outpost-task31-server-final.log`.

The full web suite passed **874 tests in 77 files**; typecheck and production
build passed without a chunk-size warning. No UI implementation changed in this
task. Its actual Chromium check ran against the CPU container as recorded above;
the full local 12-test journey passed at the preceding network commit. The
corrected context, build and actual backup were verified again after review.
All Task 31 review tickets and parent lab-hny.32 are closed. No task services or
Docker project resources remain running.
