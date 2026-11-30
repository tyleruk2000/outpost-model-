# Offline Outpost recorder runtime

An explicit prepare action reads a pinned Git revision from the local Outpost checkout. The runtime compares the SHA-256 of its archive with the Outpost image labels. If an ordinary image tag is missing or unrelated, preparation builds an untagged image from the extracted archive. If an explicitly pinned image ID is missing or unrelated, preparation fails. Building Outpost can download its build dependencies. The helper image packages the lab’s Python standard-library recorder modules using an already installed Python base. Preparation preserves existing tags and the Outpost working tree.

**Download Qwen3 0.6B and Ollama** in the recorder makes a separate, explicit
internet request. The host accepts only the curated model and official image.
An existing official Linux image can be reused. If it is missing the lab pulls
the pinned registry digest. Installing by digest leaves mutable Docker tags in
place. The verification receipt records the immutable image ID that the curated
model uses at Start.

The temporary preparation container has outbound registry access and a private
loopback listener. Docker publishes no ports. The only writable bind mount is
a private resumable staging directory on the model filesystem. The official
Ubuntu-based image supplies Bash's `/dev/tcp` and `/bin/cat` for fixed HTTP/1.0
requests to that loopback listener through Docker exec. The native pull stream
supplies per-file progress and confirms completion. The host compares the
installed tag digest, manifest bytes and SHA-256 of the files. It publishes
shared files using atomic links that preserve an existing destination, writes
the named model tags last and clears verified staged weights after success. A small private
directory and owner marker remain for reuse. A separate host record binds the
model drive and staging directory identities before any model data is written.
The host records private copy identities before writing their payload. Restart
can clean interrupted copies and finish cleanup after publication. The temporary
container checks the mounted ownership marker before launching Ollama.
Processing a new blob can
temporarily require both the staged and destination copy. A private journal
records temporary container ownership before creation. Shutdown and recovery
use that journal to stop only its verified instance. [Ollama Docker image](https://docs.ollama.com/docker)

Current Ollama writes the canonical model manifest into the blob store. Its native tag in `manifests-v2` links to that exact blob. Ollama also writes a compatibility manifest in `manifests` with an extra reference to the canonical blob. The host recognises both forms and the earlier layout with the original manifest directly under `manifests`. It preserves an existing matching tag and stops if either tag has unrelated contents. Explicit preparation creates both top-level scan directories so the offline daemon can enumerate them on its read-only mount. If publication stops between the two tags, retry verifies the staged files and finishes the missing tag. [Ollama manifest implementation](https://github.com/ollama/ollama/blob/d0e848237e61ea0b4c2a66f825752103abb12b63/manifest/manifest.go)

Starting requires a local Unix Docker engine, both prepared images, a locally installed Linux Ollama image and a local Ollama model store containing its `blobs` directory and installed model tags. The server chooses those locations. Supply the full installed model name including its tag. An isolated, short-lived helper reads the native version and installed tags before a capture is created. Each container starts by image ID with pulling disabled. Missing models and images stop startup.

```mermaid
flowchart LR
  Outpost -->|localhost 11435| Relay
  Relay -->|private Unix socket| Recorder
  Recorder -->|localhost 11434| Ollama
```

Outpost and Ollama each run on their own Docker network set to `none`. Each helper shares its anchor’s network namespace. The shared volume contains the restricted model socket. The recorder’s separate control socket lives in its own temporary filesystem. Docker publishes no ports. Control from the lab uses fixed operations over Docker’s local command channel.

Outpost’s database, document library and auxiliary storage use temporary filesystems. The lab imports a copy of UTF-8 text as a document. Ollama mounts only the configured model directory, read-only, and has a temporary home. Only the worker mounts the new session’s evidence directory. Stopping removes the four containers and shared socket volume, and retains saved captures.

A check inspects the Docker configuration on both sides before attempting a public numeric HTTP connection or sending a DNS query. Only loopback may be usable. Some Linux kernels also create two unused tunnel devices. The check requires the exact known types, both down, with all routes confined to loopback. It then checks the restricted model relay, local tag digest, and separation from the raw model port and private control socket. Docker Desktop on macOS sometimes reports a bind source with its Linux VM prefix. The check accepts the exact configured path after that known prefix only on Docker Desktop on macOS.

The first start pairs an empty capture store with its runtime state directory. Keep both together for recovery. New sessions can start only with that pairing. The journal records resource ownership before allocation. Cleanup verifies the generated names, exact IDs and labels, then settles evidence for the single session whose writer it has stopped. A runtime with no journal leaves capture evidence alone. Recordings from an older unpaired store stay available to read. Use a fresh empty store for new sessions. A verified legacy worker can settle its original session during cleanup.

The explicit Docker integration test uses real Outpost with a protocol fixture. Its replies verify transport, isolation and lifecycle. Supply a local Docker engine, the pinned Outpost checkout, a locally prepared Outpost image with matching revision/archive labels, a local Node base without automatic volumes and a local Python helper base. The test resolves the installed images to immutable IDs. It copies its fixture files into a never-started local container and commits that filesystem locally under a 30-second deadline per operation. It inspects the four running containers and checks their mounts, mode and role independently of the launch code.

The defaults use the sibling Outpost checkout, `modellab-recorder-outpost:2ff2e7f`, `node:26-bookworm-slim` and `ghcr.io/astral-sh/uv:python3.13-bookworm-slim`. To use matching local alternatives, set `MODELLAB_TEST_RECORDER_OUTPOST_SOURCE`, `MODELLAB_TEST_RECORDER_OUTPOST_IMAGE`, `MODELLAB_TEST_RECORDER_FIXTURE_BASE` and/or `MODELLAB_TEST_RECORDER_HELPER_BASE`.

```sh
cd server
MODELLAB_TEST_RECORDER_DOCKER=1 .venv/bin/python -m pytest -n 0 -s -q tests/test_recorder_runtime.py tests/test_recorder_worker.py
```
