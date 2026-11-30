# Offline Outpost recorder runtime

An explicit prepare action reads a pinned Git revision from the local Outpost checkout. The runtime compares the SHA-256 of its archive with the Outpost image labels. If an ordinary image tag is missing or unrelated, preparation builds an untagged image from the extracted archive. If an explicitly pinned image ID is missing or unrelated, preparation fails. Building Outpost can download its build dependencies. The helper image packages the lab’s Python standard-library recorder modules using an already installed Python base. Preparation preserves existing tags and the Outpost working tree.

Starting requires a local Unix Docker engine, both prepared images, a locally installed Linux Ollama image and a local Ollama model store containing its `blobs` and `manifests` directories. The server chooses those locations. Supply the full installed model name including its tag. An isolated, short-lived helper reads the native version and installed tags before a capture is created. Each container starts by image ID with pulling disabled. Missing models and images stop startup.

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
