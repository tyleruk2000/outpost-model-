# Task 2 implementation report

## Runtime contract for the lab service

Import `DockerRuntime`, `RuntimeHandle`, `IsolationReport` and `RuntimeFailure` from `modellab.recorder.runtime`. Construction is inert. Use one private runtime state directory paired with one dedicated capture store for each lab. The state directory is created with mode 0700. An existing state directory must be owned by the current user and inaccessible to other users.

```python
runtime = DockerRuntime(
    state_dir,
    capture_root=captures,          # default: state_dir.parent / "captures"
    model_root=local_ollama_models, # default: ~/.ollama/models
    outpost_source=checkout,        # default: sibling outpost checkout
    source_revision=revision,       # full 40-hex commit; default 2ff2e7f16f9c621bedce2c154d15fdc171b2ce92
    outpost_image=outpost_ref,      # default: modellab-recorder-outpost:2ff2e7f
    helper_base=python_image,       # default: ghcr.io/astral-sh/uv:python3.13-bookworm-slim
    ollama_image=ollama_ref,        # default: ollama/ollama:latest, local inspect only
    tools_enabled=False,
)
```

These are trusted application startup choices. Do not expose image references, source paths, build contexts, mounts or commands through HTTP. The host supports Linux or macOS with a local Unix Docker socket. It pins the resolved endpoint for subsequent Docker commands. A TCP/SSH endpoint is refused. The helper uses the standard library on Python 3.13 or newer.

- `prepare(assets=("outpost", "helper")) -> dict` is explicit. Either or both assets may be requested. A successful private `images.json` contains `endpoint`, `revision`, and the prepared `outpost`, `archive_sha256` and/or `helper` fields. A missing configured helper base is actionable. The Outpost build uses an immutable Git archive, checks the source and archive digest labels, and preserves the working checkout and existing tags. A missing or unrelated ordinary Outpost tag permits a fresh untagged build. A missing or unverified explicitly pinned image ID fails. Builds use a temporary anonymous Docker configuration and a 20-minute process-group deadline. Only explicit preparation may resolve build dependencies. Model/image pulls never run during start.
- `start(session_id, model, capture_dir, model_root) -> RuntimeHandle` requires the configured root paths, a fresh validated ID and a full local model name including its tag. The model directory must contain `blobs` and `manifests`. A short-lived, unmapped helper in the offline Ollama namespace reads native `/api/version` and `/api/tags` before creating the capture. It requires the selected name, positive size, a 64-hex digest and no remote-model fields. There is no public host-model inventory or automatic scan. Start checks the supplied tag against the installed isolated inventory. The helper exits before Outpost and the permanent helpers start.
- Start configures the new Outpost instance, saves the confirmed endpoint, model and settings, checks both namespaces, verifies the same native tag through the scoped relay and runs real Outpost’s model list and one-word setup test. Setup exchanges are recorded before any turn. Success returns `RuntimeHandle(session_id, nonce)`. A failed start rolls back its resources. If the failure occurs after capture creation, history preserves the setup evidence. An absent model creates no capture. Errors creating or recovering resources can leave a private journal requiring recovery.
- `check(handle) -> IsolationReport` rechecks all four containers, the socket volume, actual namespace interfaces/routes, numeric HTTP and explicit DNS, the raw port and socket separation, and the relayed native tag. It refuses an active turn. The dataclass has `outpost`, `ollama`, `version`, `model` and `digest`. Per-side evidence includes usable `interfaces`, `inactive_tunnels` with types/flags/states, `default_ipv4`, `default_ipv6`, `ipv4_routes`, `ipv6_reject_routes`, `http_blocked` and `dns_blocked`. Outpost also has `raw_ollama_blocked`.
- `control(handle, operation, payload) -> dict` accepts `status {}`, `begin {turn_id, question}`, `cancel {turn_id}` and `finish {turn_id, outcome, outpost_result?}`. Each success returns `{id, state, active_turn_id, turn_state}`. The last field is the latest turn’s state, or null before the first turn. Inspect the public CaptureStore for complete evidence. The controller must stop the matching Outpost generation and settle before finish. Catch `RuntimeFailure` from the private worker for transitions such as an exchange still draining. Validation of host input or mismatched ownership raises `ValueError`.
- `outpost(handle, operation, payload) -> dict` runs the fixed Node shim via Docker exec. All requests use the fixed Outpost loopback origin. Each mutation includes the expected request header. Redirects are refused. Setup changes, model discovery/test and document import are guarded against an active turn. Sending requires an active turn. A session’s tools choice is immutable. Bind conversation, reply and document IDs to the correct session in the lab service. The runtime validates identifier syntax while the service knows application ownership.
- `stop(handle)` terminates exactly the owned runtime, removes its socket volume and retains evidence. `recover()` on the original state-directory/capture-store pair reconciles unfinished allocation/cleanup and marks unfinished capture work interrupted, including after a host restart. If Docker is unavailable while a lease exists or ownership mismatches, report the failure and block reset/deletion. Control and lifecycle calls take the same local file lock, so a slow call must run away from the request loop. Never point two independent state directories at a common capture store or call CaptureStore recovery/deletion under a live worker.

## Fixed Outpost operations

All successful operations return Outpost’s JSON object as supplied. Native HTTP failures become `RuntimeFailure` with `code`, message and optional `details`. HTTP-200 application-level test or upload failures remain visible in the returned object. Startup treats an unsuccessful model test as a failure. The service must inspect upload results and await extraction.

| Operation | Payload | Response |
| --- | --- | --- |
| health, settings, chat_status | empty object | Outpost health, dotted settings, or chat availability |
| configure | `{tools: boolean}` | `{settings}`; fixed session endpoint/model, tools, semantic search and OCR switches |
| models, test | empty object | `{models,message,ollama}` or `{ok,failure,message,models,reply,tookMs}` |
| create | `{use_library: boolean, document_id?: string}` | conversation detail with `conversation`, `messages`, `sentFrom` |
| set_library | `{conversation_id, use_library: boolean}` | updated conversation detail |
| read, stop | `{conversation_id}` | conversation detail, including stored assistant states |
| send | `{conversation_id,text}` | conversation detail after the non-idempotent send |
| import | `{name,text}` | `{results:[...]}` from multipart upload; check created/duplicate/rejected |
| document, document_text | `{document_id}` | `{document}` with extraction state, or the extracted-text API result |

The shim accepts only bounded nonblank document text (at most 1,048,576 JavaScript string units), a plain text/Markdown basename, and questions up to 16,000 JavaScript string units. Control request/response JSON and Outpost response bodies are limited to 4 MiB. The shim’s HTTP deadline is 30 seconds, 120 seconds for the model setup test. The enclosing commands also have deadlines. Proxy request, response, idle and disk limits remain the Task 1 values.

## Ownership and isolated storage

The private journal is published atomically before allocating anything. Names derive from a fresh nonce and fixed roles. Every container is created with an immutable image ID, pull disabled, a read-only root, all capabilities dropped, no-new-privileges and a process limit. Image-declared volumes must be accounted for before launch. The host inspects exact network modes, connections between the helpers and their anchors, port bindings, mount destinations/sources/modes, and container identities. A separate workspace label binds ownership to the original state path. Cleanup verifies the generated names, exact recorded IDs, labels, and local volume driver/name/creation time before removing anything. A renamed surviving container or substituted ID blocks recovery. The journal remains until exclusion and evidence recovery finish. No general cleanup or pruning runs.

Outpost’s data, internal library and auxiliary paths each have a lazy 512 MiB tmpfs limit. Outpost requires a 256 MiB reserve to import even small files. The test uploads a local document, waits for its extraction state and reads its extracted words. The Ollama model mount is read-only and its home is ephemeral. Only the recorder has a writable bind mount, restricted to that one session’s capture directory. Only the relay and recorder share the exchange volume, read-only on the relay side. The 0600 control socket is in the recorder’s own 0700 tmpfs. No Docker socket, host gateway, host PID mode or published port is used.

## Verification on Docker Desktop for macOS, Linux ARM64

The first focused run had ten expected failures for the missing modules and shim. Subsequent regressions failed before the fixes for recovery of a renamed container, refusing a journal copied across workspaces, checking Desktop bind-path translation, rejecting unexpected tunnel interfaces and handling a missing explicitly pinned image. The real fixture exposed Docker’s lowercase missing-volume error, Outpost’s container-address startup guard, Docker Desktop’s reported VM bind prefix, its kernel tunnel stubs and Outpost’s free-space reserve. The guard stopped before public-address tests each time the topology could not be confirmed.

Final command in `server/`:

```sh
MODELLAB_TEST_RECORDER_DOCKER=1 .venv/bin/python -m pytest -n 0 -q -s --tb=short tests/test_recorder_runtime.py tests/test_recorder_worker.py tests/test_recorder_capture.py tests/test_recorder_proxy.py
```

**53 passed in 17.91 s**, comprising 23 runtime/worker checks and 30 core checks. The explicit real Docker test is skipped during ordinary server gates. `node --check runtime/recorder/outpost-control.mjs` and Python compilation of the three new modules also passed.

The final run reused Outpost image `sha256:dde89a8ebb5b1fa5cc0cb02ba979c9b05c6e7b167fa68783e94b06d6f6a1dbfe`, revision `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`, archive SHA-256 `32a18aaf9921766f50bcfd93487ce1a4461d1a3b07e06291ebe2afecf27ae621`. The helper was `sha256:8651d246adebe9d5683acc348cb091a53a721edf6880928b1fb05226bbc5814d` from local base `sha256:791edca0281388e41405694a31bb6bd6cbadb0f57effcb19639907ceed629d22`. The fixture image was `sha256:e7786d4f04ff8382a30d141c5c53664ce01d88670417eb2643c8780ae101da10`, uniquely labelled and removed after its test. Its `fixture:local` tag, digest, size and replies were deliberately constructed fixture records. Real inference remains open because no Linux Ollama image or model assets were supplied.

On **both** network-none namespaces, the sole usable interface was `lo`. Each had zero IPv4 routes and two IPv6 reject routes on loopback, with no usable default in either family. Kernel placeholders `tunl0` (type 768) and `ip6tnl0` (type 769) were both `down` with flags `0x80`. Neither had a route. After Docker and in-namespace checks, a TCP connection to numeric public HTTP and a DNS A query addressed to a public resolver both failed at routing in both namespaces. The Outpost side also refused a connection to raw Ollama on port 11434. The Outpost process could see neither private socket. The relay could see the exchange socket only. The positive path recorded the native version and tags and the Outpost setup generation. The test also imported and read a local document, changed a conversation’s library switch, sent/read/stopped an Outpost turn and recovered an interrupted capture through a new runtime object.

Final `docker container ls --all --filter label=io.modellab.recorder.component` and `docker volume ls --filter label=io.modellab.recorder.component` returned no resources. Every pre-existing image tag retained the ID in the preparation inventory. The four untagged helper builds remain in the local image cache. No pruning ran. The sibling Outpost HEAD and status matched the preparation baseline. The staged patch SHA-256 remained `fc2cc873daf181fbec8de36cd3121f23073e1f14590635ba699bd5c4a2cee678`; its unstaged patch was empty. All runtime tests, builds and worker processes have exited. Controller full gates, commit and independent review follow.
