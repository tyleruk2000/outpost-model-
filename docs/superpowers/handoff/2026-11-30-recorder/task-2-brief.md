# Task 2 brief

Read plan global constraints, approved design, task-1-report.md exact contracts,
outpost-api-contract.md and preparation-report.md in this folder.

## Task 2: Enforced offline runtime and fixed control adapters

Files: create `server/modellab/recorder/{runtime,worker,relay}.py`,
`runtime/recorder/{Dockerfile,outpost-control.mjs,README.md}`,
`server/tests/test_recorder_runtime.py`, `test_recorder_worker.py`.
Consume Task 1 exact modules; runtime must not mount the Docker socket anywhere.

`DockerRuntime.prepare()` prepares only explicitly requested image assets from an
immutable `git archive` of the configured Outpost revision, never writes its source.
Startup configuration selects trusted source/model/image locations; web input must
not select arbitrary build contexts, commands or mounts. Existing unrelated image
without provenance is not represented as verified source.
`start(session_id, model, capture_dir, model_root) -> RuntimeHandle`,
`check(handle) -> IsolationReport`, `outpost(handle, operation, payload) -> dict`,
`control(handle, operation, payload) -> dict`, `stop(handle)` are the host contracts.
Use Docker argument arrays, recorded image IDs, `--pull=never`, local Unix Docker
context only; exact owned container IDs/labels and socket volume identity.

Outpost anchor: network none, real image, own data, local copied corpus, no production
volumes, loopback8080. Ollama anchor: separate network none, already local weights
read-only, writable ephemeral HOME, loopback11434, no cloud. A relay shares Outpost's
namespace and forwards loopback11435 to `/exchange/model.sock`. Recorder shares
Ollama's namespace and exposes that Unix socket, not a host-published port. Only
helpers mount exchange volume; only recorder mounts capture data. Private control
uses `/run/recorder/control.sock`; `worker control` receives bounded stdin JSON.

Worker commands: `serve`, `relay`, `control`, `probe`. Control operations `status`,
`begin`, `cancel`, `finish` call Task 1 session methods. The Outpost Node shim is a
fixed operation allowlist, loopback origin, correct request header, no arbitrary URL:
health, settings for this isolated instance, model setup, create/read conversation,
send message, stop message, document import. Keep bounded responses and timeouts.
Setup calls occur before arming a turn. Record selected model only after real local
Ollama tag verification; don't advertise missing assets as a running setup.

- [ ] Failing tests: command arguments and exact ownership, cleanup refusal for
  altered handle, startup rollback, restart recovery, unsupported Docker context,
  missing images/models, relay byte parity/half-close, control socket isolation.
- [ ] Implement and verify four-container topology with no privileged/host PID,
  published ports, host gateway, Docker socket, arbitrary writable mounts or egress.
- [ ] Real Docker isolation test with protocol fixture: inspect topology first,
  prove only loopback/no default routes; then public numeric HTTP and real DNS
  queries fail, raw Ollama/control inaccessible from Outpost, positive relay works.
  Fixtures are protocol/isolation evidence only. Stop/remove only owned artifacts.
- [ ] Report exact runtime/image evidence; full gates, commit and independent review.


Root owns full gates/commits. No subagents. Real Docker fixture topology tests
are required; fixtures are not real inference. A prepared immutable Outpost image
is available as reported; no Linux Ollama image/weights yet. Do not implicitly
pull models. Use two isolated namespaces, not production Compose. No Outpost
checkout/live mutations. Owner has a pre-existing staged Outpost Beads file.

Extra boundary cases: source preparation must not invoke a global credential
helper indefinitely; support clear bounded failure and local Docker context. The
actual successful preparation used a private anonymous config for public image
resolution. Preserve existing Docker configs, tags, containers and volumes.
First inspect topology before any negative public-address probe, so a broken
setup cannot send unexpected external traffic. No caller-controlled shell or
Docker arguments; fixed operation inputs JSON validated on each side.
