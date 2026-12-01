# Optional local MLflow lesson implementation plan

> Execute with test-first implementation and independent review. Root owns
> product guide links, glossary, release gates and progress bookkeeping.

**Goal:** Record two completed practice runs in real local MLflow and inspect
exact settings and measured losses through its loopback browser interface.

**Architecture:** A separately locked command reads summaries from the selected
local practice lab, checks an allowlist, and writes a local SQLite tracking
store. Model lab remains authoritative. A separate explicit command starts
MLflow's UI; no background export or hosted service is introduced.

**Tech stack:** Candidate MLflow 3.18.0, Python 3.13, SQLite and standard-library
HTTP. Confirm installed version and behaviour during actual acceptance.

**Pinned-runtime refinement:** Browser acceptance found MLflow 3.18.0's
default assistant routes read home-directory configuration and its Uvicorn
lifespan can reap assistant sessions. A small optional `server_entry.py`
wraps the installed ASGI application, blocks assistant routes and disables
that assistant/job lifespan. Gateway and jobs stay explicitly off. Verify
the pinned lifespan has no required tracking setup/cleanup before doing so,
then verify normal tracking APIs, browser comparison and process shutdown.
Do not edit installed MLflow packages or repurpose the person's HOME.

**Spec:** `docs/superpowers/specs/2026-11-30-optional-data-tools-design.md`,
MLflow section; `lab-4gh.6`.

## Global constraints

- The existing Python workflow stays the default. No paid account, cloud compute
  or Outpost change is required.
- Log only allowlisted, measured parameters/metrics and opaque run or data
  identities if needed to relate them.
- Do not export prompts, private source text, source names/paths, model weights
  or credentials. No autologging, telemetry, remote tracking URI inheritance
  or background export.
- The app's existing run store remains authoritative; re-export identity must
  be defined.
- Every runnable lesson names its application, working directory, exact file,
  setup, commands, input, output, interpretation and cleanup.

## Review focus

- An inherited remote MLflow URI or telemetry setting cannot redirect the
  explicit local workflow or leak run contents.
- An unfinished/missing/private or changed input run is refused before logging.
- Repeating an identical export reuses its completed records; changed evidence
  or partial prior logging is explicit, never silently overwritten.
- Browser-visible parameters and metrics match the actual run summaries, with
  absent measurements left absent rather than invented zero values.
- Logs and tags exclude source/prompt/path strings, and the UI stays loopback.

## Task 1. Optional runtime, explicit recorder and local UI command

**Owned files:** new `examples/data_tools/mlflow/pyproject.toml`, `uv.lock`,
`record.py`, `serve.py`, `README.md`, and focused tests. No core model/training
changes, new server endpoint, global installation or automatic asset export.
No other optional project's files. Avoid generic remote tracking support.

**Interfaces:**

- `record.py --port 18321 --data-dir ABSOLUTE --store ABSOLUTE --run ID --run ID`
  uses numeric IPv4 loopback and an explicit canonical practice folder. Reject
  redirects/proxies. Check `/api/system` data identity and `network=false`, then
  read the named GPT runs. Require finished status, actual final step equal to
  configured steps, valid opaque IDs and explicit non-private recorded input
  evidence. This first lesson records completed public practice runs only.
  Read a completed guided experiment's baseline/variant IDs from the browser
  or the manual request response. Do not start training in this command.
- Fetch and validate all selected summaries before any MLflow logging. Bound
  HTTP reads and waits; fail on missing required fields, nonfinite or boolean
  metrics masquerading as numbers, duplicate IDs and unsupported run kind.
  The initial exercise accepts at most eight named runs. Leave the lab data
  untouched. Require the lab identity again before writing the local store.
- Allowlisted parameters are model shape (`n_layer,n_head,n_embd,block_size`),
  `dropout,batch_size,steps,learning_rate,warmup_steps,weight_decay,grad_clip,seed`,
  boolean architecture switches, and recorded device. Include only validated
  scalar values. Do not export `sample_prompt`, names, paths, arbitrary config
  objects or runtime environment. Opaque evidence may include source run ID,
  dataset fingerprint and tokeniser digest, with clearly named tags.
- Metrics are actual `last_train_loss` and `last_val_loss`, if present, logged
  at the actual completed update. Both absent is an explicit no-measurements
  refusal for this lesson. Do not invent full loss curves or speed/resource
  metrics that this response does not supply. Use a stable parameter/metric
  mapping and document which values are unavailable.
- Set a fixed local SQLite tracking URI derived from the explicit directory,
  with an explicit local artifact directory. Do not accept a tracking URI.
  Clear inherited tracking, registry, tracing and cloud MLflow configuration
  before importing MLflow. Set `MLFLOW_DISABLE_TELEMETRY=true`; do not invoke
  autologging, model logging, system-metric collection or trace APIs. Use the
  low-level `MlflowClient` to control exact experiment/run tags rather than
  implicit fluent API source-code metadata. Inspect actual resulting tags
  during acceptance and record any built-in non-source metadata accurately.
- Initialise only a new empty store or a recognised prior lesson store. Use
  a small versioned marker and a local lease to serialise exports. Do not
  adopt unrelated SQLite files or recursively remove existing contents. Record
  one experiment with a fixed descriptive name. Exact export identity binds
  source run ID to a canonical digest of its allowlisted settings, measurements
  and opaque input identity. Identical completed evidence returns the existing
  MLflow run ID. Different evidence for the same source ID refuses with a clear
  message. If logging fails part-way, leave it marked incomplete/failed and
  refuse silent retry; explain inspecting or choosing a new tracking store.
  No simulated transaction across SQLite and external receipt files.
- Emit a compact JSON receipt with source IDs, evidence hashes, MLflow IDs,
  actual logged parameter/metric counts and store location. Do not include
  source text. Verify logged values through MLflow's API after finishing.
- `serve.py --store ABSOLUTE --port 18500` checks the same owned local store
  and starts the installed MLflow server on `127.0.0.1` with that SQLite URI
  and local artifact location. Use the same environment restrictions and no
  remote artifact proxy. Verify the pinned CLI's actual flags. This is the
  normal MLflow interface, which may allow editing/deleting its tracking data;
  do not describe it as read-only. Explain that modifying a tracking record
  does not modify the original Model lab run. Stop with Ctrl-C and reap the
  command's owned server processes. No automatic start at app launch.

**Steps and acceptance:**

- [ ] Write failing allowlist/identity/no-write tests, including private input,
  missing metric, nonfinite number, remote environment injection and repeat
  export identity. Use stubs only for transport/error control, not as proof
  that MLflow logs real records.
- [ ] Resolve the separate Python 3.13 lock for the candidate version through
  explicit authorised setup, then run with no installation during execution.
  Keep dependencies out of the core lock. Record licenses/versions and actual
  install size as appropriate; do not change global tools.
- [ ] Implement bounded HTTP selection, validation and the local MLflow write.
  Use explicit absolute paths with spaces in acceptance. Freeze each receipt's
  exact measured values and compare them with the original API summaries.
- [ ] Write the complete README with Terminal 1/2/3 roles, cwd, setup, obtaining
  actual pair IDs, recording, viewing, rerunning and cleanup. Teach parameters
  as chosen run settings here versus learned model parameters; MLflow uses the
  same word differently. Show **fixed inputs → one changed setting → measured
  result → recorded comparison**. Explain that lower loss is not factual
  correctness, and no model is deployed or trained by the logging command.
- [ ] Record the two real completed manual-practice runs (controller report
  gives their disposable location) under outbound denial. With a new empty
  tracking directory, inspect SQLite and `MlflowClient` for exactly the two
  completed records, correct allowed parameters, exact final metrics and no
  source/prompt/weight artifacts. Re-export and verify no additional record.
- [ ] Start its real loopback UI, compare the two records in Chromium, verify
  shown values and inspect requests for unexpected outbound connections.
  Preserve a desktop screenshot for the controller's guide. Stop it cleanly.
  Confirm deletion of a separate test tracking store cannot delete lab runs.
- [ ] Run focused tests, freeze owned hashes/diff and actual receipt evidence,
  and obtain independent review before adding product links. Root runs the
  full repository gates and records remaining limitations.

## Official references

[MLflow 3.18.0 release](https://github.com/mlflow/mlflow/releases/tag/v3.18.0),
[local tracking storage](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/)
and [environment controls](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.environment_variables.html).
The documentation distinguishes database metadata from model artifacts; this
lesson intentionally writes measured metadata only. Verify pinned-runtime
CLI flags and actual telemetry controls instead of assuming a latest-docs
example exactly matches the installed release.
