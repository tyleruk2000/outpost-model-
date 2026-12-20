# A fleet of machines, first release: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One lab (the control lab) can add other labs (machines) by address and fleet key, see their state, send one ordinary GPT run with its data to a machine, follow and stop it, and compare it with the same run made locally, with the lesson that explains it.

**Architecture:** Each machine started with `MODELLAB_FLEET_PEER=1` serves a small signed API under `/api/fleet/peer/v1/`. The control lab's server holds each machine's key and makes one HMAC-signed request per request from its own page; answers are signed too, bounded and schema-checked. Runs live on the machine that trains them; the control lab keeps a labelled copy of the rows it fetched under `<data>/fleet/`, never in `runs/`.

**Tech Stack:** Python 3.13, FastAPI, httpx 0.29 (already a dependency), standard-library `hmac`/`hashlib`/`secrets`; React and TypeScript web app; Vitest; Playwright.

**Spec:** `docs/superpowers/specs/2026-12-20-fleet-of-machines-design.md` (read it first; the plan argues from it).

Date: 20 December 2026. Epic: lab-166. Nothing here is built.

## Global Constraints

- No new dependencies. No TLS. `httpx` clients use `trust_env=False` and `follow_redirects=False`.
- No edit to any file named in `runtime/*/source-hashes.json` (this includes `server/modellab/training/worker.py`, `training/custody.py`, `training/auxiliary.py`, `training/continue_confirmation.py`, `training/gpt2_ownership.py`). `python3 scripts/relock.py --check` reports every lock unchanged after every task.
- Fleet protocol version: `FLEET_PROTOCOL = 1`. Exact equality required.
- Fleet key: 32 random bytes as 64 lowercase hex in `<data>/fleet-key`, mode `0600`; short key id = first 12 hex of SHA-256 of the 64-character text. Machine identity: 16 random bytes as 32 hex in `<data>/fleet-machine-id`.
- Time window ±300 s; nonce kept 600 s; nonce cache at most 65,536 entries, refuse (`fleet_busy`, 503) when full.
- Client timeouts: connect 3 s, answer 10 s, upload 120 s. Answer size caps: `status` 64 KiB, `metrics` page 4 MiB and 2,000 rows, `hardware` page 1 MiB and 2,000 rows, anything else 64 KiB.
- Dataset transfer bounds are those of the ZIP import: 50 MB compressed, 64 MiB expanded, 2,048 entries, 16 MiB a member, ratio 200:1. Tokeniser upload ≤ 8 MiB.
- Only `kind: "gpt"`. Refused settings fields on a sent run: `token_location_id`, `checkpoint_location_id`, `token_read_mode`.
- The control lab never makes an outbound request except while handling a request from its own page (`require_page` on GETs that connect out). No timers, no start-up checks.
- Keys and tokens never appear in a response, log, event, run file, export or error.
- Tests never use ports 8321 or 8399, never touch the owner's `data/`; every lab process gets a temporary data folder.
- Teaching text: British spelling, sentence case, plain words, only measured values or what the code does; new terms in `docs/glossary.md`. Screens: loading, empty, error states; keyboard; no page scroll at 390 px; colour and type tokens only.
- Words on screen: "control lab", "machine"; "peer" only in code.
- Commit with explicit paths, small commits, tests green. Each task is reviewed by a second agent before a task that builds on it starts.

## Review Focus

1. **A retried send after a lost answer** (timeout after the machine queued the run): the person presses Check; expected one run on the machine, not two. Pinned by `test_resend_with_same_request_id_returns_the_same_run` (task 6) and `test_lost_answer_then_check_finds_the_queued_run` (task 9).
2. **A machine whose clock is several minutes off** (a Raspberry Pi at boot): expected a plain clock message with the difference, not "key rejected". Pinned by `test_clock_refusal_is_signed_and_names_the_difference` (task 3) and `test_client_reports_clock_difference_in_seconds` (task 7).
3. **The same machine added twice, or two machines answering on one address over time** (re-installed data folder): expected the second add refused as already present, and a changed identity to stop all work. Pinned by `test_adding_the_same_identity_twice_is_refused` and `test_changed_identity_stops_sending` (task 8).
4. **A private dataset whose tokeniser is not marked private**: expected the tokeniser treated as private because it was fitted on private text. Pinned by `test_tokeniser_of_private_dataset_needs_private_confirmation` (task 9).
5. **The remote run's page left open in a background tab for hours**: expected no requests while hidden. Pinned by `RemoteRun.test.tsx` "stops asking while the page is hidden" (task 11).

---

## File structure

Server, new package `server/modellab/fleet/`:

| File | Responsibility |
|---|---|
| `protocol.py` | Constants, canonical request and answer texts, sign and verify, `NonceCache`. Pure, no I/O. |
| `identity.py` | Load or create `fleet-key` and `fleet-machine-id` with the access token's file checks. |
| `peer_auth.py` | ASGI middleware on the machine: verify signed requests under `/api/fleet/peer/`, sign answers, rate-limit failures. |
| `peer_routes.py` | The machine API: hello, status, have, runs (create, read, metrics, hardware, stop). |
| `peer_receive.py` | Receiving a dataset export ZIP and a tokeniser, with identity checks. |
| `received.py` | `<data>/fleet/received/<run id>.json` records on the machine. |
| `schemas.py` | Strict parsers for every answer the control lab reads (finite numbers, bounded strings, known fields). |
| `client.py` | The control lab's signed httpx client: address parsing, bounds, verification, error mapping. |
| `machines.py` | The control lab's machine store and key store under `<data>/fleet/`. |
| `remote_runs.py` | The control lab's remote run records and copy as fetched. |
| `controller_routes.py` | The control lab's browser API under `/api/fleet/`. |
| `send.py` | The send flow: identities, `have`, confirmations, upload, create. |
| `compare.py` | Derived comparison measures (median after warm-up, training-step time to a loss). |

Server, modified: `config.py` (fleet setting), `__main__.py` (start-up lines), `app.py` (mount middleware and routers, `fleet` in `/api/system`), `access.py` (exempt the peer prefix from cookie/bearer, nothing else), `training/routes.py` (environment record at admission), new `training/environment.py`, `deletion_kinds.py` or a new `deletion_fleet_kinds.py` (remove machine, forget remote run), `reset_data.py` if it lists folders.

Web, new `web/src/features/fleet/`: `api.ts`, `Machines.tsx`, `MachineCard.tsx`, `AddMachine.tsx`, `SendRun.tsx`, `RemoteRun.tsx`, `FleetDiagram.tsx`, `fleet.css`; modified `app/routes.tsx`, `app/nav.ts`, `features/runs/RunsList` (section), `features/runs/RunPage` (send button), `features/runs/CompareRuns.tsx` and `compare.ts`, controls registry files.

Tests: `server/tests/fleet_fake_peer.py` (helper, not a test file), `server/tests/fleet_processes.py` (helper), `server/tests/test_fleet_*.py`, `e2e/fleet.spec.ts`, `e2e/fleet-processes.mjs`.

Docs: `docs/concepts/a-fleet-of-machines.md` (guide), `docs/glossary.md`, `docs/running-on-another-machine.md`, `docs/environment-variables.md`, `docs/architecture.md`, guide catalogue.

## Order and parallelism

```
T1 protocol ─┬─ T3 peer auth + hello/status/have ─┬─ T5 receive data ─┐
T2 identity ─┘                                    └─ T6 peer runs ────┤
T4 environment record (independent)                                   │
T1 ── T7 client (+fake peer) ── T8 machines store/routes ─────────────┴─ T9 send/follow/stop/copy
                                     T10 Machines screen (after T8) ─────┐
                                     T11 send + remote run + Runs (after T9)
                                     T12 comparison (after T9) ──────────┤
                                     T14 e2e (after T10, T11, T12) ── T13 teaching + measured example ── T15 review
```

Parallel groups: {T1, T2, T4}; {T5, T6, T7} once T3 (T7 needs only T1); {T10} with T9; {T11, T12} once T9. T13 measures with the built feature, so it follows T11 and T12; T14 can be written beside T13.

## Tickets to create (children of lab-166)

| Task | Ticket title | Size |
|---|---|---|
| T1 | Fleet: signed message protocol with replay protection | S |
| T2 | Fleet: machine identity, fleet key and the start-up setting | S |
| T3 | Fleet: machine API authentication, hello, status and have | M |
| T4 | Record each run's lab and torch versions when it is queued | S |
| T5 | Fleet: a machine receives a dataset export and a tokeniser by identity | M–L |
| T6 | Fleet: a machine queues, reports and stops runs a control lab sent | M |
| T7 | Fleet: the control lab's signed client and the fake machine for tests | M |
| T8 | Fleet: add, check and remove machines in the control lab | M |
| T9 | Fleet: send a run with its data, follow it, stop it, keep a copy | L |
| T10 | Fleet: the Machines screen with every state | M–L |
| T11 | Fleet: send from a run, the remote run page, remote runs in Runs | L |
| T12 | Fleet: compare a local and a remote run honestly | M |
| T13 | Fleet: the lesson, the measured example, glossary and docs | M |
| T14 | Fleet: end-to-end spec with a machine process and the fake machine | M |
| T15 | Fleet: whole-feature security and teaching review | Review |
| later | Release 2: experiments, free machine, overview, streamed data, key replacement on the machine | epic child |
| later | Release 3: bring saves home, TLS (needs a dependency), remote deletion | epic child |
| owner | Check the fleet on a real second machine (Linux with NVIDIA, Raspberry Pi, container) | owner task, links lab-mn5 |

Every learner-facing ticket (T10–T13) carries lab-166's lab-sf8 acceptance text and the concrete evidence named in its task.

---

### Task 1: Signed message protocol

**Files:**
- Create: `server/modellab/fleet/__init__.py`, `server/modellab/fleet/protocol.py`
- Test: `server/tests/test_fleet_protocol.py`

**Interfaces:**
- Produces:
  - `FLEET_PROTOCOL: int = 1`; `PEER_PREFIX = "/api/fleet/peer/v1/"`; `TIME_WINDOW_S = 300`; `NONCE_TTL_S = 600`; `NONCE_CAPACITY = 65_536`.
  - Header names: `H_PROTOCOL = "x-modellab-fleet-protocol"`, `H_KEY = "x-modellab-fleet-key"`, `H_CONTROLLER = "x-modellab-fleet-controller"`, `H_TIME = "x-modellab-fleet-time"`, `H_NONCE = "x-modellab-fleet-nonce"`, `H_SIGNATURE = "x-modellab-fleet-signature"`.
  - `short_key_id(key: str) -> str`
  - `request_text(*, method: str, host: str, path: str, query: str, time: int, nonce: str, controller: str, body: bytes) -> bytes`
  - `answer_text(*, nonce: str, machine: str, status: int, body: bytes) -> bytes`
  - `sign(key: str, text: bytes) -> str` (64 hex); `verify(key: str, text: bytes, signature: str) -> bool` (constant time, `False` for malformed hex)
  - `class NonceCache(capacity=NONCE_CAPACITY, ttl=NONCE_TTL_S, clock=time.monotonic)`: `.admit(nonce: str) -> Literal["new", "seen", "full"]`
  - `check_time(sent: int, now: int) -> int | None` (returns the difference in seconds when outside the window, else `None`)

- [ ] **Step 1: Write the failing tests**

```python
KEY = "00" * 32

def test_request_text_is_the_documented_lines():
    text = request_text(method="POST", host="127.0.0.1:18421", path="/api/fleet/peer/v1/hello",
                        query="", time=1766200000, nonce="ab" * 16, controller="cd" * 16, body=b"{}")
    assert text.split(b"\n") == [b"modellab-fleet-request", b"1", b"POST", b"127.0.0.1:18421",
        b"/api/fleet/peer/v1/hello", b"", b"1766200000", b"ab" * 16, b"cd" * 16,
        hashlib.sha256(b"{}").hexdigest().encode()]

def test_signature_vector():   # a fixed vector, so another implementation can be checked against it
    assert sign(KEY, b"modellab-fleet-request\n1") == hmac.new(bytes.fromhex(KEY), b"modellab-fleet-request\n1", "sha256").hexdigest()

def test_any_changed_field_fails_verification(): ...   # parametrised over every request_text argument
def test_verify_rejects_malformed_signature(): ...    # "", "zz"*32, 63 hex, upper-case → False, no exception
def test_short_key_id_is_twelve_hex_of_sha256(): assert short_key_id(KEY) == hashlib.sha256(KEY.encode()).hexdigest()[:12]
def test_nonce_seen_twice_within_ttl_is_seen(): ...   # "new" then "seen"
def test_nonce_expires_after_ttl(): ...               # fake clock +601 → "new"
def test_full_cache_refuses_rather_than_evicts(): ... # capacity 2: new,new,"full"; after ttl: "new"
def test_time_window(): assert check_time(1000, 1300) is None and check_time(1000, 1301) == 301 and check_time(1301, 1000) == -301
```

- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_fleet_protocol.py -q` — expected: fails on import.
- [ ] **Step 3: Implement** `protocol.py` as the Interfaces block says. The key is used as `bytes.fromhex(key)`; `request_text` joins with `b"\n"`; the body hash is `hashlib.sha256(body).hexdigest()`.
- [ ] **Step 4: Run** the same command — expected: all pass.
- [ ] **Step 5: Commit** `git add server/modellab/fleet/__init__.py server/modellab/fleet/protocol.py server/tests/test_fleet_protocol.py`.

**Acceptance:** vectors fixed in the test; no I/O in the module.

### Task 2: Machine identity, fleet key and the start-up setting

**Files:**
- Create: `server/modellab/fleet/identity.py`
- Modify: `server/modellab/config.py` (`Network` gains `fleet_peer: bool = False`; `network_settings()` reads `MODELLAB_FLEET_PEER`), `server/modellab/__main__.py` (start-up lines), `docs/environment-variables.md`
- Test: `server/tests/test_fleet_identity.py`, additions to `server/tests/test_container_config.py` or the existing network settings tests

**Interfaces:**
- Consumes: `protocol.short_key_id`.
- Produces: `load_fleet_key(data_dir: Path, *, create: bool) -> tuple[str, bool]` (key, newly made); `machine_identity(data_dir: Path) -> str` (creates on first call); `Network.fleet_peer`.

- [ ] **Step 1: Write the failing tests**
  - `test_fleet_key_is_made_once_with_owner_only_mode`: first call makes a 64-hex key, mode `0o600`, `newly made is True`; second call returns the same key and `False`.
  - `test_fleet_key_with_wrong_mode_or_size_is_refused`: chmod 0644 → `LabError` code `fleet_key_unsafe`; 63 characters → same.
  - `test_machine_identity_is_stable_32_hex`.
  - `test_fleet_peer_setting`: `MODELLAB_FLEET_PEER` unset → False; `"1"` → True; `"yes"` → configuration error (fail closed, as `MODELLAB_REQUIRE_ACCESS_TOKEN`).
  - `test_fleet_peer_without_network_mode_needs_loopback_bind`: `MODELLAB_FLEET_PEER=1` with `MODELLAB_BIND=192.168.1.20` and no network mode → configuration error; with loopback → allowed.
  - `test_start_up_prints_key_once_and_short_id_later` (capture `main()` output with a stubbed `uvicorn.Server.run`): first start prints `Fleet key (shown once): ` and the key; second prints the file path and short id, never the key.
- [ ] **Step 2: Run** `uv run pytest tests/test_fleet_identity.py -q` — fails.
- [ ] **Step 3: Implement.** Reuse `access.py`'s write-then-rename and `check_data_directory` helpers rather than copying them (move a shared helper into `fleet/identity.py` only if `access.py` keeps its behaviour and its tests pass unchanged). With the access token off, the start-up message adds: "Browser access is open; the fleet key protects only the machine API."
- [ ] **Step 4: Run** the new tests and `tests/test_access.py tests/test_container_config.py` — all pass.
- [ ] **Step 5: Commit** with explicit paths.

**Acceptance:** fleet access is off by default; no file is created unless `MODELLAB_FLEET_PEER=1`.

### Task 3: Machine API authentication, hello, status and have

**Files:**
- Create: `server/modellab/fleet/peer_auth.py`, `server/modellab/fleet/peer_routes.py` (hello, status, have only)
- Modify: `server/modellab/app.py` (mount when `network.fleet_peer`), `server/modellab/access.py` (exempt `PEER_PREFIX` from cookie and bearer checks, only when fleet access is on)
- Test: `server/tests/test_fleet_peer_auth.py`, update `server/tests/test_access.py::test_remote_protection_covers_the_registered_route_table`

**Interfaces:**
- Consumes: T1, T2.
- Produces:
  - `FleetPeerMiddleware(app, *, key: str, machine: str, limiter)`: for paths under `/api/fleet/peer/`, requires the six headers, checks protocol, time, nonce, signature; sets `scope["state"]["fleet_controller"]`; signs every answer (including its own refusals) with `answer_text`.
  - Refusal codes (JSON `{"error": {"code", "message", "fix"}}` like `LabError`): `fleet_protocol_mismatch` (409, body has `machine_protocol`), `fleet_clock` (401, body has `machine_time`), `fleet_replay` (401), `fleet_signature` (401, unsigned answer: the key may be wrong), `fleet_busy` (503).
  - `POST /api/fleet/peer/v1/hello` → `{"machine": str, "name": str, "protocol": 1, "lab_version": str, "torch_version": str, "operating_system": str, "container": bool, "devices": [str], "memory_bytes": int, "free_disk_bytes": int, "max_dataset_bytes": int, "queue_room": int, "kinds": ["gpt"], "time": int}`
  - `GET /api/fleet/peer/v1/status` → `{"time", "free_disk_bytes", "memory_bytes", "devices", "queued": int, "active": null | {"kind", "status", "step", "total_steps", "device", "sent_by_you": bool, "run_id": str | null}}` (`run_id` only when `sent_by_you`).
  - `POST /api/fleet/peer/v1/have` body `{"datasets": [{"train": hex64, "validation": hex64}], "tokenisers": [hex64]}` → `{"datasets": [bool], "tokenisers": [bool]}`.

- [ ] **Step 1: Write the failing tests** (in-process `TestClient` on an app with `fleet_peer=True`, signing with a test helper that uses T1):
  - `test_unsigned_request_is_refused_and_answer_is_unsigned` (401 `fleet_signature`).
  - `test_signed_hello_answers_with_identity_and_signed_answer` (verify the answer's signature with `answer_text`).
  - `test_replayed_request_is_refused` (same headers twice → second 401 `fleet_replay`).
  - `test_clock_refusal_is_signed_and_names_the_difference` (time −400 s → 401 `fleet_clock`, signed, `machine_time` present).
  - `test_protocol_two_is_refused_with_machine_protocol`.
  - `test_changed_body_fails` (sign `{}` send `{"a":1}`).
  - `test_loopback_does_not_bypass_signature` (TestClient's peer is loopback; unsigned still 401).
  - `test_cookie_or_bearer_does_not_open_peer_routes` (valid access cookie, no signature → 401).
  - `test_peer_routes_are_404_when_fleet_access_is_off`.
  - `test_access_token_still_guards_everything_else_with_fleet_on` (an ordinary `/api/runs` from a non-loopback peer without the token → 401 `access_required`).
  - `test_status_hides_names_of_the_machines_own_runs` (an active local run: no `run_id`, no dataset name, `sent_by_you` False).
  - `test_have_answers_only_booleans_in_order`.
  - `test_failed_signatures_are_rate_limited_per_address` (reuse `access.py` limiter's numbers; the limiter never limits loopback, so send from a non-loopback client address, for example `TestClient(app, client=("192.168.1.5", 50000))`).
- [ ] **Step 2: Run** `uv run pytest tests/test_fleet_peer_auth.py -q` — fails.
- [ ] **Step 3: Implement.** Order the middleware inside `TrustedHostMiddleware` (Host checks still apply) and before `AccessMiddleware`. The exemption in `access.py` is a single prefix test guarded by `network.fleet_peer`; nothing else in `access.py` changes. `have` looks up ready datasets by `splits[*].text_sha256` and ready tokenisers by `tokeniser_sha256()`.
- [ ] **Step 4: Run** the new file plus `tests/test_access.py tests/test_hosts.py tests/test_cross_site.py` — all pass.
- [ ] **Step 5: Commit.**

**Acceptance:** with fleet access on, no existing access, host or origin test changes its expectation.

### Task 4: Record each run's environment when it is queued

**Files:**
- Create: `server/modellab/training/environment.py`
- Modify: `server/modellab/training/routes.py` (after `admit_run` in `_admit_run`, after the lesson and experiment creations), `server/modellab/training/runs.py` docstring (file list), `docs/architecture.md` (data folder tree)
- Test: `server/tests/test_run_environment.py`

**Interfaces:**
- Produces: `record_environment(data_dir: Path, run_id: str, *, machine: str) -> dict` writing `runs/<id>/environment.json` = `{"version": 1, "lab_version", "fleet_protocol", "torch_version", "python_version", "operating_system", "machine", "devices", "threads", "recorded_at", "when": "admitted"}`; `read_environment(data_dir, run_id) -> dict | None`; `GET /api/runs/{id}` gains `environment` (`null` when absent).

- [ ] **Step 1: Write the failing tests:** `test_new_run_has_environment_when_admitted` (POST `/api/runs` with the trained fixture's inputs, file exists, `lab_version == software_version()`); `test_experiment_and_lesson_runs_have_environment`; `test_old_run_without_file_reports_null`; `test_environment_write_failure_does_not_lose_the_run` (make the write raise; run still queued, `environment` null, warning logged).
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement** with the existing write-to-temporary-and-rename helper; `software_version()` and `available_devices()` reused from `app.py`/`config.py` (move `software_version` to a small shared module if importing `app` would be circular).
- [ ] **Step 4: Run** the new file and `tests/test_runs*.py tests/test_experiments*.py` touched by the change, plus `python3 scripts/relock.py --check` — unchanged.
- [ ] **Step 5: Commit.**

**Acceptance:** no locked file edited; deletion and archive of a run still pass their tests (the file is inside the run folder).

### Task 5: A machine receives a dataset export and a tokeniser

**Files:**
- Create: `server/modellab/fleet/peer_receive.py`
- Modify: `server/modellab/fleet/peer_routes.py` (`PUT datasets`, `PUT tokenisers`), `server/modellab/tokenisers/store.py` (a `receive_tokeniser` entry that writes a ready tokeniser from given bytes, if none exists)
- Test: `server/tests/test_fleet_receive.py`

**Interfaces:**
- Consumes: T3 middleware; `datasets/export.py` `write_export`, `datasets/export_read.py` `read_export`, the bounded ZIP reader used by the ZIP import (read `datasets/archive_uploads.py` and its reader first and reuse its limits and name checks; do not write a second ZIP reader).
- Produces:
  - `PUT /api/fleet/peer/v1/datasets?train=<hex64>&validation=<hex64>&private=<0|1>&name=<str ≤80>` body: the ZIP bytes → `{"dataset_id": str}` or refusals `fleet_data_mismatch` (409), `fleet_data_too_large` (413), `disk_full` (507).
  - `PUT /api/fleet/peer/v1/tokenisers?sha256=<hex64>&train=<hex64>&validation=<hex64>` body: `tokeniser.json` bytes → `{"tokeniser_id": str}`; refusals `fleet_tokeniser_mismatch`, `fleet_dataset_missing`.
  - Received datasets record `received_from: {"controller", "name", "at"}` in their sources' provenance and keep `private`.

- [ ] **Step 1: Write the failing tests:**
  - `test_export_then_receive_keeps_split_hashes` parametrised over every layout the export supports (records, the older `train.txt`/`val.txt` layout, a linked folder source, a cleaned dataset): export on lab A as ZIP, receive on lab B, `text_sha256` of both splits equal.
  - `test_layout_that_changes_hashes_is_refused_and_removed` (forge a ZIP whose text differs → 409, no dataset left on B).
  - `test_zip_bounds_apply` (expanded > 64 MiB, ratio > 200:1, `../` names, duplicate names → refused, nothing left).
  - `test_received_private_dataset_stays_private`.
  - `test_receiving_an_existing_identity_returns_the_existing_dataset` (no second copy).
  - `test_tokeniser_bytes_must_hash_as_stated` and `test_tokeniser_needs_its_dataset_first`.
  - `test_disk_room_is_checked_before_writing`.
- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement.** Stage under the machine's data folder in a hidden staging folder, as dataset builds do; publish only after the hash check. If any supported layout cannot round-trip, make `send.py` (task 9) refuse that layout up front with `fleet_layout_unsupported`, and record which in the task's report.
- [ ] **Step 4: Run** the new file and the dataset export and ZIP import tests — pass.
- [ ] **Step 5: Commit.**

**Acceptance:** the round-trip result per layout is written in the commit message and the ledger.

### Task 6: A machine queues, reports and stops runs a control lab sent

**Files:**
- Create: `server/modellab/fleet/received.py`
- Modify: `server/modellab/fleet/peer_routes.py` (runs routes), `server/modellab/training/routes.py` (`GET /api/runs` and `/api/runs/{id}` gain `sent_by: {"name"} | null` from the received record)
- Test: `server/tests/test_fleet_peer_runs.py`

**Interfaces:**
- Consumes: T3, T4 (`record_environment`), worker's `admit_run`, `check_can_train`, `TrainingWorker.stop`, `RunStore`.
- Produces:
  - `POST /api/fleet/peer/v1/runs` body `{"request_id": hex32, "name": str ≤80, "settings": {GPT fields except dataset_id, tokeniser_id and the refused ones}, "data": {"train": hex64, "validation": hex64, "tokeniser": hex64}}` → `{"run_id": str, "status": str}`.
  - `GET .../runs/{run_id}` → `{"run_id", "status", "step", "total_steps", "error", "losses", "hardware_summary", "environment", "trained_on": {"text_sha256", "tokeniser_sha256", "dataset_private"}}`.
  - `GET .../runs/{run_id}/metrics?after=N` → `{"rows": [...], "next": int, "more": bool}`; same for `hardware`.
  - `POST .../runs/{run_id}/stop` → the run's status after the ordinary stop.
  - `received.record(data_dir, run_id, *, controller, controller_name, request_id, data) -> None`; `received.owner(data_dir, run_id) -> str | None`; `received.find_request(data_dir, controller, request_id) -> str | None`.

- [ ] **Step 1: Write the failing tests:**
  - `test_sent_run_is_queued_with_the_machines_own_ids` (data by identity → local ids; `trained_on` hashes match).
  - `test_resend_with_same_request_id_returns_the_same_run`.
  - `test_refused_settings_fields` (`token_location_id`, `checkpoint_location_id`, `token_read_mode`, unknown field, `kind` other than gpt → 422 with the field named).
  - `test_device_not_on_this_machine_is_refused` (`device: "cuda"` on a CPU-only runner → `device_unavailable`, relayed unchanged).
  - `test_queue_full_is_the_ordinary_refusal` (10 queued → 409 `queue_full`).
  - `test_another_controllers_run_is_invisible` (controller B gets 404 for A's run, for read, metrics and stop).
  - `test_machines_own_run_is_invisible_to_controllers`.
  - `test_metrics_pages_are_bounded` (2,500 rows → 2,000 then 500, `more` flags).
  - `test_stop_of_queued_run_is_immediate`.
  - `test_machines_runs_list_marks_sent_by`.
- [ ] **Step 2: Run** — fails. **Step 3: Implement.** **Step 4: Run** plus `relock.py --check`. **Step 5: Commit.**

**Acceptance:** a sent run is an ordinary run on the machine: its own Runs, Storage and deletion work on it unchanged.

### Task 7: The control lab's signed client and the fake machine

**Files:**
- Create: `server/modellab/fleet/client.py`, `server/modellab/fleet/schemas.py`, `server/tests/fleet_fake_peer.py` (helper: a `ThreadingHTTPServer` with modes)
- Test: `server/tests/test_fleet_client.py`

**Interfaces:**
- Consumes: T1.
- Produces:
  - `parse_address(text: str) -> str` (normalised `http://host:port`; refusals `fleet_address` naming the problem: scheme, path, user, query, fragment, missing port, `https` "not in this release").
  - `class FleetClient(address: str, key: str, controller: str, *, transport: httpx.BaseTransport | None = None)` with `.hello() -> Hello`, `.status() -> Status`, `.have(...) -> Have`, `.put_dataset(...)`, `.put_tokeniser(...)`, `.create_run(...)`, `.run(...)`, `.metrics(run_id, after)`, `.hardware(run_id, after)`, `.stop(run_id)`; each verifies the answer's signature against the expected machine identity (except `hello` at add time, which learns it).
  - `class FleetError(LabError)` codes: `fleet_unreachable` (with `reason`: `refused`, `timeout`, `no_route`, `name_not_found`), `fleet_not_a_lab`, `fleet_access_off`, `fleet_key_rejected`, `fleet_answer_unsigned`, `fleet_identity_changed`, `fleet_clock` (with `difference_s`), `fleet_protocol_mismatch` (with both), `fleet_answer_too_large`, `fleet_answer_invalid`, `fleet_refused` (with the machine's `code`, `message`, `fix`, each cut to 500 characters).
  - `schemas.py` parsers `Hello`, `Status`, `Have`, `RunReport`, `MetricsPage`, `HardwarePage` as frozen dataclasses; reject unknown top-level fields, non-finite numbers, strings over their limit, lists over their limit.
  - Fake peer modes: `good`, `bad_signature`, `unsigned`, `replayed_answer`, `other_identity`, `protocol_2`, `clock_ahead_400`, `oversized`, `slow_drip`, `redirect`, `not_json`, `nan`, `long_strings`, `server_error`, `access_off_404`, `not_a_lab_html`.

- [ ] **Step 1: Write the failing tests:** one per fake mode, asserting the `FleetError` code (and for `redirect`, that the redirect target got no request); `test_parse_address_cases` (table of inputs and results); `test_key_never_in_error_text_or_repr` (all errors and `repr(client)` lack the key); `test_client_reports_clock_difference_in_seconds`; `test_no_proxy_from_environment` (`HTTP_PROXY` set → not used).
- [ ] **Step 2–5:** run, implement (httpx `Client(trust_env=False, follow_redirects=False, timeout=httpx.Timeout(10, connect=3))`, stream answers and stop reading past the cap), run, commit.

**Acceptance:** every answer the control lab uses passes through `schemas.py`.

### Task 8: Add, check and remove machines in the control lab

**Files:**
- Create: `server/modellab/fleet/machines.py`, `server/modellab/fleet/controller_routes.py` (machines part)
- Modify: `server/modellab/app.py` (router, `/api/system` gains `fleet: {"peer": bool, "machine": str, "short_key_id": str | null}`), deletion registry (new kind `fleet-machine`), `server/modellab/reset_data.py` if it names folders
- Test: `server/tests/test_fleet_machines.py`

**Interfaces:**
- Consumes: T7.
- Produces:
  - `POST /api/fleet/machines` body `{"name": str ≤80, "address": str, "key": hex64}` → the machine view (no key); `GET /api/fleet/machines` → stored views, no outbound request; `GET /api/fleet/machines/{machine}/check` (`require_page`) → `{"machine": view, "state": "reachable" | <FleetError code>, "status": Status | null, "checked_at"}`; deletion via `GET/POST /api/deletions/fleet-machine/{machine}`.
  - Machine view: `{"machine", "name", "address", "short_key_id", "protocol", "lab_version", "added_at", "last_heard_at", "last_status"}`.
  - `machines.add(data_dir, name, address, key, hello) -> dict`; `machines.key(data_dir, machine) -> str`; `machines.remember(data_dir, machine, status)`.

- [ ] **Step 1: Write the failing tests:** `test_add_stores_identity_and_key_separately` (key file mode `0600`, JSON has no key); `test_add_answers_without_the_key`; `test_adding_the_same_identity_twice_is_refused`; `test_changed_identity_stops_sending` (fake `other_identity` → check returns `fleet_identity_changed`, and any send route refuses); `test_check_needs_the_labs_own_page` (no `X-Modellab-Page` → 403, fake peer saw no request); `test_list_makes_no_outbound_request` (fake counts zero); `test_cross_site_add_is_refused` (`Sec-Fetch-Site: cross-site` → 403); `test_remove_previews_then_deletes_both_files`; `test_delete_lab_data_removes_fleet_folder`; `test_key_absent_from_every_response_and_event` (add, list, check, remove; scan bodies and the event bus).
- [ ] **Step 2–5:** run, implement, run with `tests/test_cross_site.py tests/test_deletion*.py`, commit.

### Task 9: Send a run with its data, follow it, stop it, keep a copy

**Files:**
- Create: `server/modellab/fleet/send.py`, `server/modellab/fleet/remote_runs.py`, `server/tests/fleet_processes.py` (helper: start `python -m modellab` on a spare port with a temporary data folder and env; refuses 8321 and 8399; waits for `/api/system`; stops on exit; reads the fleet key from the data folder)
- Modify: `server/modellab/fleet/controller_routes.py`
- Test: `server/tests/test_fleet_send.py` (in-process), `server/tests/test_fleet_processes.py` (real processes)

**Interfaces:**
- Consumes: T4–T8.
- Produces:
  - `GET /api/fleet/machines/{machine}/send-preview?run=<local run id>` (`require_page`) → `{"settings", "needs": {"dataset": bool, "tokeniser": bool}, "leaving": [{"what": "dataset"|"tokeniser", "name", "bytes", "passages"?, "private": bool}], "address_kind": "loopback"|"private"|"other", "devices": [str], "lab_versions": {"here", "there"}}`.
  - `POST /api/fleet/machines/{machine}/runs` body `{"run": id, "device": str, "send_data": bool, "confirm_private": bool, "request_id": hex32}` → remote run view. Refusals: `fleet_data_needed` (send_data false but needed), `private_dataset` (private and not confirmed), `fleet_layout_unsupported`, `fleet_kind_unsupported`, and every `FleetError`.
  - `GET /api/fleet/runs` → remote run views (no outbound); `GET /api/fleet/runs/{machine}/{run}/progress?after=N` (`require_page`) → fetches one metrics page and one hardware page, appends them to the copy, returns `{"run": view, "rows": [...], "hardware": [...], "next": {...}, "heard_at"}`; `POST .../stop`; `POST .../check` (re-send by request id when the create answer was lost); `GET .../copy` (no outbound); deletion kind `fleet-remote-run` (forgets the copy only).
  - Remote run view: `{"machine", "machine_name", "run_id", "from_run", "status", "step", "total_steps", "sent_at", "heard_at", "lab_version", "device", "private": bool, "summary": hardware_summary | null}`.

- [ ] **Step 1: Write the failing tests (in-process, two apps joined by `httpx.MockTransport`):**
  - `test_preview_lists_what_would_leave_with_sizes_and_privacy`.
  - `test_nothing_leaves_when_the_machine_has_the_data` (machine already holds the hashes: no PUT made).
  - `test_send_refuses_private_without_confirmation` and `test_tokeniser_of_private_dataset_needs_private_confirmation`.
  - `test_half_failed_send_reports_data_left_on_machine` (dataset accepted, run refused `queue_full`).
  - `test_lost_answer_then_check_finds_the_queued_run` (transport drops the create answer; check returns the same run id; machine has one run).
  - `test_progress_appends_copy_with_fetched_at` and `test_copy_survives_machine_off`.
  - `test_remote_run_never_appears_in_local_runs` (`GET /api/runs` unchanged; Explore and Continue routes 404 for the remote id).
  - `test_remote_runs_do_not_count_as_busy` (`/api/system` `activity.busy` False while a remote run trains).
  - `test_stop_when_unreachable_says_the_run_continues`.
- [ ] **Step 2: Write the failing real-process test** `test_same_tiny_run_on_two_machines` (marked to run in the server suite; about 30 s on CPU): start a control lab and two machines with `fleet_processes`; build the sample dataset and a character tokeniser on the control lab; queue a Tiny run of 40 steps there; add both machines; send to machine 1 with data, to machine 2 with data; follow both by polling `progress` until `finished`; assert each copy has 40 step rows and the same `text_sha256` and `tokeniser_sha256` as the local run; stop a third send while queued and see `stopped`.
- [ ] **Step 3: Run** both files — fail. **Step 4: Implement.** **Step 5: Run** both, plus `relock.py --check`. **Step 6: Commit.**

**Acceptance:** the real-process test passes on the Mac and on GitHub's Linux runner (watch the run after merging).

### Task 10: The Machines screen with every state

**Files:**
- Create: `web/src/features/fleet/api.ts`, `Machines.tsx`, `MachineCard.tsx`, `AddMachine.tsx`, `FleetDiagram.tsx`, `fleet.css`, tests `Machines.test.tsx`, `AddMachine.test.tsx`
- Modify: `web/src/app/routes.tsx` (`/machines`), `web/src/app/nav.ts` (Lab group), `web/src/content/controls/fleet.ts` + `registry/fleet.json` + `index.ts`, `web/src/content/firstUseTerms.ts`, `docs/glossary.md` (Control lab, Fleet, Fleet access, Fleet key, Machine identity, Fleet protocol version, Lab version, Message signature, Nonce, Replay, Clock difference)

**Interfaces:**
- Consumes: T8 routes.
- Produces: `fetchMachines()`, `checkMachine(id)`, `addMachine(body)`; `<MachineCard>` used by T11's send dialog for the chosen machine's summary.

- [ ] **Step 1: Write the failing tests** (Vitest, mocked API): empty state shows the purpose, the diagram, the exact command `MODELLAB_NETWORK=1 MODELLAB_ROOTS=… MODELLAB_FLEET_PEER=1 scripts/start.sh` and **Add a machine**; one test per state of the spec's table (loading, reachable, unreachable with reason, access off, not a lab, key rejected, identity changed, clock differs with seconds, protocol mismatch, lab version differs, refused) asserting its words; checks every 10 s only while `document.visibilityState === "visible"`; the key field is `type="password"`, `autocomplete="off"`, cleared after submit and never stored in `localStorage`/`sessionStorage`; keyboard: the add form submits with Enter and focus moves to the new card; the plain-HTTP warning is visible on the add form.
- [ ] **Step 2–4:** run (fail), implement with `Loading`/`Empty`/`ErrorState`, status tokens with words, run `pnpm test src/features/fleet src/content`, `pnpm typecheck`, `pnpm build`.
- [ ] **Step 5: Browser check** at desktop width and 390 px, both themes, keyboard only (frontend-testing-debugging skill); no page scroll at 390 px.
- [ ] **Step 6: Commit.**

**Acceptance (lab-sf8):** purpose and who before terms; the diagram labels each payload; every state has words and a next step.

### Task 11: Send from a run, the remote run page, remote runs in Runs

**Files:**
- Create: `web/src/features/fleet/SendRun.tsx`, `RemoteRun.tsx`, tests `SendRun.test.tsx`, `RemoteRun.test.tsx`
- Modify: the run page (button **Run these settings on another machine**, shown for `kind: "gpt"` only), the Runs list (section **Sent to other machines**), `web/src/app/routes.tsx` (`/machines/:machine/runs/:run`), controls registry, glossary (Remote run, Copy as fetched)

**Interfaces:**
- Consumes: T9 routes; existing loss chart and status components.

- [ ] **Step 1: Write the failing tests:** the send dialog lists what leaves with sizes and the private box (unticked, required for private, re-asked every time); **Send** is disabled until the data choice is made when data is needed; the half-failed and lost-answer states show their words and **Check**; the remote run page polls every 2 s while visible and unsettled, "stops asking while the page is hidden", slows to 10 s after three failures and shows "last heard <n> s ago"; every number is captioned "reported by <machine> at <time>"; no Explore, Chat, Continue, archive or delete-run controls on a remote run; **Stop** relays the machine's answer or "could not reach … the run continues there"; the Runs section shows the machine name on every row and is absent when there are none.
- [ ] **Step 2–6:** as task 10 (tests fail, implement, run, browser check at 390 px and both themes, commit).

### Task 12: Compare a local and a remote run honestly

**Files:**
- Create: `server/modellab/fleet/compare.py`, `server/tests/test_fleet_compare.py`
- Modify: `web/src/features/runs/CompareRuns.tsx`, `compare.ts`, `CompareRuns.test.tsx`; `/runs/compare?ids=` accepts `m:<machine>:<run>` entries; glossary (Training-step time to a loss, Warm-up)

**Interfaces:**
- Produces: `median_after_warmup(step_rows, skip=10) -> float | None`; `step_time_to_loss(step_rows, eval_rows, target) -> float | None` (sum of `step_duration_s` for steps ≤ the first eval step with `val_loss ≤ target`; `None` if never reached); `GET /api/fleet/compare?ids=...` returning per run `{"source": "here" | machine name, "device", "lab_version" | null, "mean_tokens_per_s", "median_tokens_per_s_after_warmup", "step_time_to_loss", "peak_rss_bytes", "peak_gpu_bytes", "same_settings": bool, "same_data": bool}` and the default target (the higher final validation loss).

- [ ] **Step 1: Write the failing tests:** server: exact values on hand-made rows for both functions (including "never reached" and fewer than 11 steps → `None`); `same_settings` false when anything but `device` differs. Web: machine, device and lab version columns; "not comparable: different kinds of memory" when devices differ; "Lab versions differ" note; the loss note says small differences across devices are expected; the target loss is a labelled number input.
- [ ] **Step 2–6:** as above.

### Task 13: The lesson, the measured example, glossary and docs

**Files:**
- Create: `docs/concepts/a-fleet-of-machines.md`
- Modify: guide catalogue (`web/src/features/guides/guideCatalogue.json`), `docs/running-on-another-machine.md` (fleet access, the SSH-tunnel way to encrypt), `docs/environment-variables.md`, `docs/architecture.md` (fleet section, data folders on both sides), `docs/glossary.md` (any remaining terms), the Machines screen's purpose text links the guide

- [ ] **Step 1:** Run the spec's example on the Mac with three lab processes on spare ports (never 8321 or 8399), temporary data folders, the sample dataset, a character tokeniser, Tiny, 200 steps, seed 0. Record: payload sizes of each numbered arrow, mean and after-warm-up tokens/s, step time to the default target, peak RSS, device, lab version. Keep the commands in the guide's "Check it yourself" disclosure.
- [ ] **Step 2:** Write the guide: who and why; the example; the diagram with the measured payload sizes; the measured table, captioned that both labs ran on the same Mac; how to read each column and what is not comparable; what is not protected and the tunnel; "Check it on your own machines" (Linux with NVIDIA, Raspberry Pi, container: exact commands and what to record) with "not measured yet" rows.
- [ ] **Step 3:** Run `uv run pytest tests/test_docs.py tests/test_guides.py -q` and `pnpm test src/features/guides src/content` — pass.
- [ ] **Step 4: Commit.**

**Acceptance (lab-sf8):** every number in the guide comes from step 1's record; a reviewer can trace each to it.

### Task 14: End-to-end spec

**Files:**
- Create: `e2e/fleet-processes.mjs` (start a machine lab or `server/tests/fleet_fake_peer.py` on a spare port with a temporary data folder; reuse `e2e-port.mjs`'s refusal of 8321 and 8399 and `disposable-data.mjs`), `e2e/fleet.spec.ts`

- [ ] **Step 1: Write the spec:** empty Machines state at desktop and 390 px; add the real machine (key read from its data folder); make the sample dataset, a character tokeniser and a Tiny 40-step run through the API; send with data, follow to finished, compare; private dataset needs the box; fake machine in `protocol_2`, `clock_ahead_400` and `bad_signature` modes shows each state; stop the machine process and see Unreachable; keyboard-only path through add and send; no page scroll at 390 px in both themes.
- [ ] **Step 2: Run** `MODELLAB_E2E_PORT=<spare> pnpm --dir e2e exec playwright test fleet.spec.ts --trace off` — pass.
- [ ] **Step 3: Commit.** Watch the GitHub Linux run after the merge.

### Task 15: Whole-feature review

No code. A second agent reviews the branch against the spec's threat model table row by row (each row: the test that proves it, or a finding), the Global Constraints, the anti-goals, the teaching standard (lab-sf8 acceptance and the measured-values rule), and runs the full gates. Findings are fixed and re-reviewed before release; the ledger lists anything left unreviewed.

## Self-review notes

- Spec coverage: goals 1–2 → T2, T3, T7, T8, T10; goal 3 → T5, T6, T9, T11; goals 4–5 → T6, T9, T11; goal 6 → T4, T12; goal 7 → T3, T7, T10, T12; goal 8 → T10–T13. Threat table rows → T1, T3, T7, T8, T9 tests; reviewed in T15.
- Unverified on one machine (owner's checks, in the guide): real network paths and readable traffic; NVIDIA (with lab-mn5); Raspberry Pi install, fit and clock; a container as a machine; real version differences between checkouts; long runs and a sleeping control lab.
