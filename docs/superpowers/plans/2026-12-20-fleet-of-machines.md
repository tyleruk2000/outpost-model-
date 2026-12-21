# A fleet of machines, first release: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One lab (the control lab) can add other labs (machines) by address and fleet key, see their state, send one ordinary GPT run with its data to a machine, follow and stop it, and compare it with the same run made locally, with the lesson that explains it.

**Architecture:** Each machine started with `MODELLAB_FLEET_PEER=1` serves a small signed API under `/api/fleet/peer/v1/`. The control lab's server holds each machine's key and makes one HMAC-signed request per request from its own page; answers are signed too, bounded and schema-checked. Runs live on the machine that trains them; the control lab keeps a labelled copy of the rows it fetched under `<data>/fleet/`, never in `runs/`.

**Tech Stack:** Python 3.13, FastAPI, httpx 0.29 (already a dependency), standard-library `hmac`/`hashlib`/`secrets`; React and TypeScript web app; Vitest; Playwright.

**Spec:** `docs/superpowers/specs/2026-12-20-fleet-of-machines-design.md` (read it first; the plan argues from it).

Date: 20 December 2026. Epic: lab-166. Nothing here is built. Reviewed on 20 December 2026 by a second agent (security focus); the spec's "The signature" section is now normative and every task below argues from it. **Before task 1 starts, the owner must authorise implementation** (lab-166's notes say "planning only") and answer, or accept the recommendations on, the spec's decisions 1 to 20.

## Global Constraints

- No new dependencies. No TLS. `httpx` clients use `trust_env=False` and `follow_redirects=False`.
- No edit to any file named in `runtime/*/source-hashes.json` (this includes `server/modellab/training/worker.py`, `training/custody.py`, `training/auxiliary.py`, `training/continue_confirmation.py`, `training/gpt2_ownership.py`, `kinds/gpt2_kind.py`, every `fine_tuning/gpt2_*.py` and `qwen_*.py` named there, and `tuning/chat_*.py` named there). `python scripts/relock.py --check` reports every lock unchanged after every task.
- The protocol is exactly the spec's "The signature": field order, alphabets, header names, verification order, which refusals are signed. Do not "improve" it in a task; a change goes back to the spec first.
- Fleet protocol version: `FLEET_PROTOCOL = 1`. Exact equality required.
- Fleet key: 32 random bytes as 64 lowercase hex and a newline in `<data>/fleet-key`, mode `0600`; short key id = first 12 hex of SHA-256 of the 64-character text. Machine identity: 16 random bytes as 32 lowercase hex in `<data>/fleet-machine-id`. **The key is never printed**, logged, returned or sent.
- Time window ±300 s; nonce kept 660 s (monotonic); nonce cache at most 65,536 entries, refuse (`fleet_busy`, 503) when full; nonces admitted only after a good signature and time.
- Client timeouts: connect 3 s, each read 10 s, **total** 15 s per exchange (120 s for an upload). At most 8 outbound fleet requests at once from one control lab (`fleet_busy_here`, 503). Answer caps: per the spec's operation table (`status` 64 KiB, `metrics` page 4 MiB and 2,000 rows, `hardware` page 1 MiB and 2,000 rows, `hello` 16 KiB, others 4 KiB).
- Dataset transfer bounds are those `datasets/formats.py` `checked_archive` already enforces (50,000,000 bytes, 64 MiB expanded, 2,048 entries, 16 MiB a member, ratio 200), reused unchanged, plus an allow-list of the member names `write_export` makes. Tokeniser upload ≤ 8 MiB. Received data needs 1 GiB plus twice its size free on the machine.
- Only `kind: "gpt"`. Refused settings fields on a sent run: `token_location_id`, `checkpoint_location_id`, `token_read_mode`, `trained_on`, the lesson, native, tiny-laboratory and `gpt2_product` markers, and any field the GPT kind does not list.
- Identities and run ids received from a machine are used in a path only after a full match of `^[0-9a-f]{32}$` / `^[0-9a-f]{12}$`. Text received from a machine or a control lab is cut to its limit, has control and bidirectional-override characters removed, and is rendered as React text only (no `dangerouslySetInnerHTML`, no Markdown).
- Errors use the lab's shape `{"error": {"code", "message", "hint"}}` (there is no `fix` field).
- Each finished task adds a row to `docs/superpowers/handoff/2026-12-finish/progress.md` (marked unreviewed until its review row), and no new hand-over folders are made.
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
6. **A request recorded before a machine restarts and replayed after it** (the nonce memory is gone): expected no second run, no changed state. Pinned by `test_every_operation_is_idempotent_across_a_restart` (task 6).
7. **A caller without the key sending a 50 MB body**: expected refusal from the headers alone, nothing read or written, no signed answer. Pinned by `test_unsigned_upload_is_refused_before_the_body_is_read` (task 3).
8. **A hostile machine answering with a run id of `../../x` or an identity that is not hex, or paging forever**: expected `fleet_answer_invalid` and nothing written outside `<data>/fleet/`; the copy stops at its cap. Pinned by the fake modes `bad_run_id`, `bad_identity`, `endless_pages` (tasks 7 and 9).
9. **Adding `http://169.254.169.254:80` or the control lab's own port**: expected refused before any connection. Pinned by `test_address_rules` (task 7).

---

## File structure

Server, new package `server/modellab/fleet/`:

| File | Responsibility |
|---|---|
| `protocol.py` | Constants, canonical request and answer texts, sign and verify, `NonceCache`. Pure, no I/O. |
| `identity.py` | Load or create `fleet-key` and `fleet-machine-id` with the access token's file checks. |
| `peer_auth.py` | ASGI middleware on the machine: verify signed requests under `/api/fleet/peer/`, sign answers, rate-limit failures. |
| `peer_routes.py` | The machine API: hello, status, have (task 3 only). |
| `peer_data_routes.py` | The machine API for data: announce, upload, dataset status, tokeniser (task 5 only). |
| `peer_run_routes.py` | The machine API for runs: create, read, metrics, hardware, stop (task 6 only). |
| `peer_receive.py` | Receiving a dataset export ZIP and a tokeniser, with identity checks. |
| `text.py` | `clean_text(value, limit)`: cut, remove control and bidirectional-override characters. Shared by both sides. |
| `received.py` | `<data>/fleet/received/<run id>.json` records on the machine. |
| `schemas.py` | Strict parsers for every answer the control lab reads (finite numbers, bounded strings, known fields). |
| `client.py` | The control lab's signed httpx client: address parsing, bounds, verification, error mapping. |
| `machines.py` | The control lab's machine store and key store under `<data>/fleet/`. |
| `remote_runs.py` | The control lab's remote run records and copy as fetched. |
| `controller_routes.py` | The control lab's browser API under `/api/fleet/`. |
| `send.py` | The send flow: identities, `have`, confirmations, outbox export, and the page-driven send sequence under `<data>/fleet/sends/`. |
| `addresses.py` | Address parsing, resolution, the refused ranges and the address kind. |
| `compare.py` | Derived comparison measures (median after warm-up, training-step time to a loss). |

Server, modified: `config.py` (fleet setting), `__main__.py` (start-up lines), `app.py` (mount middleware and routers, `fleet` in `/api/system`), `access.py` (exempt the peer prefix from cookie/bearer, nothing else), `training/routes.py`, `tiny/service.py`, `fine_tuning/native.py` (environment record after GPT admission), new `training/environment.py`, `datasets/builds.py` or `datasets/store.py` (a fleet-only entry that builds a dataset from an export folder in the data folder), `datasets/export_routes.py` (a fleet-only entry that writes an export ZIP into `<data>/fleet/outbox/`), `tokenisers/store.py` (`receive_tokeniser`), a new `deletion_fleet_kinds.py` (remove machine, forget remote run), `reset_data.py` (`COLLECTIONS` gains `fleet`).

Web, new `web/src/features/fleet/`: `api.ts`, `Machines.tsx`, `MachineCard.tsx`, `AddMachine.tsx`, `SendRun.tsx`, `RemoteRun.tsx`, `FleetDiagram.tsx`, `fleet.css`; modified `app/routes.tsx`, `app/nav.ts`, `features/runs/RunsList` (section), `features/runs/RunPage` (send button), `features/runs/CompareRuns.tsx` and `compare.ts`, controls registry files.

Tests: `server/tests/fleet_fake_peer.py`, `server/tests/fleet_signing.py` and `server/tests/fleet_processes.py` (helpers, not test files), `server/tests/fleet_vectors.json`, `server/tests/test_fleet_*.py`, `e2e/fleet.spec.ts`, `e2e/fleet-processes.mjs`.

Docs: `docs/concepts/a-fleet-of-machines.md` (guide), `docs/glossary.md`, `docs/CURRENT-STATE.md`, `README.md`, `docs/running-on-another-machine.md`, `docs/environment-variables.md`, `docs/architecture.md`, guide catalogue.

## Order and parallelism

```
T1 protocol ── T2 identity + setting ── T3 peer auth + hello/status/have ─┬─ T5 receive data ─┐
T4 environment record (GPT runs) ─────────────────────────────────────────┴─ T6 peer runs ────┤
T1 ── T7 client, addresses, schemas, fake machine ── T8 machines store/routes ───────────────┴─ T9 send sequence, follow, stop, copy
                                       T10 Machines screen (after T8) ──────────────────────────┐
                                       T11 send dialog + remote run + Runs (after T9 and T10)   │
                                       T12 comparison (after T9) ───────────────────────────────┤
                                       T13 teaching + measured example (after T11, T12)         │
                                       T14 e2e (after T10, T11, T12; beside T13) ── T15 review ─┘
```

Parallel groups, with the files they share:
- {T1, T4}: none shared.
- {T5, T6, T7} once T3 (T6 also needs T4; T7 needs only T1): each owns its own route module (`peer_data_routes.py`, `peer_run_routes.py`); both T5 and T6 add one `include_router` line to `server/modellab/fleet/peer_mount.py`, which T3 creates. T6 edits `training/routes.py` after T4 has merged.
- {T9, T10}: none shared (T9 is server only, T10 web only).
- {T11, T12} once T9 and T10: both add terms to `docs/glossary.md` and `web/src/content/firstUseTerms.ts`; merge the second by hand, keeping alphabetical order. T11 owns `web/src/app/routes.tsx` changes; T12 owns `CompareRuns.tsx` and `compare.ts`.
- {T13, T14}: T13 edits docs only, T14 `e2e/` only.

## Tickets to create (children of lab-166)

| Task | Ticket title | Size |
|---|---|---|
| T1 | Fleet: signed message protocol with replay protection | S |
| T2 | Fleet: machine identity, fleet key and the start-up setting | S |
| T3 | Fleet: machine API authentication, hello, status and have | M |
| T4 | Record each GPT run's lab and torch versions when it is queued | S |
| T5 | Fleet: a machine receives a dataset export and a tokeniser by identity | L |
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
- Create: `server/modellab/fleet/__init__.py`, `server/modellab/fleet/protocol.py`, `server/modellab/fleet/text.py`
- Test: `server/tests/test_fleet_protocol.py`, `server/tests/fleet_vectors.json`

**Interfaces:**
- Produces:
  - `FLEET_PROTOCOL: int = 1`; `PEER_PREFIX = "/api/fleet/peer/v1/"`; `TIME_WINDOW_S = 300`; `NONCE_TTL_S = 660`; `NONCE_CAPACITY = 65_536`.
  - Header names (lower case): `H_PROTOCOL = "x-modellab-fleet-protocol"`, `H_KEY = "x-modellab-fleet-key"`, `H_CONTROLLER = "x-modellab-fleet-controller"`, `H_TIME = "x-modellab-fleet-time"`, `H_NONCE = "x-modellab-fleet-nonce"`, `H_BODY = "x-modellab-fleet-body"`, `H_SIGNATURE = "x-modellab-fleet-signature"`, `H_MACHINE = "x-modellab-fleet-machine"`.
  - Patterns, compiled with `re.fullmatch` semantics (never `match`, never `$` that allows a trailing newline: use `\Z` or `fullmatch`): `KEY_TEXT` `[0-9a-f]{64}`, `SHORT_ID` `[0-9a-f]{12}`, `IDENTITY` `[0-9a-f]{32}`, `NONCE` `[0-9a-f]{32}`, `TIME` `0|[1-9][0-9]{0,11}`, `HEX64` `[0-9a-f]{64}`, `PATH` `/api/fleet/peer/v1/[a-z0-9]+(/[a-z0-9-]+)*`, `QUERY` empty or `[a-z_]{1,32}=[0-9a-f]{1,64}(&[a-z_]{1,32}=[0-9a-f]{1,64})*` with no key twice, `RUN_ID` `[0-9a-f]{12}`.
  - `short_key_id(key_text: str) -> str`
  - `body_hash(body: bytes) -> str`
  - `request_text(*, method: str, host: str, path: str, query: str, time: str, nonce: str, controller: str, body_sha256: str) -> bytes`: checks every field against its pattern (method in `GET`/`POST`/`PUT`; host non-empty printable ASCII without spaces) and raises `ValueError` otherwise; joins the ten fields of the spec with `b"\n"`. Time is passed as the header **text**.
  - `answer_text(*, machine: str, controller: str, nonce: str, request_signature: str, status: int, body_sha256: str) -> bytes`: the eight fields; status written `f"{status:03d}"`, 100–599 only.
  - `sign(key_text: str, text: bytes) -> str` (64 hex); `verify(key_text: str, text: bytes, signature: str) -> bool` (`False` unless `signature` fully matches `HEX64`; then `hmac.compare_digest` on the two ASCII strings).
  - `new_nonce() -> str` (`secrets.token_hex(16)`).
  - `class NonceCache(capacity=NONCE_CAPACITY, ttl=NONCE_TTL_S, clock=time.monotonic)`: `.admit(nonce: str) -> Literal["new", "seen", "full"]`; thread-safe (a lock); expired entries are dropped before the capacity test.
  - `check_time(sent: int, now: int) -> int | None` (the signed difference `sent - now` when `abs(...) > 300`, else `None`).
  - `text.clean_text(value: str, limit: int) -> str`: removes Unicode categories `Cc` and `Cf` (this covers the bidirectional overrides U+202A–U+202E and U+2066–U+2069, and zero-width characters), and (review of 21 December) `Cs`, `Cn`, `Zl` and `Zp`; keeps at most 8 combining marks in a row; then cuts to `limit` characters. A name may come out empty: callers decide what to show then.

- [ ] **Step 1: Write the failing tests** (`fleet_vectors.json` holds the spec's three vectors as a list of `{"name", "key", "kind": "request"|"answer", "fields": {...the keyword arguments above...}, "body_hex", "text_hex", "signature"}`; the test computes `body_sha256` from `body_hex` and checks text and signature):

```python
VECTORS = json.loads((Path(__file__).parent / "fleet_vectors.json").read_text())
KEY = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"

@pytest.mark.parametrize("vector", VECTORS, ids=lambda v: v["name"])
def test_vectors(vector):
    fields = {**vector["fields"], "body_sha256": body_hash(bytes.fromhex(vector["body_hex"]))}
    text = (request_text if vector["kind"] == "request" else answer_text)(**fields)
    assert text.hex() == vector["text_hex"]
    assert sign(vector["key"], text) == vector["signature"]

def test_vector_a_signature_is_the_spec_value():
    text = request_text(method="POST", host="192.168.1.20:8321", path="/api/fleet/peer/v1/hello", query="",
                        time="1766232000", nonce="0123456789abcdef0123456789abcdef", controller="c0" * 16,
                        body_sha256=body_hash(b'{"controller_name":"Laptop"}'))
    assert sign(KEY, text) == "c2c19e66e0cd26d8e078c8e5a077a9b9bc868c7aa813dcfa01c16078438b7063"

def test_short_key_id(): assert short_key_id(KEY) == "6c86c6aac5fb"
def test_any_changed_field_fails_verification(): ...  # parametrised over every request_text and answer_text argument
def test_request_signature_never_verifies_as_answer(): ...  # same key: sign a request text, verify against every answer text built from its fields → False
def test_fields_with_newline_or_wrong_alphabet_are_refused(): ...  # "\n" in host, "%2F" in path, "A" in nonce, "01" as time, query "a=1&a=2", query "name=Laptop" → ValueError
def test_patterns_do_not_accept_a_trailing_newline(): ...  # "ab"*16 + "\n" is not a nonce
def test_verify_rejects_malformed_signature(): ...    # "", "zz"*32, 63 hex, upper-case → False, no exception
def test_nonce_seen_twice_within_ttl_is_seen(): ...   # "new" then "seen"
def test_nonce_expires_after_ttl(): ...               # fake clock +661 → "new"
def test_full_cache_refuses_rather_than_evicts(): ... # capacity 2: new,new,"full"; after ttl: "new"
def test_time_window(): assert check_time(1000, 1300) is None and check_time(1301, 1000) == 301 and check_time(1000, 1301) == -301
def test_clean_text_removes_controls_and_bidi(): assert clean_text("a‮b\nc​d", 80) == "abcd"
```

- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_fleet_protocol.py -q` — expected: fails on import.
- [ ] **Step 3: Implement** `protocol.py` and `text.py` as the Interfaces block says.
- [ ] **Step 4: Run** the same command — expected: all pass.
- [ ] **Step 5: Commit** `git add server/modellab/fleet/__init__.py server/modellab/fleet/protocol.py server/modellab/fleet/text.py server/tests/test_fleet_protocol.py server/tests/fleet_vectors.json`.

**Acceptance:** the three vectors of the spec pass from the JSON file alone; no I/O in the module.

### Task 2: Machine identity, fleet key and the start-up setting

**Files:**
- Create: `server/modellab/fleet/identity.py`
- Modify: `server/modellab/config.py` (`Network` gains `fleet_peer: bool = False`; `network_settings()` reads `MODELLAB_FLEET_PEER`), `server/modellab/__main__.py` (start-up lines), `docs/environment-variables.md`
- Test: `server/tests/test_fleet_identity.py`, additions to `server/tests/test_container_config.py` or the existing network settings tests

**Interfaces:**
- Consumes: `protocol.short_key_id`.
- Produces: `load_fleet_key(data_dir: Path) -> tuple[str, bool]` (key text, newly made; creates when absent); `machine_identity(data_dir: Path) -> str` (creates on first call; used by the machine at start and by the control lab at its first add); `Network.fleet_peer`.

- [ ] **Step 1: Write the failing tests**
  - `test_fleet_key_is_made_once_with_owner_only_mode`: first call makes a 64-hex key plus newline, mode `0o600`, `newly made is True`; second call returns the same key and `False`; two concurrent first calls end with one key (exclusive rename, as `load_token`).
  - `test_fleet_key_with_wrong_mode_owner_or_size_is_refused`: chmod 0644 → `LabError` code `unsafe_fleet_key`; 63 characters → same; upper-case hex → same; a symlink in its place → same.
  - `test_machine_identity_is_stable_32_hex` and the same file checks for it.
  - `test_fleet_peer_setting`: `MODELLAB_FLEET_PEER` unset or `"0"` → False; `"1"` → True; `"yes"` → `LabError` `bad_fleet_peer` (fail closed, as `MODELLAB_REQUIRE_ACCESS_TOKEN`).
  - `test_fleet_peer_follows_the_existing_bind_rules`: `MODELLAB_FLEET_PEER=1` with `MODELLAB_BIND=192.168.1.20` and no network mode → the existing `bad_bind`; with loopback → allowed; with `MODELLAB_CONTAINER=1` and `0.0.0.0` → allowed; with network mode → allowed. (No new bind rule: fleet access adds nothing to where the lab may listen.)
  - `test_start_up_never_prints_the_key` (capture `main()` output with a stubbed `LabServer.run` and `launch_runner`): first and later starts print the key's path, `cat <path>`, the short id and the identity; the 64-hex key text never appears in stdout or stderr. With the access token off the message adds "Browser access is open; the fleet key protects only the machine API."
  - `test_no_fleet_file_without_the_setting`: a start without `MODELLAB_FLEET_PEER=1` creates neither file.
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_fleet_identity.py -q` — fails.
- [ ] **Step 3: Implement.** Follow `access.load_token`'s pattern (anchored `Folder`, `xb` with `0o600`, fsync, `rename_exclusive`, re-open and check owner, mode and size); share a helper only if `access.py` keeps its behaviour and its tests pass unchanged. Load the key in `create_app` only when `network.fleet_peer` (store `app.state.fleet = FleetPeer(key, machine)`), so a bad key file stops the start with its message, as a bad token does.
- [ ] **Step 4: Run** the new tests and `tests/test_access.py tests/test_container_config.py` — all pass.
- [ ] **Step 5: Commit** with explicit paths (`server/modellab/fleet/identity.py`, `server/modellab/config.py`, `server/modellab/__main__.py`, `server/modellab/app.py`, `docs/environment-variables.md`, the test files).

**Acceptance:** fleet access is off by default; a machine creates its files only with `MODELLAB_FLEET_PEER=1` (the control lab creates its identity at its first add, task 8); the key text never reaches the terminal.

### Task 3: Machine API authentication, hello, status and have

**Files:**
- Create: `server/modellab/fleet/peer_auth.py`, `server/modellab/fleet/peer_routes.py` (hello, status, have only), `server/modellab/fleet/peer_mount.py` (`include_peer_routes(app)`, one `include_router` line per peer route module; tasks 5 and 6 each add one line), `server/tests/fleet_signing.py` (test helper: build and sign a request, check an answer)
- Modify: `server/modellab/app.py` (add the middleware and routes when `network.fleet_peer`), `server/modellab/access.py` (exempt `PEER_PREFIX` from the credential check only, when fleet access is on)
- Test: `server/tests/test_fleet_peer_auth.py`, update `server/tests/test_access.py::test_remote_protection_covers_the_registered_route_table`

**Interfaces:**
- Consumes: T1, T2.
- Produces:
  - `FleetPeerMiddleware(app, *, key: str, machine: str, nonces: NonceCache, limiter: FailureLimiter, caps: dict[str, int])`: for paths under `/api/fleet/peer/`, verifies **in the spec's order** (syntax and caps → protocol → key id → signature → time → nonce → body hash), refusing at steps 1–4 unsigned and from step 5 signed; puts the controller id in `scope["state"]["fleet_controller"]`; buffers the route's answer up to its cap, adds the four answer headers and `Content-Length`, and signs it. An answer over its cap becomes a signed `500 fleet_answer_too_large` (a bug on the machine). Never reads a byte of the body before the spec's step 7 (after signature, time and nonce).
  - `FailureLimiter`: a small class in `peer_auth.py` with `access.WINDOW_SECONDS`, `ATTEMPTS`, `TRACKED_PEERS`, `DELAY_SECONDS`, `LOCKED_DELAY_FACTOR` imported from `access.py` (the `Access` class cannot be reused: it loads the access token); loopback is never limited.
  - Refusal codes, shape `{"error": {"code", "message", "hint"}}` plus the named extra field: unsigned `fleet_signature` (401), `fleet_key_rejected` (401), `fleet_too_large` (413), `fleet_protocol_mismatch` (409, `machine_protocol`); signed `fleet_clock` (401, `machine_time`), `fleet_replay` (401), `fleet_busy` (503), `fleet_body_mismatch` (400).
  - `POST /api/fleet/peer/v1/hello` body `{"controller_name": str}` → `{"machine": str, "name": str, "protocol": 1, "lab_version": str, "torch_version": str, "operating_system": str, "container": bool, "devices": [str], "memory_bytes": int, "free_disk_bytes": int, "max_dataset_bytes": int, "queue_room": int, "kinds": ["gpt"], "time": int}` (no `data_dir`, no `roots`).
  - `GET /api/fleet/peer/v1/status` → `{"time", "free_disk_bytes", "memory_bytes", "devices", "queued": int, "active": null | {"kind", "status", "step", "total_steps", "device", "sent_by_you": bool, "run_id": str | null}}` (`run_id` only when `sent_by_you`; until task 6 `sent_by_you` is always False).
  - `POST /api/fleet/peer/v1/have` body `{"pairs": [{"train": hex64, "validation": hex64, "tokeniser": hex64}]}` (1–16) → `{"pairs": [{"dataset": bool, "tokeniser": bool}]}`, where `tokeniser` is true only for a ready tokeniser of that hash whose `dataset_id` is the ready dataset with those split hashes.

- [ ] **Step 1: Write the failing tests** (in-process `TestClient` on an app with `fleet_peer=True`, signing with `fleet_signing.py`):
  - `test_unsigned_request_is_refused_and_answer_is_unsigned` (401 `fleet_signature`, no `x-modellab-fleet-signature` header).
  - `test_signed_hello_answers_with_identity_and_signed_answer` (verify the answer with `answer_text`, the request's nonce and signature).
  - `test_answer_signature_binds_the_request` (an answer verified against another request's nonce or signature fails).
  - `test_replayed_request_is_refused` (same headers twice → second 401 `fleet_replay`, signed).
  - `test_clock_refusal_is_signed_and_names_the_difference` (time −400 s → 401 `fleet_clock`, signed, `machine_time` present).
  - `test_bad_signature_with_bad_time_gets_no_signed_answer` (no oracle: unsigned 401 `fleet_signature`, nonce not admitted, so the same nonce with a good signature is then accepted).
  - `test_protocol_two_is_refused_with_machine_protocol` (unsigned).
  - `test_wrong_key_id_is_key_rejected` (unsigned 401 `fleet_key_rejected`).
  - `test_changed_body_fails` (sign `{}` send `{"a":1}` → signed 400 `fleet_body_mismatch`).
  - `test_unsigned_upload_is_refused_before_the_body_is_read` (a receive callable that counts `http.request` messages sees none; nothing in the data folder changes).
  - `test_chunked_or_oversized_requests_are_refused` (`Transfer-Encoding: chunked` → 401; `Content-Length` over the route cap → 413).
  - `test_duplicate_or_malformed_headers_are_refused` (two nonce headers; a nonce with a trailing newline; upper-case hex; `%2F` in the path; `after=01`; `a=1&a=2`).
  - `test_loopback_does_not_bypass_signature` (TestClient's peer is loopback; unsigned still 401).
  - `test_cookie_or_bearer_does_not_open_peer_routes` (valid access cookie or bearer, no signature → 401).
  - `test_data_folder_check_still_runs_for_peer_routes` (move the data folder's identity as the existing `path_not_allowed` tests do → a signed request is refused with `path_not_allowed`: the access exemption skips only the credential, not `verify(binding)`).
  - `test_peer_routes_are_404_when_fleet_access_is_off`.
  - `test_access_token_still_guards_everything_else_with_fleet_on` (an ordinary `/api/runs` from a non-loopback peer without the token → 401 `access_required`).
  - `test_host_and_cross_site_checks_still_apply` (a signed request with a Host not allowed → 400 `bad_host`).
  - `test_hello_and_status_hide_data_dir_roots_and_own_run_names` (an active local run: no `run_id`, no dataset name, `sent_by_you` False; no `data_dir` or `roots` key).
  - `test_have_is_per_pair_and_in_order` (a tokeniser of the right hash on another dataset → `tokeniser: false`).
  - `test_failed_signatures_are_rate_limited_per_address` (send from a non-loopback client address, `TestClient(app, client=("192.168.1.5", 50000))`; after `ATTEMPTS` failures the refusal waits `DELAY_SECONDS * LOCKED_DELAY_FACTOR`, and a right signature is still accepted).
  - `test_nonce_cache_full_refuses_with_busy` (capacity patched to 2).
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_fleet_peer_auth.py -q` — fails.
- [ ] **Step 3: Implement.** Add the middleware so it sits inside `TrustedHostMiddleware` (Host and cross-site checks still apply) and outside `AccessMiddleware`: in `_build_app`, `add_middleware` it after `AccessMiddleware` and before `TrustedHostMiddleware` (the last added is the outermost). It passes verified requests inward, so `AccessMiddleware` and `ResetMiddleware` still see them. The exemption in `access.py`: in `AccessMiddleware.authenticated`, `return True` for a path starting with `PEER_PREFIX` when fleet access is on; `verify(self.binding)` still runs after it. Nothing else in `access.py` changes. `have` looks up ready datasets by `split_text_sha256` and ready tokenisers by `tokeniser_sha256()` with their `dataset_id`.
- [ ] **Step 4: Run** the new file plus `tests/test_access.py tests/test_hosts.py tests/test_cross_site.py` — all pass.
- [ ] **Step 5: Commit.**

**Acceptance:** with fleet access on, no existing access, host or origin test changes its expectation.

### Task 4: Record each GPT run's environment when it is queued

**Files:**
- Create: `server/modellab/training/environment.py`, `server/modellab/version.py` (move `software_version()` out of `app.py`, re-exported there so existing imports keep working)
- Modify: `server/modellab/training/routes.py` (after `_admit_run`'s `admit_run`, when the kind is `gpt`; after the experiment's `create_runs` at about line 417, for each GPT run), `server/modellab/tiny/service.py` and `server/modellab/fine_tuning/native.py` (after their `create_runs`), `server/modellab/training/runs.py` docstring (file list), `docs/architecture.md` (data folder tree)
- Test: `server/tests/test_run_environment.py`

**Interfaces:**
- Produces: `record_environment(data_dir: Path, run_id: str, *, machine: str, threads: int) -> dict | None` writing `runs/<id>/environment.json` = `{"version": 1, "lab_version", "fleet_protocol", "torch_version", "python_version", "operating_system", "machine", "devices", "threads", "recorded_at", "when": "admitted"}` (temporary name, fsync, rename; any `OSError` is logged and returns `None`); `read_environment(data_dir, run_id) -> dict | None` (bounded read, 16 KiB; anything unreadable is `None`); `GET /api/runs/{id}` gains `environment` (`null` when absent).

- [ ] **Step 1: Write the failing tests:** `test_new_gpt_run_has_environment_when_admitted` (POST `/api/runs` with the trained fixture's inputs, file exists, `lab_version == software_version()`); `test_experiment_lesson_and_tiny_runs_have_environment`; `test_other_kinds_get_no_environment_file` (an embedding run: no file); `test_config_and_status_are_unchanged_by_the_record` (bytes of `config.json` equal to those of a run admitted with recording patched off, apart from id and times; `trained_on` identical); `test_old_run_without_file_reports_null`; `test_environment_write_failure_does_not_lose_the_run` (make the write raise; run still queued, `environment` null, warning logged).
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_run_environment.py -q` — fails.
- [ ] **Step 3: Implement.** `available_devices()` from `config.py`; threads from `app.state.threads`.
- [ ] **Step 4: Run** the new file, `tests/test_runs*.py tests/test_experiments*.py tests/test_tiny*.py`, the storage, archive, deletion and retention tests that read run folders (`grep -l "runs/" tests/test_storage*.py tests/test_deletion*.py tests/test_retention*.py`), plus `python scripts/relock.py --check` — unchanged.
- [ ] **Step 5: Commit** with explicit paths.

**Acceptance:** no locked file edited; no kind other than `gpt` gets the file; deletion, archive and retention of a run still pass their tests (the file is inside the run folder).

### Task 5: A machine receives a dataset export and a tokeniser

**Files:**
- Create: `server/modellab/fleet/peer_receive.py`, `server/modellab/fleet/peer_data_routes.py`
- Modify: `server/modellab/fleet/peer_mount.py` (one line), `server/modellab/datasets/builds.py` or `datasets/store.py` (a fleet-only function `build_received_export(data_dir, folder, *, name, received_from) -> DatasetInfo` that starts the ordinary asynchronous build from an export folder **inside** the data folder; it is not reachable from `check_sources` or any browser route, so `_check_local_source` keeps refusing such folders for everyone else), `server/modellab/tokenisers/store.py` (`receive_tokeniser(data_dir, raw: bytes, *, dataset_id) -> TokeniserInfo`: loads the bytes with the lab's own reader, takes type and vocabulary size from the loaded file, writes a ready tokeniser through the store's own staging; returns an existing one of the same hash on the same dataset)
- Test: `server/tests/test_fleet_receive.py`

**Interfaces:**
- Consumes: T3 middleware and `fleet_signing.py`; `datasets/export.py` `write_export` (in tests, to make real exports), `datasets/export_read.py` `read_export` (through the ordinary build), `datasets/formats.py` `checked_archive` and `member_chunks` (reused unchanged: do not write a second ZIP reader).
- Produces (shapes as in the spec's operation table):
  - `POST /api/fleet/peer/v1/datasets` → `{"dataset_id", "status": "ready"}` or `{"upload": hex32}`; refusals `fleet_data_too_large` (413, both sizes), `disk_low` (507, the worker's existing code and wording style).
  - `PUT /api/fleet/peer/v1/datasets/{upload}` (body cap 50,000,000) → `202 {"dataset_id", "status": "building"}`; refusals `fleet_upload_unknown` (404, unknown or expired upload or another controller's), `invalid_archive` (the archive checks' own refusal), `fleet_export_names` (a member name outside the allow-list, a directory other than `data/`, a duplicate), `fleet_private_differs` (marker's `private` ≠ announced).
  - `GET /api/fleet/peer/v1/datasets/{dataset_id}` → `{"status": "building"|"ready"|"failed"|"refused", "error", "train", "validation"}`; after the build is ready the machine compares the hashes **once**, and a mismatch deletes the dataset through the ordinary deletion code and reports `refused` with `fleet_data_mismatch`.
  - `PUT /api/fleet/peer/v1/tokenisers?tokeniser=&train=&validation=` (query keys in that order, each 64 hex, read with `protocol.parse_query`; body cap 8 MiB) → `{"tokeniser_id"}`; refusals `fleet_tokeniser_mismatch` (bytes hash differently), `fleet_dataset_missing` (no ready dataset with those hashes), `fleet_tokeniser_invalid` (does not load).
  - Received datasets keep the export's `private` and record `received_from: {"controller", "controller_name", "at"}` in their manifest's provenance (`clean_text` on the name); the machine's Datasets screen shows "Received from <name>".
  - Staging: `<data>/fleet/incoming/<upload>/` (`0700`), the ZIP streamed to `upload.zip` there, unpacked by member allow-list into `export/`; removed after the build has read it, on any refusal, when the upload expires (600 s), and at start-up.

- [ ] **Step 1: Write the failing tests:**
  - `test_export_then_receive_keeps_split_hashes` parametrised over every layout the export supports (format 2 records; format 1 `train.txt`/`val.txt`; a converted dataset; a dataset from a linked folder source; a cleaned dataset; a dataset with `stored_split_rows`): export on lab A as ZIP with `write_export(zipped=True)`, announce and upload to lab B, wait for `ready`, `text_sha256` of both splits equal. Record the result per layout.
  - `test_mismatched_text_is_refused_and_removed` (a real export whose text was edited before zipping, announced with the original hashes → `refused` `fleet_data_mismatch`, no dataset left on B, no staging left).
  - `test_archive_bounds_and_names_apply` (expanded > 64 MiB, a member > 16 MiB, ratio > 200, `../` and absolute names, a symlink entry, an unexpected file name, a duplicate name → refused, nothing left).
  - `test_received_private_dataset_stays_private` and `test_private_flag_must_match_the_announcement`.
  - `test_announcing_a_held_identity_uploads_nothing` (no second copy).
  - `test_upload_is_only_for_its_controller_and_expires` (another controller id → 404; after 600 s with a fake clock → 404 and staging gone).
  - `test_disk_room_is_checked_before_writing` (free disk patched below 1 GiB + 2 × bytes → 507 before any byte is written).
  - `test_tokeniser_bytes_must_hash_as_stated`, `test_tokeniser_needs_its_dataset_first`, `test_tokeniser_that_does_not_load_is_refused`, `test_tokeniser_type_and_size_come_from_the_file`.
  - `test_receiving_twice_is_idempotent` (the same announce, upload and tokeniser twice: one dataset, one tokeniser).
  - `test_browser_dataset_form_still_refuses_folders_in_the_data_folder` (the existing `source_contains_data` test still passes; the fleet entry is not reachable from `POST /api/datasets`).
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_fleet_receive.py -q` — fails.
- [ ] **Step 3: Implement.** If a layout cannot round-trip, do not change the export: make the control lab refuse that layout before sending (`fleet_layout_unsupported`, task 9) and write which layouts in the task's ledger row.
- [ ] **Step 4: Run** the new file and the dataset export, export import, build and ZIP import tests (`tests/test_dataset_export*.py tests/test_archive_uploads*.py tests/test_dataset_build*.py` or their current names) — pass; `python scripts/relock.py --check` — unchanged.
- [ ] **Step 5: Commit** with explicit paths.

**Acceptance:** the round-trip result per layout is written in the commit message and the ledger; nothing from an upload remains on the machine after any refusal.

### Task 6: A machine queues, reports and stops runs a control lab sent

**Files:**
- Create: `server/modellab/fleet/received.py`, `server/modellab/fleet/peer_run_routes.py`
- Modify: `server/modellab/fleet/peer_mount.py` (one line), `server/modellab/fleet/peer_routes.py` (`status` fills `sent_by_you` and `run_id`), `server/modellab/training/routes.py` (`GET /api/runs` and `/api/runs/{id}` gain `sent_by: {"name"} | null` from the received record), `web/src/api/types.ts` or wherever `RunInfo` is typed (the optional field), the Runs list and run header (the words "Sent by <name>")
- Test: `server/tests/test_fleet_peer_runs.py`, the Runs list test

**Interfaces:**
- Consumes: T3, T4 (`record_environment`); `TrainingWorker.check_queue_room`, `check_can_train`, `TrainingWorker.create_runs` with `NewRun(..., run_id=...)`, `TrainingWorker.stop`, `RunStore` (none edited). Not `admit_run`: it cannot take a run id.
- Produces:
  - `POST /api/fleet/peer/v1/runs` body `{"request_id": hex32, "name": str ≤80, "controller_name": str ≤80, "settings": {GPT fields except dataset_id, tokeniser_id and the refused ones}, "data": {"train": hex64, "validation": hex64, "tokeniser": hex64}}` → `{"run_id": str, "status": str}`, admitted by the spec's three steps (request record first, chosen run id, then the run, then the run record).
  - `GET .../runs/{run_id}` → `{"run_id", "status", "step", "total_steps", "error", "losses", "hardware_summary", "environment", "trained_on": {"text_sha256", "tokeniser_sha256", "dataset_private"}}`.
  - `GET .../runs/{run_id}/metrics?after=N` → `{"rows": [...], "next": N + len(rows), "more": bool}` (≤ 2,000 rows and ≤ 4 MiB of rows); same for `hardware` (≤ 2,000 rows and ≤ 1 MiB).
  - `POST .../runs/{run_id}/stop` → the run's status after the ordinary stop (a settled run unchanged).
  - `received.admit(data_dir, worker, *, controller, controller_name, request_id, name, config) -> RunInfo` (the lock and the three steps); `received.owner(data_dir, run_id) -> str | None`; refusals `fleet_not_yours` (404), `fleet_run_deleted` (410).

- [ ] **Step 1: Write the failing tests:**
  - `test_sent_run_is_queued_with_the_machines_own_ids` (data by identity → local ids; `trained_on` hashes match; environment recorded).
  - `test_resend_with_same_request_id_returns_the_same_run` (also two concurrent requests with one id: one run).
  - `test_crash_between_record_and_run_is_finished_on_retry` (patch `create_runs` to raise after the request record: the retry makes the run with the recorded id; and with the run already made: the retry answers it).
  - `test_every_operation_is_idempotent_across_a_restart` (record a signed `POST runs` and `POST .../stop`; rebuild the app from the same data folder, which empties the nonce cache; replay each within 300 s: one run, still stopped). Task 5's `test_receiving_twice_is_idempotent` covers data the same way.
  - `test_refused_request_answers_the_same_refusal_on_retry`.
  - `test_refused_settings_fields` (`token_location_id`, `checkpoint_location_id`, `token_read_mode`, `trained_on`, the lesson, native, tiny-laboratory and `gpt2_product` markers, an unknown field, a kind other than gpt → 422 with the field named).
  - `test_device_not_on_this_machine_is_refused` (`device: "cuda"` on a CPU-only runner → `device_unavailable`, relayed unchanged).
  - `test_queue_full_is_the_ordinary_refusal` (10 queued → 409 `queue_full`).
  - `test_another_controllers_run_is_invisible` (controller B gets 404 for A's run, for read, metrics, hardware and stop).
  - `test_machines_own_run_is_invisible_to_controllers`.
  - `test_deleted_run_answers_gone` (the machine's person deletes it → 410 on read and on a resend of its request id).
  - `test_metrics_pages_are_bounded` (2,500 rows → 2,000 then 500, `more` flags; `after` beyond the end → no rows, `more` false).
  - `test_stop_of_queued_run_is_immediate` and `test_stop_of_settled_run_changes_nothing`.
  - `test_names_are_cleaned` (a name with U+202E and a newline is stored without them).
  - `test_machines_runs_list_marks_sent_by` (server and the web Runs list).
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_fleet_peer_runs.py -q` — fails.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new file, `tests/test_runs*.py`, `pnpm test src/features/runs`, and `python scripts/relock.py --check` — unchanged.
- [ ] **Step 5: Commit** with explicit paths.

**Acceptance:** a sent run is an ordinary run on the machine: its own Runs, Storage, retention and deletion work on it unchanged.

### Task 7: The control lab's signed client, address rules and the fake machine

**Files:**
- Create: `server/modellab/fleet/client.py`, `server/modellab/fleet/schemas.py`, `server/modellab/fleet/addresses.py`, `server/tests/fleet_fake_peer.py` (helper, not a test file: a `ThreadingHTTPServer` on `127.0.0.1` port 0 that signs with a known key, with modes)
- Test: `server/tests/test_fleet_client.py`, `server/tests/test_fleet_addresses.py`

**Interfaces:**
- Consumes: T1.
- Produces:
  - `addresses.parse_address(text: str) -> Address(name: str, port: int)` (refusals `fleet_address` naming the problem: scheme, path, user, query, fragment, missing port, a name that is not a host name or IP literal, `https` "not in this release").
  - `addresses.resolve(address, *, own_port: int) -> ResolvedAddress(ip, kind: "loopback"|"private"|"other")`: `socket.getaddrinfo` once per exchange; refuses (`fleet_address_refused`, naming the rule) link-local (`169.254.0.0/16`, `fe80::/10`), multicast, unspecified, broadcast and IPv4-mapped forms of them, and `own_port` on a loopback address or on any of this computer's own addresses (`psutil.net_if_addrs`); kind as in the spec (Tailscale's `100.64.0.0/10` is "private").
  - `class FleetClient(address: Address, key: str, controller: str, *, machine: str | None, own_port: int, transport: httpx.BaseTransport | None = None)` with `.hello(controller_name) -> Hello`, `.status() -> Status`, `.have(pairs) -> Have`, `.announce_dataset(...)`, `.upload_dataset(upload, path)`, `.dataset_status(dataset_id)`, `.put_tokeniser(tokeniser: str, train: str, validation: str, raw: bytes)` (query `tokeniser=&train=&validation=`), `.create_run(...)`, `.run(run_id)`, `.metrics(run_id, after)`, `.hardware(run_id, after)`, `.stop(run_id)`. Each exchange: resolve and check the address; connect to the checked IP with `Host: <name>:<port>` set explicitly (signed as sent); verify the answer's four headers, body hash and signature against the pinned `machine` (at add time `machine=None` and `hello`'s body supplies it, which must match `^[0-9a-f]{32}$`).
  - A module semaphore of 8 outbound exchanges (`fleet_busy_here`, 503, when none is free within 1 s).
  - `class FleetError(LabError)` codes: `fleet_unreachable` (with `reason`: `refused`, `timeout`, `no_route`, `name_not_found`), `fleet_not_a_lab`, `fleet_access_off`, `fleet_key_rejected`, `fleet_answer_unsigned`, `fleet_identity_changed`, `fleet_clock` (with `difference_s`), `fleet_protocol_mismatch` (with both, the machine's marked unverified), `fleet_answer_too_large`, `fleet_answer_invalid`, `fleet_refused` (with the machine's `code` matching `^[a-z_]{1,64}$` and its `message` and `hint` through `clean_text(…, 300)`), `fleet_address`, `fleet_address_refused`, `fleet_busy_here`.
  - `schemas.py` parsers `Hello`, `Status`, `Have`, `DatasetStatus`, `RunReport`, `MetricsPage`, `HardwarePage` as frozen dataclasses; reject unknown top-level fields, non-finite numbers (parse with `parse_constant` refusing `NaN`/`Infinity`), integers outside stated ranges, strings over their limit (after `clean_text`), lists over their limit; identities and run ids by full match; a page whose `next` is not `after + len(rows)`.
  - Fake peer modes: `good`, `bad_signature`, `unsigned`, `replayed_answer` (an answer signed for an earlier nonce), `other_identity`, `bad_identity` (identity `../../x`), `bad_run_id`, `protocol_2`, `clock_ahead_400`, `oversized`, `slow_drip` (one byte every 5 s), `redirect`, `not_json`, `nan`, `long_strings`, `bidi_strings`, `script_strings` (`<img src=x onerror=alert(1)>`), `endless_pages` (`more: true` forever), `bad_cursor`, `server_error`, `access_off_404`, `not_a_lab_html`.

- [ ] **Step 1: Write the failing tests:** one per fake mode, asserting the `FleetError` code (for `redirect`, that the redirect target got no request; for `slow_drip`, that the exchange ends within the 15 s total deadline, using a short deadline patched in); `test_parse_address_cases` and `test_address_rules` (tables: `http://169.254.169.254:80`, `http://[fe80::1]:8321`, `http://224.0.0.1:1`, `http://0.0.0.0:8321`, `http://127.0.0.1:<own port>` refused; `http://127.0.0.1:18421`, `http://192.168.1.20:8321`, `http://100.101.102.103:8321` allowed with their kinds; a name that resolves to `169.254.169.254` refused, with `getaddrinfo` patched); `test_host_header_is_name_and_port_as_signed`; `test_key_never_in_error_text_or_repr` (all errors and `repr(client)` lack the key); `test_client_reports_clock_difference_in_seconds`; `test_no_proxy_from_environment` (`HTTP_PROXY` set → not used); `test_at_most_eight_exchanges_at_once`.
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_fleet_client.py tests/test_fleet_addresses.py -q` — fails.
- [ ] **Step 3: Implement** with `httpx.Client(trust_env=False, follow_redirects=False, timeout=httpx.Timeout(10, connect=3))`, streaming answers, stopping past the cap, and a wall-clock deadline checked between reads. Send `Accept-Encoding: identity`, refuse an answer with any `Content-Encoding` (`fleet_answer_invalid`), and read with `iter_raw`, counting the cap and hashing over the raw bytes: `iter_bytes` would decompress a small gzip answer far past the cap before the count sees it. Add a fake mode `gzip_bomb` and its test.
- [ ] **Step 4: Run** — pass. **Step 5: Commit** with explicit paths.

**Acceptance:** every answer the control lab uses passes through `schemas.py`; nothing from an answer reaches a path without a full-match check.

### Task 8: Add, check and remove machines in the control lab

**Files:**
- Create: `server/modellab/fleet/machines.py`, `server/modellab/fleet/controller_routes.py` (machines part), `server/modellab/deletion_fleet_kinds.py`
- Modify: `server/modellab/app.py` (router, `/api/system` gains `fleet: {"peer": bool, "machine": str | null, "short_key_id": str | null}`), the deletion registry (new kind `fleet-machine`), `server/modellab/reset_data.py` (`COLLECTIONS` gains `fleet` with the spec's wording)
- Test: `server/tests/test_fleet_machines.py`

**Interfaces:**
- Consumes: T2 (`machine_identity`), T7.
- Produces:
  - `POST /api/fleet/machines` body `{"name": str ≤80, "address": str, "key": hex64}` → the machine view (no key); `GET /api/fleet/machines` → stored views, no outbound request; `GET /api/fleet/machines/{machine}/check` (`require_page`; `machine` must match `^[0-9a-f]{32}$` or 404) → `{"machine": view, "state": "reachable" | <FleetError code>, "detail": {...} | null, "status": Status | null, "checked_at"}`; deletion via the shared `GET/POST /api/deletions/fleet-machine/{machine}`.
  - Machine view: `{"machine", "name", "address", "short_key_id", "protocol", "lab_version", "added_at", "last_heard_at", "last_status"}`.
  - `machines.add(data_dir, name, address, key, hello) -> dict`; `machines.key(data_dir, machine) -> str` (owner, mode `0600` and size checked); `machines.remember(data_dir, machine, status)`. The control lab's own identity is made by `machine_identity(data_dir)` at the first add.

- [ ] **Step 1: Write the failing tests:** `test_add_stores_identity_and_key_separately` (key file mode `0600`, JSON has no key); `test_add_answers_without_the_key`; `test_add_makes_the_control_labs_identity_once`; `test_adding_the_same_identity_twice_is_refused`; `test_changed_identity_stops_sending` (fake `other_identity` → check returns `fleet_identity_changed`, and any send route refuses); `test_add_refuses_refused_addresses_before_connecting` (fake counts zero); `test_check_needs_the_labs_own_page` (no `X-Modellab-Page` → 403, fake peer saw no request); `test_list_makes_no_outbound_request` (fake counts zero); `test_cross_site_add_is_refused` (`Sec-Fetch-Site: cross-site` → 403); `test_machine_path_parameter_must_be_hex`; `test_remove_previews_then_deletes_both_files`; `test_delete_lab_data_removes_fleet_folder_and_keeps_identity_files`; `test_key_absent_from_every_response_event_and_log` (add, list, check, remove; scan bodies, the event bus and `caplog`).
- [ ] **Step 2: Run** `cd server && uv run pytest tests/test_fleet_machines.py -q` — fails.
- [ ] **Step 3: Implement.** **Step 4: Run** with `tests/test_cross_site.py tests/test_deletion*.py tests/test_reset_data*.py` — pass. **Step 5: Commit** with explicit paths.

### Task 9: Send a run with its data, follow it, stop it, keep a copy

**Files:**
- Create: `server/modellab/fleet/send.py`, `server/modellab/fleet/remote_runs.py`, `server/tests/fleet_processes.py` (helper: start `python -m modellab` on a spare port with a temporary data folder and env; refuses 8321 and 8399; waits for `/api/system`; stops on exit; reads the fleet key from the data folder)
- Modify: `server/modellab/fleet/controller_routes.py`, `server/modellab/datasets/export_routes.py` (a fleet-only `export_to_outbox(data_dir, dataset_id, folder, *, confirm_private) -> Path` that runs the existing export child with `zipped=True` into `<data>/fleet/outbox/<request id>/`), `server/modellab/deletion_fleet_kinds.py` (task 8's file; kind `fleet-remote-run`), `app.py` start-up (remove leftover `fleet/outbox/*`)
- Test: `server/tests/test_fleet_send.py` (in-process), `server/tests/test_fleet_processes.py` (real processes)

**Interfaces:**
- Consumes: T4–T8.
- Produces:
  - `POST /api/fleet/machines/{machine}/send-preview` body `{"run": <local run id>, "request_id": hex32}` → writes the outbox export when the machine lacks the data (no outbound request except `hello` and `have`), and answers `{"settings", "needs": {"dataset": bool, "tokeniser": bool}, "leaving": [{"what": "dataset"|"tokeniser", "name", "bytes", "passages"?, "sources": [label], "documents": int, "private": bool}], "address": str, "address_kind": "loopback"|"private"|"other", "devices": [str], "lab_versions": {"here", "there"}, "refusal": null | {code, message, hint}}`. Refusals before anything leaves: `fleet_kind_unsupported`, `fleet_layout_unsupported` (from task 5's results), `fleet_data_too_large` (both sizes and the limit).
  - `POST /api/fleet/sends` body `{"machine", "run", "device", "send_data": bool, "confirm_private": bool, "request_id": hex32}` → the send record; refusals `fleet_data_needed` (send_data false but needed), `private_dataset` (dataset or its tokeniser private and not confirmed; the confirmation is stored with this send only), and every `FleetError`.
  - `POST /api/fleet/sends/{request_id}/advance` → performs **at most one** exchange (announce, upload, dataset status, tokeniser, or create run) and returns `{"step": "announce"|"upload"|"preparing"|"tokeniser"|"run"|"done"|"refused", "remote_run": view | null, "left_on_machine": [what], "error"}`. A create whose answer was lost is retried here with the same request id, which returns the same run.
  - `GET /api/fleet/runs` → remote run views (no outbound); `GET /api/fleet/runs/{machine}/{run}/progress?after=N&hardware_after=M` (`require_page`) → one metrics page and one hardware page, appended to the copy if each `next` is exactly right and the copy is under its caps, returns `{"run": view, "rows": [...], "hardware": [...], "next": {...}, "heard_at", "copy_full": bool}`; `POST .../stop`; `GET .../copy` (no outbound); deletion kind `fleet-remote-run` (forgets the copy only).
  - Remote run view: `{"machine", "machine_name", "run_id", "from_run", "status", "step", "total_steps", "sent_at", "heard_at", "lab_version", "device", "private": bool, "summary": hardware_summary | null}`.

- [ ] **Step 1: Write the failing tests (in-process, two apps joined by `httpx.MockTransport`):**
  - `test_preview_lists_what_would_leave_with_sizes_sources_and_privacy`.
  - `test_nothing_leaves_when_the_machine_has_the_data` (machine already holds the pair: no announce or upload).
  - `test_send_refuses_private_without_confirmation` and `test_tokeniser_of_private_dataset_needs_private_confirmation`.
  - `test_too_large_dataset_is_refused_before_sending`.
  - `test_send_advances_one_exchange_per_request` (count requests at the transport: announce, upload, preparing × n, tokeniser, run).
  - `test_send_does_not_advance_without_a_page_request` (no thread or timer: after the POST, the transport sees nothing until `advance` is called).
  - `test_half_failed_send_reports_data_left_on_machine` (dataset accepted, run refused `queue_full`).
  - `test_lost_answer_then_check_finds_the_queued_run` (transport drops the create answer; the next advance returns the same run id; machine has one run).
  - `test_data_mismatch_on_the_machine_is_shown_and_nothing_trains`.
  - `test_progress_appends_copy_with_fetched_at`, `test_copy_survives_machine_off`, `test_bad_cursor_is_refused_and_nothing_appended`, `test_copy_stops_at_its_cap` (fake `endless_pages`).
  - `test_outbox_is_removed_after_upload_on_refusal_and_at_start`.
  - `test_remote_run_never_appears_in_local_runs` (`GET /api/runs` unchanged; Explore and Continue routes 404 for the remote id).
  - `test_remote_runs_do_not_count_as_busy` (`/api/system` `activity.busy` False while a remote run trains).
  - `test_stop_when_unreachable_says_the_run_continues`.
  - `test_nothing_written_outside_the_fleet_folder` (fake `bad_run_id` and `bad_identity`: no file outside `<data>/fleet/`).
- [ ] **Step 2: Write the failing real-process test** `test_same_tiny_run_on_two_machines` (in the server suite; about 60 s on CPU; skips with a stated reason through `server/tests/prerequisites.py` only if a child process cannot start, never fails for that): start a control lab and two machines with `fleet_processes`; build the sample dataset and a character tokeniser on the control lab; queue a Tiny run of 40 steps there; add both machines; send to each with data, advancing each send until `done`; follow both by polling `progress` until `finished`; assert each copy has 40 step rows and the same `text_sha256` and `tokeniser_sha256` as the local run; send a third while the machine is busy and stop it while queued and see `stopped`.
- [ ] **Step 3: Run** both files — fail. **Step 4: Implement.** **Step 5: Run** both, plus `python scripts/relock.py --check`. **Step 6: Commit** with explicit paths.

**Acceptance:** the real-process test passes on the Mac and on GitHub's Linux runner (watch the run after merging); the server suite's time grows by at most about a minute.

### Task 10: The Machines screen with every state

**Files:**
- Create: `web/src/features/fleet/api.ts`, `Machines.tsx`, `MachineCard.tsx`, `AddMachine.tsx`, `FleetDiagram.tsx`, `fleet.css`, tests `Machines.test.tsx`, `AddMachine.test.tsx`
- Modify: `web/src/app/routes.tsx` (`/machines`), `web/src/app/nav.ts` (Lab group), `web/src/content/controls/fleet.ts` + `registry/fleet.json` + `index.ts`, `web/src/content/firstUseTerms.ts`, `docs/glossary.md` (Control lab, Fleet, Fleet access, Fleet key, Machine identity, Fleet protocol version, Lab version, Message signature, Nonce, Replay, Clock difference)

**Interfaces:**
- Consumes: T8 routes.
- Produces: `fetchMachines()`, `checkMachine(id)`, `addMachine(body)`; `<MachineCard>` used by T11's send dialog for the chosen machine's summary.

- [ ] **Step 1: Write the failing tests** (Vitest, mocked API): empty state shows the purpose, the diagram, the exact command `MODELLAB_NETWORK=1 MODELLAB_ROOTS=… MODELLAB_FLEET_PEER=1 scripts/start.sh` and **Add a machine**; one test per state of the spec's table that this screen shows (loading, reachable, unreachable with reason, access off, not a lab, key rejected, identity changed, clock differs with seconds, protocol mismatch marked as the machine's unverified claim, lab version differs, refused with the machine's words in a quoted, labelled line, too many requests here) asserting its words and next step; machine-supplied text (`<img src=x onerror=alert(1)>` as a machine name) renders as literal text; checks every 10 s only while `document.visibilityState === "visible"`; the key field is `type="password"`, `autocomplete="off"`, cleared after submit and never stored in `localStorage`/`sessionStorage`; keyboard: the add form submits with Enter and focus moves to the new card; the plain-HTTP warning and the note that a key typed into a page reached over plain HTTP from another computer crosses the network readable are visible on the add form; the start-up command names the key's file (`cat <data>/fleet-key`), not a key printed in the terminal.
- [ ] **Step 2–4:** run (fail), implement with `Loading`/`Empty`/`ErrorState`, status tokens with words, run `pnpm test src/features/fleet src/content`, `pnpm typecheck`, `pnpm build`.
- [ ] **Step 5: Browser check** at desktop width and 390 px, both themes, keyboard only (frontend-testing-debugging skill); no page scroll at 390 px.
- [ ] **Step 6: Commit.**

**Acceptance (lab-sf8):** purpose and who before terms; the diagram labels each payload; every state has words and a next step.

### Task 11: Send from a run, the remote run page, remote runs in Runs

**Files:**
- Create: `web/src/features/fleet/SendRun.tsx`, `RemoteRun.tsx`, tests `SendRun.test.tsx`, `RemoteRun.test.tsx`
- Modify: the run page (button **Run these settings on another machine**, shown for `kind: "gpt"` only), the Runs list (section **Sent to other machines**), `web/src/app/routes.tsx` (`/machines/:machine/runs/:run`), controls registry, glossary (Remote run, Copy as fetched)

**Interfaces:**
- Consumes: T9 routes, T10's `api.ts` and `<MachineCard>`; existing loss chart and status components.

- [ ] **Step 1: Write the failing tests:** the send dialog lists what leaves with sizes and the private box (unticked, required for private, re-asked every time); **Send** is disabled until the data choice is made when data is needed; after **Send** the dialog advances the send (`POST /api/fleet/sends/{id}/advance`) every 2 s only while visible and shows each step in words ("Sending the dataset", "<machine> is building it into a dataset", "Sending the tokeniser", "Queued on <machine>"); the half-failed, lost-answer, data-refused, too-large, run-deleted and copy-full states show their words and next step; a send left half-way carries on when its page is opened again; the remote run page polls every 2 s while visible and unsettled, "stops asking while the page is hidden", slows to 10 s after three failures and shows "last heard <n> s ago"; every number is captioned "reported by <machine> at <time>"; no Explore, Chat, Continue, archive or delete-run controls on a remote run; **Stop** relays the machine's answer or "could not reach … the run continues there"; the Runs section shows the machine name on every row and is absent when there are none.
- [ ] **Step 2–6:** as task 10 (tests fail, implement, run, browser check at 390 px, both themes, keyboard only and reduced motion, commit).

### Task 12: Compare a local and a remote run honestly

**Files:**
- Create: `server/modellab/fleet/compare.py`, `server/tests/test_fleet_compare.py`
- Modify: `web/src/features/runs/CompareRuns.tsx`, `compare.ts`, `CompareRuns.test.tsx`, `LossComparison.tsx` if it fetches by local id; `/runs/compare?ids=` accepts `m:<machine>:<run>` entries; glossary (Training-step time to a loss, Warm-up)

`CompareView` today fetches every id with the local `runQuery`/`lossesQuery` and offers `SavedModelComparison` and `RunTrainingByHand`, which need local weights. Introduce one `ComparedRun` shape (`{key, source: "here" | {machine, name, fetched_at}, info, losses}`) built from either a local run or a remote run's copy (`GET /api/fleet/runs/{machine}/{run}/copy`, no outbound request), and show the saved-model comparison and training-by-hand only when every compared run is local.

**Interfaces:**
- Produces: `median_after_warmup(step_rows, skip=10) -> float | None`; `step_time_to_loss(step_rows, eval_rows, target) -> float | None` (sum of `step_duration_s` for steps ≤ the first eval step with `val_loss ≤ target`; `None` if never reached); `GET /api/fleet/compare?ids=...` returning per run `{"source": "here" | machine name, "device", "lab_version" | null, "mean_tokens_per_s", "median_tokens_per_s_after_warmup", "step_time_to_loss", "peak_rss_bytes", "peak_gpu_bytes", "same_settings": bool, "same_data": bool}` and the default target (the higher final validation loss).

- [ ] **Step 1: Write the failing tests:** server: exact values on hand-made rows for both functions (including "never reached" and fewer than 11 steps → `None`); `same_settings` false when anything but `device` differs; `test_compare_reads_copies_only` (no outbound request). Web: machine, device, lab version and CPU threads columns, each remote value captioned "reported by <machine> at <time>"; "not comparable: different kinds of memory" when devices differ; "Lab versions differ" note; the loss note says small differences across devices are expected; the target loss is a labelled number input; no saved-model comparison or training by hand when a remote run is compared; a comparison of local runs only is unchanged (the existing tests pass untouched).
- [ ] **Step 2–6:** as task 10 (tests fail, implement, `uv run pytest tests/test_fleet_compare.py`, `pnpm test src/features/runs`, typecheck, build, browser check at 390 px and both themes, commit).

### Task 13: The lesson, the measured example, glossary and docs

**Files:**
- Create: `docs/concepts/a-fleet-of-machines.md`
- Modify: guide catalogue (`web/src/features/guides/guideCatalogue.json`), `docs/running-on-another-machine.md` (fleet access, the SSH-tunnel way to encrypt, typing the key only on the control lab's own computer or over a tunnel, deleting `fleet-key` and `fleet-machine-id` on a cloned data folder), `docs/environment-variables.md`, `docs/architecture.md` (fleet section, data folders on both sides), `docs/glossary.md` (any remaining terms), `docs/CURRENT-STATE.md` and `README.md` (one line each on what the lab now does), the Machines screen's purpose text links the guide

- [ ] **Step 1:** Run the spec's example on the Mac with three lab processes on spare ports (never 8321 or 8399), temporary data folders, the sample dataset, a character tokeniser, Tiny, 200 steps, seed 0. Record: payload sizes of each numbered arrow, mean and after-warm-up tokens/s, step time to the default target, peak RSS, device, lab version. Keep the commands in the guide's "Check it yourself" disclosure.
- [ ] **Step 2:** Write the guide: who and why; the example; the diagram with the measured payload sizes; the measured table, captioned that both labs ran on the same Mac; how to read each column and what is not comparable; what is not protected (integrity, not confidentiality: the list in the spec's "Plain HTTP" section, including that sent dataset text crosses the network readable) and the tunnel; "Check it on your own machines" (Linux with NVIDIA, Raspberry Pi, container: exact commands and what to record) with "not measured yet" rows.
- [ ] **Step 3:** Run `cd server && uv run pytest tests/test_docs.py tests/test_guides.py -q` and `cd web && pnpm test src/features/guides src/content` — pass.
- [ ] **Step 4: Commit.**

**Acceptance (lab-sf8):** every number in the guide comes from step 1's record; a reviewer can trace each to it.

### Task 14: End-to-end spec

**Files:**
- Create: `e2e/fleet-processes.mjs` (start a machine lab or `server/tests/fleet_fake_peer.py` on a spare port with a temporary data folder; reuse `e2e-port.mjs`'s refusal of 8321 and 8399 and `disposable-data.mjs`), `e2e/fleet.spec.ts`

- [ ] **Step 1: Write the spec:** empty Machines state at desktop and 390 px; add the real machine (key read from its data folder); make the sample dataset, a character tokeniser and a Tiny 40-step run through the API; send with data, follow to finished, compare; private dataset needs the box; fake machine in `protocol_2`, `clock_ahead_400`, `bad_signature` and `script_strings` modes shows each state (the last as literal text); stop the machine process and see Unreachable; keyboard-only path through add and send; no page scroll at 390 px in both themes.
- [ ] **Step 2: Run** `MODELLAB_E2E_PORT=<spare> pnpm --dir e2e exec playwright test fleet.spec.ts --trace off` — pass.
- [ ] **Step 3: Commit.** Watch the GitHub Linux run after the merge.

### Task 15: Whole-feature review

No code. A second agent reviews the branch against the spec's threat model table row by row (each row: the test that proves it, or a finding), re-derives the three test vectors independently from the spec's text alone, checks the verification order and which refusals are signed, the idempotence of every operation, the address rules, every path built from machine-supplied values, the Global Constraints, the anti-goals, the teaching standard (lab-sf8 acceptance and the measured-values rule), and runs the full gates. Findings are fixed and re-reviewed before release; the ledger lists anything left unreviewed.

## Self-review notes

- Spec coverage: goals 1–2 → T2, T3, T7, T8, T10; goal 3 → T5, T6, T9, T11; goals 4–5 → T6, T9, T11; goal 6 → T4, T12; goal 7 → T3, T7, T10, T12; goal 8 → T10–T13. Threat table rows → T1, T3, T7, T8, T9 tests; reviewed in T15.
- Review of 20 December 2026: added the normative protocol and vectors, header-only signature checking, the idempotence tests, address rules, the asynchronous receive and page-driven send, GPT-only environment records, the fleet-only dataset and export entries, the copy caps, the `fleet` reset collection, and the shared-file notes on parallel groups.
- Unverified on one machine (owner's checks, in the guide): real network paths and readable traffic; NVIDIA (with lab-mn5); Raspberry Pi install, fit and clock; a container as a machine; real version differences between checkouts; long runs and a sleeping control lab.

## Deviations

Recorded by the builders as each task is built (21 December 2026 onwards).

- **T1, query names hold no digits.** The spec's normative query alphabet is `[a-z_]{1,32}=[0-9a-f]{1,64}`, but its operation table (and task 5) names the tokeniser upload `PUT tokenisers?sha256=&train=&validation=`, whose `sha256` holds digits and so can never be signed. `protocol.py` keeps the normative alphabet unchanged (a test pins that `sha256=` is refused). Task 5 must name that query key without digits; the smallest change is `PUT tokenisers?tokeniser=&train=&validation=` (the same word `have` already uses for a tokeniser's hash). **Resolved in the T1 review (21 December):** the normative alphabet is kept; the spec's operation table, task 5 and task 7's `put_tokeniser` now use `tokeniser=`. Every other operation in the table was checked against the path and query alphabets: all paths are lower-case words and hex ids (dataset, tokeniser and run ids are 12 hex, uploads 32 hex), and the only other query name is `after`; all can be signed.
- **T1, additions beyond the Interfaces block.** `protocol.parse_query(query) -> dict[str, str]` (the full-match and no-repeated-key check, which `request_text` uses, exposed so the machine's middleware and routes read a query the one way it was signed); `protocol.HOST` (the Host alphabet: printable ASCII 0x21 to 0x7E, at least one character, no length cap) and `protocol.METHODS`. `NonceCache.admit` refuses a malformed nonce with `ValueError`; `check_time` refuses anything but `int`; `sign`, `verify`, `short_key_id` refuse a key that is not 64 lowercase hex with `ValueError` (a caller's mistake, and the message never holds the key), while `verify` answers `False` for any malformed signature. A nonce is held through exactly its 660 s (expired only after), the safer side of the boundary for replay.
- **T1, `clean_text` removes exactly Cc and Cf**, as the Interfaces block says. It does not remove U+2028 and U+2029 (categories Zl and Zp, line and paragraph separators); text is rendered as React text, where they show as white space. If the review wants them gone, they are a one-line addition. **Changed in the T1 review (21 December):** cleaned text is also written into files and logs, where U+2028 and U+2029 end a line (`str.splitlines`), and a lone surrogate (which `json.loads` accepts) cannot be encoded as UTF-8 at all, so writing the record would fail. `clean_text` now also removes Cs, Cn, Zl and Zp, caps combining marks at 8 in a row, and stops reading once it has kept `limit` characters.
- **T1 review, exact types.** Every text argument of `protocol.py` must be exactly `str`: a `str` subclass whose `__eq__` accepts anything passed `method in METHODS` and put a newline into the request text.
- **T1 review, the spec states what is not signed.** The Host alphabet is written into the request text's field 4 (it was only in the code), and a paragraph after the answer text says which headers are unsigned and that the control lab refuses a `Content-Encoding` and hashes raw bytes (task 7).

Task 4 (built 21 December 2026):

- `record_environment(data_dir, run_id, *, threads: int | None = None)` has no `machine` argument. The record's `machine` field is the processor architecture (`platform.machine()`, for example `arm64`), never the computer's name: `/api/system`'s `machine` is the host name, and the record must hold nothing personal. T6 calls `record_environment(data_dir, run_id, threads=app.state.threads)`.
- `threads` may be left out: the Tiny laboratory and native fine-tuning admissions have only the worker, so they record `torch.get_num_threads()`, the number the lab set at start-up with `apply_torch_threads`. The routes pass `app.state.threads`.
- `FLEET_PROTOCOL = 1` is a constant in `training/environment.py`, because `fleet/protocol.py` (T1) is built at the same time. Once both are merged, `environment.py` should import it from `modellab.fleet.protocol` (one line; T6 does it). **Done in the T4 review (21 December), after merging T1:** `environment.py` imports it from `modellab.fleet.protocol` (standard library only, no import cycle).
- Any exception while describing or writing the record is logged and returns `None`, not only `OSError`: the run is already made, and the design says a failure leaves it as it is.
- `read_environment` returns `None` also for a link, a file that is not plain, a record whose `version` is not 1, or one over 16 KiB, and returns exactly the record's eleven fields. `GET /api/runs/{id}` reads it for `kind == "gpt"` only and gives `environment: null` for every other kind without opening the folder; `GET /api/runs` and the answers to `POST` are unchanged.
- The record is written with the safe-folder writer (`Folder.write(..., durable=True)`: `.environment.json.tmp`, fsync, rename, folder fsync; a left-over is cleared at start by `RunStore.clear_temporary_files`), and only into a run folder that already has `config.json`.
- Review of 21 December 2026: the record is written while the worker's lock is held (`record_environment(..., lock=worker._changed)`), so a run stopped and deleted at once is never written into while deletion sets its folder aside; a failed write removes its temporary file at once; and `software_version()` asks git only when the lab's own folder has `.git`, so a copy made with `git archive` inside another repository never reports that repository's commit (it reports the package version alone, as the owner's deployed copy and the container do).
- **T2, the files.** `fleet-key` and `fleet-machine-id` get the same checks (`identity._load_or_create`): the data folder opened link by link (`Folder.anchored`), owned by this user and writable by nobody else (the access token's folder rule; a data folder of mode 0755 is accepted, as for `access-token`, so an existing lab need not change its folder); a new file created exclusively under a temporary name with permissions 0600, set exactly 0600 on the empty file with `fchmod` before a byte is written (so a strict umask cannot leave 0400 that the read check would then refuse forever), fsynced, published by exclusive rename; an existing file must be a plain single-link file, owned, mode exactly 0600, 64 (32) lowercase hex with or without its newline, as `access-token` is read. A wrong file is refused, never repaired. The identity's refusal is `unsafe_fleet_machine_id` (the plan named only the key's code).
- **T2, additions to the Interfaces block.** `identity.KEY_FILE`, `identity.MACHINE_FILE`, `FleetPeer(key, machine, created)` (frozen dataclass; the key is left out of its repr; `.short_key_id`) and `load_fleet_peer(data_dir) -> FleetPeer`, which `_build_app` stores as `app.state.fleet` (None when the setting is off), beside `app.state.access`. `MODELLAB_FLEET_PEER` accepts `""` as off, as `MODELLAB_NETWORK` does, and is stripped.
- **T2, start-up lines.** "Browser access is open; the fleet key protects only the machine API." is printed only in network mode with the access token off: on loopback or in the container no browser token is in play, so the sentence would mislead. In the container the command printed is `docker exec <container> cat <path>`.
- **T2, copies of a data folder.** `scripts/retention-tryout.sh` (the saved-file limits try-out copy) now leaves out `fleet-key` and `fleet-machine-id`, as it leaves out `access-token`, because a copy must not share the key or the identity; `docs/saved-file-limits.md` and the data-folder tree in `docs/architecture.md` say so. Delete lab data keeps both files without a change (`reset_data` removes only `COLLECTIONS`, and neither is in it); a test pins it. The `fleet` folder's collection and whether the try-out copy should also leave out `fleet/` (it will hold other machines' keys) are task 8's.
- **T7, `FleetError` lives in `fleet/errors.py`** (a new 26-line module), so `addresses.py` and `schemas.py` raise it without importing `client.py`; `client.FleetError` is the same class. It carries `detail` (only checked values: fixed words, integers, fully matched ids, cleaned text) and `as_body()` = the lab's error shape with `detail`'s fields beside `code`. Statuses: `fleet_address`, `fleet_address_refused` 400; `fleet_request_too_large` 413; `fleet_busy_here` 503; `fleet_clock`, `fleet_identity_changed`, `fleet_protocol_mismatch`, `fleet_refused` 409; the rest 502.
- **T7, two codes beyond the list.** `fleet_request_too_large` (413, `bytes` and `limit`) when a body would exceed the spec's request cap (hello 4 KiB, have 8 KiB, datasets 4 KiB, runs 64 KiB, tokeniser 8 MiB, upload 50,000,000 bytes); nothing is sent. `fleet_unreachable` gains the reason `dropped` (the connection closed before the answer was complete), which none of `refused`, `timeout`, `no_route`, `name_not_found` describes truthfully; T10 needs words for it.
- **T7, which answers count as unsigned.** The spec's mapping of unsigned answers applies to an answer that carries none of `X-Modellab-Fleet-Machine`, `-Body`, `-Signature`: `404 not_found` → `fleet_access_off`, `401 fleet_key_rejected|fleet_signature` → `fleet_key_rejected`, `409 fleet_protocol_mismatch` → `fleet_protocol_mismatch` with `verified: false`, anything else (an unsigned 200 included) → `fleet_not_a_lab`; only the status, a fully matched code and an integer `machine_protocol` are read. An answer carrying any of them must carry all four once and well formed, hash to its body header and verify, else `fleet_answer_unsigned`; a signed answer whose protocol header is not `1` is `fleet_protocol_mismatch` (unverified). Signed refusals: `fleet_clock` with `machine_time` → `fleet_clock` (`difference_s` = machine minus here, positive when the machine is ahead); every other signed non-2xx → `fleet_refused` with `machine_code`, `machine_status`, `machine_message`, `machine_hint` (cleaned, 300 characters); an unexpected 2xx → `fleet_answer_invalid`.
- **T7, free text is cut, not refused.** The plan said strings over their limit are rejected; `schemas.py` cuts free text (names 80, versions 80, operating system 200, messages 300, row strings 4,000) with `clean_text` and refuses only structured values (ids, hashes, enums, devices, numbers) that do not fully match. Row strings keep their line breaks (a sample is model output), each line cleaned.
- **T7, the answer shapes the client reads**, which T3, T5 and T6 must produce exactly (unknown fields are refused, except beside `code` in an error object, where they are dropped unread): hello's integers are integers, never null; `status.active.total_steps` and `.device` may be null, `run_id` only with `sent_by_you`; `POST runs` and `POST runs/{id}/stop` answer `{"run_id", "status"}`; `GET runs/{id}` has `losses` `{"train_loss", "val_loss"}` or null, `error` `{"code", "message", "hint"}` or null, `hardware_summary` its five fields or null, `environment` exactly T4's eleven fields (`when: "admitted"`) or null, and `trained_on` `{"text_sha256": {"train", "validation"}, "tokeniser_sha256", "dataset_private"}`; dataset status `error` is `{"code", "message", "hint"}` or null; ids are 12 hex, uploads 32 hex. Page rows are objects with `type` matching `run.<a-z_>` (`run.hardware` or `run.phases` on the hardware page), an integer `step`, `run_id` (if present) equal to the run asked, keys from `[A-Za-z0-9_.:-]`, nesting at most 8; known numeric fields (`loss`, `step_duration_s`, `tokens_per_s`, `input_tokens`, `rss_bytes`, ...) of their type when present. Any JSON nests at most 32 deep, with no duplicate key, `NaN`, `Infinity` or number over 40 characters. Page answers may be 4 KiB over the rows' cap for their own fields.
- **T7, address rules beyond the Interfaces block**, all within the design's threat model: one `/` after the port is accepted as no path; IPv4 written other than as four decimal numbers 0–255 without leading zeros (`2130706433`, `0x7f.1`, `0177.0.0.1`, `127.1`, a name whose last label is all digits) is refused, so what is checked is what is shown; a trailing dot, Unicode names and IPv6 zone ids are refused (an `xn--` name is ordinary ASCII); all of `0.0.0.0/8` is "unspecified"; IPv4 carried inside IPv6 (mapped, IPv4-compatible, NAT64, 6to4, Teredo) is judged as that IPv4; broadcast includes this computer's interface broadcast addresses; the cloud metadata addresses outside link-local (`fd00:ec2::254`, `100.100.100.200` inside Tailscale's range, `192.0.0.192`) are refused. Ports 8321 and 8399 are not refused as such (the design keeps `192.168.1.20:8321` allowed); this lab's own port on loopback or on any of its own addresses is. A name is resolved once per exchange (each exchange is one connection, no keep-alive), in a bounded thread pool within the exchange's deadline; every address it gives is checked and one refused address refuses the name; the connection tries the checked addresses in order, moving on only when one cannot be connected to (before any byte is sent); the kind reported is the widest of them.
- **T7, the total deadline is enforced inside the socket.** `client.py` connects through its own `httpcore` network backend, which accepts only the checked addresses and clamps every connect, read and write to the time left, so a machine dripping its status line or headers (which `httpx` reads before any body loop could check a clock) is cut off at the deadline too.
- **T7, interface names.** `announce_dataset(..., size=...)` (the body field is `bytes`); `put_tokeniser(tokeniser, train, validation, raw_tokeniser)`; `have()` returns a tuple of `schemas.Held`; one `schemas.Page` serves metrics and hardware. `FleetClient` also has `last_address` (the `ResolvedAddress` of its latest exchange, whose `kind` the send confirmation shows) and `short_key_id`, refuses pickling, and refuses anything but `hello` before an identity is pinned. The fake machine has modes beyond the plan's list (`key_rejected`, `unsigned_lies`, `body_changed`, `missing_header`, `duplicate_signature`, `duplicate_keys`, `protocol_answer_2`, `wrong_status`, `oversized_undeclared`, `slow_headers`, `silent`, `hold`, `close_early`).
- **T7 review (21 December).** Changed: a protocol header in digits other than ASCII (`²`, which `str.isdigit` accepts and `int()` refused, so the client raised `ValueError`; anyone at the address could send it) is read as an unknown protocol; an unsigned answer over 4 KiB is `fleet_not_a_lab` and is not parsed (parsing 4 MiB of `{}` took about 200 MB, with no key needed), and an unsigned answer over the cap or with a `Content-Encoding` is `fleet_not_a_lab` rather than a version problem; the own-port rule fails closed (refused on every address, in words that say why) when `psutil` cannot list this computer's addresses; Google Cloud's IPv6 metadata address `fd20:ce::254` is refused; row keys `__proto__`, `constructor` and `prototype` are refused; `session` on hardware and phases rows is a hex string, not a count (every real hardware page was refused). Accepted: free text is cut rather than refused, because a cut, cleaned string is as safe as a refused one and one long name would otherwise make a whole answer unusable; ids, hashes, enums and numbers are still refused when they do not match. Left for T8 and T9: a name such as `raspberrypi.local` that resolves to a link-local IPv6 address beside its private IPv4 one is refused as a whole (dropping the refused addresses and connecting only to the rest would be as safe; the person can type the IPv4 address); a key-holding machine can still make one signed 4 MiB answer cost about 200 MB to parse, and parsing happens after the exchange's place is given back; unsigned `413 fleet_too_large` from a machine maps to `fleet_not_a_lab`, as the design's list says; the machine's `TrustedHostMiddleware` must accept the name the person typed, which the client sends as `Host`.

Task 3 (built 21 December 2026):

- **T3, the middleware's arguments.** `FleetPeerMiddleware(app, *, peer: FleetPeer, nonces, limiter, operations)`: it takes the `FleetPeer` (whose repr leaves the key out) rather than the key text, so `app.user_middleware`'s repr never holds the key; and a list of `PeerOperation`s rather than `caps: dict`. An operation module makes a `peer_auth.PeerRoutes()` named `routes`, declares each route with `@routes.operation(method, path, request_cap=, answer_cap=, streamed=False, deadline_s=None)` (path under `PEER_PREFIX`, `{name}` for a segment; GET must have request cap 0) and is listed once in `peer_mount.MODULES`. A path no operation declares has request cap 0 and answer cap 4 KiB; verified, it is the lab's own `404 not_found`, signed.
- **T3, what step 1 also refuses** (unsigned `401 fleet_signature`, the design's step-1 code): more than 64 headers or 16 KiB of them; any header byte outside ASCII (in any header, since none is needed); `Content-Length` absent on POST or PUT, repeated, or not plain decimal; a GET with a body; a raw path different from the decoded one; the methods other than GET, POST, PUT; a websocket (closed). The protocol header's step-1 syntax is 1 to 6 digits; any such value other than `1` is the step-2 `409`. Steps 1 and 2 are neither counted nor delayed; loopback is neither counted nor delayed at steps 3 and 4.
- **T3, the body's deadline.** A non-streamed body is read whole in the event loop, before the route (which may run on a worker thread) is called, within `BODY_DEADLINE_S` = 15 s (the control lab's total per exchange; `UPLOAD_DEADLINE_S` = 120 s is for task 5 to declare on its upload). A body that is late, shorter or longer than declared, or of another hash is the signed `400 fleet_body_mismatch` (a late one says so in its message): no new code. A streamed operation reads `request.stream()` itself (never a FastAPI body parameter, which turns any error into its own 400); each chunk is counted and hashed as it is read, a failure raises `fleet_body_mismatch` from the stream, and a 2xx answer given before the whole body was verified is replaced by `400 fleet_body_mismatch`. A route that writes what it reads must treat it as unverified until the stream ends.
- **T3, signed errors.** A request body of the wrong shape is the lab's existing `422 invalid_request`, signed; unknown fields are refused. An exception in a peer route is answered by the middleware as a signed `500 internal_error` (the lab's own code and words) rather than the unsigned one Starlette's outer error handler would give.
- **T3, the answers.** `hello`'s `name` is the machine's host name cut by `clean_text` to 80 characters; `controller_name` is checked and cleaned and not kept. `status.active.device` is the device the worker resolved for the active run (read under the worker's lock), `null` while it is not known; `sent_by_you` comes from `peer_routes.sent_by`, which answers `False` until task 6 replaces it with the received-run records. `have` hashes only datasets and tokenisers that are ready, and skips one it cannot read.
- **T3, the access log.** `peer_auth.PeerAccessLogFilter` removes the query from uvicorn's access line for any `/api/fleet/peer` path; `__main__` installs it after uvicorn has set up its loggers, only with fleet access on. Checked on a lab started on port 18360: the line reads `GET /api/fleet/peer/v1/status`, without `?after=40`, and the key is nowhere in the terminal output.
- **T3, the route walkers.** `tests/test_access.py::test_remote_protection_covers_the_registered_route_table` is parametrised over fleet access off and on (the decorator, the signature, one `setenv` and one assertion; its loop is unchanged), and `test_cross_site.py` and `test_hosts.py` each gained a test with fleet access on.

Task 8 (built 21 December 2026):

- **T8, client against the real machine.** `test_fleet_client_against_machine.py` drives `FleetClient` against a real app in process; an unsigned `401 access_required` (network mode, token on, fleet access off) now maps to `fleet_access_off`, and an unsigned `400 bad_host` to a new `fleet_host_refused` (502, `detail.host`; the hint names `MODELLAB_HOSTS` and the tunnel). A wrong method or an operation a machine lacks is the machine's signed `404 not_found`, relayed as `fleet_refused`.
- **T8, step-1 refusals.** The client never sends a request the machine's step 1 refuses (a test sends every operation to the real machine and gets a signed answer), so `fleet_signature` → `fleet_key_rejected` is left; with the right key id it can only mean the request was changed in transit.
- **T8, the fake machine** is as strict as the real one (header count, size and ASCII, `Content-Length` rules, request caps with `413`, Host syntax in step 1; `allowed_hosts=` gives `400 bad_host` first); `test_fleet_fake_parity.py` sends 23 requests byte for byte to both.
- **T8, the store.** `fleet/machines/<id>.json` (0600) and `fleet/keys/<id>.key` (`identity.publish_private`/`read_private`, the `fleet-key` rules, now shared); folders made 0700 and checked; anything not as made is `409 unsafe_fleet_store`, never repaired; one lock per data folder (`machines.lock`), also held by the deletion kind.
- **T8, add refusals beyond the plan.** Before connecting: `fleet_key_format` (422, the key never repeated; the body is read by hand so no validation error quotes it), `fleet_name_needed` (422), `fleet_too_many_machines` (409, `MAX_MACHINES` = 16), `fleet_address_taken` (409: a machine is already added at that address). After `hello`: `fleet_machine_known` (409, same identity), `fleet_own_lab` (400, this lab's own identity answered).
- **T8, the view** has the plan's fields plus `last_checked_at`, `last_state` (`reachable` or the last check's error code), `reported` (what `hello` said: name, OS, torch, devices, memory, disk, queue room, kinds), `identity_changed` (`{answered, at}` or null) and `damaged`; `last_status` carries `heard_at`. `check` answers `detail` = the error body (code, message, hint and its detail fields).
- **T8, a changed identity** is kept on the record (`identity_changed`); from then on `check` answers it without connecting and `machines.client()` refuses, until the person removes the machine and adds it again; the pin never changes.
- **T8, this lab's identity** is made by the first add that gets past the address and room checks (it must sign the `hello`), even if the machine then refuses; `/api/system` reads it without making it (`identity.existing_machine_identity`).
- **T8, copies.** `scripts/retention-tryout.sh` leaves out the whole `fleet` folder; Delete lab data removes it (`reset_data.COLLECTIONS["fleet"]`, the design's words) and keeps both identity files. The guide (T13) must say: on a copied data folder, delete `fleet-machine-id`, `fleet-key` and the `fleet` folder before its first start, or the copy acts as the same control lab with every machine's key.
- **T8, for T9.** `machines.client(data_dir, machine, *, controller, own_port, transport=None)` gives a pinned client with the stored key; `controller_routes._client` is the one place routes make a client (tests replace it).
- **T8 review (21 December).** Changed: `POST /api/fleet/machines` refuses a body not sent as `application/json` (415 `json_required`), as the lab's other hand-read bodies do (a `text/plain` form needs no preflight and can be made to read as the add's JSON; Origin and `Sec-Fetch-Site` already refuse it in current browsers); `unsafe_fleet_store`'s hint names the data folder (umask 002, Ubuntu's usual, makes it group-writable and every add is then refused, as network mode already is); `fleet_address_taken` compares IPv6 literals in one spelling and an IPv4-mapped one as IPv4 (a name and its IP are not compared: the pinned identity refuses the same machine twice); a check refused with `fleet_busy_here` is answered but not recorded as the machine's last state; `fleet_host_refused` says what the address answered, unsigned, not that a lab is there; the fake machine refuses a hello body the real one refuses (five parity cases). Kept: the check stays a GET with `require_page`, as the design says (no image, prefetch or link can send the page header, and a script from another site is refused on Origin and `Sec-Fetch-Site`). Accepted, as the design's threat table does: anyone who can use the control lab's browser API (the owner; in network mode with the access token off, anyone on the network) can learn from add's error classes and timings whether a port answers at an allowed address, eight at a time, each within 15 s. Left: an add cut short leaves a key without a record that nothing lists until the same machine is added again or Delete lab data runs; two lab processes on one data folder share no lock (the lab supports one); records are trusted as the lab wrote them (`last_status` and `reported` are given to the page as stored, so T10 shows them as text only); `fleet_access_off` keeps the design's words although the answer is unsigned.
Task 6 (built 21 December 2026):

- **T6, where the records live.** Not `fleet/received/<run id>.json` and `by-request/<controller>-<request id>.json` but one folder per control lab identity: `<data>/fleet/received/<controller>/runs/<run id>.json` (`run_id`, `controller`, `controller_name`, `name`, `request_id`, `received_at`, `data_identities`; names through `clean_text`, 80), `requests/<request id>.json` (`admitting` or `admitted`, the chosen `run_id`, `body_sha256`) and `refused/<request id>.json` (the refusal as sent, its status). Whether a control lab sent a run is then the presence of one file in its own folder, so another control lab's run, the machine's own run and no run at all follow one code path and give byte-identical `404 fleet_not_yours` answers (no timing, count or id tells them apart; a test compares the bytes). Written with the safe-folder writer (temporary name, fsync, rename), never following a link.
- **T6, the interface.** `received.admit(data_dir, worker, *, controller, controller_name, request_id, name, settings, data, threads) -> run_id`: the mapping of the data identities to this machine's own ids happens inside the request's lock, after the request record, so it is part of step 2 (`fleet_data_missing`, 409, when no ready dataset with both split hashes has a ready tokeniser of that hash; the lowest dataset id, then tokeniser id, when several do). `received.owner` is `received.sent_by(data_dir, run_id, controller) -> bool`; also `owned(...)` (raises `fleet_not_yours`), `sender(data_dir, run_id) -> name | None` and `senders(data_dir) -> {run_id: name}` for the machine's own screens. The per-request lock is keyed by data folder, control lab and request id, so one slow admission blocks only a retry of itself.
- **T6, checks.** A sent run gets exactly the browser's checks (`check_queue_room`, `check_can_train(data_dir, "gpt", config)`, `create_runs([NewRun(..., run_id=...)])`, then `record_environment` under the worker's lock); a test sends nine bad settings both ways and compares status and body. Stricter only: settings must be names of the GPT kind's fields other than `dataset_id`, `tokeniser_id`, `token_location_id`, `checkpoint_location_id`, `token_read_mode` (anything else, the markers included, is `422 invalid_request` naming `settings.<name>`, before any record is written). The same request id with other settings or data is `409 fleet_request_reused`. A refusal that is not a `LabError` (a crash) leaves the record `admitting`, finished by the next try.
- **T6, refused records** are kept one hour (a signed request cannot be replayed more than 300 s after its time) and at most `MAX_REFUSED` = 1,000 per control lab, oldest first, so a key holder cannot fill the disk with them.
- **T6, words that leave the machine.** An admission refusal or a run's `error` is relayed with its own message and hint only for codes whose words are built from fixed text, numbers, device names and the sender's own settings (`queue_full`, `device_unavailable`, `bad_config`, `dataset_too_small`, `invalid_request`, `weight_update_budget`, `bad_sampling` and the fleet's own). `disk_low` and `out_of_memory` get fixed words; any other code (`training_failed` holds the exception's text, which can hold a path; storage-location names; dataset and tokeniser names) is relayed as its code with "This machine could not admit/train the run (<code>)". The machine's own run page keeps the full words.
- **T6, the report.** `hardware_summary` is the five fields only (the stored summary also has `session`, `duration_incomplete`); `losses` is null until an evaluation; `environment` and `hardware_summary` are sent only if `schemas.py`'s own readers accept them, else null. `environment.lab_version` is carried as recorded: a deployed copy without `.git` recorded `0.1.0` alone (T4 review), and so do both labs of a comparison made from such copies; the comparison (T12) must not read equal `0.1.0` as "same code".
- **T6, pages.** Rows are the file's non-blank lines that end in a newline (a line still being written is not a row yet); rows before `after` are counted, not parsed. The hardware page is `hardware.jsonl` in file order, `run.hardware` and `run.phases` rows together. A page stops at 2,000 rows or when the rows' text as written (never shorter than their JSON in the answer) would pass 4 MiB (metrics) or 1 MiB (hardware); the answer caps equal the client's `ANSWER_CAPS` (a test pins it). A first row larger than a whole page is `500 fleet_row_too_large`, a damaged line `500 metrics_unreadable`. For T9: carrying a run on (Continue) on the machine drops the rows after its checkpoint and writes them again, so a copy appended by `next` can then disagree with the machine; T9 should compare the report's `step` with the copy and say so.
- **T6, the client's row reader was wrong on real rows.** A run with "Record gradients by layer" writes `layer_grad_norms` with keys "block 1" and "final layer norm"; `schemas.ROW_KEY` refused the space, so every metrics page of such a run failed. `ROW_KEY` now also allows U+0020 (no other white space). Found by `test_real_client_reads_a_real_run`, a 4-step CPU run with phases, layer gradients, weight updates and snapshots on, read through the real `FleetClient`.
- **T6, the machine's screens.** `GET /api/runs` and every route answering one run (`_run`) gain `sent_by: {"name"} | null`. Runs list (table and phone) shows "Sent by <name>"; the run page says "Sent by <name>. It trains in this lab like any other run, and you can stop or delete it here." The `test_run_environment.py` static guard now lists `fleet/received.py` among the GPT admissions that write the record.
- **T6 review (21 December 2026).** Changed: (1) a refusal of `POST runs` leaves the machine only through `plain_error` at the route: a resend of a request whose run the store could not read relayed `run_unreadable`, whose hint names the data folder (and with it the user name). (2) The settings a control lab may send are a written list (`peer_run_routes.SETTINGS`), not "every GPT field but five": a field added to the GPT kind later is refused from a control lab until someone adds it on purpose, and a test fails until each field is in the accepted or the refused list. (3) Request and refusal records moved out of the control lab's folder into two shared folders, `fleet/received/requests/<controller>-<request id>.json` and `fleet/received/refused/<controller>-<request id>.json`, and `MAX_REFUSED` (1,000) holds for all control labs together: anyone holding the key can claim any control lab id, so a limit per id and a folder per id let rotating ids fill the disk. A control lab's own folder (`<controller>/runs/`) is now made only when a run of its is admitted. (4) `schemas.ROW_KEY` allows a space only between words (no space at either end, never two together), so a machine cannot show a key such as "loss " beside "loss". (5) A lab name of 80 characters with no space widened the Runs list to 697 px and the run page to 779 px at 390 px; both now wrap it (`overflow-wrap: anywhere`), checked in `e2e/wide-text.spec.ts`. Tests added: the client receives `fleet_data_missing`, `fleet_request_reused`, `fleet_row_too_large`, `metrics_unreadable` and `fleet_run_deleted` as errors; a refusal is answered again once the queue has room (the earlier test passed with the refusal record ignored). Measured: a page read counts the rows before `after` from the start of the file every time, about 13 ms at the end of a 38 MB, 100,000-row `metrics.jsonl` on the owner's Mac, so a poll every 2 s costs under 1 % of a core; left as it is. Left for T8: Delete lab data and Storage do not yet know `fleet/` (the received records keep control lab and run names after the runs are deleted; the T2 note gives the `fleet` collection to T8). Left for T9: rows rewritten by Continue (see "pages" above); a key holder can fill the disk with runs down to the lab's own low-disk floor exactly as the Train screen can (queue of 10, the run's own checkpoint and snapshot settings, saved-file limits apply), which the design accepts.
- **T5 (built 21 December 2026).** *Protocol header:* the code changed, not the spec: step 1 takes any one value of `X-Modellab-Fleet-Protocol` and every value but `1` is the unsigned `409` (this replaces T3's "1 to 6 digits"). *Streams:* `peer_auth.body_verified(request)` says whether a streamed body ended matching its hash; the upload keeps nothing otherwise. *Announce* writes nothing (held in memory for 600 s); the same announcement again gives the same upload; while that identity's dataset builds it is `409 fleet_dataset_building`; at most 2 uploads in progress (announced, streaming or building: `409 fleet_receive_busy`); `disk_low` (507) unless 1 GiB plus twice the size is free counting uploads still to arrive, checked at announce and again before the first byte is written; a stream still marked arriving 180 s after it began is dropped with its folder. *Upload:* a repeated PUT of an upload already received reads and verifies the body, drops it and gives the same 202; only the manifest and Parquet shards are unpacked (the build reads nothing else) and the ZIP is removed once unpacked; a duplicate member name is refused by `checked_archive` first (`invalid_archive`, 400), not `fleet_export_names` (400); `fleet_private_differs` is 409. Other codes: `fleet_upload_in_progress` 409, `fleet_dataset_unknown` 404, `fleet_dataset_missing` 409, `fleet_tokeniser_mismatch` 400, `fleet_tokeniser_invalid` 422, `invalid_request` 422. *After the build:* `received_from` also holds the announced `train` and `validation`; the hash comparison runs on the build's own thread when it ends (`builds._start(after=)`) and again at each status; a refused dataset's status is remembered in memory (256, lost on restart, then `404 fleet_dataset_unknown`); a received dataset cannot be retried (`dataset_not_retryable`); a failed build's message has the data folder's path replaced. *Network mode:* the build child's chosen-folder rule (`MODELLAB_ROOTS`) exempts only an export inside the lab's own `fleet/incoming/` (`build_process._received_export`), else a networked machine could never build what it received. *Tokeniser:* `tokenisers.store.checked_tokeniser` refuses anything the lab's `to_json` would not write (exact fields, distinct single characters, merges of earlier tokens only, each token at most 64 KiB and all at most 16 MiB) before the lab's own reader loads it. *have:* hashes of older datasets' text files and of tokenisers are cached by (device, inode, size, mtime, ctime). *Delete lab data:* `reset_data.COLLECTIONS["fleet"]` added with the design's words (T8 adds the same line). *Round trip:* records, text files (format 1), converted, converted with stored split rows, linked folder in place, cleaned: all six keep both split hashes.
- **T5 review (21 December).** Changed: a byte-pair tokeniser that merges the same pair twice is refused (training never learns one twice); the staging folders are checked and made `0700` through the opened folder (`O_NOFOLLOW`, `fstat`, `fchmod`), not by path, which raised `NotImplementedError` where there is no `lchmod`; one received ZIP is unpacked at a time, because its manifest is parsed in the lab's own process and a 16 MiB manifest of empty objects took about 480 MB (measured); "Received from <name>" wraps, since an 80-character name without a space widened the dataset page to 941 px at 390 px. Pinned: which paths `_received_export` admits. Left: the manifest parse itself (moving the private and shard checks into the build child would bound it, at the cost of the PUT's `409 fleet_private_differs`); hostile Parquet is read in the build child with the limits a hand-added export gets, which on macOS has no memory limit; a key holder can keep both receiving slots, and with back-to-back uploads keep Delete lab data waiting (denial of service is not protected; replacing the key ends it); a dataset the machine's person deleted answers `404 fleet_dataset_unknown`, not the design's `410`; a received character tokeniser may list up to 1,114,112 characters, so task 6's admission must bound the model a vocabulary that size makes.

Task 9 (built 21 December 2026):

- **T9, the request id is the server's.** `POST /api/fleet/machines/{machine}/send-preview` takes only `{"run"}`; the control lab makes the request id there (`secrets.token_hex(16)`) and writes `fleet/sends/<request id>.json` before any data or settings leave, so a retry, a crash or a double click can never make a second run. The preview answers the send's view plus `confirmation`, the SHA-256 of what was shown and what it was made from (the run's settings and data identities, the dataset's id, name, private mark and fingerprint, the tokeniser's hash, size and private mark, the export's hash, the machine's identity, address, short key id and added time). `POST /api/fleet/sends` takes `{"request_id", "confirmation", "device", "send_data", "confirm_private"}` (machine and run come from the preview, never from the page); it makes no exchange, and refuses `fleet_send_changed` (409) if anything bound changed, `fleet_preview_expired` (409, `PREVIEW_SECONDS` = 600, as a deletion token), `fleet_device_unavailable` (422: not `auto` or a device the machine reported), `fleet_data_needed` (409), `private_dataset` (409; the private confirmation is stored with that send only). The same confirmation twice answers the same send; a different one after confirming is `fleet_send_confirmed` (409). Every route that connects (preview, send, advance, abandon, progress, stop) needs the page header, POST ones too.
- **T9, what is shown.** `leaving` lists the dataset (`name`, `bytes` of the ZIP, `passages`, up to 50 source labels and `sources_total`, `documents`, `private`), the tokeniser (`kind`, `vocab_size`, `bytes`, `private`: private when the text it was fitted on is, also another dataset's, and when that cannot be read) and the settings (`name` "Run <id>", `bytes`); also `settings`, `not_sent` (the local config's other keys), `run_name`, `controller_name`, `address`, `address_kind` (`client.last_address.kind` of the hello), `plain_http` (the signed-but-readable sentence), `devices`, `lab_versions`, `private_needed`. Only `send.SEND_SETTINGS` (the design's list, written out; a test pins it to the GPT kind's fields less the data and storage ones) is sent; the machine's own list decides, and its `invalid_request` refusal reaches the page in its words. A run of another kind, or one marked as a lesson, native fine-tuning, Tiny laboratory or `gpt2_product` run, is `fleet_kind_unsupported`; one without `trained_on` is `fleet_data_unrecorded`; one whose dataset text or tokeniser is no longer exactly what it trained on is `fleet_data_changed` (all 409, before any exchange). `input_evidence` is on every GPT run and is not a marker. `fleet_layout_unsupported` is not needed: T5 measured all six layouts round-tripping.
- **T9, the export.** `datasets/export_routes.export_to_outbox(data_dir, dataset_id, folder, *, confirm_private)` runs the export child the browser's export uses (its body was split into `_approved`, `_private`, `_checker` and `_write`, unchanged in behaviour) into `fleet/outbox/<request id>/` (0700) and leaves only `dataset.zip` (0600). The preview makes it with `confirm_private=True`, because it never leaves this computer before the person's confirmation. Before export, a split whose characters exceed the 16 MiB member bound is refused; after it, the ZIP's size against `min(MAX_UPLOAD_BYTES, hello.max_dataset_bytes)` and the archive against `formats.checked_archive`: a refusal is the preview's `refusal` (`fleet_data_too_large` with `bytes` and `limit`), the send ends `refused`, and its export is removed. The outbox goes when the upload is accepted (or announce finds the dataset held), when the send ends or is abandoned, and at start-up (`send.clear_outbox`, from `create_app`); a confirmed send that needs it again (after a restart, or a resend) makes it again and checks the text hashes and private mark are those confirmed. At most `MAX_OPEN_PREVIEWS` = 4 unconfirmed previews (each may hold 50 MB) are kept; a new one drops the oldest, and expired ones go too; at most `MAX_SENDS` = 200 records, oldest finished first.
- **T9, advancing.** `POST /api/fleet/sends/{id}/advance`: at most one exchange (`announce`, `upload`, `preparing`, `tokeniser`, `run`); a second request while one runs is `fleet_send_busy` (409). Before every step but `preparing`, the address is resolved again and a different kind stops the step (`fleet_address_changed`, 409). Data lost on the machine (`fleet_dataset_unknown`, `fleet_dataset_missing`, `fleet_data_missing`, `fleet_upload_unknown`) is sent again only if this send was confirmed to send it, at most `MAX_RESENDS` = 2 times, then `fleet_data_lost`; if it was not sent by this send, `fleet_data_gone` (look again). A `refused` dataset status with `fleet_data_mismatch` ends the send (`fleet_data_mismatch`), another failed build `fleet_dataset_failed`. Any other signed refusal from the machine ends the send with the machine's words (the `fleet_refused` body); any other error (unreachable, clock, key, identity, busy here, this lab's store) is kept on the record as `error` and the step stays, for the page to try again or abandon. `create_tried` is written before the first `POST runs` leaves; a lost answer is asked again with the same request id. `POST .../abandon` ends a send not yet done (`fleet_send_done`, 409, otherwise), removes its export and answers `abandoned_at_step`; `left_on_machine` names what stayed there.
- **T9, the copy.** `fleet/runs/<machine>/<run id>/` holds `record.json`, `status.json`, and `metrics.jsonl` and `hardware.jsonl` with one `{"fetched_at", "row"}` a line (0600, folders 0700). `GET .../progress` does not take `after` from the page: the control lab asks each page from one row before its copy's end and appends only if that row equals its last row (canonical JSON of the row as `schemas.py` read it); a missing or different row, or a report whose `step` went backwards, marks the copy `diverged_at`, counts `refetches`, and the next request empties it and fetches it from the start (at most three exchanges a request: report, one metrics page, one hardware page). Caps as the design (200,000 rows each, 64 MiB together, `copy.full`); before each append the free disk must keep `DISK_RESERVE_BYTES` (`disk_low`, 507, kept as the state). A crash between an append and the status write is undone at the next request (the files are cut back to the counted bytes). `GET .../copy?after=&hardware_after=` reads the copy back through `schemas._row` again, at most 2,000 rows each, and stops at a damaged line (`damaged: true`). Pages are parsed one at a time (`client.PAGE_PARSES` = 1, a semaphore around the page reader, since parsing happens after the exchange's place is given back). One request per copy at a time (`fleet_remote_run_busy`, 409).
- **T9, states.** Progress and stop answer 200 with `{"run": view, "error": <the error body or null>}` (progress also `rows`, `hardware`, `more`, `diverged`; stop also `outcome`: "Could not reach <machine>; the run continues there." when the request cannot have left, else "<machine> did not confirm the stop; the run may still be running there."). A failure never changes or deletes the copy: `last_state` is the error code (`fleet_run_deleted` with `deleted_on_machine_at`, `fleet_not_yours` with `not_yours_at`, `fleet_identity_changed`, `fleet_key_rejected`, `fleet_unreachable`, `fleet_clock`, `fleet_busy_here`, `fleet_machine_unknown`, ...), `last_error` its body, `heard_at` the last answer and `checked_at` the last try. The view: `machine`, `machine_name` (the registry's, else the name when sent), `machine_removed`, `run_id`, `from_run`, `sent_at`, `private` (the dataset's or the tokeniser's), `settings`, `data`, `status`, `step`, `total_steps`, `error`, `losses`, `summary`, `environment`, `trained_on`, `lab_version`, `device`, `heard_at`, `checked_at`, `last_state`, `last_error`, `deleted_on_machine_at`, `not_yours_at`, `stop_asked_at`, `stop_error`, `settled` (finished, stopped or failed), `copy` (`metrics_rows`, `hardware_rows`, `bytes`, `full`, `diverged_at`, `refetches`).
- **T9, removal and reset.** Removing a machine (T8's kind) keeps its copies: they are the person's results, listed with `machine_removed: true` and the name they were sent under; following one answers `fleet_machine_unknown` without connecting. Forgetting a copy is the deletion kind `fleet-remote-run`, id `<machine>-<run id>`, under that run's lock; its listing says the run stays on the machine and is not stopped. Delete lab data removes `fleet/` with sends, exports and copies (T8's collection); Storage lists it under that collection's words; nothing of a copy is in `runs/`, so local runs, the model slot, the saved-file limits and `activity.busy` are untouched (tests).
- **T9, real processes.** `server/tests/fleet_processes.py` (`LabProcess`, `spare_port`, refusing 8321 and 8399) and `test_fleet_processes.py::test_same_tiny_run_on_two_machines`: a control lab and two machines, the sample dataset, a character tokeniser, a 40-step Tiny run sent to each with its data, followed to `finished` with the same text and tokeniser hashes and 40 step rows, and a third send queued behind a busy machine's own run and stopped from the control lab. About 17 to 20 s on the owner's Mac; marked `serial`; skips with the reason if a process cannot start.
- **T9, for T11.** The web app must poll `progress` every 2 s only while the page is visible and the run is not `settled` (it may ask again at once while `more` is true), and `advance` every 2 s only while visible, as the design says; the server has no timer and refuses overlapping requests per send and per copy. Row values nested inside a row (for example `layer_grad_norms`) are cleaned JSON but not typed by `schemas.py`: `LayerGradientsChart` and `RunTiles` compare those values as numbers, so a remote row must be checked `typeof value === "number"` before it reaches them (no web code uses `dangerouslySetInnerHTML`; keys reach React as text).
