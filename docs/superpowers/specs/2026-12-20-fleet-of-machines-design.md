# A fleet of machines: design

Status: designed under the owner's delegation, 20 December 2026 (the owner chose this
project with "You choose" and delegated the design choices). Nothing here is built. Every
choice below that the owner has not seen is listed under "Decisions for the owner to
confirm" at the end. Reviewed the same day by a second agent with a security focus, who
tightened the signing protocol into a normative form with test vectors, corrected
claims about the export, admission, errors and logging against the code, and added
decisions 13 to 20. Epic: lab-166. Teaching standard: lab-sf8. Related hardware tickets:
lab-mn5 (NVIDIA metrics on a real CUDA machine) and lab-7va (accelerator weight-update
measurements). Programme: item 3 of `2026-11-28-deeper-look-design.md`; builds on its
section Q (network mode) and section S (what the hardware is doing).

The plan for the first release is `docs/superpowers/plans/2026-12-20-fleet-of-machines.md`.

## Intent

The owner's brief (29 November 2026): "if we have multiple clients I want that also to be
a thing so I can manage a fleet". One lab, the **control lab**, becomes the place from
which a person sees and uses several other machines that each run the lab (a Mac, a
Linux computer with an NVIDIA card, a Raspberry Pi, a container): add a machine by its
address and a key; see its state; send it a run; follow the run live; bring the results
back and compare them across machines; notice when machines run different versions.

Why it belongs in a teaching lab: the most common real question after "my run is slow"
is "would another computer be faster, and why?". Answering it honestly means running the
*same* run on two machines and comparing measured numbers, and understanding what each
number does and does not say (an Apple GPU and an NVIDIA card report memory differently;
a first step includes warm-up; a Raspberry Pi has four slow cores and little memory). The
fleet teaches the hardware and operations side of training: which machine holds the data,
which does the arithmetic, what crosses the network, and what goes wrong when a machine
disappears halfway through.

Who uses several machines and why, in plain words, as the guide will say it:

- A person with a laptop and a desktop with a graphics card trains on the desktop but
  wants to start and watch runs from the laptop on the sofa.
- A class or club has a few mixed computers and wants to give each the same small run to
  see how much the hardware matters.
- In industry, the same idea at scale is a scheduler that sends training jobs to a pool of
  GPU machines; the lab shows the bare bones of that (a queue on each machine, a control
  point that chooses where work goes, results that stay where they were made).

## What exists today (read in the code, 20 December 2026)

- **Network mode** (`server/modellab/config.py` `Network`, `network_settings()`):
  switched on at start-up only, by `MODELLAB_NETWORK=1`, with `MODELLAB_ROOTS` (required),
  `MODELLAB_HOSTS`, `MODELLAB_BIND` (default `0.0.0.0` in network mode) and
  `MODELLAB_REQUIRE_ACCESS_TOKEN` (default `1`; the owner's own home deployment sets `0`,
  see `2026-12-01-network-token-option-design.md`). There are no command-line flags.
- **The access token** (`server/modellab/access.py`): `secrets.token_urlsafe(32)` in
  `<data>/access-token`, mode `0600`, owner and size checked on every read. The browser
  cookie `modellab_access` is an HMAC of the token (HttpOnly, SameSite=Strict, a session
  cookie). `Authorization: Bearer <token>` is accepted. `AccessMiddleware` guards `/api*`
  and `/v1*` (HTTP and websocket) except `POST /api/access` and loopback peers, compares
  in constant time and rate-limits wrong guesses per address. Sign-out clears that
  browser's cookie only.
- **Host and origin checks** (`server/modellab/hosts.py` `TrustedHostMiddleware`, the
  outermost middleware): one `Host` from the allowed list, a same-origin `Origin` if one is
  sent, and `Sec-Fetch-Site: cross-site|same-site` refused on `/api` and `/v1`. This is the
  DNS-rebinding and cross-site protection. There is no CSRF token and no Referer check.
- **Connecting out** only because the person asked: `require_page` refuses a GET that
  connects out unless the lab's own page sent `X-Modellab-Page: 1`; existing outbound
  clients use `httpx` with `trust_env=False` (and `follow_redirects=False` in the agents
  lab). `httpx` 0.29 is already a dependency. There is no TLS anywhere on the server side,
  and `cryptography` is not in the lock.
- **Content security policy** (`hosts.py` `CONTENT_SECURITY_POLICY`): `connect-src
  'self'`, so the browser cannot talk to another lab directly. All fleet traffic must go
  through the control lab's server. That is the right shape anyway: keys stay on servers.
- **`GET /api/system`** (`app.py`) already reports machine name, `version`
  (`metadata.version("modellab")` plus `+<git short hash>` in a checkout), CPU count,
  operating system, container flag, memory, free disk in the data folder, devices
  (`mps`, `cuda`, `cpu`), torch version, threads and `activity` (active run, queued
  count, tasks, downloads, inspections, `busy`).
- **Runs** (`server/modellab/training/`): `POST /api/runs` with `{kind, config}`;
  `admit_run` → `check_queue_room` (10 waiting, `queue_full` 409) → `check_can_train` →
  `create_runs`. Training runs on a **thread in the server process**, one at a time; the
  queue is every run with `status == "queued"`, persisted, oldest first. Datasets and
  tokenisers are named by local 12-hex ids; at admission the worker records
  `config.trained_on` with the dataset's `fingerprint`, each split's `text_sha256`, the
  `dataset_private` flag and `tokeniser_sha256`. `POST /api/runs/{id}/stop` stops a queued
  run at once and an active one between steps after a save. Live progress is the shared
  SSE stream `GET /api/events` (`run.step`, `run.eval`, `run.status`, `run.hardware`, ...).
- **What a run records for comparison**: each `run.step` row has `input_tokens`,
  `step_duration_s` and `tokens_per_s`; each `run.eval` row has `train_loss`, `val_loss`
  and a generated `sample`; `hardware.jsonl` has a sample every 2 s; on finishing,
  `status.json` keeps `hardware_summary` = `{peak_rss_bytes, peak_gpu_bytes,
  mean_tokens_per_s (harmonic mean over steps), duration_s, device}`. There is **no
  record of the lab or torch version with a run**, and step rows have no wall-clock time.
- **Comparison** (`web/src/features/runs/CompareRuns.tsx`, `/runs/compare?ids=a,b`): loss
  chart, a table with mean tokens/s and peak memory, the settings that differ, samples at
  matched evaluations, and where time goes. Experiments (`training/experiments.py`) are
  guided pairs of runs tagged in `config.json`.
- **Datasets** carry `private: bool`; `POST /api/datasets/{id}/export` writes a portable
  export (a folder or a ZIP; private needs `confirm_private`), and a folder holding
  `model-lab-export.json` imports as an ordinary dataset source. Tokenisers have no export.
  What an export holds (`datasets/export.py` `write_export`): each split three times
  (`<split>.txt`, `<split>.jsonl` and zstd Parquet shards of up to `SHARD_BYTES` =
  100 MB), a `README.md` card, and `model-lab-export.json` whose `sources` and `files`
  lists carry the dataset's source labels and document names. In a ZIP the Parquet is
  stored, the rest deflated. Importing: an export is recognised only as a **folder**
  source (`datasets/builds.py`), checked by `_check_local_source`, which refuses any
  folder inside the lab's own data folder (`source_contains_data`) and, in network
  mode, any folder outside `MODELLAB_ROOTS`; the dataset is then built **asynchronously**
  in the dataset build child (`build_process.py`, `read_export`). The ZIP bounds of
  `datasets/formats.py` (`MAX_INPUT` 50,000,000 bytes, `MAX_EXPANDED` 64 MiB,
  `MAX_ENTRIES` 2,048, `MAX_MEMBER` 16 MiB, `MAX_RATIO` 200) belong to the document ZIP
  import (`archive_uploads.py`), which copies members into uploads and never extracts
  an export; `MARKER_BYTES` (32 MiB) is larger than `MAX_MEMBER`.
- **Errors** reach the browser as `{"error": {"code", "message", "hint"}}`
  (`errors.py` `LabError`; `hosts.refuse` uses the same shape). There is no `fix` field.
- **Admission** (`training/worker.py`, locked): `admit_run(worker, kind, config,
  prepare)` = refuse the native marker, `worker.check_queue_room()`, `prepare` (default
  `check_can_train`), `worker.create_runs([NewRun(kind, config, inputs)])`. It takes no
  run id. `create_runs` accepts `NewRun(..., run_id=RunStore.new_id())`, as
  `tiny/service.py` and `fine_tuning/native.py` already use. Paths that create runs:
  `training/routes.py` (`POST /api/runs`, the training lesson, experiments at line
  ~417), `tiny/service.py`, `fine_tuning/native.py`, `lab.py` (embedding),
  `tuning/chat_run.py` and the locked `fine_tuning/gpt2_training.py`. Run ids are 12
  lowercase hex (`RunStore.new_id`, `_ID_PATTERN`).
- **Middleware order**, outermost first: `SecurityHeadersMiddleware`,
  `TrustedHostMiddleware`, `AccessMiddleware` (network mode only; after the credential
  it also runs `path_policy.verify(binding)`, the data-folder identity check),
  `ResetMiddleware`, then the GPT-2 acceptance and retention host middlewares.
- **Logging**: uvicorn's access log is **on** when network mode is off (`__main__.py`
  turns it off only in network mode, because it prints the whole request target), so a
  loopback-only machine logs every request path and query.
- **Delete lab data** (`reset_data.py`) removes an explicit `COLLECTIONS` list; a new
  top-level folder is not removed unless it is added there. `access-token` is kept.
- **Deletion** goes through one preview-and-confirm route for every kind
  (`deletion.py`); no per-person ownership exists.
- **Source locks**: `runtime/*/source-hashes.json` lock, among others,
  `server/modellab/training/worker.py`, `training/custody.py`, `training/auxiliary.py`,
  `training/continue_confirmation.py`, `training/gpt2_ownership.py`, `kinds/gpt2_kind.py`
  and the GPT-2 and Qwen files. `training/routes.py`, `training/runs.py`,
  `training/loop.py`, `hardware.py`, `access.py`, `hosts.py`, `config.py` and `app.py` are
  not locked. **This design needs no edit to a locked file** (see "Locked files").
  `admit_run`, `check_can_train`, `create_runs` and `TrainingWorker.stop` are *called*
  from unlocked code, which the locks allow.

## Goals

1. Add a machine by address and key, with its identity pinned; remove it.
2. See each machine's state: reachable or not and since when, machine name, operating
   system, devices, memory, free disk, lab version, fleet protocol version, what it is
   training (its own runs without their names), its queue length.
3. Send one run to a chosen machine: the exact settings of a run already made in the
   control lab, with the data it needs, which leaves the control lab only after an
   explicit confirmation for that send.
4. Follow the sent run live from the control lab.
5. Stop it from the control lab.
6. Compare a run made here with the same run made there: tokens per second, time to a
   validation loss, peak memory, where the time goes, with what is not comparable said.
7. See when two machines run different lab versions, and be refused plainly when they
   cannot work together.
8. Teach all of the above with one concrete example followed end to end.

## Non-goals (first release)

- Guided experiments sent as a pair, and "send to whichever machine is free" (release 2).
- Moving weights: checkpoints and snapshots stay on the machine that made them. No Explore,
  Chat, Continue, archive or retention of a remote run from the control lab (release 3).
- Deleting anything on another machine from the control lab. The other machine's person
  deletes there, through that lab's own Storage and Runs.
- Runs of any kind other than an ordinary GPT run (`kind: "gpt"`); no GPT-2, Qwen, chat
  tuning, embedding, n-gram or lesson runs.
- Encryption of the traffic (see "Plain HTTP and what is not protected").
- Splitting one run across machines (data or model parallel training). The lab trains a
  run on one machine; the fleet only chooses which.
- Discovery of machines on the network (mDNS, broadcast). A machine is added by address.

## Anti-goals (failure even if it works)

- A remote run that looks local: a row without its machine, a number without its source
  and time, a button that cannot work on a remote run.
- A key or token in the browser, a URL, a log line, an event, an export or an error.
- Data leaving the control lab without the person having confirmed that send.
- The control lab or a machine connecting out on its own timer, at start-up, or because a
  peer asked it to.
- A comparison that ranks unlike hardware on a number that means different things on each
  (for example Apple GPU "allocated" bytes against NVIDIA "allocated" bytes as if equal).
- Any weakening of network mode's existing protections to make the fleet work.

## Approaches considered

**A. The control lab's server talks to each machine's server over a narrow, signed
machine API (chosen).** The browser talks only to its own lab, as now. The control lab
holds each machine's key and makes one signed HTTP request per person-caused browser
request. Each machine exposes a small, separate API under `/api/fleet/peer/v1/` that
accepts only signed requests and can do only a listed handful of things. Trade-offs: new
server code on both sides and a signing scheme to get right; in return the key never
crosses the network, every answer is authenticated, the content security policy and the
access token stay exactly as they are, and what a controller may ask is a short list.

**B. The browser talks to every lab directly.** Rejected: it needs `connect-src` widened
to arbitrary addresses, cross-origin requests that the origin checks exist to refuse,
and every machine's token held in the browser. It undoes network mode's protections.

**C. Machines push their progress to the control lab.** Rejected: the control lab would
have to accept connections from other machines, which gives a hostile machine something
to ask of it, and machines would connect out on their own timers. Pull from the control
lab, caused by the person's open page, keeps every connection attributable to an action.

**D. Drive other machines over SSH.** Rejected for the product (needs SSH accounts and
keys, a shell on the far side, nothing for a container or a Pi set up only for the lab),
though an SSH tunnel stays the recommended way to *encrypt* fleet traffic (below).

## Words used

- **Control lab**: the lab the person is using, from which they add machines and send runs.
- **Machine** (on screen) or **peer** (in code): another lab that has been started with
  fleet access on and can accept work from a control lab.
- **Fleet key**: a 256-bit secret a machine makes for itself, shown in its terminal, that a
  control lab must hold to use it. Separate from the access token.
- **Machine identity**: a random 128-bit id a machine makes once and keeps in its data folder.
- **Fleet protocol version**: an integer, `1` in the first release, naming the shape of the
  machine API. Distinct from the **lab version** (`version` in `/api/system`).

## Security first

### Threat model

Assets: the control lab's data (private datasets above all), each machine's data, disk and
compute, each fleet key and access token, and the truth of the results shown.

| Threat | What it could do | What stops it (first release) |
|---|---|---|
| A hostile machine on the network that has no key | Drive a machine; pretend to be one; make it work or write | Every request and every answer is signed with the shared fleet key; without the key nothing verifies. The signature is checked from the headers alone (the body's hash is a signed header), so an unsigned caller makes the machine read no body, write nothing and sign nothing: its refusals are unsigned and identical apart from the three codes in "Verifying a request". Failed signatures are rate-limited per address with a limiter of the access token's numbers. |
| Someone watching the network | Read traffic; steal a credential | The key is never sent by the fleet protocol, only signatures. The *content* (settings, progress rows, generated samples, machine reports, controller ids, and dataset text, document names and tokeniser when the person sends them) is readable: not protected, said plainly, with the tunnel or private network as the remedy. The key *is* readable on the network once if the person types it into a control lab they reach over plain HTTP from another computer; the add form says so. |
| Someone changing traffic in flight | Alter a run's settings, forge results | The request signature covers method, Host, raw path, raw query, time, nonce, controller id and the body's SHA-256; the answer's covers the machine identity, the controller id, the request's nonce and signature, the status and the answer body's SHA-256. Every field has a fixed alphabet without the separator, so the joined text is unambiguous. A changed byte fails. |
| Replay of a recorded request | Send the same run twice, stop a run | Each request has a 128-bit nonce and a time; a machine refuses a time more than 300 s from its own clock and any nonce it accepted in the last 660 s. The nonce memory is lost when the machine restarts, so a request recorded in the 300 s before a restart can be replayed once after it. The real defence is therefore that **every operation is idempotent**: run creation is keyed by a request id kept on disk, dataset and tokeniser receipt by identity, stop of a stopped run changes nothing, reads change nothing. Tests pin each. |
| Replay of a recorded answer | Show stale or wrong results | The answer's signature covers the request's nonce and signature; the control lab checks both against the request it just sent. |
| A stolen fleet key (from the control lab's disk, or a second control lab given the same key) | Use that machine through the machine API | Only the listed operations: queue GPT runs (within the machine's queue limit of 10), send data (within size and free-disk limits), read and stop runs sent by a control lab. The controller id is chosen by the sender, so **anyone holding a machine's key can claim any control lab's id** and read or stop the runs sent under it: the per-controller split keeps two honest control labs apart, it is not a boundary against a key holder. Also learnable with the key: whether the machine holds a dataset or tokeniser of given hashes (`have`), and its hardware and activity. No deletion, no file paths, no settings, no browsing, no names or data of the machine's own runs. Remedy: replace the key on the machine (delete `fleet-key`, restart), which cuts off every control lab using it. |
| A key holder filling the machine | Fill its queue or disk; send a run the machine cannot hold | Queue: the ordinary limit of 10 waiting runs. Disk: each received dataset is at most 50,000,000 bytes and is refused unless the machine keeps at least 1 GiB plus twice its size free. Added on 24 December 2026 (lab-cuo, the owner's decision of 22 December): received tokenisers are marked (`received.json`) and at most 16 are kept from one control lab and 48 in all (`fleet_tokenisers_full`), and received datasets likewise, uploads still to arrive included (`fleet_datasets_full`); a sent run is refused before it queues past a context of 512, 16,384 tokens a step, 20,000 steps, 30 million parameters, or an estimated peak memory while training over half the machine's reported memory (`fleet_run_too_large`, `fleet/run_limits.py`; until 25 December the estimate left out activations and the limit was a quarter, which let a run estimated at 0.47 GB peak at 10.4 GB; it now counts what each layer keeps for the backward pass, `kinds/memory.gpt_training_peak`, fitted to measured peaks on a Mac's CPU and MPS); every sent run the machine holds counts, stopped or not, at most 30 from one control lab and 100 in all (`fleet_sent_runs_full`), and only deleting one frees its place. Said in the guide; the machine's person sees and deletes received data in Datasets, Tokenisers and Storage. |
| A stolen access token of the control lab | Use the control lab, including its fleet | Same as today: the access token already grants the whole lab. The fleet adds the machines' narrow APIs to what it reaches. Said in the guide. |
| A malicious or broken machine that *holds* the key | Lie about results; send huge or malformed answers; stall; write outside the fleet folder; show its own words as the lab's | Results are labelled "reported by <machine>", never presented as measured here. Every answer is bounded in size and in total time (not only per read), parsed against a strict schema (finite numbers, bounded strings with control and bidirectional-override characters removed, known fields only), never rendered as HTML or Markdown, and redirects are not followed. Identities and run ids from a machine are used in paths only after matching `^[0-9a-f]{32}$` and `^[0-9a-f]{12}$`. Page cursors must advance by exactly the rows given, and the copy as fetched of one remote run is capped (rows and bytes below). A machine's own error text is shown only as a quoted, labelled line ("<machine> said: …", at most 300 characters); known codes get the lab's own words. |
| The control lab's own page and network used as a scanner (SSRF) | Probe services on the control lab's computer or network | Only a person with access to the control lab can add a machine. The address must be `http://host:port`; the control lab resolves the name itself at every connection, refuses link-local (`169.254.0.0/16`, `fe80::/10`, which holds cloud metadata addresses), multicast, unspecified and broadcast addresses, and its own listening port on any of its own addresses, then connects to the checked address with the `Host` header set to the name. It reports only the error class, never the far side's body. Loopback and private addresses stay allowed: tunnels and home machines need them. |
| A machine of another version | Misread a request or answer | `hello` exchanges the protocol version first; any difference refuses with both versions named. A different lab version with the same protocol is allowed and flagged. |
| The address now answers as a different machine (data folder replaced, another lab on the same address) | Work sent to the wrong machine | The machine identity is pinned when added; a different identity, even with a valid signature, stops all work: `fleet_identity_changed`. |
| A web page in the person's browser (cross-site) | Make the control lab add a machine or send data | Existing Host, Origin and `Sec-Fetch-Site` checks apply to every fleet route of the control lab; GETs that connect out use `require_page`. |
| A machine asking things of the control lab | Anything | Nothing: the control lab exposes no route to machines and never accepts a connection from them. Answers are data, never instructions. |
| Logs on the machine | Keep what crossed | Request paths and queries carry only fixed words, hex identities and integers (names travel in signed JSON bodies), so uvicorn's access log on a loopback-only machine records no dataset or run names. The fleet key is never printed (below). |

### How a machine is added and trusted

1. On the other machine, the person starts the lab with fleet access on (a start-up
   setting, never from a browser): `MODELLAB_FLEET_PEER=1`, together with network mode, or
   alone wherever the existing bind rules already allow the lab to start without network
   mode (loopback, for an SSH tunnel and for tests; or the container's `0.0.0.0` with
   `MODELLAB_CONTAINER=1`, whose `Host` allow-list is loopback names only, so it is
   reached through a port published on the Docker host). On the
   first such start the lab makes `<data>/fleet-key` (32 random bytes, stored as 64
   lowercase hex characters and a newline, mode `0600`, same owner, mode and size checks
   as `access-token`) and `<data>/fleet-machine-id` (16 random bytes as 32 lowercase hex),
   and prints the addresses, the key's **file path**, the command that shows it
   (`cat <path>`, or `docker exec <container> cat /data/fleet-key` in a container), the
   key's short id (first 12 hex of SHA-256 of the 64-character text) and the machine
   identity. **The key itself is never printed**: a lab's terminal output is kept by
   `docker logs`, the systemd journal and redirected start scripts, and the anti-goals
   forbid a key in a log line. (The access token's "shown once" line is older and is not
   changed by this project.)
2. In the control lab, **Machines → Add a machine**: a name the person chooses, the address
   (`http://host:port`, nothing else: no path, user, query or fragment; `https` refused in
   the first release with a reason), and the key. The form says: "Type the key on the
   control lab's own computer, or over a tunnel. A page reached over plain HTTP from
   another computer sends what you type across the network readable."
3. The control lab sends a signed `hello`. If the signature checks, the protocol matches
   and the clocks agree within 300 s, it stores the machine with its pinned identity and
   short key id, and shows both so the person can compare them with the other terminal.
   The control lab's own identity (`<data>/fleet-machine-id`, the same file and format)
   is made at the first add if it does not exist, so a control lab that is not itself a
   machine still has one.
4. The key is held from then on by the control lab's server only.

Fleet access is independent of the access token. A machine whose browser access is open
(`MODELLAB_REQUIRE_ACCESS_TOKEN=0`, as on the owner's home deployment) still requires the
fleet key on the machine API; its start-up message says browser access is open and the
fleet key protects only the machine API. A machine with fleet access off returns 404 on
every `/api/fleet/peer/` path, as any unknown route.

Rotating: there is no browser control to replace a key in the first release. Deleting
`fleet-key` and restarting makes a new one; every control lab using the old one is then
refused with `fleet_key_rejected` and the person removes and re-adds the machine.
A data folder copied to another computer (a cloned Raspberry Pi card) copies the key and
the identity, so the two machines cannot be told apart; the guide says to delete both
files on the copy before its first start.

### Plain HTTP and what is not protected

Decision: **plain HTTP with mutual message signatures**, no TLS, in the first release.

Why: the lab serves no TLS today, has no certificate handling, and `cryptography` is not
a dependency (no new dependencies are allowed without the owner). Self-signed
certificates would need pinning, renewal and an `openssl` that a container or Pi may
lack. Signing with HMAC-SHA256 from the standard library gives what matters most for
control: the key is never on the wire, no machine without it can drive or impersonate
another, nothing can be altered or replayed unnoticed. Network mode already decided the
same for browsers on a trusted home network.

**Not protected, and said on the Machines screen, on the add form, in the send
confirmation and in the guide:** anyone who can see the network traffic can read the
run's settings, its progress and loss rows, the generated sample text in its evaluations,
the machine reports (name, operating system, devices, memory, what it is training), and,
if the person sends them, the whole dataset text (three times over: plain text, JSON
lines and Parquet), its source labels and document names, and the tokeniser. The
protection is **integrity, not confidentiality**: nobody without the key can change or
forge these messages, but anyone on the path can read them. Also not protected: a
machine that holds the key and lies; denial of service (dropping or flooding traffic); a
compromised computer at either end; the key typed into a control lab page reached over
plain HTTP from another computer. Where the content matters, the person uses an encrypted path that
the lab does not need to know about: an SSH tunnel (`ssh -N -L 127.0.0.1:18421:127.0.0.1:8321
name@machine`, then add `http://127.0.0.1:18421`) or a private network tool such as
Tailscale (add the machine's tailnet address). Both are already how the docs reach a lab
from outside the home.

TLS with a pinned certificate fingerprint is release 3, if the owner approves the
dependency it needs.

Review note (20 December 2026): deferring TLS is acceptable for a feature that is off by
default, needs a start-up setting on the machine, is meant for a home network, and asks
for a per-send tick before private text leaves "without encryption". It would not be
acceptable if fleet access were on by default or if private data could leave without
that tick. The send confirmation names the address kind (loopback, private network,
other) so a person sending to an address on the open internet sees it.

### The signature (normative: two implementations must agree byte for byte)

Module `server/modellab/fleet/protocol.py`, standard library only (`hmac`, `hashlib`,
`secrets`, `re`). Everything below is ASCII; "hex" means lowercase `0-9a-f` only.

**Key.** The 64-hex text in `fleet-key` (without its newline) is the key's text form;
the HMAC key is its 32 decoded bytes (`bytes.fromhex`). Short key id: the first 12 hex
of `sha256(<64-hex text as ASCII>)`. Signatures are `HMAC-SHA256(key, text)` written as
64 hex.

**Request headers** (names case-insensitive as in HTTP; each must appear **exactly
once**; a missing, repeated or malformed one refuses the request):

| Header | Value (full match) |
|---|---|
| `X-Modellab-Fleet-Protocol` | `1` (any other value: protocol refusal below) |
| `X-Modellab-Fleet-Key` | `^[0-9a-f]{12}$`, the short key id: chooses the message, does not authenticate |
| `X-Modellab-Fleet-Controller` | `^[0-9a-f]{32}$`, the control lab's identity |
| `X-Modellab-Fleet-Time` | `^(0\|[1-9][0-9]{0,11})$`, whole seconds since 1970-01-01 UTC |
| `X-Modellab-Fleet-Nonce` | `^[0-9a-f]{32}$`, 16 bytes from `secrets.token_bytes`, never reused |
| `X-Modellab-Fleet-Body` | `^[0-9a-f]{64}$`, SHA-256 of the exact body bytes (of `b""` when there is none) |
| `X-Modellab-Fleet-Signature` | `^[0-9a-f]{64}$` |

Also on a request: `Host` (exactly one, which `TrustedHostMiddleware` already requires);
`Content-Length` equal to the body's length (`0` or absent for GET); no
`Transfer-Encoding` header (a chunked request is refused, so the length is known before
anything is read).

**Request text**: these ten fields joined with a single `\n` (0x0A), no trailing
newline:

1. `modellab-fleet-request`
2. the protocol header value (`1`)
3. the method: `GET`, `POST` or `PUT` (anything else is refused)
4. the `Host` header value exactly as received; it must match `^[\x21-\x7e]+$`
   (printable ASCII without space, at least one character). The control lab sets `Host`
   itself to `<name>:<port>`: the name lower-cased as typed in the address (an IPv6
   literal in brackets), and the port always written, even 80, so what it signs is what
   it sends.
5. the request path exactly as received before any decoding (ASGI `raw_path`); it must
   match `^/api/fleet/peer/v1/[a-z0-9]+(/[a-z0-9-]+)*$` and equal the decoded `path`,
   so no percent-encoding can appear.
6. the query string exactly as received without `?` (ASGI `query_string`), or the empty
   string; it must be empty or match `^[a-z_]{1,32}=[0-9a-f]{1,64}(&[a-z_]{1,32}=[0-9a-f]{1,64})*$`
   with no key twice. Integers in a query are plain decimal without leading zeros
   (`after=0`, `after=40`). Names and free text never travel in a path or query.
7. the time header value
8. the nonce header value
9. the controller header value
10. the body header value

**Answer headers**, on every *signed* answer: `X-Modellab-Fleet-Protocol: 1`,
`X-Modellab-Fleet-Machine: <32 hex>` (the machine's identity), `X-Modellab-Fleet-Body:
<64 hex>` (SHA-256 of the exact answer body), `X-Modellab-Fleet-Signature: <64 hex>`,
`Content-Type: application/json`, and a `Content-Length` (the machine buffers its answer,
at most the route's answer cap, to hash it).

**Answer text**: these eight fields joined with `\n`, no trailing newline:

1. `modellab-fleet-answer`
2. `1`
3. the machine's identity
4. the controller id from the request
5. the request's nonce
6. the request's signature
7. the HTTP status as three digits (`200`, `401`, `409`, ...)
8. the answer body header value

Only these fields are signed. Content-Type, Content-Length, Content-Encoding and every
other header are not, so neither side may act on them beyond what is said here: the
machine reads a body as JSON whatever its Content-Type, and the control lab sends
`Accept-Encoding: identity`, refuses an answer that has any `Content-Encoding`, and
counts its cap and hashes over the raw bytes received (a decoder would expand a small
compressed answer far past the cap before any check).

The first line differs between requests and answers and the field counts differ (10 and
8), so a signature can never be reused across the two; every field has an alphabet
without `\n`, so the joining is unambiguous. Because the answer covers the request's
nonce and signature, an answer cannot be replayed onto another request, and the control
lab checks fields 3 to 6 against what it sent and the identity it pinned (at the first
`hello`, against the identity in the answer body, which it then pins).

**Verifying a request, in this order** (on the machine, in `FleetPeerMiddleware`):

1. Header syntax, path, query, method, `Content-Length` within the route's request cap,
   no `Transfer-Encoding`. Failure: `401 fleet_signature`, or `413 fleet_too_large` for
   the length; **unsigned**.
2. Protocol header not `1`: `409 fleet_protocol_mismatch` with `machine_protocol: 1`,
   **unsigned** (another version may sign differently).
3. Key id not this machine's short id: `401 fleet_key_rejected`, **unsigned**.
4. Signature over the request text (`hmac.compare_digest` on the 64-hex strings, after
   the syntax check): failure is `401 fleet_signature`, **unsigned**. Failures at 3 and 4
   are counted per client address by a limiter with the access token's numbers
   (`access.WINDOW_SECONDS`, `ATTEMPTS`, `TRACKED_PEERS`, `DELAY_SECONDS`,
   `LOCKED_DELAY_FACTOR`; loopback is not limited); a locked address waits longer for
   its refusal.
   From here on every answer is **signed**.
5. Time: `|request time − machine time| > 300` gives `401 fleet_clock` with
   `machine_time` (whole seconds), so the control lab can say "this machine's clock is
   412 s ahead of this one; set its clock (on a Raspberry Pi without a clock battery,
   connect it to the network so it sets itself), then check again".
6. Nonce: already held gives `401 fleet_replay`; cache full gives `503 fleet_busy`
   rather than evicting an unexpired nonce, because eviction would reopen replay. A
   nonce is admitted only here, after a good signature and time, so only a key holder
   can fill the cache (65,536 entries, each kept 660 s by the monotonic clock: the 600 s
   a request time can stay inside a ±300 s window, plus 60 s for a wall clock stepped
   by network time).
7. Read the body, at most `Content-Length` bytes, hashing as it streams (a received ZIP
   streams to a staging file); a different hash gives `400 fleet_body_mismatch`.
8. Pass the request on, inward (through `AccessMiddleware`'s exemption and
   `ResetMiddleware`), to the route.

Refusals use the lab's error shape, `{"error": {"code", "message", "hint"}}`, with
extra fields beside `code` where named. An unauthenticated caller can therefore learn
only that fleet access is on (401 rather than 404), that the protocol is `1`, and
whether its key id is this machine's (which it can read off the network anyway).

**On the control lab**, an answer is accepted only if all four answer headers are
present and well formed, the identity is the pinned one, the body is within the cap and
hashes to the body header, and the signature verifies; otherwise `fleet_answer_unsigned`.
Before that check it maps only these unsigned cases to plain states: `404` with the lab's
own `not_found` error shape, "fleet access is not on at that address"; `401` with code
`fleet_key_rejected` or `fleet_signature`, "the machine refused the key"; `409` with
`fleet_protocol_mismatch`, the protocol mismatch state, labelled as the machine's
unverified claim; anything else, "did not answer as a Model lab".

**Test vectors** (fixed in `server/tests/test_fleet_protocol.py` and in
`server/tests/fleet_vectors.json`, which holds a list of objects
`{"name", "key", "kind": "request"|"answer", "fields": {…named inputs…}, "body_hex",
"text_hex", "signature"}` so another implementation can be checked against the file
alone). Computed with Python's `hmac` on 20 December 2026:

- key `000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f`; short id
  `6c86c6aac5fb`.
- Request A: `POST`, Host `192.168.1.20:8321`, path `/api/fleet/peer/v1/hello`, query
  empty, time `1766232000`, nonce `0123456789abcdef0123456789abcdef`, controller
  `c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0`, body `{"controller_name":"Laptop"}` (body SHA-256
  `1847b45afcbb720026bd6101d17863e74f626780f9fb4a9c492e129da2656e6e`). Signature
  `c2c19e66e0cd26d8e078c8e5a077a9b9bc868c7aa813dcfa01c16078438b7063`.
- Answer to A: machine `a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1`, status `200`, body
  `{"ok":true}` (SHA-256
  `4062edaf750fb8074e7e83e0c9028c94e32468a8b6f1614774328ef045150f93`). Signature
  `8b77e3855a40602f83e9a910c501cf4548cf099e6b7cefb963367f898c05709d`.
- Request B: `GET`, Host `127.0.0.1:18421`, path
  `/api/fleet/peer/v1/runs/0a1b2c3d4e5f/metrics`, query `after=40`, the same time, nonce
  and controller, empty body (SHA-256
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`). Signature
  `9b831e6caf17a063eca84d1eb9326b1528c976291a20875d9264c46c10f24d0f`.

### What the control lab may ask of a machine

Everything under `/api/fleet/peer/v1/`, all signed, nothing else:

| Request | What it does | Request cap / answer cap |
|---|---|---|
| `POST hello` | Body `{"controller_name": str ≤ 80}`. Answers identity, name, protocol, lab version, torch version, OS, container flag, devices, memory, free disk, `max_dataset_bytes`, queue room, `kinds`, the machine's clock. Never `data_dir` or `roots`, which `/api/system` carries. | 4 KiB / 16 KiB |
| `GET status` | Time, free disk, memory, devices, queue length, the active run as `{kind, status, step, total_steps, device, sent_by_you, run_id}` (`run_id` only when this controller id sent it) without name, dataset or samples | 0 / 64 KiB |
| `POST have` | Body `{"pairs": [{"train", "validation", "tokeniser"}]}` (each 64 hex, at most 16): for each, whether a **ready** dataset with both split hashes **and** a ready tokeniser with that hash fitted on that dataset are held. Answers `{"pairs": [{"dataset": bool, "tokeniser": bool}]}` in order. | 8 KiB / 4 KiB |
| `POST datasets` | Announce one export: `{"train", "validation", "name" ≤ 80, "private": bool, "bytes": int, "controller_name"}`. If a ready dataset with both hashes is held, answers `{"dataset_id", "status": "ready"}` and nothing is uploaded. Else checks free disk (at least 1 GiB plus twice `bytes`) and answers `{"upload": <32 hex>}`; an upload not completed within 600 s is dropped. | 4 KiB / 4 KiB |
| `PUT datasets/{upload}` | The export ZIP's bytes, streamed to a staging file. Checked with the existing `formats.checked_archive` (so its bounds hold unchanged: 50,000,000 bytes, 64 MiB expanded, 2,048 entries, 16 MiB a member, ratio 200) and, in addition, member names must be exactly those `write_export` makes. Unpacked into a private staging folder, then built as an ordinary dataset from that export **by a fleet-only entry** that does not go through `_check_local_source` (which refuses folders inside the data folder); the build is the ordinary asynchronous one. Answers `202 {"dataset_id", "status": "building"}`. The `private` flag is the export marker's (and must equal the announced one); the dataset records `received_from: {"controller", "controller_name", "at"}`. | 50,000,000 / 4 KiB |
| `GET datasets/{dataset_id}` | Only for a dataset received from this controller id: `{"status": "building"\|"ready"\|"failed"\|"refused", "error", "train", "validation"}`. When the build finishes, the machine compares both split hashes with the announced ones; a mismatch deletes the dataset and answers `refused` with `fleet_data_mismatch`. | 0 / 4 KiB |
| `PUT tokenisers?tokeniser=&train=&validation=` | One `tokeniser.json`; the bytes must hash to `tokeniser` (the query name holds no digits, as the query alphabet requires, and is the word `have` uses for the same hash); the dataset with those split hashes must be ready here. Loaded with the lab's own tokeniser reader before it is saved; its type and vocabulary size come from the loaded file, never from the sender. Idempotent: a held tokeniser with that hash on that dataset is returned. | 8 MiB / 4 KiB |
| `POST runs` | Queue one GPT run: `{"request_id": 32 hex, "name" ≤ 80, "controller_name", "settings", "data": {"train", "validation", "tokeniser"}}` | 64 KiB / 4 KiB |
| `GET runs/{id}` | Status, step, total, error, latest losses, `hardware_summary`, environment record, `trained_on` hashes | 0 / 64 KiB |
| `GET runs/{id}/metrics?after=N` | Rows N+1… of `metrics.jsonl`: `{"rows", "next", "more"}`, `next = N + len(rows)` | 0 / 2,000 rows and 4 MiB |
| `GET runs/{id}/hardware?after=N` | The same for `hardware.jsonl` | 0 / 2,000 rows and 1 MiB |
| `POST runs/{id}/stop` | The machine's ordinary `TrainingWorker.stop`; a settled run is returned unchanged | 0 / 4 KiB |

All `runs/{id}` and `datasets/{id}` requests answer `404 fleet_not_yours` for anything
not received from this controller id (the machine's own runs included), and
`410 fleet_run_deleted` when it was received but the machine's person has since deleted
it. Every string from the control lab that the machine stores or shows (`name`,
`controller_name`) is cut to 80 characters with control, format (bidirectional
overrides among them), line-separator, lone-surrogate and unassigned characters removed
and runs of combining marks capped (`fleet/text.py` `clean_text`), and is shown in React
text only.

Run settings on `POST runs`: the GPT fields of `kinds/gpt_kind.py`, without
`dataset_id`/`tokeniser_id` (the `data` hashes replace them; the machine maps them to its
own ids). Refused fields: `token_location_id`, `checkpoint_location_id`, `token_read_mode`
(a control lab cannot choose another machine's storage), `trained_on`, the lesson,
native, tiny-laboratory and `gpt2_product` markers, and any field the machine's GPT kind
does not list. `device` may be `auto` or a device the machine reported.

The machine admits the run with the same steps as `admit_run`, called from unlocked
code, but with a run id it chooses first, so a retry can never make a second run:

1. Under one lock in `fleet/received.py`: if `<data>/fleet/received/by-request/<controller>-<request_id>.json`
   exists, answer its run (or `410 fleet_run_deleted` if that run is gone). Otherwise
   write that record with `run_id = RunStore.new_id()` and `state: "admitting"`
   (written to a temporary name, fsynced and renamed).
2. `worker.check_queue_room()`, `check_can_train(data_dir, "gpt", config)`,
   `worker.create_runs([NewRun("gpt", config, inputs, run_id=run_id)])`: the same checks
   as a run made in the machine's own browser (shape, data length, device, disk, queue,
   the `trained_on` record).
3. Write `<data>/fleet/received/<run_id>.json` and mark the request record `admitted`.
   A refusal at step 2 marks it `refused` with the error, and a retry answers the same
   refusal without trying again (the control lab sends a new request id for a new try).
   A record left `admitting` by a crash is finished on the next request with that id: if
   `runs/<run_id>` exists it is admitted, else admission is tried again with that id.

What a machine may ask of the control lab: **nothing**.

### Where secrets live

Control lab: `<data>/fleet/machines/<machine identity>.json` (name, address, pinned
identity, short key id, protocol and lab version last seen, added and last-heard times)
and `<data>/fleet/keys/<machine identity>.key` (`0600`, owner and size checked on read,
written to a temporary name and renamed). The key is accepted once in the body of
`POST /api/fleet/machines` and never returned, logged, published on the event stream,
written to a run, included in a dataset export or shown again. Removing a machine deletes
both files through the shared deletion preview. **Delete lab data** removes the `fleet`
folder with the rest: `reset_data.COLLECTIONS` gains `"fleet": "Machines added to this
lab with their keys, copies of results fetched from them, and records of runs other
control labs sent here"`. `fleet-key` and `fleet-machine-id` are kept, as `access-token`
is, so a reset does not cut off the control labs using this machine. Machine:
`<data>/fleet-key`, `<data>/fleet-machine-id`, and `<data>/fleet/received/` (below).
Machine identities and run ids are never taken from a machine into a path without the
full-match checks in the threat model.

## Data: what is sent, how a machine gets data it lacks, privacy

Identity for training is what training reads: the `text_sha256` of the train and
validation splits (already in every dataset's manifest and every run's `trained_on`) and
the `tokeniser_sha256`. The control lab asks `have`; a machine that already holds a ready
dataset with both split hashes and a ready tokeniser with that hash uses its own copies,
and **nothing is sent**.

When the machine lacks them, the control lab first writes the export ZIP into a private
staging folder, `<data>/fleet/outbox/<request id>/`, through the export child with
`confirm_private` passed through (a fleet-only entry beside `export_routes.py`, because
the browser export route writes only to a chosen destination folder), and measures it.
The send screen then lists what would leave this computer, before anything does:

- the dataset's name, the export's size in bytes (the text is in it three times: plain
  text, JSON lines and Parquet), its passage count, the source labels and document names
  the export carries, and whether it is private;
- the tokeniser's kind and size; a tokeniser fitted on a private dataset is private too,
  because its vocabulary and merge rules are made from that text;
- the address it goes to and whether that address is loopback (`127.0.0.0/8`, `::1`), a
  private-network address (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`,
  `fc00::/7`, and `100.64.0.0/10`, the range Tailscale uses), or neither ("other"),
  judged on the address the name resolved to for this send, with the plain-HTTP warning.

Sending needs the person to press **Send a copy and the run** for that send. A private
dataset or tokeniser needs, in addition, the box "Send this private data to <machine>
without encryption" ticked, every time; the confirmation is never remembered and never
defaulted. Without it the control lab refuses with `private_dataset`, as export does. The
data goes as the existing portable export (`write_export`, zipped), so a machine
receives exactly what an export would hold and builds it through the existing export
reader. The build is asynchronous; when it finishes the machine compares the split
hashes with the announced ones, and a mismatch deletes the received copy and reports
`fleet_data_mismatch`. A half-failed send (data accepted, run refused) leaves the data on
the machine, and the screen says so and names it. The outbox folder is removed when the
upload is accepted, when the send is abandoned, and at the control lab's next start.

**A send is a short sequence the open page drives**, because building the dataset on the
machine takes a while: announce → upload → wait for `ready` → tokeniser → run. The
control lab keeps `<data>/fleet/sends/<request id>.json` (step reached, dataset id there,
errors) and advances it one step per request from the send dialog or the remote run
page (`POST /api/fleet/sends/{request_id}/advance`, every 2 s while the page is visible).
Nothing advances while no page asks; a send left half-way shows "Waiting: the machine is
preparing the data" and carries on when the page is opened again.

The existing bounds decide what can be sent: the ZIP at most 50,000,000 bytes, at most
64 MiB expanded and **16 MiB a member**, so the larger split's plain text must be under
16 MiB, and the whole export (text three times plus Parquet) under 64 MiB, roughly 20 MiB
of text. Larger datasets are refused before anything is sent, with the size and the
limit; a streamed transfer is release 2.

## Where results live

The run lives on the machine that trained it: its weights, saves, metrics and hardware
rows are in that machine's `runs/<id>/`, in its queue, under its Storage, deletion and
retention, owned by that machine's person. The machine's Runs list marks it "Sent by
<control lab name>" and keeps `<data>/fleet/received/<run id>.json` = `{controller,
controller_name, request_id, received_at, data_identities}` so it knows which control lab
may read it.

The control lab keeps a **remote run record** per sent run in
`<data>/fleet/runs/<machine identity>/<run id>/`: `record.json` (machine, run id, the
local run it copied the settings from, sent settings, data identities, sent at), and a
**copy as fetched**: `metrics.jsonl` and `hardware.jsonl` appended from the pages it was
given, `status.json` last seen, each with `fetched_at`. A page is appended only if its
`next` equals the copy's row count plus the rows given; the copy of one remote run holds
at most 200,000 metric rows, 200,000 hardware rows and 64 MiB in all, and fetching stops
there with "The copy is full; the run's full record stays on <machine>". Before each
append the control lab checks its own free disk as other writers do. This copy exists so a comparison
still works when the machine is off; every screen that shows it says "as reported by
<machine> at <time>". A remote run record is never in `runs/`, so no local tool (Explore,
Chat, Continue, archive, retention, deletion of runs) can mistake it for a local run. A
private-data run's copy carries the private flag, as the local run does, because its
evaluation samples come from that text. Forgetting a remote run deletes only the copy,
through the shared deletion preview, and says the run stays on the machine.

## The environment a run was made in

Runs record no lab or torch version today, and `training/worker.py` is locked. So the
unlocked code that admits an **ordinary GPT run** (`kind == "gpt"`) writes
`runs/<id>/environment.json` right after `create_runs` returns, local or received:
`{version: 1, lab_version, fleet_protocol, torch_version, python_version,
operating_system, machine, devices, threads, recorded_at, when: "admitted"}`. The paths
are `training/routes.py` (`POST /api/runs`, the training lesson, experiments),
`tiny/service.py`, `fine_tuning/native.py` and the fleet's own admission. Other kinds
(GPT-2, chat tuning, Qwen, embedding, MiniLM) are left alone in the first release: their
run folders are read by locked custody and publication code, the fleet sends only GPT
runs, and the comparison needs only GPT. Writing the file changes no existing file of the
run: `config.json` (with `trained_on`) and `status.json` are untouched, so no recorded
identity or hash changes, and a failure to write it is logged and leaves the run as it
is. It is labelled "when the run was queued": the run may already be training when it is
written, a run that waits in the queue through a restart into a newer version trains on
the newer one, and a run carried on later (Continue) may train on another; the
comparison says when the machine now reports a different version. Older runs have no
such file and show "not recorded" for the version.

## Version and capability negotiation

`hello` both ways carries the protocol version. In the first release they must be equal;
otherwise every operation except `hello` is refused, and the machine card reads "This
machine speaks fleet protocol 2; this lab speaks 1. Update the older lab (`git pull`,
then restart it) and check again." A different lab version with the same protocol is
allowed; the card and the comparison show both versions with "Lab versions differ: the
training code may differ, so differences in loss can come from that as well as the
hardware." Capabilities come from `hello`: devices, `max_dataset_bytes`, queue room, and
`kinds: ["gpt"]`. The send screen offers only the devices the machine reported, and says
why a choice is missing.

## States

| State | What the person sees and can do |
|---|---|
| Loading | The quiet loading line per card; a machine card shows its last known state, greyed, while checking. |
| Empty (no machines) | What a fleet is for in two sentences, a diagram of control lab → machine, the exact command to start a lab with fleet access on, and **Add a machine**. |
| Reachable | Name, address, "checked <time>", OS, devices, memory, free disk, lab and protocol version, active run (kind, step of total, device) and queue length. |
| Unreachable | "Not answering since <time>" with the error class (refused, timed out, no route, name not found), the last known state greyed, and what to check: the address and port, that the other lab is running with fleet access on, a firewall. **Check again**. |
| Fleet access off at that address | "A Model lab answers there but fleet access is off. Start it with `MODELLAB_FLEET_PEER=1`." |
| Not a lab | "Something answered at that address, but not a Model lab." |
| Key rejected | "That machine refused the key. If its key was replaced, remove this machine and add it again with the new key." |
| Identity changed | "A different machine now answers at this address (identity changed from <a> to <b>). Nothing will be sent. Remove and add it again if this is intended." |
| Clock differs | The difference in seconds and how to fix it. |
| Protocol mismatch | Both versions, refused, how to update. |
| Lab version differs | A notice, sending allowed. |
| Refused by the machine | The machine's own code and message relayed in a labelled box ("<machine> said: ..."), for example `queue_full`, `device_unavailable`, disk room. |
| Private data | The send confirmation with the extra private box (above). |
| Half-failed | Data sent, run refused: names what is now on the machine. Run sent but the answer lost: "The machine may have queued it"; **Check** re-sends with the same request id, which returns the same run and never queues a second. |
| Preparing the data | "Sent the data; <machine> is building it into a dataset", with the step reached; the page advances the send every 2 s while visible. |
| Data refused | `fleet_data_mismatch`: "The text <machine> built differs from the text here, so it was deleted there and nothing will train on it." Also the too-large refusal with both sizes. |
| Run deleted on the machine | `fleet_run_deleted`: "The person at <machine> deleted this run. The copy here stays until you forget it." |
| Copy full | "The copy is full; the run's full record stays on <machine>." |
| Too many requests here | `fleet_busy_here`: more than 8 requests to machines at once from this lab; "Try again in a moment." |
| Slow | Requests time out (connect 3 s; each read 10 s; and a **total** deadline per exchange of 15 s, 120 s for an upload, so a machine that drips one byte at a time is cut off); the follow view says "last heard <n> s ago" and slows its checks to every 10 s after three failures. |
| Stopping | "Asked <machine> to stop at <time>"; status follows from the machine. If unreachable: "Could not reach <machine>; the run continues there." |

## Following live, and the rule on connecting out

The control lab makes **no outbound request of its own accord**: no timer, no start-up
check, no background polling. Every request to a machine is made while answering a
request from the control lab's own page (`require_page` on GETs, the existing Origin and
Sec-Fetch checks on POSTs): opening Machines checks each machine once and then every 10 s
while the screen is visible; a remote run's page asks for new rows every 2 s while it is
visible and the run is unsettled; pressing **Check again**, **Send**, **Stop** or **Fetch
the latest results** makes one exchange. When the page is hidden or closed, nothing is
asked. After a restart, a remote run shows its last fetched state until its page is
opened. The guide says so in one line.

This is consistent with "the lab connects out only as the direct result of something the
person does" in the same sense as the existing hardware meter and run pages, which ask
the lab while open: opening a page and leaving it visible is the action. `require_page`
proves only that the lab's own page asked, not that a person pressed something, so the
visibility rule is enforced in the web app and pinned by its tests. Every outbound
fleet request runs in FastAPI's thread pool; the control lab allows at most 8 at once
(a semaphore in `client.py`), so slow machines cannot starve the rest of the lab.

## Queues on each side

A sent run joins the machine's ordinary queue in order with its own runs (the queue limit
of 10 counts it); the machine's person sees it and may stop or delete it there. The
control lab's own queue and training slot are untouched by remote runs; remote runs do
not count as the control lab's activity or `busy`. Cancellation from the control lab is
the machine's ordinary stop.

## Honest comparison across unlike hardware

The comparison accepts local runs and remote run records together and adds three columns:
machine, device, lab version (recorded or "not recorded"). Rules:

- **Same run?** The comparison shows whether the settings and data identities are
  identical (the sent settings are the local run's, so they are, unless the device
  differs). Losses are comparable only on the same data and tokeniser, as now.
- **Tokens per second** (tokens/s): measured on each machine by its own clock, per step,
  excluding evaluations and saves (`step_duration_s`). Shown as the existing harmonic mean
  and, beside it, the median of steps after the first 10, labelled "after warm-up",
  because the first steps include allocation and compilation (10 is this design's
  choice, not a measured boundary, and the guide says so). Comparable across machines
  for identical settings; that is the point of the exercise. The CPU thread count from
  the environment record is shown beside it, because each lab uses half its CPUs by
  default (`MODELLAB_THREADS`) and a CPU run's speed depends on it; and anything else
  the machine was doing at the time (its own activity is not recorded with the run) is
  named as a reason two runs on the same hardware can differ.
- **Time to a validation loss**: the person picks a target (default: the higher of the two
  runs' final validation losses, so both reach it); for each run, the sum of
  `step_duration_s` of all steps up to the first evaluation at or below it, in seconds.
  Named "training-step time to reach <loss>", because evaluation and save time are left
  out and step rows carry no wall-clock time. Each run's own clock; never a difference of
  two machines' clocks.
- **Peak memory**: `peak_rss_bytes` is the whole lab process on that machine (it includes
  the server), sampled every 2 s, so a briefer peak can be missed. `peak_gpu_bytes` is
  PyTorch's allocated device memory: on an Apple GPU it shares the computer's memory, on
  NVIDIA it is the card's own. Shown side by side, never as one ranking across device
  kinds; the table says "not comparable: different kinds of memory" when devices differ.
- **Where time goes**: the existing phase timings, only where both runs measured them.
- **Losses** at matched steps: expect them to differ slightly across devices even with the
  same seed (different arithmetic order and kernels); the note says so and shows the
  measured difference, not a claim that one machine "learns better".
- **CPU-only and accelerators**: a Tiny run is placed on the CPU by `device: auto` on
  every machine (fewer than 1M parameters, `AUTO_CPU_BELOW`); the guide uses this to teach
  that an accelerator does not help a model this small, and shows a run with the device
  forced to the accelerator where one exists.

## Teaching

The Machines screen and the guide follow the lab-sf8 standard: purpose and who first, then
one concrete example through text, labelled diagrams and real tables, then the detail in
disclosures.

**The example, end to end.** The person has made, in the control lab, the sample dataset,
a character tokeniser and a Tiny run (the short training experiment's recipe is fixed at
24 updates; the example uses an ordinary Tiny GPT run of 200 steps on the sample with the
character tokeniser, seed 0, `device: auto`). They add a machine, open the run, choose
**Run these settings on another machine**, see that the machine lacks the data, read what
would leave (sample dataset, size and passages as measured, not private; character
tokeniser, size), confirm, follow both, and open the comparison.

**The diagram** (SVG, tokens only, a text alternative and a table equivalent): control
lab on the left, machine on the right, numbered arrows, each labelled with its payload and
its measured size from the example: 1 `hello` (bytes), 2 `have` (two split hashes and a
tokeniser hash), 3 dataset export ZIP (bytes, only if missing), 4 tokeniser (bytes), 5 run
settings (bytes), 6 progress pages every 2 s (rows and bytes per page), 7 stop (if
pressed). Under each machine, what it holds and uses: the control lab holds the original
data, the key, the remote run record and the copy as fetched; the machine holds its copy
of the data, the queue, the arithmetic (CPU or GPU), the memory, the saves on its disk.

**Real numbers only.** The guide's table is measured when it is written, by running the
example between two labs on the owner's Mac, and says so: "Both labs here ran on the same
Mac, so the speeds should be close; the difference is the measurement noise." Rows for a
Linux machine with NVIDIA and a Raspberry Pi say "not measured yet" until the owner runs
the checks in "Check it on your own machines" and the values are recorded.

**Glossary entries** (in `docs/glossary.md`): Control lab, Fleet (of machines), Fleet
access, Fleet key, Machine identity, Fleet protocol version, Lab version, Message
signature, Nonce, Replay, Clock difference, Remote run, Copy as fetched, Training-step
time to a loss, Warm-up (steps). Existing entries reused: Access token, Network mode,
Device, Tokens per second.

**Accessibility and layout.** Every screen works by keyboard (machine cards are a list of
links with the card's state in text; the send dialog is the shared dialog), has no page
scroll at 390 px (cards stack, the comparison table keeps its existing narrow layout),
uses colour and type tokens only, and gives every state a word as well as a status colour.

## Testability on one machine

Every behaviour is testable with two or three lab processes on one computer:

- Each process is `python -m modellab` with its own temporary `MODELLAB_DATA`,
  `PORT` chosen by binding port 0, never 8321 or 8399 (the helper refuses both, as
  `e2e/e2e-port.mjs` does), `MODELLAB_FLEET_PEER=1` on loopback for machines.
- In the server suite: a fixture starts real processes for the end-to-end paths (add,
  have, send data, send run, follow to finished, stop, compare), using `TINY_RUN_CONFIG`'s
  shape with few steps; in-process tests use an `httpx.MockTransport` that forwards to a
  `TestClient` for speed; a **fake machine** (`server/tests/fleet_fake_peer.py`, standard
  library HTTP server, signs with a known key) answers in chosen hostile or odd ways: bad
  or missing signature, replayed answer, wrong identity, protocol 2, clock 400 s off,
  oversized body, slow drip, redirect, non-JSON, NaN, overlong strings, 500.
- In the end-to-end suite (`e2e/fleet.spec.ts`), which runs on GitHub's Linux runner: the
  harness's lab is the control lab; the spec starts one real machine process and the fake
  machine itself on spare ports, as `e2e/network-mode.mjs` starts its own server.

**What stays unverified until a real second machine is used**, and how the owner checks
it (the guide's "Check it on your own machines" lists the commands):

- Real network paths: Wi-Fi drops, latency, firewalls, a name resolved by the home router,
  the Host allow-list with real names and addresses, and that the traffic is readable on
  the network (check: add the machine by name and by address; pull the cable mid-run).
- A Linux machine with an NVIDIA card: CUDA device choice, `peak_gpu_bytes` meaning, a
  forced-CUDA run's speed (with lab-mn5's open questions).
- A Raspberry Pi: whether PyTorch installs and the Tiny run fits; the clock on a Pi
  without network time (the clock refusal); speed and memory pressure.
- A container as a machine: `MODELLAB_CONTAINER=1` bound to `0.0.0.0`, the published port,
  and the Host allow-list.
- Real version differences between two checkouts (simulated in tests by the fake machine).
- Long runs over hours, and a laptop control lab that sleeps.

## Locked files

None. The design calls the worker's existing `check_queue_room`, `check_can_train`,
`create_runs` (with a chosen run id, as `tiny/service.py` does), `TrainingWorker.stop`
and the run store, and adds the environment record (GPT runs only) and the "sent by"
marker outside the worker. Checked in review: no locked reader lists a GPT run's own
folder (the locked GPT-2 publication code lists its checkpoint folder only; chat
ownership lists `chat-tuning-jobs`), which is why the environment record is limited to
GPT runs. `python scripts/relock.py --check` after every task proves it.
If an implementer finds that something truly needs a locked file (for example recording
the environment when a run *starts* rather than when it is admitted), they stop and
report it; the first release accepts the "when queued" label instead.

## Releases

**First release (this plan): add and see machines; send one run; follow it; stop it;
compare it.** Useful alone: a person with two computers can answer "is the other one
faster for this run, and why?" with measured numbers.

**Release 2:** send a guided experiment (both arms to one machine, or each arm to a
different machine); "send to whichever is free" (the control lab asks each machine's
status at the moment the person presses Send and picks one that is idle and capable,
saying why); a fleet overview with each machine's live meter; streamed transfer for
datasets beyond the ZIP bounds; a browser control on the machine to see which control
labs use it and to replace its key.

**Release 3:** bring a remote run's chosen saves home (weights cross the network, so a
per-action confirmation and a size check) so Explore and Chat can open them, marked as
copied; TLS with a pinned certificate if the owner approves a dependency; deleting a
remote run from the control lab with the machine's own preview.

## Decisions for the owner to confirm

1. **Plain HTTP with mutual HMAC signatures, no TLS**, in the first release; encryption
   through an SSH tunnel or a private network tool. Reason: no new dependency, the key
   never crosses the network, and network mode already accepts plain HTTP on a trusted
   home network.
2. **A separate fleet key**, not the access token, so a control lab gets only the narrow
   machine API, and so the owner's deployment with the access token off still requires a
   key for fleet work.
3. **Fleet access is a start-up setting** (`MODELLAB_FLEET_PEER=1`), off by default, like
   network mode; no browser switch.
4. **Results stay on the machine**; the control lab keeps a labelled copy of metrics and
   hardware rows as fetched, never weights, in the first release.
5. **Only ordinary GPT runs, and only the settings of a run already made in the control
   lab**, so the comparison is like for like and no new training form is needed.
6. **Following is pull, caused by an open page** (2 s for a run, 10 s for Machines), never
   a background timer; after a restart nothing is fetched until a page asks.
7. **An environment record for every new run, written at admission**, labelled "when the
   run was queued", because the worker that could record it at start is locked.
8. **Data identity is the two split text hashes and the tokeniser hash**, not the dataset
   fingerprint, because that is what training reads (an imported export may record its
   cleaning differently while holding the same text).
9. **Exact protocol equality** in the first release; a lab-version difference only warns.
10. **No deletion across machines**: the machine's person deletes there.
11. **Dataset transfers limited to the existing ZIP import bounds** (64 MiB expanded) in
    the first release.
12. Words on screen: "control lab" and "machine"; "peer" only in code.

Added by the design review of 20 December 2026 (the build should not start until the
owner has also authorised implementation: lab-166's notes say planning only):

13. **The fleet key is never printed**; the terminal shows its file, the command to read
    it, and its short id. Reason: terminal output is kept in container and service logs.
14. **Every machine operation is idempotent**, because the nonce memory is lost on a
    restart; run creation is keyed by a request id kept on disk.
15. **The per-controller split is a courtesy, not a security boundary**: anyone with a
    machine's key can act as any control lab using that key.
16. **Sending is a sequence the open page drives** (announce, upload, wait for the
    machine's build, tokeniser, run), because importing an export builds asynchronously.
17. **The environment record is written for GPT runs only** in the first release.
18. **What can be sent is bounded by the existing ZIP checks unchanged**, which means
    about 20 MiB of text (a 16 MiB member limit on the larger split's text file).
19. **No per-controller queue quota**: a key holder may fill the machine's queue of 10.
    Recommendation: keep it so for the first release; revisit with release 2's "send to
    whichever is free". (Since 24 December 2026 a machine does count the sent runs it
    holds, per control lab and in all; the queue itself still has no quota.)
20. **Addresses on the open internet are allowed** with the address kind shown and the
    private tick still required. Recommendation: keep; refusing would block VPN tools
    whose addresses are not in the private ranges.

## Risks

- **The signing scheme is new security code.** Mitigation: the normative text and test
  vectors in "The signature", a whole-feature security review by a second agent before
  release, and a small surface (twelve operations).
- **Receiving an export needs a new internal entry into dataset building**, because the
  ordinary folder source refuses folders inside the data folder. The entry must be
  reachable only from the fleet receiver, never from the browser's dataset form.
- **Export then import might not reproduce the same split text hashes** for some dataset
  kinds (old `train.txt` layouts, linked sources). The receiving check refuses rather than
  trains on different text; task 5 measures it for every dataset layout the export
  supports, and an unsupported layout is refused before anything is sent.
- **The machine's thread-based training shares the process with the machine API**; a busy
  machine may answer slowly. Timeouts and the "last heard" display cover it; the request
  handlers do no heavy work.
- **Comparisons invite over-reading.** The notes and the guide's interpretation section
  are part of acceptance, not decoration.
- **Real hardware is unavailable to the build**; everything listed under "unverified"
  stays unverified until the owner runs the checks, and the guide says so.
- **A Raspberry Pi's clock** may be wrong at boot; the clock refusal and its message carry
  the fix.
