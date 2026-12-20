# A fleet of machines: design

Status: designed under the owner's delegation, 20 December 2026 (the owner chose this
project with "You choose" and delegated the design choices). Nothing here is built. Every
choice below that the owner has not seen is listed under "Decisions for the owner to
confirm" at the end. Epic: lab-166. Teaching standard: lab-sf8. Related hardware tickets:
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
- **Deletion** goes through one preview-and-confirm route for every kind
  (`deletion.py`); no per-person ownership exists.
- **Source locks**: `runtime/*/source-hashes.json` lock, among others,
  `server/modellab/training/worker.py`, `training/custody.py`, `training/auxiliary.py`,
  `training/continue_confirmation.py`, `training/gpt2_ownership.py`, `kinds/gpt2_kind.py`
  and the GPT-2 and Qwen files. `training/routes.py`, `training/runs.py`,
  `training/loop.py`, `hardware.py`, `access.py`, `hosts.py`, `config.py` and `app.py` are
  not locked. **This design needs no edit to a locked file** (see "Locked files").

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
| A hostile machine on the network that has no key | Drive a machine; pretend to be one | Every request and every answer is signed with the shared fleet key; without the key nothing verifies. Failed signatures are rate-limited per address with the existing limiter. |
| Someone watching the network | Read traffic; steal a credential | The key is never sent, only signatures. The *content* (settings, progress rows, generated samples, and dataset text when the person sends it) is readable: not protected, said plainly, with the tunnel or private network as the remedy. |
| Someone changing traffic in flight | Alter a run's settings, forge results | Signatures cover method, path, query, host, time, nonce and a SHA-256 of the body, and the answer's signature covers the request's nonce, its status and its body. A changed byte fails. |
| Replay of a recorded request | Send the same run twice, stop a run | Each request has a 128-bit nonce and a time; a machine refuses a time more than 300 s from its own clock and any nonce seen in the last 600 s. Run creation also carries a request id, so even a legitimate retry creates one run. |
| Replay of a recorded answer | Show stale or wrong results | The answer's signature covers the nonce of the request it answers; the control lab checks it. |
| A stolen fleet key (from the control lab's disk) | Use that machine through the machine API | Only the listed operations: queue GPT runs (within the machine's queue limit of 10), send data (within size limits), read and stop the runs *that control lab sent*. No deletion, no file paths, no settings, no browsing, no other runs' names or data. Remedy: replace the key on the machine (delete `fleet-key`, restart), which cuts off every control lab using it. |
| A stolen access token of the control lab | Use the control lab, including its fleet | Same as today: the access token already grants the whole lab. The fleet adds the machines' narrow APIs to what it reaches. Said in the guide. |
| A malicious or broken machine that *holds* the key | Lie about results; send huge or malformed answers; stall | Results are labelled "reported by <machine>", never presented as measured here. Every answer is bounded in size and time, parsed against a strict schema (finite numbers, bounded strings, known fields only), never rendered as HTML, never used as a path, and redirects are not followed. A stalled answer times out. |
| A machine of another version | Misread a request or answer | `hello` exchanges the protocol version first; any difference refuses with both versions named. A different lab version with the same protocol is allowed and flagged. |
| The address now answers as a different machine (data folder replaced, another lab on the same address) | Work sent to the wrong machine | The machine identity is pinned when added; a different identity, even with a valid signature, stops all work: `fleet_identity_changed`. |
| A web page in the person's browser (cross-site) | Make the control lab add a machine or send data | Existing Host, Origin and `Sec-Fetch-Site` checks apply to every fleet route of the control lab; GETs that connect out use `require_page`. |
| The control lab used to probe the home network (an address that is not a lab) | Learn what answers at an address | The control lab only reports "did not answer as a Model lab" with the connection error's class, never the far side's body. Only someone with access to the control lab can add a machine. |
| A machine asking things of the control lab | Anything | Nothing: the control lab exposes no route to machines and never accepts a connection from them. Answers are data, never instructions. |

### How a machine is added and trusted

1. On the other machine, the person starts the lab with fleet access on (a start-up
   setting, never from a browser): `MODELLAB_FLEET_PEER=1`, together with network mode, or
   alone when the lab listens on loopback only (for an SSH tunnel, and for tests). On the
   first such start the lab makes `<data>/fleet-key` (32 random bytes, stored as 64
   lowercase hex characters, mode `0600`, same owner, mode and size checks as
   `access-token`) and `<data>/fleet-machine-id` (16 random bytes as 32 hex), and prints:
   the addresses, "Fleet key (shown once): <64 hex>", the key's short id (first 12 hex of
   SHA-256 of the key) and the machine identity. Later starts print the file location and
   the short id, as the access token does.
2. In the control lab, **Machines → Add a machine**: a name the person chooses, the address
   (`http://host:port`, nothing else: no path, user, query or fragment; `https` refused in
   the first release with a reason), and the key.
3. The control lab sends a signed `hello`. If the signature checks, the protocol matches
   and the clocks agree within 300 s, it stores the machine with its pinned identity and
   short key id, and shows both so the person can compare them with the other terminal.
4. The key is held from then on by the control lab's server only.

Fleet access is independent of the access token. A machine whose browser access is open
(`MODELLAB_REQUIRE_ACCESS_TOKEN=0`, as on the owner's home deployment) still requires the
fleet key on the machine API; its start-up message says browser access is open and the
fleet key protects only the machine API. A machine with fleet access off returns 404 on
every `/api/fleet/peer/` path, as any unknown route.

Rotating: there is no browser control to replace a key in the first release. Deleting
`fleet-key` and restarting makes a new one; every control lab using the old one is then
refused with `fleet_key_rejected` and the person removes and re-adds the machine.

### Plain HTTP and what is not protected

Decision: **plain HTTP with mutual message signatures**, no TLS, in the first release.

Why: the lab serves no TLS today, has no certificate handling, and `cryptography` is not
a dependency (no new dependencies are allowed without the owner). Self-signed
certificates would need pinning, renewal and an `openssl` that a container or Pi may
lack. Signing with HMAC-SHA256 from the standard library gives what matters most for
control: the key is never on the wire, no machine without it can drive or impersonate
another, nothing can be altered or replayed unnoticed. Network mode already decided the
same for browsers on a trusted home network.

**Not protected, and said on the Machines screen, in the send confirmation and in the
guide:** anyone who can see the network traffic can read the run's settings, its progress
and loss rows, the generated sample text in its evaluations, the machine reports, and
the dataset and tokeniser if the person sends them. Also not protected: a machine that
holds the key and lies; denial of service (dropping or flooding traffic); a compromised
computer at either end. Where the content matters, the person uses an encrypted path that
the lab does not need to know about: an SSH tunnel (`ssh -N -L 127.0.0.1:18421:127.0.0.1:8321
name@machine`, then add `http://127.0.0.1:18421`) or a private network tool such as
Tailscale (add the machine's tailnet address). Both are already how the docs reach a lab
from outside the home.

TLS with a pinned certificate fingerprint is release 3, if the owner approves the
dependency it needs.

### The signature

Module `server/modellab/fleet/protocol.py`, standard library only (`hmac`, `hashlib`,
`secrets`). Headers on a request:

- `X-Modellab-Fleet-Protocol: 1`
- `X-Modellab-Fleet-Key: <short key id>` (to pick the error message, not to authenticate)
- `X-Modellab-Fleet-Controller: <control lab's machine identity>`
- `X-Modellab-Fleet-Time: <integer seconds since the epoch>`
- `X-Modellab-Fleet-Nonce: <32 hex>`
- `X-Modellab-Fleet-Signature: <64 hex>`

The signed text is the newline-joined list `"modellab-fleet-request"`, protocol, method,
the `Host` header as sent, the path, the raw query string, time, nonce, controller id and
the SHA-256 hex of the body (of the empty string for no body). The answer carries
`X-Modellab-Fleet-Signature` over `"modellab-fleet-response"`, protocol, the request's
nonce, the peer's machine identity, the status code and the SHA-256 of the answer body.
Comparison with `hmac.compare_digest`. The control lab refuses an answer without a valid
signature (`fleet_answer_unsigned`), except that a `401`/`404` from a lab without fleet
access is reported as "fleet access is not on at that address" and anything else as "did
not answer as a Model lab".

On the machine: time window ±300 s; a nonce cache keyed by nonce for 600 s, at most
65,536 entries; when full, new requests are refused with `fleet_busy` (503) rather than
evicting an unexpired nonce, because eviction would reopen replay. A clock refusal is
itself signed and carries the machine's time, so the control lab can say "this machine's
clock is 412 s ahead of this one; set its clock (on a Raspberry Pi without a clock
battery, connect it to the network so it sets itself), then check again".

### What the control lab may ask of a machine

Everything under `/api/fleet/peer/v1/`, all signed, nothing else:

| Request | What it does | Bounds |
|---|---|---|
| `POST hello` | Identity, name, protocol, lab version, torch version, OS, devices, memory, `max_dataset_bytes`, queue room, the machine's clock | body ≤ 4 KiB |
| `GET status` | `/api/system`'s hardware and `activity`, free disk, queue length, the active run as `{kind, status, step, total_steps, device}` without name, dataset or samples (unless this control lab sent it) | answer ≤ 64 KiB |
| `POST have` | Given dataset identities (two split `text_sha256`) and tokeniser `sha256` values, say which it holds ready | ≤ 16 identities a request |
| `PUT datasets` | Receive one dataset export (ZIP) with its expected identity; import it as an ordinary dataset, private flag kept, marked "received from <control lab name>" | ZIP bounds of the ZIP import design (50 MB compressed, 64 MiB expanded, 2,048 entries, 16 MiB a member, ratio 200:1) and the machine's free disk |
| `PUT tokenisers` | Receive one `tokeniser.json` with its expected SHA-256 and the dataset identity it belongs to | ≤ 8 MiB; bytes must hash as stated |
| `POST runs` | Queue one GPT run: settings plus data by identity plus a request id | settings schema below; the machine's own validation and queue |
| `GET runs/{id}` | Status, step, losses, `hardware_summary`, environment record | only runs this control lab sent |
| `GET runs/{id}/metrics?after=N` | Next metric rows after row N | ≤ 2,000 rows, ≤ 4 MiB |
| `GET runs/{id}/hardware?after=N` | Next hardware rows | ≤ 2,000 rows, ≤ 1 MiB |
| `POST runs/{id}/stop` | The machine's ordinary stop | only runs this control lab sent |

Run settings on `POST runs`: the GPT fields of `kinds/gpt_kind.py`, with
`dataset_id`/`tokeniser_id` replaced by `{dataset: {train_text_sha256,
validation_text_sha256}, tokeniser_sha256}`; the machine maps them to its own ids. Refused
fields: `token_location_id`, `checkpoint_location_id`, `token_read_mode` (a control lab
cannot choose another machine's storage), and any field the machine's GPT kind does not
list. `device` may be `auto` or a device the machine reported. The machine then calls its
own unchanged `admit_run`, so every existing check (shape, data length, disk, queue, the
`trained_on` record) applies exactly as for a run made in its own browser.

What a machine may ask of the control lab: **nothing**.

### Where secrets live

Control lab: `<data>/fleet/machines/<machine identity>.json` (name, address, pinned
identity, short key id, protocol and lab version last seen, added and last-heard times)
and `<data>/fleet/keys/<machine identity>.key` (`0600`, owner and size checked on read,
written to a temporary name and renamed). The key is accepted once in the body of
`POST /api/fleet/machines` and never returned, logged, published on the event stream,
written to a run, included in a dataset export or shown again. Removing a machine deletes
both files through the shared deletion preview. **Delete lab data** removes the `fleet`
folder with the rest. Machine: `<data>/fleet-key`, `<data>/fleet-machine-id`, and
`<data>/fleet/received/` (below).

## Data: what is sent, how a machine gets data it lacks, privacy

Identity for training is what training reads: the `text_sha256` of the train and
validation splits (already in every dataset's manifest and every run's `trained_on`) and
the `tokeniser_sha256`. The control lab asks `have`; a machine that already holds a ready
dataset with both split hashes and a ready tokeniser with that hash uses its own copies,
and **nothing is sent**.

When the machine lacks them, the send screen lists what would leave this computer, before
anything does:

- the dataset's name, its size in bytes, its passage count, and whether it is private;
- the tokeniser's kind and size; a tokeniser fitted on a private dataset is private too,
  because its vocabulary and merge rules are made from that text;
- the address it goes to and whether that address is loopback, a private-network address,
  or neither, with the plain-HTTP warning.

Sending needs the person to press **Send a copy and the run** for that send. A private
dataset or tokeniser needs, in addition, the box "Send this private data to <machine>
without encryption" ticked, every time; the confirmation is never remembered and never
defaulted. Without it the control lab refuses with `private_dataset`, as export does. The
data goes as the existing portable export (`write_export`, zipped, `confirm_private`
passed through), so a machine receives exactly what an export would hold and imports it
through the existing export reader. After importing, the machine recomputes the split
hashes; a mismatch deletes the received copy and refuses with `fleet_data_mismatch`. A
half-failed send (data accepted, run refused) leaves the data on the machine, and the
screen says so and names it.

Larger datasets than the ZIP bounds are refused with the size and the limit; a streamed
transfer is release 2.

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
given, `status.json` last seen, each with `fetched_at`. This copy exists so a comparison
still works when the machine is off; every screen that shows it says "as reported by
<machine> at <time>". A remote run record is never in `runs/`, so no local tool (Explore,
Chat, Continue, archive, retention, deletion of runs) can mistake it for a local run. A
private-data run's copy carries the private flag, as the local run does, because its
evaluation samples come from that text. Forgetting a remote run deletes only the copy,
through the shared deletion preview, and says the run stays on the machine.

## The environment a run was made in

Runs record no lab or torch version today, and `training/worker.py` is locked. So the
admission route (not the worker) writes `runs/<id>/environment.json` for **every** new
run, local or received, in the same request that admits it: `{lab_version,
fleet_protocol, torch_version, python_version, operating_system, machine, devices,
threads, recorded_at, when: "admitted"}`. It is labelled "when the run was queued": a run
that waits in the queue through a restart into a newer version trains on the newer one,
and the comparison says when the machine now reports a different version. Older runs have
no such file and show "not recorded" for the version.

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
| Slow | Requests time out (connect 3 s, answer 10 s, upload 120 s); the follow view says "last heard <n> s ago" and slows its checks to every 10 s after three failures. |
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
  because the first steps include allocation and compilation. Comparable across machines
  for identical settings; that is the point of the exercise.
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

None. The design calls the worker's existing `admit_run`, `TrainingWorker.stop` and the
run store, and adds the environment record and the "sent by" marker outside the worker.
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

## Risks

- **The signing scheme is new security code.** Mitigation: published test vectors in the
  plan, a whole-feature security review by a second agent before release, and a small
  surface (ten operations).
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
