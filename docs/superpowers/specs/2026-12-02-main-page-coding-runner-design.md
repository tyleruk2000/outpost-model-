# Run Python from the main Coding laboratory page

**Approved design, 2 December 2026.** The owner chose the main browser page
with execution on their Mac and explicitly approved this implementation design.

## Browser flow

Open **Coding laboratory** in Model lab, including at the owner's usual
address, `http://192.168.1.232:8321`, when LAN execution is enabled. Edit and
set breakpoints in the existing CodeMirror editor. **Unlock runner** takes
the session key printed on the Mac. **Run Python**, **Debug Python**,
**Step into**, **Step over**, **Continue** and **Stop** then work in that page.
The paused source line, recorded local variables and console stay beside the
same editor. Existing Python file import and download still work.

Execution starts disabled. Prepare the existing CPU image once, then
explicitly enable the runner when starting Model lab on the Mac. Runner
enablement alone allows the exact `127.0.0.1` main app origin. Enable LAN
execution separately with one exact Model lab origin and the actual IPs of
the devices allowed to run Python. To use the LAN address on the Mac itself,
include the Mac's LAN peer address. Other devices can still use the editor.
Disabling the main app's view token does not grant execution. If Docker or the
prepared image is unavailable, the editor preserves the current edits.

Use plain HTTP LAN mode on a trusted home network. A peer able to observe or
alter that traffic can see the key and source. Use the loopback address when
the network is shared or untrusted.

## Execution boundary

- Use an explicit launch setting such as `MODELLAB_CODING_RUNNER=1`. Only that
  launch starts the coding helper and its separate local supervisor. Use a
  private Unix socket in a fresh owner-only temporary directory between the app
  and the helper. The socket belongs to that launch. Browser requests cannot
  choose a destination. The launcher passes the new key to the helper over a
  private inherited pipe and prints it in the terminal.
- In network mode, explicitly set `MODELLAB_CODING_RUNNER_LAN_ORIGIN` to the
  numeric private address and configured main port, for example
  `http://192.168.1.232:8321`. Set `MODELLAB_CODING_RUNNER_LAN_PEERS` to a
  comma-separated list of allowed private device IPs, such as `192.168.1.232`
  for the Mac. Check this origin against the existing allowed main app hosts.
  Reject incomplete or invalid LAN settings. View-only network configuration
  never enables runner LAN access.
- `GET /api/coding-runner/status` gives admitted peers read-only enabled and
  reachable status, including **Cleanup pending** if applicable. It returns no
  key, source, raw engine or session output.
  `POST /api/coding-runner/control/{action}` accepts only `unlock`, `run`,
  `step`, `next`, `continue` and `stop`. Before forwarding, require a known
  action, a matching exact Host and Origin pair with the configured port,
  the actual socket peer allowed for that pair, JSON and the runner key.
  Reject duplicate or missing required headers. Ignore all forwarded headers.
  Keep CORS disabled. Use an independent runner header on the main app, so
  its usual view cookie still works when enabled, then forward only the key
  and validated command to the helper. The helper checks its key every time.
  Keep the key in browser memory and rotate it whenever the helper restarts.
  Generate run UUIDs with `crypto.getRandomValues` so the existing plain HTTP
  LAN page can create session IDs.
- Stream incoming body chunks through a byte limit before parsing JSON or
  forwarding. Reject an oversized declared length early, and enforce the
  actual count even without a length. Allow up to 210,000 wire bytes for Run,
  1 KiB for other commands and five seconds to receive a body. Reuse the typed
  command validators. Bound the bridge to one ordinary request in flight and
  a separate slot and upstream connection for an authenticated Stop on the
  active session. Refuse excess work immediately. Cap helper connection time at
  two seconds, Stop at 15 seconds, ordinary forwards at 195 seconds and
  buffered responses at 256 KiB. Stop can interrupt an ordinary request that
  is awaiting output. The execution deadline below remains 180 seconds.
- Reuse the existing command validation, Docker session and worker. The
  supervisor pins the local Docker engine. Every Run or Debug creates one
  disposable non-root, offline CPU container with the existing limits and
  no host mounts, model data, credentials or Docker socket. Keep one active
  session, 32 KiB of source, 32 breakpoints, 128 KiB of protocol output and
  180 seconds including pauses. Keep the current CPU, memory and process caps.
  Opening the page, unlocking and checking status do not launch containers or
  install packages.

## Deadline and recovery

Complete `lab-218` as a prerequisite for enabling this bridge. The host
supervisor lives outside the HTTP helper and learner container. It owns the
fixed Docker create and remove operations and a monotonic 180-second timer
started at session admission. It watches the helper process and immediately
begins cleanup if the helper dies. Stop and normal shutdown use the same
cleanup. Keep the existing in-container timeout as a secondary limit.

Before issuing Docker create, durably record the exact random container name,
ownership labels and pinned local engine identity in a private journal outside
the launch's temporary directory. The supervisor holds the journal's local
lock. A new explicit launch reconciles any previous entry before admitting work.
Verify the pinned engine and exact matching labels, then remove only the
verified container ID. Clear the entry only after confirmed absence and
resolution of any outstanding create. An engine outage, unknown create result
or ambiguous ownership leaves cleanup pending and blocks new runs. Report that
state without claiming the container has stopped. This supports recovery after
helper or supervisor loss without sweeping unrelated containers. The standalone
local helper remains available under the same ownership rules.

## Checks before release

With main-app view authentication off, test disabled execution, LAN without
runner opt-in, a peer outside the configured runner list, spoofed proxy
headers, wrong Host or Origin, a wrong runner key and unknown commands. Each
must refuse before forwarding a command. Also test a valid loopback session,
an explicitly admitted LAN session at the real HTTP origin, and separate
viewer and runner credentials when both are enabled. A fresh launch rejects
the old key. Through the main page, use edited Python in a disposable
container to reach a keyboard breakpoint, inspect a known tensor value, step,
finish and stop. Send an oversized chunked body and hold an ordinary forward
open while issuing Stop. Kill the helper during a paused run, check independent
supervisor removal, and exercise helper or supervisor restart after an engine
outage and an uncertain create. Verify that new work is refused during pending
cleanup and that unrelated containers are untouched. The change needs no
migration of the owner's models, datasets, checkpoints or files.
