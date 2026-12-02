# Main-page Coding laboratory runner

## Scope and status

The owner approved the main-page design on 2 December. The release coordinator confirmed implementation on main, with the live snapshot and owner data isolated. The implementation plan is [main-page Coding laboratory](../plans/2026-12-02-main-page-coding-runner.md). Changes are ready for the coordinated build, browser check and independent review.

The original CodeMirror editor now uses the main app’s same-origin control API and the existing real PyTorch and pdb worker. An admitted browser unlocks it with a separate in-memory runner key. Sessions use secure random IDs on plain HTTP as well as loopback. The editor preserves source and supports file import, download, keyboard breakpoints, steps, tensor previews, console output and Stop. Loading, unavailable, view-only and cleanup-pending states retain the editor.

## Execution and recovery

The main app launcher starts a private HTTP helper only with explicit opt-in. A fresh owner-only socket directory and key belong to each launch. The launcher passes the key by pipe. The helper starts an independent supervisor in a separate process group. An inherited pipe closes on helper loss, which triggers supervisor cleanup. The supervisor also owns the monotonic session deadline.

Run, Debug and standalone sessions share the same exclusive journal. Before Docker create, it records the exact engine endpoint and identity, random name and two ownership labels with an atomic, synchronised write. The supervisor pins the prepared image by local image ID and records the full container ID as soon as Docker acknowledges create. Recovery checks the engine, name, labels and full ID, removes by verified ID, confirms absence and verifies the engine again before clearing the journal. A lost create acknowledgement with no observable matching container blocks new work. A malformed journal or changed engine also blocks work. Opening, checking status and unlocking launch no containers.

The bridge checks the actual peer address, exact Host and Origin including port, an independent key and bounded streamed JSON. The helper authenticates again. Stop has an independent slot and connection. The fixed execution, response and resource limits are in the approved design.

## Operation

Set `MODELLAB_CODING_RUNNER=1` when starting the main app. By default only the exact `127.0.0.1` address and port can execute. For the owner’s LAN origin, enable normal network mode, include `192.168.1.232` in the main app’s allowed hosts, set `MODELLAB_CODING_RUNNER_LAN_ORIGIN=http://192.168.1.232:8321`, and list the actual authorised devices in `MODELLAB_CODING_RUNNER_LAN_PEERS`. The Mac needs its own LAN address in that list to use that origin itself. Its usual view-token setting is independent. The terminal prints the new runner key. The user enters it in **Coding laboratory → Unlock runner** and retains the same editor.

Use one stable private journal directory across launches. The default is `~/.modellab-coding-runner`; `MODELLAB_CODING_RUNNER_STATE` selects another operator-owned directory. Test runs used unique temporary directories. See the [coding guide](../../coding-laboratory.md) for preparation, trusted-network implications and recovery.

## Verification

- Focused Python suite including the normal app entry point ran against the already prepared offline Docker image. The tests cover separate viewer and runner credentials, LAN and loopback checks, duplicate headers, rejected proxy-based peer claims, unknown commands, chunked limits, key rotation and independently admitted Stop.
- Real disposable container tests exercised edited rates, a known tensor, line stepping, finished output, execution timeout, output cap, temporary private Docker client configuration and cleanup. A real interrupted Continue returned while Stop confirmed removal. Killing the test HTTP helper while Python was paused left the separate supervisor to remove the exact container, clear the journal and admit a fresh launch.
- Controlled engine tests exercised restart after ambiguous create, wrong engine or ownership labels, a changed engine between sessions, a malformed journal, automatic removal in progress and confirmed absence. The tests simulated engine loss and ownership changes without changing the operator’s engine or touching other containers.
- The coding page’s four component tests passed. Web type checking passed. The release coordinator owns full gates and the browser check through a fresh build. Run `MODELLAB_CODING_MAIN_E2E=1 node e2e/coding-laboratory.mjs`; optionally supply `MODELLAB_CODING_E2E_LAN_IP=192.168.1.232` to exercise that interface on an available disposable port. The script creates fresh app data and a fresh journal.
- An unknown create outcome with no matching object remains pending until ownership can be established. There is deliberately no automatic reset or sweep. Whole-app release and independent review status belong in the release ledger.

## Independent review and corrections

The second reviewer found two release blockers. Cleanup now inspects the known immutable ID, including when confirming absence. A renamed container leaves cleanup pending until its identity and ownership match. Admission now preserves an unconfirmed Run ID across a lost response or pending cleanup. An authenticated early Stop that precedes helper admission suppresses that Run. A request lost before reaching the main app has a separate confirmed result: the bridge records its early cancellation without forwarding it, allowing the editor to unlock while suppressing a delayed arrival. Unknown Stop IDs cannot reach Docker. Tests cover a renamed owned container, both orders of arrival, a lost reply, a cleanup-pending reply, and a request lost before admission.

The Docker-enabled focused suite passed 28 tests following the first review fixes. The final isolated bridge suite passed eight tests after the pre-admission correction. All seven editor component tests passed. The release coordinator runs the final combined suite and real main-page browser tests.

The independent reviewer rechecked immutable-ID recovery, uncertain cleanup, reordered Stop requests, the bounded cancellation before admission and the corresponding editor behaviour. Final runner review found no remaining release blocker.
