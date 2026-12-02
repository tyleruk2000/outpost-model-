# Main-page Coding laboratory implementation plan

**Goal.** Run and step edited Python on the existing Model lab page after an operator explicitly starts and unlocks the runner.

**Design.** See [the approved design](../specs/2026-12-02-main-page-coding-runner-design.md). The owner approved both designs on 2 December. Integration takes place on main. The HTTP helper and separate lifetime supervisor use private local sockets. The existing worker still runs in an offline CPU container.

## Constraints and review focus

The key is distinct from view access and lives in browser memory. Commands require an exact origin, port and actual peer. Body limits are 210,000 and 1,024 bytes with a five-second receive deadline. Forwards use a two-second connect limit, a 195-second command deadline, a 15-second Stop deadline and a 256 KiB reply cap. The three-minute session budget includes pauses. Uncertain create, engine change, mismatching labels, loss of the helper and interruption of a busy request all need explicit checks.

## Work

- [x] Test and implement durable Docker ownership in `ownership.py`. Record the pinned engine, random name, labels and create state before creation. Persist a verified ID before starting it. Reconcile only by verified ID and block when absence is uncertain.
- [x] Test and implement process supervision and key rotation in `launcher.py` and `helper.py`. Launch the supervisor independently, watch the helper pipe, expire sessions from admission and release known resources on shutdown. Apply the same ownership rules to the standalone helper.
- [x] Test and implement `bridge.py` and shared command validators. Check exact addresses and headers, bounded streamed JSON and separate admission for Stop. Register before the app's static mount. Read-only status never starts a container.
- [x] Extend the existing CodeMirror page and its browser tests. Preserve source through failure, support plain HTTP UUIDs, use an independent key with the view cookie and explain tensor dimensions, slices and output. Document launch and recovery.
- [x] Run focused Python and browser suites, use a disposable prepared image if available and hand the full integration gates to the release owner.

Review against the design covers all command types, both origins and separate credentials, key replacement, unknown Docker create results, verified cleanup, UI keyboard operations and retained source. The release owner coordinates commits and deployment.
