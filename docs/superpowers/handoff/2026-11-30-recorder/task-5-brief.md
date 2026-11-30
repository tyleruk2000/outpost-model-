# Task 5: Real offline conversation and final acceptance

Preparation only until Tasks 3 and 4 are reviewed. Read the approved recorder
design, plan Global constraints, final task reports and acceptance-notes.md.
The notes distinguish protocol fixtures from the real inference still required.

## Ownership and prerequisites

All new files belong to outpost-model. Do not alter Outpost's source, dependency
installation, checkout, data, live settings or services. Use its pinned immutable
image, private fresh lab state and a separate capture/runtime ownership pair.
Keep the actual owner app stopped during this verification. The owner's latest
request is to start the completed lab on the Mac in protected home-network mode;
the controller will do that after final verification, not as part of this test.

No model or image pulls without the owner's explicit preparation choice. No
substitute cloud backend, generic proxy or internet-enabled Outpost. Missing
assets leave real inference acceptance open; fixtures cannot close it. Record
the selected local tag, model digest/size, Ollama version, immutable image IDs,
Outpost revision and source archive hash for every actual session.

Create a bounded reproducible verification script under scripts/ and relevant
browser coverage under e2e/. The script must make its prerequisites and explicit
actions clear and clean up only its own resources on success or failure. Keep
caller data and prior image tags unchanged. No blind broad Docker pruning.

## Evidence to obtain

1. Capture a before-state of sibling revision/status and owned Docker resources.
   Validate the real runtime's offline probes, scoped discovery, selected local
   model and separate compatibility setup check. Preserve failed checks honestly.
2. Use the real service actions for a grounded question against an empty library,
   tools disabled. Record the actual saved row and any exchanges; a nothing-found
   reply with no generation calls is a valid observation, not an assumed result.
3. Import a named local text with a distinctive answer. Confirm exact text,
   document identity and usable extraction. Ask for that answer with a citation.
   Locate supplied text in the original request. Compare backend-visible content,
   final saved text and Outpost's citation metadata without treating citation
   validity as proof of factual support.
4. Continue the same owned conversation and inspect the real message history,
   options and actual native/compatibility routes. Try a tools-enabled session
   only if the selected model and Outpost report support; record calls actually
   chosen, including no call. A nondeterministic model is not required to choose
   a particular tool for an otherwise valid run.
5. Cancel a visibly writing reply after its generation exchange begins. Confirm
   saved Outpost state and retained complete/partial bytes. If completion wins,
   record that result and retry within a declared bounded attempt policy. Verify
   the next turn cannot inherit late exchanges. Do not claim that socket closure
   proves the exact instant model computation stopped.
6. Independently observe the real socket body bytes on both sides as described
   in acceptance-notes.md. Any test helper is lab-owned, keeps the same isolation
   topology/privileges/mounts and has a recorded identity. Compare complete body
   hashes/lengths across relay, raw saved files and backend boundary. Preserve
   multiplicity, distinguish partial prefixes and reject ambiguous matches. Do
   not count bytes offered to send as successful writes or conflate socket
   delivery with application consumption. No additional exposed listener.
7. Stop the instance, restart the private lab and reopen saved evidence through
   the browser. Verify raw download/export and identity, final answer retention,
   capture outcome, timing units, unavailable metrics and keyboard navigation.
   Check both themes and 390 px without page overflow. Remove only test resources.

Keep observations, backend-reported values and unavailable internals distinct.
An actual answer can be wrong. Record it rather than editing or rerunning it into
a success story. Protocol-only fixtures and illustrative teaching examples must
remain clearly labelled in reports and screenshots.

## Completion report and review

Write task-5-report.md with exact commands, provenance, evidence paths, observed
results and limitations. Record before/after source and runtime inventories and
the cleanup result. Identify which acceptance checks remain open. Do not report
real inference or parity when only fixture evidence exists.

Controller owns full server/web gates, two relevant browser runs, whole-slice
independent review and its fix wave, Beads, explicit-path commits and final LAN
startup. The final review must include deferred minors in progress.md, including
lab-5rj.5.1.3.6 (confirmed-result identity versus available durable bindings).
No PR or merge. No subagents from an implementer.
