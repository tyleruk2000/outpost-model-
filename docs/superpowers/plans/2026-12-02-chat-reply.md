# Explain a real Chat reply implementation plan

**Goal.** Keep one real reply and its selected decision intact across Chat, Explore and the model microscope, with deliberate portable copies and optional local CPU measurements.

**Architecture.** The existing tab receipt is the only historical navigation store. Reconstruction takes retained input IDs and a required saved revision through the pinned Chat or microscope reader. The native Chat SSE stream publishes the displayed prefix derived from cumulative IDs and a separate optional server-process measurement record.

**Spec.** [Connected teaching batch, part 4](../specs/2026-12-02-connected-teaching-batch-design.md#4-explain-a-real-chat-reply).

## Constraints

Use disposable local data and British English. Read-only navigation starts no generations. Observe current privacy and saved revision for every reconstructed request. Export and import use a single versioned JSON file of at most 2 MiB. Native CPU measurements are optional and process-scoped, with a 100 ms minimum sample interval, at most 600 retained rows and a labelled overflow summary. No external calls or owner data changes.

## Steps

- [x] Add native Chat tests for a BPE character split across two forced IDs and real cold/warm GPT requests. Run them before the implementation. Extend `routes.py` with exact cumulative display prefix and opt-in measurement events. Add `measurements.py` for bounded process CPU/RSS readings and measured stages. Report whether the existing adapter registry returned cached weights or loaded them without guessing from duration. Keep partial measurements and generated text when a client stops receiving.
- [x] Add browser component tests for stopped canonical text and opaque Explore navigation. Use one receipt key for Chat, Explore and microscope, keep the exact formatted prompt, original user message and whole reply beside the selection, and pin reconstructed requests. Give the manual continuation path a separate explicit action with its starting input clearly identified. Exercise replaced/missing steps and private revocation.
- [x] Add receipt codec tests for exact whitespace, stopped streams, schema/version, byte size, malformed nested values and forged metadata. Implement the allowlisted local file and connect explicit import/export and fresh acknowledgement. An imported record cannot certify actual historical output. It can offer a new calculation only with a local matching revision and current model consent.
- [x] Add Chat measurement UI tests. Present wall phases, cache status, process CPU-time delta, measured baseline/peak RSS and cadence, token counts, partial limits and observed overlap. Keep Ollama reporting separate. Test optional/default, complete and stopped states.
- [x] Check Chat and associated Explore/microscope suites, run production browser verification after coordination, and document API, local practice and remaining limitations in the guide and handoff.

## Review focus

- A BPE reply stopped between two bytes shows the same server prefix in Chat and its receipt.
- Removing or replacing saved weights cannot route a recorded calculation into ordinary Explore's live cache.
- Importing a file cannot start model work, grant model consent, change the URL to a chosen path or inject markup.
- The selected token and origin focus survive the browser's Back action, including after a stopped reply.
- A long generation keeps at most 600 RSS samples and reports overlap and overflow as process observations.
