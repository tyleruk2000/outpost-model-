# Outpost chat recorder and visual inspector

Status: approved by the owner on 30 November 2026; independent builder check
found no important unanswered planning questions. The owner selected an isolated instance on
30 November, then explicitly required Ollama only, offline Outpost and no changes
to Outpost itself. This design supersedes the older MCP simulation proposal for
this assignment; that original file remains untouched.

## Intent and sequence

Build the first part of `lab-5rj.5`: learn from actual Outpost chat requests and
responses before changing models or tuning. Next comes the real n-gram baseline
slice of `lab-4gh.1`, then `lab-lf3` (embedding training, adaptation, export and
search evaluation). Those retain their own designs and acceptance checks. This
first project does not include model comparisons or tuning.

## Chosen approach

Run the existing Outpost code unchanged in an isolated test instance, with its own
throwaway data, storage roots and settings. All new launch, recorder, interface,
test and documentation files belong to outpost-model. Do not edit the sibling
Outpost checkout, its dependencies, its normal data, or the live installation.
Record the Outpost source revision and settings used for each experiment.

The lab provides a session-specific model-server address to that isolated instance.
It forwards requests to one explicitly selected local Ollama server. Outpost still
constructs its real prompts, retrieves its real passages, executes its own tool
loop and processes its own citations. No cloud model or generic provider fallback.

Alternatives considered: changing live Outpost's endpoint would capture live
traffic but violates the chosen isolation boundary; running a lab-owned MCP chat
would leave Outpost alone but would not execute its actual chat pipeline.

## Offline boundary

Outpost must have no internet egress. Use an isolated runtime network with only
local recorder/Ollama communication permitted, and test that public HTTP and
DNS destinations cannot be reached. Expose only the restricted recorder listener
to Outpost, never Model lab's general APIs or other host services. Ollama must
also serve already-local model weights without internet egress; an Ollama URL
alone does not prove the selected model runs locally. Do not inherit production
Outpost networks or volumes. Download/build preparation, if needed, belongs
to Model lab before starting that runtime. Outpost must not download models,
updates or documents. Supply local documents and already available model assets.
If the environment cannot enforce this boundary, stop its launch and explain why;
do not substitute a settings-only assertion that it is offline. The exact runtime
packaging is an implementation choice, with existing Docker support as the first
candidate. Do not alter the live machine's firewall or services.

The recorder accepts a fixed allowlist of Ollama routes and a fixed destination,
not an arbitrary forwarding URL. Refuse redirects, embedded credentials and
public destinations. Bind control and capture interfaces locally; a session path
is for correlation, not a replacement for access checks. No background scans,
external requests or model pulls. Model lab's separately authorised internet use
must not give Outpost an internet proxy.

## Real request flow

```mermaid
flowchart LR
  A[Question in Model lab] --> B[Isolated real Outpost chat]
  B --> C[Local documents and Outpost retrieval]
  C --> B
  B --> D[Session recorder]
  D --> E[Local Ollama]
  E --> D
  D --> B
  B --> F[Outpost answer and citation checks]
  D --> G[Saved request and response evidence]
  F --> G
  G --> H[Visual inspector]
```

Setup/discovery are recorded separately from conversation turns. Outpost uses
the compatibility route for a one-word setup check; allow it only to the same
isolated Ollama destination. Before starting a captured turn, verify native
Ollama discovery and surface failures rather than claim a verified native run.
Capture the protocol actually used and flag any native-to-compatibility change.
A dedicated session admits one lab-controlled turn at a time. The lab records
Outpost conversation/reply IDs and correlates only that turn's model exchanges.
No uncontrolled parallel use of that instance is presented as exact attribution.
The recorder forwards native `/api/version`, `/api/tags`, `/api/ps`, `/api/chat`
and the required `/v1/models` and `/v1/chat/completions` paths under its session
prefix. Preserve request bodies, options, response status and streamed content;
never use the lab's scratch-GPT completion parser or its generation limits here.
Unknown paths are refused. Changing stream chunk boundaries must not change text
or protocol meaning. Cancellation stops the isolated Outpost turn and propagates
to Ollama; merely closing Outpost's event stream does not stop generation.

Fetch the completed Outpost message by its returned ID, including when it finishes
before the observer attaches. Store its final answer and citation metadata apart
from the raw model reply. A retrieval refusal may correctly have no model calls.
Record partial, failed, cancelled and interrupted runs honestly. Session identity
and configuration are immutable while a turn is active.

## What the learner sees

A setup page explains the three separate processes, where documents and captures
live, the selected local Ollama model, and why live Outpost is unaffected. Buttons
explicitly prepare/start/check/stop the isolated setup. Missing models or isolation
support are actionable states, not automatic download or fallback triggers.

The inspector has a visual journey and a chronological list of model rounds:
question → supplied passages → instructions/history/tools → Ollama exchanges →
Outpost's final answer. Selecting a stage shows its actual text or JSON with plain
explanations, source links and an expandable technical view. Each tool request,
result, retry and stop reason is visible where the captured evidence supplies it.

Use character/byte counts for exact per-section sizes. Display backend-reported
token totals separately and label their source. Do not invent per-section token
counts or treat streamed text chunks as tokens. Show exact model tokenisation or
rendered templates only if the selected backend supplies verifiable evidence;
otherwise say unavailable. A proxy cannot reveal unseen retrieval candidates,
internal activations, the backend's final prompt template or hidden reasoning.
Charts distinguish observed timings, backend-reported timings and unavailable
values. Locally recognised passage boundaries are labelled with the parser/source
revision; always preserve the full original message as the authoritative evidence.

Include beginner explanations, a glossary, locally rendered diagrams, keyboard
navigation, both themes and readable layouts at 390 px. Explain request/reply,
system instructions, retrieved passages, history, tools, context and citations at
the point they appear. Reuse existing components and locally bundled assets.

## Storage and lifecycle

Captures are local lab data with explicit delete/export controls and reset-preview
counts. Do not save authentication headers or credentials. Explain that actual
questions and document passages are retained. Use atomic manifests, bounded
streaming storage and documented byte/time/space limits independent of the model's
reply budget. Refuse an unrecordable new turn before forwarding it; if capture
storage fails mid-stream, mark it incomplete and report the failure without
presenting missing data as an empty successful reply. Never silently truncate an
upstream request or alter generation settings to fit recording limits.

Stopping the test instance releases only owned processes/containers; preserve
saved captures. Removing disposable Outpost data never deletes the source corpus,
Ollama models, the sibling checkout or live Outpost data.

## Acceptance and evidence

- Protocol fixtures exercise native Ollama discovery, options, tool rounds,
  streaming, fragmented events, errors, cancellation and restart recovery. They
  test protocol handling and are never shown as real model output.
- Run a real isolated Outpost conversation against an installed Ollama model and
  local documents. Verify request parity at both sides of the recorder, final
  message identity, citations and honest zero-call/partial cases. If no actual
  Ollama model is available, leave this acceptance check explicitly open.
- Prove offline runtime restrictions, destination/route confinement, local access,
  no credentials in capture files, and unchanged Outpost checkout/live state.
- Test loading/empty/error/retry/stale states, keyboard use, both themes and 390 px.
  Exercise a complete browser capture and replay of saved evidence after restart.
- Update guides, architecture and Beads; run the full repository gates, obtain
  independent review and resolve its findings before closing the slice.

## Source evidence used for this design

Outpost's `apps/server/src/modules/answers/address.ts` preserves a prefixed model
URL. `answers/provider.ts` probes Ollama and uses native chat with context options;
`chat/models.ts` discovers models and tool capabilities. `chat/index.ts`,
`chat/store.ts` and `docs/api.md` expose saved message IDs, streaming, stopping and
citation metadata. `apps/server/test/eval/tools-eval.ts` already exercises actual
Chat with a disposable instance. The recorder extends the lab alongside its own
`server/modellab/openai/routes.py`; it does not replace the scratch-model API.

Source checkout inspected: `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`.
An independent builder check confirmed the design is sufficient for planning;
its offline-listener and setup-versus-turn clarifications are included above.
