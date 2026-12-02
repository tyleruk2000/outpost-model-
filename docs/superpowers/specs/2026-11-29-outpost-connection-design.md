# Outpost connection and chat simulation

Status: historical proposal, retained for context. Later recorder and knowledge-base designs supersede this draft; it is not the current implementation plan.

## Intent

Connect Model lab to an Outpost installation by URL and inspect how a model uses
Outpost's content during chat. Change only outpost-model. Do not change the Outpost
repository or saved conversations. The owner subsequently authorised enabling MCP
on the live server; that specific setting change is allowed.

## Approaches

Recommended: run the conversation in Model lab, obtain Outpost's read-only tools over
MCP, and send model requests to a separately selected Ollama endpoint. This exposes
the tool loop without storing conversations on Outpost. It simulates the flow; it
must not claim to execute Outpost's complete chat implementation.

Alternative: call Outpost's chat API. This runs its actual retrieval and conversation
logic, but requires chat to be enabled and writes conversations on Outpost. It does
not meet the requested boundary for this iteration.

## Proposed behaviour

- An Outpost connection accepts a base URL, with an explicit connection test. The
  server performs the MCP handshake and lists available tools; the UI distinguishes
  unreachable, disabled and compatible connections. No settings are enabled remotely.
- A separate Ollama URL and model selection supply inference. Do not assume Ollama
  runs on the Outpost host or download a model automatically.
- A chat view shows the question, model requests, tool names and arguments, returned
  text and final reply. Only tools offered by the connected Outpost server are callable.
  Honour cancellation and bounded calls, rounds, response sizes and timeouts.
- Use Outpost's source labelling and tool-loop limits where the MCP response makes
  this possible. Explain differences from actual Outpost chat, particularly library
  retrieval, citation checking and model-specific behaviour.
- Keep conversation data within Model lab. A trained scratch model is not represented
  as a capable tool-calling assistant; integrating that backend is separate scope.
- Connections happen only following user actions. Explicitly selected local/network
  endpoints have their own validation; do not weaken the public dataset fetcher's
  private-address restrictions. Refuse redirects and credentials embedded in URLs.

## Evidence and prerequisites

Read the sibling Outpost repository's MCP, chat and tools implementation. On
2026-11-29, read-only requests to http://192.168.1.134:8080 reported MCP disabled,
model tools disabled, and chat disabled with no configured model server. No settings
were changed during initial inspection and SSH was not needed. The owner then
authorised enabling MCP: it is now enabled, and MCP initialise and tools/list requests
succeeded, advertising 12 read-only tools. The Ollama endpoint/model has not yet been
selected. Outpost's own chat remains disabled.

## Verification

Use local fixture servers for protocol negotiation, disabled tools, malformed replies,
timeouts, URL restrictions, tool limits and cancellation. Test the UI's loading, empty
and error states and trace rendering, then run the repository checks. When MCP and an
Ollama endpoint are available, verify one explicitly requested conversation end to end
without changing Outpost's settings or saved data.
