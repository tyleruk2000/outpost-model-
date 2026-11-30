# Outpost library by address through MCP

The owner explicitly requested the Outpost library dataset source accept its
server URL/IP and use MCP. Proceed under their prior delegation of routine
choices and questions-last instruction. Change only Model lab. Outpost remains
offline and unchanged; no chat, inference, settings writes or model downloads are
part of this importer.

The concrete design is the repository-grounded investigation at
`docs/superpowers/handoff/2026-11-30-outpost-mcp/dataset-investigation.md`, adopted
with the decisions below. Its described ownership, wire validation, receipt
lifecycle and verification cases are requirements for implementation.

## Approach and decisions

Use **Connect → Search → Read passage → Add passage → Make dataset**, within the
existing Outpost library option. Connect by address is first; local folder remains
available. The source type is `outpost_mcp` with only an opaque `receipt_id`.
Read saves an immutable server-authored preview receipt under existing uploads;
Make and Retry consume those exact local bytes. Fetching again at build time could
silently substitute changed text and would prevent an offline build.

Only `tools/list`, `search_library` and `read_passage` are exposed through fixed
server operations. Use the verified stateless Outpost MCP revision `2026-07-28`.
Root independently checked its mirrored method/version headers and metadata on
the live server: HTTP 200, matching request ID, `resultType: complete`, server name
`outpost`, and both library tools. No private passage was retrieved by that check.
Unsupported servers receive a clear compatibility error; no silent fallback.

Display complete returned text as inert, wrapping text before Add. Preserve its
heading, whitespace and shortening notice. Label it as Outpost's returned passage,
not the whole original document. Search returns up to 30 matches in pages of six;
it is not a library export. Record canonical endpoint, requested passage ID,
returned heading, UTC time, raw UTF-8 size and SHA-256 from the trusted receipt.
MCP does not supply original file identity or licence. No invented citations.

Accept the investigation's explicit local-address policy, including HTTP(S),
literal private/loopback/ULA addresses and pinned localhost, rejecting credentials,
redirects, proxies, other paths and link-local metadata addresses. Preserve normal
TLS verification. Do not weaken public URL fetching. Fixed request schemas and
bounded bodies apply before expensive parsing or any network call.

Use a 30-second total request deadline and 10-second idle bound, at most two live
outbound requests, 60 requests per minute and a burst of ten. Tool discovery is
bounded to 128 KiB and tool replies to 32 KiB. Preview receipts have a concurrent
quota of 128 outstanding receipts and 8 MiB total raw reply bytes, in addition to
existing disk-reserve rules. Explain any reached bound and how to retry or remove
unused receipts. No automatic retries. User cancellation closes the request and
releases resources. Tests may inject clocks/limits without production bypasses.

Use existing upload reservation, expiry, deletion and reset safeguards; normal
uploaded files cannot forge the reserved sidecar. Receipt provenance survives
dataset export/reimport and remains distinguishable from prepared/cleaned text.
Private is the default when adding household passages, using the existing explicit
privacy control; the person can see and change it. No browser persistent storage
of searches, returned passages or connection state.

## Validation and scope

Follow the investigation's normal-entry protocol, hostile-input, offline build,
receipt lifecycle and UI tests. Browser-check keyboard use and both themes at
390 px and desktop. Run independent review before full gates and deployment.
No full-library enumeration, arbitrary tool runner or chat simulator is implied.
